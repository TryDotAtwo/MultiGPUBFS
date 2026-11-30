//! Two ranked frontier bitmaps and bounded expansion scratch for the stock scheduler.

use super::{
    BitmapDeviceDomain, BitmapState, PinnedStatus, Range, RawBuffer, SegmentLayout,
    SegmentedDistributedBfs, SEGMENT_COUNTER_BYTES,
};
use crate::generic_native::Buffer;
use mgbfs_core::Result;
use mgbfs_cuda::ffi::{cudaMemcpy, cudaMemcpyAsync, cudaMemsetAsync, cudaStreamSynchronize};
use std::cell::Cell;
use std::ffi::c_void;
use std::mem::size_of;

pub(super) const RANK_INTERVAL_LAYOUT: u32 = 1 << 30;

pub(super) fn ordinal_permutation(graph: &mgbfs_core::graph_definition::GraphDefinitionV2) -> bool {
    let mgbfs_core::graph_definition::GraphAction::Permutation { degree, .. } = graph.action else {
        return false;
    };
    if !(2..=16).contains(&degree) {
        return false;
    }
    let mut symbols = graph.start.clone();
    symbols.sort_unstable();
    symbols.into_iter().eq(0..i64::from(degree))
}

pub(super) fn interval_owner_id(state: &[i64], suffix: u32, world: u32, total: u64) -> Result<u64> {
    let width = state.len();
    let suffix = suffix as usize;
    let mut used = 0u32;
    let mut rank = 0u64;
    for (i, column) in (width - suffix..width)
        .rev()
        .chain(0..width - suffix)
        .enumerate()
    {
        let ordinal = state[column] as u32;
        let bit = 1u32 << ordinal;
        let digit = ordinal - (used & (bit - 1)).count_ones();
        rank = rank
            .checked_mul((width - i) as u64)
            .and_then(|r| r.checked_add(u64::from(digit)))
            .ok_or("BITMAP_OWNER_INTERVAL_RANK_OVERFLOW")?;
        used |= bit;
    }
    if rank >= total || world == 0 {
        return Err("BITMAP_OWNER_INTERVAL_RANK_RANGE".into());
    }
    let world = u64::from(world);
    let rows = total / world;
    let extra = total % world;
    let wide = (rows + 1) * extra;
    let (owner, local) = if rank < wide {
        (rank / (rows + 1), rank % (rows + 1))
    } else {
        (extra + (rank - wide) / rows, (rank - wide) % rows)
    };
    local
        .checked_mul(world)
        .and_then(|offset| offset.checked_add(owner))
        .filter(|&id| id < total)
        .ok_or_else(|| "BITMAP_OWNER_INTERVAL_ID_RANGE".into())
}

pub(super) const RELATIVE_ORDER_LAYOUT: u32 = 1 << 31;

pub(super) fn adjacent_transpositions(
    graph: &mgbfs_core::graph_definition::GraphDefinitionV2,
) -> bool {
    let mgbfs_core::graph_definition::GraphAction::Permutation { degree, generators } =
        &graph.action
    else {
        return false;
    };
    let n = *degree as usize;
    if !(2..=16).contains(&n) {
        return false;
    }
    let mut symbols = graph.start.clone();
    symbols.sort_unstable();
    if !symbols.into_iter().eq(0..n as i64) {
        return false;
    }
    let mut swaps = 0u32;
    for generator in generators {
        let Some(left) = generator
            .iter()
            .enumerate()
            .position(|(i, &source)| i as u32 != source)
        else {
            return false;
        };
        if left + 1 >= n
            || !generator.iter().enumerate().all(|(i, &source)| {
                source
                    == match i {
                        i if i == left => (i + 1) as u32,
                        i if i == left + 1 => (i - 1) as u32,
                        _ => i as u32,
                    }
            })
        {
            return false;
        }
        swaps |= 1 << left;
    }
    swaps == (1 << (n - 1)) - 1
}

pub(super) fn relative_order_id(lex_rank: u64, state: &[i64]) -> Result<u64> {
    let width = state.len();
    let (first, &symbol) = state
        .iter()
        .enumerate()
        .find(|(_, symbol)| **symbol >= width as i64 - 2)
        .ok_or("BITMAP_OWNER_ORDER_ROOT")?;
    let owner = u64::from(symbol == width as i64 - 1);
    let ways: u64 = (1..(width - first) as u64).product();
    let suffix = lex_rank % ways;
    Ok(lex_rank + suffix - owner * ways + owner)
}

type Scratch = unsafe extern "C" fn(u64, *mut usize, *mut usize) -> i32;
type Prefix =
    unsafe extern "C" fn(*const u64, u64, *mut u64, *mut c_void, usize, *mut c_void) -> i32;
type Materialize = unsafe extern "C" fn(
    *const u64,
    u64,
    *const u64,
    u64,
    u32,
    BitmapDeviceDomain,
    u32,
    u32,
    u32,
    u64,
    u32,
    *mut c_void,
    *mut u32,
    *mut c_void,
) -> i32;
type SelectLocals = unsafe extern "C" fn(
    *const u64,
    u64,
    *const u64,
    u64,
    u32,
    *mut u64,
    *mut u32,
    *mut c_void,
) -> i32;
type ActiveScratch = unsafe extern "C" fn(u32, *mut usize, *mut usize) -> i32;
type ActiveInit = unsafe extern "C" fn(*mut u64, *mut u64, *mut u32, u32, *mut c_void) -> i32;
type ActiveSeed = unsafe extern "C" fn(*mut u64, u64, *mut c_void) -> i32;
type ActiveClear = unsafe extern "C" fn(*mut u64, u64, u32, *mut c_void) -> i32;
type ActivePrefix = unsafe extern "C" fn(
    *const u64,
    u64,
    *const u32,
    *mut u32,
    u32,
    *mut u64,
    *mut c_void,
    usize,
    *mut c_void,
) -> i32;
type ActiveMaterialize = unsafe extern "C" fn(
    *const u64,
    u64,
    *const u64,
    *const u32,
    u32,
    u64,
    u32,
    BitmapDeviceDomain,
    u32,
    u32,
    u32,
    u64,
    u32,
    *mut c_void,
    *mut u32,
    *mut c_void,
) -> i32;
type ActiveSelectLocals = unsafe extern "C" fn(
    *const u64,
    u64,
    *const u64,
    *const u32,
    u32,
    u64,
    u32,
    *mut u64,
    *mut u32,
    *mut c_void,
) -> i32;

#[derive(Clone, Copy)]
struct DenseActiveFns {
    scratch: ActiveScratch,
    init: ActiveInit,
    seed: ActiveSeed,
    clear: ActiveClear,
    prefix: ActivePrefix,
    materialize: ActiveMaterialize,
    select_locals: ActiveSelectLocals,
}

fn symbol(name: &'static [u8]) -> *mut c_void {
    unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr().cast()) }
}

impl DenseActiveFns {
    fn load() -> Option<Self> {
        macro_rules! load {
            ($name:literal, $ty:ty) => {{
                let address = symbol(concat!($name, "\0").as_bytes());
                if address.is_null() {
                    return None;
                }
                unsafe { std::mem::transmute::<*mut c_void, $ty>(address) }
            }};
        }
        Some(Self {
            scratch: load!("mgbfs_dense_bitmap_active_scratch_v2", ActiveScratch),
            init: load!("mgbfs_dense_bitmap_active_init_v2", ActiveInit),
            seed: load!("mgbfs_dense_bitmap_active_seed_v2", ActiveSeed),
            clear: load!("mgbfs_dense_bitmap_active_clear_v2", ActiveClear),
            prefix: load!("mgbfs_dense_bitmap_active_prefix_v2", ActivePrefix),
            materialize: load!(
                "mgbfs_dense_bitmap_active_materialize_v2",
                ActiveMaterialize
            ),
            select_locals: load!(
                "mgbfs_dense_bitmap_active_select_local_v2",
                ActiveSelectLocals
            ),
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct DenseFns {
    scratch: Scratch,
    prefix: Prefix,
    materialize: Materialize,
    select_locals: Option<SelectLocals>,
    active: Option<DenseActiveFns>,
    wide_index: bool,
}

impl DenseFns {
    pub(super) fn load() -> Option<Self> {
        let scratch = symbol(b"mgbfs_dense_bitmap_prefix_scratch_v1\0");
        let prefix = symbol(b"mgbfs_dense_bitmap_prefix_v1\0");
        let materialize = symbol(b"mgbfs_dense_bitmap_materialize_v1\0");
        let select_locals = symbol(b"mgbfs_dense_bitmap_select_local_v1\0");
        if [scratch, prefix, materialize]
            .iter()
            .any(|symbol| symbol.is_null())
        {
            return None;
        }
        Some(unsafe {
            Self {
                scratch: std::mem::transmute::<*mut c_void, Scratch>(scratch),
                prefix: std::mem::transmute::<*mut c_void, Prefix>(prefix),
                materialize: std::mem::transmute::<*mut c_void, Materialize>(materialize),
                select_locals: (!select_locals.is_null())
                    .then(|| std::mem::transmute::<*mut c_void, SelectLocals>(select_locals)),
                active: DenseActiveFns::load(),
                wide_index: !symbol(b"mgbfs_dense_bitmap_wide_index_abi_v1\0").is_null(),
            }
        })
    }

    pub(super) fn workspace(self, owner_len: u64, active: bool) -> Result<DenseWorkspace> {
        let tiles = owner_len.div_ceil(512);
        if tiles > i32::MAX as u64 && !self.wide_index {
            return Err("DENSE_BITMAP_WIDE_INDEX_ABI_MISSING".into());
        }
        let (mut prefix, mut scratch) = (0, 0);
        if owner_len != 0 {
            crate::generic_native::checked!(mgbfs_dense_bitmap_prefix_scratch_v1, unsafe {
                (self.scratch)(owner_len, &mut prefix, &mut scratch)
            })?;
        }
        // Sorting only pays when the list covers a small fraction of the
        // bitmap. Cap all list/sort allocations even for enormous domains.
        let capacity = (tiles / 8).min(65_536) as u32;
        let active_addressable = tiles <= u64::from(u32::MAX) + 1;
        let active = match (self.active, active && capacity >= 8 && active_addressable) {
            (Some(fns), true) => {
                let (mut header, mut sort) = (0, 0);
                crate::generic_native::checked!(mgbfs_dense_bitmap_active_scratch_v2, unsafe {
                    (fns.scratch)(capacity, &mut header, &mut sort)
                })?;
                Some(ActiveWorkspace {
                    fns,
                    header,
                    sort,
                    capacity,
                    occupied_bytes: usize::try_from(tiles.div_ceil(64) * 8)
                        .map_err(|_| "DENSE_BITMAP_SIZE_OVERFLOW")?,
                })
            }
            _ => None,
        };
        Ok(DenseWorkspace {
            prefix: prefix.max(8),
            scan: scratch.max(1),
            active,
        })
    }
}

#[derive(Clone, Copy)]
struct ActiveWorkspace {
    fns: DenseActiveFns,
    header: usize,
    sort: usize,
    capacity: u32,
    occupied_bytes: usize,
}

impl ActiveWorkspace {
    fn list_bytes(self) -> usize {
        self.capacity as usize * size_of::<u32>()
    }

    fn arena_bytes(self) -> usize {
        2 * self.occupied_bytes + 3 * self.list_bytes()
    }
}

#[derive(Clone, Copy)]
pub(super) struct DenseWorkspace {
    prefix: usize,
    scan: usize,
    active: Option<ActiveWorkspace>,
}

impl DenseWorkspace {
    pub(super) fn sequential(self) -> Self {
        Self {
            active: None,
            ..self
        }
    }

    fn scratch(self) -> usize {
        self.active
            .map_or(self.scan, |active| active.sort.max(self.scan))
    }

    pub(super) fn required(self, bitmap_plane: u64) -> u128 {
        let extra = self
            .active
            .map_or(0, |active| active.arena_bytes() + 2 * active.header);
        3 * u128::from(bitmap_plane) + self.prefix as u128 + self.scratch() as u128 + extra as u128
    }
}

struct DenseActive {
    layout: ActiveWorkspace,
    arena: RawBuffer,
    count: Option<PinnedStatus>,
}

impl DenseActive {
    fn occupied(&self, bank: u32) -> *mut u64 {
        self.arena.at(bank as usize * self.layout.occupied_bytes)
    }

    fn tiles(&self, bank: u32) -> *mut u32 {
        self.arena
            .at(2 * self.layout.occupied_bytes + bank as usize * self.layout.list_bytes())
    }
}

pub(super) struct DenseBitmap {
    fns: DenseFns,
    banks: RawBuffer,
    bank_bytes: usize,
    prefix: RawBuffer,
    scan_scratch: RawBuffer,
    parents: Option<RawBuffer>,
    active: Option<DenseActive>,
    index: Cell<Option<(u32, u32)>>,
    sparse_layers_indexed: Cell<u64>,
    sequential_layers_indexed: Cell<u64>,
    scanned_tiles: Cell<u64>,
}

impl DenseBitmap {
    pub(super) fn new(
        fns: DenseFns,
        bank_bytes: usize,
        workspace: DenseWorkspace,
        device: i32,
        stream: *mut c_void,
    ) -> Result<Self> {
        if let Some(result) = Self::try_new(fns, bank_bytes, workspace, device, stream)? {
            return Ok(result);
        }
        if workspace.active.is_some() {
            if let Some(result) =
                Self::try_new(fns, bank_bytes, workspace.sequential(), device, stream)?
            {
                return Ok(result);
            }
        }
        Err("DENSE_BITMAP_NO_VRAM".into())
    }

    fn try_new(
        fns: DenseFns,
        bank_bytes: usize,
        workspace: DenseWorkspace,
        device: i32,
        stream: *mut c_void,
    ) -> Result<Option<Self>> {
        let stride = bank_bytes
            .checked_add(workspace.active.map_or(0, |layout| layout.header))
            .ok_or("DENSE_BITMAP_SIZE_OVERFLOW")?;
        let buffers = stride.checked_mul(2).ok_or("DENSE_BITMAP_SIZE_OVERFLOW")?;
        let Some(banks) = RawBuffer::try_new(buffers, device)? else {
            return Ok(None);
        };
        let Some(prefix) = RawBuffer::try_new(workspace.prefix, device)? else {
            return Ok(None);
        };
        let Some(scan_scratch) = RawBuffer::try_new(workspace.scratch(), device)? else {
            return Ok(None);
        };
        let active = if let Some(layout) = workspace.active {
            let Some(arena) = RawBuffer::try_new(layout.arena_bytes(), device)? else {
                return Ok(None);
            };
            let count = PinnedStatus::try_new(size_of::<u32>())?;
            Some(DenseActive {
                layout,
                arena,
                count,
            })
        } else {
            None
        };
        crate::generic_native::checked!(cudaMemsetAsync, unsafe {
            cudaMemsetAsync(banks.ptr, 0, banks.bytes, stream)
        })?;
        let dense = Self {
            fns,
            banks,
            bank_bytes,
            prefix,
            scan_scratch,
            parents: None,
            active,
            index: Cell::new(None),
            sparse_layers_indexed: Cell::new(0),
            sequential_layers_indexed: Cell::new(0),
            scanned_tiles: Cell::new(0),
        };
        if let Some(active) = &dense.active {
            crate::generic_native::checked!(cudaMemsetAsync, unsafe {
                cudaMemsetAsync(
                    active.arena.ptr,
                    0,
                    2 * active.layout.occupied_bytes,
                    stream,
                )
            })?;
            for bank in 0..2 {
                crate::generic_native::checked!(mgbfs_dense_bitmap_active_init_v2, unsafe {
                    (active.layout.fns.init)(
                        dense.bank(bank),
                        active.occupied(bank),
                        active.tiles(bank),
                        active.layout.capacity,
                        stream,
                    )
                })?;
            }
        }
        Ok(Some(dense))
    }

    pub(super) fn allocate_parents(&mut self, bytes: usize, device: i32) -> Result<()> {
        self.parents =
            Some(RawBuffer::try_new(bytes, device)?.ok_or("DENSE_BITMAP_PARENT_NO_VRAM")?);
        Ok(())
    }

    pub(super) fn counter_layout(rows: u64) -> SegmentLayout {
        SegmentLayout {
            rows_per_bank: rows.max(1),
            banks: 2,
            slots: 0,
            state_bytes: 0,
            position_bytes: 0,
            position_item_bytes: 0,
            device_bytes: SEGMENT_COUNTER_BYTES as u64,
        }
    }

    pub(super) fn bytes(&self) -> (usize, usize) {
        (
            2 * self.bank_bytes,
            self.prefix.bytes
                + self.scan_scratch.bytes
                + self
                    .active
                    .as_ref()
                    .map_or(0, |active| 2 * active.layout.header + active.arena.bytes)
                + self.parents.as_ref().map_or(0, |buffer| buffer.bytes),
        )
    }

    pub(super) fn bank(&self, bank: u32) -> *mut u64 {
        let header = self
            .active
            .as_ref()
            .map_or(0, |active| active.layout.header);
        self.banks
            .at((self.bank_bytes + header) * bank as usize + header)
    }

    pub(super) fn destination_kind(&self) -> u32 {
        if self.active.is_some() {
            u32::MAX
        } else {
            0
        }
    }

    pub(super) fn index_stats(&self) -> serde_json::Value {
        serde_json::json!({
            "capacity_tiles": self.active.as_ref().map_or(0, |active| active.layout.capacity),
            "sparse_layers": self.sparse_layers_indexed.get(),
            "sequential_layers": self.sequential_layers_indexed.get(),
            "scanned_tiles": self.scanned_tiles.get(),
        })
    }

    pub(super) fn seed(
        &self,
        visited: *mut u64,
        owner_len: u64,
        id: u64,
        count: *mut u64,
        stream: *mut c_void,
    ) -> Result<()> {
        if id >= owner_len {
            return Err("DENSE_BITMAP_SEED_RANGE".into());
        }
        let offset = usize::try_from(id / 64).map_err(|_| "DENSE_BITMAP_SEED_RANGE")?;
        let bit = 1u64 << (id % 64);
        let one = 1u64;
        for (target, value) in [(unsafe { visited.add(offset) }, &bit), (count, &one)] {
            crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                cudaMemcpyAsync(target.cast(), (value as *const u64).cast(), 8, 1, stream)
            })?;
        }
        if let Some(active) = &self.active {
            crate::generic_native::checked!(mgbfs_dense_bitmap_active_seed_v2, unsafe {
                (active.layout.fns.seed)(self.bank(0), id, stream)
            })?;
        } else {
            crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                cudaMemcpyAsync(
                    self.bank(0).add(offset).cast(),
                    (&bit as *const u64).cast(),
                    8,
                    1,
                    stream,
                )
            })?;
        }
        crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
            cudaStreamSynchronize(stream)
        })?;
        Ok(())
    }

    pub(super) fn clear(&self, bank: u32, owner_len: u64, stream: *mut c_void) -> Result<()> {
        if let Some(active) = &self.active {
            crate::generic_native::checked!(mgbfs_dense_bitmap_active_clear_v2, unsafe {
                (active.layout.fns.clear)(
                    self.bank(bank),
                    owner_len,
                    active.layout.capacity,
                    stream,
                )
            })?;
            return Ok(());
        }
        crate::generic_native::checked!(cudaMemsetAsync, unsafe {
            cudaMemsetAsync(self.bank(bank).cast(), 0, self.bank_bytes, stream)
        })?;
        Ok(())
    }

    fn active_count_ptr(&self, bank: u32, active: &DenseActive) -> *const c_void {
        unsafe {
            self.bank(bank)
                .cast::<u8>()
                .sub(active.layout.header)
                .cast()
        }
    }

    // Called before the existing layer-maintenance stream wait. The pinned
    // scalar is read by index only after that stream is known to have drained.
    pub(super) fn stage_count(&self, bank: u32, stream: *mut c_void) -> Result<()> {
        if let Some(active) = &self.active {
            if let Some(host) = &active.count {
                crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                    cudaMemcpyAsync(
                        host.ptr.cast(),
                        self.active_count_ptr(bank, active),
                        size_of::<u32>(),
                        2,
                        stream,
                    )
                })?;
            }
        }
        Ok(())
    }

    pub(super) fn index(
        &self,
        range: Range,
        owner_len: u64,
        staged: bool,
        stream: *mut c_void,
    ) -> Result<()> {
        let mut indexed = 0;
        if let Some(active) = &self.active {
            let count = match (staged, &active.count) {
                (true, Some(host)) => unsafe { *host.ptr },
                _ => {
                    let mut count = 0u32;
                    crate::generic_native::checked!(cudaMemcpy, unsafe {
                        cudaMemcpy(
                            (&mut count as *mut u32).cast(),
                            self.active_count_ptr(range.bank, active),
                            size_of::<u32>(),
                            2,
                        )
                    })?;
                    count
                }
            };
            if count == 0 || u64::from(count) > range.end - range.begin {
                return Err("DENSE_BITMAP_ACTIVE_TILE_COUNT".into());
            }
            if count < active.layout.capacity {
                crate::generic_native::checked!(mgbfs_dense_bitmap_active_prefix_v2, unsafe {
                    (active.layout.fns.prefix)(
                        self.bank(range.bank),
                        owner_len,
                        active.tiles(range.bank),
                        self.sorted_tiles(active),
                        count,
                        self.prefix.ptr.cast(),
                        self.scan_scratch.ptr,
                        self.scan_scratch.bytes,
                        stream,
                    )
                })?;
                indexed = count;
            }
        }
        if indexed == 0 {
            crate::generic_native::checked!(mgbfs_dense_bitmap_prefix_v1, unsafe {
                (self.fns.prefix)(
                    self.bank(range.bank),
                    owner_len,
                    self.prefix.ptr.cast(),
                    self.scan_scratch.ptr,
                    self.scan_scratch.bytes,
                    stream,
                )
            })?;
        }
        self.index.set(Some((range.bank, indexed)));
        if staged {
            let counter = if indexed == 0 {
                &self.sequential_layers_indexed
            } else {
                &self.sparse_layers_indexed
            };
            counter.set(counter.get().saturating_add(1));
            let tiles = if indexed == 0 {
                owner_len.div_ceil(512)
            } else {
                u64::from(indexed)
            };
            self.scanned_tiles
                .set(self.scanned_tiles.get().saturating_add(tiles));
        }
        Ok(())
    }

    fn sorted_tiles(&self, active: &DenseActive) -> *mut u32 {
        active
            .arena
            .at(2 * (active.layout.occupied_bytes + active.layout.list_bytes()))
    }

    fn indexed_tiles(&self, bank: u32) -> Result<Option<(&DenseActive, u32)>> {
        match self.index.get() {
            Some((indexed_bank, 0)) if indexed_bank == bank => Ok(None),
            Some((indexed_bank, count)) if indexed_bank == bank => Ok(Some((
                self.active
                    .as_ref()
                    .ok_or("DENSE_BITMAP_ACTIVE_INDEX_MISSING")?,
                count,
            ))),
            _ => Err("DENSE_BITMAP_INDEX_BANK".into()),
        }
    }

    fn materialize(
        &self,
        bitmap: &BitmapState,
        world: u32,
        bank: u32,
        start: u64,
        rows: u32,
        state_bytes: u32,
        target: *mut c_void,
        error: *mut u32,
        stream: *mut c_void,
    ) -> Result<()> {
        match self.indexed_tiles(bank)? {
            Some((active, count)) => {
                crate::generic_native::checked!(
                    mgbfs_dense_bitmap_active_materialize_v2,
                    unsafe {
                        (active.layout.fns.materialize)(
                            self.bank(bank),
                            bitmap.owner_len,
                            self.prefix.ptr.cast(),
                            self.sorted_tiles(active),
                            count,
                            start,
                            rows,
                            bitmap.domain,
                            world,
                            bitmap.owner,
                            bitmap.owner_page,
                            bitmap.owner_boundary,
                            state_bytes,
                            target,
                            error,
                            stream,
                        )
                    }
                )?;
            }
            None => {
                crate::generic_native::checked!(mgbfs_dense_bitmap_materialize_v1, unsafe {
                    (self.fns.materialize)(
                        self.bank(bank),
                        bitmap.owner_len,
                        self.prefix.ptr.cast(),
                        start,
                        rows,
                        bitmap.domain,
                        world,
                        bitmap.owner,
                        bitmap.owner_page,
                        bitmap.owner_boundary,
                        state_bytes,
                        target,
                        error,
                        stream,
                    )
                })?;
            }
        }
        Ok(())
    }

    pub(super) fn select_locals(
        &self,
        bitmap: &BitmapState,
        bank: u32,
        start: u64,
        rows: u32,
        error: *mut u32,
        stream: *mut c_void,
    ) -> Result<*const u64> {
        let parents = self
            .parents
            .as_ref()
            .ok_or("DENSE_BITMAP_PARENT_WORKSPACE")?;
        if u64::from(rows) * size_of::<u64>() as u64 > parents.bytes as u64 {
            return Err("DENSE_BITMAP_PARENT_BOUND".into());
        }
        let locals = parents.ptr.cast();
        match self.indexed_tiles(bank)? {
            Some((active, count)) => {
                crate::generic_native::checked!(
                    mgbfs_dense_bitmap_active_select_local_v2,
                    unsafe {
                        (active.layout.fns.select_locals)(
                            self.bank(bank),
                            bitmap.owner_len,
                            self.prefix.ptr.cast(),
                            self.sorted_tiles(active),
                            count,
                            start,
                            rows,
                            locals,
                            error,
                            stream,
                        )
                    }
                )?;
            }
            None => {
                let select = self
                    .fns
                    .select_locals
                    .ok_or("DENSE_BITMAP_LOCAL_SELECT_ABI_MISSING")?;
                crate::generic_native::checked!(mgbfs_dense_bitmap_select_local_v1, unsafe {
                    select(
                        self.bank(bank),
                        bitmap.owner_len,
                        self.prefix.ptr.cast(),
                        start,
                        rows,
                        locals,
                        error,
                        stream,
                    )
                })?;
            }
        }
        Ok(locals.cast_const())
    }

    pub(super) fn parents(
        &self,
        bitmap: &BitmapState,
        world: u32,
        bank: u32,
        start: u64,
        rows: u32,
        state_bytes: u32,
        error: *mut u32,
        stream: *mut c_void,
    ) -> Result<*const u8> {
        let parents = self
            .parents
            .as_ref()
            .ok_or("DENSE_BITMAP_PARENT_WORKSPACE")?;
        let bytes = if state_bytes == 0 {
            8
        } else {
            bitmap.domain.elements * state_bytes
        };
        if u64::from(rows) * u64::from(bytes) > parents.bytes as u64 {
            return Err("DENSE_BITMAP_PARENT_BOUND".into());
        }
        self.materialize(
            bitmap,
            world,
            bank,
            start,
            rows,
            state_bytes,
            parents.ptr,
            error,
            stream,
        )?;
        Ok(parents.ptr.cast())
    }

    pub(super) fn sample(
        &self,
        bitmap: &BitmapState,
        world: u32,
        ranges: &[Range],
        limit: u32,
        device: i32,
        stream: *mut c_void,
    ) -> Result<Vec<Vec<i64>>> {
        let Some(range) = ranges.first() else {
            return Ok(vec![]);
        };
        let count = (range.end - range.begin).min(u64::from(limit)) as u32;
        if count == 0 {
            return Ok(vec![]);
        }
        let width = bitmap.domain.elements as usize;
        let words = (count as usize)
            .checked_mul(width)
            .ok_or("DENSE_BITMAP_SAMPLE_SIZE")?;
        let bytes = words.checked_mul(8).ok_or("DENSE_BITMAP_SAMPLE_SIZE")?;
        let output = Buffer::new(bytes, device)?;
        let error = Buffer::new(4, device)?;
        self.index(*range, bitmap.owner_len, false, stream)?;
        self.sample_indexed(bitmap, world, *range, count, &output, &error, stream)
    }

    fn sample_indexed(
        &self,
        bitmap: &BitmapState,
        world: u32,
        range: Range,
        count: u32,
        output: &Buffer,
        error: &Buffer,
        stream: *mut c_void,
    ) -> Result<Vec<Vec<i64>>> {
        let width = bitmap.domain.elements as usize;
        let words = count as usize * width;
        let bytes = words * size_of::<i64>();
        if bytes > output.bytes {
            return Err("DENSE_BITMAP_SAMPLE_SIZE".into());
        }
        crate::generic_native::checked!(cudaMemsetAsync, unsafe {
            cudaMemsetAsync(error.ptr, 0, 4, stream)
        })?;
        self.materialize(
            bitmap,
            world,
            range.bank,
            range.begin,
            count,
            8,
            output.ptr,
            error.ptr.cast(),
            stream,
        )?;
        crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
            cudaStreamSynchronize(stream)
        })?;
        let mut status = 0u32;
        crate::generic_native::checked!(cudaMemcpy, unsafe {
            cudaMemcpy((&mut status as *mut u32).cast(), error.ptr, 4, 2)
        })?;
        if status != 0 {
            return Err(format!("DENSE_BITMAP_SAMPLE_STATUS_{status}"));
        }
        let mut values = vec![0i64; words];
        crate::generic_native::checked!(cudaMemcpy, unsafe {
            cudaMemcpy(values.as_mut_ptr().cast(), output.ptr, bytes, 2)
        })?;
        Ok((0..count as usize)
            .map(|row| {
                (0..width)
                    .map(|e| values[e * count as usize + row])
                    .collect()
            })
            .collect())
    }

    pub(super) fn visit_archive_states(
        &self,
        bitmap: &BitmapState,
        world: u32,
        range: Range,
        chunk_rows: u32,
        device: i32,
        stream: *mut c_void,
        emit: &mut dyn FnMut(&[Vec<i64>]) -> Result<()>,
    ) -> Result<()> {
        let chunk_rows = u64::from(chunk_rows).min(range.end - range.begin);
        if chunk_rows == 0 {
            return Ok(());
        }
        let output = Buffer::new(
            chunk_rows as usize * bitmap.domain.elements as usize * size_of::<i64>(),
            device,
        )?;
        let error = Buffer::new(4, device)?;
        self.index(range, bitmap.owner_len, false, stream)?;
        let mut cursor = range;
        while cursor.begin < cursor.end {
            let count = (cursor.end - cursor.begin).min(chunk_rows) as u32;
            let states = self.sample_indexed(bitmap, world, cursor, count, &output, &error, stream)?;
            emit(&states)?;
            cursor.begin += u64::from(count);
        }
        Ok(())
    }
}

impl SegmentedDistributedBfs {
    pub(super) fn route_parents(
        &self,
        range: Range,
        cursor: u64,
        count: u32,
        error: *mut u32,
        stream: *mut c_void,
    ) -> Result<(*const u8, u64)> {
        let state_bytes = self.plan.state_bytes;
        if let Some(bitmap) = &self.bitmap {
            if let Some(dense) = &bitmap.dense {
                let width = if self.pack4.is_some() { 0 } else { state_bytes };
                let source = dense.parents(
                    bitmap,
                    self.plan.world,
                    range.bank,
                    cursor,
                    count,
                    width,
                    error,
                    stream,
                )?;
                return Ok((source, u64::from(count)));
            }
        }
        let segment = self.packet_parent_segment(range);
        let stride = segment
            .desc
            .capacity
            .checked_mul(u64::from(segment.desc.banks))
            .ok_or("SEGMENTED_PARENT_OFFSET")?;
        let element = u64::from(range.bank)
            .checked_mul(segment.desc.capacity)
            .and_then(|base| base.checked_add(cursor))
            .ok_or("SEGMENTED_PARENT_OFFSET")?;
        let word_bytes = if self.pack4.is_some() {
            8
        } else {
            u64::from(state_bytes)
        };
        let offset = element
            .checked_mul(word_bytes)
            .and_then(|value| usize::try_from(value).ok())
            .ok_or("SEGMENTED_PARENT_OFFSET")?;
        Ok((
            unsafe { segment.desc.states.cast::<u8>().add(offset) },
            stride,
        ))
    }
}
