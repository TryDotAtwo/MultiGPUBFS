//! General CayleyPy exact GPU engine. The visited arena is mandatory for
//! directed actions. Specialized compact SHARD_AB remains a separate fast path.
//! No CPU generation/deduplication and no per-batch state readback.
use crate::generic_memory::GenericMemoryPlan;
use mgbfs_core::{
    graph_definition::{GraphAction, GraphDefinitionV2},
    Result,
};
use mgbfs_cuda::{
    ffi::*,
    generic_graph::*,
    native_owner::{cudaMemGetInfo, cudaSetDevice},
};
use std::{ffi::c_void, ptr};
pub(crate) fn check(code: i32) -> Result<()> {
    crate::native_fault::finish(code)
}

macro_rules! checked {
    ($call:ident, $expression:expr) => {{
        $crate::native_fault::begin(stringify!($call), file!(), line!());
        let code = $expression;
        $crate::native_fault::finish(code)
    }};
}
pub(crate) use checked;

pub(crate) struct Buffer {
    pub(crate) ptr: *mut c_void,
    pub(crate) bytes: usize,
    pub(crate) device: i32,
}
impl Buffer {
    pub(crate) fn new(bytes: usize, device: i32) -> Result<Self> {
        crate::session_cache::generic_buffer_request(bytes)?;
        let p = if let Some(cached) = crate::session_cache::buffer_take(bytes.max(1)) {
            cached
        } else if let Some(pooled) = crate::generic_pool::allocate(bytes.max(1))? {
            pooled
        } else {
            let mut fresh = ptr::null_mut();
            crate::generic_native::checked!(cudaMalloc, unsafe {
                cudaMalloc(&mut fresh, bytes.max(1))
            })?;
            fresh
        };
        let allocation = Self {
            ptr: p,
            bytes,
            device,
        };
        crate::session_cache::csr_allocation(p, bytes.max(1))?;
        Ok(allocation)
    }
    pub(crate) fn upload<T>(&self, data: &[T]) -> Result<()> {
        let bytes = std::mem::size_of_val(data);
        if bytes > self.bytes {
            return Err("GENERIC_UPLOAD_BOUNDS".into());
        }
        crate::generic_native::checked!(cudaMemcpy, unsafe {
            cudaMemcpy(self.ptr, data.as_ptr().cast(), bytes, 1)
        })
    }
    pub(crate) fn at<T>(&self, offset: usize) -> *mut T {
        unsafe { self.ptr.cast::<u8>().add(offset).cast() }
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        crate::session_cache::csr_allocation_released(self.ptr);
        unsafe {
            cudaSetDevice(self.device);
            if !crate::session_cache::generic_buffer_put(self.ptr, self.bytes.max(1)) {
                if crate::generic_pool::before_free().is_ok()
                    && !crate::generic_pool::release(self.ptr)
                {
                    cudaFree(self.ptr);
                }
            }
        }
    }
}
pub(crate) struct Stream {
    pub(crate) ptr: *mut c_void,
    pub(crate) device: i32,
}
impl Stream {
    pub(crate) fn new(device: i32) -> Result<Self> {
        let mut p = crate::session_cache::stream_take(device).unwrap_or(ptr::null_mut());
        if p.is_null() {
            crate::generic_native::checked!(cudaStreamCreateWithFlags, unsafe {
                cudaStreamCreateWithFlags(&mut p, 1)
            })?;
        }
        Ok(Self { ptr: p, device })
    }
}
impl Drop for Stream {
    fn drop(&mut self) {
        unsafe {
            cudaSetDevice(self.device);
            let status = cudaStreamSynchronize(self.ptr);
            if status != 0 || !crate::session_cache::stream_put(self.ptr, self.device) {
                cudaStreamDestroy(self.ptr);
            }
        }
    }
}
#[derive(Debug, PartialEq, Eq)]
pub enum GenericAdvance {
    Layer { count: u32 },
    Complete,
    Resource { fatal: u32 },
}
pub struct GenericNativeBfs {
    pub(crate) device: i32,
    pub(crate) stream: Stream,
    pub(crate) plan: GenericMemoryPlan,
    pub(crate) kind: u32,
    pub(crate) rows: u32,
    pub(crate) cols: u32,
    pub(crate) generators: u32,
    pub(crate) count: u32,
    pub(crate) seed: u64,
    pub(crate) hash_bits: u32,
    pub(crate) terminal: bool,
    pub(crate) visited_used: u32,
    pub(crate) arena_stride: u32,
    pub(crate) readout_capacity: u32,
    pub(crate) current_start: u32,
    pub(crate) previous: Option<(u32, u32)>,
    pub(crate) visited: Buffer,
    pub(crate) parents: Buffer,
    pub(crate) front: Buffer,
    pub(crate) future: Buffer,
    pub(crate) slots: Buffer,
    pub(crate) control: Buffer,
    pub(crate) perms: Buffer,
    pub(crate) matrices: Buffer,
    pub(crate) moduli: Buffer,
}
impl GenericNativeBfs {
    pub fn automatic_plan(graph: &GraphDefinitionV2, device: u32) -> Result<GenericMemoryPlan> {
        graph.validate()?;
        let ordinal = i32::try_from(device).map_err(|_| "GENERIC_DEVICE_ORDINAL")?;
        crate::generic_native::checked!(cudaSetDevice, unsafe { cudaSetDevice(ordinal) })?;
        let mut free = 0;
        let mut total = 0;
        crate::generic_native::checked!(cudaMemGetInfo, unsafe {
            cudaMemGetInfo(&mut free, &mut total)
        })?;
        let elements = u32::try_from(graph.start.len()).map_err(|_| "GENERIC_STATE_WIDTH")?;
        GenericMemoryPlan::automatic_storage(
            elements,
            free as u64,
            crate::generic_memory::state_space_bound(graph),
            crate::generic_memory::preferred_state_bytes(graph),
        )
    }
    pub fn new(
        graph: &GraphDefinitionV2,
        device: u32,
        plan: GenericMemoryPlan,
        seed: u64,
        hash_bits: u32,
    ) -> Result<Self> {
        Self::new_internal(
            Some(graph),
            device,
            plan,
            seed,
            hash_bits,
            true,
            false,
            true,
        )
    }
    pub(crate) fn new_unseeded(
        graph: &GraphDefinitionV2,
        device: u32,
        plan: GenericMemoryPlan,
        seed: u64,
        hash_bits: u32,
    ) -> Result<Self> {
        Self::new_internal(
            Some(graph),
            device,
            plan,
            seed,
            hash_bits,
            false,
            false,
            true,
        )
    }
    pub(crate) fn new_unseeded_rolling(
        graph: &GraphDefinitionV2,
        device: u32,
        plan: GenericMemoryPlan,
        seed: u64,
        hash_bits: u32,
    ) -> Result<Self> {
        Self::new_internal(
            Some(graph),
            device,
            plan,
            seed,
            hash_bits,
            false,
            true,
            true,
        )
    }
    pub(crate) fn new_unseeded_sorted(
        graph: &GraphDefinitionV2,
        device: u32,
        plan: GenericMemoryPlan,
        seed: u64,
        hash_bits: u32,
        rolling: bool,
    ) -> Result<Self> {
        Self::new_internal(
            Some(graph),
            device,
            plan,
            seed,
            hash_bits,
            false,
            rolling,
            false,
        )
    }
    pub(crate) fn new_rank_buffer_base(device: u32, plan: GenericMemoryPlan) -> Result<Self> {
        if (plan.elements, plan.state_bytes, plan.capacity) != (1, 8, 1) {
            return Err("GENERIC_RANK_BUFFER_BASE_SHAPE".into());
        }
        // This base contributes shared device and stream resources. Explicit ranks
        // are seeded and routed by the segmented arena, with no uploaded action.
        let mut base = Self::new_internal(None, device, plan, 0, 64, false, false, false)?;
        base.terminal = true;
        Ok(base)
    }
    pub(crate) fn new_coordinate_buffer_base(
        device: u32,
        plan: GenericMemoryPlan,
        generators: u32,
    ) -> Result<Self> {
        if plan.capacity != 1
            || plan.state_bytes != 1
            || !(1..=24).contains(&plan.elements)
            || generators == 0
            || generators >= 0x7fff_ffff
        {
            return Err("AFFINE_PACKED_BASE_SHAPE".into());
        }
        // Only shared CUDA resources and tiny buffers. The immutable compiled
        // coordinate program supplies actions; original matrices are not uploaded.
        let mut base = Self::new_internal(None, device, plan, 0, 64, false, false, false)?;
        base.generators = generators;
        base.terminal = true;
        Ok(base)
    }
    fn new_internal(
        graph: Option<&GraphDefinitionV2>,
        device: u32,
        plan: GenericMemoryPlan,
        seed: u64,
        hash_bits: u32,
        seed_table: bool,
        rolling: bool,
        hashed: bool,
    ) -> Result<Self> {
        if hash_bits > 64 {
            return Err("GENERIC_GRAPH_PLAN".into());
        }
        if let Some(graph) = graph {
            graph.validate()?;
            if plan.elements as usize != graph.start.len() {
                return Err("GENERIC_GRAPH_PLAN".into());
            }
            if plan.state_bytes == 1 && crate::generic_memory::preferred_state_bytes(graph) != 1 {
                return Err("GENERIC_COMPACT_ALPHABET".into());
            }
        }
        // Recompute the public plan contract before admitting any allocation.
        let checked =
            GenericMemoryPlan::with_storage(plan.elements, plan.capacity, plan.state_bytes)?;
        if checked.table_slots != plan.table_slots
            || checked.device_bytes != plan.device_bytes
            || plan.batch == 0
            || plan.batch > plan.capacity
        {
            return Err("GENERIC_PLAN_MUTATED".into());
        }
        let device = i32::try_from(device).map_err(|_| "GENERIC_DEVICE_ORDINAL")?;
        crate::generic_native::checked!(cudaSetDevice, unsafe { cudaSetDevice(device) })?;
        #[cfg(target_os = "linux")]
        crate::cuda_loading::verify_driver_before_allocations()?;
        let (kind, rows, cols, ps, ms, mods) = match graph.map(|graph| &graph.action) {
            Some(GraphAction::Permutation { degree, generators }) => (
                0,
                *degree,
                1,
                generators.iter().flatten().copied().collect::<Vec<u32>>(),
                vec![],
                vec![],
            ),
            Some(GraphAction::Matrix {
                rows,
                cols,
                generators,
            }) => (
                1,
                *rows,
                *cols,
                vec![],
                generators
                    .iter()
                    .flat_map(|g| g.matrix.iter().copied())
                    .collect::<Vec<i64>>(),
                generators.iter().map(|g| g.modulo).collect::<Vec<u32>>(),
            ),
            None => (0, 1, 1, vec![], vec![], vec![]),
        };
        let generators = u32::try_from(graph.map_or(1, GraphDefinitionV2::generator_count))
            .map_err(|_| "GENERIC_GENERATOR_COUNT")?;
        if generators == 0 || generators >= 0x7fff_ffff {
            return Err("GENERIC_GENERATOR_COUNT".into());
        }
        let width = plan.elements as usize;
        let cap = plan.capacity as usize;
        let state_bytes = plan.state_bytes as usize;
        let stream = Stream::new(device)?;
        let arena_stride = if rolling {
            plan.capacity
                .checked_mul(3)
                .ok_or("GENERIC_ROLLING_STRIDE")?
        } else {
            plan.capacity
        };
        let table_slots = if !hashed {
            0
        } else if rolling {
            u64::from(plan.capacity)
                .checked_mul(6)
                .and_then(u64::checked_next_power_of_two)
                .ok_or("GENERIC_ROLLING_TABLE")?
        } else {
            plan.table_slots
        };
        let visited = Buffer::new(width * arena_stride as usize * state_bytes, device)?;
        let readout_capacity = if rolling {
            plan.capacity.min(1000)
        } else if !seed_table && hashed && crate::generic_memory::nearest_direct_rows() {
            1
        } else {
            plan.capacity
        };
        let parents = Buffer::new(width * readout_capacity as usize * state_bytes, device)?;
        let front = Buffer::new(cap * 4, device)?;
        let future = Buffer::new(cap * 4, device)?;
        let slots = Buffer::new(table_slots as usize * 8, device)?;
        let control = Buffer::new(24, device)?;
        let perms = Buffer::new(ps.len() * 4, device)?;
        perms.upload(&ps)?;
        let matrices = Buffer::new(ms.len() * 8, device)?;
        matrices.upload(&ms)?;
        let moduli = Buffer::new(mods.len() * 4, device)?;
        moduli.upload(&mods)?;
        front.upload(&[0u32])?;
        control.upload(&[1u32, 0, 0, 0, 0, 0])?;
        let start = graph.map_or(&[][..], |graph| graph.start.as_slice());
        for (e, value) in start.iter().enumerate() {
            let byte = *value as u8;
            let source = if state_bytes == 1 {
                (&byte as *const u8).cast()
            } else {
                (value as *const i64).cast()
            };
            crate::generic_native::checked!(cudaMemcpy, unsafe {
                cudaMemcpy(
                    visited.at::<c_void>(e * arena_stride as usize * state_bytes),
                    source,
                    state_bytes,
                    1,
                )
            })?;
        }
        if seed_table {
            crate::generic_native::checked!(cudaMemsetAsync, unsafe {
                cudaMemsetAsync(slots.ptr, 255, slots.bytes, stream.ptr)
            })?;
            crate::generic_native::checked!(mgbfs_generic_seed_storage, unsafe {
                mgbfs_generic_seed_storage(
                    plan.state_bytes,
                    plan.elements,
                    visited.ptr.cast(),
                    plan.capacity,
                    1,
                    slots.ptr.cast(),
                    plan.table_slots,
                    seed,
                    hash_bits,
                    control.at(8),
                    stream.ptr,
                )
            })?;
            crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                cudaStreamSynchronize(stream.ptr)
            })?;
        }
        Ok(Self {
            device,
            stream,
            plan,
            kind,
            rows,
            cols,
            generators,
            visited,
            parents,
            front,
            future,
            slots,
            arena_stride,
            readout_capacity,
            control,
            perms,
            matrices,
            moduli,
            count: 1,
            seed,
            hash_bits,
            terminal: false,
            visited_used: 1,
            current_start: 0,
            previous: None,
        })
    }
    fn read_soa(&self, count: u32) -> Result<Vec<i64>> {
        let length = count as usize * self.plan.elements as usize;
        if self.plan.state_bytes == 1 {
            let mut raw = vec![0u8; length];
            crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                cudaMemcpyAsync(
                    raw.as_mut_ptr().cast(),
                    self.parents.ptr,
                    length,
                    2,
                    self.stream.ptr,
                )
            })?;
            crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                cudaStreamSynchronize(self.stream.ptr)
            })?;
            Ok(raw.into_iter().map(i64::from).collect())
        } else {
            let mut raw = vec![0i64; length];
            crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                cudaMemcpyAsync(
                    raw.as_mut_ptr().cast(),
                    self.parents.ptr,
                    length * 8,
                    2,
                    self.stream.ptr,
                )
            })?;
            crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                cudaStreamSynchronize(self.stream.ptr)
            })?;
            Ok(raw)
        }
    }
    pub fn stop(&mut self) {
        self.terminal = true;
    }
    pub fn frontier_len(&self) -> u32 {
        self.count
    }
    pub fn advance(&mut self) -> Result<GenericAdvance> {
        self.advance_inner(None)
    }
    pub(crate) fn advance_with_checkpoint(
        &mut self,
        checkpoint: &dyn Fn() -> Result<()>,
    ) -> Result<GenericAdvance> {
        self.advance_inner(Some(checkpoint))
    }
    fn gather_parents(&self, begin: u32, count: u32) -> Result<()> {
        crate::generic_native::checked!(mgbfs_generic_gather_storage, unsafe {
            mgbfs_generic_gather_storage(
                self.plan.state_bytes,
                self.plan.elements,
                self.visited.ptr.cast(),
                self.arena_stride,
                self.front.at(begin as usize * 4),
                count,
                self.parents
                    .at(begin as usize * self.plan.state_bytes as usize),
                self.plan.capacity,
                self.stream.ptr,
            )
        })
    }
    fn advance_state(&self) -> Result<[u32; 3]> {
        let s = self.stream.ptr;
        let mut state = [0u32; 3];
        let copied = crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
            cudaMemcpyAsync(
                state.as_mut_ptr().cast(),
                self.control.ptr,
                std::mem::size_of_val(&state),
                2,
                s,
            )
        });
        let drained = crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
            cudaStreamSynchronize(s)
        });
        copied.and(drained)?;
        Ok(state)
    }
    fn advance_inner(
        &mut self,
        checkpoint: Option<&dyn Fn() -> Result<()>>,
    ) -> Result<GenericAdvance> {
        if self.terminal {
            return Err("GENERIC_TERMINAL_ARENA".into());
        }
        if let Some(checkpoint) = checkpoint {
            checkpoint()?;
        }
        crate::generic_native::checked!(cudaSetDevice, unsafe { cudaSetDevice(self.device) })?;
        let s = self.stream.ptr;
        self.terminal = true;
        let mut batch = self.plan.batch.min(0x7fff_fffe / self.generators);
        if batch == 0 {
            return Err("GENERIC_BATCH_CAPACITY".into());
        }
        if checkpoint.is_some() {
            // Limit every cancellable wave independently of the layer size. A single
            // parent is the smallest work unit supported by the expansion ABI.
            batch = batch.min(((1 << 16) / self.generators).max(1));
        } else {
            self.gather_parents(0, self.count)?;
        }
        crate::generic_native::checked!(cudaMemsetAsync, unsafe {
            cudaMemsetAsync(self.control.at::<c_void>(4), 0, 4, s)
        })?;
        let mut state = [0u32; 3];
        let mut begin = 0;
        while begin < self.count {
            let count = batch.min(self.count - begin);
            if checkpoint.is_some() {
                self.gather_parents(begin, count)?;
            }
            crate::generic_native::checked!(mgbfs_generic_expand_storage, unsafe {
                mgbfs_generic_expand_storage(
                    self.plan.state_bytes,
                    self.kind,
                    self.plan.elements,
                    self.rows,
                    self.cols,
                    self.generators,
                    self.parents
                        .at::<i64>(begin as usize * self.plan.state_bytes as usize),
                    count,
                    self.plan.capacity,
                    self.perms.ptr.cast(),
                    self.matrices.ptr.cast(),
                    self.moduli.ptr.cast(),
                    self.slots.ptr.cast(),
                    self.plan.table_slots,
                    self.visited.ptr.cast(),
                    self.arena_stride,
                    self.control.at(0),
                    self.future.ptr.cast(),
                    self.plan.capacity,
                    self.control.at(4),
                    self.seed,
                    self.hash_bits,
                    self.control.at(8),
                    s,
                )
            })?;
            begin += count;
            if let Some(checkpoint) = checkpoint {
                state = self.advance_state()?;
                if state[2] & !7 == 0 {
                    checkpoint()?;
                }
                if state[2] != 0 {
                    break;
                }
            }
        }
        // Ordinary traversal keeps its single readback at the layer boundary.
        if checkpoint.is_none() {
            state = self.advance_state()?;
        }
        if state[2] != 0 {
            return Ok(GenericAdvance::Resource { fatal: state[2] });
        }
        if state[1] == 0 {
            return Ok(GenericAdvance::Complete);
        }
        if state[1] > self.plan.capacity {
            return Err("GENERIC_COUNT_BOUNDS".into());
        }
        self.previous = Some((self.current_start, self.count));
        self.current_start = self.visited_used;
        self.visited_used = state[0];
        std::mem::swap(&mut self.front, &mut self.future);
        self.count = state[1];
        self.terminal = false;
        Ok(GenericAdvance::Layer { count: self.count })
    }
    /// Compact output keeps the previous layer only when it is strictly <1000.
    /// Retained all-visited rows allow this without any hot-path state copies.
    pub fn previous_small_sample(&mut self) -> Result<Vec<Vec<i64>>> {
        if !self.terminal {
            return Err("GENERIC_PREVIOUS_REQUIRES_TERMINAL".into());
        }
        let (start, count) = match self.previous {
            Some(pair) if pair.1 < 1000 => pair,
            _ => return Ok(vec![]),
        };
        crate::generic_native::checked!(cudaSetDevice, unsafe { cudaSetDevice(self.device) })?;
        let indices = (start..start + count).collect::<Vec<u32>>();
        self.future.upload(&indices)?;
        crate::generic_native::checked!(mgbfs_generic_gather_storage, unsafe {
            mgbfs_generic_gather_storage(
                self.plan.state_bytes,
                self.plan.elements,
                self.visited.ptr.cast(),
                self.arena_stride,
                self.future.ptr.cast(),
                count,
                self.parents.ptr.cast(),
                count,
                self.stream.ptr,
            )
        })?;
        let soa = self.read_soa(count)?;
        Ok((0..count as usize)
            .map(|i| {
                (0..self.plan.elements as usize)
                    .map(|e| soa[e * count as usize + i])
                    .collect()
            })
            .collect())
    }
    /// Terminal/sample readout. No state copies occur in advance().
    pub fn sample(&mut self, limit: u32) -> Result<Vec<Vec<i64>>> {
        crate::generic_native::checked!(cudaSetDevice, unsafe { cudaSetDevice(self.device) })?;
        let count = limit.min(self.count).min(self.readout_capacity);
        if count == 0 {
            return Ok(vec![]);
        }
        crate::generic_native::checked!(mgbfs_generic_gather_storage, unsafe {
            mgbfs_generic_gather_storage(
                self.plan.state_bytes,
                self.plan.elements,
                self.visited.ptr.cast(),
                self.arena_stride,
                self.front.ptr.cast(),
                count,
                self.parents.ptr.cast(),
                count,
                self.stream.ptr,
            )
        })?;
        let soa = self.read_soa(count)?;
        Ok((0..count as usize)
            .map(|i| {
                (0..self.plan.elements as usize)
                    .map(|e| soa[e * count as usize + i])
                    .collect()
            })
            .collect())
    }
}
