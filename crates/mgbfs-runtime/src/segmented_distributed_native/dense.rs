//! Two ranked frontier bitmaps and bounded expansion scratch for the stock scheduler.

use super::{
    BitmapDeviceDomain, BitmapPacketOwnerFn, BitmapState, PinnedStatus, Range, RawBuffer,
    SegmentLayout, SegmentedDistributedBfs, SEGMENT_COUNTER_BYTES,
};
use crate::dense_index::{prefer_pages, ACTIVE_PAGE_TILES};
use crate::generic_native::Buffer;
use crate::permutation_bitmap::{mixed_predecessor_peers, BitmapPartition, PositionOrbitDomain};
use crate::segmented_strategy::{
    balanced_interval_owner_id, BitmapOwnerCopy, DenseArchiveLayout, DenseOwnerGenerationRates,
    DenseOwnerPipelineTimes, DENSE_ARCHIVE_MODE,
};
use mgbfs_core::Result;
use mgbfs_cuda::ffi::{cudaMemcpy, cudaMemcpyAsync, cudaMemsetAsync, cudaStreamSynchronize};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::mem::size_of;
use std::time::Instant;

pub(super) const MIXED_RANK_INTERVAL_LAYOUT: u32 = 1 << 29;
pub(super) const WEIGHTED_RANK_INTERVAL_LAYOUT: u32 = 1 << 28;
pub(super) const RANK_INTERVAL_LAYOUT: u32 = 1 << 30;

pub(super) fn owner_swap_depths() -> Vec<u64> {
    let mut depths = std::env::var("MGBFS_SEGMENT_TEST_DENSE_OWNER_SWAP_DEPTH")
        .ok()
        .and_then(|value| {
            value
                .split(',')
                .map(str::parse::<u64>)
                .collect::<std::result::Result<Vec<_>, _>>()
                .ok()
        })
        .unwrap_or_default();
    depths.retain(|&depth| depth != 0);
    depths.sort_unstable();
    depths.dedup();
    depths
}

pub(super) fn adaptive_owner_swap() -> bool {
    std::env::var("MGBFS_SEGMENT_DENSE_OWNER_ADAPT").as_deref() == Ok("1")
}

pub(super) fn owner_pipeline_policy() -> bool {
    std::env::var("MGBFS_SEGMENT_DENSE_OWNER_POLICY").as_deref() != Ok("producer")
}

pub(super) fn owner_boundary_gather() -> Option<PullGather> {
    let gather = symbol(b"mgbfs_nccl_all_gather_words_v1\0");
    (!gather.is_null()).then(|| unsafe { std::mem::transmute::<*mut c_void, PullGather>(gather) })
}

pub(super) fn active_index_requested() -> bool {
    std::env::var("MGBFS_BITMAP_DENSE_ACTIVE_INDEX").as_deref() != Ok("0")
}

/// Startup nanoseconds and nanoseconds per transferred bitmap word.
pub(super) fn owner_swap_link_cost() -> (u64, u64) {
    std::env::var("MGBFS_SEGMENT_DENSE_OWNER_LINK_NS")
        .ok()
        .and_then(|value| {
            let (startup, word) = value.split_once(',')?;
            Some((startup.parse().ok()?, word.parse::<u64>().ok()?.max(1)))
        })
        .unwrap_or((100_000, 8))
}

#[derive(Default)]
pub(super) struct OwnerMigrations {
    pub(super) generation_rates: DenseOwnerGenerationRates,
    pub(super) pipeline_times: DenseOwnerPipelineTimes,
    joint_rates: [Vec<u32>; 2],
    joint_status: Option<&'static str>,
    joint_delegation_saving_ns: Option<u64>,
    joint_decision_depth: Option<u64>,
    forced_depths: Vec<u64>,
    forced_preparations: Vec<ForcedOwnerPreparation>,
    next_decision_depth: u64,
    observed_cost_ns: BTreeMap<(usize, usize), u64>,
    rejected_pairs: BTreeSet<(usize, usize)>,
    memory_rejections: u64,
    depths: Vec<u64>,
    swap_pairs: Vec<(usize, usize)>,
    sent_bytes: u64,
    peak_staged_bytes: u64,
    seconds: f64,
    critical_ns: u64,
    first_estimate: Option<(u64, u64)>,
    first_cutover_timing: Option<OwnerCutoverTiming>,
}

#[derive(serde::Serialize)]
struct OwnerCutoverTiming {
    reused_committed_bank_counts: bool,
    entry_vote_ns: u64,
    prepare_ns: u64,
    prepare_vote_ns: u64,
    bank_sync_ns: u64,
    plane_exchange_rebuild_ns: u64,
    publish_ns: u64,
    install_retire_ns: u64,
    local_total_ns: u64,
}

fn elapsed_ns(start: Instant, end: Instant) -> u64 {
    end.duration_since(start)
        .as_nanos()
        .min(u128::from(u64::MAX)) as u64
}

#[derive(serde::Serialize)]
struct ForcedOwnerPreparation {
    depth: u64,
    required_bytes: Option<u64>,
    available_bytes: Option<u64>,
    local_outcome: &'static str,
    collective_outcome: &'static str,
}

impl OwnerMigrations {
    pub(super) fn new() -> Self {
        Self {
            forced_depths: owner_swap_depths(),
            ..Self::default()
        }
    }

    pub(super) fn record_generation_rates(&mut self, rates: Vec<u32>, joint: bool) {
        if joint {
            self.joint_rates[0] = std::mem::replace(&mut self.joint_rates[1], rates.clone());
        }
        self.generation_rates.record(rates);
    }

    pub(super) fn report(&self, report: &mut serde_json::Value, enabled: bool, map: &[u32]) {
        if let Some(status) = self.joint_status {
            report["dense_joint_adaptation_status"] = status.into();
            report["dense_joint_adaptation_model"] = "one-layer-whole-owner-heuristic-v1".into();
            report["dense_joint_adaptation_depth"] = serde_json::json!(self.joint_decision_depth);
            report["dense_joint_delegation_max_model_saving_ns"] =
                serde_json::json!(self.joint_delegation_saving_ns);
        }
        if enabled {
            report["dense_owner_adaptation_enabled"] = true.into();
            report["dense_owner_adaptation_cost_model"] = if owner_pipeline_policy() {
                "exposed-source-tail-v1"
            } else {
                "producer-eight-layer-v1"
            }
            .into();
            if owner_pipeline_policy() && owner_boundary_gather().is_none() {
                report["dense_owner_adaptation_dormant_reason"] =
                    "pipeline_boundary_abi_missing".into();
            }
        }
        if enabled || !self.forced_preparations.is_empty() {
            report["dense_owner_migration_memory_rejections"] = self.memory_rejections.into();
        }
        if !self.forced_preparations.is_empty() {
            report["dense_owner_migration_forced_preparations"] =
                serde_json::json!(self.forced_preparations);
        }
        if !self.depths.is_empty() || !self.forced_preparations.is_empty() {
            report["dense_owner_map"] = serde_json::json!(map);
            report["dense_owner_migration_sent_bytes"] = self.sent_bytes.into();
        }
        if let Some(&depth) = self.depths.first() {
            report["dense_owner_migrated_at"] = depth.into();
            report["dense_owner_migration_depths"] = serde_json::json!(self.depths);
            report["dense_owner_migration_pairs"] = serde_json::json!(self.swap_pairs);
            report["dense_owner_migration_staged_allocation_bytes"] = self.peak_staged_bytes.into();
            report["dense_owner_migration_seconds"] = self.seconds.into();
            report["dense_owner_migration_observed_critical_ns"] = self.critical_ns.into();
            report["dense_owner_migration_first_cutover_local"] =
                serde_json::json!(self.first_cutover_timing);
            if let Some((saving, cost)) = self.first_estimate {
                report["dense_owner_migration_estimated_saving_ns_per_layer"] = saving.into();
                report["dense_owner_migration_estimated_transfer_ns"] = cost.into();
            }
        }
    }
}

fn owner_swap_banks(current_bank: usize, current: u64, previous: u64) -> [u64; 3] {
    let mut banks = [0; 3];
    banks[current_bank] = current;
    banks[1 - current_bank] = previous;
    banks
}

#[cfg(test)]
#[test]
fn owner_swap_banks_preserve_depth_parity_and_empty_frontiers() {
    assert_eq!(owner_swap_banks(0, 29, 13), [29, 13, 0]);
    assert_eq!(owner_swap_banks(1, 29, 13), [13, 29, 0]);
    assert_eq!(owner_swap_banks(1, 0, 13), [13, 0, 0]);
}

fn next_owner_decision(depth: u64, cost: u128, saving_per_layer: u128) -> u64 {
    // At least two expansions must run with the new assignment. A slower
    // actual transfer can extend that wait beyond the original forecast.
    let layers = cost.div_ceil(saving_per_layer.max(1)).max(2);
    depth.saturating_add(u64::try_from(layers).unwrap_or(u64::MAX))
}

#[cfg(test)]
#[test]
fn next_owner_decision_includes_fresh_layers_and_transfer_payback() {
    assert_eq!(next_owner_decision(8, 0, 0), 10);
    assert_eq!(next_owner_decision(8, 90, 60), 10);
    assert_eq!(next_owner_decision(8, 481, 60), 17);
    assert_eq!(next_owner_decision(8, u128::MAX, 1), u64::MAX);
}

fn owner_swap_generation_forecast(
    saving_per_layer: u128,
    horizon: u64,
    unseen_ranks: u64,
    rate_difference: u32,
) -> u128 {
    if horizon == 0 {
        return 0;
    }
    // The current frontier is already visited. Every later frontier is
    // disjoint, and swapping two workers can save at most the difference
    // in their per-parent time from each remaining exact rank.
    let future_saving_cap = u128::from(unseen_ranks) * u128::from(rate_difference);
    let future_saving = saving_per_layer.saturating_mul(u128::from(horizon - 1));
    saving_per_layer.saturating_add(future_saving.min(future_saving_cap))
}

#[cfg(test)]
#[test]
fn owner_swap_forecast_cannot_reuse_a_large_frontier_near_exhaustion() {
    let saving_per_layer = 1_000_000;
    let transfer = 2_000_000;
    let horizon = 8;
    assert!(saving_per_layer * u128::from(horizon) > transfer);
    assert_eq!(
        owner_swap_generation_forecast(saving_per_layer, horizon, 7, 10),
        1_000_070
    );
    assert!(owner_swap_generation_forecast(saving_per_layer, horizon, 7, 10) < transfer);
    assert_eq!(
        owner_swap_generation_forecast(saving_per_layer, horizon, 700_000, 10),
        8_000_000
    );
    assert_eq!(
        owner_swap_generation_forecast(saving_per_layer, 1, 0, 10),
        saving_per_layer
    );
    assert_eq!(
        owner_swap_generation_forecast(saving_per_layer, 0, 700_000, 10),
        0
    );
}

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
    if suffix > width || world == 0 {
        return Err("BITMAP_OWNER_INTERVAL_RANK_RANGE".into());
    }
    let domain = crate::permutation_bitmap::MultisetDomain::new(state).map_err(str::to_owned)?;
    if domain.size() != total {
        return Err("BITMAP_OWNER_INTERVAL_RANK_RANGE".into());
    }
    let ordered: Vec<_> = state[width - suffix..]
        .iter()
        .rev()
        .chain(&state[..width - suffix])
        .copied()
        .collect();
    let rank = domain.rank(&ordered).map_err(str::to_owned)?;
    balanced_interval_owner_id(rank, world, total)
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

pub(crate) fn weighted_adjacent_domain(
    graph: &mgbfs_core::graph_definition::GraphDefinitionV2,
) -> Option<u64> {
    if !adjacent_transpositions(graph) || graph.generator_count() != graph.start.len() - 1 {
        return None;
    }
    Some((2..=graph.start.len() as u64).product())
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
type ColorPrefix =
    unsafe extern "C" fn(*const u64, u64, u32, *mut u64, *mut c_void, usize, *mut c_void) -> i32;
type ColorSelect = unsafe extern "C" fn(
    *const u64,
    u64,
    u32,
    *const u64,
    u64,
    u32,
    *mut u64,
    *mut u32,
    *mut c_void,
) -> i32;
type ColorMaterialize = unsafe extern "C" fn(
    *const u64,
    u64,
    u32,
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
type ColorRetire = unsafe extern "C" fn(*mut u64, u64, u32, *mut c_void) -> i32;

#[derive(Clone, Copy)]
pub(super) struct DenseColorFns {
    prefix: ColorPrefix,
    select: ColorSelect,
    materialize: ColorMaterialize,
    retire: ColorRetire,
    pub(super) owner: BitmapPacketOwnerFn,
    grouped: bool,
}

impl DenseColorFns {
    pub(super) fn load(grouped: bool) -> Option<Self> {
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
            prefix: if grouped {
                load!("mgbfs_dense_color_grouped_prefix_v1", ColorPrefix)
            } else {
                load!("mgbfs_dense_color_prefix_v1", ColorPrefix)
            },
            select: if grouped {
                load!("mgbfs_dense_color_grouped_select_local_v1", ColorSelect)
            } else {
                load!("mgbfs_dense_color_select_local_v1", ColorSelect)
            },
            materialize: if grouped {
                load!("mgbfs_dense_color_grouped_materialize_v1", ColorMaterialize)
            } else {
                load!("mgbfs_dense_color_materialize_v1", ColorMaterialize)
            },
            retire: load!("mgbfs_dense_color_retire_v1", ColorRetire),
            owner: load!("mgbfs_bitmap_accept_color_packet_v1", BitmapPacketOwnerFn),
            grouped,
        })
    }
}

type ActiveInit = unsafe extern "C" fn(*mut u64, *mut u64, *mut u32, u32, *mut c_void) -> i32;
type ActivePageInit =
    unsafe extern "C" fn(*mut u64, *mut u64, *mut u32, u32, *mut u64, u32, *mut c_void) -> i32;
type ActiveSeed = unsafe extern "C" fn(*mut u64, u64, *mut c_void) -> i32;
type ActiveRebuild = unsafe extern "C" fn(*mut u64, u64, *mut c_void) -> i32;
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
    rebuild: Option<ActiveRebuild>,
    clear: ActiveClear,
    prefix: ActivePrefix,
    materialize: ActiveMaterialize,
    select_locals: ActiveSelectLocals,
}

#[derive(Clone, Copy)]
struct DenseActivePageFns {
    init: ActivePageInit,
    prefix: Prefix,
}

fn symbol(name: &'static [u8]) -> *mut c_void {
    unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr().cast()) }
}

const ACTIVE_TILE_LIMIT: u32 = 65_536;

fn active_tile_capacity(tiles: u64) -> Option<u32> {
    // Sorting only pays for sparse lists. Cap their storage and respect the
    // largest tile ID representable by the device active-index ABI.
    let capacity = (tiles / 8).min(u64::from(ACTIVE_TILE_LIMIT)) as u32;
    (capacity >= 8 && tiles <= u64::from(u32::MAX) + 1).then_some(capacity)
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
        let rebuild = symbol(b"mgbfs_dense_bitmap_active_rebuild_v1\0");
        Some(Self {
            scratch: load!("mgbfs_dense_bitmap_active_scratch_v2", ActiveScratch),
            init: load!("mgbfs_dense_bitmap_active_init_v2", ActiveInit),
            seed: load!("mgbfs_dense_bitmap_active_seed_v2", ActiveSeed),
            rebuild: (!rebuild.is_null())
                .then(|| unsafe { std::mem::transmute::<*mut c_void, ActiveRebuild>(rebuild) }),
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
struct DensePrefixFns {
    scratch: Scratch,
    prefix: Prefix,
    materialize: Materialize,
    select_locals: Option<SelectLocals>,
    grouped: bool,
}

impl DensePrefixFns {
    fn load(grouped: bool) -> Option<Self> {
        let [scratch, prefix, materialize, select_locals] = if grouped {
            [
                symbol(b"mgbfs_dense_bitmap_grouped_prefix_scratch_v1\0"),
                symbol(b"mgbfs_dense_bitmap_grouped_prefix_v1\0"),
                symbol(b"mgbfs_dense_bitmap_grouped_materialize_v1\0"),
                symbol(b"mgbfs_dense_bitmap_grouped_select_local_v1\0"),
            ]
        } else {
            [
                symbol(b"mgbfs_dense_bitmap_prefix_scratch_v1\0"),
                symbol(b"mgbfs_dense_bitmap_prefix_v1\0"),
                symbol(b"mgbfs_dense_bitmap_materialize_v1\0"),
                symbol(b"mgbfs_dense_bitmap_select_local_v1\0"),
            ]
        };
        if [scratch, prefix, materialize]
            .iter()
            .any(|symbol| symbol.is_null())
            || (grouped && select_locals.is_null())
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
                grouped,
            }
        })
    }
}

impl DenseActivePageFns {
    fn load() -> Option<Self> {
        let init = symbol(b"mgbfs_dense_bitmap_active_page_init_v1\0");
        let prefix = symbol(b"mgbfs_dense_bitmap_active_page_prefix_v1\0");
        if init.is_null() || prefix.is_null() {
            return None;
        }
        Some(unsafe {
            Self {
                init: std::mem::transmute::<*mut c_void, ActivePageInit>(init),
                prefix: std::mem::transmute::<*mut c_void, Prefix>(prefix),
            }
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct DenseFns {
    standard: DensePrefixFns,
    grouped: Option<DensePrefixFns>,
    active: Option<DenseActiveFns>,
    active_pages: Option<DenseActivePageFns>,
    wide_index: bool,
}

impl DenseFns {
    pub(super) fn load() -> Option<Self> {
        Some(Self {
            standard: DensePrefixFns::load(false)?,
            grouped: DensePrefixFns::load(true),
            active: DenseActiveFns::load(),
            active_pages: DenseActivePageFns::load(),
            wide_index: !symbol(b"mgbfs_dense_bitmap_wide_index_abi_v1\0").is_null(),
        })
    }

    pub(super) fn admitted_workspace(
        self,
        owner_len: u64,
        active: bool,
        plane_bytes: u64,
        available: u128,
    ) -> Result<DenseWorkspace> {
        let (preferred, alternative) = match std::env::var("MGBFS_BITMAP_DENSE_PREFIX").as_deref() {
            Ok("flat") => (self.standard, None),
            Ok("grouped") => (
                self.grouped
                    .ok_or("DENSE_BITMAP_GROUPED_PREFIX_ABI_MISSING")?,
                None,
            ),
            Ok("auto") | Err(std::env::VarError::NotPresent) => (self.standard, self.grouped),
            _ => return Err("DENSE_BITMAP_PREFIX_OPTION".into()),
        };
        let mut workspace = self.workspace(owner_len, active, preferred)?;
        if workspace.required(plane_bytes) > available {
            if let Some(grouped) = alternative {
                let compact = self.workspace(owner_len, active, grouped)?;
                if compact.required(plane_bytes) < workspace.required(plane_bytes) {
                    workspace = compact;
                }
            }
        }
        if workspace.required(plane_bytes) > available {
            workspace = workspace.without_pages();
        }
        Ok(if workspace.required(plane_bytes) > available {
            workspace.sequential()
        } else {
            workspace
        })
    }

    pub(super) fn color_workspace(
        self,
        owner_len: u64,
        colors: DenseColorFns,
    ) -> Result<DenseWorkspace> {
        if colors.grouped {
            let prefix_fns = self
                .grouped
                .ok_or("DENSE_COLOR_GROUPED_PREFIX_ABI_MISSING")?;
            return self.workspace(owner_len, false, prefix_fns);
        }
        if owner_len.div_ceil(512) > i32::MAX as u64 {
            return Err("DENSE_COLOR_INDEX_RANGE".into());
        }
        self.workspace(owner_len, false, self.standard)
    }

    fn workspace(
        self,
        owner_len: u64,
        active: bool,
        prefix_fns: DensePrefixFns,
    ) -> Result<DenseWorkspace> {
        let tiles = owner_len.div_ceil(512);
        let grouped = prefix_fns.grouped || tiles > i32::MAX as u64;
        if tiles > i32::MAX as u64 && !self.wide_index && !prefix_fns.grouped {
            return Err("DENSE_BITMAP_WIDE_INDEX_ABI_MISSING".into());
        }
        let (mut prefix, mut scratch) = (0, 0);
        if owner_len != 0 {
            crate::generic_native::checked!(dense_bitmap_prefix_scratch, unsafe {
                (prefix_fns.scratch)(owner_len, &mut prefix, &mut scratch)
            })?;
        }
        let active = match (self.active, active_tile_capacity(tiles), active) {
            (Some(fns), Some(capacity), true) => {
                let (mut header, mut sort) = (0, 0);
                crate::generic_native::checked!(mgbfs_dense_bitmap_active_scratch_v2, unsafe {
                    (fns.scratch)(capacity, &mut header, &mut sort)
                })?;
                // The same arena also holds the flat offset list when a layer
                // fits the active-tile fast path.
                prefix = prefix.max((capacity as usize + 1) * size_of::<u64>());
                let pages = self.page_workspace(owner_len, tiles)?;
                Some(ActiveWorkspace {
                    fns,
                    header,
                    sort,
                    capacity,
                    occupied_bytes: usize::try_from(tiles.div_ceil(64) * 8)
                        .map_err(|_| "DENSE_BITMAP_SIZE_OVERFLOW")?,
                    pages,
                })
            }
            _ => None,
        };
        Ok(DenseWorkspace {
            prefix: prefix.max(8),
            scan: scratch.max(1),
            active,
            prefix_fns,
            grouped,
        })
    }

    fn page_workspace(self, owner_len: u64, tiles: u64) -> Result<Option<ActivePageWorkspace>> {
        // The extra level matters once the fixed list cap forces a scan
        // even though fewer than one eighth of all tiles are occupied.
        let requested = match std::env::var("MGBFS_BITMAP_DENSE_ACTIVE_PAGES").as_deref() {
            Ok("0") => false,
            Ok("1") => true,
            _ => tiles / 8 > u64::from(ACTIVE_TILE_LIMIT),
        };
        if !requested {
            return Ok(None);
        }
        let (Some(fns), Some(grouped)) = (self.active_pages, self.grouped) else {
            return Ok(None);
        };
        let pages = tiles.div_ceil(ACTIVE_PAGE_TILES);
        if pages < 8 {
            return Ok(None);
        }
        let (mut offsets, mut scan) = (0, 0);
        // Both variants share the same prefix and scratch lifetimes. The
        // grouped reader also consumes prefixes built from occupied pages.
        crate::generic_native::checked!(mgbfs_dense_bitmap_grouped_prefix_scratch_v1, unsafe {
            (grouped.scratch)(owner_len, &mut offsets, &mut scan)
        })?;
        Ok(Some(ActivePageWorkspace {
            fns,
            grouped,
            capacity: (pages / 2) as u32,
            bytes: usize::try_from(pages.div_ceil(64) * 8)
                .map_err(|_| "DENSE_BITMAP_SIZE_OVERFLOW")?,
            prefix: offsets,
            scan,
        }))
    }
}

#[derive(Clone, Copy)]
struct ActivePageWorkspace {
    fns: DenseActivePageFns,
    grouped: DensePrefixFns,
    capacity: u32,
    bytes: usize,
    prefix: usize,
    scan: usize,
}

#[derive(Clone, Copy)]
struct ActiveWorkspace {
    fns: DenseActiveFns,
    header: usize,
    sort: usize,
    capacity: u32,
    occupied_bytes: usize,
    pages: Option<ActivePageWorkspace>,
}

impl ActiveWorkspace {
    fn page_bytes(self) -> usize {
        self.pages.map_or(0, |pages| pages.bytes)
    }

    fn mask_bytes(self) -> usize {
        2 * (self.occupied_bytes + self.page_bytes())
    }

    fn count_bytes(self) -> usize {
        size_of::<u32>() * if self.pages.is_some() { 2 } else { 1 }
    }

    fn list_bytes(self) -> usize {
        self.capacity as usize * size_of::<u32>()
    }

    fn arena_bytes(self) -> usize {
        self.mask_bytes() + 3 * self.list_bytes()
    }
}

#[derive(Clone, Copy)]
pub(super) struct DenseWorkspace {
    prefix: usize,
    scan: usize,
    active: Option<ActiveWorkspace>,
    prefix_fns: DensePrefixFns,
    grouped: bool,
}

impl DenseWorkspace {
    fn without_pages(mut self) -> Self {
        if let Some(active) = &mut self.active {
            active.pages = None;
        }
        self
    }

    pub(super) fn sequential(self) -> Self {
        Self {
            active: None,
            ..self
        }
    }

    fn prefix_bytes(self) -> usize {
        let pages = self.active.and_then(|active| active.pages);
        self.prefix.max(pages.map_or(0, |pages| pages.prefix))
    }

    fn scratch(self) -> usize {
        self.active.map_or(self.scan, |active| {
            self.scan
                .max(active.sort)
                .max(active.pages.map_or(0, |pages| pages.scan))
        })
    }

    pub(super) fn required(self, bitmap_plane: u64) -> u128 {
        self.required_with_storage(3 * bitmap_plane as u128)
    }

    pub(super) fn required_with_storage(self, storage: u128) -> u128 {
        let extra = self
            .active
            .map_or(0, |active| active.arena_bytes() + 2 * active.header);
        storage + self.prefix_bytes() as u128 + self.scratch() as u128 + extra as u128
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
            .at(self.layout.mask_bytes() + bank as usize * self.layout.list_bytes())
    }

    fn pages(&self, bank: u32) -> *mut u64 {
        self.arena
            .at(2 * self.layout.occupied_bytes + bank as usize * self.layout.page_bytes())
    }
}

struct DenseArchiveScratch {
    arena: RawBuffer,
    rows: u32,
}

struct DenseSampleOutput {
    rows: *mut c_void,
    bytes: usize,
    status: *mut u32,
}

impl DenseSampleOutput {
    fn words(bitmap: &BitmapState, count: u32) -> Result<usize> {
        // Host decoders need only one local u64 per sampled state.
        let width = if bitmap.rotation.is_some() || bitmap.interval_affine.is_some() {
            1
        } else {
            bitmap.domain.elements as usize
        };
        (count as usize)
            .checked_mul(width)
            .ok_or_else(|| "DENSE_BITMAP_SAMPLE_SIZE".into())
    }
}

#[derive(Clone, Copy)]
enum DenseIndex {
    Sequential,
    Tiles(u32),
    Pages,
}

enum DenseIndexReader<'a> {
    Prefix(DensePrefixFns),
    Tiles(&'a DenseActive, u32),
}

pub(super) struct DenseBitmap {
    fns: DenseFns,
    prefix_fns: DensePrefixFns,
    grouped_prefix: bool,
    banks: RawBuffer,
    colors: Option<DenseColorFns>,
    bank_bytes: usize,
    prefix: RawBuffer,
    scan_scratch: RawBuffer,
    parents: Option<RawBuffer>,
    archive_scratch: Option<DenseArchiveScratch>,
    active: Option<DenseActive>,
    index: Cell<Option<(u32, DenseIndex)>>,
    sparse_layers_indexed: Cell<u64>,
    page_layers_indexed: Cell<u64>,
    clustered_page_layers: Cell<u64>,
    sequential_layers_indexed: Cell<u64>,
    scanned_tiles: Cell<u64>,
    migration_rebuilt_banks: Cell<u32>,
}

impl DenseBitmap {
    pub(super) fn new(
        fns: DenseFns,
        bank_bytes: usize,
        workspace: DenseWorkspace,
        colors: Option<DenseColorFns>,
        archive_layout: Option<DenseArchiveLayout>,
        device: i32,
        stream: *mut c_void,
    ) -> Result<Self> {
        // Hold the export tile before allocating any frontier buffers or starting BFS.
        // The same allocation serves every committed layer on this rank.
        let archive_scratch = if let Some(layout) = archive_layout {
            Some(DenseArchiveScratch {
                arena: RawBuffer::try_new(layout.bytes, device)?.ok_or("DENSE_BITMAP_NO_VRAM")?,
                rows: layout.rows,
            })
        } else {
            None
        };
        let mut dense = Self::try_new(fns, bank_bytes, workspace, colors, device, stream)?;
        if dense.is_none() && workspace.active.and_then(|active| active.pages).is_some() {
            dense = Self::try_new(
                fns,
                bank_bytes,
                workspace.without_pages(),
                None,
                device,
                stream,
            )?;
        }
        if dense.is_none() && workspace.active.is_some() {
            dense = Self::try_new(
                fns,
                bank_bytes,
                workspace.sequential(),
                None,
                device,
                stream,
            )?;
        }
        let mut dense = dense.ok_or("DENSE_BITMAP_NO_VRAM")?;
        dense.archive_scratch = archive_scratch;
        Ok(dense)
    }

    fn try_new(
        fns: DenseFns,
        bank_bytes: usize,
        workspace: DenseWorkspace,
        colors: Option<DenseColorFns>,
        device: i32,
        stream: *mut c_void,
    ) -> Result<Option<Self>> {
        let stride = bank_bytes
            .checked_add(workspace.active.map_or(0, |layout| layout.header))
            .ok_or("DENSE_BITMAP_SIZE_OVERFLOW")?;
        let buffers = if let Some(colors) = colors {
            debug_assert!(workspace.active.is_none() && workspace.grouped == colors.grouped);
            bank_bytes
        } else {
            stride.checked_mul(2).ok_or("DENSE_BITMAP_SIZE_OVERFLOW")?
        };
        let Some(banks) = RawBuffer::try_new(buffers, device)? else {
            return Ok(None);
        };
        let Some(prefix) = RawBuffer::try_new(workspace.prefix_bytes(), device)? else {
            return Ok(None);
        };
        let Some(scan_scratch) = RawBuffer::try_new(workspace.scratch(), device)? else {
            return Ok(None);
        };
        let active = if let Some(layout) = workspace.active {
            let Some(arena) = RawBuffer::try_new(layout.arena_bytes(), device)? else {
                return Ok(None);
            };
            let count = PinnedStatus::try_new(layout.count_bytes())?;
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
            prefix_fns: workspace.prefix_fns,
            grouped_prefix: workspace.grouped,
            banks,
            colors,
            bank_bytes,
            prefix,
            scan_scratch,
            parents: None,
            archive_scratch: None,
            active,
            index: Cell::new(None),
            sparse_layers_indexed: Cell::new(0),
            page_layers_indexed: Cell::new(0),
            clustered_page_layers: Cell::new(0),
            sequential_layers_indexed: Cell::new(0),
            scanned_tiles: Cell::new(0),
            migration_rebuilt_banks: Cell::new(0),
        };
        if let Some(active) = &dense.active {
            crate::generic_native::checked!(cudaMemsetAsync, unsafe {
                cudaMemsetAsync(active.arena.ptr, 0, active.layout.mask_bytes(), stream)
            })?;
            for bank in 0..2 {
                if let Some(pages) = active.layout.pages {
                    crate::generic_native::checked!(
                        mgbfs_dense_bitmap_active_page_init_v1,
                        unsafe {
                            (pages.fns.init)(
                                dense.bank(bank),
                                active.occupied(bank),
                                active.tiles(bank),
                                active.layout.capacity,
                                active.pages(bank),
                                pages.capacity,
                                stream,
                            )
                        }
                    )?;
                } else {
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
            if self.colored() {
                self.bank_bytes
            } else {
                2 * self.bank_bytes
            },
            self.prefix.bytes
                + self.scan_scratch.bytes
                + self
                    .active
                    .as_ref()
                    .map_or(0, |active| 2 * active.layout.header + active.arena.bytes)
                + self.parents.as_ref().map_or(0, |buffer| buffer.bytes),
        )
    }

    pub(super) fn archive_stats(&self, elements: u32) -> Option<serde_json::Value> {
        self.archive_scratch.as_ref().map(|scratch| {
            serde_json::json!({
                "mode": DENSE_ARCHIVE_MODE,
                "scratch_bytes": scratch.arena.bytes,
                "chunk_rows": scratch.rows,
                "state_elements": elements,
            })
        })
    }

    pub(super) fn bank(&self, bank: u32) -> *mut u64 {
        if self.colored() {
            return self.banks.ptr.cast();
        }
        let header = self
            .active
            .as_ref()
            .map_or(0, |active| active.layout.header);
        self.banks
            .at((self.bank_bytes + header) * bank as usize + header)
    }

    pub(super) fn colored(&self) -> bool {
        self.colors.is_some()
    }

    pub(super) fn destination_kind(&self) -> u32 {
        if self.active.is_some() {
            u32::MAX
        } else {
            0
        }
    }

    // An indexed Pull still uses the existing CUDA mark contract, which
    // relies on zero words to register the tile's first discovery.
    pub(super) fn full_pull_overwrite_bytes(&self) -> u64 {
        if self.active.is_none() && self.colors.is_none() {
            self.bank_bytes as u64
        } else {
            0
        }
    }

    pub(super) fn index_stats(&self) -> serde_json::Value {
        let pages = self.active.as_ref().and_then(|active| active.layout.pages);
        serde_json::json!({
            "capacity_tiles": self.active.as_ref().map_or(0, |active| active.layout.capacity),
            "page_capacity": pages.map_or(0, |pages| pages.capacity),
            "page_metadata_bytes": pages.map_or(0, |pages| 2 * pages.bytes),
            "prefix_layout": if self.grouped_prefix { "grouped" } else { "flat" },
            "prefix_bytes": self.prefix.bytes,
            "scan_workspace_bytes": self.scan_scratch.bytes,
            "sparse_layers": self.sparse_layers_indexed.get(),
            "page_layers": self.page_layers_indexed.get(),
            "clustered_page_layers": self.clustered_page_layers.get(),
            "sequential_layers": self.sequential_layers_indexed.get(),
            "scanned_tiles": self.scanned_tiles.get(),
            "migration_rebuilt_banks": self.migration_rebuilt_banks.get(),
        })
    }

    fn rebuild_migrated_index(
        &self,
        owner_len: u64,
        counts: [u64; 2],
        stream: *mut c_void,
    ) -> Result<()> {
        let Some(active) = &self.active else {
            return Ok(());
        };
        let rebuild = active
            .layout
            .fns
            .rebuild
            .ok_or("BITMAP_MIGRATION_ACTIVE_REBUILD_ABI")?;
        let mut rebuilt = 0;
        for (bank, count) in counts.into_iter().enumerate() {
            if count == 0 {
                continue;
            }
            crate::generic_native::checked!(mgbfs_dense_bitmap_active_rebuild_v1, unsafe {
                rebuild(self.bank(bank as u32), owner_len, stream)
            })?;
            rebuilt += 1;
        }
        self.migration_rebuilt_banks.set(rebuilt);
        Ok(())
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
        if self.colored() {
            let offset = usize::try_from(id / 32).map_err(|_| "DENSE_BITMAP_SEED_RANGE")?;
            let color = 1u64 << (2 * (id % 32));
            let one = 1u64;
            for (target, value) in [(unsafe { self.bank(0).add(offset) }, &color), (count, &one)] {
                crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                    cudaMemcpyAsync(target.cast(), (value as *const u64).cast(), 8, 1, stream)
                })?;
            }
            return crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                cudaStreamSynchronize(stream)
            });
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

    pub(super) fn clear(
        &self,
        bank: u32,
        owner_len: u64,
        retired_rows: u64,
        stream: *mut c_void,
    ) -> Result<()> {
        if let Some(colors) = self.colors {
            if retired_rows != 0 {
                crate::generic_native::checked!(mgbfs_dense_color_retire_v1, unsafe {
                    (colors.retire)(self.bank(bank), owner_len, bank, stream)
                })?;
            }
            return Ok(());
        }
        if let Some(active) = &self.active {
            // The retired bank has at most one active tile per live row.
            // Keep full launch geometry for a potentially saturated list.
            const CLEAR_LANES_PER_TILE: u64 = 8;
            let capacity = active.layout.capacity;
            let launch_items = if retired_rows < u64::from(capacity) {
                (retired_rows * CLEAR_LANES_PER_TILE).clamp(1, u64::from(capacity)) as u32
            } else {
                capacity
            };
            crate::generic_native::checked!(mgbfs_dense_bitmap_active_clear_v2, unsafe {
                (active.layout.fns.clear)(self.bank(bank), owner_len, launch_items, stream)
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
                        active.layout.count_bytes(),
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
        let mut indexed = DenseIndex::Sequential;
        let total_tiles = owner_len.div_ceil(512);
        let mut scanned = total_tiles;
        if let Some(active) = &self.active {
            let [count, page_count] = match (staged, &active.count) {
                (true, Some(host)) => unsafe {
                    let pages = if active.layout.pages.is_some() {
                        *host.ptr.add(1)
                    } else {
                        0
                    };
                    [*host.ptr, pages]
                },
                _ => {
                    let mut counts = [0u32; 2];
                    crate::generic_native::checked!(cudaMemcpy, unsafe {
                        cudaMemcpy(
                            counts.as_mut_ptr().cast(),
                            self.active_count_ptr(range.bank, active),
                            active.layout.count_bytes(),
                            2,
                        )
                    })?;
                    counts
                }
            };
            if count == 0 || u64::from(count) > range.end - range.begin {
                return Err("DENSE_BITMAP_ACTIVE_TILE_COUNT".into());
            }
            // The two summaries are populated together on the device.
            // A saturated list must never be used as a complete source.
            let clustered = count < active.layout.capacity
                && active
                    .layout
                    .pages
                    .is_some_and(|p| prefer_pages(total_tiles, count, page_count, p.capacity));
            if count < active.layout.capacity && !clustered {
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
                indexed = DenseIndex::Tiles(count);
                scanned = u64::from(count);
            } else if let Some(pages) = active.layout.pages {
                if page_count != 0 && page_count < pages.capacity {
                    crate::generic_native::checked!(
                        mgbfs_dense_bitmap_active_page_prefix_v1,
                        unsafe {
                            (pages.fns.prefix)(
                                self.bank(range.bank),
                                owner_len,
                                self.prefix.ptr.cast(),
                                self.scan_scratch.ptr,
                                self.scan_scratch.bytes,
                                stream,
                            )
                        }
                    )?;
                    indexed = DenseIndex::Pages;
                    if staged && clustered {
                        self.clustered_page_layers
                            .set(self.clustered_page_layers.get().saturating_add(1));
                    }
                    scanned = (u64::from(page_count) * ACTIVE_PAGE_TILES).min(total_tiles);
                }
            }
        }
        if matches!(indexed, DenseIndex::Sequential) {
            let bits = self.bank(range.bank);
            let code = unsafe {
                if let Some(colors) = self.colors {
                    (colors.prefix)(
                        bits,
                        owner_len,
                        range.bank,
                        self.prefix.ptr.cast(),
                        self.scan_scratch.ptr,
                        self.scan_scratch.bytes,
                        stream,
                    )
                } else {
                    (self.prefix_fns.prefix)(
                        bits,
                        owner_len,
                        self.prefix.ptr.cast(),
                        self.scan_scratch.ptr,
                        self.scan_scratch.bytes,
                        stream,
                    )
                }
            };
            crate::generic_native::checked!(dense_bitmap_prefix, code)?;
        }
        self.index.set(Some((range.bank, indexed)));
        if staged {
            let counter = match indexed {
                DenseIndex::Sequential => &self.sequential_layers_indexed,
                DenseIndex::Tiles(_) => &self.sparse_layers_indexed,
                DenseIndex::Pages => &self.page_layers_indexed,
            };
            counter.set(counter.get().saturating_add(1));
            self.scanned_tiles
                .set(self.scanned_tiles.get().saturating_add(scanned));
        }
        Ok(())
    }

    fn sorted_tiles(&self, active: &DenseActive) -> *mut u32 {
        active
            .arena
            .at(active.layout.mask_bytes() + 2 * active.layout.list_bytes())
    }

    fn index_reader(&self, bank: u32) -> Result<DenseIndexReader<'_>> {
        match self.index.get() {
            Some((indexed_bank, DenseIndex::Sequential)) if indexed_bank == bank => {
                Ok(DenseIndexReader::Prefix(self.prefix_fns))
            }
            Some((indexed_bank, DenseIndex::Tiles(count))) if indexed_bank == bank => {
                Ok(DenseIndexReader::Tiles(
                    self.active
                        .as_ref()
                        .ok_or("DENSE_BITMAP_ACTIVE_INDEX_MISSING")?,
                    count,
                ))
            }
            Some((indexed_bank, DenseIndex::Pages)) if indexed_bank == bank => {
                let pages = self
                    .active
                    .as_ref()
                    .and_then(|active| active.layout.pages)
                    .ok_or("DENSE_BITMAP_ACTIVE_PAGE_INDEX_MISSING")?;
                Ok(DenseIndexReader::Prefix(pages.grouped))
            }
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
        if let Some(colors) = self.colors {
            self.index_reader(bank)?;
            return crate::generic_native::checked!(dense_color_materialize, unsafe {
                (colors.materialize)(
                    self.bank(bank),
                    bitmap.owner_len,
                    bank,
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
            });
        }
        match self.index_reader(bank)? {
            DenseIndexReader::Tiles(active, count) => {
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
            DenseIndexReader::Prefix(prefix) => {
                crate::generic_native::checked!(dense_bitmap_materialize, unsafe {
                    (prefix.materialize)(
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
        self.select_locals_into(bitmap, bank, start, rows, locals, error, stream)?;
        Ok(locals.cast_const())
    }

    pub(super) fn select_locals_into(
        &self,
        bitmap: &BitmapState,
        bank: u32,
        start: u64,
        rows: u32,
        locals: *mut u64,
        error: *mut u32,
        stream: *mut c_void,
    ) -> Result<()> {
        if let Some(colors) = self.colors {
            self.index_reader(bank)?;
            return crate::generic_native::checked!(dense_color_select_local, unsafe {
                (colors.select)(
                    self.bank(bank),
                    bitmap.owner_len,
                    bank,
                    self.prefix.ptr.cast(),
                    start,
                    rows,
                    locals,
                    error,
                    stream,
                )
            });
        }
        match self.index_reader(bank)? {
            DenseIndexReader::Tiles(active, count) => {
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
            DenseIndexReader::Prefix(prefix) => {
                let select = prefix
                    .select_locals
                    .ok_or("DENSE_BITMAP_LOCAL_SELECT_ABI_MISSING")?;
                crate::generic_native::checked!(dense_bitmap_select_local, unsafe {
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
        Ok(())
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
        let bytes = DenseSampleOutput::words(bitmap, count)?
            .checked_mul(size_of::<i64>())
            .ok_or("DENSE_BITMAP_SAMPLE_SIZE")?;
        let output = Buffer::new(bytes, device)?;
        let error = Buffer::new(size_of::<u32>(), device)?;
        self.index(*range, bitmap.owner_len, false, stream)?;
        self.sample_indexed(
            bitmap,
            world,
            *range,
            count,
            &DenseSampleOutput {
                rows: output.ptr,
                bytes: output.bytes,
                status: error.ptr.cast(),
            },
            stream,
        )
    }

    fn sample_indexed(
        &self,
        bitmap: &BitmapState,
        world: u32,
        range: Range,
        count: u32,
        output: &DenseSampleOutput,
        stream: *mut c_void,
    ) -> Result<Vec<Vec<i64>>> {
        let words = DenseSampleOutput::words(bitmap, count)?;
        let bytes = words
            .checked_mul(size_of::<i64>())
            .ok_or("DENSE_BITMAP_SAMPLE_SIZE")?;
        if bytes > output.bytes {
            return Err("DENSE_BITMAP_SAMPLE_SIZE".into());
        }
        let selected = (|| {
            crate::generic_native::checked!(cudaMemsetAsync, unsafe {
                cudaMemsetAsync(output.status.cast(), 0, size_of::<u32>(), stream)
            })?;
            if bitmap.rotation.is_some() || bitmap.interval_affine.is_some() {
                self.select_locals_into(
                    bitmap,
                    range.bank,
                    range.begin,
                    count,
                    output.rows.cast(),
                    output.status,
                    stream,
                )
            } else {
                self.materialize(
                    bitmap,
                    world,
                    range.bank,
                    range.begin,
                    count,
                    size_of::<i64>() as u32,
                    output.rows,
                    output.status,
                    stream,
                )
            }
        })();
        // Output storage stays owned until queued writes settle, even if a
        // selector or materializer reports a launch failure.
        let settled = crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
            cudaStreamSynchronize(stream)
        });
        selected?;
        settled?;
        let mut status = 0u32;
        crate::generic_native::checked!(cudaMemcpy, unsafe {
            cudaMemcpy((&mut status as *mut u32).cast(), output.status.cast(), 4, 2)
        })?;
        if status != 0 {
            return Err(format!("DENSE_BITMAP_SAMPLE_STATUS_{status}"));
        }
        if bitmap.rotation.is_some() || bitmap.interval_affine.is_some() {
            let mut locals = vec![0u64; words];
            crate::generic_native::checked!(cudaMemcpy, unsafe {
                cudaMemcpy(locals.as_mut_ptr().cast(), output.rows, bytes, 2)
            })?;
            if let Some(affine) = &bitmap.interval_affine {
                return locals
                    .into_iter()
                    .map(|local| {
                        let ordinal = crate::segmented_strategy::balanced_interval_ordinal(
                            bitmap.owner,
                            local,
                            world,
                            affine.size(),
                        )?;
                        Ok(affine.unrank(ordinal)?)
                    })
                    .collect();
            }
            let rotation = bitmap.rotation.as_ref().ok_or("BITMAP_ROTATION_MISSING")?;
            let owners = bitmap
                .weighted_owners
                .as_ref()
                .ok_or("BITMAP_WEIGHTED_RANK_OWNER_ENDS_MISSING")?;
            return locals
                .into_iter()
                .map(|local| {
                    rotation
                        .codec
                        .decode(owners.intervals.reconstruct(bitmap.owner, local)?)
                })
                .collect();
        }
        let width = bitmap.domain.elements as usize;
        let mut values = vec![0i64; words];
        crate::generic_native::checked!(cudaMemcpy, unsafe {
            cudaMemcpy(values.as_mut_ptr().cast(), output.rows, bytes, 2)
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
        stream: *mut c_void,
        emit: &mut dyn FnMut(&[Vec<i64>]) -> Result<()>,
    ) -> Result<()> {
        if range.begin == range.end {
            return Ok(());
        }
        let scratch = self
            .archive_scratch
            .as_ref()
            .ok_or("DENSE_BITMAP_ARCHIVE_SCRATCH")?;
        let output_bytes = scratch.arena.bytes - size_of::<u32>();
        let output = DenseSampleOutput {
            rows: scratch.arena.ptr,
            bytes: output_bytes,
            status: scratch.arena.at(output_bytes),
        };
        self.index(range, bitmap.owner_len, false, stream)?;
        let mut cursor = range;
        while cursor.begin < cursor.end {
            let count = (cursor.end - cursor.begin).min(u64::from(scratch.rows)) as u32;
            let states = self.sample_indexed(bitmap, world, cursor, count, &output, stream)?;
            emit(&states)?;
            cursor.begin += u64::from(count);
        }
        Ok(())
    }
}

pub(super) type PullGather =
    unsafe extern "C" fn(*mut c_void, *const u64, *mut u64, usize, *mut c_void) -> i32;
type PullExchange = unsafe extern "C" fn(
    *mut c_void,
    *const u64,
    *mut u64,
    usize,
    *const u32,
    u32,
    *mut c_void,
) -> i32;
type PullWords = unsafe extern "C" fn(
    *const *mut u64,
    *mut u64,
    *mut u64,
    *const u64,
    u32,
    u64,
    u32,
    u32,
    u32,
    *mut u64,
    *mut c_void,
) -> i32;

#[derive(Clone, Copy)]
enum PullFrontiers {
    Local,
    Peers(PullExchange),
    Gather(PullGather),
}

impl PullFrontiers {
    fn load(world: u32, deltas: Option<&[u32]>) -> Result<Option<Self>> {
        if world == 1 {
            return Ok(Some(Self::Local));
        }
        let prefer_sparse = match std::env::var("MGBFS_DENSE_XOR_PULL_SPARSE_EXCHANGE").as_deref() {
            Ok("1") => true,
            Ok("0") => false,
            Ok("auto") | Err(std::env::VarError::NotPresent) => {
                deltas.is_some_and(|deltas| deltas.len() <= (world / 2) as usize)
            }
            _ => return Err("XOR_PULL_SPARSE_EXCHANGE_OPTION".into()),
        };
        if let Some(deltas) = deltas.filter(|_| prefer_sparse) {
            if deltas.is_empty() {
                return Ok(Some(Self::Local));
            }
            let exchange = symbol(b"mgbfs_nccl_exchange_peer_words_v1\0");
            if !exchange.is_null() {
                return Ok(Some(Self::Peers(unsafe {
                    std::mem::transmute::<*mut c_void, PullExchange>(exchange)
                })));
            }
        }
        let gather = symbol(b"mgbfs_nccl_all_gather_words_v1\0");
        Ok((!gather.is_null()).then(|| {
            Self::Gather(unsafe { std::mem::transmute::<*mut c_void, PullGather>(gather) })
        }))
    }
}

pub(super) struct DensePullPlan {
    exchange: PullFrontiers,
    pull: PullWords,
    policy: PullPolicy,
    program_offset: usize,
    mixed_action: bool,
    xor_grouping: Option<(u32, u32, usize)>,
    pub(super) remote_generators: u32,
    pub(super) peer_deltas: Vec<u32>,
}

pub(super) struct DensePullRequest {
    bytes: usize,
    words: usize,
    tail: bool,
}

pub(super) struct DensePullWorkspace {
    frontiers: Option<RawBuffer>,
    table: RawBuffer,
}

pub(super) struct DensePullPrepared {
    workspace: DensePullWorkspace,
    words: usize,
    tail: bool,
    reused_workspace: bool,
}

pub(super) struct DensePullExecution {
    tail: bool,
    reused_workspace: bool,
    frontier_clear_bytes_avoided: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PullPolicy {
    Force,
    Density,
    DensityAndMixedTail,
}

fn xor_pull_peers(masks: &[u64], world: u32) -> (u32, Vec<u32>) {
    let mut present = 0u128;
    let mut remote_generators = 0;
    for &mask in masks {
        let delta = mask & u64::from(world - 1);
        if delta != 0 {
            present |= 1u128 << delta;
            remote_generators += 1;
        }
    }
    let deltas = (1..world)
        .filter(|&delta| (present >> delta) & 1 != 0)
        .collect();
    (remote_generators, deltas)
}

fn pull_peer(owner: u32, delta: u32, owner_map: &[u32], mixed: bool) -> (usize, u32) {
    let peer_owner = if mixed {
        (owner + delta) % owner_map.len() as u32
    } else {
        owner ^ delta
    } as usize;
    (peer_owner, owner_map[peer_owner])
}

impl DensePullPlan {
    pub(super) fn load_xor(program: &mut Vec<u64>, world: u32) -> Result<Option<Self>> {
        let policy = match std::env::var("MGBFS_DENSE_XOR_PULL").as_deref() {
            Ok("1") => PullPolicy::Force,
            Ok("auto") => PullPolicy::Density,
            _ => return Ok(None),
        };
        if world > 128 || !world.is_power_of_two() {
            return Ok(None);
        }
        let mut pull = symbol(b"mgbfs_dense_bitmap_xor_pull_v1\0");
        if pull.is_null() {
            return Ok(None);
        }
        let (remote_generators, peer_deltas) = xor_pull_peers(program, world);
        let Some(exchange) = PullFrontiers::load(world, Some(&peer_deltas))? else {
            return Ok(None);
        };
        let grouped_requested = match std::env::var("MGBFS_DENSE_XOR_PULL_GROUPED").as_deref() {
            Ok("1") => true,
            Ok("0") | Err(std::env::VarError::NotPresent) => false,
            _ => return Err("XOR_PULL_GROUPED_OPTION".into()),
        };
        let mut program_offset = 0;
        let mut xor_grouping = None;
        if grouped_requested {
            let grouped = symbol(b"mgbfs_dense_bitmap_xor_grouped_pull_v1\0");
            if !grouped.is_null() {
                if let Some((compiled, groups)) = crate::dense_pull_groups::compile(program, world)
                {
                    program_offset = program.len();
                    xor_grouping = Some((groups, program.len() as u32, compiled.len() * 8));
                    program.extend(compiled);
                    pull = grouped;
                }
            }
        }
        Ok(Some(Self {
            exchange,
            pull: unsafe { std::mem::transmute::<*mut c_void, PullWords>(pull) },
            policy,
            program_offset,
            mixed_action: false,
            xor_grouping,
            remote_generators,
            peer_deltas,
        }))
    }

    pub(super) fn load_mixed(
        program: &mut Vec<u64>,
        world: u32,
        domain: &PositionOrbitDomain,
        generators: &[Vec<u32>],
    ) -> Result<Option<Self>> {
        let policy = match std::env::var("MGBFS_DENSE_XOR_PULL").as_deref() {
            Ok("mixed") => PullPolicy::Force,
            Ok("mixed-density") => PullPolicy::Density,
            Ok("mixed-auto") => PullPolicy::DensityAndMixedTail,
            _ => return Ok(None),
        };
        if !(1..=128).contains(&world) {
            return Ok(None);
        }
        let pull = symbol(b"mgbfs_dense_bitmap_mixed_pull_v1\0");
        if pull.is_null() {
            return Ok(None);
        }
        let Some(predecessors) = domain.predecessor_transition_program(generators) else {
            return Ok(None);
        };
        let moves = generators.len() as u32;
        let proof = if world == 1 {
            Some((0, Vec::new()))
        } else {
            mixed_predecessor_peers(&predecessors, moves, world)
        };
        let certified_deltas = proof.as_ref().map(|(_, deltas)| deltas.as_slice());
        let Some(exchange) = PullFrontiers::load(world, certified_deltas)? else {
            return Ok(None);
        };
        let (remote_generators, peer_deltas) = proof.unwrap_or((moves, Vec::new()));
        let program_offset = program.len();
        program.extend(predecessors);
        Ok(Some(Self {
            exchange,
            pull: unsafe { std::mem::transmute::<*mut c_void, PullWords>(pull) },
            policy,
            program_offset,
            mixed_action: true,
            xor_grouping: None,
            remote_generators,
            peer_deltas,
        }))
    }

    pub(super) fn mixed(&self) -> bool {
        self.mixed_action
    }

    pub(super) fn xor_grouping(&self) -> Option<(u32, u32, usize)> {
        self.xor_grouping
    }

    pub(super) fn uses_tail_policy(&self) -> bool {
        self.policy == PullPolicy::DensityAndMixedTail
    }

    pub(super) fn exchange_name(&self) -> &'static str {
        match self.exchange {
            PullFrontiers::Local => "local",
            PullFrontiers::Peers(_) => "sparse_peers",
            PullFrontiers::Gather(_) => "all_gather",
        }
    }

    pub(super) fn received_slices(&self, world: usize) -> usize {
        match self.exchange {
            PullFrontiers::Local => 0,
            PullFrontiers::Peers(_) => self.peer_deltas.len(),
            PullFrontiers::Gather(_) => world - 1,
        }
    }

    pub(super) fn workspace_slices(&self, world: usize) -> usize {
        self.received_slices(world) + usize::from(matches!(self.exchange, PullFrontiers::Gather(_)))
    }

    pub(super) fn exchange_workspace_bytes(&self, owner_len: u64, world: usize) -> Option<usize> {
        let words = usize::try_from(owner_len.div_ceil(64)).ok()?;
        words
            .checked_mul(8 * self.workspace_slices(world))
            .filter(|&bytes| bytes <= 32 * 1024 * 1024)
    }
}

impl SegmentedDistributedBfs {
    pub(super) fn index_dense_push_frontier(&self, work: &[Range]) -> Result<()> {
        if let (Some(bitmap), Some(current)) = (&self.bitmap, work.first()) {
            if let Some(dense) = &bitmap.dense {
                dense.index(*current, bitmap.owner_len, true, self.route_stream.ptr)?;
            }
        }
        Ok(())
    }

    /// Use the last committed rank counts to agree on the next direction.
    /// Rank-local memory admission follows separately.
    pub(super) fn dense_pull_request(&self) -> Result<Option<DensePullRequest>> {
        if self.capacity_limit.is_some() || self.plan.shards != 1 {
            return Ok(None);
        }
        let Some((bitmap, plan)) = self
            .bitmap
            .as_ref()
            .and_then(|bitmap| bitmap.dense_pull.as_ref().map(|plan| (bitmap, plan)))
        else {
            return Ok(None);
        };
        let world = self.plan.world as usize;
        let row_bytes = self.product_packet_rank_bytes(plan.mixed());
        let local_direct = self.plan.dense_local_direct_rank
            && world == 1
            && matches!(plan.exchange, PullFrontiers::Local);
        // A singleton direct program has already certified its exact rank
        // action during construction. Its owner delivery has no wire codec.
        if row_bytes.is_none() && !local_direct {
            return Ok(None);
        }
        // Every rank must make the same choice before submitting collectives.
        // The mixed kernel masks its own final word and the inverse is closed
        // over the exact domain, so only the exchanged word counts must match.
        if plan.mixed() {
            if !BitmapPartition::new(bitmap.domain.total, self.plan.world)?
                .has_equal_nonempty_word_slices()
            {
                return Ok(None);
            }
        } else if bitmap.owner_len.checked_mul(world as u64) != Some(bitmap.domain.total) {
            return Ok(None);
        }
        let words = usize::try_from(bitmap.owner_len.div_ceil(64)).map_err(|_| "XOR_PULL_SIZE")?;
        let global = self.counts.iter().copied().sum::<u64>();
        let forced = plan.policy == PullPolicy::Force;
        let mut tail_pull = false;
        if !forced {
            let max_frontier = self.counts.iter().copied().max().unwrap_or(0);
            // Every peer has the same counts and word geometry. XOR probes
            // one word per label even in the warp-grouped implementation.
            // Mixed inverse steps can each touch a distinct bit. A complete
            // word shortcut still needs at least one unseen bit to run.
            let inverse_units = if !plan.mixed() {
                words as u64
            } else if let Some(unseen) = &self.dense_pull_unseen_by_rank {
                tail_pull = true;
                unseen.iter().copied().max().unwrap_or(0)
            } else {
                // Density-only requests carry no visited ledger. The
                // frontier is necessarily visited. Use all other valid
                // bits as a safe upper bound, independent of local rank.
                let largest = bitmap.domain.total.div_ceil(world as u64);
                largest.saturating_sub(self.counts.iter().copied().min().unwrap_or(0))
            };
            if !crate::segmented_strategy::dense_pull_contacts_favor_inverse(
                words as u64,
                inverse_units,
                max_frontier,
                self.base.generators,
            ) {
                return Ok(None);
            }
        }
        // Replicate only the current layer, with an independent hard cap.
        let Some(bytes) = plan.exchange_workspace_bytes(bitmap.owner_len, world) else {
            return Ok(None);
        };
        if let Some(row_bytes) =
            row_bytes.filter(|_| !forced && !matches!(plan.exchange, PullFrontiers::Local))
        {
            // Compare logical payload delivered across ranks. Push is an
            // upper bound before dedup; pull receives just the selected slices.
            // A low cut alone must not trigger an all-gather on dense layers.
            let push_bytes =
                u128::from(global) * u128::from(plan.remote_generators) * u128::from(row_bytes);
            let pull_bytes =
                words as u128 * 8 * plan.received_slices(world) as u128 * world as u128;
            if push_bytes <= pull_bytes {
                return Ok(None);
            }
        }
        Ok(Some(DensePullRequest {
            bytes,
            words,
            tail: tail_pull,
        }))
    }

    fn admit_dense_pull_workspace(&mut self, bytes: usize) -> Result<Option<DensePullWorkspace>> {
        let device = self.base.device;
        let world = self.plan.world as usize;
        let workspace = (|| -> Result<_> {
            let (free, _) = super::segment_sizing_memory_info()?;
            let pointers = world * size_of::<usize>();
            if (bytes + pointers) as u64 > (free as u64).saturating_sub(self.reserve_bytes) {
                return Ok(None);
            }
            let frontiers = if bytes == 0 {
                None
            } else {
                let Some(storage) = RawBuffer::try_new(bytes, device)? else {
                    return Ok(None);
                };
                Some(storage)
            };
            let Some(table) = RawBuffer::try_new(pointers, device)? else {
                return Ok(None);
            };
            if self.segments[0].is_empty() && self.make_segment_prepared(0, false, 0)?.is_none() {
                return Ok(None);
            }
            Ok(Some(DensePullWorkspace { frontiers, table }))
        })();
        match self.vote(match workspace.as_ref() {
            Ok(Some(_)) => 0,
            Ok(None) => 1,
            Err(_) => 2,
        })? {
            0 => Ok(Some(workspace?.ok_or("XOR_PULL_WORKSPACE")?)),
            1 => Ok(None),
            _ => {
                workspace?;
                Err("XOR_PULL_PEER_WORKSPACE".into())
            }
        }
    }

    pub(super) fn prepare_dense_pull(
        &mut self,
        request: DensePullRequest,
    ) -> Result<Option<DensePullPrepared>> {
        let DensePullRequest { bytes, words, tail } = request;
        let cached = self.dense_pull_workspace.take();
        let reused_workspace = cached.is_some();
        // After unanimous admission, every rank retains its workspace
        // through the same consecutive Pulls. The next Push drops it.
        let workspace = if let Some(cached) = cached {
            cached
        } else {
            let Some(admitted) = self.admit_dense_pull_workspace(bytes)? else {
                return Ok(None);
            };
            admitted
        };
        Ok(Some(DensePullPrepared {
            workspace,
            words,
            tail,
            reused_workspace,
        }))
    }

    pub(super) fn execute_dense_pull(
        &mut self,
        future: u32,
        prepared: DensePullPrepared,
    ) -> Result<DensePullExecution> {
        let DensePullPrepared {
            workspace,
            words,
            tail,
            reused_workspace,
        } = prepared;
        let DensePullWorkspace { frontiers, table } = &workspace;
        let world = self.plan.world as usize;
        let bitmap = self.bitmap.as_ref().ok_or("XOR_PULL_BITMAP")?;
        let plan = bitmap.dense_pull.as_ref().ok_or("DENSE_PULL_PLAN")?;
        let dense = bitmap.dense.as_ref().ok_or("XOR_PULL_FRONTIER")?;
        let frontier_clear_bytes_avoided = dense.full_pull_overwrite_bytes();
        let (program, moves) = bitmap
            .product_program
            .as_ref()
            .ok_or("DENSE_PULL_PROGRAM")?;
        let input = dense.bank(1 - future);
        let output = dense.bank(future);
        let mut pointers = [std::ptr::null_mut(); 128];
        let mut peers = [0u32; 128];
        pointers[bitmap.owner as usize] = input;
        match plan.exchange {
            PullFrontiers::Local => {}
            PullFrontiers::Peers(_) => {
                let frontiers = frontiers.as_ref().ok_or("XOR_PULL_PEER_FRONTIERS")?;
                for (slot, &delta) in plan.peer_deltas.iter().enumerate() {
                    let (owner, peer) =
                        pull_peer(bitmap.owner, delta, &self.host_owner_map, plan.mixed());
                    peers[slot] = peer;
                    pointers[owner] = frontiers.at(slot * words * 8);
                }
            }
            PullFrontiers::Gather(_) => {
                let frontiers = frontiers.as_ref().ok_or("XOR_PULL_GATHER_FRONTIERS")?;
                for (owner, &rank) in self.host_owner_map.iter().enumerate() {
                    pointers[owner] = frontiers.at(rank as usize * words * 8);
                }
            }
        }
        let stream = self.base.stream.ptr;
        let count = self.control.at::<u64>(24);
        let mut accepted = 0u64;
        let submit = (|| -> Result<()> {
            crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                cudaMemcpyAsync(
                    table.ptr,
                    pointers.as_ptr().cast(),
                    world * size_of::<usize>(),
                    1,
                    stream,
                )
            })?;
            match (plan.exchange, frontiers.as_ref()) {
                (PullFrontiers::Local, None) => {}
                (PullFrontiers::Peers(exchange), Some(frontiers)) => {
                    crate::generic_native::checked!(mgbfs_nccl_exchange_peer_words_v1, unsafe {
                        exchange(
                            self.comm.ptr,
                            input,
                            frontiers.ptr.cast(),
                            words,
                            peers.as_ptr(),
                            plan.peer_deltas.len() as u32,
                            stream,
                        )
                    })?;
                }
                (PullFrontiers::Gather(gather), Some(frontiers)) => {
                    crate::generic_native::checked!(mgbfs_nccl_all_gather_words_v1, unsafe {
                        gather(self.comm.ptr, input, frontiers.ptr.cast(), words, stream)
                    })?;
                }
                _ => return Err("XOR_PULL_FRONTIERS".into()),
            }
            crate::generic_native::checked!(cudaMemsetAsync, unsafe {
                cudaMemsetAsync(count.cast(), 0, 8, stream)
            })?;
            crate::generic_native::checked!(dense_bitmap_pull, unsafe {
                let moves_program = program.ptr.cast::<u64>().add(plan.program_offset);
                (plan.pull)(
                    table.ptr.cast(),
                    bitmap.bits.ptr.cast(),
                    output,
                    moves_program,
                    *moves,
                    bitmap.owner_len,
                    world as u32,
                    bitmap.owner,
                    dense.destination_kind(),
                    count,
                    stream,
                )
            })?;
            crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                cudaMemcpyAsync(
                    (&mut accepted as *mut u64).cast(),
                    count.cast(),
                    8,
                    2,
                    stream,
                )
            })
        })();
        if let Err(error) = submit {
            // Some peer operations can already be posted. Retire the
            // communicator and its stream before releasing either scratch buffer.
            self.signal_packet_failure();
            self.comm.abort_once();
            unsafe {
                cudaStreamSynchronize(stream);
            }
            return Err(error);
        }
        self.wait_boundary_stream()?;
        let segment = self.segments[0].first_mut().ok_or("XOR_PULL_COUNTERS")?;
        crate::generic_native::checked!(cudaMemcpy, unsafe {
            cudaMemcpy(
                segment.counts.at(future as usize * 8),
                (&accepted as *const u64).cast(),
                8,
                1,
            )
        })?;
        segment.banks[future as usize] = accepted;
        self.bank_totals[future as usize] = accepted;
        self.peak_live_rows = self.peak_live_rows.max(self.bank_totals.iter().sum());
        if self.reuse_dense_pull_workspace {
            self.dense_pull_workspace = Some(workspace);
        }
        Ok(DensePullExecution {
            tail,
            reused_workspace,
            frontier_clear_bytes_avoided,
        })
    }

    pub(super) fn record_committed_dense_pull(
        &mut self,
        source_depth: u64,
        execution: Option<DensePullExecution>,
    ) {
        let Some(execution) = execution else {
            return;
        };
        self.dense_pull_layers += 1;
        self.dense_first_pull_depth.get_or_insert(source_depth);
        self.dense_pull_workspace_reused_layers += u64::from(execution.reused_workspace);
        self.dense_pull_frontier_clear_bytes_avoided = self
            .dense_pull_frontier_clear_bytes_avoided
            .saturating_add(execution.frontier_clear_bytes_avoided);
        if execution.tail {
            self.dense_tail_pull_layers += 1;
            self.dense_first_tail_pull_depth.get_or_insert(source_depth);
        }
    }

    /// Consecutive Pulls reuse scratch only after the previous CUDA/NCCL
    /// stream wait. This also releases it before terminal output sampling.
    pub(crate) fn release_dense_pull_workspace(&mut self) {
        self.dense_pull_workspace = None;
    }

    /// Reassign a pair of logical owners at a drained boundary.
    /// Archive and path consumers keep their original rank-local ownership.
    pub(crate) fn maybe_swap_dense_owners(
        &mut self,
        visited_count: u64,
        profile_max_layers: Option<u32>,
        boundary_stop: impl Fn() -> u32,
    ) -> Result<u32> {
        let migrations = &self.dense_owner_migrations;
        let forced = migrations.forced_depths.binary_search(&self.depth).is_ok();
        if (!forced
            && (!self.dense_owner_adaptation_enabled
                || self.depth < migrations.next_decision_depth))
            || self.plan.world < 2
            || self.plan.shards != 1
            || self.ownership.is_some()
            || self.capacity_limit.is_some()
            || self.pack4.is_some()
            || !self.packet_supports_dense_owner_swap()
        {
            return Ok(0);
        }
        let Some(bitmap) = &self.bitmap else {
            return Ok(0);
        };
        let world = self.plan.world as usize;
        let Some(_) = &bitmap.dense else {
            return Ok(0);
        };
        if bitmap.domain.total < world as u64
            || bitmap.owner_page != 0
            || bitmap.xor.is_some()
            || bitmap.dense_pull.is_some()
        {
            return Ok(0);
        }
        let joint = self.generation_staging.is_some();
        if joint && !forced && (!owner_pipeline_policy() || owner_boundary_gather().is_none()) {
            self.dense_owner_migrations.joint_status = Some("INCOMPLETE_PIPELINE_OBSERVATIONS");
            self.dense_owner_migrations.joint_decision_depth = Some(self.depth);
            return Ok(0);
        }
        let delegation_saving = if joint {
            let ready = self
                .generation_staging
                .as_ref()
                .is_some_and(|staging| staging.owner_cutover_ready());
            let saving = ready
                .then(|| {
                    self.fixed_visited_delegation_saving(
                        &self.dense_owner_previous_counts,
                        &self.dense_owner_migrations.joint_rates,
                    )
                })
                .flatten();
            let migrations = &mut self.dense_owner_migrations;
            migrations.joint_decision_depth = Some(self.depth);
            migrations.joint_delegation_saving_ns =
                saving.map(|ns| ns.min(u128::from(u64::MAX)) as u64);
            migrations.joint_status = Some(if forced {
                "FORCED_OWNER_MIGRATION"
            } else {
                "INCOMPLETE_OBSERVATIONS"
            });
            if !ready || !forced && saving.is_none() {
                return Ok(0);
            }
            saving.unwrap_or(0)
        } else {
            0
        };
        let bitmap = self.bitmap.as_ref().ok_or("BITMAP_MIGRATION_LAYOUT")?;
        let dense = bitmap.dense.as_ref().ok_or("BITMAP_MIGRATION_LAYOUT")?;
        let migrations = &self.dense_owner_migrations;
        let partition =
            crate::permutation_bitmap::BitmapPartition::new(bitmap.domain.total, self.plan.world)?;
        let before: Vec<_> = self
            .host_owner_map
            .iter()
            .map(|&owner| owner as usize)
            .collect();
        if before.len() != world {
            return Err("BITMAP_MIGRATION_OWNER_MAP".into());
        }
        let mut words_by_rank = vec![0; world];
        for (owner, &rank) in before.iter().enumerate() {
            if rank >= world || words_by_rank[rank] != 0 {
                return Err("BITMAP_MIGRATION_OWNER_MAP".into());
            }
            words_by_rank[rank] = partition.owner_bytes(owner as u32)? / 8;
        }
        let indexed = active_index_requested()
            && dense.fns.active.is_some()
            && words_by_rank
                .iter()
                .any(|words| active_tile_capacity(words.div_ceil(8)).is_some());
        if indexed && dense.fns.active.and_then(|fns| fns.rebuild).is_none() {
            // An older CUDA library can keep using its original sparse arena.
            // It cannot migrate this layout without dropping that optimization.
            return Ok(0);
        }
        let (left, right, estimate) = if forced {
            (0, 1, None)
        } else {
            let rates = migrations.generation_rates.latest();
            if self.depth < 2 || rates.len() != world {
                return Ok(0);
            }
            let (critical, _) = (0..world)
                .map(|rank| {
                    (
                        rank,
                        u128::from(self.counts[rank]) * u128::from(rates[rank]),
                    )
                })
                .max_by_key(|&(_, time)| time)
                .unwrap();
            let (startup_ns, word_ns) = owner_swap_link_cost();
            let horizon = crate::segmented_strategy::dense_owner_swap_horizon(
                bitmap.domain.total,
                visited_count,
                self.depth,
                profile_max_layers,
            );
            let unseen_ranks = bitmap.domain.total.saturating_sub(visited_count);
            let best = (0..world)
                .filter(|&rank| rank != critical)
                .filter_map(|rank| {
                    let pair = (critical.min(rank), critical.max(rank));
                    if migrations.rejected_pairs.contains(&pair) {
                        return None;
                    }
                    let (producer_saving, rate_difference) = migrations.generation_rates.estimate(
                        &self.counts,
                        &self.dense_owner_previous_counts,
                        (critical, rank),
                    );
                    let saving = if owner_pipeline_policy() || joint {
                        producer_saving.min(migrations.pipeline_times.saving_cap((critical, rank)))
                    } else {
                        producer_saving
                    }
                    .saturating_sub(delegation_saving);
                    // Each direction copies visited and both frontier banks. Use
                    // serialized cost as a conservative estimate even when links overlap.
                    let words =
                        u128::from(words_by_rank[critical]) + u128::from(words_by_rank[rank]);
                    let rebuild = if indexed {
                        // Two read-only local plane scans per rank at 4 GB/s,
                        // plus one kernel startup per nonempty bank (at most four).
                        4 * 20_000 + 2 * words * 2
                    } else {
                        0
                    };
                    let model_cost =
                        6 * u128::from(startup_ns) + 3 * words * u128::from(word_ns) + rebuild;
                    let observed_cost =
                        migrations.observed_cost_ns.get(&pair).copied().unwrap_or(0);
                    let cost = model_cost.max(u128::from(observed_cost));
                    let forecast = owner_swap_generation_forecast(
                        saving,
                        if owner_pipeline_policy() || joint {
                            horizon.min(1)
                        } else {
                            horizon
                        },
                        unseen_ranks,
                        rate_difference,
                    );
                    let gain = forecast.checked_sub(cost)?;
                    (gain != 0).then_some((gain, rank, saving, cost))
                })
                .max_by_key(|&(gain, rank, _, _)| (gain, rank));
            let Some((_, candidate, saving, cost)) = best else {
                if joint {
                    self.dense_owner_migrations.joint_status = Some("FIXED_VISITED_RETAINED");
                }
                return Ok(0);
            };
            (critical, candidate, Some((saving, cost)))
        };
        let pair = (left.min(right), left.max(right));
        // The last layer vote can predate a cancellation or deadline.
        // Only the ranks about to migrate need an additional boundary vote.
        let boundary_started = Instant::now();
        let stop = self.collective_stop(boundary_stop())?;
        if stop != 0 {
            return Ok(stop);
        }
        let bitmap = self.bitmap.as_ref().ok_or("BITMAP_MIGRATION_LAYOUT")?;
        let dense = bitmap.dense.as_ref().ok_or("BITMAP_MIGRATION_LAYOUT")?;
        let rank = self.rank as usize;
        let donor = if rank == left {
            right
        } else if rank == right {
            left
        } else {
            rank
        };
        let moving = donor != rank;
        let migration_started = Instant::now();
        let mut after = before.clone();
        for owner in &mut after {
            if *owner == left {
                *owner = right;
            } else if *owner == right {
                *owner = left;
            }
        }
        let mut logical_words = Vec::with_capacity(world);
        let mut destination_words = vec![0; world];
        let mut source_rows = vec![0; world];
        for (owner, (&source, &destination)) in before.iter().zip(&after).enumerate() {
            let words = words_by_rank[source];
            source_rows[source] = partition.owner_len(owner as u32)?;
            logical_words.push(words);
            destination_words[destination] = words;
        }
        let new_owner = before
            .iter()
            .position(|&owner| owner == donor)
            .ok_or("BITMAP_MIGRATION_OWNER_MAP")? as u32;
        let new_owner_len = partition.owner_len(new_owner)?;
        let new_bank_bytes = usize::try_from(partition.owner_bytes(new_owner)?.max(8))
            .map_err(|_| "BITMAP_MIGRATION_OFFSET")?;
        let mut copies = crate::segmented_strategy::bitmap_owner_copies(
            &before,
            &after,
            &logical_words,
            &words_by_rank,
            &destination_words,
        )?;
        copies.retain(|copy| copy.source != copy.destination);
        let stream = self.base.stream.ptr;
        let current_bank = (self.depth % 2) as usize;
        let committed_banks = (self.dense_owner_previous_counts.len() == world).then(|| {
            let banks_at = |peer: usize| {
                owner_swap_banks(
                    current_bank,
                    self.counts[peer],
                    self.dense_owner_previous_counts[peer],
                )
            };
            (banks_at(rank), banks_at(donor))
        });
        let mut forced_budget = None;
        let allocation = (|| -> Result<_> {
            if before.get(bitmap.owner as usize) != Some(&rank) {
                return Err("BITMAP_MIGRATION_OWNER_MAP".into());
            }
            // Both bank counts were already exchanged when their respective
            // layers committed. Each rank checks its own physical banks before
            // any rank can use the cached counts to move them.
            if let Some((local, _)) = committed_banks {
                if local != self.bank_totals
                    || local[0].saturating_add(local[1]) > source_rows[rank]
                {
                    return Err("BITMAP_MIGRATION_FRONTIER_COUNT".into());
                }
            }
            let packet = self
                .packet
                .as_ref()
                .ok_or("BITMAP_MIGRATION_PACKET_LAYOUT")?
                .prepare_dense_owner_swap(
                    self.depth,
                    bitmap.domain.total,
                    self.plan.world,
                    bitmap.owner,
                    new_owner,
                    joint,
                )?;
            let device = bitmap.bits.device;
            if moving && self.segments[0].len() != 1 {
                return Err("BITMAP_MIGRATION_COUNTER_LAYOUT".into());
            }
            let workspace = moving
                .then(|| {
                    dense
                        .fns
                        .workspace(new_owner_len, indexed, dense.prefix_fns)
                })
                .transpose()?;
            // Free memory already excludes the entire old arena. Parent
            // staging belongs to the physical worker and moves at publication.
            let needed = workspace.map_or(0, |layout| layout.required(new_bank_bytes as u64));
            let staged_bytes = u64::try_from(needed).map_err(|_| "BITMAP_MIGRATION_OFFSET")?;
            let planes = if let Some(workspace) = workspace {
                let (free, _) = super::segment_sizing_memory_info()?;
                let available = (free as u64).saturating_sub(self.reserve_bytes);
                if forced {
                    forced_budget = Some((staged_bytes, available));
                }
                if needed > u128::from(available) {
                    return Err("BITMAP_MIGRATION_NO_VRAM".into());
                }
                let bits = RawBuffer::try_new(new_bank_bytes, device)?
                    .ok_or("BITMAP_MIGRATION_NO_VRAM")?;
                let next = DenseBitmap::try_new(
                    dense.fns,
                    new_bank_bytes,
                    workspace,
                    None,
                    device,
                    stream,
                )?
                .ok_or("BITMAP_MIGRATION_NO_VRAM")?;
                Some((bits, next))
            } else {
                None
            };
            Ok((planes, staged_bytes, packet))
        })();
        let local_status = match allocation.as_ref() {
            Ok(_) => 0,
            Err(error)
                if matches!(
                    error.as_str(),
                    "BITMAP_MIGRATION_NO_VRAM"
                        | "DENSE_BITMAP_NO_VRAM"
                        | "DENSE_BITMAP_PARENT_NO_VRAM"
                ) =>
            {
                1
            }
            Err(_) => 2,
        };
        let prepare_finished = Instant::now();
        let decision = self.vote(local_status)?;
        let prepare_voted = Instant::now();
        if forced {
            self.dense_owner_migrations
                .forced_preparations
                .push(ForcedOwnerPreparation {
                    depth: self.depth,
                    required_bytes: forced_budget.map(|(required, _)| required),
                    available_bytes: forced_budget.map(|(_, available)| available),
                    local_outcome: match local_status {
                        0 if !moving => "NO_LOCAL_ALLOCATION",
                        0 => "PREPARED",
                        1 => "NO_VRAM",
                        _ => "ERROR",
                    },
                    collective_outcome: match decision {
                        0 => "ACCEPTED",
                        1 => "NO_VRAM",
                        _ => "ERROR",
                    },
                });
        }
        match decision {
            0 => {}
            1 => {
                // This map assigns the same replacement extents at the next
                // layer. A successful change can make a different map feasible.
                self.dense_owner_migrations.rejected_pairs.insert(pair);
                self.dense_owner_migrations.memory_rejections = self
                    .dense_owner_migrations
                    .memory_rejections
                    .saturating_add(1);
                if joint {
                    self.dense_owner_migrations.joint_status =
                        Some("OWNER_MIGRATION_MEMORY_REFUSED");
                }
                return Ok(0);
            }
            _ => {
                allocation?;
                return Err("BITMAP_MIGRATION_PEER_PREPARE".into());
            }
        }
        let (planes, staged_bytes, packet) = allocation?;
        let banks = if let Some((_, incoming)) = committed_banks {
            incoming
        } else {
            self.gather_dense_owner_banks(donor, current_bank, &source_rows)?
        };
        let bank_sync_finished = Instant::now();
        let stop = self.copy_dense_owner_planes(
            planes.as_ref(),
            &copies,
            new_owner_len,
            [banks[0], banks[1]],
            boundary_stop,
        )?;
        if stop != 0 {
            return Ok(stop);
        }
        let exchange_finished = Instant::now();
        let updated_map: Vec<_> = after.into_iter().map(|rank| rank as u32).collect();
        let uploaded = (|| -> Result<()> {
            let map_bytes = std::mem::size_of_val(updated_map.as_slice());
            if map_bytes != self.map.bytes {
                return Err("BITMAP_MIGRATION_OWNER_MAP".into());
            }
            if moving {
                let segment = &self.segments[0][0];
                crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                    cudaMemcpyAsync(
                        segment.counts.ptr,
                        banks.as_ptr().cast(),
                        2 * size_of::<u64>(),
                        1,
                        stream,
                    )
                })?;
            }
            // The layer, migration transfers, and index rebuild are drained.
            // The publication vote waits on the same stream before routing resumes.
            crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                cudaMemcpyAsync(
                    self.map.ptr,
                    updated_map.as_ptr().cast(),
                    map_bytes,
                    1,
                    stream,
                )
            })
        })();
        // A failure can leave some devices with the updated map or counters.
        // Abort the job on any upload error, without publishing host ownership.
        // On success the same vote reports the critical transfer time.
        let elapsed_micros = migration_started
            .elapsed()
            .as_nanos()
            .div_ceil(1_000)
            .min(u128::from(u32::MAX - 1)) as u32;
        let publication = self.vote(if uploaded.is_err() {
            u32::MAX
        } else {
            elapsed_micros
        });
        let observed_micros = match publication {
            Ok(value) => value,
            Err(error) => {
                // The queued copies may still reference the map and counts on host.
                self.signal_packet_failure();
                self.comm.abort_once();
                let _ = unsafe { cudaStreamSynchronize(stream) };
                return Err(error);
            }
        };
        if observed_micros == u32::MAX {
            uploaded?;
            return Err("BITMAP_MIGRATION_PUBLICATION".into());
        }
        uploaded?;
        let publish_finished = Instant::now();

        let range = |bank: usize| {
            (banks[bank] != 0)
                .then_some(Range {
                    shard: 0,
                    segment: 0,
                    bank: bank as u32,
                    begin: 0,
                    end: banks[bank],
                    logical_start: 0,
                })
                .into_iter()
                .collect()
        };
        // Every rank has drained the source epoch and published device counts
        // and routing map. Resume neither generation nor receive with the old
        // logical owner encoded in the packet binding.
        self.packet
            .as_mut()
            .expect("packet runtime prepared before owner publication")
            .publish_dense_owner_swap(packet);
        self.host_owner_map = updated_map;
        if let Some(staging) = &mut self.generation_staging {
            staging.owner_map_changed(self.depth);
            self.generation_rates.fill(0);
        }
        self.counts.swap(left, right);
        if self.dense_owner_previous_counts.len() == world {
            self.dense_owner_previous_counts.swap(left, right);
        }
        let bitmap = self.bitmap.as_mut().unwrap();
        if let Some((bits, mut dense)) = planes {
            let previous = bitmap.dense.as_mut().unwrap();
            dense.parents = previous.parents.take();
            dense
                .sparse_layers_indexed
                .set(previous.sparse_layers_indexed.get());
            dense
                .page_layers_indexed
                .set(previous.page_layers_indexed.get());
            dense
                .clustered_page_layers
                .set(previous.clustered_page_layers.get());
            dense
                .sequential_layers_indexed
                .set(previous.sequential_layers_indexed.get());
            dense.scanned_tiles.set(previous.scanned_tiles.get());
            dense.migration_rebuilt_banks.set(
                dense
                    .migration_rebuilt_banks
                    .get()
                    .saturating_add(previous.migration_rebuilt_banks.get()),
            );
            bitmap.bits = bits;
            bitmap.dense = Some(dense);
            bitmap.owner = new_owner;
            bitmap.owner_len = new_owner_len;
            self.layout = DenseBitmap::counter_layout(new_owner_len);
            self.segments[0][0].desc.capacity = self.layout.rows_per_bank;
            self.segments[0][0].banks = banks;
            self.bank_totals = banks;
            self.peak_live_rows = self.peak_live_rows.max(banks[0] + banks[1]);
            self.current = range(current_bank);
            self.previous = range(1 - current_bank);
            self.dense_previous_snapshot = None;
            self.previous_snapshot_valid = false;
        }
        let sent_bytes = if moving {
            3 * 8 * words_by_rank[rank]
        } else {
            0
        };
        let observed_ns = u64::from(observed_micros) * 1_000;
        let installed = Instant::now();
        let migrations = &mut self.dense_owner_migrations;
        if migrations.first_cutover_timing.is_none() {
            migrations.first_cutover_timing = Some(OwnerCutoverTiming {
                reused_committed_bank_counts: committed_banks.is_some(),
                entry_vote_ns: elapsed_ns(boundary_started, migration_started),
                prepare_ns: elapsed_ns(migration_started, prepare_finished),
                prepare_vote_ns: elapsed_ns(prepare_finished, prepare_voted),
                bank_sync_ns: elapsed_ns(prepare_voted, bank_sync_finished),
                plane_exchange_rebuild_ns: elapsed_ns(bank_sync_finished, exchange_finished),
                publish_ns: elapsed_ns(exchange_finished, publish_finished),
                install_retire_ns: elapsed_ns(publish_finished, installed),
                local_total_ns: elapsed_ns(boundary_started, installed),
            });
        }
        migrations
            .generation_rates
            .invalidate_moved_ranks(left, right);
        migrations.pipeline_times.invalidate();
        migrations.joint_rates = Default::default();
        if joint {
            migrations.joint_status = Some(if forced {
                "FORCED_OWNER_MIGRATION"
            } else {
                "OWNER_MIGRATION_SELECTED"
            });
        }
        migrations.depths.push(self.depth);
        migrations.swap_pairs.push(pair);
        migrations.sent_bytes = migrations.sent_bytes.saturating_add(sent_bytes);
        migrations.peak_staged_bytes = migrations.peak_staged_bytes.max(staged_bytes);
        migrations.seconds += migration_started.elapsed().as_secs_f64();
        migrations.critical_ns = migrations.critical_ns.saturating_add(observed_ns);
        migrations.rejected_pairs.clear();
        let pair_cost = migrations.observed_cost_ns.entry(pair).or_default();
        *pair_cost = (*pair_cost).max(observed_ns);
        if let Some((saving, cost)) = estimate {
            migrations.first_estimate.get_or_insert((
                saving.min(u128::from(u64::MAX)) as u64,
                cost.min(u128::from(u64::MAX)) as u64,
            ));
            migrations.next_decision_depth =
                next_owner_decision(self.depth, cost.max(u128::from(observed_ns)), saving);
        } else {
            migrations.next_decision_depth = self.depth.saturating_add(2);
        }
        eprintln!(
            "DENSE_OWNER_SWAP rank={} depth={} bitmap_owner={}",
            self.rank, self.depth, bitmap.owner
        );
        Ok(0)
    }

    /// A forced swap can run with adaptation disabled and no retained count
    /// history. Read both banks from each rank in that case.
    fn gather_dense_owner_banks(
        &mut self,
        donor: usize,
        current_bank: usize,
        source_rows: &[u64],
    ) -> Result<[u64; 3]> {
        use mgbfs_cuda::ffi::mgbfs_nccl_all_gather_pair_u64;

        let stream = self.base.stream.ptr;
        let counters_staged = crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
            cudaMemcpyAsync(
                self.control.at(32),
                self.bank_totals.as_ptr().cast(),
                2 * size_of::<u64>(),
                1,
                stream,
            )
        });
        // The vote drains the same stream before any rank issues the gather.
        if self.vote(u32::from(counters_staged.is_err()))? != 0 {
            counters_staged?;
            return Err("BITMAP_MIGRATION_COUNTER_STAGE".into());
        }
        counters_staged?;

        let mut bank_counts = vec![0u64; 2 * source_rows.len()];
        let submitted = (|| -> Result<()> {
            crate::generic_native::checked!(mgbfs_nccl_all_gather_pair_u64, unsafe {
                mgbfs_nccl_all_gather_pair_u64(
                    self.comm.ptr,
                    self.control.at(32),
                    self.control.at(64),
                    stream,
                )
            })?;
            crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                cudaMemcpyAsync(
                    bank_counts.as_mut_ptr().cast(),
                    self.control.at(64),
                    bank_counts.len() * size_of::<u64>(),
                    2,
                    stream,
                )
            })
        })();
        if let Err(error) = submitted.and_then(|()| self.wait_boundary_stream()) {
            if !self.comm.aborted.get() {
                self.signal_packet_failure();
            }
            // Keep the readback buffer live even if submission fails before
            // the boundary wait can take responsibility for draining it.
            self.comm.abort_and_drain(stream);
            return Err(error);
        }
        if bank_counts
            .chunks_exact(2)
            .enumerate()
            .any(|(rank, counts)| {
                counts[current_bank] != self.counts[rank]
                    || counts[0].saturating_add(counts[1]) > source_rows[rank]
            })
        {
            return Err("BITMAP_MIGRATION_FRONTIER_COUNT".into());
        }
        Ok([bank_counts[donor * 2], bank_counts[donor * 2 + 1], 0])
    }

    /// Populate independently allocated bitmap planes at a drained layer boundary.
    /// Vote on stop after draining all copies. The caller can discard staged
    /// planes without changing live ownership if any rank requests a stop.
    fn copy_dense_owner_planes(
        &mut self,
        staged: Option<&(RawBuffer, DenseBitmap)>,
        copies: &[BitmapOwnerCopy],
        owner_len: u64,
        counts: [u64; 2],
        boundary_stop: impl FnOnce() -> u32,
    ) -> Result<u32> {
        self.connect_packet_control()?;
        let rank = self.rank as usize;
        let world = self.plan.world as usize;
        let stream = self.base.stream.ptr;
        let prepared = (|| -> Result<_> {
            let wire = crate::segmented_packet_transport::packet_wire_kernel()?;
            let Some((staged_bits, new_dense)) = staged else {
                if copies
                    .iter()
                    .any(|copy| copy.source == rank || copy.destination == rank)
                {
                    return Err("BITMAP_MIGRATION_PLANES".into());
                }
                return Ok((Vec::new(), wire));
            };
            let old = self
                .bitmap
                .as_ref()
                .ok_or("BITMAP_MIGRATION_REQUIRES_DENSE")?;
            let old_dense = old
                .dense
                .as_ref()
                .ok_or("BITMAP_MIGRATION_REQUIRES_DENSE")?;
            if old.bits.ptr == staged_bits.ptr || old_dense.banks.ptr == new_dense.banks.ptr {
                return Err("BITMAP_MIGRATION_PLANES".into());
            }
            let source = [
                (old.bits.ptr, old.bits.bytes),
                (old_dense.bank(0).cast(), old_dense.bank_bytes),
                (old_dense.bank(1).cast(), old_dense.bank_bytes),
            ];
            let destination = [
                (staged_bits.ptr, staged_bits.bytes),
                (new_dense.bank(0).cast(), new_dense.bank_bytes),
                (new_dense.bank(1).cast(), new_dense.bank_bytes),
            ];
            let bytes = |offset: u64| {
                usize::try_from(offset)
                    .ok()
                    .and_then(|n| n.checked_mul(size_of::<u64>()))
                    .ok_or("BITMAP_MIGRATION_OFFSET")
            };
            let mut local = Vec::new();
            for copy in copies {
                if copy.source >= world || copy.destination >= world || copy.words == 0 {
                    return Err("BITMAP_MIGRATION_RANK".into());
                }
                if copy.source != rank && copy.destination != rank {
                    continue;
                }
                let width = bytes(copy.words)?;
                let pointer = |(base, capacity): (*mut c_void, usize), offset| -> Result<_> {
                    let offset = bytes(offset)?;
                    if offset.checked_add(width).map_or(true, |end| end > capacity) {
                        return Err("BITMAP_MIGRATION_PLANES".into());
                    }
                    Ok(unsafe { base.cast::<u8>().add(offset).cast::<c_void>() })
                };
                for plane in 0..3 {
                    let from = (copy.source == rank)
                        .then(|| pointer(source[plane], copy.source_word))
                        .transpose()?;
                    let to = (copy.destination == rank)
                        .then(|| pointer(destination[plane], copy.destination_word))
                        .transpose()?;
                    local.push((copy, from, to, width));
                }
            }
            Ok((local, wire))
        })();
        // No participant may submit NCCL until all local pointers are admitted.
        if self.vote(u32::from(prepared.is_err()))? != 0 {
            prepared?;
            return Err("BITMAP_MIGRATION_PREPARE".into());
        }
        let (local, wire) = prepared?;
        let transfer = (|| -> Result<u32> {
            for (copy, from, to, width) in local {
                if let (Some(from), Some(to)) = (from, to) {
                    crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                        cudaMemcpyAsync(to, from, width, 3, stream)
                    })?;
                } else {
                    let (ptr, peer, send) = match (from, to) {
                        (Some(from), _) => (from, copy.destination, 1),
                        (_, Some(to)) => (to, copy.source, 0),
                        _ => unreachable!("local migration copy has an endpoint"),
                    };
                    crate::generic_native::checked!(mgbfs_nccl_segment_packet_v1, unsafe {
                        wire(self.comm.ptr, ptr, width as u64, peer as u32, send, stream)
                    })?;
                }
            }
            if let Some((_, dense)) = staged {
                // The wire receives and the data-dependent index rebuild use
                // the same stream. Existing boundary wait covers both.
                dense.rebuild_migrated_index(owner_len, counts, stream)?;
            }
            self.wait_boundary_stream()?;
            if self
                .dense_owner_migrations
                .forced_depths
                .binary_search(&self.depth)
                .is_ok()
                && std::env::var("MGBFS_SEGMENT_TEST_DENSE_OWNER_COPY_CANCEL_RANK")
                    .ok()
                    .and_then(|value| value.parse::<usize>().ok())
                    == Some(rank)
            {
                // Request cancellation on just this rank after all copies are safe to discard.
                crate::generic_run::CANCELLED.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            self.vote(boundary_stop())
        })();
        if transfer.is_err() {
            self.signal_packet_failure();
            self.comm.abort_once();
            // Both allocations are still owned by the caller while draining.
            let _ = unsafe { cudaStreamSynchronize(stream) };
        }
        transfer
    }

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

#[cfg(test)]
mod xor_pull_peer_tests {
    use super::{pull_peer, xor_pull_peers};
    use std::collections::BTreeSet;

    #[test]
    fn sparse_xor_pull_matches_every_push_layer_with_permuted_owners() {
        const WORLD: u32 = 8;
        let owner_map = [6, 2, 5, 0, 7, 3, 1, 4];
        let masks = [1u64, 9, 2, 18, 4, 32, 64, 128];
        let (remote_generators, deltas) = xor_pull_peers(&masks, WORLD);
        assert_eq!(remote_generators, 5);
        assert_eq!(deltas, [1, 2, 4]);
        let mut frontier = BTreeSet::from([13u64]);
        let mut visited = frontier.clone();
        while !frontier.is_empty() {
            let expected: BTreeSet<_> = frontier
                .iter()
                .flat_map(|&vertex| masks.iter().map(move |&mask| vertex ^ mask))
                .filter(|vertex| !visited.contains(vertex))
                .collect();
            let mut by_rank = [0u32; WORLD as usize];
            for &vertex in &frontier {
                by_rank[owner_map[(vertex % u64::from(WORLD)) as usize] as usize] |=
                    1u32 << (vertex / u64::from(WORLD));
            }
            let mut next = BTreeSet::new();
            for owner in 0..WORLD {
                let mut planes = [None; WORLD as usize];
                planes[owner as usize] = Some(by_rank[owner_map[owner as usize] as usize]);
                for &delta in &deltas {
                    let (peer_owner, peer_rank) = pull_peer(owner, delta, &owner_map, false);
                    planes[peer_owner] = Some(by_rank[peer_rank as usize]);
                    assert_eq!(
                        pull_peer(peer_owner as u32, delta, &owner_map, false).1,
                        owner_map[owner as usize]
                    );
                }
                for local in 0u64..32 {
                    let vertex = local * u64::from(WORLD) + u64::from(owner);
                    if !visited.contains(&vertex)
                        && masks.iter().any(|&mask| {
                            let predecessor = vertex ^ mask;
                            let plane = planes[(predecessor % u64::from(WORLD)) as usize]
                                .expect("missing peer plane");
                            plane & (1u32 << (predecessor / u64::from(WORLD))) != 0
                        })
                    {
                        next.insert(vertex);
                    }
                }
            }
            assert_eq!(next, expected);
            visited.extend(&next);
            frontier = next;
        }
        assert_eq!(visited.len(), 256);
    }
}
