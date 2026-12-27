//! Sources for compact ranked routing from rank-local explicit adjacency.

use super::{
    check_packet_stop, cudaMemcpy, cudaMemcpyAsync, cudaMemsetAsync, read_route_counts,
    DenseAdjacentRankArgs, DenseWeightedAdjacentRouteFn, Packet, PacketCodec, PacketLayerStats,
    PacketResult, PacketRuntime, PacketSourceScratch, PinnedStatus, Range, RawBuffer, RouteSpan,
    SegmentedDistributedBfs, ShardRun, StagedSend, PACKET_ROUTE_STATUS_BYTES,
    PACKET_ROUTE_STATUS_WORDS,
};
use crate::permutation_bitmap::BitmapOwnerIntervals;
use crate::segmented_distributed_native::{CsrSenderFilter, WEIGHTED_RANK_INTERVAL_LAYOUT};
use mgbfs_core::{
    csr::{CsrEdge, CsrEdgeCursor, CsrShard, CsrShardSpec},
    Result,
};
use std::{
    cell::RefCell,
    ffi::c_void,
    mem::size_of,
    ptr,
    rc::Rc,
    slice,
    time::{Duration, Instant},
};

const TILE_ROWS: u32 = 4096;
const LOCAL_CLAIM_ROWS: u32 = 1 << 16;
// Poll the transport and the sticky device error at least once per Mi-edge.
const LOCAL_CLAIM_BURST: u64 = 16 * LOCAL_CLAIM_ROWS as u64;
const UPLOAD_BYTES: usize = 1 << 20;
const SENDER_CACHE_SLOTS: u32 = 1 << 16;
const MAX_PACKET_BATCH_WAVES: u64 = 8;
const MAX_PACKET_BATCH_DWELL: Duration = Duration::from_millis(1);
const MIN_PACKET_BATCH_SAVINGS: u64 = 8;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PacketBatchMode {
    Off,
    Forced,
    Auto,
}

impl PacketBatchMode {
    pub(super) fn from_environment() -> Self {
        match std::env::var("MGBFS_SEGMENT_CSR_PACKET_BATCH").as_deref() {
            Ok("1") => Self::Forced,
            Ok("auto") => Self::Auto,
            _ => Self::Off,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Forced => "forced",
            Self::Auto => "auto",
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct PacketBatchLayer {
    enabled: bool,
    degree_windows: u64,
    degree_edges: u64,
    remote_spans: u64,
    actual_packets: u64,
    shadow_packets: u64,
    expired_flushes: u64,
    peak_staging_micros: u64,
}

impl PacketBatchLayer {
    fn predicts_savings(self) -> bool {
        let saved = self.remote_spans.saturating_sub(self.shadow_packets);
        saved >= MIN_PACKET_BATCH_SAVINGS && saved >= self.remote_spans.div_ceil(4)
    }
}

struct PacketBatchPolicy {
    mode: PacketBatchMode,
    tx_carousel: bool,
    rx_carousel: bool,
    last_positive_depth: Option<u64>,
    total: PacketBatchLayer,
    committed_batched_layers: u64,
    first_batched_source_depth: Option<u64>,
}

impl PacketBatchPolicy {
    fn auto_eligible(&self, device_adjacency: bool) -> bool {
        self.mode == PacketBatchMode::Auto
            && device_adjacency
            && self.tx_carousel
            && self.rx_carousel
    }

    fn commit(&mut self, depth: u64, observation: PacketBatchLayer) {
        if observation.remote_spans != 0 {
            self.last_positive_depth = observation.predicts_savings().then_some(depth);
        } else if self
            .last_positive_depth
            .is_some_and(|last| depth.saturating_sub(last) >= 2)
        {
            // Alternating owner waves need to retain the last real sample
            // across one idle layer. A longer gap is a change in work mix.
            self.last_positive_depth = None;
        }
        if observation.enabled && observation.remote_spans > 0 {
            self.committed_batched_layers += 1;
            self.first_batched_source_depth.get_or_insert(depth);
        }
        let total = &mut self.total;
        total.degree_windows += observation.degree_windows;
        total.degree_edges += observation.degree_edges;
        total.remote_spans += observation.remote_spans;
        total.actual_packets += observation.actual_packets;
        total.shadow_packets += observation.shadow_packets;
        total.expired_flushes += observation.expired_flushes;
        total.peak_staging_micros = total
            .peak_staging_micros
            .max(observation.peak_staging_micros);
    }
}
pub(super) const PREEXPANDED_ROUTE_SYMBOL: &[u8] =
    b"mgbfs_segmented_compact_preexpanded_weighted_rank_v1\0";
pub(super) const LOCAL_PREEXPANDED_ROUTE_SYMBOL: &[u8] =
    b"mgbfs_segmented_compact_preexpanded_local_rank_v1\0";
const BINARY_PARTITION_SYMBOL: &[u8] = b"mgbfs_segmented_compact_csr_binary_partition_v1\0";
const FILTERED_PARTITION_SYMBOL: &str = "mgbfs_segmented_compact_csr_filtered_partition_v1";
const FUSED_FILL_SYMBOL: &str = "mgbfs_segmented_compact_csr_fused_fill_v1";
const SPLIT_LOCAL_SYMBOL: &str = "mgbfs_segmented_compact_csr_split_local_v1";
const REMOTE_ONLY_SYMBOL: &str = "mgbfs_segmented_compact_csr_remote_only_v1";
const DEGREE_ROUTE_SYMBOL: &str = "mgbfs_segmented_compact_csr_remote_only_v2";

// Optional local extension. An older DSO, or even one missing a single
// symbol, keeps the v1 bit directory and its original queue bounds.
#[derive(Clone, Copy)]
struct DegreeKernels {
    mark: *mut c_void,
    prefix: *mut c_void,
    route: *mut c_void,
}

fn degree_kernels(lookup: impl Fn(&'static [u8]) -> *mut c_void) -> Option<DegreeKernels> {
    let mark = lookup(b"mgbfs_csr_mark_remote_rows_v2\0");
    let prefix = lookup(b"mgbfs_csr_frontier_locality_v2\0");
    let route = lookup(b"mgbfs_segmented_compact_csr_remote_only_v2\0");
    (!mark.is_null() && !prefix.is_null() && !route.is_null()).then_some(DegreeKernels {
        mark,
        prefix,
        route,
    })
}

fn degree_window(total: u64, remote: u32, queue: u32) -> bool {
    // A saturated u16 count always exceeds the largest accepted queue.
    queue <= 32_768
        && remote != 0
        && remote <= queue
        && total > u64::from(queue)
        && total <= (16 * u64::from(queue)).min(1 << 18)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SplitMode {
    Radix,
    RemoteOnly,
}

impl SplitMode {
    fn requested() -> Option<Self> {
        match std::env::var("MGBFS_SEGMENT_CSR_LOCAL_CLAIM").as_deref() {
            Ok("mixed") => Some(Self::Radix),
            Ok("mixed_compact") => Some(Self::RemoteOnly),
            _ => None,
        }
    }

    fn symbol(self) -> &'static str {
        match self {
            Self::Radix => SPLIT_LOCAL_SYMBOL,
            Self::RemoteOnly => REMOTE_ONLY_SYMBOL,
        }
    }

    fn resolve(self) -> Result<SplitLocalFn> {
        let function = match self {
            Self::Radix => load(b"mgbfs_segmented_compact_csr_split_local_v1\0"),
            Self::RemoteOnly => load(b"mgbfs_segmented_compact_csr_remote_only_v1\0"),
        };
        if function.is_null() {
            return Err(format!("CSR_MIXED_LOCAL_NATIVE_ABI:{}", self.symbol()));
        }
        Ok(unsafe { std::mem::transmute::<*mut c_void, SplitLocalFn>(function) })
    }
}

pub(super) fn mixed_local_claim_requested() -> bool {
    // Auto only considers the single-peer kernel. It needs no extra scratch,
    // so retain stock route admission and workspace for an exact fallback.
    SplitMode::requested().is_some()
}

fn certified_local_shard(edges: u64, local: u64) -> bool {
    // CsrShard::open counts every validated destination against the same
    // half-open interval the claim kernel checks again before touching bits.
    edges != 0 && local == edges
}

fn auto_split_refusal(edges: u64, local: u64) -> Option<&'static str> {
    // The measured win was on mixed, predominantly local shards. Require at
    // least one route tile and three local endpoints per remote endpoint.
    // This is a cost heuristic only. The kernel classifies every actual ID.
    if edges < u64::from(TILE_ROWS) {
        Some("small_shard")
    } else if local < edges - edges / 4 {
        Some("remote_heavy_shard")
    } else {
        None
    }
}

type PrefixFn = unsafe extern "C" fn(
    *const u64,
    u32,
    *const u64,
    u64,
    u64,
    *mut u64,
    *mut u32,
    *mut c_void,
) -> i32;
type LocalityPrefixFn = unsafe extern "C" fn(
    *const u64,
    u32,
    *const u64,
    u64,
    u64,
    *mut u64,
    *mut u32,
    *const u32,
    *mut c_void,
) -> i32;
type MarkRemoteRowsFn =
    unsafe extern "C" fn(*const u64, *const u64, u64, u64, u64, *mut u32, *mut c_void) -> i32;
type LocalClaimFn = unsafe extern "C" fn(
    *const CsrGatherView,
    u32,
    u64,
    u64,
    *mut u64,
    *mut u64,
    u32,
    *mut u64,
    *mut u32,
    *mut c_void,
) -> i32;
type GatherFn = unsafe extern "C" fn(
    *const u64,
    u32,
    *const u64,
    *const u64,
    *const u64,
    u64,
    u32,
    *mut u64,
    *mut c_void,
) -> i32;
type FusedFillFn = unsafe extern "C" fn(
    *const DenseAdjacentRankArgs,
    *const u64,
    *const CsrGatherView,
    *mut c_void,
    usize,
    u32,
    *mut c_void,
) -> i32;

type SplitLocalFn = unsafe extern "C" fn(
    *const DenseAdjacentRankArgs,
    *const u64,
    *const CsrGatherView,
    *mut u64,
    *mut u64,
    u32,
    *mut u64,
    *mut c_void,
    usize,
    u32,
    *mut c_void,
) -> i32;

#[repr(C)]
#[derive(Clone, Copy)]
struct CsrGatherView {
    parents: *const u64,
    offsets: *const u64,
    destinations: *const u64,
    prefix: *const u64,
    edge_begin: u64,
    parent_rows: u32,
    reserved: u32,
}
const _: [(); 48] = [(); size_of::<CsrGatherView>()];

type LayerPrefilterFn = unsafe extern "C" fn(
    *const DenseAdjacentRankArgs,
    *const u64,
    *mut u64,
    u32,
    *mut c_void,
    usize,
    u32,
    *mut c_void,
) -> i32;

pub(super) fn layer_prefilter_scratch_bytes(children: u32, buckets: u32) -> Result<usize> {
    let symbol = load(b"mgbfs_segmented_dense_prefilter_scratch_v2\0");
    if symbol.is_null() {
        return Err("CSR_DEVICE_SENDER_FILTER_SCRATCH_ABI".into());
    }
    let scratch = unsafe { std::mem::transmute::<*mut c_void, super::PrefilterScratchFn>(symbol) };
    let mut bytes = 0;
    crate::generic_native::checked!(csr_layer_prefilter_scratch_bytes, unsafe {
        scratch(children, buckets, &mut bytes)
    })?;
    Ok(bytes)
}

fn load(name: &'static [u8]) -> *mut c_void {
    unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr().cast()) }
}

struct DeviceSenderFilter {
    cache: RawBuffer,
    route: LayerPrefilterFn,
}

impl DeviceSenderFilter {
    fn new(device: i32, reserve: u64) -> Result<Self> {
        let route = load(b"mgbfs_segmented_compact_csr_layer_prefilter_v1\0");
        if route.is_null() {
            return Err("CSR_DEVICE_SENDER_FILTER_ROUTE_ABI".into());
        }
        let bytes = SENDER_CACHE_SLOTS as usize * size_of::<u64>();
        let (free, _) = crate::segmented_distributed_native::segment_sizing_memory_info()?;
        if bytes as u64 > (free as u64).saturating_sub(reserve) {
            return Err("CSR_DEVICE_SENDER_FILTER_BUDGET".into());
        }
        Ok(Self {
            cache: RawBuffer::try_new(bytes, device)?
                .ok_or("CSR_DEVICE_SENDER_FILTER_ALLOCATION")?,
            route: unsafe { std::mem::transmute::<*mut c_void, LayerPrefilterFn>(route) },
        })
    }

    fn clear(&self, stream: *mut c_void) -> Result<()> {
        crate::generic_native::checked!(cudaMemsetAsync, unsafe {
            cudaMemsetAsync(self.cache.ptr.cast(), 0xff, self.cache.bytes, stream)
        })
    }

    fn launch(
        &self,
        args: DenseAdjacentRankArgs,
        owner_ends: *const u64,
        scratch: &RawBuffer,
        max_rows: u32,
        stream: *mut c_void,
        partition: Option<LayerPrefilterFn>,
    ) -> Result<()> {
        let (route, symbol) = match partition {
            Some(route) => (route, FILTERED_PARTITION_SYMBOL),
            None => (self.route, "mgbfs_segmented_compact_csr_layer_prefilter_v1"),
        };
        crate::native_fault::begin(symbol, file!(), line!());
        let status = unsafe {
            route(
                &args,
                owner_ends,
                self.cache.ptr.cast(),
                SENDER_CACHE_SLOTS,
                scratch.ptr.cast(),
                scratch.bytes,
                max_rows,
                stream,
            )
        };
        crate::native_fault::finish(status)
    }
}

#[derive(Debug)]
struct DeviceRoute {
    gather_fn: *mut c_void,
    gather_symbol: &'static str,
    fused_fill: Option<*mut c_void>,
}

// Resolve the requested symbols before taking a resident snapshot or
// uploading any adjacency. Only the default route may decline device storage.
fn resolve_device_route(
    gather: Option<&str>,
    fused: bool,
    peer_route: bool,
    stock_route: bool,
    lookup: impl Fn(&'static [u8]) -> *mut c_void,
) -> Result<DeviceRoute> {
    let (abi, gather_symbol) = match gather {
        None | Some("scalar") => (b"mgbfs_csr_gather_v1\0", "mgbfs_csr_gather_v1"),
        Some("warp") => (b"mgbfs_csr_gather_v2\0", "mgbfs_csr_gather_v2"),
        Some("degree") => (b"mgbfs_csr_gather_v3\0", "mgbfs_csr_gather_v3"),
        _ => return Err("CSR_DEVICE_GATHER_OPTION".into()),
    };
    let gather_fn = lookup(abi);
    if gather_fn.is_null() && (gather.is_some() || fused) {
        return Err(format!("CSR_DEVICE_GATHER_NATIVE_ABI:{gather_symbol}"));
    }
    let fused_fill = if fused {
        if !peer_route {
            return Err("CSR_FUSED_FILL_WORLD_SIZE".into());
        }
        if !stock_route {
            return Err("CSR_FUSED_FILL_ROUTE_CONFIGURATION".into());
        }
        if gather_symbol != "mgbfs_csr_gather_v1" {
            return Err("CSR_FUSED_FILL_GATHER_CONFIGURATION".into());
        }
        let fill = lookup(b"mgbfs_segmented_compact_csr_fused_fill_v1\0");
        if fill.is_null() {
            return Err(format!("CSR_FUSED_FILL_NATIVE_ABI:{FUSED_FILL_SYMBOL}"));
        }
        Some(fill)
    } else {
        None
    };
    Ok(DeviceRoute {
        gather_fn,
        gather_symbol,
        fused_fill,
    })
}

struct DeviceAdjacency {
    payload: Rc<RawBuffer>,
    parents: RawBuffer,
    prefix: RawBuffer,
    edge_total: PinnedStatus,
    destinations_at: usize,
    prefix_fn: PrefixFn,
    gather_fn: GatherFn,
    gather_symbol: &'static str,
    fused_fill: Option<FusedFillFn>,
    split_local: Option<(SplitMode, SplitLocalFn)>,
    shard_claim: Option<LocalClaimFn>,
    locality: Option<Rc<CsrLocality>>,
    shard_reused: bool,
    locality_reused: bool,
}

struct CsrLocality {
    remote_rows: RawBuffer,
    prefix: LocalityPrefixFn,
    claim: LocalClaimFn,
    degree_route: Option<SplitLocalFn>,
}

/// A single immutable snapshot per resident worker. Query scratch, visited,
/// frontiers and packet state never enter this cache. The key is installed only
/// after the incoming file has been independently validated for this request.
#[derive(Default)]
struct ResidentAdjacency {
    key: Option<String>,
    snapshot: Option<CachedAdjacency>,
    construction_bytes: Option<u64>,
    admission: serde_json::Value,
}

struct CachedAdjacency {
    payload: Rc<RawBuffer>,
    locality: Option<Rc<CsrLocality>>,
    construction_bytes: Option<u64>,
}

thread_local! {
    static RESIDENT_ADJACENCY: RefCell<ResidentAdjacency> = RefCell::new(ResidentAdjacency::default());
}

pub(super) fn clear_resident() {
    RESIDENT_ADJACENCY.with(|cache| *cache.borrow_mut() = ResidentAdjacency::default());
}

pub(super) fn prepare_resident(key: String) {
    RESIDENT_ADJACENCY.with(|cache| {
        let mut cache = cache.borrow_mut();
        if cache.key.as_ref() != Some(&key) {
            cache.snapshot = None;
            cache.key = Some(key);
            cache.construction_bytes = None;
        }
    });
}

pub(super) fn admit_resident(free: u64, reserve: u64) -> Result<()> {
    let evicted = RESIDENT_ADJACENCY.with(|cache| {
        let mut cache = cache.borrow_mut();
        let bound = cache
            .snapshot
            .as_ref()
            .and_then(|snapshot| snapshot.construction_bytes);
        let unique = cache.snapshot.as_ref().is_some_and(|snapshot| {
            Rc::strong_count(&snapshot.payload) == 1
                && snapshot
                    .locality
                    .as_ref()
                    .map_or(true, |locality| Rc::strong_count(locality) == 1)
        });
        let fits =
            unique && crate::generic_distributed_memory::csr_snapshot_fits(free, bound, reserve);
        let bytes = cache.snapshot.as_ref().map_or(0, |snapshot| {
            snapshot.payload.bytes as u64
                + snapshot
                    .locality
                    .as_ref()
                    .map_or(0, |locality| locality.remote_rows.bytes as u64)
        });
        let reason = if cache.snapshot.is_none() {
            "cache_miss"
        } else if !unique {
            "evicted_snapshot_alias"
        } else if bound.is_none() {
            "evicted_unknown_construction_bound"
        } else if fits {
            "retained_same_plan_headroom"
        } else {
            "evicted_live_headroom"
        };
        if !fits {
            cache.snapshot = None;
        }
        cache.admission = serde_json::json!({
            "reason": reason,
            "physical_free_bytes": free,
            "snapshot_bytes": bytes,
            "reclaimable_snapshot_bytes": if unique { bytes } else { 0 },
            "reclaimed_snapshot_bytes": if fits || !unique { 0 } else { bytes },
            "unique_snapshot_ownership": unique,
            "mandatory_construction_bound_bytes": bound,
            "reserve_bytes": reserve,
            "scope": "same-plan application extent peak and observed constructor physical peak; current reserve retained; future allocations use live admission",
        });
        !fits && bytes != 0
    });
    let after = if evicted {
        crate::generic_pool::trim_idle()?;
        crate::session_cache::csr_physical_free()?
    } else {
        free
    };
    RESIDENT_ADJACENCY.with(|cache| {
        cache.borrow_mut().admission["physical_free_after_eviction_bytes"] = after.into()
    });
    Ok(())
}

pub(super) fn record_resident_construction(bytes: Option<u64>) {
    RESIDENT_ADJACENCY.with(|cache| cache.borrow_mut().construction_bytes = bytes);
}

fn take_resident(
    payload_bytes: usize,
    device: i32,
) -> Option<(Rc<RawBuffer>, Option<Rc<CsrLocality>>)> {
    RESIDENT_ADJACENCY.with(|cache| {
        cache
            .borrow_mut()
            .snapshot
            .take()
            .filter(|snapshot| {
                snapshot.payload.bytes == payload_bytes.max(1) && snapshot.payload.device == device
            })
            .map(|snapshot| (snapshot.payload, snapshot.locality))
    })
}

enum CsrTileInput<'a> {
    Resident {
        device: &'a DeviceAdjacency,
        parent_rows: u32,
        edge_begin: u64,
        remote_bound: Option<u32>,
    },
    Host(&'a [u64]),
}

pub(super) struct Producer {
    shard: CsrShard,
    parents: PinnedStatus,
    destinations: PinnedStatus,
    edges: Vec<CsrEdge>,
    device_ids: Option<RawBuffer>,
    tile_rows: u32,
    packet_batch: PacketBatchPolicy,
    partition: CsrPartition,
    sender_filter: CsrSenderFilter,
    device_filter: Option<DeviceSenderFilter>,
    adjacency: Option<DeviceAdjacency>,
    adjacency_reason: &'static str,
    fused_fill_requested: bool,
    local_claim_requested: bool,
    auto_split: bool,
    split_mode: Option<SplitMode>,
    local_claim_reason: &'static str,
    committed_local_chunks: u64,
    committed_split_windows: u64,
    committed_local_edges: u64,
    committed_removed_remote_rows: u64,
    first_committed_removal_depth: Option<u64>,
}

impl Producer {
    pub(super) fn new(
        shard: CsrShard,
        queue_capacity: u32,
        producer_rows: u32,
        device: i32,
        sender_filter: CsrSenderFilter,
        packet_carousels: [bool; 2],
    ) -> Result<Self> {
        let partition = CsrPartition::from_environment(sender_filter)?;
        let fused_fill_requested = match std::env::var("MGBFS_SEGMENT_CSR_FILL").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("staged") => false,
            Ok("fused") => true,
            _ => return Err("CSR_PACKET_FILL_OPTION".into()),
        };
        let (local_claim_requested, auto_split) =
            match std::env::var("MGBFS_SEGMENT_CSR_LOCAL_CLAIM").as_deref() {
                Err(std::env::VarError::NotPresent) | Ok("0") => (false, false),
                Ok("1" | "mixed" | "mixed_compact") => (true, false),
                Ok("auto") => (false, true),
                _ => return Err("CSR_LOCAL_CLAIM_OPTION".into()),
            };
        // On large shards the coordinator may admit a larger two-rank
        // window. Even if every endpoint is remote, one recipient queue
        // can hold the entire window. Runtime scratch can narrow it further.
        let window = load(b"mgbfs_csr_single_peer_window_v1\0");
        let ceiling = if auto_split && !window.is_null() {
            let limit = unsafe {
                std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> u32>(window)
            };
            (unsafe { limit() }).min(32_768)
        } else {
            TILE_ROWS
        };
        let tile_rows = route_rows(queue_capacity, producer_rows).min(ceiling);
        if tile_rows == 0 {
            return Err("CSR_PACKET_TILE_CAPACITY".into());
        }
        let bytes = tile_rows as usize * size_of::<u64>();
        Ok(Self {
            shard,
            parents: PinnedStatus::try_new(bytes)?.ok_or("CSR_PACKET_PINNED_PARENTS")?,
            destinations: PinnedStatus::try_new(bytes)?.ok_or("CSR_PACKET_PINNED_DESTINATIONS")?,
            edges: vec![CsrEdge::default(); tile_rows as usize],
            device_ids: Some(RawBuffer::try_new(bytes, device)?.ok_or("CSR_PACKET_DEVICE_IDS")?),
            tile_rows,
            packet_batch: PacketBatchPolicy {
                mode: PacketBatchMode::from_environment(),
                tx_carousel: packet_carousels[0],
                rx_carousel: packet_carousels[1],
                last_positive_depth: None,
                total: PacketBatchLayer::default(),
                committed_batched_layers: 0,
                first_batched_source_depth: None,
            },
            partition,
            sender_filter,
            device_filter: None,
            adjacency: None,
            adjacency_reason: "host_requested",
            fused_fill_requested,
            local_claim_requested,
            auto_split,
            split_mode: SplitMode::requested(),
            local_claim_reason: if local_claim_requested || auto_split {
                "host_adjacency"
            } else {
                "off"
            },
            committed_local_chunks: 0,
            committed_split_windows: 0,
            committed_local_edges: 0,
            committed_removed_remote_rows: 0,
            first_committed_removal_depth: None,
        })
    }

    pub(super) fn configure_adjacency(
        &mut self,
        device: i32,
        reserve: u64,
        peer_route: bool,
        single_peer: bool,
        local_claim_supported: bool,
    ) -> Result<()> {
        if self.sender_filter == CsrSenderFilter::DeviceLayer {
            self.device_filter = Some(DeviceSenderFilter::new(device, reserve)?);
        }
        let gather = match std::env::var("MGBFS_SEGMENT_CSR_GATHER") {
            Ok(name) => Some(name),
            Err(std::env::VarError::NotPresent) => None,
            Err(_) => return Err("CSR_DEVICE_GATHER_OPTION".into()),
        };
        let explicit_device = gather.is_some() || self.fused_fill_requested;
        let strict = match std::env::var("MGBFS_SEGMENT_CSR_ADJACENCY").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("auto") => explicit_device,
            Ok("host") if self.split_mode.is_some() => {
                return Err("CSR_MIXED_LOCAL_REQUIRES_DEVICE_ADJACENCY".into())
            }
            Ok("host") if explicit_device => {
                return Err("CSR_EXPLICIT_ROUTE_REQUIRES_DEVICE_ADJACENCY".into())
            }
            Ok("host") => return Ok(()),
            Ok("device") => true,
            _ => return Err("CSR_ADJACENCY_OPTION".into()),
        };
        let route = resolve_device_route(
            gather.as_deref(),
            self.fused_fill_requested,
            peer_route,
            self.sender_filter == CsrSenderFilter::Off
                && matches!(self.partition, CsrPartition::Stock),
            load,
        )?;
        if self.split_mode.is_some() && route.gather_symbol != "mgbfs_csr_gather_v1" {
            return Err("CSR_MIXED_LOCAL_GATHER_CONFIGURATION".into());
        }
        let local_shard =
            certified_local_shard(self.shard.spec().edge_count, self.shard.local_edges());
        let degree = if self.auto_split
            && !local_shard
            && single_peer
            && !explicit_device
            && self.shard.spec().edge_count > u64::from(self.tile_rows)
        {
            degree_kernels(load)
        } else {
            None
        };
        let selected = if self.sender_filter == CsrSenderFilter::HostTile {
            Err("host_sender_filter")
        } else {
            DeviceAdjacency::try_upload(
                &mut self.shard,
                self.tile_rows.min(TILE_ROWS),
                device,
                reserve,
                route,
                degree.is_some(),
            )?
        };
        match selected {
            Ok(mut adjacency) => {
                if self.auto_split {
                    self.local_claim_reason = if !single_peer
                        || !local_claim_supported
                        || self.sender_filter != CsrSenderFilter::Off
                        || !matches!(self.partition, CsrPartition::Stock)
                        || explicit_device
                    {
                        "route_configuration"
                    } else if local_shard {
                        let claim = load(b"mgbfs_csr_claim_local_v1\0");
                        if claim.is_null() {
                            "native_abi"
                        } else {
                            adjacency.shard_claim = Some(unsafe {
                                std::mem::transmute::<*mut c_void, LocalClaimFn>(claim)
                            });
                            self.device_ids = None;
                            "validated_local_shard"
                        }
                    } else if let Some(reason) =
                        auto_split_refusal(self.shard.spec().edge_count, self.shard.local_edges())
                    {
                        reason
                    } else if let Ok(split) = SplitMode::RemoteOnly.resolve() {
                        let reason = adjacency.configure_locality(
                            self.shard.spec(),
                            device,
                            reserve,
                            degree,
                        )?;
                        if reason == "device_certified" {
                            // Only discard the ordinary route after all admission checks.
                            adjacency.split_local = Some((SplitMode::RemoteOnly, split));
                            self.device_ids = None;
                        }
                        reason
                    } else {
                        "native_abi"
                    };
                }
                if let Some(mode) = self.split_mode {
                    if !peer_route
                        || !local_claim_supported
                        || self.sender_filter != CsrSenderFilter::Off
                        || !matches!(self.partition, CsrPartition::Stock)
                        || self.fused_fill_requested
                    {
                        return Err("CSR_MIXED_LOCAL_OWNER_OR_ROUTE_CONFIGURATION".into());
                    }
                    adjacency.split_local = Some((mode, mode.resolve()?));
                    self.device_ids = None;
                }
                if adjacency.fused_fill.is_some() {
                    self.device_ids = None;
                }
                if self.local_claim_requested {
                    self.local_claim_reason = if !local_claim_supported
                        || self.sender_filter != CsrSenderFilter::Off
                    {
                        "owner_configuration"
                    } else {
                        adjacency.configure_locality(self.shard.spec(), device, reserve, None)?
                    };
                }
                if self.local_claim_reason != "device_certified" {
                    adjacency.locality = None;
                    adjacency.locality_reused = false;
                }
                if self.split_mode.is_some() && adjacency.locality.is_none() {
                    return Err(format!(
                        "CSR_MIXED_LOCAL_LOCALITY_{}",
                        self.local_claim_reason
                    ));
                }
                self.adjacency = Some(adjacency);
                self.adjacency_reason = "device_admitted";
            }
            Err(reason) if strict || self.split_mode.is_some() => {
                return Err(format!("CSR_DEVICE_ADJACENCY_{reason}"))
            }
            Err(reason) => {
                self.adjacency_reason = reason;
                if self.auto_split {
                    self.local_claim_reason = reason;
                }
            }
        }
        Ok(())
    }

    pub(super) fn adjacency_receipt(&self, route_prefetch: bool) -> serde_json::Value {
        let fused = self
            .adjacency
            .as_ref()
            .is_some_and(|v| v.fused_fill.is_some());
        let locality = self
            .adjacency
            .as_ref()
            .and_then(|device| device.locality.as_ref());
        let split_mode = self
            .adjacency
            .as_ref()
            .and_then(|v| v.split_local.map(|(mode, _)| mode));
        let split_local = split_mode.is_some();
        let direct = self
            .adjacency
            .as_ref()
            .is_some_and(|v| v.shard_claim.is_some());
        serde_json::json!({
            "placement": if self.adjacency.is_some() { "device" } else { "host_file" },
            "reason": self.adjacency_reason,
            "device_payload_bytes": self.adjacency.as_ref().map_or(0, |v| v.payload.bytes),
            "device_extra_workspace_bytes": self.adjacency.as_ref().map_or(0, |v| v.parents.bytes + v.prefix.bytes),
            "device_gather_symbol": self.adjacency.as_ref().map(|v| v.gather_symbol),
            "device_gather_fallback": null,
            "device_fill": if direct { "direct_local" } else if split_mode == Some(SplitMode::RemoteOnly) { "fused_remote_only" } else if split_local { "fused_split_local" } else if fused { "fused" } else { "staged" },
            "device_fill_symbol": if direct { Some("mgbfs_csr_claim_local_v1") } else { split_mode.map(SplitMode::symbol).or_else(|| fused.then_some(FUSED_FILL_SYMBOL)) },
            "device_fill_fallback": null,
            "device_id_staging_bytes": self.device_ids.as_ref().map_or(0, |ids| ids.bytes),
            "device_route_lookahead": !direct && route_prefetch && self.adjacency.is_some(),
            "csr_local_claim": direct || locality.is_some(),
            "csr_auto_remote_only": self.auto_split,
            "csr_allocated_window_edges": self.tile_rows,
            "csr_shard_local_edges": self.shard.local_edges(),
            "csr_shard_edges": self.shard.spec().edge_count,
            "csr_local_claim_scope": if direct { "entire_shard" } else if split_local { "all_local_endpoints" } else { "whole_local_slabs" },
            "csr_local_claim_reason": self.local_claim_reason,
            "csr_locality_bytes": locality.map_or(0, |v| v.remote_rows.bytes),
            "csr_degree_route_symbol": locality.and_then(|v| v.degree_route).map(|_| DEGREE_ROUTE_SYMBOL),
            "csr_degree_windows": self.packet_batch.total.degree_windows,
            "csr_degree_edges": self.packet_batch.total.degree_edges,
            "csr_local_direct_chunks": self.committed_local_chunks,
            "csr_mixed_route_windows": self.committed_split_windows,
            "csr_local_direct_edges": self.committed_local_edges,
            "partition_strategy": match self.partition {
                CsrPartition::Binary(_) => "binary",
                CsrPartition::BinaryFiltered(_) => "binary_filtered",
                _ => "stock",
            },
            "partition_fallback": match self.partition { CsrPartition::Fallback(reason) => Some(reason), _ => None },
        })
    }

    pub(super) fn resident_receipt(&self) -> serde_json::Value {
        let adjacency = self.adjacency.as_ref();
        let locality = adjacency.and_then(|adjacency| adjacency.locality.as_ref());
        let reused = adjacency.is_some_and(|adjacency| adjacency.shard_reused);
        let locality_reused = adjacency.is_some_and(|adjacency| adjacency.locality_reused);
        serde_json::json!({
            "schema": 1,
            "shard_reused": reused,
            "device_payload_upload_bytes": if reused { 0 } else { adjacency.map_or(0, |adjacency| adjacency.payload.bytes) },
            "locality_reused": locality_reused,
            "locality_upload_bytes": 0,
            "locality_build_bytes": if locality_reused { 0 } else { locality.map_or(0, |locality| locality.remote_rows.bytes) },
            "admission": RESIDENT_ADJACENCY.with(|cache| cache.borrow().admission.clone()),
            "mandatory_construction_peak_bytes": RESIDENT_ADJACENCY.with(|cache| cache.borrow().construction_bytes),
        })
    }

    /// Only called after all ranks have quiesced and published this query.
    pub(super) fn retain_resident(&self) {
        RESIDENT_ADJACENCY.with(|cache| {
            let mut cache = cache.borrow_mut();
            if cache.key.is_some() {
                cache.snapshot = self.adjacency.as_ref().map(|adjacency| CachedAdjacency {
                    payload: Rc::clone(&adjacency.payload),
                    locality: adjacency.locality.clone(),
                    construction_bytes: cache.construction_bytes,
                });
            }
        });
    }

    pub(super) fn commit_sender_filter(&mut self, source_depth: u64, removed: u64) {
        if removed != 0 {
            self.committed_removed_remote_rows += removed;
            self.first_committed_removal_depth
                .get_or_insert(source_depth);
        }
    }

    pub(super) fn commit_packet_batch(&mut self, source_depth: u64, layer: PacketBatchLayer) {
        self.packet_batch.commit(source_depth, layer);
    }

    pub(super) fn commit_local_claim(&mut self, chunks: u64, edges: u64, split_windows: u64) {
        self.committed_split_windows += split_windows;
        self.committed_local_chunks += chunks;
        self.committed_local_edges += edges;
    }

    pub(super) fn packet_batch_receipt(&self) -> serde_json::Value {
        let policy = &self.packet_batch;
        let forced = policy.tx_carousel && policy.mode == PacketBatchMode::Forced;
        let auto_eligible = policy.auto_eligible(self.adjacency.is_some());
        serde_json::json!({
            "mode": policy.mode.name(),
            "enabled": forced || policy.committed_batched_layers != 0,
            "auto_eligible": auto_eligible,
            "max_pending_waves": (forced || auto_eligible).then_some(MAX_PACKET_BATCH_WAVES),
            "max_pending_micros": (forced || auto_eligible).then_some(MAX_PACKET_BATCH_DWELL.as_micros() as u64),
            "committed_batched_layers": policy.committed_batched_layers,
            "first_batched_source_depth": policy.first_batched_source_depth,
            "committed_remote_spans": policy.total.remote_spans,
            "committed_packets": policy.total.actual_packets,
            "committed_shadow_packets": auto_eligible.then_some(policy.total.shadow_packets),
            "expired_flushes": policy.total.expired_flushes,
            "peak_staging_micros": policy.total.peak_staging_micros,
            "additional_device_bytes": 0,
        })
    }

    pub(super) fn sender_filter_receipt(&self) -> serde_json::Value {
        serde_json::json!({
            "enabled": self.sender_filter != CsrSenderFilter::Off,
            "strategy": self.sender_filter.name(),
            "device_cache_bytes": self.device_filter.as_ref().map_or(0, |filter| filter.cache.bytes),
            "committed_removed_remote_rows": self.committed_removed_remote_rows,
            "first_committed_removal_depth": self.first_committed_removal_depth,
        })
    }
}

impl DeviceAdjacency {
    fn try_upload(
        shard: &mut CsrShard,
        tile_rows: u32,
        device: i32,
        reserve: u64,
        route: DeviceRoute,
        degree: bool,
    ) -> Result<std::result::Result<Self, &'static str>> {
        let prefix_fn = load(b"mgbfs_csr_frontier_prefix_v1\0");
        let DeviceRoute {
            gather_fn,
            gather_symbol,
            fused_fill,
        } = route;
        if prefix_fn.is_null() || gather_fn.is_null() {
            return Ok(Err("native_abi"));
        }
        let Ok(payload_bytes) = usize::try_from(shard.payload_bytes()) else {
            return Ok(Err("address_space"));
        };
        let parent_bytes = tile_rows as usize * size_of::<u64>();
        // v2 adds one device-only proof word, reusing the v1 pinned status.
        let prefix_bytes = parent_bytes + (1 + usize::from(degree)) * size_of::<u64>();
        let resident = take_resident(payload_bytes, device);
        let shard_reused = resident.is_some();
        let required_payload = if shard_reused { 0 } else { payload_bytes };
        let Some(required) = required_payload.checked_add(parent_bytes + prefix_bytes) else {
            return Ok(Err("address_space"));
        };
        let (mut free, mut total) = (0usize, 0usize);
        crate::generic_native::checked!(cudaMemGetInfo, unsafe {
            mgbfs_cuda::native_owner::cudaMemGetInfo(&mut free, &mut total)
        })?;
        if required as u64 > (free as u64).saturating_sub(reserve) {
            return Ok(Err("vram_budget"));
        }
        let (payload, locality) = if let Some(resident) = resident {
            resident
        } else {
            let Some(payload) = RawBuffer::try_new(payload_bytes, device)? else {
                return Ok(Err("vram_allocation"));
            };
            (Rc::new(payload), None)
        };
        let Some(parents) = RawBuffer::try_new(parent_bytes, device)? else {
            return Ok(Err("vram_allocation"));
        };
        let Some(prefix) = RawBuffer::try_new(prefix_bytes, device)? else {
            return Ok(Err("vram_allocation"));
        };
        let Some(edge_total) = PinnedStatus::try_new(size_of::<u64>())? else {
            return Ok(Err("pinned_metadata"));
        };
        let spec = shard.spec();
        let destinations_at = usize::try_from(spec.source_end - spec.source_begin + 1)
            .map_err(|_| "CSR_DEVICE_ADJACENCY_OFFSET")?
            .checked_mul(size_of::<u64>())
            .ok_or("CSR_DEVICE_ADJACENCY_OFFSET")?;
        if !shard_reused {
            let mut staging = vec![0; UPLOAD_BYTES.min(payload_bytes)];
            let upload = shard.stream_payload(&mut staging, |at, bytes| {
                crate::generic_native::checked!(cudaMemcpy, unsafe {
                    super::cudaMemcpy(
                        payload.at::<c_void>(at),
                        bytes.as_ptr().cast(),
                        bytes.len(),
                        1,
                    )
                })
            });
            // Pageable copies may return after staging. Drain even on error
            // before a nonblocking consumer or the allocation destructor.
            let drained = crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                super::cudaStreamSynchronize(ptr::null_mut())
            });
            upload.and(drained)?;
        }
        let locality_reused = locality.is_some();
        Ok(Ok(Self {
            payload,
            parents,
            prefix,
            edge_total,
            destinations_at,
            // Both names are versioned, and their ABI agrees with the CUDA exports.
            prefix_fn: unsafe { std::mem::transmute::<*mut c_void, PrefixFn>(prefix_fn) },
            gather_fn: unsafe { std::mem::transmute::<*mut c_void, GatherFn>(gather_fn) },
            gather_symbol,
            fused_fill: fused_fill.map(|function| unsafe {
                std::mem::transmute::<*mut c_void, FusedFillFn>(function)
            }),
            split_local: None,
            shard_claim: None,
            locality,
            shard_reused,
            locality_reused,
        }))
    }

    fn configure_locality(
        &mut self,
        spec: CsrShardSpec,
        device: i32,
        reserve: u64,
        degree: Option<DegreeKernels>,
    ) -> Result<&'static str> {
        let mut prefix = load(b"mgbfs_csr_frontier_locality_v1\0");
        let mut mark = load(b"mgbfs_csr_mark_remote_rows_v1\0");
        let claim = load(b"mgbfs_csr_claim_local_v1\0");
        if prefix.is_null() || mark.is_null() || claim.is_null() {
            return Ok("native_abi");
        }
        let rows = spec.source_end - spec.source_begin;
        if rows == 0 {
            return Ok("empty_shard");
        }
        let bit_bytes = usize::try_from(rows.div_ceil(32) * size_of::<u32>() as u64)
            .map_err(|_| "CSR_LOCALITY_ADDRESS_SPACE")?;
        let degree_bytes = rows
            .checked_mul(size_of::<u16>() as u64)
            .and_then(|bytes| usize::try_from(bytes).ok());
        // A cached v1 directory is always valid as v1. Never use its
        // predicate as an edge count. A v2 snapshot also needs a v2 prefix.
        if let Some(cached) = &self.locality {
            let compatible = if cached.degree_route.is_some() {
                degree.is_some() && Some(cached.remote_rows.bytes) == degree_bytes
            } else {
                cached.remote_rows.bytes == bit_bytes
            };
            if compatible && cached.remote_rows.device == device {
                return Ok("device_certified");
            }
            self.locality = None;
            self.locality_reused = false;
        }
        let (mut free, mut total) = (0usize, 0usize);
        crate::generic_native::checked!(cudaMemGetInfo, unsafe {
            mgbfs_cuda::native_owner::cudaMemGetInfo(&mut free, &mut total)
        })?;
        let available = (free as u64).saturating_sub(reserve);
        if bit_bytes as u64 > available {
            return Ok("vram_budget");
        }
        let mut degree_route = None;
        let mut directory = None;
        if let (Some(kernels), Some(bytes)) = (degree, degree_bytes) {
            if bytes as u64 <= available {
                directory = RawBuffer::try_new(bytes, device)?;
                if directory.is_some() {
                    mark = kernels.mark;
                    prefix = kernels.prefix;
                    degree_route = Some(unsafe {
                        std::mem::transmute::<*mut c_void, SplitLocalFn>(kernels.route)
                    });
                }
            }
        }
        let remote_rows = match directory {
            Some(buffer) => buffer,
            None => match RawBuffer::try_new(bit_bytes, device)? {
                Some(buffer) => buffer,
                None => return Ok("vram_allocation"),
            },
        };
        let stream = ptr::null_mut();
        let mark = unsafe { std::mem::transmute::<*mut c_void, MarkRemoteRowsFn>(mark) };
        let launched = crate::generic_native::checked!(cudaMemsetAsync, unsafe {
            cudaMemsetAsync(remote_rows.ptr, 0, remote_rows.bytes, stream)
        })
        .and_then(|()| {
            let symbol = if degree_route.is_some() {
                "mgbfs_csr_mark_remote_rows_v2"
            } else {
                "mgbfs_csr_mark_remote_rows_v1"
            };
            crate::native_fault::begin(symbol, file!(), line!());
            let status = unsafe {
                mark(
                    self.payload.ptr.cast(),
                    self.payload.at(self.destinations_at),
                    spec.edge_count,
                    spec.source_begin,
                    spec.source_end,
                    remote_rows.ptr.cast(),
                    stream,
                )
            };
            crate::native_fault::finish(status)
        });
        let completed = crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
            super::cudaStreamSynchronize(stream)
        });
        launched.and(completed)?;
        self.locality = Some(Rc::new(CsrLocality {
            remote_rows,
            degree_route,
            prefix: unsafe { std::mem::transmute::<*mut c_void, LocalityPrefixFn>(prefix) },
            claim: unsafe { std::mem::transmute::<*mut c_void, LocalClaimFn>(claim) },
        }));
        Ok("device_certified")
    }

    fn prepare(
        &self,
        spec: CsrShardSpec,
        rows: u32,
        error: *mut u32,
        stream: *mut c_void,
    ) -> Result<()> {
        let status = if let Some(locality) = &self.locality {
            let symbol = if locality.degree_route.is_some() {
                "mgbfs_csr_frontier_locality_v2"
            } else {
                "mgbfs_csr_frontier_locality_v1"
            };
            crate::native_fault::begin(symbol, file!(), line!());
            unsafe {
                (locality.prefix)(
                    self.parents.ptr.cast(),
                    rows,
                    self.payload.ptr.cast(),
                    spec.source_end - spec.source_begin,
                    spec.edge_count,
                    self.prefix.ptr.cast(),
                    error,
                    locality.remote_rows.ptr.cast(),
                    stream,
                )
            }
        } else {
            crate::native_fault::begin("mgbfs_csr_frontier_prefix_v1", file!(), line!());
            unsafe {
                (self.prefix_fn)(
                    self.parents.ptr.cast(),
                    rows,
                    self.payload.ptr.cast(),
                    spec.source_end - spec.source_begin,
                    spec.edge_count,
                    self.prefix.ptr.cast(),
                    error,
                    stream,
                )
            }
        };
        crate::native_fault::finish(status)?;
        crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
            cudaMemcpyAsync(
                self.edge_total.ptr.cast(),
                self.prefix.at::<c_void>(rows as usize * size_of::<u64>()),
                size_of::<u64>(),
                2,
                stream,
            )
        })
    }

    fn gather(
        &self,
        parents: u32,
        begin: u64,
        rows: u32,
        output: *mut u64,
        stream: *mut c_void,
    ) -> Result<()> {
        crate::native_fault::begin(self.gather_symbol, file!(), line!());
        let status = unsafe {
            (self.gather_fn)(
                self.parents.ptr.cast(),
                parents,
                self.payload.ptr.cast(),
                self.payload.at(self.destinations_at),
                self.prefix.ptr.cast(),
                begin,
                rows,
                output,
                stream,
            )
        };
        crate::native_fault::finish(status)
    }

    fn gather_view(&self, parent_rows: u32, edge_begin: u64) -> CsrGatherView {
        CsrGatherView {
            parents: self.parents.ptr.cast(),
            offsets: self.payload.ptr.cast(),
            destinations: self.payload.at(self.destinations_at),
            prefix: self.prefix.ptr.cast(),
            edge_begin,
            parent_rows,
            reserved: 0,
        }
    }
}

/// Convert owner-local IDs in a completed host readback to exact global
/// sources. The returned cursor borrows this slab until it is drained.
pub(super) fn parent_cursor<'a>(
    shard: &CsrShard,
    owners: &BitmapOwnerIntervals,
    owner: u32,
    locals: &'a mut [u64],
) -> Result<CsrEdgeCursor<'a>> {
    globalize_parents(shard.spec(), owners, owner, locals)?;
    Ok(shard.cursor(locals))
}

fn globalize_parents(
    spec: CsrShardSpec,
    owners: &BitmapOwnerIntervals,
    owner: u32,
    locals: &mut [u64],
) -> Result<()> {
    let range = owners.range(owner)?;
    if owners.ends().last() != Some(&spec.vertex_count)
        || range.start != spec.source_begin
        || range.end != spec.source_end
    {
        return Err("CSR_PACKET_OWNER_EXTENT".into());
    }
    // Reject an invalid slab before changing any source IDs.
    if locals.iter().any(|&local| local >= range.end - range.start) {
        return Err("CSR_PACKET_PARENT_LOCAL_RANGE".into());
    }
    for local in locals {
        *local = owners.reconstruct(owner, *local)?;
    }
    Ok(())
}

fn route_rows(queue_capacity: u32, producer_rows: u32) -> u32 {
    // The whole tile may go to the same owner/shard. The native sort also
    // requires a strict upper bound below INT_MAX, even for multiple peers.
    queue_capacity.min(producer_rows).min(i32::MAX as u32 - 1)
}

/// Fill a bounded upload slab. The caller retains `cursor` until ownership
/// of this tile has passed to the packet pipeline. An empty tile can still
/// advance across empty CSR rows and does not need a CUDA launch.
pub(super) fn read_destinations<'a, 'b>(
    shard: &mut CsrShard,
    cursor: CsrEdgeCursor<'a>,
    edges: &mut [CsrEdge],
    destinations: &'b mut [u64],
    queue_capacity: u32,
    producer_rows: u32,
) -> Result<(&'b mut [u64], CsrEdgeCursor<'a>)> {
    let cap = (route_rows(queue_capacity, producer_rows) as usize)
        .min(edges.len())
        .min(destinations.len());
    let (count, next) = shard.read_tile(cursor, &mut edges[..cap])?;
    for (destination, edge) in destinations[..count].iter_mut().zip(&edges[..count]) {
        *destination = edge.destination;
    }
    Ok((&mut destinations[..count], next))
}

/// Preserve the local wave and submit one exact ID for each remote
/// destination in this tile. A global CSR ID determines its sole owner.
fn filter_remote_destinations(rows: &mut [u64], local_begin: u64, local_end: u64) -> usize {
    let mut local_rows = 0;
    for index in 0..rows.len() {
        if (local_begin..local_end).contains(&rows[index]) {
            rows.swap(local_rows, index);
            local_rows += 1;
        }
    }
    let remote = &mut rows[local_rows..];
    if remote.len() < 2 {
        return rows.len();
    }
    remote.sort_unstable();
    let mut kept = 1;
    for index in 1..remote.len() {
        let id = remote[index];
        if id != remote[kept - 1] {
            remote[kept] = id;
            kept += 1;
        }
    }
    local_rows + kept
}

#[derive(Clone, Copy)]
enum CsrPartition {
    Stock,
    Binary(PreexpandedRankRoute),
    BinaryFiltered(LayerPrefilterFn),
    Fallback(&'static str),
}

impl CsrPartition {
    fn from_environment(sender_filter: CsrSenderFilter) -> Result<Self> {
        match std::env::var("MGBFS_SEGMENT_CSR_PARTITION").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("stock") => return Ok(Self::Stock),
            Ok("binary") => (),
            _ => return Err("CSR_PACKET_PARTITION_OPTION".into()),
        }
        match sender_filter {
            CsrSenderFilter::HostTile => return Ok(Self::Fallback("sender_filter")),
            CsrSenderFilter::DeviceLayer => {
                let symbol = load(b"mgbfs_segmented_compact_csr_filtered_partition_v1\0");
                return if symbol.is_null() {
                    Ok(Self::Fallback("binary_filtered_abi_unavailable"))
                } else {
                    Ok(Self::BinaryFiltered(unsafe {
                        std::mem::transmute::<*mut c_void, LayerPrefilterFn>(symbol)
                    }))
                };
            }
            CsrSenderFilter::Off => (),
        }
        let symbol = load(BINARY_PARTITION_SYMBOL);
        if symbol.is_null() {
            return Ok(Self::Fallback("binary_abi_unavailable"));
        }
        let mut route = unsafe { PreexpandedRankRoute::from_symbol(symbol) };
        route.binary_partition = true;
        Ok(Self::Binary(route))
    }

    fn select(&mut self, world: u32, stock: PreexpandedRankRoute) -> PreexpandedRankRoute {
        match *self {
            Self::Binary(route) if world == 2 => route,
            Self::BinaryFiltered(_) if world == 2 => stock,
            Self::Binary(_) | Self::BinaryFiltered(_) => {
                *self = Self::Fallback("world_size");
                stock
            }
            _ => stock,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct PreexpandedRankRoute {
    function: DenseWeightedAdjacentRouteFn,
    binary_partition: bool,
}

impl PreexpandedRankRoute {
    /// The caller must resolve a matching preexpanded route ABI and check it is non-null.
    pub(super) unsafe fn from_symbol(symbol: *mut c_void) -> Self {
        Self {
            function: unsafe {
                std::mem::transmute::<*mut c_void, DenseWeightedAdjacentRouteFn>(symbol)
            },
            binary_partition: false,
        }
    }

    /// Run one nonempty uploaded u64 destination slab through the ranked
    /// compact producer. `args.parents` is the number of edges to route.
    ///
    /// # Safety
    /// The caller binds the validated device owner ends and weighted packet
    /// buffers. The upload and zeroed route status must precede this call on
    /// the stream. Input, scratch and output remain live until their CUDA
    /// users are finished. The caller verifies the asynchronous status and
    /// that the published counts sum to `args.parents` before any offer.
    pub(super) unsafe fn launch(
        &self,
        mut args: DenseAdjacentRankArgs,
        owner_ends: *const u64,
        scratch: Option<&RawBuffer>,
        producer_rows: u32,
        stream: *mut c_void,
    ) -> Result<()> {
        let max_rows = route_rows(args.queue_capacity, producer_rows);
        if args.parents == 0
            || args.parents > max_rows
            || args.shards != 1
            || args.rank_layout != WEIGHTED_RANK_INTERVAL_LAYOUT
            || !args.owner_map.is_null()
            || owner_ends.is_null()
        {
            return Err("CSR_PACKET_PREEXPANDED_ROUTE_GEOMETRY".into());
        }
        args.degree = 0;
        let (scratch, scratch_bytes) = match scratch {
            Some(buffer) => (buffer.ptr, buffer.bytes),
            None if args.world == 1 => (ptr::null_mut(), 0),
            None => return Err("SEGMENT_PACKET_ROUTE_SCRATCH".into()),
        };
        let symbol = if self.binary_partition {
            "mgbfs_segmented_compact_csr_binary_partition_v1"
        } else if args.world == 1 {
            "mgbfs_segmented_compact_preexpanded_local_rank_v1"
        } else {
            "mgbfs_segmented_compact_preexpanded_weighted_rank_v1"
        };
        crate::native_fault::begin(symbol, file!(), line!());
        let status =
            unsafe { (self.function)(&args, owner_ends, scratch, scratch_bytes, max_rows, stream) };
        crate::native_fault::finish(status)
    }
}

#[derive(Clone, Copy)]
struct BatchWindow {
    destination: u32,
    rows: u32,
    first_wave: u64,
    opened: Instant,
}

impl BatchWindow {
    fn expired_at(self, now: Instant) -> bool {
        now.duration_since(self.opened) >= MAX_PACKET_BATCH_DWELL
    }

    fn accepts(self, span: &RouteSpan, wave: u64, capacity: u32, now: Instant) -> bool {
        !self.expired_at(now)
            && wave - self.first_wave < MAX_PACKET_BATCH_WAVES
            && self.destination == span.queue
            && span.rows <= capacity - self.rows
    }

    fn new(span: &RouteSpan, wave: u64, now: Instant) -> Self {
        Self {
            destination: span.queue,
            rows: 0,
            first_wave: wave,
            opened: now,
        }
    }
}

#[derive(Default)]
struct PacketBatchShadow {
    pending: Option<BatchWindow>,
}

impl PacketBatchShadow {
    fn observe<'a>(
        &mut self,
        spans: impl Iterator<Item = &'a RouteSpan>,
        wave: u64,
        capacity: u32,
        now: Instant,
    ) -> u64 {
        let mut opened_packets = 0;
        for span in spans {
            if !self
                .pending
                .is_some_and(|p| p.accepts(span, wave, capacity, now))
            {
                self.pending = Some(BatchWindow::new(span, wave, now));
                opened_packets += 1;
            }
            let pending = self.pending.as_mut().expect("packet window for this span");
            pending.rows += span.rows;
            if pending.rows == capacity {
                self.pending = None;
            }
        }
        opened_packets
    }
}

pub(super) struct CsrPacketBatch {
    window: BatchWindow,
    sequence: u64,
}

impl PacketRuntime {
    pub(super) fn flush_expired_csr_packet(
        &mut self,
        rank: u32,
        stats: &mut PacketLayerStats,
    ) -> Result<()> {
        if self
            .csr_batch
            .as_ref()
            .is_some_and(|batch| batch.window.expired_at(Instant::now()))
        {
            stats.rank_prefilter.csr_packet.expired_flushes += 1;
            self.flush_csr_packet(rank, stats)?;
        }
        Ok(())
    }

    fn flush_csr_packet(&mut self, rank: u32, stats: &mut PacketLayerStats) -> Result<()> {
        let Some(batch) = self.csr_batch.take() else {
            return Ok(());
        };
        let dwell_micros = batch.window.opened.elapsed().as_micros() as u64;
        let observation = &mut stats.rank_prefilter.csr_packet;
        observation.peak_staging_micros = observation.peak_staging_micros.max(dwell_micros);
        let ring = self.carousel.as_ref().ok_or("CSR_PACKET_BATCH_CAROUSEL")?;
        let slot = ring.next_slot;
        let tx = &self.tx[slot];
        if !self.config.csr_headerless {
            tx.stage_header(
                &[ShardRun {
                    shard: 0,
                    rows: batch.window.rows,
                }],
                &mut self.header,
                &ring.pack,
            )?;
        }
        tx.packed
            .as_ref()
            .ok_or("CSR_PACKET_BATCH_EVENT")?
            .record(&ring.pack)?;
        let packet = Packet {
            depth: self.epoch,
            sequence: batch.sequence,
            source: rank,
            destination: batch.window.destination,
            descriptors: 1,
            rows: batch.window.rows,
        };
        self.enqueue_transmit(StagedSend { packet, slot })
    }
}

impl SegmentedDistributedBfs {
    pub(super) fn advance_csr_packets(
        &mut self,
        transport: &mut PacketRuntime,
        producer: &mut Producer,
        work: &[Range],
        future: u32,
        stats_on: bool,
        scratch: &mut PacketSourceScratch,
        stop: &impl Fn() -> u32,
    ) -> PacketResult<PacketLayerStats> {
        let p = self.plan.clone();
        let rank = self.rank;
        if p.shards != 1 {
            return Err("CSR_PACKET_PRODUCER_GEOMETRY".into());
        }
        let stock = transport
            .config
            .csr_rank_route
            .ok_or("CSR_PACKET_PREEXPANDED_ROUTE_ABI_UNAVAILABLE")?;
        let route = producer.partition.select(p.world, stock);
        let filtered_partition = match producer.partition {
            CsrPartition::BinaryFiltered(route) => Some(route),
            _ => None,
        };
        let PacketSourceScratch {
            pageable_metadata,
            spans,
            local_owner,
            runs,
        } = scratch;
        let queues = p.world as usize;
        let metadata_words = queues + PACKET_ROUTE_STATUS_WORDS;
        let primary_metadata = if let Some(pinned) = &transport.route_metadata {
            pinned.ptr
        } else {
            pageable_metadata.resize(metadata_words, 0);
            pageable_metadata.as_mut_ptr()
        };
        let alternate_metadata = transport
            .route_prefetch
            .as_ref()
            .map(|prefetch| prefetch.alternate_metadata.ptr);
        let metadata = [
            primary_metadata,
            alternate_metadata.unwrap_or(primary_metadata),
        ];
        let overlap_local_owner =
            std::env::var("MGBFS_SEGMENT_PACKET_OVERLAP_LOCAL").as_deref() != Ok("0");
        let mut stats = PacketLayerStats::default();
        if stats_on {
            stats.sent.resize(queues, 0);
            stats.received.resize(queues, 0);
        }
        let mut sequence = 0;
        let packets_before = transport.sent_packets;
        let auto = producer
            .packet_batch
            .auto_eligible(producer.adjacency.is_some());
        let batch_packets = producer.packet_batch.tx_carousel
            && (producer.packet_batch.mode == PacketBatchMode::Forced
                || (auto && producer.packet_batch.last_positive_depth.is_some()));
        stats.rank_prefilter.csr_packet.enabled = batch_packets;
        let mut shadow = PacketBatchShadow::default();
        let Producer {
            shard,
            parents,
            destinations,
            edges,
            device_ids,
            tile_rows: allocated_rows,
            sender_filter,
            device_filter,
            adjacency,
            ..
        } = producer;
        // The arena can negotiate smaller route scratch during GPU admission.
        let single_peer = p.world == 2
            && adjacency.as_ref().is_some_and(|device| {
                matches!(device.split_local, Some((SplitMode::RemoteOnly, _)))
            });
        let ceiling = if single_peer {
            *allocated_rows
        } else {
            TILE_ROWS
        };
        let tile_rows = (*allocated_rows).min(self.admitted_batch).min(ceiling);
        if tile_rows == 0 {
            return Err("CSR_PACKET_TILE_CAPACITY".into());
        }
        let ids = device_ids.as_ref().map(|buffer| buffer.ptr.cast::<u64>());
        let destinations = unsafe {
            slice::from_raw_parts_mut(destinations.ptr.cast::<u64>(), tile_rows as usize)
        };
        let extent = shard.spec();
        // A new call produces a fresh layer. The same stream orders the reset
        // after any previous work and before the first candidate is marked.
        let filter = device_filter.as_ref();
        let split_local = adjacency
            .as_ref()
            .is_some_and(|device| device.split_local.is_some());
        let filter_route = filter.map(|filter| (filter, filtered_partition));
        let mut reset_filter = filter;

        for range in work {
            let mut source = range.begin;
            while source < range.end {
                check_packet_stop(stop)?;
                // A large edge window may span only a small parent slab.
                // Prefix and gather have a separate 4096-parent ABI limit.
                let parent_limit = u64::from(tile_rows.min(TILE_ROWS));
                let parents_count = (range.end - source).min(parent_limit) as u32;
                let selected_ids = adjacency
                    .as_ref()
                    .map(|device| device.parents.ptr.cast())
                    .or(ids)
                    .ok_or("CSR_PACKET_DEVICE_IDS")?;
                let error =
                    self.select_csr_parents(0, *range, source, parents_count, selected_ids)?;
                let stream = self.route_stream.ptr;
                if let Some(device) = adjacency.as_ref() {
                    device.prepare(extent, parents_count, error, stream)?;
                } else {
                    crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                        cudaMemcpyAsync(
                            parents.ptr.cast(),
                            selected_ids.cast(),
                            parents_count as usize * size_of::<u64>(),
                            2,
                            stream,
                        )
                    })?;
                }
                self.copy_route_metadata(transport, 0, metadata[0], metadata_words)?;
                self.wait_for_source_route(transport, 0, future, &mut stats, stop, true)?;
                let error = unsafe { *metadata[0].add(queues) };
                if error != 0 {
                    return Err(format!("CSR_PACKET_PARENT_SELECT_{error}").into());
                }
                let mut remote_bound = None;
                let (mut cursor, device_edges) = if let Some(device) = adjacency.as_ref() {
                    // The preceding route event covers the pinned scalar as well as status.
                    let total = unsafe { *device.edge_total.ptr.cast::<u64>() };
                    if total > extent.edge_count {
                        return Err("CSR_PACKET_DEVICE_EDGE_COUNT".into());
                    }
                    // This is the second status word of the parent-prefix
                    // launch, not one of the per-destination bucket counts.
                    let remote = unsafe { *metadata[0].add(queues + 1) };
                    let local_claim = device.shard_claim.or_else(|| {
                        device
                            .locality
                            .as_ref()
                            .filter(|_| remote == 0)
                            .map(|v| v.claim)
                    });
                    if let Some(claim) = local_claim {
                        if total != 0 {
                            self.claim_csr_local_slab(
                                transport,
                                claim,
                                device.gather_view(parents_count, 0),
                                extent,
                                total,
                                future,
                                unsafe { metadata[0].add(queues) },
                                &mut stats,
                                stop,
                            )?;
                        }
                        (None, 0)
                    } else {
                        // Only v2 certifies a count. A v1 nonzero flag is
                        // insufficient, even when the physical queue is large.
                        if single_peer
                            && degree_window(total, remote, tile_rows)
                            && device
                                .locality
                                .as_ref()
                                .is_some_and(|v| v.degree_route.is_some())
                        {
                            remote_bound = Some(remote);
                        }
                        (None, total)
                    }
                } else {
                    let sources = unsafe {
                        slice::from_raw_parts_mut(parents.ptr.cast::<u64>(), parents_count as usize)
                    };
                    let owners = self
                        .bitmap
                        .as_ref()
                        .and_then(|bitmap| bitmap.weighted_owners.as_ref())
                        .ok_or("CSR_PACKET_WEIGHTED_OWNERS")?;
                    (
                        Some(parent_cursor(shard, &owners.intervals, rank, sources)?),
                        0,
                    )
                };
                // Do not change the source slab or advance its frontier offset
                // until every row, including a hub split over tiles, is drained.
                let mut edge_begin = 0u64;
                let mut prefetched_slot = None;
                while cursor.as_ref().is_some_and(|cursor| !cursor.is_finished())
                    || edge_begin < device_edges
                {
                    check_packet_stop(stop)?;
                    self.service_source_grant(transport, future, &mut stats, stop)?;
                    if let Some(filter) = reset_filter.take() {
                        filter.clear(self.route_stream.ptr)?;
                    }
                    let prefetched = prefetched_slot.take();
                    let slot = prefetched.unwrap_or(0);
                    let (edges_count, routed_rows) = if let Some(device) = adjacency.as_ref() {
                        let rows = if remote_bound.is_some() {
                            // One entire bounded slab. There can be no
                            // prefetched tail or partial-claim replay.
                            device_edges as u32
                        } else {
                            (device_edges - edge_begin).min(u64::from(tile_rows)) as u32
                        };
                        if prefetched.is_none() {
                            self.start_csr_route(
                                transport,
                                route,
                                slot,
                                future,
                                ids,
                                rows,
                                tile_rows,
                                filter_route,
                                CsrTileInput::Resident {
                                    device,
                                    parent_rows: parents_count,
                                    edge_begin,
                                    remote_bound,
                                },
                            )?;
                        }
                        edge_begin += u64::from(rows);
                        (rows as usize, rows)
                    } else {
                        // File-backed CSR can block independently of the progress pump.
                        if transport.csr_batch.is_some() {
                            transport.flush_csr_packet(rank, &mut stats)?;
                            self.service_source_grant(transport, future, &mut stats, stop)?;
                        }
                        let (rows, next) = read_destinations(
                            shard,
                            cursor.ok_or("CSR_PACKET_CURSOR")?,
                            edges,
                            destinations,
                            p.queue_capacity,
                            tile_rows,
                        )?;
                        cursor = Some(next);
                        if rows.is_empty() {
                            continue;
                        }
                        let scanned = rows.len();
                        let retained = if *sender_filter == CsrSenderFilter::HostTile {
                            let kept = filter_remote_destinations(
                                rows,
                                extent.source_begin,
                                extent.source_end,
                            );
                            stats.rank_prefilter.csr_removed_remote_rows += (scanned - kept) as u64;
                            kept
                        } else {
                            scanned
                        };
                        let upload = &rows[..retained];
                        self.start_csr_route(
                            transport,
                            route,
                            slot,
                            future,
                            ids,
                            retained as u32,
                            tile_rows,
                            filter_route,
                            CsrTileInput::Host(upload),
                        )?;
                        (scanned, retained as u32)
                    };
                    if prefetched.is_none() {
                        self.copy_route_metadata(transport, slot, metadata[slot], metadata_words)?;
                    }
                    if let Some(device) = adjacency
                        .as_ref()
                        .filter(|_| alternate_metadata.is_some() && edge_begin < device_edges)
                    {
                        // The fixed slab prefix already bounds the next window. Gather and
                        // route share scratch in stream order. Only output and D2H metadata
                        // use the alternate slot while the current output is delivered.
                        let next_slot = 1 - slot;
                        let rows = (device_edges - edge_begin).min(u64::from(tile_rows)) as u32;
                        self.start_csr_route(
                            transport,
                            route,
                            next_slot,
                            future,
                            ids,
                            rows,
                            tile_rows,
                            filter_route,
                            CsrTileInput::Resident {
                                device,
                                parent_rows: parents_count,
                                edge_begin,
                                remote_bound: None,
                            },
                        )?;
                        self.copy_route_metadata(
                            transport,
                            next_slot,
                            metadata[next_slot],
                            metadata_words,
                        )?;
                        prefetched_slot = Some(next_slot);
                        self.prefetched_chunks += 1;
                    }
                    self.wait_for_source_route(transport, slot, future, &mut stats, stop, true)?;
                    if let Some(diagnostics) = &self.packet_pipeline_timing {
                        diagnostics.collect_route(slot);
                    }
                    let published =
                        unsafe { slice::from_raw_parts(metadata[slot], metadata_words) };
                    let (counts, errors) = published.split_at(queues);
                    if errors != [0, 0] {
                        // Even maximal destination skew fits the bounded tile.
                        // A bad status is a fault, and earlier offers are unreplayable.
                        return Err(
                            format!("CSR_PACKET_ROUTE_STATUS_{}_{}", errors[0], errors[1]).into(),
                        );
                    }
                    spans.clear();
                    let (produced, max_bucket) =
                        read_route_counts(counts, remote_bound.unwrap_or(routed_rows), spans)?;
                    if let Some(remote) = remote_bound {
                        if produced != remote {
                            return Err("CSR_REMOTE_DEGREE_MISMATCH".into());
                        }
                        stats.rank_prefilter.csr_packet.degree_windows += 1;
                        stats.rank_prefilter.csr_packet.degree_edges += u64::from(routed_rows);
                    }
                    let removed = routed_rows
                        .checked_sub(produced)
                        .ok_or("CSR_PACKET_PRODUCER_COUNT")?;
                    if split_local {
                        if counts[rank as usize] != 0 {
                            return Err("CSR_MIXED_LOCAL_ROUTED_LOCAL_ROWS".into());
                        }
                        stats.rank_prefilter.csr_split_windows += 1;
                        if removed != 0 {
                            // No sender dedup is enabled in this mode. Every
                            // omitted route record was an authoritative local
                            // attempt, including previously visited endpoints.
                            stats.rank_prefilter.csr_local_edges += u64::from(removed);
                            stats.rank_prefilter.csr_local_chunks += 1;
                            if stats_on {
                                stats.sent[rank as usize] += u64::from(removed);
                                stats.received[rank as usize] += u64::from(removed);
                            }
                            if self.input_stats_active() {
                                self.input_valid += u64::from(removed);
                                self.input_raw_elements += u64::from(removed);
                                self.input_raw_tiles += 1;
                            }
                        }
                    } else if filter.is_some() {
                        stats.rank_prefilter.csr_removed_remote_rows += u64::from(removed);
                    } else if removed != 0 {
                        return Err("CSR_PACKET_PRODUCER_COUNT".into());
                    }
                    stats.max_bucket = stats.max_bucket.max(max_bucket);
                    stats.candidates = stats
                        .candidates
                        .checked_add(edges_count as u64)
                        .ok_or("SEGMENT_PACKET_COUNTER_OVERFLOW")?;
                    stats.waves = stats
                        .waves
                        .checked_add(1)
                        .ok_or("SEGMENT_PACKET_COUNTER_OVERFLOW")?;
                    transport.rank_route_candidates = transport
                        .rank_route_candidates
                        .checked_add(edges_count as u64)
                        .ok_or("SEGMENT_PACKET_COUNTER_OVERFLOW")?;
                    if stats_on {
                        for span in spans.iter() {
                            stats.sent[span.queue as usize] += u64::from(span.rows);
                        }
                    }
                    local_owner.clear();
                    let local_start = spans.partition_point(|span| span.queue < rank);
                    let local_end = spans.partition_point(|span| span.queue <= rank);
                    let remote_count = spans.len() - (local_end - local_start);
                    stats.rank_prefilter.csr_packet.remote_spans += remote_count as u64;
                    if auto && remote_count != 0 {
                        let remote = spans.iter().filter(|span| span.queue != rank);
                        stats.rank_prefilter.csr_packet.shadow_packets +=
                            shadow.observe(remote, stats.waves, tile_rows, Instant::now());
                    }
                    let (local, delivery_spans) = if batch_packets {
                        self.stage_csr_packet_spans(
                            transport,
                            slot,
                            tile_rows,
                            spans,
                            &mut sequence,
                            future,
                            &mut stats,
                            stop,
                        )?;
                        (0..local_end - local_start, &spans[local_start..local_end])
                    } else {
                        (local_start..local_end, spans.as_slice())
                    };
                    self.deliver_packet_route(
                        transport,
                        &p,
                        slot,
                        local,
                        delivery_spans,
                        local_owner,
                        runs,
                        None,
                        &mut sequence,
                        future,
                        overlap_local_owner,
                        stats_on,
                        &mut stats,
                        stop,
                    )?;
                }
                stats.parents = stats
                    .parents
                    .checked_add(u64::from(parents_count))
                    .ok_or("SEGMENT_PACKET_COUNTER_OVERFLOW")?;
                stats.peak_parents_per_wave = stats.peak_parents_per_wave.max(parents_count);
                source += u64::from(parents_count);
            }
        }
        check_packet_stop(stop)?;
        transport.flush_csr_packet(rank, &mut stats)?;
        let mut stats = self.finish_packet_layer(transport, future, stats, None, stop)?;
        if stats.rank_prefilter.csr_local_edges != 0 {
            // Both the direct route stream and packet owner lanes have drained.
            // A local-only layer never enters the packet owner's count readback.
            self.refresh_csr_claim_count(future)?;
        }
        stats.rank_prefilter.csr_packet.actual_packets = transport.sent_packets - packets_before;
        Ok(stats)
    }

    fn refresh_csr_claim_count(&mut self, future: u32) -> Result<()> {
        let bank = future as usize;
        let segment = self.segments[0]
            .first_mut()
            .ok_or("CSR_PACKET_DENSE_COUNTER")?;
        let mut accepted = 0u64;
        crate::generic_native::checked!(cudaMemcpy, unsafe {
            cudaMemcpy(
                (&mut accepted as *mut u64).cast(),
                segment.counts.at(bank * size_of::<u64>()),
                size_of::<u64>(),
                2,
            )
        })?;
        let previous = segment.banks[bank];
        if accepted < previous || accepted > segment.desc.capacity {
            return Err("CSR_PACKET_LOCAL_CLAIM_COUNT".into());
        }
        self.bank_totals[bank] = self.bank_totals[bank]
            .checked_add(accepted - previous)
            .ok_or("SEGMENTED_BANK_TOTAL_OVERFLOW")?;
        segment.banks[bank] = accepted;
        let live = self.bank_totals.iter().try_fold(0u64, |sum, &rows| {
            sum.checked_add(rows).ok_or("SEGMENTED_LIVE_COUNT_OVERFLOW")
        })?;
        self.peak_live_rows = self.peak_live_rows.max(live);
        Ok(())
    }

    fn stage_csr_packet_spans(
        &mut self,
        transport: &mut PacketRuntime,
        route_slot: usize,
        max_rows: u32,
        spans: &[RouteSpan],
        sequence: &mut u64,
        future: u32,
        stats: &mut PacketLayerStats,
        stop: &impl Fn() -> u32,
    ) -> PacketResult<()> {
        let rank = self.rank;
        if transport
            .csr_batch
            .as_ref()
            .is_some_and(|batch| stats.waves - batch.window.first_wave >= MAX_PACKET_BATCH_WAVES)
        {
            transport.flush_csr_packet(rank, stats)?;
        }
        let Some(codec @ PacketCodec::RankGlobal { .. }) = transport.config.codec else {
            return Err("CSR_PACKET_BATCH_CODEC".into());
        };
        let header = transport.wire_layout(1, 0)?.header;
        for span in spans.iter().filter(|span| span.queue != rank) {
            if span.rows > max_rows || max_rows > self.plan.queue_capacity {
                return Err("CSR_PACKET_BATCH_ROWS".into());
            }
            transport.flush_expired_csr_packet(rank, stats)?;
            if transport.csr_batch.as_ref().is_some_and(|batch| {
                batch.window.destination != span.queue || span.rows > max_rows - batch.window.rows
            }) {
                transport.flush_csr_packet(rank, stats)?;
            }
            if transport.csr_batch.is_none() {
                // Polling can release older slots. No other producer advances next_slot.
                let slots = transport.tx.len();
                self.wait_for_transmit_room(transport, slots, future, stats, stop)?;
                let packet_sequence = *sequence;
                *sequence = sequence
                    .checked_add(1)
                    .ok_or("SEGMENT_PACKET_SEQUENCE_OVERFLOW")?;
                transport.csr_batch = Some(CsrPacketBatch {
                    window: BatchWindow::new(span, stats.waves, Instant::now()),
                    sequence: packet_sequence,
                });
            }
            let pending = &mut transport
                .csr_batch
                .as_mut()
                .ok_or("CSR_PACKET_BATCH_MISSING")?
                .window;
            let ring = transport
                .carousel
                .as_ref()
                .ok_or("CSR_PACKET_BATCH_CAROUSEL")?;
            let tx = &transport.tx[ring.next_slot];
            let record_bytes = size_of::<u64>();
            let begin = header + pending.rows as usize * record_bytes;
            let end_rows = pending.rows + span.rows;
            let end = header + end_rows as usize * record_bytes;
            if end > tx.payload.bytes {
                return Err("SEGMENT_PACKET_BUFFER_BOUNDS".into());
            }
            let input = self.send[route_slot].slice(
                span.queue as usize,
                span.tile_begin as usize,
                &self.plan,
            );
            // RankGlobal encodes exact IDs from a single destination. Publish
            // the slot with the final row count only after its last append.
            crate::generic_native::checked!(segmented_packet_encode, unsafe {
                codec.transform(
                    tx.payload.ptr,
                    1,
                    span.rows,
                    self.plan.elements,
                    input.states,
                    input.records,
                    tx.payload.at(begin),
                    0,
                    ring.pack.ptr,
                )
            })?;
            pending.rows = end_rows;
            let (last_read, pack) = transport.source_read_event(route_slot)?;
            last_read.record(pack)?;
            if end_rows == max_rows {
                transport.flush_csr_packet(rank, stats)?;
            }
        }
        self.service_source_grant(transport, future, stats, stop)?;
        Ok(())
    }

    fn select_csr_parents(
        &self,
        slot: usize,
        range: Range,
        begin: u64,
        rows: u32,
        ids: *mut u64,
    ) -> Result<*mut u32> {
        let bitmap = self.bitmap.as_ref().ok_or("CSR_PACKET_BITMAP_REQUIRED")?;
        let dense = bitmap.dense.as_ref().ok_or("CSR_PACKET_DENSE_REQUIRED")?;
        let send = &self.send[slot];
        let error = send
            .counts
            .at::<u32>(send.counts.bytes - PACKET_ROUTE_STATUS_BYTES);
        let stream = self.route_stream.ptr;
        crate::generic_native::checked!(cudaMemsetAsync, unsafe {
            cudaMemsetAsync(error.cast(), 0, PACKET_ROUTE_STATUS_BYTES, stream)
        })?;
        dense.select_locals_into(bitmap, range.bank, begin, rows, ids, error, stream)?;
        Ok(error)
    }

    fn claim_csr_local_slab(
        &mut self,
        transport: &mut PacketRuntime,
        claim: LocalClaimFn,
        mut view: CsrGatherView,
        extent: CsrShardSpec,
        edges: u64,
        future: u32,
        host_status: *mut u32,
        stats: &mut PacketLayerStats,
        stop: &impl Fn() -> u32,
    ) -> PacketResult<()> {
        let bitmap = self.bitmap.as_ref().ok_or("CSR_PACKET_BITMAP_REQUIRED")?;
        let dense = bitmap.dense.as_ref().ok_or("CSR_PACKET_DENSE_REQUIRED")?;
        // A nonempty parent slab implies that the single Dense counter
        // extent already exists. The same counter is used by packet owners.
        let counter = self.segments[0]
            .first()
            .ok_or("CSR_PACKET_DENSE_COUNTER")?
            .counts
            .at(future as usize * size_of::<u64>());
        let visited = bitmap.bits.ptr.cast();
        let frontier = dense.bank(future);
        let banks = dense.destination_kind();
        let error = self.send[0]
            .counts
            .at::<u32>(self.send[0].counts.bytes - PACKET_ROUTE_STATUS_BYTES);
        let stream = self.route_stream.ptr;
        // The parent status was zero. Each kernel ORs errors into this same
        // word, and all read one immutable slab on the same stream. Bound the
        // burst so incoming grants still progress even on a very large hub.
        while view.edge_begin < edges {
            check_packet_stop(stop)?;
            let end = view.edge_begin.saturating_add(LOCAL_CLAIM_BURST).min(edges);
            while view.edge_begin < end {
                let rows = (end - view.edge_begin).min(u64::from(LOCAL_CLAIM_ROWS)) as u32;
                crate::native_fault::begin("mgbfs_csr_claim_local_v1", file!(), line!());
                let status = unsafe {
                    claim(
                        &view,
                        rows,
                        extent.source_begin,
                        extent.source_end,
                        visited,
                        frontier,
                        banks,
                        counter,
                        error,
                        stream,
                    )
                };
                crate::native_fault::finish(status)?;
                view.edge_begin += u64::from(rows);
                stats.rank_prefilter.csr_local_chunks += 1;
            }
            crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                cudaMemcpyAsync(
                    host_status.cast(),
                    error.cast(),
                    size_of::<u32>(),
                    2,
                    stream,
                )
            })?;
            if let Some(prefetch) = &transport.route_prefetch {
                prefetch.ready[0].record(&self.route_stream)?;
            }
            self.wait_for_source_route(transport, 0, future, stats, stop, true)?;
            if unsafe { *host_status } != 0 {
                return Err("CSR_PACKET_LOCAL_CLAIM_STATUS".into());
            }
        }
        stats.rank_prefilter.csr_local_edges += edges;
        stats.candidates = stats
            .candidates
            .checked_add(edges)
            .ok_or("SEGMENT_PACKET_COUNTER_OVERFLOW")?;
        stats.waves += edges.div_ceil(u64::from(LOCAL_CLAIM_ROWS));
        if !stats.sent.is_empty() {
            stats.sent[self.rank as usize] += edges;
            stats.received[self.rank as usize] += edges;
        }
        if self.input_stats_active() {
            let chunks = edges.div_ceil(u64::from(LOCAL_CLAIM_ROWS));
            self.input_valid += edges;
            self.input_raw_elements += edges;
            self.input_raw_tiles += chunks;
        }
        Ok(())
    }

    fn start_csr_route(
        &self,
        transport: &PacketRuntime,
        route: PreexpandedRankRoute,
        slot: usize,
        future: u32,
        ids: Option<*mut u64>,
        rows: u32,
        tile_rows: u32,
        filter: Option<(&DeviceSenderFilter, Option<LayerPrefilterFn>)>,
        input: CsrTileInput<'_>,
    ) -> Result<()> {
        let bitmap = self.bitmap.as_ref().ok_or("CSR_PACKET_BITMAP_REQUIRED")?;
        let owners = bitmap
            .weighted_owners
            .as_ref()
            .ok_or("CSR_PACKET_WEIGHTED_OWNERS")?;
        let scratch = self.route_scratch.as_ref();
        if scratch.is_none() && !transport.config.is_local_rank() {
            return Err("SEGMENT_PACKET_ROUTE_SCRATCH".into());
        }
        let stream = self.route_stream.ptr;
        let output = &self.send[slot];
        let error = output
            .counts
            .at::<u32>(output.counts.bytes - PACKET_ROUTE_STATUS_BYTES);
        if let Some(ring) = &transport.carousel {
            ring.source_read[slot].wait_on(&self.route_stream)?;
        }
        if let Some(diagnostics) = &self.packet_pipeline_timing {
            diagnostics.begin_route(slot, stream);
        }
        crate::generic_native::checked!(cudaMemsetAsync, unsafe {
            cudaMemsetAsync(error.cast(), 0, PACKET_ROUTE_STATUS_BYTES, stream)
        })?;
        // The matching metadata wait protects staged input or the shared
        // resident parent slab. Output slot ownership is identical in both paths.
        let resident = match &input {
            CsrTileInput::Resident {
                device,
                parent_rows,
                edge_begin,
                remote_bound,
            } => Some((*device, *parent_rows, *edge_begin, *remote_bound)),
            CsrTileInput::Host(_) => None,
        };
        let fused = resident.and_then(|(device, ..)| device.fused_fill);
        let split_local = resident.and_then(|(device, ..)| device.split_local);
        let view = resident
            .filter(|_| fused.is_some() || split_local.is_some())
            .map(|(device, parent_rows, edge_begin, _)| {
                device.gather_view(parent_rows, edge_begin)
            });
        let parent_locals = if let Some(view) = &view {
            view.parents
        } else {
            let ids = ids.ok_or("CSR_PACKET_DEVICE_IDS")?;
            match input {
                CsrTileInput::Resident {
                    device,
                    parent_rows,
                    edge_begin,
                    ..
                } => {
                    device.gather(parent_rows, edge_begin, rows, ids, stream)?;
                }
                CsrTileInput::Host(upload) => {
                    crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                        cudaMemcpyAsync(
                            ids.cast(),
                            upload.as_ptr().cast(),
                            std::mem::size_of_val(upload),
                            1,
                            stream,
                        )
                    })?;
                }
            }
            ids.cast_const()
        };
        let args = DenseAdjacentRankArgs {
            parent_locals,
            owner_map: ptr::null(),
            domain: bitmap.domain.total,
            owner_rows: bitmap.owner_len,
            parents: rows,
            degree: 0,
            world: self.plan.world,
            owner: bitmap.owner,
            shards: self.plan.shards,
            queue_capacity: self.plan.queue_capacity,
            rank_layout: bitmap.owner_page,
            counts: output.counts.ptr.cast(),
            error,
            output: output.records.ptr.cast(),
        };
        if let Some((mode, split)) = split_local {
            let scratch = scratch.ok_or("CSR_MIXED_LOCAL_ROUTE_SCRATCH")?;
            let mut view = view.ok_or("CSR_MIXED_LOCAL_GATHER_VIEW")?;
            let (split, symbol) = if let Some((device, _, _, Some(bound))) = resident {
                let kernel = device
                    .locality
                    .as_ref()
                    .and_then(|v| v.degree_route)
                    .ok_or("CSR_REMOTE_DEGREE_ABI")?;
                view.reserved = bound;
                (kernel, DEGREE_ROUTE_SYMBOL)
            } else {
                (split, mode.symbol())
            };
            let dense = bitmap.dense.as_ref().ok_or("CSR_MIXED_LOCAL_DENSE")?;
            let counter = self.segments[0]
                .first()
                .ok_or("CSR_MIXED_LOCAL_COUNTER")?
                .counts
                .at(future as usize * size_of::<u64>());
            crate::native_fault::begin(symbol, file!(), line!());
            let status = unsafe {
                split(
                    &args,
                    owners.device_ends.ptr.cast(),
                    &view,
                    bitmap.bits.ptr.cast(),
                    dense.bank(future),
                    dense.destination_kind(),
                    counter,
                    scratch.ptr.cast(),
                    scratch.bytes,
                    tile_rows,
                    stream,
                )
            };
            crate::native_fault::finish(status)?;
        } else if let Some(fill) = fused {
            let view = view.ok_or("CSR_PACKET_FUSED_GATHER_VIEW")?;
            let scratch = scratch.ok_or("SEGMENT_PACKET_ROUTE_SCRATCH")?;
            crate::native_fault::begin(FUSED_FILL_SYMBOL, file!(), line!());
            let status = unsafe {
                fill(
                    &args,
                    owners.device_ends.ptr.cast(),
                    &view,
                    scratch.ptr.cast(),
                    scratch.bytes,
                    tile_rows,
                    stream,
                )
            };
            crate::native_fault::finish(status)?;
        } else if let Some((filter, partition)) = filter {
            filter.launch(
                args,
                owners.device_ends.ptr.cast(),
                scratch.ok_or("CSR_DEVICE_SENDER_FILTER_SCRATCH")?,
                tile_rows,
                stream,
                partition,
            )?;
        } else {
            unsafe {
                route.launch(
                    args,
                    owners.device_ends.ptr.cast(),
                    scratch,
                    tile_rows,
                    stream,
                )
            }?;
        }
        if let Some(diagnostics) = &self.packet_pipeline_timing {
            diagnostics.end_route(slot, stream);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_slab_requires_all_degree_symbols_and_a_bounded_queue() {
        let present = ptr::NonNull::<u8>::dangling().as_ptr().cast::<c_void>();
        assert!(degree_kernels(|_| present).is_some());
        for missing in [
            b"mgbfs_csr_mark_remote_rows_v2\0".as_slice(),
            b"mgbfs_csr_frontier_locality_v2\0",
            b"mgbfs_segmented_compact_csr_remote_only_v2\0",
        ] {
            let symbols = degree_kernels(|name| {
                if name == missing {
                    ptr::null_mut()
                } else {
                    present
                }
            });
            assert!(symbols.is_none());
        }
        assert!(degree_window(256_866, 15_887, 16_384));
        assert!(degree_window(65_536, 4_096, 4_096));
        assert!(!degree_window(65_537, 4_096, 4_096));
        assert!(!degree_window(262_145, 1, 32_768));
        assert!(!degree_window(u64::MAX, 1, 32_768));
        assert!(!degree_window(65_536, 65_535, 32_768));
        assert!(!degree_window(65_536, 4_097, 4_096));
        assert!(!degree_window(4_096, 1, 4_096));
        assert!(!degree_window(65_536, 0, 4_096));
    }

    #[test]
    fn explicit_csr_route_requires_its_own_abi() {
        // Resolve symbols only. The sentinel is never cast to a function or called.
        let present = ptr::NonNull::<u8>::dangling().as_ptr().cast::<c_void>();
        let scalar_only = |name: &'static [u8]| {
            if name == b"mgbfs_csr_gather_v1\0" {
                present
            } else {
                ptr::null_mut()
            }
        };
        for (mode, symbol) in [
            ("warp", "mgbfs_csr_gather_v2"),
            ("degree", "mgbfs_csr_gather_v3"),
        ] {
            assert_eq!(
                resolve_device_route(Some(mode), false, true, true, scalar_only).unwrap_err(),
                format!("CSR_DEVICE_GATHER_NATIVE_ABI:{symbol}")
            );
            let route = resolve_device_route(Some(mode), false, true, true, |_| present).unwrap();
            assert_eq!(route.gather_symbol, symbol);
            assert_eq!(route.gather_fn, present);
        }
        assert_eq!(
            resolve_device_route(None, true, true, true, scalar_only).unwrap_err(),
            format!("CSR_FUSED_FILL_NATIVE_ABI:{FUSED_FILL_SYMBOL}")
        );
        for (peer, stock, gather, reason) in [
            (false, true, None, "CSR_FUSED_FILL_WORLD_SIZE"),
            (true, false, None, "CSR_FUSED_FILL_ROUTE_CONFIGURATION"),
            (
                true,
                true,
                Some("warp"),
                "CSR_FUSED_FILL_GATHER_CONFIGURATION",
            ),
        ] {
            assert_eq!(
                resolve_device_route(gather, true, peer, stock, |_| present).unwrap_err(),
                reason
            );
        }
        let fused = resolve_device_route(None, true, true, true, |_| present).unwrap();
        assert_eq!(fused.fused_fill, Some(present));
        // With no override the upload path can decline a missing device ABI.
        let auto = resolve_device_route(None, false, true, true, |_| ptr::null_mut()).unwrap();
        assert!(auto.gather_fn.is_null() && auto.fused_fill.is_none());
    }

    #[test]
    fn remote_only_auto_requires_mixed_local_heavy_shards() {
        assert_eq!(auto_split_refusal(0, 0), Some("small_shard"));
        assert_eq!(auto_split_refusal(4095, 4094), Some("small_shard"));
        assert!(!certified_local_shard(0, 0));
        assert!(certified_local_shard(1, 1));
        assert!(certified_local_shard(4096, 4096));
        assert!(!certified_local_shard(u64::MAX, u64::MAX - 1));
        assert_eq!(auto_split_refusal(4097, 3072), Some("remote_heavy_shard"));
        assert_eq!(auto_split_refusal(4096, 3072), None);
        // No multiplication of edge counts, even on very large domains.
        assert_eq!(auto_split_refusal(u64::MAX, u64::MAX - 1), None);
    }

    #[test]
    fn validates_the_whole_slab_before_converting_exact_wide_sources() {
        let begin = 1 << 40;
        let spec = CsrShardSpec {
            vertex_count: begin + 9,
            source_begin: begin,
            source_end: begin + 9,
            edge_count: 0,
        };
        let intervals =
            BitmapOwnerIntervals::from_ends(spec.vertex_count, vec![begin, begin + 9]).unwrap();
        let mut valid = [0, 8, 3];
        globalize_parents(spec, &intervals, 1, &mut valid).unwrap();
        assert_eq!(valid, [begin, begin + 8, begin + 3]);
        let mut out_of_range = [2, 9];
        assert_eq!(
            globalize_parents(spec, &intervals, 1, &mut out_of_range).unwrap_err(),
            "CSR_PACKET_PARENT_LOCAL_RANGE",
        );
        assert_eq!(out_of_range, [2, 9]);
        assert_eq!(
            globalize_parents(spec, &intervals, 0, &mut [2]).unwrap_err(),
            "CSR_PACKET_OWNER_EXTENT",
        );
    }

    #[test]
    fn caps_tile_even_if_every_edge_goes_to_one_peer() {
        assert_eq!(route_rows(24, 58), 24);
        assert_eq!(route_rows(58, 24), 24);
        assert_eq!(route_rows(u32::MAX, u32::MAX), i32::MAX as u32 - 1);
    }

    #[test]
    fn filters_only_exact_remote_ids_with_full_width() {
        let begin = (1 << 40) + 10;
        let end = begin + 3;
        let other = (1 << 32) + 7;
        let mut rows = [
            7,
            begin + 1,
            other,
            end,
            7,
            begin,
            other,
            begin + 1,
            begin - 1,
            end,
        ];
        let kept = filter_remote_destinations(&mut rows, begin, end);
        assert_eq!(
            rows[..kept],
            [begin + 1, begin, begin + 1, 7, other, begin - 1, end],
        );
    }
}
