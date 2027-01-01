//! Exact distributed BFS with rank-local segmented frontier and history storage.
use crate::{
    generic_distributed_memory::GenericDistributedMemoryPlan as Plan,
    generic_distributed_native::DistributedAdvance,
    generic_memory::GenericMemoryPlan,
    generic_native::{Buffer, GenericNativeBfs, Stream},
    permutation_bitmap::{AffineRank, BinaryMatrixRank, BitmapOwnerIntervals},
    rotation_rank::RotationRank,
    segmented_history::{
        fit_packed_bitmap_segment_layout, fit_segment_layout_compact,
        fit_sorted_segment_layout_with_row_metadata, BitmapPack4Dictionary,
        HashLookupDirectorySeries, SegmentLayout, LOCAL_ROWS,
    },
    segmented_strategy::{
        balanced_interval_owner_id, bitmap_dense_ranked_colors_archive_abi_ready, owner_decision,
        DenseArchiveLayout, FrontierRange as Range, OwnerDecision, RawTileCursor, SegmentStrategy,
        DENSE_ARCHIVE_MODE,
    },
};
use mgbfs_core::{csr::CsrShard, graph_definition::GraphDefinitionV2, Result};
use mgbfs_cuda::{ffi::*, generic_graph::*};
use std::{
    cell::Cell,
    ffi::c_void,
    mem::{size_of, size_of_val},
    path::Path,
    ptr,
    rc::Rc,
};
mod affine_packed;
mod arena;
mod batch_return_plan;
mod checkpoint;
mod cold_history;
mod csr_output;
mod dense;
mod hash_index;
mod future_retirement;
mod future_retirement_plan;
mod layer;
mod loop_free_route;
mod memory_geometry;
mod nearest;
mod output;
mod owner_accept;
pub(crate) mod packet;
mod source_route;
mod storage;
mod window;
use crate::segmented_packet_transport::{
    OwnerWaveWatchdog, PacketJobToken, PACKET_CANCELLED, PACKET_DEADLINE,
};
use crate::segmented_strategy::WeightedDenseAction;
use cold_history::{ColdHistory, ColdHistorySpec};
pub(crate) use dense::weighted_adjacent_domain;
use dense::{
    adjacent_transpositions, interval_owner_id, ordinal_permutation, relative_order_id,
    DenseBitmap, DenseFns, MIXED_RANK_INTERVAL_LAYOUT, RANK_INTERVAL_LAYOUT, RELATIVE_ORDER_LAYOUT,
    WEIGHTED_RANK_INTERVAL_LAYOUT,
};
use loop_free_route::{LoopFreeRoute, LoopFreeRouteSpec};
use nearest::{state_hash, NearestFns, NearestState, ParentLink, PathOwnership};
pub(crate) use nearest::{RootSpec, PATH_PARENT_BYTES};

fn path_parent_host_limit() -> Result<u64> {
    const ERROR: &str = "SEGMENTED_PATH_PARENT_HOST_BUDGET";
    match std::env::var("MGBFS_PATH_PARENT_HOST_BYTES") {
        Err(std::env::VarError::NotPresent) => Ok(0),
        Ok(raw) => raw
            .parse::<u64>()
            .ok()
            .filter(|&limit| limit > 0)
            .ok_or_else(|| ERROR.to_owned()),
        Err(_) => Err(ERROR.to_owned()),
    }
}

pub(crate) fn path_parent_device_bytes() -> Result<u64> {
    Ok(if path_parent_host_limit()? == 0 {
        PATH_PARENT_BYTES
    } else {
        0
    })
}
use packet::{
    PacketCodec, PacketConfig, PacketOwnerShard, PacketRuntime, PACKET_ROUTE_STATUS_BYTES,
};
use window::WindowState;

pub(crate) fn dense_bitmap_capability() -> bool {
    DenseFns::load().is_some()
}
pub(crate) fn affine_packed_residue_capability() -> bool {
    affine_packed::residue_ready()
}

pub(crate) fn affine_packed_capability() -> bool {
    affine_packed::ready()
}

pub(crate) fn dense_colors_capability() -> bool {
    dense_bitmap_capability() && dense::DenseColorFns::load(false).is_some()
}

pub(crate) fn dense_grouped_colors_capability() -> bool {
    dense_colors_capability() && dense::DenseColorFns::load(true).is_some()
}

fn generation_device_identity(device: u32) -> Result<(String, String)> {
    use std::ffi::{c_char, CStr};

    extern "C" {
        fn cudaDeviceGetPCIBusId(bus_id: *mut c_char, len: i32, device: i32) -> i32;
    }

    let boot = std::fs::read_to_string("/proc/sys/kernel/random/boot_id")
        .map_err(|_| "BITMAP_MIXED_INTERVAL_GENERATION_V2_BOOT_ID_UNAVAILABLE")?;
    let mut bus_id = [0 as c_char; 32];
    crate::generic_native::checked!(cudaDeviceGetPCIBusId, unsafe {
        cudaDeviceGetPCIBusId(bus_id.as_mut_ptr(), bus_id.len() as i32, device as i32)
    })?;
    let pci = unsafe { CStr::from_ptr(bus_id.as_ptr()) }
        .to_str()
        .map_err(|_| "BITMAP_MIXED_INTERVAL_GENERATION_V2_PCI_ID_UNAVAILABLE")?;
    Ok((boot.trim().to_owned(), pci.to_ascii_lowercase()))
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SegmentDescriptor {
    slots: *mut u64,
    states: *mut c_void,
    positions: *mut u64,
    slots_count: u64,
    capacity: u64,
    banks: u32,
    position_item_bytes: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct BatchHashSegment {
    states: *mut c_void,
    keys: *mut u64,
    rows: *mut u32,
    capacity: u64,
    banks: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct BatchHashRun {
    segment: u32,
    bank: u32,
    begin: u64,
    length: u64,
    min_hash: u64,
    max_hash: u64,
    hash_fences: [u64; 7],
}
const _: [(); 96] = [(); std::mem::size_of::<BatchHashRun>()];

#[repr(C)]
#[derive(Clone, Copy)]
struct HashSeriesView {
    keys: *const u64,
    references: *const c_void,
    prefix_offsets: *const u32,
    length: u32,
    replaced_runs: u32,
    reference_bytes: u32,
    row_bits: u32,
}
#[repr(C)]
struct HashSeriesDirectory {
    series: [HashSeriesView; 3],
    count: u32,
    replaced_runs: u32,
}
const _: [(); 40] = [(); std::mem::size_of::<HashSeriesView>()];
const _: [(); 128] = [(); std::mem::size_of::<HashSeriesDirectory>()];
struct HashSeriesSnapshot {
    storage: RawBuffer,
    view: HashSeriesView,
    bank: u32,
}
extern "C" {
    fn mgbfs_segmented_abi_version() -> u32;
    fn cudaGetLastError() -> i32;
    fn cudaEventSynchronize(event: *mut c_void) -> i32;
    fn cudaEventElapsedTime(ms: *mut f32, start: *mut c_void, end: *mut c_void) -> i32;
    fn mgbfs_segmented_route_storage(
        state_bytes: u32,
        kind: u32,
        elements: u32,
        n: u32,
        m: u32,
        generators: u32,
        parents: *const c_void,
        count: u32,
        stride: u64,
        permutations: *const u32,
        matrices: *const i64,
        moduli: *const u32,
        seed: u64,
        bits: u32,
        world: u32,
        source: u32,
        shards: u32,
        capacity: u32,
        begin: u64,
        map: *const u32,
        cuts: *const u64,
        output: *mut GenericRouteRecord,
        counts: *mut u32,
        error: *mut u32,
        stream: *mut c_void,
    ) -> i32;
    fn mgbfs_segmented_route_storage_grouped(
        state_bytes: u32,
        kind: u32,
        elements: u32,
        n: u32,
        m: u32,
        generators: u32,
        parents: *const c_void,
        count: u32,
        stride: u64,
        permutations: *const u32,
        matrices: *const i64,
        moduli: *const u32,
        seed: u64,
        bits: u32,
        world: u32,
        source: u32,
        shards: u32,
        capacity: u32,
        begin: u64,
        map: *const u32,
        cuts: *const u64,
        output: *mut GenericRouteRecord,
        counts: *mut u32,
        error: *mut u32,
        stream: *mut c_void,
    ) -> i32;
    fn mgbfs_generic_max_queue_count(
        counts: *const u32,
        n: u32,
        maximum: *mut u32,
        stream: *mut c_void,
    ) -> i32;
    fn mgbfs_nccl_all_reduce_max_pair_u32(
        comm: *mut c_void,
        send: *const u32,
        recv: *mut u32,
        stream: *mut c_void,
    ) -> i32;
    fn mgbfs_bitmap_route(
        state_bytes: u32,
        domain: BitmapDeviceDomain,
        elements: u32,
        generators: u32,
        parents: *const c_void,
        count: u32,
        stride: u64,
        permutations: *const u32,
        world: u32,
        source: u32,
        shards: u32,
        capacity: u32,
        begin: u64,
        map: *const u32,
        output: *mut GenericRouteRecord,
        counts: *mut u32,
        error: *mut u32,
        stream: *mut c_void,
    ) -> i32;
    fn mgbfs_bitmap_route_grouped(
        state_bytes: u32,
        domain: BitmapDeviceDomain,
        elements: u32,
        generators: u32,
        parents: *const c_void,
        count: u32,
        stride: u64,
        permutations: *const u32,
        world: u32,
        source: u32,
        shards: u32,
        capacity: u32,
        begin: u64,
        map: *const u32,
        output: *mut GenericRouteRecord,
        counts: *mut u32,
        error: *mut u32,
        stream: *mut c_void,
    ) -> i32;
    fn mgbfs_segmented_batch_route_scratch_bytes(
        children: u32,
        buckets: u32,
        bytes: *mut usize,
    ) -> i32;
    fn mgbfs_segmented_batch_route(
        bitmap: u32,
        word_shard: u32,
        domain: BitmapDeviceDomain,
        state_bytes: u32,
        kind: u32,
        elements: u32,
        n: u32,
        m: u32,
        generators: u32,
        parents: *const c_void,
        count: u32,
        stride: u64,
        permutations: *const u32,
        matrices: *const i64,
        moduli: *const u32,
        seed: u64,
        bits: u32,
        world: u32,
        source: u32,
        shards: u32,
        capacity: u32,
        begin: u64,
        map: *const u32,
        cuts: *const u64,
        output: *mut GenericRouteRecord,
        counts: *mut u32,
        error: *mut u32,
        states: *mut c_void,
        scratch: *mut c_void,
        scratch_bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    fn mgbfs_hash_batch_scratch_bytes(
        n: u32,
        state_bytes: u32,
        packed: u32,
        bytes: *mut usize,
    ) -> i32;
    fn mgbfs_hash_batch_seed_v2(
        state_bytes: u32,
        elements: u32,
        input: *const c_void,
        segment: BatchHashSegment,
        hash: u64,
        runs: *mut BatchHashRun,
        count: *mut u32,
        accepted: *mut u64,
        stream: *mut c_void,
    ) -> i32;
    fn mgbfs_hash_batch_retire_bank_v2(
        runs: *mut BatchHashRun,
        count: *mut u32,
        capacity: u32,
        segments: *const BatchHashSegment,
        segment_count: u32,
        bank: u32,
        error: *mut u32,
        stream: *mut c_void,
    ) -> i32;
    fn mgbfs_hash_batch_accept_v2(
        state_bytes: u32,
        packed: u32,
        elements: u32,
        local: *const c_void,
        remote: *const c_void,
        lm: *const GenericRouteRecord,
        rm: *const GenericRouteRecord,
        lc: *const u32,
        rc: *const u32,
        rank: u32,
        world: u32,
        shard: u32,
        shards: u32,
        q: u32,
        visible: u32,
        selection: *const u32,
        selected: u32,
        raw_begin: u32,
        segments: *const BatchHashSegment,
        segment_count: u32,
        active: u32,
        bank: u32,
        runs: *mut BatchHashRun,
        run_count: *mut u32,
        run_capacity: u32,
        accepted: *mut u64,
        spill: *mut u32,
        spill_count: *mut u32,
        error: *mut u32,
        global_count: *mut u64,
        limit: u64,
        scratch: *mut c_void,
        scratch_bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    fn mgbfs_hash_batch_accept_profiled_v6(
        state_bytes: u32,
        packed: u32,
        elements: u32,
        local: *const c_void,
        remote: *const c_void,
        lm: *const GenericRouteRecord,
        rm: *const GenericRouteRecord,
        lc: *const u32,
        rc: *const u32,
        rank: u32,
        world: u32,
        shard: u32,
        shards: u32,
        q: u32,
        visible: u32,
        selection: *const u32,
        selected: u32,
        raw_begin: u32,
        segments: *const BatchHashSegment,
        segment_count: u32,
        active: u32,
        bank: u32,
        runs: *mut BatchHashRun,
        run_count: *mut u32,
        run_capacity: u32,
        accepted: *mut u64,
        spill: *mut u32,
        spill_count: *mut u32,
        error: *mut u32,
        global_count: *mut u64,
        limit: u64,
        scratch: *mut c_void,
        scratch_bytes: usize,
        lookup_start: *mut c_void,
        lookup_end: *mut c_void,
        misses: *mut u64,
        stream: *mut c_void,
        view: *const HashSeriesDirectory,
        max_series: u32,
    ) -> i32;
    fn mgbfs_hash_extent_remap_v1(
        refs: *mut c_void,
        rows: u32,
        ref_bytes: u32,
        row_bits: u32,
        remap: *const u32,
        segments: u32,
        error: *mut u32,
        stream: *mut c_void,
    ) -> i32;
    fn mgbfs_hash_batch_compact_scratch_bytes(entries: u32, bytes: *mut usize) -> i32;
    fn mgbfs_hash_batch_compact_tail_v2(
        state_bytes: u32,
        elements: u32,
        segments: *const BatchHashSegment,
        segment_count: u32,
        runs: *mut BatchHashRun,
        count: *mut u32,
        max_entries: u32,
        scratch: *mut c_void,
        scratch_bytes: usize,
        result: *mut u32,
        error: *mut u32,
        stream: *mut c_void,
    ) -> i32;
    fn mgbfs_bitmap_accept_batch_scratch_bytes(selected: u32, bytes: *mut usize) -> i32;
    fn mgbfs_bitmap_accept_batch(
        state_bytes: u32,
        packed: u32,
        elements: u32,
        local: *const c_void,
        remote: *const c_void,
        lm: *const GenericRouteRecord,
        rm: *const GenericRouteRecord,
        lc: *const u32,
        rc: *const u32,
        rank: u32,
        world: u32,
        owner: u32,
        total: u64,
        owner_len: u64,
        bits: *mut u64,
        shard: u32,
        shards: u32,
        q: u32,
        visible: u32,
        selection: *const u32,
        selected: u32,
        raw_begin: u32,
        active: SegmentDescriptor,
        bank: u32,
        accepted: *mut u64,
        spill: *mut u32,
        spill_count: *mut u32,
        error: *mut u32,
        global_count: *mut u64,
        limit: u64,
        scratch: *mut c_void,
        scratch_bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    fn mgbfs_bitmap_seed(
        state_bytes: u32,
        input: *const c_void,
        elements: u32,
        active: SegmentDescriptor,
        bits: *mut u64,
        local: u64,
        accepted: *mut u64,
        stream: *mut c_void,
    ) -> i32;
    fn mgbfs_bitmap_accept(
        state_bytes: u32,
        packed: u32,
        elements: u32,
        local: *const c_void,
        remote: *const c_void,
        lm: *const GenericRouteRecord,
        rm: *const GenericRouteRecord,
        lc: *const u32,
        rc: *const u32,
        rank: u32,
        world: u32,
        owner: u32,
        total: u64,
        owner_len: u64,
        bits: *mut u64,
        shard: u32,
        shards: u32,
        q: u32,
        visible: u32,
        selection: *const u32,
        selected: u32,
        active: SegmentDescriptor,
        bank: u32,
        accepted: *mut u64,
        spill: *mut u32,
        spill_count: *mut u32,
        error: *mut u32,
        global_count: *mut u64,
        limit: u64,
        stream: *mut c_void,
    ) -> i32;
    fn mgbfs_bitmap_accept_grouped(
        state_bytes: u32,
        packed: u32,
        elements: u32,
        local: *const c_void,
        remote: *const c_void,
        lm: *const GenericRouteRecord,
        rm: *const GenericRouteRecord,
        lc: *const u32,
        rc: *const u32,
        rank: u32,
        world: u32,
        owner: u32,
        total: u64,
        owner_len: u64,
        bits: *mut u64,
        shard: u32,
        shards: u32,
        q: u32,
        visible: u32,
        selection: *const u32,
        selected: u32,
        active: SegmentDescriptor,
        bank: u32,
        accepted: *mut u64,
        spill: *mut u32,
        spill_count: *mut u32,
        error: *mut u32,
        global_count: *mut u64,
        limit: u64,
        stream: *mut c_void,
    ) -> i32;
    fn mgbfs_generic_regenerate_all_routes_count_storage_wide_stride(
        state_bytes: u32,
        kind: u32,
        elements: u32,
        n: u32,
        m: u32,
        generators: u32,
        parents: *const c_void,
        count: u32,
        stride: u64,
        permutations: *const u32,
        matrices: *const i64,
        moduli: *const u32,
        source: u32,
        begin: u64,
        requests: *const GenericRouteRecord,
        counts: *const u32,
        capacity: u32,
        queues: u32,
        output: *mut c_void,
        error: *mut u32,
        stream: *mut c_void,
    ) -> i32;
    fn mgbfs_nccl_exchange_bounded_triplets(
        comm: *mut c_void,
        rank: u32,
        world: u32,
        shards: u32,
        capacity: u32,
        used: u32,
        payload: u64,
        state_bytes: u32,
        counts: *const c_void,
        records: *const c_void,
        states: *const c_void,
        recv_counts: *mut c_void,
        recv_records: *mut c_void,
        recv_states: *mut c_void,
        stream: *mut c_void,
    ) -> i32;
    fn mgbfs_nccl_exchange_exact_payload(
        comm: *mut c_void,
        rank: u32,
        world: u32,
        shards: u32,
        capacity: u32,
        payload: u64,
        state_bytes: u32,
        send_counts: *const u32,
        recv_counts: *const u32,
        records: *const c_void,
        states: *const c_void,
        recv_records: *mut c_void,
        recv_states: *mut c_void,
        stream: *mut c_void,
    ) -> i32;
    fn mgbfs_segmented_accept_u8(
        input: *const u8,
        hashes: *const u64,
        n: u32,
        elements: u32,
        sealed: *const SegmentDescriptor,
        ns: u32,
        active: SegmentDescriptor,
        bank: u32,
        accepted: *mut u64,
        future: *mut u64,
        error: *mut u32,
        stream: *mut c_void,
    ) -> i32;
    fn mgbfs_segmented_accept_i64(
        input: *const i64,
        hashes: *const u64,
        n: u32,
        elements: u32,
        sealed: *const SegmentDescriptor,
        ns: u32,
        active: SegmentDescriptor,
        bank: u32,
        accepted: *mut u64,
        future: *mut u64,
        error: *mut u32,
        stream: *mut c_void,
    ) -> i32;
    fn mgbfs_segmented_accept_routes_limited_u8(
        elements: u32,
        local: *const u8,
        remote: *const u8,
        lm: *const GenericRouteRecord,
        rm: *const GenericRouteRecord,
        lc: *const u32,
        rc: *const u32,
        rank: u32,
        world: u32,
        shard: u32,
        shards: u32,
        q: u32,
        visible: u32,
        packed: u32,
        selection: *const u32,
        selected: u32,
        sealed: *const SegmentDescriptor,
        ns: u32,
        active: SegmentDescriptor,
        bank: u32,
        accepted: *mut u64,
        future: *mut u64,
        spill: *mut u32,
        sc: *mut u32,
        error: *mut u32,
        global_count: *mut u64,
        limit: u64,
        stream: *mut c_void,
    ) -> i32;
    fn mgbfs_segmented_accept_routes_limited_grouped_u8(
        elements: u32,
        local: *const u8,
        remote: *const u8,
        lm: *const GenericRouteRecord,
        rm: *const GenericRouteRecord,
        lc: *const u32,
        rc: *const u32,
        rank: u32,
        world: u32,
        shard: u32,
        shards: u32,
        q: u32,
        visible: u32,
        packed: u32,
        selection: *const u32,
        selected: u32,
        sealed: *const SegmentDescriptor,
        ns: u32,
        active: SegmentDescriptor,
        bank: u32,
        accepted: *mut u64,
        future: *mut u64,
        spill: *mut u32,
        sc: *mut u32,
        error: *mut u32,
        global_count: *mut u64,
        limit: u64,
        stream: *mut c_void,
    ) -> i32;
    fn mgbfs_segmented_accept_routes_limited_i64(
        elements: u32,
        local: *const i64,
        remote: *const i64,
        lm: *const GenericRouteRecord,
        rm: *const GenericRouteRecord,
        lc: *const u32,
        rc: *const u32,
        rank: u32,
        world: u32,
        shard: u32,
        shards: u32,
        q: u32,
        visible: u32,
        selection: *const u32,
        selected: u32,
        sealed: *const SegmentDescriptor,
        ns: u32,
        active: SegmentDescriptor,
        bank: u32,
        accepted: *mut u64,
        future: *mut u64,
        spill: *mut u32,
        sc: *mut u32,
        error: *mut u32,
        global_count: *mut u64,
        limit: u64,
        stream: *mut c_void,
    ) -> i32;
    fn mgbfs_segmented_accept_routes_limited_grouped_i64(
        elements: u32,
        local: *const i64,
        remote: *const i64,
        lm: *const GenericRouteRecord,
        rm: *const GenericRouteRecord,
        lc: *const u32,
        rc: *const u32,
        rank: u32,
        world: u32,
        shard: u32,
        shards: u32,
        q: u32,
        visible: u32,
        selection: *const u32,
        selected: u32,
        sealed: *const SegmentDescriptor,
        ns: u32,
        active: SegmentDescriptor,
        bank: u32,
        accepted: *mut u64,
        future: *mut u64,
        spill: *mut u32,
        sc: *mut u32,
        error: *mut u32,
        global_count: *mut u64,
        limit: u64,
        stream: *mut c_void,
    ) -> i32;
    fn mgbfs_segmented_retire(
        seg: SegmentDescriptor,
        bank: u32,
        count: u64,
        error: *mut u32,
        stream: *mut c_void,
    ) -> i32;
    fn mgbfs_segmented_rehash_u8(
        width: u32,
        seg: SegmentDescriptor,
        c0: u64,
        c1: u64,
        c2: u64,
        seed: u64,
        bits: u32,
        error: *mut u32,
        stream: *mut c_void,
    ) -> i32;
    fn mgbfs_segmented_rehash_i64(
        width: u32,
        seg: SegmentDescriptor,
        c0: u64,
        c1: u64,
        c2: u64,
        seed: u64,
        bits: u32,
        error: *mut u32,
        stream: *mut c_void,
    ) -> i32;
}
struct RawBuffer {
    ptr: *mut c_void,
    bytes: usize,
    device: i32,
    host: *mut c_void,
}
impl RawBuffer {
    fn empty(device: i32) -> Self {
        Self {
            ptr: ptr::null_mut(),
            bytes: 0,
            device,
            host: ptr::null_mut(),
        }
    }

    fn try_new(bytes: usize, device: i32) -> Result<Option<Self>> {
        let mut p = ptr::null_mut();
        let bytes = bytes.max(1);
        let code = unsafe { cudaMalloc(&mut p, bytes) };
        if code == 2 {
            // Only classify allocation failure after prior stream work has been drained.
            // Clear the same runtime/thread's last error, but never hide a different one.
            let last = unsafe { cudaGetLastError() };
            if last != 0 && last != 2 {
                return Err(format!("SEGMENTED_MALLOC_LAST_ERROR_{last}"));
            }
            return Ok(None);
        }
        crate::generic_native::checked!(cudaMalloc, code)?;
        let allocation = Self {
            ptr: p,
            bytes,
            device,
            host: ptr::null_mut(),
        };
        crate::session_cache::csr_allocation(p, bytes)?;
        Ok(Some(allocation))
    }
    fn try_mapped(bytes: usize, device: i32) -> Result<Option<Self>> {
        use mgbfs_cuda::native_owner::{cudaFreeHost, cudaHostAlloc, cudaHostGetDevicePointer};
        let mut host = ptr::null_mut();
        // cudaHostAllocMapped. Keep the host address for the corresponding free.
        let code = unsafe { cudaHostAlloc(&mut host, bytes, 2) };
        if code == 2 {
            let _ = unsafe { cudaGetLastError() };
            return Ok(None);
        }
        crate::generic_native::checked!(cudaHostAlloc, code)?;
        let mut device_ptr = ptr::null_mut();
        let code = unsafe { cudaHostGetDevicePointer(&mut device_ptr, host, 0) };
        if code != 0 {
            unsafe {
                cudaFreeHost(host);
            }
            if matches!(code, 1 | 801) {
                let _ = unsafe { cudaGetLastError() };
                return Ok(None);
            }
            crate::generic_native::checked!(cudaHostGetDevicePointer, code)?;
        }
        Ok(Some(Self {
            ptr: device_ptr,
            bytes,
            device,
            host,
        }))
    }
    fn device_bytes(&self) -> u64 {
        if self.host.is_null() {
            self.bytes as u64
        } else {
            0
        }
    }
    fn mapped_bytes(&self) -> u64 {
        self.bytes as u64 - self.device_bytes()
    }
    fn at<T>(&self, offset: usize) -> *mut T {
        unsafe { self.ptr.cast::<u8>().add(offset).cast() }
    }
}
impl Drop for RawBuffer {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        if self.host.is_null() {
            crate::session_cache::csr_allocation_released(self.ptr);
        }
        unsafe {
            mgbfs_cuda::native_owner::cudaSetDevice(self.device);
            if self.host.is_null() {
                cudaFree(self.ptr);
            } else {
                mgbfs_cuda::native_owner::cudaFreeHost(self.host);
            }
        }
    }
}
const SEGMENT_COUNTER_BYTES: usize = 3 * std::mem::size_of::<u64>();

struct SegmentCounters {
    ptr: *mut c_void,
    bytes: usize,
}
impl SegmentCounters {
    fn at<T>(&self, offset: usize) -> *mut T {
        debug_assert!(offset < self.bytes);
        unsafe { self.ptr.cast::<u8>().add(offset).cast() }
    }
}

struct Segment {
    desc: SegmentDescriptor,
    state_bytes: u64,
    index_bytes: u64,
    _storage: RawBuffer,
    counts: SegmentCounters,
    parents: *mut ParentLink,
    // Same lifetime as the physical extent, including reuse as a spare.
    mapped_parents: Option<RawBuffer>,
    banks: [u64; 3],
    retired: u64,
    future_cursor: u64,
    future_scan_generation: u64,
    last_committed_birth: u64,
    device_bytes: u64,
}
impl Segment {
    fn reset_hash_extent(&mut self, stream: *mut c_void) -> Result<()> {
        debug_assert_eq!(self.banks, [0; 3]);
        if self.desc.slots_count != 0 {
            let slot_bytes = usize::try_from(
                self.desc
                    .slots_count
                    .checked_mul(8)
                    .ok_or("SEGMENT_ALLOCATION_RANGE")?,
            )
            .map_err(|_| "SEGMENT_ALLOCATION_RANGE")?;
            crate::generic_native::checked!(cudaMemsetAsync, unsafe {
                cudaMemsetAsync(self.desc.slots.cast(), 255, slot_bytes, stream)
            })?;
        }
        crate::generic_native::checked!(cudaMemsetAsync, unsafe {
            cudaMemsetAsync(self.counts.ptr, 0, self.counts.bytes, stream)
        })?;
        self.retired = 0;
        self.future_cursor = 0;
        self.future_scan_generation = 0;
        self.last_committed_birth = 0;
        Ok(())
    }
    fn try_new(
        layout: SegmentLayout,
        device: i32,
        stream: *mut c_void,
        sorted: bool,
        path: bool,
        mapped_parents: Option<RawBuffer>,
    ) -> Result<Option<Self>> {
        let total = usize::try_from(layout.device_bytes).map_err(|_| "SEGMENT_ALLOCATION_RANGE")?;
        let state_bytes =
            usize::try_from(layout.state_bytes).map_err(|_| "SEGMENT_ALLOCATION_RANGE")?;
        let position_bytes =
            usize::try_from(layout.position_bytes).map_err(|_| "SEGMENT_ALLOCATION_RANGE")?;
        let parent_bytes = if path && mapped_parents.is_none() {
            layout
                .rows_per_bank
                .checked_mul(u64::from(layout.banks))
                .and_then(|rows| rows.checked_mul(PATH_PARENT_BYTES))
                .and_then(|bytes| usize::try_from(bytes).ok())
                .ok_or("SEGMENT_ALLOCATION_RANGE")?
        } else {
            0
        };
        let slot_bytes = total
            .checked_sub(SEGMENT_COUNTER_BYTES)
            .and_then(|n| n.checked_sub(parent_bytes))
            .and_then(|n| n.checked_sub(state_bytes))
            .and_then(|n| n.checked_sub(position_bytes))
            .ok_or("SEGMENT_ALLOCATION_RANGE")?;
        let slot_offset = SEGMENT_COUNTER_BYTES + parent_bytes;
        let data_offset = slot_offset + slot_bytes;
        // Place i64/Pack4 states on the 8-byte boundary. A state extent with
        // an unaligned length contains only byte elements, so it can go last.
        let (state_offset, position_offset) = if state_bytes % 8 == 0 {
            (data_offset, data_offset + state_bytes)
        } else {
            (data_offset + position_bytes, data_offset)
        };
        let Some(storage) = RawBuffer::try_new(total, device)? else {
            return Ok(None);
        };
        let counts = SegmentCounters {
            ptr: storage.ptr,
            bytes: SEGMENT_COUNTER_BYTES,
        };
        let slots: *mut u64 = if slot_bytes == 0 {
            ptr::null_mut()
        } else {
            storage.at(slot_offset)
        };
        let parents = if let Some(buffer) = mapped_parents.as_ref() {
            buffer.ptr.cast::<ParentLink>()
        } else if path {
            storage.at(SEGMENT_COUNTER_BYTES)
        } else {
            ptr::null_mut()
        };
        let positions = if position_bytes == 0 {
            ptr::null_mut()
        } else {
            storage.at(position_offset)
        };
        if !sorted && slot_bytes != 0 {
            crate::generic_native::checked!(cudaMemsetAsync, unsafe {
                cudaMemsetAsync(slots.cast(), 255, slot_bytes, stream)
            })?;
        }
        crate::generic_native::checked!(cudaMemsetAsync, unsafe {
            cudaMemsetAsync(counts.ptr, 0, counts.bytes, stream)
        })?;
        let desc = SegmentDescriptor {
            slots,
            states: storage.at(state_offset),
            positions,
            slots_count: layout.slots,
            capacity: layout.rows_per_bank,
            banks: layout.banks,
            position_item_bytes: layout.position_item_bytes,
        };
        Ok(Some(Self {
            desc,
            state_bytes: layout.state_bytes,
            index_bytes: (slot_bytes + position_bytes) as u64,
            _storage: storage,
            counts,
            parents,
            mapped_parents,
            banks: [0; 3],
            retired: 0,
            future_cursor: 0,
            future_scan_generation: 0,
            last_committed_birth: 0,
            device_bytes: layout.device_bytes,
        }))
    }
}
struct Queue {
    records: Buffer,
    counts: Buffer,
    states: Buffer,
}
impl Queue {
    fn new(p: &Plan, d: i32) -> Result<Self> {
        let n = p.world as usize * p.shards as usize;
        let q = p.queue_capacity as usize;
        Ok(Self {
            records: Buffer::new(n * q * 32, d)?,
            counts: Buffer::new(n * 4, d)?,
            states: Buffer::new(n * q * p.queue_payload_bytes(), d)?,
        })
    }
}
impl Queue {
    fn control_only(counts: usize, device: i32) -> Result<Self> {
        Ok(Self {
            records: Buffer::new(0, device)?,
            states: Buffer::new(0, device)?,
            counts: Buffer::new(counts, device)?,
        })
    }
    fn side(&self) -> QueueSide {
        QueueSide {
            records: self.records.ptr,
            states: self.states.ptr,
            counts: self.counts.ptr.cast(),
        }
    }
    fn compact(plan: &Plan, rows: u32, peer_words: usize, device: i32) -> Result<Self> {
        let rows = rows as usize;
        let counts = plan.world as usize * plan.shards as usize * std::mem::size_of::<u32>()
            + PACKET_ROUTE_STATUS_BYTES + peer_words * std::mem::size_of::<u32>();
        let payload_bytes = if plan.dense_local_direct_rank {
            0
        } else {
            plan.queue_payload_bytes()
        };
        let payload = rows
            .checked_mul(payload_bytes)
            .ok_or("SEGMENT_PACKET_PRODUCER_SIZE")?;
        Ok(Self {
            records: Buffer::new(
                rows.checked_mul(32).ok_or("SEGMENT_PACKET_PRODUCER_SIZE")?,
                device,
            )?,
            states: Buffer::new(payload, device)?,
            counts: Buffer::new(counts, device)?,
        })
    }
    fn slice(&self, queue: usize, row_offset: usize, plan: &Plan) -> QueueSide {
        QueueSide {
            records: self.records.at(row_offset * 32),
            // The compact owner ABI requires a non-null states pointer even
            // when its dense destination consumes only the exact rank record.
            states: if plan.dense_local_direct_rank {
                self.states.ptr
            } else {
                self.states.at(row_offset * plan.queue_payload_bytes())
            },
            counts: self.counts.at(queue * 4),
        }
    }
}

#[derive(Clone, Copy)]
struct QueueSide {
    records: *mut c_void,
    states: *mut c_void,
    counts: *mut u32,
}

enum OwnerInputs<'a> {
    Routed {
        local: QueueSide,
        remote: QueueSide,
        shards: &'a [usize],
        visible: u32,
    },
    Compact {
        shards: &'a [PacketOwnerShard],
        config: PacketConfig,
    },
}

type BitmapPacketOwnerFn =
    unsafe extern "C" fn(*const BitmapPacketOwnerArgs, u32, *mut c_void) -> i32;
type BitmapPacketBatchFn = unsafe extern "C" fn(*const BitmapPacketOwnerArgs, *mut c_void) -> i32;
type Pack4PacketOwnerFn = unsafe extern "C" fn(Pack4OwnerArgs, *mut c_void) -> i32;
type CompactXorRouteFn = unsafe extern "C" fn(
    u32,
    u32,
    BitmapDeviceDomain,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *const c_void,
    u32,
    u64,
    *const u32,
    *const i64,
    *const u32,
    u64,
    u32,
    u32,
    u32,
    u32,
    u32,
    u64,
    *const u32,
    *const u64,
    *mut GenericRouteRecord,
    *mut u32,
    *mut u32,
    *mut c_void,
    *mut c_void,
    usize,
    *mut c_void,
    u32,
    u64,
    u32,
    *const u64,
) -> i32;

#[repr(C)]
struct BitmapPacketOwnerArgs {
    state_bytes: u32,
    packed: u32,
    elements: u32,
    states: *const c_void,
    records: *const GenericRouteRecord,
    counts: *const u32,
    world: u32,
    owner: u32,
    shard: u32,
    shards: u32,
    total: u64,
    owner_len: u64,
    bits: *mut u64,
    capacity: u32,
    visible: u32,
    selection: *const u32,
    selected: u32,
    raw_begin: u32,
    active: SegmentDescriptor,
    bank: u32,
    accepted: *mut u64,
    spill: *mut u32,
    spill_count: *mut u32,
    error: *mut u32,
    global_count: *mut u64,
    limit: u64,
    scratch: *mut c_void,
    scratch_bytes: usize,
}

type ByteWireOwnerFn = unsafe extern "C" fn(
    u32,
    u32,
    u32,
    *const c_void,
    u32,
    *const u32,
    u32,
    *const SegmentDescriptor,
    u32,
    SegmentDescriptor,
    u32,
    *mut u64,
    *mut u32,
    *mut u32,
    *mut u32,
    *mut u64,
    u64,
    *mut c_void,
) -> i32;
#[derive(Clone, Copy, Default, serde::Serialize)]
struct SyncCounts {
    nccl_reduce_votes: u64,
    nccl_round_gathers: u64,
    nccl_layer_count_gathers: u64,
    legacy_chunk_votes: u64,
    legacy_chunk_count_exchanges: u64,
    legacy_chunk_payload_submissions: u64,
    packet_hub_layer_commits: u64,
}

impl SyncCounts {
    fn since(self, start: Self) -> Self {
        Self {
            nccl_reduce_votes: self.nccl_reduce_votes - start.nccl_reduce_votes,
            nccl_round_gathers: self.nccl_round_gathers - start.nccl_round_gathers,
            nccl_layer_count_gathers: self.nccl_layer_count_gathers
                - start.nccl_layer_count_gathers,
            legacy_chunk_votes: self.legacy_chunk_votes - start.legacy_chunk_votes,
            legacy_chunk_count_exchanges: self.legacy_chunk_count_exchanges
                - start.legacy_chunk_count_exchanges,
            legacy_chunk_payload_submissions: self.legacy_chunk_payload_submissions
                - start.legacy_chunk_payload_submissions,
            packet_hub_layer_commits: self.packet_hub_layer_commits
                - start.packet_hub_layer_commits,
        }
    }
}

// Pinned metadata lets each lane enqueue its D2H copies before the host
// waits, avoiding synchronous default-stream copies while routing overlaps.
struct PinnedStatus {
    ptr: *mut u32,
}
impl PinnedStatus {
    fn try_new(bytes: usize) -> Result<Option<Self>> {
        if std::env::var("MGBFS_SEGMENT_TEST_NO_PINNED").as_deref() == Ok("1") {
            return Ok(None);
        }
        let mut p = ptr::null_mut();
        let code = unsafe { mgbfs_cuda::native_owner::cudaHostAlloc(&mut p, bytes, 0) };
        if code == 2 || code == 801 {
            let last = unsafe { cudaGetLastError() };
            if last != 0 && last != code {
                return Err(format!("SEGMENTED_PIN_LAST_ERROR_{last}"));
            }
            eprintln!("SEGMENTED_PINNED_METADATA_UNAVAILABLE code={code}");
            return Ok(None);
        }
        crate::generic_native::checked!(cudaHostAlloc, code)?;
        Ok(Some(Self { ptr: p.cast() }))
    }
}
impl Drop for PinnedStatus {
    fn drop(&mut self) {
        unsafe {
            mgbfs_cuda::native_owner::cudaFreeHost(self.ptr.cast());
        }
    }
}
// A lane owns its stream, control word and ping-pong spill queues until its
// current shard is fully accepted. Two lanes must never target the same shard.
// Optional CUDA-event diagnostics. Normal jobs allocate no timing events.
const HASH_MISS_BUCKETS: usize = 33;
const HASH_EXACT_MISS_LIMIT: usize = 64;
const HASH_EXACT_MISS_BUCKETS: usize = HASH_EXACT_MISS_LIMIT + 2;
type ProfiledHashAccept = unsafe extern "C" fn(
    u32,
    u32,
    u32,
    *const c_void,
    *const c_void,
    *const GenericRouteRecord,
    *const GenericRouteRecord,
    *const u32,
    *const u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *const u32,
    u32,
    u32,
    *const BatchHashSegment,
    u32,
    u32,
    u32,
    *mut BatchHashRun,
    *mut u32,
    u32,
    *mut u64,
    *mut u32,
    *mut u32,
    *mut u32,
    *mut u64,
    u64,
    *mut c_void,
    usize,
    *mut c_void,
    *mut c_void,
    *mut u64,
    *mut c_void,
    *const HashSeriesDirectory,
    u32,
) -> i32;

fn exact_hash_miss_kernel() -> Result<ProfiledHashAccept> {
    let symbol = unsafe {
        libc::dlsym(
            libc::RTLD_DEFAULT,
            b"mgbfs_hash_batch_accept_exact_miss_v1\0".as_ptr().cast(),
        )
    };
    if symbol.is_null() {
        return Err("SEGMENTED_HASH_EXACT_MISS_CUDA_ABI_UNAVAILABLE".into());
    }
    Ok(unsafe { std::mem::transmute::<*mut c_void, ProfiledHashAccept>(symbol) })
}

struct HashTiming {
    events: [*mut c_void; 6],
    device: i32,
    misses: Buffer,
    exact: Option<ProfiledHashAccept>,
}
impl HashTiming {
    fn new(device: i32, exact: Option<ProfiledHashAccept>) -> Result<Self> {
        let bins = if exact.is_some() {
            HASH_EXACT_MISS_BUCKETS
        } else {
            HASH_MISS_BUCKETS
        };
        let misses = Buffer::new(bins * size_of::<u64>(), device)?;
        misses.upload(&[0u64; HASH_EXACT_MISS_BUCKETS][..bins])?;
        let mut t = Self {
            events: [ptr::null_mut(); 6],
            device,
            misses,
            exact,
        };
        for e in &mut t.events {
            crate::generic_native::checked!(cudaEventCreateWithFlags, unsafe {
                cudaEventCreateWithFlags(e, 0)
            })?;
        }
        Ok(t)
    }
    fn record(&self, i: usize, stream: *mut c_void) -> Result<()> {
        crate::generic_native::checked!(cudaEventRecord, unsafe {
            cudaEventRecord(self.events[i], stream)
        })
    }
    fn elapsed(&self, a: usize, b: usize) -> Result<f64> {
        let mut ms = 0f32;
        crate::generic_native::checked!(cudaEventElapsedTime, unsafe {
            cudaEventElapsedTime(&mut ms, self.events[a], self.events[b])
        })?;
        Ok(f64::from(ms))
    }
}
impl Drop for HashTiming {
    fn drop(&mut self) {
        unsafe {
            mgbfs_cuda::native_owner::cudaSetDevice(self.device);
            for e in self.events {
                if !e.is_null() {
                    cudaEventDestroy(e);
                }
            }
        }
    }
}
struct Lane {
    stream: Stream,
    control: Buffer,
    spill: [Buffer; 2],
    host: Option<PinnedStatus>,
    scratch: Option<RawBuffer>,
    timing: Option<HashTiming>,
}
impl Lane {
    fn new(
        device: i32,
        bound: usize,
        scratch_bytes: usize,
        enable_hash_timing: bool,
        exact_misses: Option<ProfiledHashAccept>,
    ) -> Result<Self> {
        let bytes = bound.checked_mul(4).ok_or("SEGMENTED_SPILL_SIZE")?;
        let scratch = if scratch_bytes == 0 {
            None
        } else {
            Some(
                RawBuffer::try_new(scratch_bytes, device)?
                    .ok_or("SEGMENTED_BATCH_LANE_SCRATCH_OOM")?,
            )
        };
        Ok(Self {
            stream: Stream::new(device)?,
            control: Buffer::new(16, device)?,
            spill: [Buffer::new(bytes, device)?, Buffer::new(bytes, device)?],
            host: PinnedStatus::try_new(24)?,
            scratch,
            timing: if enable_hash_timing {
                Some(HashTiming::new(device, exact_misses)?)
            } else {
                None
            },
        })
    }
}
struct OwnerProgress {
    shard: usize,
    pass: usize,
    round: usize,
    selected: u32,
    cap_probe: bool,
    grow_runs: bool,
    raw_begin: u32,
    raw: RawTileCursor,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct BitmapDeviceDomain {
    symbols: *const i64,
    counts: *const u32,
    distinct: u32,
    elements: u32,
    total: u64,
}
impl BitmapDeviceDomain {
    pub(crate) const EMPTY: Self = Self {
        symbols: ptr::null(),
        counts: ptr::null(),
        distinct: 0,
        elements: 0,
        total: 0,
    };
}
// The packed path is opt-in and capability-gated; no old library is allowed
// to silently interpret these structs. Sizes and ABI version are checked.
#[repr(C)]
#[derive(Clone, Copy)]
struct Pack4RouteArgs {
    dictionary: BitmapPack4Dictionary,
    domain: BitmapDeviceDomain,
    parents: *const u64,
    permutations: *const u32,
    count: u32,
    generators: u32,
    world: u32,
    source: u32,
    shards: u32,
    capacity: u32,
    state_bytes: u32,
    grouped: u32,
    map: *const u32,
    records: *mut GenericRouteRecord,
    payload: *mut c_void,
    counts: *mut u32,
    error: *mut u32,
    owner_page: u32,
    owner_boundary: u64,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Pack4OwnerArgs {
    dictionary: BitmapPack4Dictionary,
    elements: u32,
    state_bytes: u32,
    packed: u32,
    local: *const c_void,
    remote: *const c_void,
    local_meta: *const GenericRouteRecord,
    remote_meta: *const GenericRouteRecord,
    local_counts: *const u32,
    remote_counts: *const u32,
    rank: u32,
    world: u32,
    owner: u32,
    total: u64,
    owner_len: u64,
    bits: *mut u64,
    shard: u32,
    shards: u32,
    q: u32,
    visible: u32,
    selection: *const u32,
    selected: u32,
    capacity: u64,
    banks: u32,
    bank: u32,
    rows: *mut u64,
    accepted: *mut u64,
    global_count: *mut u64,
    global_limit: u64,
    spill: *mut u32,
    spill_count: *mut u32,
    error: *mut u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Pack4SeedArgs {
    dictionary: BitmapPack4Dictionary,
    input: *const i64,
    row: *mut u64,
    bits: *mut u64,
    accepted: *mut u64,
    error: *mut u32,
    local: u64,
    owner_len: u64,
}
type Pack4RouteFn = unsafe extern "C" fn(Pack4RouteArgs, *mut c_void) -> i32;
type Pack4OwnerFn = unsafe extern "C" fn(Pack4OwnerArgs, *mut c_void) -> i32;
type Pack4SeedFn = unsafe extern "C" fn(Pack4SeedArgs, *mut c_void) -> i32;
#[derive(Clone, Copy)]
struct Pack4Fns {
    route: Pack4RouteFn,
    owner: Pack4OwnerFn,
    seed: Pack4SeedFn,
}
impl Pack4Fns {
    unsafe fn load() -> Option<Self> {
        let query = libc::dlsym(
            libc::RTLD_DEFAULT,
            b"mgbfs_pack4_bfs_abi_query\0".as_ptr().cast(),
        );
        let route = libc::dlsym(libc::RTLD_DEFAULT, b"mgbfs_pack4_route\0".as_ptr().cast());
        let owner = libc::dlsym(
            libc::RTLD_DEFAULT,
            b"mgbfs_pack4_owner_accept\0".as_ptr().cast(),
        );
        let seed = libc::dlsym(libc::RTLD_DEFAULT, b"mgbfs_pack4_seed\0".as_ptr().cast());
        if query.is_null() || route.is_null() || owner.is_null() || seed.is_null() {
            return None;
        }
        let query: unsafe extern "C" fn(u32) -> u32 = std::mem::transmute(query);
        let expected = [
            crate::segmented_history::BITMAP_PACK4_ABI_VERSION as usize,
            std::mem::size_of::<BitmapPack4Dictionary>(),
            std::mem::size_of::<Pack4RouteArgs>(),
            std::mem::size_of::<Pack4OwnerArgs>(),
            std::mem::size_of::<Pack4SeedArgs>(),
        ];
        if expected
            .iter()
            .enumerate()
            .any(|(i, &v)| query(i as u32) as usize != v)
            || query(999) != 0
        {
            return None;
        }
        Some(Self {
            route: std::mem::transmute(route),
            owner: std::mem::transmute(owner),
            seed: std::mem::transmute(seed),
        })
    }
}
#[derive(Clone, Copy)]
struct Pack4State {
    dictionary: BitmapPack4Dictionary,
    fns: Pack4Fns,
}
pub(crate) fn pack4_capability() -> bool {
    unsafe { Pack4Fns::load().is_some() }
}

pub(crate) fn nearest_abi_ready() -> bool {
    NearestFns::load().is_some()
}
pub(crate) fn wide_sender_filter_abi_ready() -> bool {
    packet::wide_sender_filter_kernels().is_ok()
}
pub(crate) fn bidirectional_nearest_abi_ready() -> bool {
    nearest::bidirectional_abi_ready()
}
fn decode_pack4(d: BitmapPack4Dictionary, word: u64) -> Result<Vec<i64>> {
    let width = BitmapPack4Dictionary::width(d.elements, d.distinct);
    if d.elements == 0
        || d.elements > 64
        || d.distinct == 0
        || d.distinct > 16
        || d.distinct > d.elements
        || d.elements * width > 64
    {
        return Err("BITMAP_PACK4_DICTIONARY".into());
    }
    if d.elements * width < 64 && (word >> (width * d.elements)) != 0 {
        return Err("BITMAP_PACK4_NONZERO_PADDING".into());
    }
    let mut out = Vec::with_capacity(d.elements as usize);
    for e in 0..d.elements {
        let i = ((word >> (width * e)) & ((1 << width) - 1)) as usize;
        if i >= d.distinct as usize {
            return Err("BITMAP_PACK4_BAD_ORDINAL".into());
        }
        out.push(d.symbols[i]);
    }
    Ok(out)
}
type BitmapRouteV2 = unsafe extern "C" fn(
    state_bytes: u32,
    domain: BitmapDeviceDomain,
    elements: u32,
    generators: u32,
    parents: *const c_void,
    count: u32,
    stride: u64,
    permutations: *const u32,
    world: u32,
    source: u32,
    shards: u32,
    capacity: u32,
    begin: u64,
    map: *const u32,
    output: *mut GenericRouteRecord,
    counts: *mut u32,
    error: *mut u32,
    stream: *mut c_void,
    layout_page: u32,
    layout_boundary: u64,
) -> i32;
type BatchRouteV2 = unsafe extern "C" fn(
    bitmap: u32,
    word_shard: u32,
    domain: BitmapDeviceDomain,
    state_bytes: u32,
    kind: u32,
    elements: u32,
    n: u32,
    m: u32,
    generators: u32,
    parents: *const c_void,
    count: u32,
    stride: u64,
    permutations: *const u32,
    matrices: *const i64,
    moduli: *const u32,
    seed: u64,
    bits: u32,
    world: u32,
    source: u32,
    shards: u32,
    capacity: u32,
    begin: u64,
    map: *const u32,
    cuts: *const u64,
    output: *mut GenericRouteRecord,
    counts: *mut u32,
    error: *mut u32,
    states: *mut c_void,
    scratch: *mut c_void,
    scratch_bytes: usize,
    stream: *mut c_void,
    layout_page: u32,
    layout_boundary: u64,
) -> i32;
#[derive(Clone, Copy)]
struct BitmapRouteFns {
    normal: BitmapRouteV2,
    grouped: BitmapRouteV2,
    batch: BatchRouteV2,
}
impl BitmapRouteFns {
    unsafe fn load() -> Option<Self> {
        let normal = libc::dlsym(
            libc::RTLD_DEFAULT,
            b"mgbfs_bitmap_route_v2\0".as_ptr().cast(),
        );
        let grouped = libc::dlsym(
            libc::RTLD_DEFAULT,
            b"mgbfs_bitmap_route_grouped_v2\0".as_ptr().cast(),
        );
        let batch = libc::dlsym(
            libc::RTLD_DEFAULT,
            b"mgbfs_segmented_batch_route_v2\0".as_ptr().cast(),
        );
        if normal.is_null() || grouped.is_null() || batch.is_null() {
            return None;
        }
        Some(Self {
            normal: std::mem::transmute(normal),
            grouped: std::mem::transmute(grouped),
            batch: std::mem::transmute(batch),
        })
    }
}
struct BitmapState {
    dense: Option<DenseBitmap>,
    domain: BitmapDeviceDomain,
    cyclic_phases: bool,
    prime_phase_span: Option<serde_json::Value>,
    affine_coordinates: Option<serde_json::Value>,
    // Only the bounded terminal sample needs the inverse coordinate map.
    interval_affine: Option<AffineRank>,
    affine_binary_generation: Option<serde_json::Value>,
    affine_sparse_generation: Option<serde_json::Value>,
    _symbols: Buffer,
    _counts: Buffer,
    bits: RawBuffer,
    owner: u32,
    owner_len: u64,
    owner_page: u32,
    owner_boundary: u64,
    immutable_routes: Option<BitmapRouteFns>,
    xor: Option<(CompactXorRouteFn, Buffer)>,
    product_program: Option<(Buffer, u32)>,
    rotation: Option<RotationBitmap>,
    dense_pull: Option<dense::DensePullPlan>,
    weighted_owners: Option<WeightedBitmapOwners>,
}
struct RotationBitmap {
    codec: RotationRank,
    program: Buffer,
    tail_counts: Option<(Buffer, u32)>,
}

struct WeightedBitmapOwners {
    intervals: BitmapOwnerIntervals,
    device_ends: Buffer,
}
struct DescriptorCache {
    data: RawBuffer,
    count: usize,
}
struct BatchHashShard {
    snapshots: Vec<HashSeriesSnapshot>,
    snapshot_rebuilds: u64,
    snapshot_retirements: u64,
    snapshot_evicted_for_rebuild: u64,
    snapshot_deferred: u64,
    snapshot_rebuild_seconds: f64,
    snapshot_deferred_seconds: f64,
    lookup_max_series: u32,
    dir: RawBuffer,
    capacity: u32,
    host_count: u32,
    view: Option<DescriptorCache>,
    max_runs: u32,
    run_histogram: std::collections::BTreeMap<u32, u64>,
    timed_max_runs: u32,
    timed_run_histogram: std::collections::BTreeMap<u32, u64>,
    deferred_merges: u64,
    merged_runs: u64,
}
impl BatchHashShard {
    fn replaced_runs(&self) -> u32 {
        self.snapshots
            .iter()
            .map(|snapshot| snapshot.view.replaced_runs)
            .sum()
    }
    fn searched_series(&self) -> u32 {
        self.host_count - self.replaced_runs() + self.snapshots.len() as u32
    }
    fn snapshot_directory(&self) -> HashSeriesDirectory {
        let empty = HashSeriesView {
            keys: ptr::null(),
            references: ptr::null(),
            prefix_offsets: ptr::null(),
            length: 0,
            replaced_runs: 0,
            reference_bytes: 0,
            row_bits: 0,
        };
        let mut directory = HashSeriesDirectory {
            series: [empty; 3],
            count: self.snapshots.len() as u32,
            replaced_runs: self.replaced_runs(),
        };
        for (dst, snapshot) in directory.series.iter_mut().zip(&self.snapshots) {
            *dst = snapshot.view;
        }
        directory
    }
    fn count_ptr(&self) -> *mut u32 {
        self.dir
            .at(self.capacity as usize * std::mem::size_of::<BatchHashRun>())
    }
    fn observe(&mut self, n: u32, timed: bool) {
        self.host_count = n;
        self.max_runs = self.max_runs.max(n);
        *self.run_histogram.entry(n).or_insert(0) += 1;
        if timed {
            self.timed_max_runs = self.timed_max_runs.max(n);
            *self.timed_run_histogram.entry(n).or_insert(0) += 1;
        }
    }
    fn median_of(hist: &std::collections::BTreeMap<u32, u64>) -> Option<u32> {
        let count = hist.values().copied().sum::<u64>();
        if count == 0 {
            return None;
        }
        let mut seen = 0u64;
        for (&n, &v) in hist {
            seen += v;
            if seen >= (count + 1) / 2 {
                return Some(n);
            }
        }
        None
    }
    fn median(&self) -> Option<u32> {
        Self::median_of(&self.run_histogram)
    }
    fn timed_median(&self) -> Option<u32> {
        Self::median_of(&self.timed_run_histogram)
    }
}
impl Segment {
    fn sorted_view(&self) -> BatchHashSegment {
        BatchHashSegment {
            states: self.desc.states,
            keys: self.desc.slots,
            rows: self.desc.positions.cast(),
            capacity: self.desc.capacity,
            banks: self.desc.banks,
        }
    }
}
struct OwnerPrepared {
    sealed: *const SegmentDescriptor,
    descriptor_count: u32,
    hash_segments: *const BatchHashSegment,
    hash_count: u32,
    hash_runs: *mut BatchHashRun,
    hash_run_count: *mut u32,
    hash_run_capacity: u32,
}
// Diagnostic only: events measure stream intervals around the route and first
// owner kernel. Normal execution creates no timing events and adds no waits.
struct OverlapProbe {
    events: [*mut c_void; 5],
    device: i32,
    owner_recorded: bool,
}
impl OverlapProbe {
    fn new(device: i32) -> Result<Self> {
        let mut v = Self {
            events: [ptr::null_mut(); 5],
            device,
            owner_recorded: false,
        };
        for e in &mut v.events {
            crate::generic_native::checked!(cudaEventCreateWithFlags, unsafe {
                cudaEventCreateWithFlags(e, 0)
            })?;
        }
        Ok(v)
    }
    fn start_route(&self, stream: *mut c_void) -> Result<()> {
        for i in [0, 1] {
            crate::generic_native::checked!(cudaEventRecord, unsafe {
                cudaEventRecord(self.events[i], stream)
            })?;
        }
        Ok(())
    }
    fn end_route(&self, stream: *mut c_void) -> Result<()> {
        crate::generic_native::checked!(cudaEventRecord, unsafe {
            cudaEventRecord(self.events[2], stream)
        })
    }
    fn start_owner(&self, stream: *mut c_void) -> Result<()> {
        crate::generic_native::checked!(cudaStreamWaitEvent, unsafe {
            cudaStreamWaitEvent(stream, self.events[0], 0)
        })?;
        crate::generic_native::checked!(cudaEventRecord, unsafe {
            cudaEventRecord(self.events[3], stream)
        })
    }
    fn end_owner(&mut self, stream: *mut c_void) -> Result<()> {
        crate::generic_native::checked!(cudaEventRecord, unsafe {
            cudaEventRecord(self.events[4], stream)
        })?;
        self.owner_recorded = true;
        Ok(())
    }
    fn report(&self, rank: u32, depth: u64) -> Result<()> {
        if !self.owner_recorded {
            return Ok(());
        }
        for i in [2, 4] {
            crate::generic_native::checked!(cudaEventSynchronize, unsafe {
                cudaEventSynchronize(self.events[i])
            })?;
        }
        let mut v = [0f32; 4];
        for i in 0..4 {
            crate::generic_native::checked!(cudaEventElapsedTime, unsafe {
                cudaEventElapsedTime(&mut v[i], self.events[0], self.events[i + 1])
            })?;
        }
        let overlap = (v[1].min(v[3]) - v[0].max(v[2])).max(0.);
        eprintln!("SEGMENT_OVERLAP rank={rank} depth={depth} route_start_ms={} route_end_ms={} owner_start_ms={} owner_end_ms={} overlap_ms={}",v[0],v[1],v[2],v[3],overlap);
        Ok(())
    }
}
impl Drop for OverlapProbe {
    fn drop(&mut self) {
        unsafe {
            mgbfs_cuda::native_owner::cudaSetDevice(self.device);
            for e in self.events {
                if !e.is_null() {
                    cudaEventDestroy(e);
                }
            }
        }
    }
}
struct Comm {
    ptr: *mut c_void,
    healthy: Cell<bool>,
    aborted: Cell<bool>,
}
impl Comm {
    fn abort_once(&self) {
        if !self.aborted.get() && !self.ptr.is_null() {
            crate::session_cache::permit_comm(false);
            let result = crate::generic_native::checked!(mgbfs_nccl_abort, unsafe {
                mgbfs_nccl_abort(self.ptr)
            });
            self.aborted.set(true);
            if let Err(error) = result {
                eprintln!("SEGMENTED_COMM_ABORT_ERROR {error}");
            }
        }
    }

    fn abort_and_drain(&self, stream: *mut c_void) {
        self.abort_once();
        let _ = unsafe { cudaStreamSynchronize(stream) };
    }
}
impl Drop for Comm {
    fn drop(&mut self) {
        unsafe {
            if !self.ptr.is_null() {
                if !self.healthy.get() || crate::native_fault::failed() {
                    self.abort_once();
                }
                if self.aborted.get() || !crate::session_cache::comm_put(self.ptr) {
                    mgbfs_nccl_destroy(self.ptr);
                }
            }
        }
    }
}
fn mix(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

// Only quiescent, unclaimed session extents are released. Reclaim idle CUDA
// pool allocations before admitting segment geometry, so a previous job
// cannot make reusable memory appear unavailable to the next graph.
fn segment_sizing_memory_info() -> Result<(usize, usize)> {
    crate::session_cache::release_unused_buffers();
    crate::generic_pool::trim_idle()?;
    let (mut free, mut total) = (0usize, 0usize);
    crate::generic_native::checked!(cudaMemGetInfo, unsafe {
        mgbfs_cuda::native_owner::cudaMemGetInfo(&mut free, &mut total)
    })?;
    Ok((free, total))
}

pub struct SegmentedDistributedBfs {
    nearest: Option<NearestState>,
    parent_host_limit: u64,
    parent_host_peak: u64,
    ownership: Option<PathOwnership>,
    window: Option<WindowState>,
    strategy: SegmentStrategy,
    compact_positions: bool,
    pack4: Option<Pack4State>,
    terminal_samples: TerminalSamples,
    previous_snapshot: Option<Buffer>,
    previous_snapshot_rows: usize,
    dense_previous_snapshot: Option<Vec<Vec<i64>>>,
    previous_snapshot_valid: bool,
    previous_global: u64,
    base: GenericNativeBfs,
    affine_packed: Option<affine_packed::Device>,
    plan: Plan,
    rank: u32,
    seed: u64,
    bits: u32,
    layout: SegmentLayout,
    bitmap: Option<BitmapState>,
    segments: Vec<Vec<Segment>>,
    reuse_hash_segments: bool,
    spare_hash_segment: Option<Segment>,
    hash_segment_reuses: u64,
    descriptor_cache: Vec<Option<DescriptorCache>>,
    hash_shards: Vec<Option<BatchHashShard>>,
    cold_history: Option<ColdHistory>,
    remaining_bytes: u64,
    storage_budget: u64,
    storage_peak_requested: u64,
    reserve_bytes: u64,
    configured_rows: u64,
    bank_totals: [u64; 3],
    future_history: Option<future_retirement::FutureHistory>,
    return_history: Option<future_retirement::ReturnHistory>,
    future_retired_rows: u64,
    future_retired_extent_bytes: u64,
    future_scan_peak_bytes: u64,
    peak_live_rows: u64,
    last_resource: Option<serde_json::Value>,
    // A Batch owner ran out of space. Drain the epoch before agreeing to
    // discard its private bank. This traversal never advances after a stop.
    packet_resource: bool,
    capacity_limit: Option<u64>,
    current: Vec<Range>,
    previous: Vec<Range>,
    counts: Vec<u64>,
    generation_rates: Vec<u32>,
    generation_staging: Option<packet::GenerationStaging>,
    interval_generation_v2: bool,
    depth: u64,
    source_retries: u64,
    active_batch: u32,
    queue_batch_ceiling: u32,
    admitted_batch: u32,
    batch_recovery: bool,
    batch_recovery_policy: crate::segmented_strategy::QueueBatchRecovery,
    batch_recoveries: u64,
    layer_stats: bool,
    layer_stats_low: u64,
    layer_stats_high: u64,
    profile_spill: u64,
    profile_owner_passes: u64,
    peak_owner_lanes: u32,
    prefetched_chunks: u64,
    overlap_samples: u32,
    admitted_owner_cuts: Option<Vec<u64>>,
    admitted_owner_weight_rows: Option<u64>,
    owner_weights_pinned: Option<bool>,
    initial_hash_extent_rows: Option<u64>,
    packet: Option<PacketRuntime>,
    packet_pipeline_timing: Option<packet::PipelineTiming>,
    global_sync: std::cell::Cell<SyncCounts>,
    last_layer_sync: SyncCounts,
    remote_payload_transfers: u64,
    hash_reclaimed_segments: u64,
    hash_reclaimed_device_bytes: u64,
    send: [Queue; 2],
    recv: Queue,
    route_stream: Stream,
    route_scratch: Option<RawBuffer>,
    loop_free_route: Option<LoopFreeRoute>,
    exact_batch_routed_candidates: u64,
    compact_batch_routed_candidates: u64,
    batch_offsets: Option<Buffer>,
    batch_offsets_host: Vec<u32>,
    batch_dense_origins: Option<crate::segmented_strategy::DenseOriginsFn>,
    batch_tile: u32,
    batch_merge_rows: u32,
    batch_merge_enabled: bool,
    hash_lookup_limit: Option<u32>,
    hash_index_placement: hash_index::HashIndexPlacement,
    hash_eager_tail: Option<u32>,
    hash_timing_bounds: Option<(u64, u64)>,
    hash_owner_ms: f64,
    hash_lookup_ms: f64,
    hash_merge_ms: f64,
    hash_lookup_directory_runs: HashLookupDirectorySeries,
    hash_snapshot_timed_lookups: u64,
    hash_snapshot_installations: u64,
    hash_snapshot_suffix_rebuilds: u64,
    hash_snapshot_reused_prefix_rows: u64,
    hash_snapshot_reused_prefix_rebuilds: u64,
    hash_snapshot_mapped_host_installations: u64,
    hash_snapshot_device_migrations: u64,
    hash_snapshot_migrated_device_bytes: u64,
    hash_snapshot_rebuild_peak_bytes: u64,
    hash_snapshot_mapped_peak_bytes: u64,
    hash_snapshot_storage_evictions: u64,
    input_stats_bounds: Option<(u64, u64)>,
    input_valid: u64,
    input_raw_elements: u64,
    input_raw_tiles: u64,
    input_spill_elements: u64,
    input_spill_tiles: u64,
    input_empty_self: u64,
    input_empty_peer: u64,
    route_errors: [Buffer; 2],
    control: Buffer,
    map: Buffer,
    host_owner_map: Vec<u32>,
    dense_owner_migrations: dense::OwnerMigrations,
    dense_pull_layers: u64,
    dense_pull_workspace: Option<dense::DensePullWorkspace>,
    reuse_dense_pull_workspace: bool,
    dense_pull_workspace_reused_layers: u64,
    dense_pull_frontier_clear_bytes_avoided: u64,
    dense_first_pull_depth: Option<u64>,
    dense_pull_unseen_by_rank: Option<Vec<u64>>,
    dense_tail_pull_layers: u64,
    dense_first_tail_pull_depth: Option<u64>,
    dense_owner_adaptation_enabled: bool,
    dense_owner_previous_counts: Vec<u64>,
    cuts: Option<Buffer>,
    lanes: Vec<Lane>,
    comm: Rc<Comm>,
    test_oom_done: bool,
    bounds_trace: bool,
    overlap_bounds: Option<(u64, u64)>,
    exact_exchange: bool,
    transport_trace: bool,
    remote_records_sent: u64,
    remote_padded_records: u64,
    test_count_payload: bool,
}

// Controls the bounded current/previous state samples in a traversal receipt.
// Path results and full state archives have separate output contracts.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TerminalSamples {
    SignedVectors,
    Omitted,
}

impl TerminalSamples {
    fn require_signed_vectors(self) -> Result<()> {
        match self {
            Self::SignedVectors => Ok(()),
            Self::Omitted => Err("SEGMENTED_TERMINAL_SAMPLES_OMITTED".into()),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ArenaPurpose {
    Traversal,
    Nearest,
    Window,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum CsrSenderFilter {
    Off,
    HostTile,
    DeviceLayer,
}

impl CsrSenderFilter {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::HostTile => "host_tile",
            Self::DeviceLayer => "device_layer",
        }
    }
}

pub fn explicit_csr_abi_ready() -> bool {
    DenseFns::load().is_some()
        && [
            b"mgbfs_dense_bitmap_select_local_v1\0".as_slice(),
            b"mgbfs_segmented_compact_preexpanded_weighted_rank_v1\0".as_slice(),
            b"mgbfs_segmented_dense_global_rank_packet_v1\0".as_slice(),
            b"mgbfs_bitmap_accept_weighted_packet_v1\0".as_slice(),
        ]
        .into_iter()
        .all(|name| !unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr().cast()) }.is_null())
}

pub(crate) fn clear_csr_resident() {
    packet::clear_csr_resident();
}

pub(crate) fn prepare_csr_resident(key: String) {
    packet::prepare_csr_resident(key);
}

pub(crate) fn admit_csr_resident(free: u64, reserve: u64) -> Result<()> {
    packet::admit_csr_resident(free, reserve)
}

pub fn explicit_csr_local_abi_ready() -> bool {
    DenseFns::load().is_some()
        && !unsafe {
            libc::dlsym(
                libc::RTLD_DEFAULT,
                b"mgbfs_dense_bitmap_select_local_v1\0".as_ptr().cast(),
            )
        }
        .is_null()
        && PacketConfig::local_rank()
            .enable_local_csr_ranks()
            .is_some()
}

impl SegmentedDistributedBfs {
    pub(crate) fn csr_resident_receipt(&self) -> Option<serde_json::Value> {
        self.packet
            .as_ref()
            .and_then(PacketRuntime::csr_resident_receipt)
    }

    pub(crate) fn retain_csr_resident(&self) {
        if let Some(packet) = &self.packet {
            packet.retain_csr_resident();
        }
    }

    fn note_sync(&self, update: impl FnOnce(&mut SyncCounts)) {
        if self.plan.world > 1 {
            let mut counters = self.global_sync.get();
            update(&mut counters);
            self.global_sync.set(counters);
        }
    }
    fn reduce_vote<const N: usize>(
        &mut self,
        local: [u32; N],
        reduce: impl FnOnce(*mut c_void, *const u32, *mut u32, *mut c_void) -> Result<()>,
    ) -> Result<[u32; N]> {
        if self.plan.world == 1 {
            return Ok(local);
        }
        let stream = self.base.stream.ptr;
        let bytes = std::mem::size_of_val(&local);
        let mut global = [0u32; N];
        // Ordering on this nonblocking stream covers the pageable H2D copy,
        // the collective and the copy back with one completion wait.
        let submitted = (|| -> Result<()> {
            let input = self.control.at::<u32>(0);
            let output = self.control.at::<u32>(bytes);
            crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                cudaMemcpyAsync(input.cast(), local.as_ptr().cast(), bytes, 1, stream)
            })?;
            self.note_sync(|counts| counts.nccl_reduce_votes += 1);
            reduce(self.comm.ptr, input, output, stream)?;
            crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                cudaMemcpyAsync(global.as_mut_ptr().cast(), output.cast(), bytes, 2, stream)
            })
        })();
        if let Err(error) = submitted.and_then(|()| self.wait_boundary_stream()) {
            if !self.comm.aborted.get() {
                self.signal_packet_failure();
            }
            // Keep both host arrays alive until the stream drains, including
            // on a submission error before the normal boundary wait begins.
            self.comm.abort_and_drain(stream);
            return Err(error);
        }
        Ok(global)
    }
    fn vote(&mut self, value: u32) -> Result<u32> {
        let [global] = self.reduce_vote([value], |comm, input, output, stream| {
            crate::generic_native::checked!(mgbfs_nccl_all_reduce_max_u32, unsafe {
                mgbfs_nccl_all_reduce_max_u32(comm, input, output, stream)
            })
        })?;
        Ok(global)
    }
    // One collective independently reduces the error vote and the actual
    // maximum queue size, so every rank uses identical bounded NCCL messages.
    fn vote_route_and_max(&mut self, value: u32, local_max: u32) -> Result<(u32, u32)> {
        let [global_value, global_max] =
            self.reduce_vote([value, local_max], |comm, input, output, stream| {
                crate::generic_native::checked!(mgbfs_nccl_all_reduce_max_pair_u32, unsafe {
                    mgbfs_nccl_all_reduce_max_pair_u32(comm, input, output, stream)
                })
            })?;
        Ok((global_value, global_max))
    }
    // Agree on a bounded number of source chunks once per layer, instead of
    // voting for remaining work after every chunk. A queue retry recomputes it.
    fn global_rounds(&self, work: &[Range], index: usize, cursor: u64, batch: u32) -> Result<u64> {
        if batch == 0 {
            return Err("SEGMENTED_BATCH_ZERO".into());
        }
        let mut local = 0u64;
        for (i, r) in work.iter().enumerate().skip(index) {
            let begin = if i == index {
                cursor.max(r.begin)
            } else {
                r.begin
            };
            if begin > r.end {
                return Err("SEGMENTED_RANGE_CURSOR".into());
            }
            let n = r.end - begin;
            let b = u64::from(batch);
            local = local
                .checked_add(n / b + u64::from(n % b != 0))
                .ok_or("SEGMENTED_ROUND_COUNT_OVERFLOW")?;
        }
        if self.plan.world == 1 {
            return Ok(local);
        }
        let st = self.base.stream.ptr;
        crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
            cudaMemcpyAsync(
                self.control.at::<c_void>(32),
                (&local as *const u64).cast(),
                8,
                1,
                st,
            )
        })?;
        self.note_sync(|counts| counts.nccl_round_gathers += 1);
        crate::generic_native::checked!(mgbfs_nccl_all_gather_u64, unsafe {
            mgbfs_nccl_all_gather_u64(self.comm.ptr, self.control.at(32), self.control.at(64), st)
        })?;
        let mut ranks = vec![0u64; self.plan.world as usize];
        crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
            cudaMemcpyAsync(
                ranks.as_mut_ptr().cast(),
                self.control.at::<c_void>(64),
                ranks.len() * 8,
                2,
                st,
            )
        })?;
        crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
            cudaStreamSynchronize(st)
        })?;
        Ok(ranks.into_iter().max().unwrap_or(0))
    }
    pub fn collective_stop(&mut self, v: u32) -> Result<u32> {
        // Arm communicator cancellation before the root vote as well as layers.
        self.connect_packet_control()?;
        self.vote(v)
    }
    pub fn global_frontier(&self) -> u64 {
        self.counts.iter().sum()
    }
    pub(crate) fn dense_rank_domain(&self) -> Option<u64> {
        let bitmap = self.bitmap.as_ref()?;
        bitmap.dense.as_ref()?;
        Some(bitmap.domain.total)
    }
    pub fn frontier_bucket(&self) -> u32 {
        63 - self
            .counts
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            .max(1)
            .leading_zeros()
    }
    pub fn strategy_name(&self) -> &'static str {
        self.strategy.name()
    }

    pub(super) fn exact_batch_route_count(&self) -> Option<u64> {
        (self.strategy == SegmentStrategy::Batch
            && self.exact_exchange
            && self.bitmap.is_none()
            && self.packet.is_none())
        .then_some(self.exact_batch_routed_candidates)
    }
    fn layer_stats_active(&self) -> bool {
        let depth = self.depth.saturating_add(1);
        self.layer_stats && self.layer_stats_low <= depth && depth <= self.layer_stats_high
    }
    pub fn source_retries(&self) -> u64 {
        self.source_retries
    }
    pub fn peak_owner_lanes(&self) -> u32 {
        self.peak_owner_lanes
    }
    fn transport_totals(&self) -> (u64, u64, u64, u64) {
        let sync = self.global_sync.get();
        // Count sends at the NCCL API boundary, independently of NCCL's wire protocol.
        if let Some(packet) = &self.packet {
            packet.transport_totals()
        } else {
            let row_bytes = 32 + self.plan.queue_payload_bytes() as u64;
            let records = self.remote_records_sent;
            let submitted_records = records.saturating_add(self.remote_padded_records);
            let count_sends = sync
                .legacy_chunk_count_exchanges
                .saturating_mul(u64::from(self.plan.world - 1));
            let count_bytes = count_sends.saturating_mul(u64::from(self.plan.shards) * 4);
            let fields =
                1 + (self.plan.queue_payload_bytes() as u64 / u64::from(self.plan.state_bytes));
            (
                records.saturating_mul(row_bytes),
                submitted_records
                    .saturating_mul(row_bytes)
                    .saturating_add(count_bytes),
                count_bytes,
                self.remote_payload_transfers
                    .saturating_mul(fields)
                    .saturating_add(count_sends),
            )
        }
    }
    pub fn size_profile_events(&self) -> Vec<serde_json::Value> {
        vec![]
    }
    pub fn set_size_profile(&mut self, batch: u32, gemm: bool) -> Result<()> {
        if batch == 0 || batch > self.plan.batch || gemm {
            return Err("SEGMENTED_UNSUPPORTED_SIZE_PROFILE".into());
        }
        self.active_batch = batch;
        Ok(())
    }
    pub fn quiesce(&self) -> Result<()> {
        crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
            cudaStreamSynchronize(self.route_stream.ptr)
        })?;
        crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
            cudaStreamSynchronize(self.base.stream.ptr)
        })?;
        for lane in &self.lanes {
            crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                cudaStreamSynchronize(lane.stream.ptr)
            })?;
        }
        if crate::native_fault::failed() {
            // A previously agreed stop still needs a successful retirement vote.
            return Err(format!(
                "SEGMENTED_FINISH_NATIVE_FAULT {}",
                crate::native_fault::snapshot()["native_error"]
            ));
        }
        Ok(())
    }
    /// Called after all ranks have drained and published their result.
    pub fn permit_quiesced_reuse(&mut self) {
        if crate::native_fault::failed() {
            return;
        }
        if self.comm.aborted.get() {
            // A stopped packet epoch requires a fresh NCCL generation. Its
            // drained, rank-local allocations can still back the next job.
            crate::session_cache::permit_drained_buffer_reuse();
            return;
        }
        self.comm.healthy.set(true);
        crate::session_cache::certify_segmented_comm();
        crate::session_cache::permit_comm(true);
    }
}
// Abort before GenericNativeBfs and its stream fields are dropped. Ordinary
// Rust errors must not put a potentially poisoned communicator in the cache.
impl Drop for SegmentedDistributedBfs {
    fn drop(&mut self) {
        if !self.comm.healthy.get() || crate::native_fault::failed() {
            self.signal_packet_failure();
        }
        // Abort failed communicators before any blocking stream drain. An
        // outstanding transfer can depend on a rank that already exited.
        if !self.comm.healthy.get() || crate::native_fault::failed() {
            self.comm.abort_once();
        }
        if self.comm.aborted.get() {
            if let Some(stream) = self
                .packet
                .as_ref()
                .and_then(|transport| transport.stream.as_ref())
            {
                // Packet staging also reads the producer tile owned by this BFS.
                // Drain before field destruction, after aborting any outstanding P2P.
                unsafe {
                    cudaStreamSynchronize(stream.ptr);
                }
            }
        }
        // Drain prefetched routing before its frontier and queues are dropped.
        unsafe {
            cudaStreamSynchronize(self.route_stream.ptr);
        }
        if self
            .packet
            .as_ref()
            .is_some_and(|transport| transport.client.is_some())
            && !self.comm.aborted.get()
        {
            // Clear the borrowed cancellation pointer before caching or dropping Comm.
            unsafe {
                mgbfs_nccl_bind_cancel(self.comm.ptr, None, ptr::null_mut());
            }
        }
    }
}

impl SegmentedDistributedBfs {
    pub(crate) fn uses_packet_transport(&self) -> bool {
        self.packet.is_some() && !self.plan.dense_local_direct_rank
    }

    pub fn advance(&mut self) -> Result<DistributedAdvance> {
        self.advance_with_stop(|| 0, &mut 0)
    }

    pub(crate) fn advance_with_stop(
        &mut self,
        boundary_stop: impl Fn() -> u32,
        next_stop: &mut u32,
    ) -> Result<DistributedAdvance> {
        *next_stop = 0;
        let observe_transport =
            self.dense_owner_adaptation_enabled || self.generation_staging.is_some();
        let owner_pipeline_started = observe_transport.then(std::time::Instant::now);
        self.connect_packet_control()?;
        let owner_transport_start = observe_transport.then(|| self.transport_totals());
        let transport_start = self.layer_stats_active().then(|| self.transport_totals());
        // Exact payload exchange and padded exchange have different NCCL message
        // contracts. Agree once before the first chunk so a per-rank environment
        // mismatch fails cleanly instead of deadlocking point-to-point transfers.
        if self.depth == 0 && self.packet.is_none() {
            let (exact, padded) = self.vote_route_and_max(
                u32::from(self.exact_exchange),
                u32::from(!self.exact_exchange),
            )?;
            if exact != 0 && padded != 0 {
                return Err("SEGMENTED_EXCHANGE_MODE_MISMATCH".into());
            }
        }
        if let (Ok(r), Ok(d)) = (
            std::env::var("MGBFS_SEGMENT_TEST_FATAL_RANK"),
            std::env::var("MGBFS_SEGMENT_TEST_FATAL_AFTER_DEPTH"),
        ) {
            if r.parse::<u32>().ok() == Some(self.rank)
                && d.parse::<u64>().ok().map_or(false, |v| self.depth >= v)
            {
                return Err("SEGMENTED_TEST_ONE_RANK_FAILURE".into());
            }
        }
        let st = self.base.stream.ptr;
        let p = self.plan.clone();
        let future = if self.layout.banks > 1 {
            ((self.depth + 1) % u64::from(self.layout.banks)) as u32
        } else {
            0
        };
        let tracing = std::env::var("MGBFS_SEGMENT_TEST_TIMING").as_deref() == Ok("1");
        if self.packet.is_some() {
            let depth = self.depth.saturating_add(1);
            self.reset_packet_pipeline_timing(
                tracing && (self.layer_stats_low..=self.layer_stats_high).contains(&depth),
            );
        }
        let mut tick = std::time::Instant::now();
        let mut phases = [0u128; 7];
        macro_rules! record {
            ($i:expr) => {
                if tracing {
                    phases[$i] += tick.elapsed().as_micros();
                    tick = std::time::Instant::now();
                }
            };
        }
        // Both directions use the same committed frontiers. Release Pull's
        // scratch before Push can allocate storage or sample a retired bank.
        let pull_request = if self.packet.is_some() {
            self.dense_pull_request()?
        } else {
            None
        };
        if pull_request.is_none() {
            self.release_dense_pull_workspace();
        }
        let mut prepared_pull = None;
        let maintenance = (|| -> Result<u32> {
            self.snapshot_previous_before_reuse()?;
            if let Err(error) =
                self.spill_cold_bank(future, || cold_history::checkpoint(boundary_stop()))
            {
                let code = 10 + cold_history::stop_reason(&error);
                self.last_resource = Some(serde_json::json!({
                    "reason": "exact_cold_history_retire",
                    "detail": error,
                    "rank": self.rank,
                    "completed_depth": self.depth,
                }));
                return Ok(code);
            }
            // Confirm admission before retiring the future bitmap. Once
            // admitted, Pull writes every word. A declined request still
            // clears the bitmap and builds the Push index as usual.
            if let Some(request) = pull_request {
                prepared_pull = self.prepare_dense_pull(request)?;
            }
            let code = self.maintain(future, prepared_pull.is_some())?;
            if code == 0 {
                let code=self.maintain_return_pages(&boundary_stop)?;
                if code != 0{return Ok(code)}
                let code=self.maintain_future_pages(&boundary_stop)?;
                if code != 0{return Ok(code)}
                if prepared_pull.is_none() {
                    self.index_dense_push_frontier(&self.current)?;
                }
                if let Some(eager_tail) = self.hash_eager_tail {
                    // The launch-time check independently enforces the hard series limit.
                    self.refresh_hash_series_snapshots(eager_tail, None)?;
                }
            }
            Ok(code)
        })();
        // Reuse the existing legacy boundary vote for host failures. A rank
        // must still enter it if local maintenance returned an error.
        let local_status = match &maintenance {
            Ok(0) => 0,
            Ok(code) => 100 + code,
            Err(_) => 99,
        };
        // Packet peers cannot commit before this rank seals. A local failure
        // closes the job through the control channel, with no pre-layer vote.
        let status = if self.packet.is_some() {
            local_status
        } else {
            self.vote(local_status)?
        };
        maintenance?;
        if self.cold_history.is_some() && matches!(status, 110..=112) {
            *next_stop = match status {
                111 => 1,
                112 => 2,
                _ => 0,
            };
            return Ok(DistributedAdvance::Resource { fatal: 10 });
        }
        if status != 0 {
            return Err(format!("SEGMENTED_MAINTENANCE_{status}"));
        }
        if self.capacity_limit.is_some() {
            let initial = self.bank_totals[future as usize];
            crate::generic_native::checked!(cudaMemcpy, unsafe {
                cudaMemcpy(
                    self.control.at::<c_void>(24),
                    (&initial as *const u64).cast(),
                    8,
                    1,
                )
            })?;
        }
        // Rolling banks start at row zero. Only retain-all storage needs the
        // previous high-water marks to delimit this layer's newly appended rows.
        let before = if self.layout.banks == 1 {
            self.segments
                .iter()
                .map(|bucket| bucket.iter().map(|s| s.banks[0]).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        // Maintenance has finished remapping segment IDs. Keep the committed
        // ranges intact until execution either publishes the layer or returns.
        let work = std::mem::take(&mut self.current);
        let result = (|| -> Result<DistributedAdvance> {
            let mut wi = 0usize;
            let mut cursor = work.first().map_or(0, |r| r.begin);
            let mut batch = self.active_batch.max(1).min(self.queue_batch_ceiling);
            // A profile may choose a smaller initial batch. Check agreement once per
            // layer in opt-in mode before its exact exchange lengths can diverge.
            if self.batch_recovery && self.packet.is_none() {
                let (maximum, complement_maximum) = self.vote_route_and_max(batch, !batch)?;
                if maximum != !complement_maximum {
                    return Err("SEGMENTED_BATCH_RANK_MISMATCH".into());
                }
            }
            let layer_retries_start = self.source_retries;
            let stats = self.layer_stats_active();
            let spill_start = self.profile_spill;
            let passes_start = self.profile_owner_passes;
            let stat_len = if stats {
                p.world as usize * p.shards as usize
            } else {
                0
            };
            let mut sent_counts = vec![0u64; stat_len];
            let mut received_counts = vec![0u64; stat_len];
            let mut parents = 0u64;
            let mut stat_waves = 0u64;
            let mut peak_send = 0u32;
            let mut peak_receive = 0u32;
            let mut layer_peak_queue = 0u32;
            let mut packet_peak_parents = None;
            let mut packet_candidates = None;
            let mut generation_rate = 0u32;
            let mut generation_sample_parents = 0u64;
            let mut generation_transfer_ns = 0u64;
            let mut owner_pipeline_times = [0; 4];
            let mut packet_pipeline_timing = None;
            let mut rank_prefilter_layer = None;
            let mut dense_pull = None;
            let layer_had_work = if self.packet.is_some() {
                if let Some(prepared) = prepared_pull {
                    dense_pull = Some(self.execute_dense_pull(future, prepared)?);
                }
                let packet_work = if dense_pull.is_some() {
                    &[][..]
                } else {
                    work.as_slice()
                };
                let layer = match self.advance_packets(
                    packet_work,
                    future,
                    &mut batch,
                    stats,
                    &boundary_stop,
                    owner_pipeline_started,
                )? {
                    Ok(layer) => layer,
                    Err(code) => {
                        *next_stop = match code {
                            PACKET_CANCELLED => 1,
                            PACKET_DEADLINE => 2,
                            _ => 0,
                        };
                        return Ok(DistributedAdvance::Resource { fatal: code });
                    }
                };
                parents = layer.parents;
                stat_waves = layer.waves;
                packet_peak_parents = Some(layer.peak_parents_per_wave);
                packet_candidates = Some(layer.candidates);
                rank_prefilter_layer = Some(layer.rank_prefilter);
                generation_transfer_ns = layer.generation_transfer_ns;
                packet_pipeline_timing = layer.pipeline_timing;
                generation_sample_parents = layer.route_sample_parents;
                generation_rate = layer.generation_rate;
                if let Some((_, first_bytes, _, first_packets)) = owner_transport_start {
                    let (_, bytes, _, packets) = self.transport_totals();
                    owner_pipeline_times = [
                        layer.pipeline_source_ns,
                        layer.pipeline_wall_ns,
                        bytes.saturating_sub(first_bytes),
                        packets.saturating_sub(first_packets),
                    ];
                }
                layer_peak_queue = layer.max_bucket;
                if stats {
                    sent_counts = layer.sent;
                    received_counts = layer.received;
                    peak_send = layer.max_bucket;
                    peak_receive = layer.max_received_bucket;
                }
                record!(4);
                !work.is_empty()
            } else {
                let mut rounds = self.global_rounds(&work, wi, cursor, batch)?;
                let layer_had_work = rounds > 0;
                let mut pending_owner = 0u32;
                let owner_vote = |route, owner, boundary_reason: u32| {
                    let (owner, requested_stop) = match owner {
                        cold_history::OWNER_CANCELLED => (0, 1),
                        cold_history::OWNER_DEADLINE => (0, 2),
                        _ => (owner, 0),
                    };
                    crate::segmented_history::route_owner_vote(route, owner).max(
                        crate::segmented_history::route_owner_stop_vote(
                            boundary_reason.max(requested_stop),
                        ),
                    )
                };
                let mut slot = 0usize;
                record!(0);
                if rounds > 0 {
                    self.start_route(slot, &work, wi, cursor, batch)?;
                }
                loop {
                    if rounds == 0 {
                        self.note_sync(|counts| counts.legacy_chunk_votes += 1);
                        let global = self.vote(owner_vote(0, pending_owner, 0))?;
                        record!(5);
                        match crate::segmented_history::decode_route_owner_vote(global) {
                            crate::segmented_history::SegmentVote::Continue => {}
                            crate::segmented_history::SegmentVote::Stop(reason) => {
                                *next_stop = reason;
                                return Ok(DistributedAdvance::Resource { fatal: 0 });
                            }
                            crate::segmented_history::SegmentVote::Resource => {
                                return Ok(DistributedAdvance::Resource { fatal: 10 })
                            }
                            crate::segmented_history::SegmentVote::OwnerFatal(e) => {
                                return Err(format!("SEGMENTED_OWNER_{e}"))
                            }
                            _ => return Err("SEGMENTED_FINAL_VOTE_INVALID".into()),
                        }
                        break;
                    }
                    let mut source_errors = self.finish_route(slot)?;
                    #[cfg(debug_assertions)]
                    if self.depth >= 1 {
                        if std::env::var("MGBFS_SEGMENT_TEST_VOTE_SOURCE").as_deref() == Ok("1") {
                            source_errors[0] |= 2;
                        }
                        if std::env::var("MGBFS_SEGMENT_TEST_VOTE_OWNER_RESOURCE").as_deref()
                            == Ok("1")
                        {
                            pending_owner = 10;
                        }
                    }
                    record!(1);
                    let classified = crate::segmented_history::classify_route_and_regeneration(
                        source_errors[0],
                        source_errors[1],
                    );
                    if classified > 1 || pending_owner != 0 {
                        eprintln!(
                            "SEGMENTED_RANK_VOTE rank={} route={} regeneration={} owner={}",
                            self.rank, source_errors[0], source_errors[1], pending_owner
                        );
                    }
                    self.note_sync(|counts| counts.legacy_chunk_votes += 1);
                    let local_vote = owner_vote(classified, pending_owner, boundary_stop());
                    let (source, global_max) =
                        self.vote_route_and_max(local_vote, source_errors[2])?;
                    pending_owner = 0;
                    record!(2);
                    match crate::segmented_history::decode_route_owner_vote(source) {
                        crate::segmented_history::SegmentVote::Continue => {}
                        crate::segmented_history::SegmentVote::Stop(reason) => {
                            *next_stop = reason;
                            return Ok(DistributedAdvance::Resource { fatal: 0 });
                        }
                        crate::segmented_history::SegmentVote::Retry if batch > 1 => {
                            batch = (batch / 2).max(1);
                            self.source_retries += 1;
                            // The collective retry vote is identical across ranks. Retain this
                            // safe upper bound for later layers of this BFS; size profiles may
                            // still choose a smaller batch. A new BFS starts with a fresh bound.
                            self.queue_batch_ceiling = self.queue_batch_ceiling.min(batch);
                            rounds = self.global_rounds(&work, wi, cursor, batch)?;
                            self.start_route(slot, &work, wi, cursor, batch)?;
                            continue;
                        }
                        crate::segmented_history::SegmentVote::Retry => {
                            return Err("SEGMENTED_ROUTE_1".into())
                        }
                        crate::segmented_history::SegmentVote::Resource => {
                            return Ok(DistributedAdvance::Resource { fatal: 10 })
                        }
                        crate::segmented_history::SegmentVote::OwnerFatal(e) => {
                            return Err(format!("SEGMENTED_OWNER_{e}"))
                        }
                        crate::segmented_history::SegmentVote::SourceFatal(e) => {
                            return Err(format!("SEGMENTED_ROUTE_{e}"))
                        }
                    }
                    let moves = self
                        .loop_free_route
                        .as_ref()
                        .map_or(self.base.generators, |route| {
                            route.route_bound(self.base.generators)
                        });
                    let upper = (u64::from(batch) * u64::from(moves))
                        .min(u64::from(p.queue_capacity)) as u32;
                    if global_max > upper {
                        return Err("SEGMENTED_ROUTE_COUNT_BOUND".into());
                    }
                    layer_peak_queue = layer_peak_queue.max(global_max);
                    let used = global_max;
                    if self.bounds_trace {
                        eprintln!(
                            "SEGMENT_BOUNDS rank={} depth={} local={} global={} upper={}",
                            self.rank, self.depth, source_errors[2], global_max, upper
                        );
                    }
                    let send = &self.send[slot];
                    self.note_sync(|counts| counts.legacy_chunk_count_exchanges += 1);
                    if p.world > 1 && self.exact_exchange {
                        // Counts establish matched per-peer lengths before payload submission.
                        crate::generic_native::checked!(mgbfs_nccl_exchange_triplets, unsafe {
                            mgbfs_nccl_exchange_triplets(
                                self.comm.ptr,
                                self.rank,
                                p.world,
                                send.counts.ptr,
                                u64::from(p.shards) * 4,
                                ptr::null(),
                                0,
                                ptr::null(),
                                0,
                                self.recv.counts.ptr,
                                ptr::null_mut(),
                                ptr::null_mut(),
                                st,
                            )
                        })?;
                    } else if p.world > 1 {
                        if used != 0 {
                            self.note_sync(|counts| counts.legacy_chunk_payload_submissions += 1);
                        }
                        crate::generic_native::checked!(
                            mgbfs_nccl_exchange_bounded_triplets,
                            unsafe {
                                mgbfs_nccl_exchange_bounded_triplets(
                                    self.comm.ptr,
                                    self.rank,
                                    p.world,
                                    p.shards,
                                    p.queue_capacity,
                                    used,
                                    p.queue_payload_bytes() as u64,
                                    p.state_bytes,
                                    send.counts.ptr,
                                    send.records.ptr,
                                    send.states.ptr,
                                    self.recv.counts.ptr,
                                    self.recv.records.ptr,
                                    self.recv.states.ptr,
                                    st,
                                )
                            }
                        )?;
                    }
                    let n = p.world as usize * p.shards as usize;
                    let mut lc = vec![0u32; n];
                    let mut rc = vec![0u32; n];
                    crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                        cudaMemcpyAsync(lc.as_mut_ptr().cast(), send.counts.ptr, n * 4, 2, st)
                    })?;
                    if p.world > 1 {
                        crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                            cudaMemcpyAsync(
                                rc.as_mut_ptr().cast(),
                                self.recv.counts.ptr,
                                n * 4,
                                2,
                                st,
                            )
                        })?;
                    }
                    crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                        cudaStreamSynchronize(st)
                    })?;
                    if p.world > 1 && self.exact_exchange {
                        if self.test_count_payload {
                            crate::segmented_host_ready::injected("count-payload")?;
                        }
                        self.note_sync(|counts| counts.legacy_chunk_payload_submissions += 1);
                        crate::generic_native::checked!(
                            mgbfs_nccl_exchange_exact_payload,
                            unsafe {
                                mgbfs_nccl_exchange_exact_payload(
                                    self.comm.ptr,
                                    self.rank,
                                    p.world,
                                    p.shards,
                                    p.queue_capacity,
                                    p.queue_payload_bytes() as u64,
                                    p.state_bytes,
                                    lc.as_ptr(),
                                    rc.as_ptr(),
                                    send.records.ptr,
                                    send.states.ptr,
                                    self.recv.records.ptr,
                                    self.recv.states.ptr,
                                    st,
                                )
                            }
                        )?;
                    }
                    if self.strategy == SegmentStrategy::Batch
                        && self.exact_exchange
                        && self.bitmap.is_none()
                    {
                        let routed = lc.iter().map(|&count| u64::from(count)).sum::<u64>();
                        self.exact_batch_routed_candidates =
                            self.exact_batch_routed_candidates.saturating_add(routed);
                    }
                    if stats {
                        stat_waves = stat_waves.saturating_add(1);
                        if wi < work.len() {
                            parents = parents
                                .saturating_add((work[wi].end - cursor).min(u64::from(batch)));
                        }
                        for peer in 0..p.world as usize {
                            for shard in 0..p.shards as usize {
                                let index = peer * p.shards as usize + shard;
                                let sent = lc[index];
                                let recv = if peer == self.rank as usize {
                                    lc[index]
                                } else {
                                    rc[index]
                                };
                                sent_counts[index] =
                                    sent_counts[index].saturating_add(u64::from(sent));
                                received_counts[index] =
                                    received_counts[index].saturating_add(u64::from(recv));
                                peak_send = peak_send.max(sent);
                                peak_receive = peak_receive.max(recv);
                            }
                        }
                    }
                    if p.world > 1 {
                        for peer in 0..p.world as usize {
                            if peer == self.rank as usize {
                                continue;
                            }
                            for shard in 0..p.shards as usize {
                                let actual = u64::from(lc[peer * p.shards as usize + shard]);
                                if if self.exact_exchange {
                                    actual > 0
                                } else {
                                    used > 0
                                } {
                                    self.remote_payload_transfers =
                                        self.remote_payload_transfers.saturating_add(1);
                                }
                                self.remote_records_sent =
                                    self.remote_records_sent.saturating_add(actual);
                                if !self.exact_exchange {
                                    self.remote_padded_records = self
                                        .remote_padded_records
                                        .saturating_add(u64::from(used).saturating_sub(actual));
                                }
                            }
                        }
                    }
                    record!(3);
                    let active = (0..p.shards as usize)
                        .filter(|&shard| {
                            (0..p.world as usize).any(|src| {
                                if src == self.rank as usize {
                                    lc[src * p.shards as usize + shard] != 0
                                } else {
                                    rc[src * p.shards as usize + shard] != 0
                                }
                            })
                        })
                        .collect::<Vec<_>>();
                    if let Some(offsets) = &self.batch_offsets {
                        let stride = p.world as usize + 1;
                        for &shard in &active {
                            let begin = shard * stride;
                            self.batch_offsets_host[begin] = 0;
                            for src in 0..p.world as usize {
                                let n = if src == self.rank as usize {
                                    lc[src * p.shards as usize + shard]
                                } else {
                                    rc[src * p.shards as usize + shard]
                                };
                                if n > used {
                                    return Err("SEGMENTED_OFFSET_COUNT_BOUND".into());
                                }
                                self.batch_offsets_host[begin + src + 1] = self.batch_offsets_host
                                    [begin + src]
                                    .checked_add(n)
                                    .ok_or("SEGMENTED_OFFSET_SIZE")?;
                            }
                        }
                        crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                            cudaMemcpyAsync(
                                offsets.ptr,
                                self.batch_offsets_host.as_ptr().cast(),
                                offsets.bytes,
                                1,
                                st,
                            )
                        })?;
                    }
                    if self.input_stats_active() {
                        let mut valid = 0u64;
                        for &shard in &active {
                            for src in 0..p.world as usize {
                                let count = if src == self.rank as usize {
                                    lc[src * p.shards as usize + shard]
                                } else {
                                    rc[src * p.shards as usize + shard]
                                };
                                if count > used {
                                    return Err("SEGMENTED_INPUT_STATS_COUNT_BOUND".into());
                                }
                                if count == 0 {
                                    if src == self.rank as usize {
                                        self.input_empty_self = self
                                            .input_empty_self
                                            .checked_add(1)
                                            .ok_or("SEGMENTED_INPUT_STATS_OVERFLOW")?;
                                    } else {
                                        self.input_empty_peer = self
                                            .input_empty_peer
                                            .checked_add(1)
                                            .ok_or("SEGMENTED_INPUT_STATS_OVERFLOW")?;
                                    }
                                }
                                valid = valid
                                    .checked_add(u64::from(count))
                                    .ok_or("SEGMENTED_INPUT_STATS_OVERFLOW")?;
                            }
                        }
                        self.input_valid = self
                            .input_valid
                            .checked_add(valid)
                            .ok_or("SEGMENTED_INPUT_STATS_OVERFLOW")?;
                    }
                    if wi < work.len() {
                        cursor = cursor.saturating_add(u64::from(batch)).min(work[wi].end);
                    }
                    rounds = rounds
                        .checked_sub(1)
                        .ok_or("SEGMENTED_ROUND_COUNT_UNDERFLOW")?;
                    while wi < work.len() && cursor >= work[wi].end {
                        wi += 1;
                        if wi < work.len() {
                            cursor = work[wi].begin;
                        }
                    }
                    // Start next generation before waiting for this chunk's owner kernels.
                    // A later resource/fatal vote discards the prefetched, unpublished slot.
                    let probe_enabled = self.overlap_bounds.map_or(false, |(low, high)| {
                        let target = self.depth.saturating_add(1);
                        low <= target && target <= high
                    }) && rounds > 0
                        && wi < work.len()
                        && !active.is_empty()
                        && self.overlap_samples < 16;
                    let mut probe = if probe_enabled {
                        Some(OverlapProbe::new(self.base.device)?)
                    } else {
                        None
                    };
                    if let Some(q) = probe.as_ref() {
                        q.start_route(self.route_stream.ptr)?;
                    }
                    if rounds > 0 {
                        self.start_route(1 - slot, &work, wi, cursor, batch)?;
                        self.prefetched_chunks += 1;
                    }
                    if let Some(q) = probe.as_ref() {
                        q.end_route(self.route_stream.ptr)?;
                    }
                    pending_owner = self.accept_parallel(
                        slot,
                        &active,
                        future,
                        used,
                        probe.as_mut(),
                        &boundary_stop,
                    )?;
                    if let Some(q) = probe.as_ref() {
                        q.report(self.rank, self.depth)?;
                        self.overlap_samples += 1;
                    }
                    record!(4);
                    slot = 1 - slot;
                }
                layer_had_work
            };
            let Some(ready) = self.prepare_layer_commit(
                future,
                &before,
                &boundary_stop,
                next_stop,
                generation_rate,
                generation_transfer_ns,
                owner_pipeline_times,
            )?
            else {
                return Ok(DistributedAdvance::Resource { fatal: 10 });
            };
            let local = ready.local;
            let global = ready.global;
            if let Some(staging) = self.generation_staging.as_mut() {
                staging.record_timing(
                    self.depth,
                    self.counts[self.rank as usize],
                    generation_rate,
                    generation_sample_parents,
                    generation_transfer_ns,
                );
            }
            record!(6);
            if tracing {
                eprintln!(
                    "SEGMENT_TIMING rank={} depth={} us={phases:?}",
                    self.rank, self.depth
                );
            }
            if let Some(timing) = packet_pipeline_timing {
                eprintln!(
                    "SEGMENT_PACKET_TIMING {}",
                    serde_json::json!({
                        "rank": self.rank,
                        "source_depth": self.depth,
                        "world": p.world,
                        "timing": timing,
                    })
                );
            }
            let sync_after_layer = self.global_sync.get();
            let layer_sync = sync_after_layer.since(self.last_layer_sync);
            self.last_layer_sync = sync_after_layer;
            if let Some((candidate_start, bytes_start, metadata_start, sends_start)) =
                transport_start
            {
                let (candidate_bytes, data_bytes, metadata_bytes, sends) = self.transport_totals();
                let mut layer = serde_json::json!({
                 "rank":self.rank,"depth":self.depth.saturating_add(1),"world":p.world,"shards":p.shards,
                 "source_parents":parents,"generated_edges":packet_candidates.unwrap_or_else(
                     || parents.saturating_mul(u64::from(self.base.generators))),
                 "source_frontier":self.counts[self.rank as usize],"accepted":local,"global_accepted":global,
                 "generation_ns_per_parent":generation_rate,
                 "generation_sample_parents":generation_sample_parents,
                 "generation_transfer_ns":generation_transfer_ns,
                 "owner_pipeline_source_ns":owner_pipeline_times[0],
                 "owner_pipeline_wall_ns":owner_pipeline_times[1],
                 "waves":stat_waves,"source_retries":self.source_retries-layer_retries_start,
                 "packet_peak_parents_per_wave":packet_peak_parents,
                 "send_by_peer_shard":sent_counts,"receive_by_peer_shard":received_counts,
                 "peak_send_bucket":peak_send,"peak_receive_bucket":peak_receive,"global_peak_queue":layer_peak_queue,
                 "queue_capacity":p.queue_capacity,"effective_batch":batch,"admitted_batch":self.admitted_batch,
                 "spill_records_including_replays":self.profile_spill-spill_start,
                 "owner_passes":self.profile_owner_passes-passes_start,"live_rows_by_bank":self.resident_bank_totals(),"future_retired_rows":self.future_retired_rows,
                 "storage_allocated_bytes":self.storage_budget-self.remaining_bytes,
                 "hash_segment_reuses":self.hash_segment_reuses,
                 "storage_peak_requested_bytes":self.storage_peak_requested,
                 "bitmap_bytes":self.bitmap.as_ref().map_or(0,|b|b.bits.bytes),
                 "reserve_bytes":self.reserve_bytes,
                 "remote_candidate_payload_bytes":candidate_bytes-candidate_start,
                 "remote_submitted_nccl_bytes":data_bytes-bytes_start,
                 "remote_submitted_nccl_metadata_bytes":metadata_bytes-metadata_start,
                 "remote_nccl_send_calls":sends-sends_start,
                 "global_sync":layer_sync
                });
                if let Some(staging) = &self.generation_staging {
                    layer["generation_transfer"] =
                        serde_json::json!(staging.layer_traffic(&p, self.rank, self.depth));
                }
                eprintln!("SEGMENT_LAYER_STATS {layer}");
            }
            if global == 0 {
                if let Some(candidates) = packet_candidates {
                    self.compact_batch_routed_candidates = self
                        .compact_batch_routed_candidates
                        .saturating_add(candidates);
                }
                self.record_committed_dense_pull(self.depth, dense_pull);
                // This detached extent holds no live states and the exhausted search
                // will never grow another shard. Leave only the committed output banks.
                if let (Some(packet), Some(observation)) = (&mut self.packet, rank_prefilter_layer)
                {
                    packet.commit_rank_prefilter(
                        self.depth,
                        observation,
                        self.compact_batch_routed_candidates,
                    );
                }
                self.release_spare_hash_segment();
                return Ok(DistributedAdvance::Complete);
            }
            if self.batch_recovery {
                let before = self.queue_batch_ceiling;
                let after = self.batch_recovery_policy.observe(
                    before,
                    self.admitted_batch,
                    layer_peak_queue,
                    p.queue_capacity,
                    // A short tile cannot reveal queue pressure at the current cap.
                    layer_had_work
                        && batch == before
                        && packet_peak_parents.map_or(true, |peak| peak == batch),
                    self.source_retries != layer_retries_start,
                );
                if after > before {
                    self.queue_batch_ceiling = after;
                    self.batch_recoveries = self.batch_recoveries.saturating_add(1);
                    if self.bounds_trace {
                        eprintln!(
                            "SEGMENT_BATCH_RECOVER rank={} depth={} from={} to={}",
                            self.rank, self.depth, before, after
                        );
                    }
                }
            }
            let source_depth = self.depth;
            let result = self.publish_layer(ready)?;
            if let Some(candidates) = packet_candidates {
                self.compact_batch_routed_candidates = self
                    .compact_batch_routed_candidates
                    .saturating_add(candidates);
            }
            self.record_committed_dense_pull(source_depth, dense_pull);
            if let (Some(packet), Some(observation)) = (&mut self.packet, rank_prefilter_layer) {
                packet.commit_rank_prefilter(
                    source_depth,
                    observation,
                    self.compact_batch_routed_candidates,
                );
            }
            Ok(result)
        })();
        if matches!(result, Ok(DistributedAdvance::Layer { .. })) {
            self.previous = work;
        } else {
            self.release_dense_pull_workspace();
            self.current = work;
        }
        result
    }
}

#[cfg(test)]
mod segment_sizing_cache_gpu_test {
    use super::*;
    #[test]
    #[ignore = "requires a CUDA GPU with at least 512 MiB free"]
    fn sizing_reclaims_idle_session_gpu_storage() {
        crate::generic_pool::activate(0).expect("activate CUDA pool");
        crate::session_cache::enable();
        let bytes = 256usize << 20;
        let ptr = crate::generic_pool::allocate(bytes)
            .expect("allocate CUDA pool storage")
            .expect("async pool unavailable");
        assert!(crate::session_cache::buffer_put(ptr, bytes));
        assert!(crate::session_cache::reusable_bytes() >= bytes as u64);
        let (mut before, mut total) = (0usize, 0usize);
        crate::generic_native::checked!(cudaMemGetInfo, unsafe {
            mgbfs_cuda::native_owner::cudaMemGetInfo(&mut before, &mut total)
        })
        .unwrap();
        let (after, _) = segment_sizing_memory_info().expect("size after reclaim");
        assert_eq!(
            crate::session_cache::reusable_bytes(),
            0,
            "idle session buffers not released before sizing"
        );
        assert!(
            after >= before.saturating_add(bytes * 3 / 4),
            "free VRAM did not recover: before={before} after={after} allocated={bytes}"
        );
    }
}
