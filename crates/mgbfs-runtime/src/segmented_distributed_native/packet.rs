//! Segmented BFS packet staging, device ownership and NCCL rendezvous.
use super::{
    cudaMemcpy, cudaMemcpyAsync, cudaMemsetAsync, cudaStreamQuery, cudaStreamSynchronize,
    mgbfs_nccl_bind_cancel, BitmapDeviceDomain, BitmapPacketBatchFn, BitmapPacketOwnerArgs,
    BitmapPacketOwnerFn, Buffer, ByteWireOwnerFn, CsrSenderFilter, GenericRouteRecord, OwnerInputs,
    Pack4PacketOwnerFn, Pack4RouteArgs, PinnedStatus, Plan, Queue, QueueSide, Range, RawBuffer,
    SegmentStrategy, SegmentedDistributedBfs, Stream,
};
use crate::permutation_bitmap::{BitmapOwnerIntervals, BitmapPartition};
use crate::segmented_packet_transport::{
    decode_runs, encode_runs, packet_wire_kernel, Frame as PacketFrame, Packet, PacketBytes,
    PacketClient, PacketEndpoint, PacketJobToken, PacketWireFn, ShardRun, PACKET_CANCELLED,
    PACKET_DEADLINE, PACKET_LINEAGE_DISK_FULL, PACKET_LINEAGE_IO, PACKET_LINEAGE_LIMIT,
    REMOTE_FAILURE, SHARD_DESCRIPTOR_BYTES,
};
use crate::segmented_strategy::sender_prefilter::{
    AutoSenderPrefilter, Choice as FilterChoice, Work as FilterWork,
};
use crate::segmented_strategy::source_timing::SourcePhase;
use crate::segmented_strategy::{generation_rate_sample, MIN_GENERATION_TIMED_PARENTS};
use mgbfs_core::Result;
use mgbfs_cuda::ffi::{
    cudaEventCreateWithFlags, cudaEventDestroy, cudaEventRecord, cudaStreamWaitEvent,
};
use std::{
    collections::{BTreeMap, VecDeque},
    ffi::c_void,
    ptr,
    time::{Duration, Instant},
};

mod csr;
mod endpoint;
mod owner_banks;
mod raw;
mod receive;
mod timing;

pub(super) fn clear_csr_resident() {
    csr::clear_resident();
}

pub(super) fn prepare_csr_resident(key: String) {
    csr::prepare_resident(key);
}

pub(super) fn admit_csr_resident(free: u64, reserve: u64) -> Result<()> {
    csr::admit_resident(free, reserve)
}
pub(crate) use raw::{RawPacketTransport, RawShardRun};
use receive::{ReceiveCarousel, ReceiveSlot};
use timing::FullTileRouteSamples;
pub(super) use timing::{PipelineTiming, PipelineWait};

const PACKET_ROUTE_STATUS_WORDS: usize = 2;
const PACKET_TIMEOUT: Duration = Duration::from_secs(120);
const GENERATION_SAMPLE_MAX: u16 = (1 << 15) - 1;
const GENERATION_BOUNDARY_MAX_STOP: u32 = 3;
const GENERATION_BOUNDARY_LINK_SHIFT: u32 = 16;
const GENERATION_BOUNDARY_LOCALITY_SHIFT: u32 = 48;
const GENERATION_ROWS_SCALE: u64 = 64;
const DENSE_LOCAL_RANK_BYTES: usize = std::mem::size_of::<u64>();
pub(super) fn generation_transfer_cap() -> u32 {
    std::env::var("MGBFS_SEGMENT_GENERATION_TRANSFER_ROWS")
        .ok()
        .and_then(|value| match value.as_str() {
            "auto" => Some(u32::MAX),
            _ => value.parse().ok(),
        })
        .unwrap_or(0)
}
/// Negotiated protocol: old/new ranks must not independently choose
/// different leases. The arena agreement binds the selected cost model.
pub(super) fn generation_serialized_mode() -> Result<u8> {
    match std::env::var("MGBFS_SEGMENT_GENERATION_SERIALIZED") {
        Err(std::env::VarError::NotPresent) => Ok(0),
        Ok(value) if value == "0" => Ok(0),
        Ok(value) if value == "1" => Ok(1),
        Ok(value) if value == "2" => Ok(2),
        _ => Err("SEGMENTED_GENERATION_SERIALIZED_INVALID".into()),
    }
}
pub(super) fn generation_cost_model()->Result<&'static str>{
    Ok(match generation_serialized_mode()?{
        0=>"route-locality-v2",
        1=>"route-locality-serialized-v3",
        _=>"route-locality-serialized-budget-v4",
    })
}
/// Override the link estimate with startup ns and ns per transferred row.
pub(super) fn generation_link_cost() -> Option<(u64, u64)> {
    let value = std::env::var("MGBFS_SEGMENT_GENERATION_LINK_NS").ok()?;
    let (startup, row) = value.split_once(',')?;
    Some((startup.parse().ok()?, row.parse().ok()?))
}

#[derive(Clone, Copy)]
struct GenerationPeer {
    rows: u32,
    lanes: u32,
}

const GENERATION_RECEIPT_SOURCE_LAYERS: u64 = 65;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
struct GenerationTransfer {
    source: usize,
    helper: usize,
    rows: u32,
}

#[derive(Clone, Copy)]
pub(super) enum GenerationParentFormat {
    StateRows,
    DenseLocalRanks,
}

impl GenerationParentFormat {
    fn row_bytes(self, plan: &Plan) -> u64 {
        match self {
            Self::StateRows => u64::from(plan.elements) * u64::from(plan.state_bytes),
            Self::DenseLocalRanks => DENSE_LOCAL_RANK_BYTES as u64,
        }
    }

    fn status_bytes(self) -> usize {
        match self {
            Self::StateRows => 0,
            Self::DenseLocalRanks => DENSE_LOCAL_RANK_BYTES,
        }
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::StateRows => "state-soa",
            Self::DenseLocalRanks => "dense-local-rank-u64",
        }
    }

    fn staging_rows(self, requested: u32, batch: u32, row_bytes: u64, headroom: u64) -> u32 {
        let row_bytes = row_bytes.max(1);
        let limit = match (self, requested) {
            (_, u32::MAX) => ((256 * 1024) / row_bytes).min(u64::from(batch)),
            // A Dense donor stages immutable ranks independently of the
            // producer tile. The helper routes that suffix in ordinary tiles.
            (Self::DenseLocalRanks, rows) => u64::from(rows),
            (Self::StateRows, rows) => u64::from(rows.min(batch)),
        };
        let available = headroom.saturating_sub(self.status_bytes() as u64) / row_bytes;
        limit.min(available) as u32
    }
}

#[derive(Clone, Copy)]
struct BorrowedRange {
    range: Range,
    rank_owner: Option<(u32, u64)>,
}

#[derive(Clone, Copy)]
struct ReceivedGeneration<'a> {
    buffer: &'a RawBuffer,
    rank_owner: Option<(u32, u64)>,
}

fn borrowed_dense_rank_owner(
    domain: u64,
    world: u32,
    owner_map: &[u32],
    source: usize,
    intervals: Option<&BitmapOwnerIntervals>,
) -> Result<(u32, u64)> {
    let logical = owner_map
        .iter()
        .position(|&physical| physical as usize == source)
        .ok_or("SEGMENT_PACKET_BORROWED_PARENT_OWNER")? as u32;
    let rows = if let Some(intervals) = intervals {
        let range = intervals.range(logical)?;
        range.end - range.start
    } else {
        BitmapPartition::new(domain, world)?.owner_len(logical)?
    };
    Ok((logical, rows))
}

/// The planner's inputs precede this layer's observations. Keep both so a
/// later sample cannot be mistaken for the reason a transfer was scheduled.
#[derive(Default, Clone, Copy, serde::Serialize)]
struct GenerationDecision {
    rate_ns_per_parent: u32,
    // First directed quote considered for this donor, including return traffic.
    first_quote: Option<(usize, u64, u64)>,
    selector_ns: u64,
    predicted_baseline_ns: Option<u64>,
    predicted_legacy_ns: Option<u64>,
    predicted_selected_ns: Option<u64>,
    refinement_ns:u64,
    matching_feedback:[u64;3],
    exact_search_calls:u64,
    exact_search_work_units:u64,
    exact_search_budget:u64,
    exact_search_optimal:bool,
}

#[derive(serde::Serialize)]
struct GenerationSample {
    source_depth: u64,
    source_parents: u64,
    decision: GenerationDecision,
    generation_ns_per_parent: u32,
    generation_sample_parents: u64,
    generation_transfer_ns: u64,
    route_q64_plus_one: u16,
}

#[derive(Default)]
struct CommittedGeneration {
    last: Option<(u64, GenerationTransfer)>,
    sent: u64,
    received: u64,
    first_received_depth: Option<u64>,
    transfers: Vec<(u64, GenerationTransfer)>,
    samples: Vec<GenerationSample>,
}

#[derive(serde::Serialize)]
pub(super) struct LayerGenerationTraffic {
    sent_parents: u64,
    received_parents: u64,
    sent_payload_bytes: u64,
    received_payload_bytes: u64,
}

#[derive(Clone, Copy)]
struct GenerationLinkObservation {
    depth: u64,
    rows: u32,
    ns: u64,
}

#[derive(Default)]
struct GenerationRouteSample {
    parents: u64,
    local: u64,
    remote: u64,
}

impl GenerationRouteSample {
    fn encode(&self, world: u32) -> u16 {
        if self.parents == 0 {
            return 0;
        }
        // With two ranks, moving a parent swaps its local and remote
        // destinations. With more ranks, only the old local rows are known to
        // add traffic. Don't credit potential savings from any other bucket.
        let added = if world == 2 {
            self.local.saturating_sub(self.remote)
        } else {
            self.local
        };
        let scaled = (u128::from(added) * u128::from(GENERATION_ROWS_SCALE))
            .div_ceil(u128::from(self.parents));
        // Zero means absent, one means a measured zero, and MAX is saturation.
        (scaled + 1).min(u128::from(GENERATION_SAMPLE_MAX)) as u16
    }
}

pub(super) struct GenerationStaging {
    buffer: Option<RawBuffer>,
    ready: Option<PacketEvent>,
    format: GenerationParentFormat,
    local: GenerationPeer,
    peers: Vec<GenerationPeer>,
    pending_transfers: Vec<GenerationTransfer>,
    decision: GenerationDecision,
    endpoint_prices: Vec<[u64; 3]>,
    links: BTreeMap<(u32, u32), GenerationLinkObservation>,
    route_samples: Vec<Option<(u64, u16)>>,
    local_route_sample: u16,
    max_pairs_per_layer: usize,
    committed: CommittedGeneration,
    owner_cutover_depth: Option<u64>,
    search_price: Option<crate::segmented_strategy::generation_serialized::SearchPrice>,
}

impl GenerationStaging {
    pub(super) fn admit(
        plan: &Plan,
        format: GenerationParentFormat,
        batch: u32,
        device: i32,
        headroom: u64,
        overlap: bool,
    ) -> Result<Self> {
        extern "C" {
            fn mgbfs_generic_hardware_info(device: i32, values: *mut u64) -> i32;
        }
        let row_bytes = format.row_bytes(plan);
        let status_bytes = format.status_bytes() as u64;
        let mut rows = format.staging_rows(generation_transfer_cap(), batch, row_bytes, headroom);
        let mut buffer = None;
        while rows != 0 {
            let bytes = u64::from(rows)
                .checked_mul(row_bytes)
                .and_then(|bytes| bytes.checked_add(status_bytes))
                .and_then(|bytes| usize::try_from(bytes).ok())
                .ok_or("SEGMENT_PACKET_BORROWED_PARENT_SIZE")?;
            buffer = RawBuffer::try_new(bytes, device)?;
            if buffer.is_some() {
                break;
            }
            rows /= 2;
        }
        let mut hardware = [0u64; 8];
        crate::generic_native::checked!(mgbfs_generic_hardware_info, unsafe {
            mgbfs_generic_hardware_info(device, hardware.as_mut_ptr())
        })?;
        // CUDA inventory reports multiprocessor count and resident threads per SM.
        let lanes = hardware[0]
            .saturating_mul(hardware[5])
            .min(u64::from(u32::MAX)) as u32;
        Ok(Self {
            ready: (overlap && buffer.is_some())
                .then(|| PacketEvent::new(device))
                .transpose()?,
            buffer,
            format,
            local: GenerationPeer { rows, lanes },
            peers: Vec::new(),
            pending_transfers: Vec::new(),
            endpoint_prices: Vec::new(),
            links: BTreeMap::new(),
            route_samples: Vec::new(),
            local_route_sample: 0,
            max_pairs_per_layer: 0,
            committed: CommittedGeneration::default(),
            decision: GenerationDecision::default(),
            owner_cutover_depth: None,
            search_price:None,
        })
    }

    pub(super) fn advertisement(&self) -> u64 {
        (u64::from(self.local.lanes) << 32) | u64::from(self.local.rows)
    }

    pub(super) fn set_peers(&mut self, words: Vec<u64>) {
        self.peers = words
            .into_iter()
            .map(|word| GenerationPeer {
                rows: word as u32,
                lanes: (word >> 32) as u32,
            })
            .collect();
        self.route_samples = vec![None; self.peers.len()];
    }

    pub(super) fn bytes(&self) -> u64 {
        self.buffer.as_ref().map_or(0, RawBuffer::device_bytes)
    }

    pub(super) fn rows(&self) -> u32 {
        self.local.rows
    }

    pub(super) fn can_transfer(&self) -> bool {
        self.peers
            .iter()
            .filter(|peer| peer.rows != 0)
            .nth(1)
            .is_some()
    }

    pub(super) fn max_pairs_per_layer(&self) -> usize {
        self.max_pairs_per_layer
    }

    pub(super) fn report(&self, plan: &Plan, out: &mut serde_json::Value) {
        let row_bytes = self.format.row_bytes(plan);
        out["generation_parent_format"] = self.format.name().into();
        out["generation_cost_model"] = generation_cost_model().unwrap_or("INVALID").into();
        if self.peers.len()>=3 && generation_serialized_mode().unwrap_or(0)==2{
            out["generation_budget_boundary_extra_words"]=3.into();
            out["generation_budget_boundary_payload_bytes_per_rank"]=24.into();
        }
        out["generation_parent_overlap"] = self.ready.is_some().into();
        out["generation_parent_row_bytes"] = row_bytes.into();
        out["generation_delegated_parents_sent"] = self.committed.sent.into();
        out["generation_delegated_parents_received"] = self.committed.received.into();
        out["generation_parent_payload_bytes_sent"] =
            self.committed.sent.saturating_mul(row_bytes).into();
        out["generation_parent_payload_bytes_received"] =
            self.committed.received.saturating_mul(row_bytes).into();
        out["generation_staging_rows"] = self.rows().into();
        out["generation_max_pairs_per_layer"] = self.max_pairs_per_layer().into();
        out["generation_staging_bytes"] = self.bytes().into();
        out["generation_transfer_depth_limit"] = GENERATION_RECEIPT_SOURCE_LAYERS.into();
        out["generation_committed_transfers"] = serde_json::json!(&self.committed.transfers);
        out["generation_samples"] = serde_json::json!(&self.committed.samples);
        if let Some(depth) = self.owner_cutover_depth {
            out["generation_last_owner_cutover_depth"] = depth.into();
        }
        if let Some(depth) = self.committed.first_received_depth {
            out["generation_first_delegated_depth"] = depth.into();
        }
    }

    pub(super) fn record_timing(
        &mut self,
        source_depth: u64,
        source_parents: u64,
        generation_ns_per_parent: u32,
        generation_sample_parents: u64,
        generation_transfer_ns: u64,
    ) {
        if source_depth < GENERATION_RECEIPT_SOURCE_LAYERS {
            self.committed.samples.push(GenerationSample {
                source_depth,
                source_parents,
                decision: self.decision,
                generation_ns_per_parent,
                generation_sample_parents,
                generation_transfer_ns,
                route_q64_plus_one: self.local_route_sample,
            });
        }
    }

    pub(super) fn layer_traffic(
        &self,
        plan: &Plan,
        rank: u32,
        depth: u64,
    ) -> LayerGenerationTraffic {
        let rank = rank as usize;
        let (sent, received) = self
            .committed
            .last
            .filter(|(completed, _)| *completed == depth)
            .map_or((0, 0), |(_, transfer)| {
                let rows = u64::from(transfer.rows);
                (
                    if transfer.source == rank { rows } else { 0 },
                    if transfer.helper == rank { rows } else { 0 },
                )
            });
        let row_bytes = self.format.row_bytes(plan);
        LayerGenerationTraffic {
            sent_parents: sent,
            received_parents: received,
            sent_payload_bytes: sent * row_bytes,
            received_payload_bytes: received * row_bytes,
        }
    }

    fn needs_link_sample(&self, transfer: GenerationTransfer, depth: u64) -> bool {
        // Reuse a measurement for an uninterrupted run at identical volume.
        self.links
            .get(&(transfer.source as u32, transfer.helper as u32))
            .map_or(true, |sample| {
                depth.checked_sub(sample.depth) != Some(1) || sample.rows != transfer.rows
            })
    }

    pub(super) fn matching_feedback(&self)->[u64;3]{self.decision.matching_feedback}

    pub(super) fn boundary_sample(&self, stop: u32, link_ns: u64) -> u64 {
        // Staged traversal uses stop codes 0 through 3. An unexpected code
        // must reach every rank before rejecting the boundary.
        let stop = stop.min(GENERATION_BOUNDARY_MAX_STOP + 1);
        let micros = link_ns
            .div_ceil(1_000)
            .min(u64::from(GENERATION_SAMPLE_MAX));
        u64::from(stop)
            | (micros << GENERATION_BOUNDARY_LINK_SHIFT)
            | (u64::from(self.local_route_sample) << GENERATION_BOUNDARY_LOCALITY_SHIFT)
    }

    pub(super) fn boundary_stop(word: u64) -> Result<u32> {
        let stop = u32::from(word as u16);
        (stop <= GENERATION_BOUNDARY_MAX_STOP)
            .then_some(stop)
            .ok_or_else(|| "SEGMENTED_GENERATION_BOUNDARY_STOP".into())
    }

    pub(super) fn record_committed_observations(
        &mut self,
        rank: u32,
        depth: u64,
        boundary: &[u64],
        stride: usize,
    ) {
        debug_assert!(matches!(stride, 2 | super::layer::OWNER_BOUNDARY_WORDS | super::layer::GENERATION_BUDGET_BOUNDARY_WORDS));
        debug_assert_eq!(boundary.len(), self.peers.len() * stride);
        self.endpoint_prices.clear();
        self.search_price=if stride==super::layer::GENERATION_BUDGET_BOUNDARY_WORDS{
            let feedback:Vec<_>=boundary.chunks_exact(stride).map(|w|[w[6],w[7],w[8]]).collect();
            crate::segmented_strategy::generation_serialized::common_price(&feedback)
        }else{None};
        if stride >= super::layer::OWNER_BOUNDARY_WORDS {
            self.endpoint_prices.extend(
                boundary
                    .chunks_exact(stride)
                    .map(|words| [words[3], words[4], words[5]]),
            );
        }
        self.route_samples.fill(None);
        for (rank, words) in boundary.chunks_exact(stride).enumerate() {
            let sample = (words[1] >> GENERATION_BOUNDARY_LOCALITY_SHIFT) as u16;
            if sample != 0 {
                self.route_samples[rank] = Some((depth, sample));
            }
        }
        if self.pending_transfers.is_empty() {
            return;
        }
        self.max_pairs_per_layer = self.max_pairs_per_layer.max(self.pending_transfers.len());
        for transfer in self.pending_transfers.drain(..) {
            let GenerationTransfer {
                source,
                helper,
                rows,
            } = transfer;
            if source == rank as usize {
                self.committed.sent = self.committed.sent.saturating_add(u64::from(rows));
                self.committed.last = Some((depth, transfer));
            } else if helper == rank as usize {
                self.committed.received = self.committed.received.saturating_add(u64::from(rows));
                self.committed.first_received_depth.get_or_insert(depth);
                self.committed.last = Some((depth, transfer));
            }
            // Pairing permits one transfer per physical rank at each source depth.
            if depth < GENERATION_RECEIPT_SOURCE_LAYERS
                && (source == rank as usize || helper == rank as usize)
            {
                self.committed.transfers.push((depth, transfer));
            }
            let micros = (boundary[source * stride + 1] >> GENERATION_BOUNDARY_LINK_SHIFT) as u16;
            if micros != 0 {
                let ns = if micros == GENERATION_SAMPLE_MAX {
                    u64::MAX
                } else {
                    u64::from(micros) * 1_000
                };
                let key = (source as u32, helper as u32);
                self.links
                    .insert(key, GenerationLinkObservation { depth, rows, ns });
            } else if let Some(sample) = self.links.get_mut(&(source as u32, helper as u32)) {
                if sample.rows == rows && depth.checked_sub(sample.depth) == Some(1) {
                    sample.depth = depth;
                }
            }
        }
    }

    pub(super) fn owner_cutover_ready(&self) -> bool {
        matches!(self.format, GenerationParentFormat::DenseLocalRanks)
            && self.pending_transfers.is_empty()
    }

    pub(super) fn owner_map_changed(&mut self, depth: u64) {
        debug_assert!(self.owner_cutover_ready());
        self.endpoint_prices.clear();
        self.links.clear();
        self.route_samples.fill(None);
        self.local_route_sample = 0;
        self.owner_cutover_depth = Some(depth);
        self.search_price=None;
    }

    fn link_cost(
        &self,
        depth: u64,
        source: usize,
        helper: usize,
        width: u64,
    ) -> Option<(u64, u64, u64)> {
        let directed = self
            .links
            .get(&(source as u32, helper as u32))
            .filter(|sample| depth.checked_sub(sample.depth) == Some(1));
        let observation = match directed {
            Some(sample) => [sample.ns, u64::from(sample.rows).checked_mul(width)?, 1],
            None => *self.endpoint_prices.get(source)?,
        };
        let cap = self.peers[helper].rows;
        crate::segmented_strategy::generation_link_quote(observation, width, cap)
    }

    fn automatic_link_cost(
        &self,
        depth: u64,
        source: usize,
        helper: usize,
        parent_bytes: u64,
        candidate_bytes: u64,
    ) -> Option<(u64, u64)> {
        let (sample_depth, sample) = self.route_samples[source]?;
        if depth.checked_sub(sample_depth) != Some(1) || sample == GENERATION_SAMPLE_MAX {
            return None;
        }
        let (startup, wire, _) = self.link_cost(depth, source, helper, parent_bytes)?;
        if sample == 1 {
            return Some((startup, wire));
        }
        let (_, _, return_wire) = self.link_cost(depth, helper, source, parent_bytes)?;
        let candidate_ns = u128::from(return_wire) * u128::from(candidate_bytes);
        let extra = candidate_ns
            .saturating_mul(u128::from(sample - 1))
            .div_ceil(u128::from(parent_bytes.max(1)) * u128::from(GENERATION_ROWS_SCALE))
            .min(u128::from(u64::MAX)) as u64;
        Some((startup, wire.saturating_add(extra)))
    }
}

struct GenerationTransferPlan {
    transfers: Vec<GenerationTransfer>,
    baseline: u128,
    estimated: u128,
    legacy_estimated: u128,
    refinement_ns:u64,
    matching_feedback:[u64;3],
    exact_search_calls:u64,
    exact_search_work_units:u64,
    exact_search_budget:u64,
    exact_search_optimal:bool,
}

fn generation_transfer_plan(
    counts: &[u64],
    measured_rates: &[u32],
    peers: &[GenerationPeer],
    link_cost: impl Fn(usize, usize) -> Option<(u64, u64)>,
) -> Vec<GenerationTransfer> {
    generation_transfer_forecast(counts, measured_rates, peers, link_cost)
        .map_or_else(Vec::new, |plan| plan.transfers)
}

fn generation_transfer_forecast(
    counts: &[u64],
    measured_rates: &[u32],
    peers: &[GenerationPeer],
    link_cost: impl Fn(usize, usize) -> Option<(u64, u64)>,
) -> Option<GenerationTransferPlan> {
    generation_transfer_forecast_mode(counts, measured_rates, peers, link_cost, true)
}

fn generation_transfer_forecast_mode(
    counts: &[u64],
    measured_rates: &[u32],
    peers: &[GenerationPeer],
    link_cost: impl Fn(usize, usize) -> Option<(u64, u64)>,
    serialized: bool,
) -> Option<GenerationTransferPlan> {
    generation_transfer_forecast_budgeted(counts,measured_rates,peers,link_cost,serialized,None)
}

fn generation_helper_rates(measured_rates: &[u32], peers: &[GenerationPeer]) -> Vec<u64> {
    let mut slowest = 0u64;
    let mut slowest_normalized = 0u64;
    for (&rate, peer) in measured_rates.iter().zip(peers) {
        let rate = u64::from(rate);
        slowest = slowest.max(rate);
        slowest_normalized = slowest_normalized.max(rate * u64::from(peer.lanes));
    }
    measured_rates
        .iter()
        .zip(peers)
        .map(|(&rate, peer)| {
            let rate = u64::from(rate);
            if rate == 0 && peer.lanes != 0 {
                // The rank has no local frontier sample yet. Use pessimistic
                // measured latency, scaled down only in capacity on smaller GPUs.
                slowest.max(slowest_normalized.div_ceil(u64::from(peer.lanes)))
            } else {
                rate
            }
        })
        .collect()
}

/// Upper bound on all legal disjoint leases' saving, even if the exact
/// serialized solver was never run or exhausted its budget. Known pair
/// prices are retained; unknown link prices are relaxed to zero, never
/// mistaken for evidence that delegation cannot help.
fn generation_transfer_saving_upper_bound(
    counts: &[u64],
    rates: &[u32],
    peers: &[GenerationPeer],
    link: impl Fn(usize, usize) -> Option<(u64, u64)>,
) -> Option<u128> {
    if counts.len() != rates.len() || counts.len() != peers.len()
        || counts.iter().zip(rates).any(|(&rows, &rate)| rows != 0 && rate == 0) {
        return None;
    }
    let times: Vec<_> = counts.iter().zip(rates)
        .map(|(&rows, &rate)| u128::from(rows) * u128::from(rate)).collect();
    let baseline = times.iter().copied().max().unwrap_or(0);
    let helper = generation_helper_rates(rates, peers);
    let best = crate::segmented_strategy::generation_bottleneck_matching(
        &times, baseline, |i, j| {
            let capacity = u64::from(peers[i].rows.min(peers[j].rows))
                .min(counts[i].saturating_sub(1));
            if capacity == 0 || helper[j] == 0 || times[j] >= times[i] { return None; }
            let (startup, row) = link(i, j).unwrap_or((0, 0));
            crate::segmented_strategy::generation_transfer_rows(
                counts[i], u64::from(rates[i]), times[j], helper[j], startup, row, capacity,
            ).map(|(time, wire, rows)| (time, wire, rows as u32))
        }).map_or(baseline, |(lower, _)| lower);
    Some(baseline - best)
}

fn generation_transfer_forecast_budgeted(
    counts:&[u64],measured_rates:&[u32],peers:&[GenerationPeer],
    link_cost:impl Fn(usize,usize)->Option<(u64,u64)>,
    serialized:bool,search_price:Option<crate::segmented_strategy::generation_serialized::SearchPrice>,
)->Option<GenerationTransferPlan>{
    if counts.len() != measured_rates.len()
        || counts.len() != peers.len()
        || counts
            .iter()
            .zip(measured_rates)
            .any(|(&rows, &rate)| rows != 0 && rate == 0)
    {
        return None;
    }
    let rank_time: Vec<_> = counts
        .iter()
        .zip(measured_rates)
        .map(|(&rows, &rate)| u128::from(rows) * u128::from(rate))
        .collect();
    let baseline = rank_time.iter().copied().max().unwrap_or(0);
    if rank_time.iter().all(|&time| time == baseline) {
        return Some(GenerationTransferPlan {
            transfers: Vec::new(),
            baseline,
            estimated: baseline,
            legacy_estimated: baseline,
            refinement_ns:0,matching_feedback:[0;3],
            exact_search_calls:0,exact_search_work_units:0,exact_search_budget:0,exact_search_optimal:false,
        });
    }
    let helper_rate = generation_helper_rates(measured_rates, peers);
    use crate::segmented_strategy::generation_serialized::{self, Lease};
    // All challengers use precisely the same already acquired quote. Cache
    // both successful and absent ordered links within this boundary decision.
    let cached = std::cell::RefCell::new(BTreeMap::<(usize, usize), Option<Lease>>::new());
    let lease = |source: usize, helper: usize| {
        if let Some(value)=cached.borrow().get(&(source,helper)).copied() { return value; }
        let cap = peers[source].rows.min(peers[helper].rows);
        let cap = u64::from(cap).min(counts[source].saturating_sub(1));
        let found = if cap == 0 || helper_rate[helper] == 0 || rank_time[helper] >= rank_time[source] {
            None
        } else {
            link_cost(source,helper).map(|(startup,wire_row)|Lease{
                donor_rows:counts[source],donor_rate:u64::from(measured_rates[source]),
                helper_time:rank_time[helper],helper_rate:helper_rate[helper],
                startup,wire_row,cap:cap as u32,
            })
        };
        cached.borrow_mut().insert((source,helper),found);
        found
    };
    let quote = |source: usize, helper: usize| {
        let e=lease(source,helper)?;
        let (time,wire,rows)=crate::segmented_strategy::generation_transfer_rows(
            e.donor_rows,e.donor_rate,e.helper_time,e.helper_rate,e.startup,e.wire_row,u64::from(e.cap))?;
        Some((time,wire,rows as u32))
    };
    let mut by_time: Vec<_> = (0..counts.len()).collect();
    by_time.sort_unstable_by_key(|&rank| (std::cmp::Reverse(rank_time[rank]), rank));
    let mut paired = vec![false; counts.len()];
    let mut transfers = Vec::new();
    let mut pair_peak = 0u128;
    let mut total_wire = 0u128;
    let mut best_time = baseline;
    let mut best_count = 0;
    for &source in &by_time {
        if paired[source] {
            continue;
        }
        if pair_peak.saturating_add(total_wire) >= best_time {
            break;
        }
        let best = (0..peers.len())
            .filter(|&helper| !paired[helper])
            .filter_map(|helper| {
                let (time, wire, rows) = quote(source, helper)?;
                Some((time, wire, helper, rows))
            })
            .min();
        let Some((time, wire, helper, rows)) = best else {
            break;
        };
        paired[source] = true;
        paired[helper] = true;
        transfers.push(GenerationTransfer {
            source,
            helper,
            rows,
        });
        pair_peak = pair_peak.max(time - wire);
        total_wire += wire;
        let untouched = by_time
            .iter()
            .find(|&&rank| !paired[rank])
            .map_or(0, |&rank| rank_time[rank]);
        // A pair already pays its own transfer. Charge the other transfers
        // as serialized on a shared link before crediting any overlap.
        let estimated = untouched.max(pair_peak.saturating_add(total_wire));
        if estimated < best_time {
            best_time = estimated;
            best_count = transfers.len();
        }
    }
    // Preserve the full greedy assignment even when its independently
    // optimized pair sizes lost after serialized traffic was charged.
    let to_pairs=|rows:&[GenerationTransfer]|rows.iter().map(|t|(t.source,t.helper,t.rows)).collect::<Vec<_>>();
    let mut seeds=Vec::new();
    if !transfers.is_empty(){seeds.push(to_pairs(&transfers));}
    transfers.truncate(best_count);
    if !transfers.is_empty() && seeds.first().map_or(true,|p|p.len()!=transfers.len()){
        seeds.push(to_pairs(&transfers));
    }
    if let Some((estimate, pairs)) =
        crate::segmented_strategy::generation_matching(&rank_time, best_time, quote)
    {
        best_time = estimate;
        seeds.push(pairs.clone());
        transfers = pairs
            .into_iter()
            .map(|(source, helper, rows)| GenerationTransfer {
                source,
                helper,
                rows,
            })
            .collect();
    }
    let legacy_estimated=best_time;
    let started=Instant::now();
    let mut matching= generation_serialized::MatchingEvidence::default();
    let mut exact_search_calls=0;
    let mut exact_search_work_units=0;
    let mut exact_search_budget=0;
    let mut exact_search_optimal=false;
    if serialized {
        if let Some((estimate,pairs))=generation_serialized::refine_measured(&rank_time,best_time,&seeds,&lease,&mut matching){
            best_time=estimate;
            transfers=pairs.into_iter().map(|(source,helper,rows)|GenerationTransfer{source,helper,rows}).collect();
        }
        if let Some(price)=search_price{
            // A prior positive net MODEL gain is merely a conservative
            // spending cap. All ranks use the same committed observations.
            // Capacity-only lower bound on every rank's remaining own work:
            // even a free helper cannot receive more than the two admitted
            // staging capacities or all but one parent. It bounds possible
            // additional gain before buying any assignment.
            let lower=(0..counts.len()).map(|i|{
                let cap=(0..counts.len()).filter(|&j|j!=i && rank_time[j]<rank_time[i])
                    .map(|j|peers[i].rows.min(peers[j].rows)).max().unwrap_or(0) as u64;
                u128::from(counts[i].saturating_sub(cap.min(counts[i].saturating_sub(1))))
                    *u128::from(measured_rates[i])
            }).max().unwrap_or(0);
            exact_search_budget=price.budget(best_time.saturating_sub(lower));
            // The first full quote scan and a matching are both required
            // to find an improvement. A one-unit budget cannot buy that.
            if exact_search_budget>=2{
                let result=generation_serialized::exact_bounded(&rank_time,best_time,to_pairs(&transfers),
                    &lease,exact_search_budget,price.donors,price.helpers,&mut matching);
                exact_search_calls=result.calls;
                exact_search_work_units=result.work_units;
                exact_search_optimal=result.optimal;
                best_time=result.estimate;
                transfers=result.pairs.into_iter().map(|(source,helper,rows)|GenerationTransfer{source,helper,rows}).collect();
            }
        }
    }
    let refinement_ns=if serialized{started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64}else{0};
    let net=legacy_estimated.saturating_sub(best_time).saturating_sub(u128::from(refinement_ns)).min(u128::from(u64::MAX)) as u64;
    Some(GenerationTransferPlan{
        transfers,baseline,estimated:best_time,legacy_estimated,refinement_ns,
        matching_feedback:matching.feedback(net),exact_search_calls,exact_search_work_units,exact_search_budget,exact_search_optimal,
    })
}

#[cfg(test)]
#[test]
fn borrowed_dense_rank_uses_the_donor_logical_owner_and_capacity() {
    let logical_to_physical = [1, 0];
    assert_eq!(
        borrowed_dense_rank_owner(9, 2, &logical_to_physical, 0, None).unwrap(),
        (1, 4)
    );
    assert_eq!(
        borrowed_dense_rank_owner(9, 2, &logical_to_physical, 1, None).unwrap(),
        (0, 5)
    );
    assert!(borrowed_dense_rank_owner(9, 2, &logical_to_physical, 2, None).is_err());
    let logical_to_physical = [2, 0, 3, 1];
    for (donor, expected) in [(1, 2), (3, 2), (0, 3), (2, 2)].into_iter().enumerate() {
        assert_eq!(
            borrowed_dense_rank_owner(9, 4, &logical_to_physical, donor, None).unwrap(),
            expected
        );
    }
}

#[cfg(test)]
#[test]
fn borrowed_dense_rank_uses_pinned_weighted_donor_range() {
    // Choose asymmetric ranges and cross the 32-bit local ID boundary.
    let split = (1 << 32) + 19;
    let domain = split + 5;
    let intervals = BitmapOwnerIntervals::from_ends(domain, vec![split, domain]).unwrap();
    for (source, rows) in [(0, split), (1, 5)] {
        let (owner, owner_rows) =
            borrowed_dense_rank_owner(domain, 2, &[0, 1], source, Some(&intervals)).unwrap();
        assert_eq!(owner, source as u32);
        assert_eq!(owner_rows, rows);
        assert_eq!(
            intervals.reconstruct(owner, owner_rows - 1).unwrap(),
            intervals.ends()[source] - 1
        );
        assert!(intervals.reconstruct(owner, owner_rows).is_err());
    }
}

#[cfg(test)]
#[test]
fn explicit_dense_generation_staging_can_span_producer_tiles() {
    let dense = GenerationParentFormat::DenseLocalRanks;
    let hash = GenerationParentFormat::StateRows;
    let batch = 8_192;
    let requested = 65_536;
    let headroom = 8 * (1 + u64::from(requested));
    let rows = dense.staging_rows(requested, batch, 8, headroom);
    assert_eq!(rows, requested);
    assert_eq!(
        dense.staging_rows(requested, batch, 8, headroom - 1),
        requested - 1
    );
    assert_eq!(dense.staging_rows(requested, batch, 8, 15), 0);
    assert_eq!(dense.staging_rows(u32::MAX, batch, 8, headroom), batch);
    assert_eq!(dense.staging_rows(u32::MAX, requested, 8, headroom), 32_768);
    assert_eq!(hash.staging_rows(requested, batch, 16, headroom), batch);

    let peers = [GenerationPeer { rows, lanes: 120 }; 2];
    let counts = [180_000, 10];
    let rates = [30, 30];
    assert_eq!(
        generation_transfer_plan(&counts, &rates, &peers, |_, _| Some((100_000, 8))),
        vec![GenerationTransfer {
            source: 0,
            helper: 1,
            rows: requested,
        }]
    );
    assert!(
        generation_transfer_plan(&counts, &rates, &peers, |_, _| Some((100_000, 30))).is_empty()
    );
}

#[cfg(test)]
#[test]
fn generation_serialized_protocol_improves_global_wire_not_pair_time() {
    let peers=[GenerationPeer{rows:99,lanes:1},GenerationPeer{rows:89,lanes:1},
               GenerationPeer{rows:99,lanes:1},GenerationPeer{rows:89,lanes:1}];
    let counts=[100,90,0,0];let rates=[10,10,10,1];
    let quote=|i,j|match(i,j){(0,2)=>Some((0,1)),(1,3)=>Some((0,5)),_=>None};
    let old=generation_transfer_forecast_mode(&counts,&rates,&peers,quote,false).unwrap();
    let new=generation_transfer_forecast_mode(&counts,&rates,&peers,quote,true).unwrap();
    assert_eq!(old.estimated,900);
    assert_eq!(new.legacy_estimated,old.estimated);
    assert_eq!(new.estimated,750);
    assert_eq!(new.transfers,vec![GenerationTransfer{source:0,helper:2,rows:50},
                                  GenerationTransfer{source:1,helper:3,rows:40}]);
}

#[cfg(test)]
#[test]
fn generation_owner_alternative_bottleneck_is_not_a_feasible_plan_saving() {
    let peers = [GenerationPeer{rows:99, lanes:1};4];
    let counts = [100,90,0,0];
    let rates = [10,10,10,1];
    let quote = |i,j| match (i,j) {
        (0,2) => Some((0,1)), (1,3) => Some((0,5)),
        _ => Some((1000,100)),
    };
    let old = generation_transfer_forecast_mode(&counts,&rates,&peers,quote,false).unwrap();
    let new = generation_transfer_forecast_mode(&counts,&rates,&peers,quote,true).unwrap();
    let bound = generation_transfer_saving_upper_bound(&counts,&rates,&peers,quote).unwrap();
    assert_eq!(old.baseline-old.estimated,100);
    assert_eq!(new.baseline-new.estimated,250);
    assert_eq!(bound,450);
    // An unknown link may be free; it cannot justify a more aggressive move.
    let absent = generation_transfer_saving_upper_bound(&counts,&rates,&peers,|i,j|
        if (i,j)==(0,3) { None } else { quote(i,j) }).unwrap();
    assert!(absent >= bound);
    // Two equally slow mandatory donors compete for one available helper.
    // Independent per-rank minima would credit an impossible reduction.
    let peers = [GenerationPeer{rows:20, lanes:1};3];
    assert_eq!(generation_transfer_saving_upper_bound(&[10,10,0],&[10,10,1],&peers,
        |_,_| Some((0,0))), Some(0));
}

#[cfg(test)]
#[test]
fn generation_owner_bottleneck_matches_independent_disjoint_enumeration() {
    fn enumerate(times:&[u128], counts:&[u64], rates:&[u32], peers:&[GenerationPeer],
        links:&[Option<(u64,u64)>], mask:u32) -> u128 {
        let n=times.len();
        let Some(i)=(0..n).find(|&i|mask&(1<<i)==0) else {return 0};
        let rest=mask|(1<<i);
        let mut best=times[i].max(enumerate(times,counts,rates,peers,links,rest));
        for j in 0..n {
            if rest&(1<<j)!=0 {continue;}
            let tail=enumerate(times,counts,rates,peers,links,rest|(1<<j));
            // Enumerate either direction and all integral row counts.
            for (d,h) in [(i,j),(j,i)] {
                let (startup,slope)=links[d*n+h].unwrap_or((0,0));
                let cap=u64::from(peers[d].rows.min(peers[h].rows)).min(counts[d].saturating_sub(1));
                for x in 1..=cap {
                    let p=(u128::from(counts[d]-x)*u128::from(rates[d]))
                        .max(times[h]+u128::from(x)*u128::from(rates[h]))
                        +u128::from(startup)+u128::from(x)*u128::from(slope);
                    best=best.min(tail.max(p));
                }
            }
        }
        best
    }
    let mut seed=173u64;
    let mut rng=||{seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1);seed>>32};
    for n in 2..=5 {
        for _ in 0..100 {
            let counts:Vec<_>=(0..n).map(|_|rng()%9).collect();
            let rates:Vec<_>=(0..n).map(|_|1+(rng()%8) as u32).collect();
            let peers:Vec<_>=(0..n).map(|_|GenerationPeer{rows:(rng()%9) as u32,lanes:1}).collect();
            let links:Vec<_>=(0..n*n).map(|_|(rng()%3!=0).then(||(rng()%8,rng()%8))).collect();
            let times:Vec<_>=counts.iter().zip(&rates).map(|(&c,&r)|u128::from(c)*u128::from(r)).collect();
            let expected=times.iter().copied().max().unwrap()-enumerate(&times,&counts,&rates,&peers,&links,0);
            assert_eq!(generation_transfer_saving_upper_bound(&counts,&rates,&peers,|i,j|links[i*n+j]),Some(expected));
        }
    }
}

#[cfg(test)]
#[test]
fn generation_budget_feedback_is_committed_and_shared(){
    use crate::segmented_strategy::generation_serialized::{MatchingEvidence,SearchPrice};
    let peer=GenerationPeer{rows:99,lanes:1};
    let mut staging=GenerationStaging{
        buffer:None,ready:None,format:GenerationParentFormat::StateRows,local:peer,
        peers:vec![peer;4],pending_transfers:Vec::new(),decision:GenerationDecision::default(),
        endpoint_prices:Vec::new(),links:BTreeMap::new(),route_samples:vec![None;4],
        local_route_sample:0,max_pairs_per_layer:0,committed:CommittedGeneration::default(),
        owner_cutover_depth:None,search_price:None,
    };
    let e=MatchingEvidence{calls:100,max_ns:1,donors:2,helpers:2};
    let f=e.feedback(1000);
    let mut boundary=vec![0;4*9];
    for rank in 0..4{boundary[rank*9+6..rank*9+9].copy_from_slice(&f);}
    staging.record_committed_observations(0,1,&boundary,9);
    let price=staging.search_price.unwrap();
    assert_eq!(price.budget(1000),100);
    let counts=[100,90,0,0];let rates=[10,10,10,1];
    let quote=|i,j|match(i,j){(0,2)=>Some((0,1)),(1,3)=>Some((0,5)),_=>None};
    let plan=generation_transfer_forecast_budgeted(&counts,&rates,&staging.peers,quote,true,Some(price)).unwrap();
    assert_eq!(plan.estimated,750);
    assert!(plan.exact_search_optimal && plan.exact_search_calls<=plan.exact_search_work_units && plan.exact_search_work_units<=plan.exact_search_budget);
    boundary[3*9+8]=0;
    staging.record_committed_observations(0,2,&boundary,9);
    assert!(staging.search_price.is_none());
    let absent=SearchPrice{ns_per_call:1000,donors:2,helpers:2,net_gain_ns:1,calls:100};
    let plan=generation_transfer_forecast_budgeted(&counts,&rates,&staging.peers,quote,true,Some(absent)).unwrap();
    assert_eq!(plan.exact_search_budget,0);
}

#[cfg(test)]
#[test]
fn generation_transfer_uses_allocated_capacity_and_conservative_idle_rate() {
    let donor = GenerationPeer {
        rows: 64,
        lanes: 120,
    };
    let fast_without_memory = GenerationPeer {
        rows: 0,
        lanes: 180,
    };
    let idle_with_memory = GenerationPeer { rows: 7, lanes: 60 };
    let peers = [donor, fast_without_memory, idle_with_memory];
    assert_eq!(
        generation_transfer_plan(&[100, 10, 0], &[40, 10, 0], &peers, |_, _| Some((5, 0))),
        [GenerationTransfer {
            source: 0,
            helper: 2,
            rows: 7
        }],
    );
    let peers = [
        donor,
        fast_without_memory,
        GenerationPeer {
            lanes: 0,
            ..idle_with_memory
        },
    ];
    assert!(
        generation_transfer_plan(&[100, 10, 0], &[40, 10, 0], &peers, |_, _| Some((5, 0)))
            .is_empty()
    );
}

#[cfg(test)]
#[test]
fn generation_transfer_relaxes_both_critical_ranks_in_one_layer() {
    let peer = GenerationPeer {
        rows: 5_000,
        lanes: 120,
    };
    let peers = [peer; 4];
    let rates = [1; 4];
    let skewed = [10_000, 10_000, 100, 100];
    let pairs = generation_transfer_plan(&skewed, &rates, &peers, |_, _| Some((100, 0)));
    let forecast =
        generation_transfer_forecast(&skewed, &rates, &peers, |_, _| Some((100, 0))).unwrap();
    assert_eq!(forecast.transfers, pairs);
    assert_eq!(forecast.baseline, 10_000);
    assert_eq!(forecast.estimated, 5_250);
    assert_eq!(
        pairs,
        [
            GenerationTransfer {
                source: 0,
                helper: 2,
                rows: 4_950
            },
            GenerationTransfer {
                source: 1,
                helper: 3,
                rows: 4_950
            },
        ]
    );
    assert!(
        generation_transfer_plan(&[5_050; 4], &rates, &peers, |_, _| Some((100, 0))).is_empty()
    );
    // Each transfer by itself is worthwhile at this price. On a shared
    // link their serialized costs erase the benefit of the paired plan.
    assert!(generation_transfer_plan(&skewed, &rates, &peers, |_, _| Some((4_000, 0))).is_empty());
}

#[cfg(test)]
#[test]
fn generation_transfer_uses_disjoint_leases_with_heterogeneous_rank_costs() {
    let peers = [GenerationPeer {
        rows: 5_000,
        lanes: 120,
    }; 4];
    let pairs =
        generation_transfer_plan(&[10_000, 5_000, 100, 100], &[1, 2, 1, 1], &peers, |_, _| {
            Some((100, 0))
        });
    assert_eq!(pairs.len(), 2);
    assert_eq!((pairs[0].source, pairs[0].helper), (0, 2));
    assert_eq!((pairs[1].source, pairs[1].helper), (1, 3));
    assert!(pairs[0].rows > pairs[1].rows);
}

#[cfg(test)]
#[test]
fn generation_transfer_calibrates_only_the_committed_ordered_pair() {
    let peer = GenerationPeer {
        rows: 64,
        lanes: 120,
    };
    let mut staging = GenerationStaging {
        buffer: None,
        ready: None,
        format: GenerationParentFormat::DenseLocalRanks,
        local: peer,
        peers: vec![peer; 3],
        pending_transfers: Vec::new(),
        endpoint_prices: Vec::new(),
        links: BTreeMap::new(),
        route_samples: vec![None; 3],
        local_route_sample: 0,
        max_pairs_per_layer: 0,
        committed: CommittedGeneration::default(),
        decision: GenerationDecision::default(),
        owner_cutover_depth: None,
            search_price:None,
    };
    let counts = [100, 0, 0];
    let rates = [10_000, 10_000, 10_000];
    let choose = |depth, staging: &GenerationStaging| {
        generation_transfer_plan(&counts, &rates, &staging.peers, |source, helper| {
            staging.automatic_link_cost(depth, source, helper, 8, 8)
        })
        .first()
        .map(|transfer| transfer.helper)
    };
    assert_eq!(choose(5, &staging), None);
    staging.record_committed_observations(1, 3, &[100, 1 << 48, 0, 0, 0, 0], 2);
    staging.record_committed_observations(1, 4, &[0; 6], 2);
    assert_eq!(staging.automatic_link_cost(5, 0, 1, 8, 8), None);
    let transfer = GenerationTransfer {
        source: 0,
        helper: 1,
        rows: 10,
    };
    assert!(staging.needs_link_sample(transfer, 5));
    staging.pending_transfers.push(transfer);
    staging.local_route_sample = 65;
    let boundary = staging.boundary_sample(3, 300_000);
    assert_eq!(GenerationStaging::boundary_stop(boundary), Ok(3));
    assert!(GenerationStaging::boundary_stop(staging.boundary_sample(u32::MAX, 0)).is_err());
    assert_eq!(staging.committed.received, 0);
    staging.record_committed_observations(
        1,
        5,
        &[
            100, boundary, 987, 654, 3000, 30, 0, 0, 321, 456, 2000, 20, 0, 0, 99, 88, 1000, 10,
        ],
        super::layer::OWNER_BOUNDARY_WORDS,
    );
    assert_eq!(staging.committed.received, 10);
    assert_eq!(staging.committed.sent, 0);
    assert_eq!(staging.committed.first_received_depth, Some(5));
    assert_eq!(staging.committed.transfers, vec![(5, transfer)]);
    assert_eq!(staging.max_pairs_per_layer(), 1);
    assert_eq!(
        staging.link_cost(6, 0, 1, 8),
        Some((300_000, 25_313, 30_000))
    );
    assert_eq!(staging.link_cost(6, 1, 0, 8), Some((23, 2, 2)));
    assert_eq!(
        staging.automatic_link_cost(6, 0, 1, 8, 8),
        Some((300_000, 25_315))
    );
    assert!(!staging.needs_link_sample(transfer, 6));
    assert!(staging.needs_link_sample(transfer, 7));
    assert_eq!(choose(6, &staging), Some(2));
    assert_eq!(choose(37, &staging), None);
    assert!(staging.owner_cutover_ready());
    staging.owner_map_changed(6);
    assert!(staging.route_samples.iter().all(Option::is_none));
    assert_eq!(staging.automatic_link_cost(7, 0, 1, 8, 8), None);
    assert_eq!(staging.owner_cutover_depth, Some(6));
}

#[cfg(test)]
#[test]
fn raw_generation_witnesses_match_both_endpoints_and_bound_report_size() {
    let transfer = GenerationTransfer {
        source: 0,
        helper: 2,
        rows: 10,
    };
    let last = GENERATION_RECEIPT_SOURCE_LAYERS - 1;
    let peer = GenerationPeer { rows: 64, lanes: 1 };
    for rank in 0..3 {
        let mut staging = GenerationStaging {
            buffer: None,
            ready: None,
            format: GenerationParentFormat::StateRows,
            local: peer,
            peers: vec![peer; 3],
            pending_transfers: vec![transfer],
            endpoint_prices: Vec::new(),
            links: BTreeMap::new(),
            route_samples: vec![None; 3],
            local_route_sample: 0,
            max_pairs_per_layer: 0,
            committed: CommittedGeneration::default(),
            decision: GenerationDecision::default(),
            owner_cutover_depth: None,
            search_price:None,
        };
        assert!(staging.committed.transfers.is_empty());
        staging.record_committed_observations(rank, last, &[0; 6], 2);
        staging.pending_transfers.push(transfer);
        staging.record_committed_observations(rank, last + 1, &[0; 6], 2);
        assert_eq!(
            staging.committed.transfers,
            if rank == 1 {
                vec![]
            } else {
                vec![(last, transfer)]
            }
        );
        assert_eq!(staging.committed.sent, if rank == 0 { 20 } else { 0 });
        assert_eq!(staging.committed.received, if rank == 2 { 20 } else { 0 });
        assert_eq!(
            staging.committed.first_received_depth,
            (rank == 2).then_some(last)
        );
    }
}

#[cfg(test)]
#[test]
fn automatic_generation_transfer_prices_new_remote_candidates() {
    let peer = GenerationPeer {
        rows: 8_000,
        lanes: 120,
    };
    let mut staging = GenerationStaging {
        buffer: None,
        ready: None,
        format: GenerationParentFormat::StateRows,
        local: peer,
        peers: vec![peer; 2],
        pending_transfers: Vec::new(),
        endpoint_prices: Vec::new(),
        links: BTreeMap::new(),
        route_samples: vec![None; 2],
        local_route_sample: 0,
        max_pairs_per_layer: 0,
        committed: CommittedGeneration::default(),
        decision: GenerationDecision::default(),
        owner_cutover_depth: None,
            search_price:None,
    };
    let choose = |depth, staging: &GenerationStaging| {
        generation_transfer_plan(
            &[20_000, 3_000],
            &[250; 2],
            &staging.peers,
            |source, helper| staging.automatic_link_cost(depth, source, helper, 40, 48),
        )
    };
    assert!(choose(1, &staging).is_empty());
    let traffic = GenerationRouteSample {
        parents: 100,
        local: 760,
        remote: 140,
    };
    staging.record_committed_observations(
        0,
        1,
        &[
            0,
            u64::from(traffic.encode(2)) << 48,
            0,
            100_000,
            100_000,
            100,
            0,
            0,
            0,
            100_000,
            100_000,
            100,
        ],
        super::layer::OWNER_BOUNDARY_WORDS,
    );
    assert_eq!(
        staging.automatic_link_cost(2, 0, 1, 40, 48),
        Some((1_000, 338))
    );
    assert!(choose(2, &staging).is_empty());
    staging.links.insert(
        (1, 0),
        GenerationLinkObservation {
            depth: 1,
            rows: 3_000,
            ns: 700_000,
        },
    );
    assert_eq!(
        staging.automatic_link_cost(2, 0, 1, 40, 48),
        Some((1_000, 1_782))
    );

    let traffic = GenerationRouteSample {
        local: 140,
        remote: 760,
        ..traffic
    };
    staging.record_committed_observations(
        0,
        2,
        &[
            0,
            u64::from(traffic.encode(2)) << 48,
            0,
            100_000,
            100_000,
            100,
            0,
            0,
            0,
            100_000,
            100_000,
            100,
        ],
        super::layer::OWNER_BOUNDARY_WORDS,
    );
    assert_eq!(
        staging.automatic_link_cost(3, 0, 1, 40, 48),
        Some((1_000, 40))
    );
    assert!(!choose(3, &staging).is_empty());
    assert_eq!(staging.automatic_link_cost(3, 1, 0, 40, 48), None);
    assert!(choose(5, &staging).is_empty());
    assert!(traffic.encode(3) > traffic.encode(2));
}

pub(super) const PACKET_ROUTE_STATUS_BYTES: usize =
    PACKET_ROUTE_STATUS_WORDS * std::mem::size_of::<u32>();

#[derive(Clone, Copy)]
pub(super) struct PacketOwnerShard {
    pub(super) shard: usize,
    pub(super) queue: QueueSide,
    pub(super) rows: u32,
    pub(super) byte_wire: bool,
}

struct RouteSpan {
    queue: u32,
    rows: u32,
    tile_begin: u32,
}

fn peer_removed_total(rows:&[u32],world:u32,source:u32,legacy_total:u32)->Result<u32>{
    if rows.len()!=world as usize || rows.get(source as usize)!=Some(&0) || legacy_total!=0 {
        return Err("SEGMENT_PACKET_PEER_REMOVAL_METADATA".into());
    }
    rows.iter().try_fold(0u32,|sum,&n|sum.checked_add(n))
        .ok_or_else(||"SEGMENT_PACKET_PEER_REMOVAL_OVERFLOW".into())
}
fn validate_peer_removal_support(rows:&[u32],shards:u32,spans:&[RouteSpan])->Result<()>{
    // Every removed identity has a retained representative at the same
    // physical owner. Counts inconsistent with that support are not usable.
    let mut i=0;
    for (peer,&removed) in rows.iter().enumerate(){
        while i<spans.len() && spans[i].queue/shards < peer as u32 {i+=1;}
        if removed!=0 && (i==spans.len() || spans[i].queue/shards!=peer as u32){
            return Err("SEGMENT_PACKET_PEER_REMOVAL_SUPPORT".into());
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn sender_prefilter_peer_metadata_must_match_actual_physical_support() {
    let rows=[0,7,0,3];
    let spans=[RouteSpan{queue:2,rows:1,tile_begin:0},RouteSpan{queue:7,rows:2,tile_begin:1}];
    assert_eq!(peer_removed_total(&rows,4,0,0).unwrap(),10);
    assert!(validate_peer_removal_support(&rows,2,&spans).is_ok());
    assert!(peer_removed_total(&rows,4,1,0).is_err());
    assert!(peer_removed_total(&rows,4,0,10).is_err());
    assert!(peer_removed_total(&rows[..3],4,0,0).is_err());
    assert!(peer_removed_total(&[0,u32::MAX,1,0],4,0,0).is_err());
    assert!(validate_peer_removal_support(&[0,7,1,3],2,&spans).is_err());
}

fn read_route_counts(counts: &[u32], upper: u32, spans: &mut Vec<RouteSpan>) -> Result<(u32, u32)> {
    let (mut produced, mut maximum) = (0u32, 0);
    for (queue, &rows) in counts.iter().enumerate() {
        if rows == 0 {
            continue;
        }
        if rows > upper {
            return Err("SEGMENTED_ROUTE_COUNT_BOUND".into());
        }
        spans.push(RouteSpan {
            queue: queue as u32,
            rows,
            tile_begin: produced,
        });
        produced = produced
            .checked_add(rows)
            .ok_or("SEGMENT_PACKET_PRODUCER_SIZE")?;
        maximum = maximum.max(rows);
    }
    Ok((produced, maximum))
}

// Every span is nonempty and individually fits the queue. This always uses
// at least the first span of a nonempty peer and stops before its credit exceeds
// the configured window.
fn packet_window(
    spans: &[RouteSpan],
    shards: u32,
    capacity: u32,
    runs: &mut Vec<ShardRun>,
) -> (usize, u32) {
    runs.clear();
    let mut total = 0;
    for span in spans {
        if span.rows > capacity - total {
            break;
        }
        runs.push(ShardRun {
            shard: span.queue % shards,
            rows: span.rows,
        });
        total += span.rows;
    }
    (runs.len(), total)
}

type Pack4PacketRouteFn =
    unsafe extern "C" fn(Pack4RouteArgs, *mut c_void, usize, u32, *mut c_void) -> i32;
pub(crate) type CompactRouteFn = unsafe extern "C" fn(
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
) -> i32;
type PacketBinaryFn = unsafe extern "C" fn(
    *const c_void,
    u32,
    u32,
    u32,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    u32,
    *mut c_void,
) -> i32;
type PacketRangeFn = unsafe extern "C" fn(
    *const c_void,
    u32,
    u32,
    u32,
    i64,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    u32,
    *mut c_void,
) -> i32;
type PacketRankFn = unsafe extern "C" fn(
    u64,
    u32,
    u32,
    u32,
    u32,
    *mut c_void,
    *mut c_void,
    u32,
    *mut c_void,
) -> i32;

#[repr(C)]
struct DenseAdjacentRankArgs {
    parent_locals: *const u64,
    owner_map: *const u32,
    domain: u64,
    owner_rows: u64,
    parents: u32,
    degree: u32,
    world: u32,
    owner: u32,
    shards: u32,
    queue_capacity: u32,
    rank_layout: u32,
    counts: *mut u32,
    error: *mut u32,
    output: *mut GenericRouteRecord,
}
const _: [(); 88] = [(); std::mem::size_of::<DenseAdjacentRankArgs>()];

#[repr(C)]
struct DenseProductRankArgs {
    base: DenseAdjacentRankArgs,
    program: *const u64,
    generators: u32,
}
const _: [(); 104] = [(); std::mem::size_of::<DenseProductRankArgs>()];

type DenseProductRouteFn =
    unsafe extern "C" fn(*const DenseProductRankArgs, *mut c_void, usize, u32, *mut c_void) -> i32;

type DenseWeightedProductRouteFn = unsafe extern "C" fn(
    *const DenseProductRankArgs,
    *const u64,
    *mut c_void,
    usize,
    u32,
    *mut c_void,
) -> i32;
type WeightedBitmapOwnerFn =
    unsafe extern "C" fn(*const BitmapPacketOwnerArgs, u32, u64, *mut c_void) -> i32;

#[derive(Clone, Copy)]
enum DenseProductRoute {
    Standard(DenseProductRouteFn),
    Weighted(DenseWeightedProductRouteFn),
}

type DenseAdjacentRouteFn =
    unsafe extern "C" fn(*const DenseAdjacentRankArgs, *mut c_void, usize, u32, *mut c_void) -> i32;
type DenseWeightedAdjacentRouteFn = unsafe extern "C" fn(
    *const DenseAdjacentRankArgs,
    *const u64,
    *mut c_void,
    usize,
    u32,
    *mut c_void,
) -> i32;
type DenseWeightedOrdinalRouteFn = unsafe extern "C" fn(
    *const DenseAdjacentRankArgs,
    *const u32,
    u32,
    *const u64,
    *mut c_void,
    usize,
    u32,
    *mut c_void,
) -> i32;
type DenseWeightedRotationRouteFn = unsafe extern "C" fn(
    *const DenseAdjacentRankArgs,
    *const u32,
    u32,
    u32,
    *const u64,
    *mut c_void,
    usize,
    u32,
    *mut c_void,
) -> i32;
type DenseWeightedRotationMultisetRouteFn = unsafe extern "C" fn(
    *const DenseAdjacentRankArgs,
    *const u32,
    u32,
    *const u32,
    u32,
    *const u64,
    *mut c_void,
    usize,
    u32,
    *mut c_void,
) -> i32;

#[derive(Clone, Copy)]
enum DenseRotationRoute {
    Distinct(DenseWeightedRotationRouteFn),
    Multiset(DenseWeightedRotationMultisetRouteFn),
}

#[derive(Clone, Copy)]
enum DenseAdjacentRoute {
    Standard(DenseAdjacentRouteFn),
    Weighted(DenseWeightedAdjacentRouteFn),
}

#[derive(Clone, Copy)]
#[repr(u32)]
enum DenseRankAction {
    Adjacent = 0,
    RelativeAdjacent = 1,
    Binary = 2,
    Mixed = 3,
    Ordinal = 4,
    Rotation = 5,
    RotationMultiset = 6,
    Csr = 7,
}

#[repr(C)]
struct DenseRankPrefilterArgs {
    route: DenseProductRankArgs,
    action: DenseRankAction,
    source: u32,
    removed: *mut u32,
}
const _: [(); 120] = [(); std::mem::size_of::<DenseRankPrefilterArgs>()];

type DenseRankPrefilterFn = unsafe extern "C" fn(
    *const DenseRankPrefilterArgs,
    *mut c_void,
    usize,
    u32,
    *mut c_void,
) -> i32;
#[repr(C)]
struct DenseRankPrefilterArgsV2 {
    base: DenseRankPrefilterArgs,
    removed_by_peer: *mut u32,
}
const _: [(); 128] = [(); std::mem::size_of::<DenseRankPrefilterArgsV2>()];
type DenseRankPrefilterFnV2 = unsafe extern "C" fn(
    *const DenseRankPrefilterArgsV2, *mut c_void, usize, u32, *mut c_void,
) -> i32;
type PrefilterScratchFn = unsafe extern "C" fn(u32, u32, *mut usize) -> i32;

#[derive(Clone, Copy)]
struct DenseRankPrefilter {
    route: DenseRankPrefilterFn,
    peer_route: Option<DenseRankPrefilterFnV2>,
    scratch: PrefilterScratchFn,
    action: DenseRankAction,
    adaptive: bool,
    link_override_ns_per_kib: Option<u64>,
}

#[derive(Clone, Copy)]
pub(super) enum PacketCodec {
    Binary(u32, PacketBinaryFn),
    Range16(i64, PacketRangeFn),
    Pack4(PacketBinaryFn),
    RankLocal {
        domain: u64,
        world: u32,
        owner: u32,
        id_bytes: u32,
        codec: PacketRankFn,
    },
    RankGlobal {
        domain: u64,
        world: u32,
        owner: u32,
        codec: PacketRankFn,
    },
}

impl PacketCodec {
    unsafe fn transform(
        self,
        header: *const c_void,
        runs: u32,
        rows: u32,
        elements: u32,
        states: *mut c_void,
        records: *mut c_void,
        packet: *mut c_void,
        decode: u32,
        stream: *mut c_void,
    ) -> i32 {
        match self {
            Self::Binary(_, codec) | Self::Pack4(codec) => unsafe {
                codec(
                    header, runs, rows, elements, states, records, packet, decode, stream,
                )
            },
            Self::Range16(base, codec) => unsafe {
                codec(
                    header, runs, rows, elements, base, states, records, packet, decode, stream,
                )
            },
            Self::RankLocal {
                domain,
                world,
                owner,
                id_bytes,
                codec,
            } => unsafe {
                codec(
                    domain, world, owner, id_bytes, rows, records, packet, decode, stream,
                )
            },
            Self::RankGlobal {
                domain,
                world,
                owner,
                codec,
            } => unsafe {
                codec(
                    domain, world, owner, 8, rows, records, packet, decode, stream,
                )
            },
        }
    }
}

#[derive(Clone, Copy)]
struct WideSenderFilter {
    route: CompactRouteFn,
    scratch: PrefilterScratchFn,
    adaptive: bool,
}

#[derive(Clone, Copy)]
pub(super) struct PacketConfig {
    pub(super) endpoint: Option<PacketEndpoint>,
    wire: Option<PacketWireFn>,
    pub(super) bitmap_owner: Option<BitmapPacketOwnerFn>,
    pub(super) weighted_bitmap_owner: Option<WeightedBitmapOwnerFn>,
    pub(super) bitmap_batch: Option<BitmapPacketBatchFn>,
    pub(super) pack4_owner: Option<Pack4PacketOwnerFn>,
    pub(super) pack4_wire_owner: Option<Pack4PacketOwnerFn>,
    pub(super) byte_wire_owner: Option<(u32, ByteWireOwnerFn)>,
    compact_route: Option<CompactRouteFn>,
    pack4_route: Option<Pack4PacketRouteFn>,
    adjacent_rank_route: Option<DenseAdjacentRoute>,
    ordinal_rank_route: Option<DenseWeightedOrdinalRouteFn>,
    rotation_rank_route: Option<DenseRotationRoute>,
    product_rank_route: Option<DenseProductRoute>,
    csr_rank_route: Option<csr::PreexpandedRankRoute>,
    csr_headerless: bool,
    mixed_rank_action: bool,
    rank_action: Option<DenseRankAction>,
    rank_prefilter: Option<DenseRankPrefilter>,
    wide_sender_filter: Option<WideSenderFilter>,
    wide_sender_checkpoints: bool,
    pub(super) codec: Option<PacketCodec>,
}

pub(crate) fn compact_route_kernel() -> Result<CompactRouteFn> {
    let symbol = unsafe {
        libc::dlsym(
            libc::RTLD_DEFAULT,
            b"mgbfs_segmented_compact_route_v1\0".as_ptr().cast(),
        )
    };
    if symbol.is_null() {
        return Err("SEGMENT_PACKET_COMPACT_ROUTE_ABI_UNAVAILABLE".into());
    }
    Ok(unsafe { std::mem::transmute::<*mut c_void, CompactRouteFn>(symbol) })
}

pub(super) fn wide_sender_filter_kernels() -> Result<(CompactRouteFn, PrefilterScratchFn)> {
    let (route, scratch) = unsafe {
        (
            libc::dlsym(
                libc::RTLD_DEFAULT,
                b"mgbfs_segmented_compact_wide_sender_filter_v1\0"
                    .as_ptr()
                    .cast(),
            ),
            libc::dlsym(
                libc::RTLD_DEFAULT,
                b"mgbfs_segmented_compact_wide_sender_filter_scratch_v1\0"
                    .as_ptr()
                    .cast(),
            ),
        )
    };
    if route.is_null() || scratch.is_null() {
        return Err("SEGMENT_WIDE_SENDER_FILTER_ABI_UNAVAILABLE".into());
    }
    Ok(unsafe {
        (
            std::mem::transmute::<*mut c_void, CompactRouteFn>(route),
            std::mem::transmute::<*mut c_void, PrefilterScratchFn>(scratch),
        )
    })
}

impl PacketConfig {
    fn raw(endpoint: PacketEndpoint) -> Result<Self> {
        Ok(Self {
            endpoint: Some(endpoint),
            wire: Some(packet_wire_kernel()?),
            ..Self::local_rank()
        })
    }

    pub(super) fn local_rank() -> Self {
        Self {
            endpoint: None,
            wire: None,
            bitmap_owner: None,
            weighted_bitmap_owner: None,
            bitmap_batch: None,
            pack4_owner: None,
            pack4_wire_owner: None,
            byte_wire_owner: None,
            compact_route: None,
            pack4_route: None,
            adjacent_rank_route: None,
            ordinal_rank_route: None,
            rotation_rank_route: None,
            product_rank_route: None,
            csr_rank_route: None,
            csr_headerless: false,
            mixed_rank_action: false,
            rank_action: None,
            rank_prefilter: None,
            wide_sender_filter: None,
            wide_sender_checkpoints: false,
            codec: None,
        }
    }

    pub(super) fn is_local_rank(self) -> bool {
        self.endpoint.is_none()
    }

    pub(super) fn direct_rank_action(self) -> Option<&'static str> {
        self.rank_action.map(|action| match action {
            DenseRankAction::Adjacent => "adjacent",
            DenseRankAction::RelativeAdjacent => "relative-adjacent",
            DenseRankAction::Binary => "product",
            DenseRankAction::Mixed => "mixed",
            DenseRankAction::Ordinal => "ordinal",
            DenseRankAction::Rotation | DenseRankAction::RotationMultiset => "rotation",
            DenseRankAction::Csr => "csr",
        })
    }

    pub(super) fn enable_adjacent_ranks(
        self,
        domain: u64,
        world: u32,
        owner: u32,
        relative: bool,
    ) -> Option<Self> {
        let action = if relative {
            DenseRankAction::RelativeAdjacent
        } else {
            DenseRankAction::Adjacent
        };
        self.enable_rank_wire(domain, world, owner, action)
    }

    pub(super) fn enable_product_ranks(
        self,
        domain: u64,
        world: u32,
        owner: u32,
        mixed: bool,
    ) -> Option<Self> {
        let action = if mixed {
            DenseRankAction::Mixed
        } else {
            DenseRankAction::Binary
        };
        self.enable_rank_wire(domain, world, owner, action)
    }

    pub(super) fn enable_weighted_product_ranks(
        self,
        domain: u64,
        world: u32,
        owner: u32,
    ) -> Option<Self> {
        self.enable_weighted_rank_wire(domain, world, owner, DenseRankAction::Mixed)
    }

    pub(super) fn enable_weighted_adjacent_ranks(
        self,
        domain: u64,
        world: u32,
        owner: u32,
    ) -> Option<Self> {
        self.enable_weighted_rank_wire(domain, world, owner, DenseRankAction::Adjacent)
    }

    pub(super) fn enable_weighted_ordinal_ranks(
        self,
        domain: u64,
        world: u32,
        owner: u32,
    ) -> Option<Self> {
        self.enable_weighted_rank_wire(domain, world, owner, DenseRankAction::Ordinal)
    }

    pub(super) fn enable_weighted_rotation_ranks(
        self,
        domain: u64,
        world: u32,
        owner: u32,
        multiset: bool,
    ) -> Option<Self> {
        let action = if multiset {
            DenseRankAction::RotationMultiset
        } else {
            DenseRankAction::Rotation
        };
        self.enable_weighted_rank_wire(domain, world, owner, action)
    }

    pub(super) fn enable_csr_ranks(self, domain: u64, world: u32, owner: u32) -> Option<Self> {
        if domain == 0
            || !(2..=128).contains(&world)
            || owner >= world
            || self.rank_action.is_some()
        {
            return None;
        }
        self.enable_weighted_rank_wire(domain, world, owner, DenseRankAction::Csr)
    }

    pub(super) fn configure_csr_rank_wire(mut self, plan: &Plan) -> Result<Self> {
        match std::env::var("MGBFS_SEGMENT_CSR_HEADERLESS").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("0") => return Ok(self),
            Ok("1") => (),
            _ => return Err("CSR_HEADERLESS_OPTION".into()),
        }
        if self.is_local_rank()
            || self.csr_rank_route.is_none()
            || self.weighted_bitmap_owner.is_none()
            || self.pack4_wire_owner.is_some()
            || self.byte_wire_owner.is_some()
            || !matches!(self.codec, Some(PacketCodec::RankGlobal { world, .. }) if world == plan.world)
            || plan.shards != 1
            || plan.elements != 1
            || plan.state_bytes != 8
            || plan.parent_transport
            || plan.compact_packet_slots != 3
            || plan.compact_receive_slots != 3
        {
            return Err("CSR_HEADERLESS_REQUIRES_RANKED_TX3_RX3".into());
        }
        self.csr_headerless = true;
        Ok(self)
    }

    pub(super) fn csr_rank_wire(self) -> Option<&'static str> {
        self.csr_headerless.then_some("global-u64-control-v1")
    }

    pub(super) fn enable_local_csr_ranks(mut self) -> Option<Self> {
        if !self.is_local_rank() || self.rank_action.is_some() {
            return None;
        }
        let get =
            |name: &'static [u8]| unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr().cast()) };
        let route = get(csr::LOCAL_PREEXPANDED_ROUTE_SYMBOL);
        let bitmap_owner = get(b"mgbfs_bitmap_accept_packet_v1\0");
        if route.is_null() || bitmap_owner.is_null() {
            return None;
        }
        self.csr_rank_route = Some(unsafe { csr::PreexpandedRankRoute::from_symbol(route) });
        self.bitmap_owner =
            Some(unsafe { std::mem::transmute::<*mut c_void, BitmapPacketOwnerFn>(bitmap_owner) });
        self.rank_action = Some(DenseRankAction::Csr);
        Some(self)
    }

    fn enable_weighted_rank_wire(
        mut self,
        domain: u64,
        world: u32,
        owner: u32,
        action: DenseRankAction,
    ) -> Option<Self> {
        let get =
            |name: &'static [u8]| unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr().cast()) };
        let route = match action {
            DenseRankAction::Mixed => get(b"mgbfs_segmented_compact_mixed_weighted_rank_v1\0"),
            DenseRankAction::Adjacent => {
                get(b"mgbfs_segmented_compact_adjacent_weighted_rank_v1\0")
            }
            DenseRankAction::Ordinal => get(b"mgbfs_segmented_compact_ordinal_weighted_rank_v1\0"),
            DenseRankAction::Rotation => {
                get(b"mgbfs_segmented_compact_rotation_weighted_rank_v1\0")
            }
            DenseRankAction::RotationMultiset => {
                get(b"mgbfs_segmented_compact_rotation_multiset_rank_route_v1\0")
            }
            DenseRankAction::Csr => get(csr::PREEXPANDED_ROUTE_SYMBOL),
            _ => return None,
        };
        let codec = get(b"mgbfs_segmented_dense_global_rank_packet_v1\0");
        let bitmap_owner = get(b"mgbfs_bitmap_accept_weighted_packet_v1\0");
        if self.is_local_rank() || [route, codec, bitmap_owner].iter().any(|p| p.is_null()) {
            return None;
        }
        match action {
            DenseRankAction::Mixed => {
                self.product_rank_route = Some(DenseProductRoute::Weighted(unsafe {
                    std::mem::transmute::<*mut c_void, DenseWeightedProductRouteFn>(route)
                }));
            }
            DenseRankAction::Adjacent => {
                self.adjacent_rank_route = Some(DenseAdjacentRoute::Weighted(unsafe {
                    std::mem::transmute::<*mut c_void, DenseWeightedAdjacentRouteFn>(route)
                }));
            }
            DenseRankAction::Ordinal => {
                self.ordinal_rank_route = Some(unsafe {
                    std::mem::transmute::<*mut c_void, DenseWeightedOrdinalRouteFn>(route)
                });
            }
            DenseRankAction::Rotation => {
                self.rotation_rank_route = Some(DenseRotationRoute::Distinct(unsafe {
                    std::mem::transmute::<*mut c_void, DenseWeightedRotationRouteFn>(route)
                }));
            }
            DenseRankAction::RotationMultiset => {
                self.rotation_rank_route = Some(DenseRotationRoute::Multiset(unsafe {
                    std::mem::transmute::<*mut c_void, DenseWeightedRotationMultisetRouteFn>(route)
                }));
            }
            DenseRankAction::Csr => {
                self.csr_rank_route =
                    Some(unsafe { csr::PreexpandedRankRoute::from_symbol(route) });
            }
            _ => return None,
        }
        self.codec = Some(PacketCodec::RankGlobal {
            domain,
            world,
            owner,
            codec: unsafe { std::mem::transmute::<*mut c_void, PacketRankFn>(codec) },
        });
        self.weighted_bitmap_owner = Some(unsafe {
            std::mem::transmute::<*mut c_void, WeightedBitmapOwnerFn>(bitmap_owner)
        });
        self.mixed_rank_action = matches!(action, DenseRankAction::Mixed);
        self.rank_action = Some(action);
        self.pack4_wire_owner = None;
        Some(self)
    }

    fn enable_rank_wire(
        mut self,
        domain: u64,
        world: u32,
        owner: u32,
        action: DenseRankAction,
    ) -> Option<Self> {
        let get =
            |name: &'static [u8]| unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr().cast()) };
        let route = match action {
            DenseRankAction::Mixed => get(b"mgbfs_segmented_compact_mixed_rank_v1\0"),
            DenseRankAction::Binary => get(b"mgbfs_segmented_compact_product_rank_v1\0"),
            DenseRankAction::Adjacent => get(b"mgbfs_segmented_compact_adjacent_rank_v1\0"),
            DenseRankAction::RelativeAdjacent => {
                get(b"mgbfs_segmented_compact_relative_adjacent_rank_v1\0")
            }
            DenseRankAction::Ordinal
            | DenseRankAction::Rotation
            | DenseRankAction::RotationMultiset
            | DenseRankAction::Csr => {
                return None;
            }
        };
        let codec = get(b"mgbfs_segmented_dense_rank_packet_v1\0");
        let bitmap_owner = get(b"mgbfs_bitmap_accept_packet_v1\0");
        let select = get(b"mgbfs_dense_bitmap_select_local_v1\0");
        if [route, bitmap_owner, select]
            .iter()
            .any(|symbol| symbol.is_null())
            || (!self.is_local_rank() && codec.is_null())
        {
            return None;
        }
        if matches!(action, DenseRankAction::Binary | DenseRankAction::Mixed) {
            self.product_rank_route = Some(DenseProductRoute::Standard(unsafe {
                std::mem::transmute::<*mut c_void, DenseProductRouteFn>(route)
            }));
        } else {
            self.adjacent_rank_route = Some(DenseAdjacentRoute::Standard(unsafe {
                std::mem::transmute::<*mut c_void, DenseAdjacentRouteFn>(route)
            }));
        }
        self.mixed_rank_action = matches!(action, DenseRankAction::Mixed);
        self.rank_action = Some(action);
        self.pack4_wire_owner = None;
        self.bitmap_owner =
            Some(unsafe { std::mem::transmute::<*mut c_void, BitmapPacketOwnerFn>(bitmap_owner) });
        if !self.is_local_rank() {
            self.codec = Some(PacketCodec::RankLocal {
                domain,
                world,
                owner,
                id_bytes: if (domain - 1) / u64::from(world) <= u64::from(u32::MAX) {
                    4
                } else {
                    8
                },
                codec: unsafe { std::mem::transmute::<*mut c_void, PacketRankFn>(codec) },
            });
        }
        Some(self)
    }

    pub(super) fn configure_rank_prefilter(
        config: Option<Self>,
        route_provenance: bool,
    ) -> Result<Option<Self>> {
        if route_provenance || config.is_some_and(Self::is_local_rank) {
            return Ok(config);
        }
        let (adaptive, link_override_ns_per_kib) =
            match std::env::var("MGBFS_SEGMENT_DENSE_RANK_PREFILTER").as_deref() {
                Err(std::env::VarError::NotPresent) | Ok("0") => return Ok(config),
                Ok("1") => (false, None),
                Ok("auto") => (
                    true,
                    match std::env::var("MGBFS_SEGMENT_DENSE_RANK_PREFILTER_LINK_NS_PER_KIB") {
                        Ok(value) => Some(
                            value
                                .parse()
                                .map_err(|_| "SEGMENT_DENSE_RANK_PREFILTER_LINK_COST")?,
                        ),
                        Err(std::env::VarError::NotPresent) => None,
                        Err(_) => return Err("SEGMENT_DENSE_RANK_PREFILTER_LINK_COST".into()),
                    },
                ),
                _ => return Err("SEGMENT_DENSE_RANK_PREFILTER_OPTION".into()),
            };
        let Some(mut config) = config else {
            return Ok(None);
        };
        if let Some(action) = config
            .rank_action
            .filter(|action| !matches!(action, DenseRankAction::Csr))
        {
            let scratch_name: &[u8] = if adaptive {
                b"mgbfs_segmented_dense_prefilter_scratch_v2\0"
            } else {
                b"mgbfs_segmented_dense_prefilter_scratch_v1\0"
            };
            let (route, scratch) = unsafe {
                (
                    libc::dlsym(
                        libc::RTLD_DEFAULT,
                        b"mgbfs_segmented_compact_rank_prefilter_v1\0"
                            .as_ptr()
                            .cast(),
                    ),
                    libc::dlsym(libc::RTLD_DEFAULT, scratch_name.as_ptr().cast()),
                )
            };
            if !route.is_null() && !scratch.is_null() {
                config.rank_prefilter = Some(DenseRankPrefilter {
                    route: unsafe {
                        std::mem::transmute::<*mut c_void, DenseRankPrefilterFn>(route)
                    },
                    peer_route: if adaptive && matches!(action, DenseRankAction::Adjacent |
                        DenseRankAction::RelativeAdjacent | DenseRankAction::Binary | DenseRankAction::Mixed) {
                        let symbol = unsafe { libc::dlsym(libc::RTLD_DEFAULT,
                            b"mgbfs_segmented_compact_rank_prefilter_v2\0".as_ptr().cast()) };
                        (!symbol.is_null()).then(|| unsafe {
                            std::mem::transmute::<*mut c_void,DenseRankPrefilterFnV2>(symbol)
                        })
                    } else { None },
                    scratch: unsafe {
                        std::mem::transmute::<*mut c_void, PrefilterScratchFn>(scratch)
                    },
                    action,
                    adaptive,
                    link_override_ns_per_kib,
                });
            }
        }
        Ok(Some(config))
    }

    fn prefilter_peer_words(self, world:u32)->usize {
        if world>2 && self.rank_prefilter.is_some_and(|f|f.adaptive && f.peer_route.is_some()) {
            world as usize
        } else { 0 }
    }

    pub(super) fn rank_prefilter_enabled(self) -> bool {
        self.rank_prefilter.is_some()
    }

    pub(super) fn configure_wide_sender_filter(
        mut config: Option<Self>,
        eligible: bool,
    ) -> Result<Option<Self>> {
        let mode = match std::env::var("MGBFS_SEGMENT_WIDE_SENDER_FILTER").as_deref() {
            Err(std::env::VarError::NotPresent) => return Ok(config),
            Ok("0") => "off",
            Ok("1") => "on",
            Ok("auto") => "auto",
            _ => return Err("SEGMENT_WIDE_SENDER_FILTER_OPTION".into()),
        };
        let compatible = config.as_mut().filter(|config| {
            eligible
                && config.endpoint.is_some()
                && config.compact_route.is_some()
                && config.rank_prefilter.is_none()
        });
        if mode == "off" {
            if let Some(config) = compatible {
                config.wide_sender_checkpoints = true;
            }
            return Ok(config);
        }
        let compatible = compatible
            .ok_or("SEGMENT_WIDE_SENDER_FILTER_REQUIRES_COMPACT_I64_PERMUTATION_TRAVERSAL")?;
        let (route, scratch) = wide_sender_filter_kernels()?;
        compatible.wide_sender_filter = Some(WideSenderFilter {
            route,
            scratch,
            adaptive: mode == "auto",
        });
        compatible.wide_sender_checkpoints = mode == "auto";
        Ok(config)
    }

    pub(super) fn wide_sender_filter_enabled(self) -> bool {
        self.wide_sender_filter.is_some()
    }

    pub(super) fn wide_sender_filter_policy(self) -> &'static str {
        match self.wide_sender_filter {
            None => "off",
            Some(filter) if filter.adaptive => "auto",
            Some(_) => "on",
        }
    }

    pub(super) fn rank_prefilter_policy(self) -> (&'static str, Option<u64>) {
        match self.rank_prefilter {
            None => ("off", None),
            Some(prefilter) if prefilter.adaptive => ("auto", prefilter.link_override_ns_per_kib),
            Some(_) => ("on", None),
        }
    }

    pub(super) fn prefilter_scratch_bytes(
        self,
        children: u32,
        buckets: u32,
    ) -> Result<Option<usize>> {
        let Some(scratch) = self
            .rank_prefilter
            .map(|prefilter| prefilter.scratch)
            .or(self.wide_sender_filter.map(|filter| filter.scratch))
        else {
            return Ok(None);
        };
        let mut bytes = 0usize;
        crate::generic_native::checked!(rank_prefilter_scratch_bytes, unsafe {
            scratch(children, buckets, &mut bytes)
        })?;
        if self
            .wide_sender_filter
            .is_some_and(|filter| filter.adaptive)
        {
            // CUB's workspace depends on the sort-key range. The sentinel
            // filtered route and the unfiltered route must both fit.
            let mut plain_bytes = 0;
            crate::generic_native::checked!(mgbfs_segmented_batch_route_scratch_bytes, unsafe {
                super::mgbfs_segmented_batch_route_scratch_bytes(
                    children,
                    buckets,
                    &mut plain_bytes,
                )
            })?;
            bytes = bytes.max(plain_bytes);
        }
        Ok(Some(bytes))
    }

    pub(super) fn rank_id_bytes(self) -> Option<u32> {
        match self.codec {
            Some(PacketCodec::RankLocal { id_bytes, .. }) => Some(id_bytes),
            Some(PacketCodec::RankGlobal { .. }) => Some(8),
            _ => None,
        }
    }

    pub(super) fn supports_dense_owner_swap(self) -> bool {
        !self.is_local_rank()
            && self.weighted_bitmap_owner.is_none()
            && (self.rank_id_bytes().is_none()
                || (self.product_rank_route.is_some() && self.rank_prefilter.is_none()))
    }

    pub(super) fn load(
        world: u32,
        rank: u32,
        bitmap: bool,
        pack4: bool,
        byte_bits: Option<u32>,
        byte_wire_requested: bool,
        range_base: Option<i64>,
        pack4_wire: bool,
        job_token: Option<PacketJobToken>,
    ) -> Result<Option<Self>> {
        let Some(endpoint) = PacketEndpoint::from_env(world, rank, job_token)? else {
            return Ok(None);
        };
        let wire = packet_wire_kernel()?;
        let mut bitmap_owner = None;
        let mut bitmap_batch = None;
        let mut pack4_owner = None;
        let mut pack4_route = None;
        if pack4 {
            let owner = unsafe {
                libc::dlsym(
                    libc::RTLD_DEFAULT,
                    b"mgbfs_pack4_owner_accept_packet_v1\0".as_ptr().cast(),
                )
            };
            let route = unsafe {
                libc::dlsym(
                    libc::RTLD_DEFAULT,
                    b"mgbfs_pack4_compact_route_v1\0".as_ptr().cast(),
                )
            };
            if owner.is_null() || route.is_null() {
                return Err("SEGMENT_PACKET_PACK4_ABI_UNAVAILABLE".into());
            }
            pack4_owner =
                Some(unsafe { std::mem::transmute::<*mut c_void, Pack4PacketOwnerFn>(owner) });
            pack4_route =
                Some(unsafe { std::mem::transmute::<*mut c_void, Pack4PacketRouteFn>(route) });
        } else if bitmap {
            let atomic = unsafe {
                libc::dlsym(
                    libc::RTLD_DEFAULT,
                    b"mgbfs_bitmap_accept_packet_v1\0".as_ptr().cast(),
                )
            };
            let batch = unsafe {
                libc::dlsym(
                    libc::RTLD_DEFAULT,
                    b"mgbfs_bitmap_accept_batch_packet_v1\0".as_ptr().cast(),
                )
            };
            if atomic.is_null() || batch.is_null() {
                return Err("SEGMENT_PACKET_BITMAP_OWNER_ABI_UNAVAILABLE".into());
            }
            bitmap_owner =
                Some(unsafe { std::mem::transmute::<*mut c_void, BitmapPacketOwnerFn>(atomic) });
            bitmap_batch =
                Some(unsafe { std::mem::transmute::<*mut c_void, BitmapPacketBatchFn>(batch) });
        }
        let compact_route = Some(compact_route_kernel()?);
        let pack4_codec_mode = std::env::var("MGBFS_SEGMENT_PACKET_PACK4");
        let pack4_codec = if pack4_wire && pack4_codec_mode.as_deref() != Ok("0") {
            let symbol = unsafe {
                libc::dlsym(
                    libc::RTLD_DEFAULT,
                    b"mgbfs_segmented_packet_pack4_v1\0".as_ptr().cast(),
                )
            };
            if symbol.is_null() && pack4_codec_mode.as_deref() == Ok("1") {
                return Err("SEGMENT_PACKET_PACK4_CODEC_ABI_UNAVAILABLE".into());
            }
            (!symbol.is_null())
                .then(|| unsafe { std::mem::transmute::<*mut c_void, PacketBinaryFn>(symbol) })
        } else {
            None
        };
        let codec = if let Some(encode) = pack4_codec {
            Some(PacketCodec::Pack4(encode))
        } else if let Some(bits) = byte_bits {
            let name: &[u8] = if bits == 1 {
                b"mgbfs_segmented_packet_binary_v2\0"
            } else {
                b"mgbfs_segmented_packet_quaternary_v1\0"
            };
            let symbol = unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr().cast()) };
            if symbol.is_null() {
                return Err("SEGMENT_PACKET_BINARY_ABI_UNAVAILABLE".into());
            }
            Some(PacketCodec::Binary(bits, unsafe {
                std::mem::transmute::<*mut c_void, PacketBinaryFn>(symbol)
            }))
        } else if let Some(base) = range_base {
            let symbol = unsafe {
                libc::dlsym(
                    libc::RTLD_DEFAULT,
                    b"mgbfs_segmented_packet_range16_v1\0".as_ptr().cast(),
                )
            };
            if symbol.is_null()
                && std::env::var("MGBFS_SEGMENT_PACKET_RANGE16").as_deref() == Ok("1")
            {
                return Err("SEGMENT_PACKET_RANGE_ABI_UNAVAILABLE".into());
            }
            (!symbol.is_null()).then(|| {
                PacketCodec::Range16(base, unsafe {
                    std::mem::transmute::<*mut c_void, PacketRangeFn>(symbol)
                })
            })
        } else {
            None
        };
        let direct_mode = std::env::var("MGBFS_SEGMENT_PACKET_PACK4_DIRECT");
        let pack4_wire_owner = if pack4_codec.is_some() && direct_mode.as_deref() != Ok("0") {
            let symbol = unsafe {
                libc::dlsym(
                    libc::RTLD_DEFAULT,
                    b"mgbfs_pack4_owner_accept_wire_v1\0".as_ptr().cast(),
                )
            };
            if symbol.is_null() && direct_mode.as_deref() == Ok("1") {
                return Err("SEGMENT_PACKET_PACK4_WIRE_OWNER_ABI_UNAVAILABLE".into());
            }
            (!symbol.is_null())
                .then(|| unsafe { std::mem::transmute::<*mut c_void, Pack4PacketOwnerFn>(symbol) })
        } else {
            None
        };
        let byte_wire_owner =
            if let Some(PacketCodec::Binary(bits, _)) = codec.filter(|_| byte_wire_requested) {
                let symbol = unsafe {
                    libc::dlsym(
                        libc::RTLD_DEFAULT,
                        b"mgbfs_hash_accept_byte_packet_v1\0".as_ptr().cast(),
                    )
                };
                if symbol.is_null()
                    && std::env::var("MGBFS_SEGMENT_PACKET_BYTE_DIRECT").as_deref() == Ok("1")
                {
                    return Err("SEGMENT_PACKET_BYTE_WIRE_OWNER_ABI_UNAVAILABLE".into());
                }
                (!symbol.is_null()).then(|| {
                    (bits, unsafe {
                        std::mem::transmute::<*mut c_void, ByteWireOwnerFn>(symbol)
                    })
                })
            } else {
                None
            };
        Ok(Some(Self {
            endpoint: Some(endpoint),
            wire: Some(wire),
            bitmap_owner,
            weighted_bitmap_owner: None,
            bitmap_batch,
            pack4_owner,
            pack4_wire_owner,
            byte_wire_owner,
            compact_route,
            pack4_route,
            adjacent_rank_route: None,
            ordinal_rank_route: None,
            rotation_rank_route: None,
            product_rank_route: None,
            csr_rank_route: None,
            csr_headerless: false,
            mixed_rank_action: false,
            rank_action: None,
            rank_prefilter: None,
            wide_sender_filter: None,
            wide_sender_checkpoints: false,
            codec,
        }))
    }
}

#[derive(Default)]
struct PacketSourceScratch {
    pageable_metadata: Vec<u32>,
    spans: Vec<RouteSpan>,
    local_owner: Vec<PacketOwnerShard>,
    runs: Vec<ShardRun>,
}

struct RoutePrefetch {
    alternate_metadata: PinnedStatus,
    ready: [PacketEvent; 2],
}

pub(super) struct PacketEvent {
    ptr: *mut c_void,
    device: i32,
}

impl PacketEvent {
    pub(super) fn new(device: i32) -> Result<Self> {
        const DISABLE_TIMING: u32 = 2;
        Self::with_flags(device, DISABLE_TIMING)
    }

    fn with_flags(device: i32, flags: u32) -> Result<Self> {
        let mut ptr = ptr::null_mut();
        crate::generic_native::checked!(cudaEventCreateWithFlags, unsafe {
            cudaEventCreateWithFlags(&mut ptr, flags)
        })?;
        Ok(Self { ptr, device })
    }

    pub(super) fn record(&self, stream: &Stream) -> Result<()> {
        crate::generic_native::checked!(cudaEventRecord, unsafe {
            cudaEventRecord(self.ptr, stream.ptr)
        })
    }

    fn is_ready(&self) -> Result<bool> {
        match unsafe { mgbfs_cuda::native_owner::cudaEventQuery(self.ptr) } {
            0 => Ok(true),
            600 => Ok(false),
            status => Err(format!("SEGMENT_PACKET_EVENT_STATUS_{status}")),
        }
    }

    pub(super) fn wait_on(&self, stream: &Stream) -> Result<()> {
        crate::generic_native::checked!(cudaStreamWaitEvent, unsafe {
            cudaStreamWaitEvent(stream.ptr, self.ptr, 0)
        })
    }

    pub(super) fn synchronize(&self) -> Result<()> {
        crate::generic_native::checked!(cudaEventSynchronize, unsafe {
            mgbfs_cuda::native_owner::cudaEventSynchronize(self.ptr)
        })
    }
}

struct RouteTiming {
    begin: PacketEvent,
    end: PacketEvent,
}

impl RouteTiming {
    fn new(device: i32) -> Result<Self> {
        Ok(Self {
            begin: PacketEvent::with_flags(device, 0)?,
            end: PacketEvent::with_flags(device, 0)?,
        })
    }

    fn elapsed_ns(&self) -> Result<u64> {
        use mgbfs_cuda::ffi::cudaEventElapsedTime;

        let mut ms = 0.0;
        let status = unsafe { cudaEventElapsedTime(&mut ms, self.begin.ptr, self.end.ptr) };
        if status != 0 {
            return Err(format!("SEGMENT_PACKET_ELAPSED_TIME_{status}"));
        }
        Ok((f64::from(ms) * 1_000_000.0).round() as u64)
    }
}

impl Drop for PacketEvent {
    fn drop(&mut self) {
        unsafe {
            mgbfs_cuda::native_owner::cudaSetDevice(self.device);
            cudaEventDestroy(self.ptr);
        }
    }
}

struct TransmitSlot {
    payload: Buffer,
    header: Option<PinnedStatus>,
    packed: Option<PacketEvent>,
}

impl TransmitSlot {
    fn stage_header(
        &self,
        runs: &[ShardRun],
        scratch: &mut Vec<u8>,
        stream: &Stream,
    ) -> Result<()> {
        encode_runs(runs, scratch);
        let bytes = scratch.len();
        if let Some(pinned) = &self.header {
            // The slot owns this pinned header until its send has finished.
            unsafe { ptr::copy_nonoverlapping(scratch.as_ptr(), pinned.ptr.cast(), bytes) };
            crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                cudaMemcpyAsync(self.payload.ptr, pinned.ptr.cast(), bytes, 1, stream.ptr)
            })
        } else {
            crate::generic_native::checked!(cudaMemcpy, unsafe {
                cudaMemcpy(self.payload.ptr, scratch.as_ptr().cast(), bytes, 1)
            })
        }
    }
}

#[derive(Clone, Copy)]
struct StagedSend {
    packet: Packet,
    slot: usize,
}

#[derive(Clone, Copy)]
enum TransmitProgress {
    Ready,
    Offered(Instant),
    Submitted {
        deadline: Instant,
        successor_offer_deadline: Option<Instant>,
    },
}

enum TransmitPoll {
    Progressed,
    Waiting,
    PollHub(Option<StagedSend>),
}

struct TransmitCarousel {
    // Drop drains this stream before the slots' pinned headers or payloads
    // can be recycled. Each route slot also has a last-reader event.
    pack: Stream,
    source_read: [PacketEvent; 2],
    queue: VecDeque<StagedSend>,
    progress: TransmitProgress,
    next_slot: usize,
    peak_live: usize,
    preoffer_enabled: bool,
    successor_offers: u64,
}

pub(super) struct PacketRuntime {
    pub(super) config: PacketConfig,
    identity: [u8; 128],
    epoch: u64,
    pub(super) client: Option<PacketClient>,
    // Stream::drop drains outstanding copies before any packet buffer can
    // be returned to the session cache or freed.
    pub(super) stream: Option<Stream>,
    carousel: Option<TransmitCarousel>,
    tx: Vec<TransmitSlot>,
    receive: Option<ReceiveCarousel>,
    rx: Vec<ReceiveSlot>,
    wire_payload_bytes: usize,
    wire_record_bytes: usize,
    header: Vec<u8>,
    incoming_runs: Vec<ShardRun>,
    incoming_owner: Vec<PacketOwnerShard>,
    sent_packets: u64,
    sent_rows: u64,
    received_packets: u64,
    sent_bytes: u64,
    sent_header_bytes: u64,
    split_destination_windows: u64,
    rank_route_candidates: u64,
    product_launch: Option<endpoint::Dispatch>,
    rank_prefilter_removed: u64,
    peer_sampled_waves: u64,
    peer_sampled_removed: u64,
    wide_sender_filter_removed: u64,
    wide_sender_committed: Option<Vec<[u64; 4]>>,
    auto_prefilter: Option<AutoSenderPrefilter>,
    wire_timing: Option<timing::WireTiming>,
    source_scratch: PacketSourceScratch,
    csr: Option<csr::Producer>,
    csr_batch: Option<csr::CsrPacketBatch>,
    route_metadata: Option<PinnedStatus>,
    peer_metadata_words: usize,
    route_prefetch: Option<RoutePrefetch>,
    route_receive_progress: bool,
    pub(super) producer_rows: u32,
    pub(super) route_lookahead: bool,
}

impl PacketRuntime {
    // Only an isolated rank without any asynchronous packet carousel
    // or route lookahead may lease its ordinary producer metadata
    // scratch at a committed, fully drained layer boundary.
    pub(super) fn future_scratch_reusable(&self)->bool{
        self.config.is_local_rank() && self.carousel.is_none() && self.receive.is_none()
            && self.route_prefetch.is_none() && !self.route_lookahead
    }
    pub(super) fn install_csr(
        &mut self,
        shard: mgbfs_core::csr::CsrShard,
        queue_capacity: u32,
        device: i32,
        sender_filter: CsrSenderFilter,
    ) -> Result<()> {
        let spec = shard.spec();
        let valid_owner = if self.config.is_local_rank() {
            spec.source_begin == 0 && spec.source_end == spec.vertex_count
        } else {
            matches!(self.config.codec, Some(PacketCodec::RankGlobal { domain, .. }) if domain == spec.vertex_count)
        };
        if self.csr.is_some()
            || self.config.csr_rank_route.is_none()
            || self.config.wide_sender_filter_enabled()
            || !valid_owner
        {
            return Err("CSR_PACKET_PRODUCER_CONFIG".into());
        }
        self.csr = Some(csr::Producer::new(
            shard,
            queue_capacity,
            self.producer_rows,
            device,
            sender_filter,
            [self.carousel.is_some(), self.receive.is_some()],
        )?);
        Ok(())
    }

    pub(super) fn configure_csr_adjacency(
        &mut self,
        device: i32,
        reserve: u64,
        local_claim_supported: bool,
    ) -> Result<()> {
        let peer_route = !self.config.is_local_rank();
        let single_peer = matches!(
            self.config.codec,
            Some(PacketCodec::RankGlobal { world: 2, .. })
        );
        self.csr
            .as_mut()
            .ok_or("CSR_PACKET_PRODUCER_MISSING")?
            .configure_adjacency(
                device,
                reserve,
                peer_route,
                single_peer,
                local_claim_supported,
            )
    }

    pub(super) fn csr_resident_receipt(&self) -> Option<serde_json::Value> {
        self.csr.as_ref().map(csr::Producer::resident_receipt)
    }

    pub(super) fn record_csr_construction(&self, bytes: Option<u64>) {
        if self.csr.is_some() {
            csr::record_resident_construction(bytes);
        }
    }

    pub(super) fn retain_csr_resident(&self) {
        if let Some(csr) = &self.csr {
            csr.retain_resident();
        }
    }

    pub(super) fn new(
        config: PacketConfig,
        id: &[u8; 128],
        plan: &Plan,
        device: i32,
        generators: u32,
    ) -> Result<Self> {
        if generators == 0 || generators >= 0x7fff_ffff {
            return Err("SEGMENT_PACKET_GENERATOR_RANGE".into());
        }
        // Admission includes the bounded producer tile independently of TX/RX.
        let local_rank = config.is_local_rank();
        if local_rank != plan.dense_local_direct_rank
            || (local_rank && (plan.world != 1 || config.direct_rank_action().is_none()))
        {
            return Err("DENSE_LOCAL_DIRECT_RANK_LAYOUT".into());
        }
        let factor = if local_rank {
            1
        } else {
            crate::generic_distributed_memory::compact_producer_factor(plan.world)
        };
        let row_budget = plan.queue_capacity.saturating_mul(factor).min(0x7fff_fffe);
        let producer_batch = (row_budget / generators).max(1).min(plan.batch);
        let producer_rows = producer_batch
            .checked_mul(generators)
            .ok_or("SEGMENT_PACKET_PRODUCER_SIZE")?;
        if local_rank && producer_rows > plan.queue_capacity {
            return Err("DENSE_LOCAL_DIRECT_RANK_QUEUE_CAPACITY".into());
        }
        let metadata_words = (plan.world as usize)
            .checked_mul(plan.shards as usize)
            .and_then(|words| words.checked_add(PACKET_ROUTE_STATUS_WORDS))
            .and_then(|words| words.checked_add(config.prefilter_peer_words(plan.world)))
            .ok_or("SEGMENT_PACKET_METADATA_SIZE")?;
        let metadata_bytes = metadata_words
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or("SEGMENT_PACKET_METADATA_SIZE")?;
        let route_metadata = PinnedStatus::try_new(metadata_bytes)?;
        let route_prefetch = if plan.compact_route_lookahead && route_metadata.is_some() {
            PinnedStatus::try_new(metadata_bytes)?
                .map(|alternate_metadata| -> Result<_> {
                    Ok(RoutePrefetch {
                        alternate_metadata,
                        ready: [PacketEvent::new(device)?, PacketEvent::new(device)?],
                    })
                })
                .transpose()?
        } else {
            None
        };
        let route_receive_progress = !local_rank
            && (plan.compact_packet_slots == 3
                || (route_metadata.is_some()
                    && (plan.compact_route_lookahead
                        || std::env::var("MGBFS_SEGMENT_PACKET_ROUTE_PROGRESS").as_deref()
                            == Ok("1"))));
        let preoffer = crate::segmented_packet_transport::successor_offer_enabled(
            plan.world,
            plan.parent_transport,
            std::env::var("MGBFS_SEGMENT_PACKET_TX_PREOFFER")
                .ok()
                .as_deref(),
        );
        let mut transport = Self::new_exchange(
            config,
            id,
            plan.shards,
            plan.queue_capacity,
            plan.queue_payload_bytes(),
            if local_rank {
                [0, 0]
            } else {
                [plan.compact_packet_slots, plan.compact_receive_slots]
            },
            preoffer,
            device,
        )?;
        transport.route_metadata = route_metadata;
        transport.peer_metadata_words = config.prefilter_peer_words(plan.world);
        transport.route_prefetch = route_prefetch;
        if config.product_rank_route.is_some() {
            // One or two spans have known exterior endpoints. With any
            // interior spans use the optional stable partition dispatcher.
            let interior = u64::from(plan.world) * u64::from(plan.shards) > 2;
            transport.product_launch = endpoint::Dispatch::resolve(interior);
        }
        transport.producer_rows = producer_rows;
        transport.route_receive_progress = route_receive_progress;
        transport.route_lookahead = plan.compact_route_lookahead;
        Ok(transport)
    }

    fn new_exchange(
        config: PacketConfig,
        id: &[u8; 128],
        shards: u32,
        queue_capacity: u32,
        state_bytes: usize,
        slots: [u32; 2],
        preoffer: bool,
        device: i32,
    ) -> Result<Self> {
        let [tx_slots, rx_slots] = slots;
        let local_rank = config.is_local_rank();
        let descriptors = if local_rank {
            0
        } else {
            shards.min(queue_capacity)
        };
        let wire_payload_bytes = match config.codec {
            Some(PacketCodec::Binary(..)) => 8,
            Some(PacketCodec::Range16(..)) => state_bytes / 4,
            Some(PacketCodec::Pack4(_)) => 0,
            Some(PacketCodec::RankLocal { .. } | PacketCodec::RankGlobal { .. }) => 0,
            None if local_rank => 0,
            None => state_bytes,
        };
        let wire_record_bytes = match config.codec {
            Some(PacketCodec::Pack4(_)) => 16,
            Some(PacketCodec::RankLocal { id_bytes, .. }) => id_bytes as usize,
            Some(_) => 8,
            None if local_rank => 0,
            None => std::mem::size_of::<GenericRouteRecord>(),
        };
        let decoded_bytes = if config.codec.is_some()
            && config.pack4_wire_owner.is_none()
            && config.byte_wire_owner.is_none()
        {
            (queue_capacity as usize)
                .checked_mul(32 + state_bytes)
                .ok_or("SEGMENT_PACKET_BUFFER_SIZE")?
        } else {
            0
        };
        let packet = PacketBytes::new(
            if config.csr_headerless {
                0
            } else {
                descriptors
            },
            queue_capacity,
            wire_record_bytes,
            wire_payload_bytes,
        )?;
        let pipelined = tx_slots == 3;
        let carousel = if pipelined {
            Some(TransmitCarousel {
                pack: Stream::new(device)?,
                source_read: [PacketEvent::new(device)?, PacketEvent::new(device)?],
                queue: VecDeque::with_capacity(tx_slots as usize),
                progress: TransmitProgress::Ready,
                next_slot: 0,
                peak_live: 0,
                preoffer_enabled: rx_slots == 3 && preoffer,
                successor_offers: 0,
            })
        } else {
            None
        };
        let mut tx = Vec::with_capacity(tx_slots as usize);
        for _ in 0..tx_slots {
            tx.push(TransmitSlot {
                payload: Buffer::new(packet.total, device)?,
                header: if config.csr_headerless {
                    None
                } else {
                    PinnedStatus::try_new(packet.header)?
                },
                packed: if pipelined {
                    Some(PacketEvent::new(device)?)
                } else {
                    None
                },
            });
        }
        let receive = if rx_slots == 3 {
            Some(ReceiveCarousel::new(shards as usize, device)?)
        } else {
            None
        };
        let rx = (0..rx_slots)
            .map(|_| {
                ReceiveSlot::new(
                    packet.total,
                    packet.header,
                    decoded_bytes,
                    receive.is_some(),
                    device,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        if config.csr_headerless {
            rx.first()
                .ok_or("CSR_HEADERLESS_RX_MISSING")?
                .init_csr_row_counts(queue_capacity)?;
        }
        Ok(Self {
            config,
            identity: *id,
            epoch: 0,
            client: None,
            carousel,
            tx,
            receive,
            rx,
            wire_payload_bytes,
            wire_record_bytes,
            stream: (!local_rank).then(|| Stream::new(device)).transpose()?,
            header: Vec::with_capacity(packet.header),
            incoming_runs: Vec::with_capacity(descriptors as usize),
            incoming_owner: Vec::with_capacity(descriptors as usize),
            wire_timing: None,
            source_scratch: Default::default(),
            csr: None,
            csr_batch: None,
            sent_packets: 0,
            sent_rows: 0,
            received_packets: 0,
            sent_bytes: 0,
            sent_header_bytes: 0,
            split_destination_windows: 0,
            rank_route_candidates: 0,
            product_launch: None,
            rank_prefilter_removed: 0,
            peer_sampled_waves: 0,
            peer_sampled_removed: 0,
            wide_sender_filter_removed: 0,
            wide_sender_committed: config.wide_sender_checkpoints.then(|| vec![[0; 4]]),
            auto_prefilter: config
                .rank_prefilter
                .filter(|prefilter| prefilter.adaptive)
                .map(|prefilter| prefilter.link_override_ns_per_kib)
                .or_else(|| {
                    config
                        .wide_sender_filter
                        .filter(|filter| filter.adaptive)
                        .map(|_| None)
                })
                .map(AutoSenderPrefilter::new),
            route_metadata: None,
            peer_metadata_words: 0,
            route_prefetch: None,
            producer_rows: 0,
            route_receive_progress: false,
            route_lookahead: false,
        })
    }
    fn wire_layout(&self, descriptors: u32, rows: u32) -> Result<PacketBytes> {
        let wire_descriptors = if self.config.csr_headerless {
            if descriptors != 1 {
                return Err("CSR_HEADERLESS_DESCRIPTOR_COUNT".into());
            }
            0
        } else {
            descriptors
        };
        PacketBytes::new(
            wire_descriptors,
            rows,
            self.wire_record_bytes,
            self.wire_payload_bytes,
        )
    }

    fn stage_payload(
        &mut self,
        slot: usize,
        runs: &[ShardRun],
        total_rows: u32,
        elements: u32,
        width: usize,
        input: QueueSide,
    ) -> Result<()> {
        let pack_stream = match &self.carousel {
            Some(ring) => &ring.pack,
            None => self
                .stream
                .as_ref()
                .ok_or("SEGMENT_PACKET_EXCHANGE_STREAM")?,
        };
        let st = pack_stream.ptr;
        let transmit = &self.tx[slot];
        let layout = self.wire_layout(runs.len() as u32, total_rows)?;
        if layout.total > transmit.payload.bytes {
            return Err("SEGMENT_PACKET_BUFFER_BOUNDS".into());
        }
        let header = layout.header;
        if self.config.csr_headerless {
            if runs
                != [ShardRun {
                    shard: 0,
                    rows: total_rows,
                }]
                || total_rows == 0
            {
                return Err("CSR_HEADERLESS_SHARD_RUN".into());
            }
        } else {
            transmit.stage_header(runs, &mut self.header, pack_stream)?;
        }
        let rows = total_rows as usize;
        if let Some(codec) = self.config.codec {
            crate::generic_native::checked!(segmented_packet_encode, unsafe {
                codec.transform(
                    transmit.payload.ptr,
                    runs.len() as u32,
                    total_rows,
                    elements,
                    input.states,
                    input.records,
                    transmit.payload.at(header),
                    0,
                    st,
                )
            })?;
        } else {
            crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                cudaMemcpyAsync(
                    transmit.payload.at(header),
                    input.records,
                    rows * self.wire_record_bytes,
                    3,
                    st,
                )
            })?;
            if width != 0 {
                crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                    cudaMemcpyAsync(
                        transmit.payload.at(layout.states),
                        input.states,
                        rows * width,
                        3,
                        st,
                    )
                })?;
            }
        }
        if let Some(packed) = &transmit.packed {
            packed.record(pack_stream)?;
        }
        Ok(())
    }

    fn tx_bytes(&self) -> usize {
        self.tx.iter().map(|slot| slot.payload.bytes).sum()
    }
    pub(super) fn direct_rank_action(&self) -> Option<&'static str> {
        self.config.direct_rank_action()
    }
    pub(super) fn direct_rank_candidates(&self) -> u64 {
        self.rank_route_candidates
    }

    pub(super) fn prepare_dense_owner_swap(
        &self,
        depth: u64,
        domain: u64,
        world: u32,
        before: u32,
        after: u32,
        drain_parent_consumers: bool,
    ) -> Result<PacketConfig> {
        let mut next = self.config;
        if !next.supports_dense_owner_swap() {
            return Err("BITMAP_MIGRATION_PACKET_LAYOUT".into());
        }
        // Commit rejects live receive/owner leases and finish_packet_layer
        // retires parent sends before Seal. Verify that exact epoch and drain
        // the last device consumers before reusing an owner or staging arena.
        if drain_parent_consumers {
            if self.epoch != depth
                || self
                    .client
                    .as_ref()
                    .map_or(true, |client| client.terminal_code() != 0)
                || self
                    .carousel
                    .as_ref()
                    .is_some_and(|tx| !tx.queue.is_empty())
            {
                return Err("BITMAP_MIGRATION_PACKET_EPOCH".into());
            }
            self.drain_device_consumers()?;
        }
        if let Some(PacketCodec::RankLocal {
            domain: codec_domain,
            world: codec_world,
            owner,
            ..
        }) = next.codec.as_mut()
        {
            // A successful advance increments the source epoch only after
            // Commit. In particular no receive or local owner lease survives.
            if self.client.is_none() || self.epoch != depth {
                return Err("BITMAP_MIGRATION_PACKET_EPOCH".into());
            }
            if *codec_domain != domain
                || *codec_world != world
                || *owner != before
                || before >= world
                || after >= world
            {
                return Err("BITMAP_MIGRATION_PACKET_OWNER".into());
            }
            // Encode strips the owner residue. Decode must restore the new
            // logical owner on this physical worker, including its row bound.
            *owner = after;
        }
        Ok(next)
    }

    pub(super) fn publish_dense_owner_swap(&mut self, config: PacketConfig) {
        self.config = config;
    }
    fn exchange_stream(&self) -> Result<&Stream> {
        self.stream
            .as_ref()
            .ok_or_else(|| "SEGMENT_PACKET_EXCHANGE_STREAM".into())
    }
    fn drain_device_consumers(&self) -> Result<()> {
        let stream = self.exchange_stream()?.ptr;
        let transfer = crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
            cudaStreamSynchronize(stream)
        });
        let packing = if let Some(ring) = &self.carousel {
            crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                cudaStreamSynchronize(ring.pack.ptr)
            })
        } else {
            Ok(())
        };
        let unpacking = self.receive.as_ref().map_or(Ok(()), ReceiveCarousel::drain);
        transfer.and(packing).and(unpacking)
    }
    fn rx_bytes(&self) -> usize {
        self.rx.iter().map(|slot| slot.payload.bytes).sum()
    }
    fn decoded_bytes(&self) -> usize {
        self.rx
            .iter()
            .filter_map(|slot| slot.decoded.as_ref())
            .map(|buffer| buffer.bytes)
            .sum()
    }
    pub(super) fn window_bytes(&self) -> usize {
        self.tx_bytes() + self.rx_bytes() + self.decoded_bytes()
    }
    pub(super) fn transport_totals(&self) -> (u64, u64, u64, u64) {
        (
            self.sent_bytes - self.sent_header_bytes,
            self.sent_bytes,
            self.sent_header_bytes,
            self.sent_packets,
        )
    }
    pub(super) fn submitted_packets(&self) -> u64 {
        self.sent_packets
    }

    pub(super) fn prefilter_peer_words(&self,world:u32)->usize {
        debug_assert!(self.peer_metadata_words==0 || self.peer_metadata_words==world as usize);
        self.peer_metadata_words
    }
    fn peer_evidence(&self,choice:FilterChoice,world:u32)->bool {
        choice.filtered && choice.sampled() && self.prefilter_peer_words(world)!=0
    }
    fn source_metadata_words(&self,plan:&Plan,choice:FilterChoice)->usize {
        plan.world as usize * plan.shards as usize + PACKET_ROUTE_STATUS_WORDS
            + if self.peer_evidence(choice,plan.world) { plan.world as usize } else { 0 }
    }

    pub(super) fn diagnostics(&self, producer_queue_bytes: usize) -> serde_json::Value {
        let rank_prefilter_auto = self
            .auto_prefilter
            .as_ref()
            .filter(|_| self.config.rank_prefilter_enabled())
            .map(AutoSenderPrefilter::diagnostics);
        let wide_sender_filter_auto = self
            .auto_prefilter
            .as_ref()
            .filter(|_| self.config.wide_sender_filter_enabled())
            .map(AutoSenderPrefilter::diagnostics);
        let transport = serde_json::json!({
            "protocol": if self.receive.is_some() { "nccl_compact_credit_v2" } else { "nccl_compact_credit_v1" },
            "packet_scope": "peer",
            "submitted_packets": self.sent_packets,
            "submitted_bytes": self.sent_bytes,
            "submitted_payload_bytes": self.sent_bytes - self.sent_header_bytes,
            "submitted_descriptor_bytes": self.sent_header_bytes,
            "tx_allocated_bytes": self.tx_bytes(),
            "rx_allocated_bytes": self.rx_bytes(),
            "tx_exchange_slots": self.tx.len(),
            "rx_exchange_slots": self.rx.len(),
            "rx_peak_live_slots": self.receive.as_ref().map_or(usize::from(self.received_packets != 0), |ring| ring.peak_live),
            "rx_unpack_stream_separate": self.receive.is_some(),
            "owner_ab_peak_shards": self.receive.as_ref().map_or(0, |ring| ring.peak_double),
            "owner_ab_fill_while_consuming": self.receive.as_ref().map_or(0, |ring| ring.overlap_fills),
            "owner_ab_wire_complete_while_consuming": self.receive.as_ref().map_or(0, |ring| ring.overlap_wire),
            "tx_peak_live_slots": self.carousel.as_ref().map_or(usize::from(self.sent_packets != 0), |ring| ring.peak_live),
            "tx_pack_stream_separate": self.carousel.is_some(),
            "tx_preoffer_enabled": self.carousel.as_ref().is_some_and(|ring| ring.preoffer_enabled),
            "tx_successor_offers": self.carousel.as_ref().map_or(0, |ring| ring.successor_offers),
            "decoded_rows_allocated_bytes": self.decoded_bytes(),
        });
        let routing = serde_json::json!({
            "pack4_direct_owner": self.config.pack4_wire_owner.is_some(),
            "byte_direct_owner": self.config.byte_wire_owner.is_some(),
            "adjacent_rank_action": self.config.adjacent_rank_route.is_some(),
            "ordinal_rank_action": self.config.ordinal_rank_route.is_some(),
            "product_rank_action": self.config.product_rank_route.is_some(),
            "mixed_rank_action": self.config.mixed_rank_action,
            "rank_prefilter_enabled": self.config.rank_prefilter_enabled(),
            "rank_prefilter_policy": self.config.rank_prefilter_policy().0,
            "rank_prefilter_evidence_model": if self.peer_metadata_words!=0 {
                "sampled-peer-v2"
            } else { "total-v1" },
            "rank_prefilter_peer_sampled_waves": self.peer_sampled_waves,
            "rank_prefilter_peer_sampled_removed": self.peer_sampled_removed,
            "rank_prefilter_auto": rank_prefilter_auto,
            "rank_route_candidates": self.rank_route_candidates,
            "product_launch": self.product_launch.as_ref().map(endpoint::Dispatch::report),
            "rank_prefilter_removed_remote_rows": self.rank_prefilter_removed,
            "wide_sender_filter_enabled": self.config.wide_sender_filter_enabled(),
            "wide_sender_filter_policy": self.config.wide_sender_filter_policy(),
            "wide_sender_filter_auto": wide_sender_filter_auto,
            "wide_sender_filter_raw_remote_rows": self.sent_rows.saturating_add(self.wide_sender_filter_removed),
            "wide_sender_filter_removed_remote_rows": self.wide_sender_filter_removed,
            "wide_sender_committed_counters": self.wide_sender_committed.as_ref().map(|rows|
                rows.iter().map(|&[raw, removed, policy, _]| [raw, removed, policy]).collect::<Vec<_>>()),
            "wide_sender_committed_generated_rows": self.wide_sender_committed.as_ref().map(|rows|
                rows.iter().map(|row| row[3]).collect::<Vec<_>>()),
            "destination_local_rank_bytes": match self.config.codec {
                Some(PacketCodec::RankLocal { id_bytes, .. }) => Some(id_bytes),
                _ => None,
            },
            "destination_global_rank_bytes": match self.config.codec {
                Some(PacketCodec::RankGlobal { .. }) => Some(8),
                _ => None,
            },
            "destination_rank_logical_owner": match self.config.codec {
                Some(PacketCodec::RankLocal { owner, .. } | PacketCodec::RankGlobal { owner, .. }) => Some(owner),
                _ => None,
            },
            "wire_record_bytes_per_row": self.wire_record_bytes,
            "wire_state_bytes_per_row": self.wire_payload_bytes,
        });
        let producer = serde_json::json!({
            "rx_count_allocated_bytes": 0,
            "max_concurrent_gpu_transfers_per_rank": 1,
            "hub_peak_active_receive_credits": self.client.as_ref().and_then(PacketClient::hub_peak_active_credits),
            "producer_layout": "compact_tile",
            "producer_rows": self.producer_rows,
            "producer_slots": if self.route_lookahead { 2 } else { 1 },
            "split_destination_windows": self.split_destination_windows,
            "pinned_route_metadata": self.route_metadata.is_some(),
            "route_metadata_lookahead": self.route_prefetch.is_some(),
            "route_receive_progress": self.route_receive_progress,
            "pinned_tx_header": self.tx.iter().all(|slot| slot.header.is_some()),
            "producer_queue_allocated_bytes": producer_queue_bytes,
            "chunk_collectives": 0,
        });
        let mut receipt = serde_json::Map::new();
        for group in [transport, routing, producer] {
            let serde_json::Value::Object(fields) = group else {
                unreachable!("packet diagnostic group is a JSON object");
            };
            receipt.extend(fields);
        }
        if self.config.rotation_rank_route.is_some() {
            receipt.insert("rotation_rank_action".into(), true.into());
        }
        if let Some(csr) = &self.csr {
            receipt.insert(
                "csr_adjacency".into(),
                csr.adjacency_receipt(self.route_prefetch.is_some()),
            );
            receipt.insert("csr_packet_batch".into(), csr.packet_batch_receipt());
            receipt.insert("csr_rank_action".into(), true.into());
            receipt.insert("csr_sender_filter".into(), csr.sender_filter_receipt());
            if let Some(wire) = self.config.csr_rank_wire() {
                receipt.insert("csr_rank_wire".into(), wire.into());
            }
        }
        serde_json::Value::Object(receipt)
    }
    fn enqueue_transmit(&mut self, staged: StagedSend) -> Result<()> {
        let slots = self.tx.len();
        let ring = self
            .carousel
            .as_mut()
            .ok_or("SEGMENT_PACKET_CAROUSEL_MISSING")?;
        if ring.queue.len() >= slots || staged.slot != ring.next_slot {
            return Err("SEGMENT_PACKET_TX_SLOT".into());
        }
        ring.queue.push_back(staged);
        ring.next_slot = (staged.slot + 1) % slots;
        ring.peak_live = ring.peak_live.max(ring.queue.len());
        Ok(())
    }

    fn source_read_event(&self, slot: usize) -> Result<(&PacketEvent, &Stream)> {
        let ring = self
            .carousel
            .as_ref()
            .ok_or("SEGMENT_PACKET_CAROUSEL_MISSING")?;
        let event = ring
            .source_read
            .get(slot)
            .ok_or("SEGMENT_PACKET_LOCAL_SLOT")?;
        Ok((event, &ring.pack))
    }

    fn poll_transmit(&mut self) -> PacketResult<TransmitPoll> {
        let head = self
            .carousel
            .as_ref()
            .and_then(|tx| tx.queue.front().copied().map(|entry| (entry, tx.progress)));
        match head {
            Some((entry, TransmitProgress::Ready)) => {
                self.client()?.send(PacketFrame::Offer(entry.packet))?;
                self.set_transmit_progress(TransmitProgress::Offered(
                    Instant::now() + PACKET_TIMEOUT,
                ));
                Ok(TransmitPoll::Progressed)
            }
            Some((entry, TransmitProgress::Offered(deadline))) => {
                if Instant::now() >= deadline {
                    return Err("SEGMENT_PACKET_WAIT_TIMEOUT".into());
                }
                Ok(TransmitPoll::PollHub(Some(entry)))
            }
            Some((
                entry,
                TransmitProgress::Submitted {
                    deadline,
                    successor_offer_deadline,
                },
            )) => {
                match unsafe { cudaStreamQuery(self.exchange_stream()?.ptr) } {
                    0 => {
                        self.finish_rank_link_sample(entry.packet);
                        self.client()?.send(PacketFrame::Ack(entry.packet))?;
                        if let Some(tx) = &mut self.carousel {
                            tx.queue.pop_front();
                            tx.progress = successor_offer_deadline
                                .map_or(TransmitProgress::Ready, TransmitProgress::Offered);
                        }
                        Ok(TransmitPoll::Progressed)
                    }
                    600 if Instant::now() < deadline => {
                        let successor = self
                            .carousel
                            .as_ref()
                            .filter(|ring| {
                                ring.preoffer_enabled && successor_offer_deadline.is_none()
                            })
                            .and_then(|ring| ring.queue.get(1))
                            .copied();
                        let Some(successor) = successor else {
                            return Ok(TransmitPoll::Waiting);
                        };
                        // Advertise the next independently staged slot while the
                        // head owns the wire. The hub still gates the Grant on
                        // both endpoints and available destination storage.
                        self.client()?.send(PacketFrame::Offer(successor.packet))?;
                        let tx = self
                            .carousel
                            .as_mut()
                            .ok_or("SEGMENT_PACKET_CAROUSEL_MISSING")?;
                        tx.progress = TransmitProgress::Submitted {
                            deadline,
                            successor_offer_deadline: Some(Instant::now() + PACKET_TIMEOUT),
                        };
                        tx.successor_offers = tx.successor_offers.saturating_add(1);
                        Ok(TransmitPoll::Progressed)
                    }
                    600 => Err("SEGMENT_PACKET_DEVICE_TIMEOUT".into()),
                    status => Err(format!("SEGMENT_PACKET_DEVICE_STATUS_{status}").into()),
                }
            }
            None => Ok(TransmitPoll::PollHub(None)),
        }
    }

    fn set_transmit_progress(&mut self, progress: TransmitProgress) {
        if let Some(tx) = &mut self.carousel {
            tx.progress = progress;
        }
    }

    fn mark_transmit_submitted(&mut self) {
        self.set_transmit_progress(TransmitProgress::Submitted {
            deadline: Instant::now() + PACKET_TIMEOUT,
            successor_offer_deadline: None,
        });
    }

    fn client(&mut self) -> Result<&mut PacketClient> {
        self.client
            .as_mut()
            .ok_or_else(|| "SEGMENT_PACKET_CLIENT".into())
    }

    fn finish_rank_link_sample(&mut self, packet: Packet) {
        if let Some(diagnostics) = &self.wire_timing {
            diagnostics.collect(true);
        }
        let id = (packet.depth, packet.sequence);
        if let Some(auto) = &mut self.auto_prefilter {
            auto.retired(id);
        }
        if let Some(dispatch) = &self.product_launch {
            dispatch.retired(id);
        }
    }

    fn outstanding_tail(&self, first: u64, next: u64) -> Option<(u64, u64)> {
        // A tile without outbound rows must not inherit a preceding
        // tile's TX. A synchronous or already retired send has no tail.
        if first == next {
            return None;
        }
        let packet = self.carousel.as_ref()?.queue.back()?.packet;
        (packet.depth == self.epoch && packet.sequence.checked_add(1) == Some(next))
            .then_some((packet.depth, packet.sequence))
    }

    // Keep owner calibration on the unfiltered route. A filtered trial
    // compares the actual incumbent (including counting or direct claims)
    // against the separately compiled filtered producer. The filtered ABI
    // currently owns its geometry and has no counting or fused-claim form.
    fn choose_sender_filter(
        &mut self,
        fixed: bool,
        cursor: u64,
        end: u64,
        batch: u32,
        calibration: bool,
        samples: Option<&FullTileRouteSamples>,
    ) -> FilterChoice {
        let Some(auto) = &mut self.auto_prefilter else {
            return FilterChoice::fixed(fixed);
        };
        if calibration || samples.is_some_and(|s| s.index(cursor).is_some()) {
            return FilterChoice::default();
        }
        let incumbent = match &self.product_launch {
            Some(dispatch) => match dispatch.incumbent() {
                Some(current) => current,
                None => return FilterChoice::default(),
            },
            None => ("compact", None),
        };
        let reserved = samples.map_or(0, |s| s.remaining(cursor));
        let full = (end - cursor) / u64::from(batch);
        auto.choose(self.epoch, batch, full.saturating_sub(reserved), incumbent)
    }

    fn observe_sender_filter(
        &mut self,
        choice: FilterChoice,
        spans: &[RouteSpan],
        rank: u32,
        shards: u32,
        local: u64,
        removed: u32,
        removed_by_peer: Option<&[u32]>,
        last: Option<(u64, u64)>,
    ) {
        let Some(auto) = &mut self.auto_prefilter else {
            return;
        };
        if !choice.sampled() {
            if choice.filtered {
                auto.deployed(
                    spans
                        .iter()
                        .map(|s| s.queue / shards)
                        .filter(|&peer| peer != rank),
                    spans.iter().map(|s| s.queue),
                );
            }
            return;
        }
        let started = Instant::now();
        let mut work = FilterWork::default();
        work.local = local;
        work.removed = u64::from(removed);
        work.removed_by_peer = removed_by_peer.map(<[u32]>::to_vec);
        for span in spans {
            work.active_queues.push(span.queue);
            let peer = span.queue / shards;
            if peer != rank {
                work.add_queue(peer, span.rows);
            }
        }
        auto.delivered(choice, work, last, started);
    }

    pub(super) fn commit_rank_prefilter(
        &mut self,
        source_depth: u64,
        layer: RankPrefilterLayerStats,
        routed_candidates: u64,
    ) {
        if let Some(csr) = &mut self.csr {
            csr.commit_sender_filter(source_depth, layer.csr_removed_remote_rows);
            csr.commit_packet_batch(source_depth, layer.csr_packet);
            csr.commit_local_claim(
                layer.csr_local_chunks,
                layer.csr_local_edges,
                layer.csr_split_windows,
            );
        }
        if let Some(auto) = &mut self.auto_prefilter {
            auto.commit(
                source_depth,
                layer.filtered_waves,
                layer.policy_filter_used,
                layer.policy_removed_rows,
            );
        }
        // transport_evidence._wide_sender_checkpoints consumes exactly
        // min(expanded_depths, _PILOT_DEPTH) + 1 entries. This reporting
        // format never caps the selector's available work.
        if source_depth < 64 {
            let removed = self.wide_sender_filter_removed;
            let raw = self.sent_rows.checked_add(removed);
            let generated = routed_candidates.checked_add(removed);
            if let Some(checkpoints) = &mut self.wide_sender_committed {
                if let Some((raw, generated)) = raw.zip(generated).filter(|&(raw, generated)| {
                    raw <= generated && checkpoints.len() as u64 == source_depth + 1
                }) {
                    let policy = self
                        .auto_prefilter
                        .as_ref()
                        .map_or(0, |auto| auto.committed_policy_removed_rows);
                    checkpoints.push([raw, removed, policy, generated]);
                } else {
                    self.wide_sender_committed = None;
                }
            }
        }
    }
}

pub(super) fn csr_layer_prefilter_scratch_bytes(children: u32, buckets: u32) -> Result<usize> {
    csr::layer_prefilter_scratch_bytes(children, buckets)
}

pub(super) fn csr_mixed_local_claim_requested() -> bool {
    csr::mixed_local_claim_requested()
}

#[derive(Default)]
pub(super) struct PacketLayerStats {
    pub(super) parents: u64,
    pub(super) candidates: u64,
    pub(super) waves: u64,
    pub(super) peak_parents_per_wave: u32,
    pub(super) max_bucket: u32,
    pub(super) max_received_bucket: u32,
    pub(super) sent: Vec<u64>,
    pub(super) received: Vec<u64>,
    pub(super) generation_rate: u32,
    pub(super) route_sample_parents: u64,
    pub(super) generation_transfer_ns: u64,
    pipeline_started: Option<Instant>,
    pub(super) pipeline_source_ns: u64,
    pub(super) pipeline_wall_ns: u64,
    pub(super) pipeline_timing: Option<serde_json::Value>,
    generation_route: GenerationRouteSample,
    pub(super) rank_prefilter: RankPrefilterLayerStats,
}

#[derive(Clone, Copy, Default)]
pub(super) struct RankPrefilterLayerStats {
    csr_removed_remote_rows: u64,
    csr_packet: csr::PacketBatchLayer,
    csr_local_chunks: u64,
    csr_split_windows: u64,
    csr_local_edges: u64,
    filtered_waves: u64,
    policy_filter_used: bool,
    policy_removed_rows: u64,
}

fn packet_prefix_stop(code: u32) -> bool {
    matches!(
        code,
        10 | PACKET_CANCELLED
            | PACKET_DEADLINE
            | PACKET_LINEAGE_LIMIT
            | PACKET_LINEAGE_DISK_FULL
            | PACKET_LINEAGE_IO
    )
}
#[derive(Debug)]
pub(crate) enum PacketError {
    Failure(String),
    Terminal(u32),
}
impl From<String> for PacketError {
    fn from(value: String) -> Self {
        Self::Failure(value)
    }
}
impl From<&str> for PacketError {
    fn from(value: &str) -> Self {
        Self::Failure(value.into())
    }
}
pub(crate) type PacketResult<T> = std::result::Result<T, PacketError>;

fn check_packet_stop(stop: &impl Fn() -> u32) -> PacketResult<()> {
    match stop() {
        1 => Err(PacketError::Terminal(PACKET_CANCELLED)),
        2 => Err(PacketError::Terminal(PACKET_DEADLINE)),
        _ => Ok(()),
    }
}

fn wait_packet_stream(
    client: &PacketClient,
    stream: *mut c_void,
    stop: &impl Fn() -> u32,
) -> PacketResult<()> {
    wait_packet_completion(client, stop, || match unsafe { cudaStreamQuery(stream) } {
        0 => Ok(true),
        600 => Ok(false),
        status => Err(format!("SEGMENT_PACKET_DEVICE_STATUS_{status}")),
    })
}

fn wait_packet_completion(
    client: &PacketClient,
    stop: &impl Fn() -> u32,
    ready: impl Fn() -> Result<bool>,
) -> PacketResult<()> {
    let started = Instant::now();
    loop {
        let terminal = client.terminal_code();
        if terminal != 0 {
            return Err(PacketError::Terminal(terminal));
        }
        if ready()? {
            return Ok(());
        }
        check_packet_stop(stop)?;
        let elapsed = started.elapsed();
        if elapsed >= PACKET_TIMEOUT {
            return Err("SEGMENT_PACKET_DEVICE_TIMEOUT".into());
        }
        // Fast completions stay on the polling path. Under a delayed peer,
        // release the CPU so the control and NCCL progress threads can run.
        if elapsed < Duration::from_micros(100) {
            std::thread::yield_now();
        } else {
            std::thread::sleep(Duration::from_micros(50));
        }
    }
}

extern "C" fn packet_cancel(context: *mut c_void) -> i32 {
    // The rank holds PacketClient, and thus the Arc, until NCCL is detached.
    let terminal = unsafe { &*context.cast::<std::sync::atomic::AtomicU32>() };
    i32::from(terminal.load(std::sync::atomic::Ordering::Acquire) != 0)
}

impl SegmentedDistributedBfs {
    pub(super) fn reset_packet_pipeline_timing(&mut self, enabled: bool) {
        let device = self.send[0].states.device;
        if let Some(transport) = &mut self.packet {
            if enabled && !transport.config.is_local_rank() {
                transport
                    .wire_timing
                    .get_or_insert_with(|| timing::WireTiming::new(device))
                    .reset();
            } else {
                transport.wire_timing = None;
            }
        }
        if enabled {
            let lanes = self.lanes.len();
            self.packet_pipeline_timing
                .get_or_insert_with(|| PipelineTiming::new(device, lanes))
                .reset();
        } else {
            self.packet_pipeline_timing = None;
        }
    }

    fn observe_packet_wait<T>(&self, scope: PipelineWait, operation: impl FnOnce() -> T) -> T {
        if let Some(timing) = &self.packet_pipeline_timing {
            timing.wait(scope, operation)
        } else {
            operation()
        }
    }

    pub(super) fn product_packet_rank_bytes(&self, mixed: bool) -> Option<u32> {
        let config = self.packet.as_ref()?.config;
        if config.product_rank_route.is_some() && config.mixed_rank_action == mixed {
            config.rank_id_bytes()
        } else {
            None
        }
    }

    pub(super) fn packet_supports_dense_owner_swap(&self) -> bool {
        self.packet
            .as_ref()
            .is_some_and(|packet| packet.config.supports_dense_owner_swap())
    }

    pub(crate) fn signal_packet_failure(&mut self) {
        if let Some(client) = self
            .packet
            .as_mut()
            .and_then(|transport| transport.client.as_mut())
        {
            if client.terminal_code() == 0 {
                let _ = client.send(PacketFrame::Fail(REMOTE_FAILURE));
            }
        }
    }

    pub(super) fn wait_boundary_stream(&mut self) -> Result<()> {
        let stream = self.base.stream.ptr;
        if let Some(client) = self
            .packet
            .as_mut()
            .and_then(|transport| transport.client.as_mut())
        {
            let status = wait_packet_stream(client, stream, &|| 0);
            if status.is_err() {
                if client.terminal_code() == 0 {
                    let _ = client.send(PacketFrame::Fail(REMOTE_FAILURE));
                }
                // The queued D2H copy can still reference a caller's host output.
                // Abort and drain the stream before returning control to that caller.
                self.comm.abort_once();
                unsafe {
                    cudaStreamSynchronize(stream);
                }
            }
            return match status {
                Ok(()) => Ok(()),
                Err(PacketError::Failure(error)) => Err(error),
                Err(PacketError::Terminal(code)) => {
                    Err(format!("SEGMENT_PACKET_BOUNDARY_ABORT_{code}"))
                }
            };
        }
        crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
            cudaStreamSynchronize(stream)
        })
    }
    /// Pack immutable donor rows into one coordinate-major device buffer.
    /// The caller keeps the frontier and destination alive until stream completion.
    fn stage_generation_parents(
        &self,
        ranges: &[Range],
        rows: u32,
        destination: &RawBuffer,
        format: GenerationParentFormat,
        stream: &Stream,
    ) -> Result<()> {
        use mgbfs_cuda::native_owner::cudaMemcpy2DAsync;

        if matches!(format, GenerationParentFormat::DenseLocalRanks) {
            let bitmap = self
                .bitmap
                .as_ref()
                .ok_or("SEGMENT_PACKET_BORROWED_PARENT_MODE")?;
            let dense = bitmap
                .dense
                .as_ref()
                .ok_or("SEGMENT_PACKET_BORROWED_PARENT_MODE")?;
            let [range] = ranges else {
                return Err("SEGMENT_PACKET_BORROWED_PARENT_RANGE".into());
            };
            let status_offset = destination.bytes.saturating_sub(format.status_bytes());
            if range.end.checked_sub(range.begin) != Some(u64::from(rows))
                || u64::from(rows) * DENSE_LOCAL_RANK_BYTES as u64 > status_offset as u64
            {
                return Err("SEGMENT_PACKET_BORROWED_PARENT_BOUNDS".into());
            }
            let status = destination.at::<u32>(status_offset);
            crate::generic_native::checked!(cudaMemsetAsync, unsafe {
                cudaMemsetAsync(status.cast(), 0, std::mem::size_of::<u32>(), stream.ptr)
            })?;
            // The select kernel writes owner_len for every invalid ordinal.
            // Both direct routes reject that sentinel on the receiving stream
            // using the donor's owner length, before offering candidate packets.
            return dense.select_locals_into(
                bitmap,
                range.bank,
                range.begin,
                rows,
                destination.ptr.cast(),
                status,
                stream.ptr,
            );
        }
        if self.bitmap.is_some() || self.ownership.is_some() {
            return Err("SEGMENT_PACKET_BORROWED_PARENT_MODE".into());
        }
        let scalar = self.plan.state_bytes as usize;
        let elements = self.plan.elements as usize;
        let pitch = (rows as usize)
            .checked_mul(scalar)
            .ok_or("SEGMENT_PACKET_BORROWED_PARENT_SIZE")?;
        let bytes = pitch
            .checked_mul(elements)
            .ok_or("SEGMENT_PACKET_BORROWED_PARENT_SIZE")?;
        let actual_rows = ranges.iter().try_fold(0u64, |total, range| {
            total.checked_add(range.end.checked_sub(range.begin)?)
        });
        if actual_rows != Some(u64::from(rows)) || bytes > destination.bytes {
            return Err("SEGMENT_PACKET_BORROWED_PARENT_BOUNDS".into());
        }
        let mut offset = 0usize;
        for &range in ranges {
            let count = (range.end - range.begin) as u32;
            if count == 0 {
                continue;
            }
            // The non-bitmap path addresses the existing coordinate-major segment
            // directly and does not use a device status slot.
            let (source, stride) =
                self.route_parents(range, range.begin, count, ptr::null_mut(), stream.ptr)?;
            let source_pitch = usize::try_from(stride)
                .ok()
                .and_then(|stride| stride.checked_mul(scalar))
                .ok_or("SEGMENT_PACKET_BORROWED_PARENT_SIZE")?;
            let width = count as usize * scalar;
            crate::generic_native::checked!(cudaMemcpy2DAsync, unsafe {
                cudaMemcpy2DAsync(
                    destination.at::<u8>(offset).cast(),
                    pitch,
                    source.cast(),
                    source_pitch,
                    width,
                    elements,
                    3,
                    stream.ptr,
                )
            })?;
            offset += width;
        }
        Ok(())
    }

    /// Both peers use the same row count and agreed parent format.
    /// The receiver reads after the exchange on the same stream or after its
    /// completion event. Keep the buffer alive until the stream drains on error.
    fn submit_generation_parents(
        &self,
        source: u32,
        worker: u32,
        rows: u32,
        parents: &RawBuffer,
        format: GenerationParentFormat,
        stream: &Stream,
    ) -> Result<()> {
        use mgbfs_cuda::ffi::mgbfs_nccl_send_recv;

        if source == worker
            || source >= self.plan.world
            || worker >= self.plan.world
            || (self.rank != source && self.rank != worker)
            || rows == 0
        {
            return Err("SEGMENT_PACKET_BORROWED_PARENT_PEER".into());
        }
        let bytes = u64::from(rows)
            .checked_mul(format.row_bytes(&self.plan))
            .ok_or("SEGMENT_PACKET_BORROWED_PARENT_SIZE")?;
        if bytes > parents.bytes.saturating_sub(format.status_bytes()) as u64 {
            return Err("SEGMENT_PACKET_BORROWED_PARENT_BOUNDS".into());
        }
        let (send, send_bytes, peer, receive, receive_bytes) = if self.rank == source {
            (parents.ptr.cast_const(), bytes, worker, ptr::null_mut(), 0)
        } else {
            (ptr::null(), 0, source, parents.ptr, bytes)
        };
        crate::generic_native::checked!(mgbfs_nccl_send_recv, unsafe {
            mgbfs_nccl_send_recv(
                self.comm.ptr,
                send,
                send_bytes,
                peer,
                receive,
                receive_bytes,
                stream.ptr,
            )
        })
    }

    pub(super) fn fixed_visited_delegation_saving_upper_bound(
        &self,
        previous_counts: &[u64],
        recent_rates: &[Vec<u32>; 2],
    ) -> Option<u128> {
        let staging = self.generation_staging.as_ref()?;
        if !staging.owner_cutover_ready() || recent_rates.iter().any(Vec::is_empty) {
            return None;
        }
        let packet = self.packet.as_ref()?;
        let row_bytes = staging.format.row_bytes(&self.plan);
        let candidate_bytes = packet
            .wire_record_bytes
            .saturating_add(packet.wire_payload_bytes) as u64;
        let pinned = generation_link_cost();
        let mut ceiling = 0;
        for counts in [self.counts.as_slice(), previous_counts] {
            for rates in recent_rates {
                let bound = generation_transfer_saving_upper_bound(
                    counts, rates, &staging.peers, |source, helper| {
                        pinned.or_else(|| staging.automatic_link_cost(
                            self.depth, source, helper, row_bytes, candidate_bytes,
                        ))
                    },
                )?;
                ceiling = ceiling.max(bound);
            }
        }
        Some(ceiling)
    }

    fn prepare_generation_transfer(
        &mut self,
        work: &[Range],
        staging: Option<&mut GenerationStaging>,
        link_timing: &mut Option<RouteTiming>,
    ) -> Result<Option<(Vec<Range>, Option<BorrowedRange>)>> {
        let Some(staging) = staging else {
            return Ok(None);
        };
        let rank = self.rank as usize;
        staging.decision = GenerationDecision {
            rate_ns_per_parent: self.generation_rates.get(rank).copied().unwrap_or_default(),
            first_quote: None,
            ..GenerationDecision::default()
        };
        if staging.owner_cutover_depth == Some(self.depth) {
            // This boundary already paid for an ownership change. Expand the
            // new local planes before considering another control action.
            return Ok(None);
        }
        staging.pending_transfers.clear();
        let format = staging.format;
        let row_bytes = format.row_bytes(&self.plan);
        let packet = self
            .packet
            .as_ref()
            .ok_or("SEGMENT_PACKET_CONFIG_MISSING")?;
        let candidate_bytes = packet
            .wire_record_bytes
            .saturating_add(packet.wire_payload_bytes) as u64;
        let pinned = generation_link_cost();
        let first_quote = std::cell::Cell::new(None);
        let selector_started=Instant::now();
        let mode=generation_serialized_mode()?;
        let forecast = generation_transfer_forecast_budgeted(
            &self.counts,
            &self.generation_rates,
            &staging.peers,
            |source, helper| {
                let quote = pinned.or_else(|| {
                    staging.automatic_link_cost(
                        self.depth,
                        source,
                        helper,
                        row_bytes,
                        candidate_bytes,
                    )
                });
                if source == rank && first_quote.get().is_none() {
                    first_quote.set(quote.map(|(base, row)| (helper, base, row)));
                }
                quote
            },
            mode!=0,if mode==2{staging.search_price}else{None},
        );
        staging.decision.first_quote = first_quote.get();
        staging.decision.selector_ns=selector_started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
        let transfers=if let Some(plan)=forecast {
            staging.decision.predicted_baseline_ns=u64::try_from(plan.baseline).ok();
            staging.decision.predicted_legacy_ns=u64::try_from(plan.legacy_estimated).ok();
            staging.decision.predicted_selected_ns=u64::try_from(plan.estimated).ok();
            staging.decision.refinement_ns=plan.refinement_ns;
            staging.decision.matching_feedback=plan.matching_feedback;
            staging.decision.exact_search_calls=plan.exact_search_calls;
            staging.decision.exact_search_work_units=plan.exact_search_work_units;
            staging.decision.exact_search_budget=plan.exact_search_budget;
            staging.decision.exact_search_optimal=plan.exact_search_optimal;
            plan.transfers
        } else { Vec::new() };
        if transfers.is_empty() {
            return Ok(None);
        }
        let local = transfers
            .iter()
            .copied()
            .find(|pair| pair.source == rank || pair.helper == rank);
        let prepared = (|| -> Result<_> {
            let Some(transfer) = local else {
                return Ok(None);
            };
            let GenerationTransfer {
                source,
                helper,
                rows,
            } = transfer;
            let buffer = staging
                .buffer
                .as_ref()
                .ok_or("SEGMENT_PACKET_BORROWED_PARENT_STAGING")?;
            let mut retained = work.to_vec();
            let incoming = if rank == source {
                let stream = if let Some(ready) = &staging.ready {
                    let exchange = packet.exchange_stream()?;
                    // The prefix and active-tile list were enqueued on route.
                    ready.record(&self.route_stream)?;
                    ready.wait_on(exchange)?;
                    exchange
                } else {
                    &self.route_stream
                };
                if pinned.is_none() && staging.needs_link_sample(transfer, self.depth) {
                    *link_timing = RouteTiming::new(buffer.device)
                        .ok()
                        .filter(|timing| timing.begin.record(stream).is_ok());
                }
                let suffix = Range::split_suffix(&mut retained, u64::from(rows))?;
                self.stage_generation_parents(&suffix, rows, buffer, format, stream)?;
                None
            } else {
                let rank_owner = if matches!(format, GenerationParentFormat::DenseLocalRanks) {
                    let bitmap = self
                        .bitmap
                        .as_ref()
                        .ok_or("SEGMENT_PACKET_BORROWED_PARENT_MODE")?;
                    Some(borrowed_dense_rank_owner(
                        bitmap.domain.total,
                        self.plan.world,
                        &self.host_owner_map,
                        source,
                        bitmap
                            .weighted_owners
                            .as_ref()
                            .map(|owners| &owners.intervals),
                    )?)
                } else {
                    None
                };
                Some(BorrowedRange {
                    range: Range {
                        shard: 0,
                        segment: 0,
                        bank: 0,
                        begin: 0,
                        end: u64::from(rows),
                        logical_start: 0,
                    },
                    rank_owner,
                })
            };
            Ok(Some((
                source as u32,
                helper as u32,
                rows,
                buffer,
                retained,
                incoming,
            )))
        })();
        if self.vote(u32::from(prepared.is_err()))? != 0 {
            prepared?;
            return Err("SEGMENT_PACKET_BORROWED_PARENT_PREPARE".into());
        }
        let local = if let Some((source, helper, rows, buffer, retained, incoming)) = prepared? {
            // The deterministic plan uses each rank at most once. Each
            // participant submits its end of the same two-sided operation.
            let stream = if staging.ready.is_some() {
                self.packet
                    .as_ref()
                    .ok_or("SEGMENT_PACKET_CONFIG_MISSING")?
                    .exchange_stream()?
            } else {
                &self.route_stream
            };
            self.submit_generation_parents(source, helper, rows, buffer, format, stream)?;
            *link_timing = link_timing
                .take()
                .filter(|timing| timing.end.record(stream).is_ok());
            if let Some(ready) = &staging.ready {
                // The donor's earlier wait captured the prefix record.
                ready.record(stream)?;
            }
            Some((retained, incoming))
        } else {
            None
        };
        staging.pending_transfers = transfers;
        Ok(local)
    }

    fn start_packet_route_from(
        &self,
        transport: &PacketRuntime,
        slot: usize,
        range: Range,
        cursor: u64,
        batch: u32,
        received: Option<ReceivedGeneration<'_>>,
        timing: Option<&RouteTiming>,
        reserved: Option<&FullTileRouteSamples>,
        choice: FilterChoice,
        future: u32,
    ) -> Result<()> {
        let stream = self.route_stream.ptr;
        let p = &self.plan;
        let output = &self.send[slot];
        let use_sender_prefilter=choice.filtered;
        if let Some(ring) = &transport.carousel {
            ring.source_read[slot].wait_on(&self.route_stream)?;
        }
        if let Some(diagnostics) = &self.packet_pipeline_timing {
            diagnostics.begin_route(slot, stream);
        }
        if let Some(timing) = timing {
            timing.begin.record(&self.route_stream)?;
        }
        // Queue words, followed by the unchanged two status words and
        // optional sampled peer counts. Old routes read only the prefix.
        let error = output
            .counts
            .at::<u32>(p.world as usize*p.shards as usize*std::mem::size_of::<u32>());
        crate::generic_native::checked!(cudaMemsetAsync, unsafe {
            cudaMemsetAsync(error.cast(), 0, PACKET_ROUTE_STATUS_BYTES, stream)
        })?;
        let count = u32::try_from(u64::from(batch).min(range.end - cursor))
            .map_err(|_| "SEGMENT_PACKET_PARENT_RANGE")?;
        let scratch = self
            .route_scratch
            .as_ref()
            .ok_or("SEGMENT_PACKET_ROUTE_SCRATCH")?;
        if transport.config.adjacent_rank_route.is_some()
            || transport.config.ordinal_rank_route.is_some()
            || transport.config.rotation_rank_route.is_some()
            || transport.config.product_rank_route.is_some()
        {
            let bitmap = self
                .bitmap
                .as_ref()
                .ok_or("BITMAP_ADJACENT_RANK_REQUIRES_BITMAP")?;
            let dense = bitmap
                .dense
                .as_ref()
                .ok_or("BITMAP_ADJACENT_RANK_REQUIRES_DENSE")?;
            let (parents, owner, owner_rows) = if let Some(received) = received {
                let (owner, owner_rows) = received
                    .rank_owner
                    .ok_or("SEGMENT_PACKET_BORROWED_PARENT_OWNER")?;
                let width = DENSE_LOCAL_RANK_BYTES as u64;
                let available = received
                    .buffer
                    .bytes
                    .saturating_sub(GenerationParentFormat::DenseLocalRanks.status_bytes());
                if range.begin != 0 || range.end > available as u64 / width {
                    return Err("SEGMENT_PACKET_BORROWED_PARENT_BOUNDS".into());
                }
                let parents = received
                    .buffer
                    .at::<u64>((cursor * width) as usize)
                    .cast_const();
                (parents, owner, owner_rows)
            } else {
                (
                    dense.select_locals(bitmap, range.bank, cursor, count, error, stream)?,
                    bitmap.owner,
                    bitmap.owner_len,
                )
            };
            let args = DenseAdjacentRankArgs {
                parent_locals: parents,
                owner_map: bitmap
                    .weighted_owners
                    .as_ref()
                    .map_or(self.map.ptr.cast(), |_| ptr::null()),
                domain: bitmap.domain.total,
                owner_rows,
                parents: count,
                degree: p.elements,
                world: p.world,
                owner,
                shards: p.shards,
                queue_capacity: p.queue_capacity,
                rank_layout: bitmap.owner_page,
                counts: output.counts.ptr.cast(),
                error,
                output: output.records.ptr.cast(),
            };
            if let Some(prefilter) = transport
                .config
                .rank_prefilter
                .filter(|_| use_sender_prefilter)
            {
                let (program, generators) = bitmap
                    .product_program
                    .as_ref()
                    .map_or((ptr::null(), 0), |(program, generators)| {
                        (program.ptr.cast::<u64>().cast_const(), *generators)
                    });
                let filtered = DenseRankPrefilterArgs {
                    route: DenseProductRankArgs {
                        base: args,
                        program,
                        generators,
                    },
                    action: prefilter.action,
                    source: self.rank,
                    // Direct rank never regenerates state rows. The second
                    // metadata word normally reserved for regeneration status
                    // carries its removed-row count instead.
                    removed: unsafe { error.add(1) },
                };
                if transport.peer_evidence(choice,p.world) {
                    let v2=DenseRankPrefilterArgsV2{
                        base:filtered,removed_by_peer:unsafe{error.add(PACKET_ROUTE_STATUS_WORDS)},
                    };
                    let route=prefilter.peer_route.ok_or("SEGMENT_PACKET_PEER_EVIDENCE_ABI")?;
                    crate::generic_native::checked!(mgbfs_segmented_compact_rank_prefilter_v2,unsafe{
                        route(&v2,scratch.ptr,scratch.bytes,transport.producer_rows,stream)
                    })?;
                } else {
                    crate::generic_native::checked!(mgbfs_segmented_compact_rank_prefilter_v1,unsafe{
                        (prefilter.route)(&filtered,scratch.ptr,scratch.bytes,transport.producer_rows,stream)
                    })?;
                }
            } else if let Some(route) = transport.config.product_rank_route {
                let (program, generators) = bitmap
                    .product_program
                    .as_ref()
                    .ok_or("BITMAP_PRODUCT_RANK_PROGRAM_MISSING")?;
                let product = DenseProductRankArgs {
                    base: args,
                    program: program.ptr.cast(),
                    generators: *generators,
                };
                if let Some(dispatch) = &transport.product_launch {
                    let ends = if matches!(route, DenseProductRoute::Weighted(_)) {
                        bitmap
                            .weighted_owners
                            .as_ref()
                            .ok_or("BITMAP_WEIGHTED_RANK_OWNER_ENDS_MISSING")?
                            .device_ends
                            .ptr
                            .cast::<u64>()
                            .cast_const()
                    } else {
                        ptr::null()
                    };
                    dispatch.route(
                        &product,
                        ends,
                        transport.config.mixed_rank_action,
                        scratch.ptr,
                        scratch.bytes,
                        transport.producer_rows,
                        &self.route_stream,
                        self.send[slot].states.device,
                        slot,
                        ((range.end - cursor) / u64::from(batch))
                            .saturating_sub(reserved.map_or(0, |s| s.remaining(cursor))),
                        timing.is_some() || reserved.is_some_and(|s| s.index(cursor).is_some()),
                        // The future bank is private until a successful layer
                        // commit. No owner retry, borrowed address or color tag
                        // may affect a claim made during generation.
                        (received.is_none()
                            && self.capacity_limit.is_none()
                            && self.nearest.is_none()
                            && self.window.is_none()
                            && self.ownership.is_none()
                            && !self.input_stats_active()
                            && !dense.colored()
                            && range.bank != future
                            && self.segments.len() == 1
                            && self.segments[0].len() == 1
                            && p.shards == 1
                            && u64::from(batch) * u64::from(*generators)
                                <= u64::from(p.queue_capacity))
                        .then(|| endpoint::Claim {
                            visited: bitmap.bits.ptr.cast(),
                            frontier: dense.bank(future),
                            // Separate, pre-cleared word in the slot metadata.
                            accepted: unsafe { error.add(1) },
                            banks: dense.destination_kind(),
                            rank: self.rank,
                        }),
                    )?;
                } else {
                    match route {
                        DenseProductRoute::Standard(route) => crate::generic_native::checked!(
                            mgbfs_segmented_compact_product_rank_v1,
                            unsafe {
                                route(
                                    &product,
                                    scratch.ptr,
                                    scratch.bytes,
                                    transport.producer_rows,
                                    stream,
                                )
                            }
                        )?,
                        DenseProductRoute::Weighted(route) => {
                            let ends = bitmap
                                .weighted_owners
                                .as_ref()
                                .ok_or("BITMAP_WEIGHTED_RANK_OWNER_ENDS_MISSING")?;
                            crate::generic_native::checked!(
                                mgbfs_segmented_compact_mixed_weighted_rank_v1,
                                unsafe {
                                    route(
                                        &product,
                                        ends.device_ends.ptr.cast(),
                                        scratch.ptr,
                                        scratch.bytes,
                                        transport.producer_rows,
                                        stream,
                                    )
                                }
                            )?;
                        }
                    }
                }
            } else if let Some(route) = transport.config.rotation_rank_route {
                let rotation = bitmap
                    .rotation
                    .as_ref()
                    .ok_or("BITMAP_ROTATION_RANK_PROGRAM_MISSING")?;
                let ends = bitmap
                    .weighted_owners
                    .as_ref()
                    .ok_or("BITMAP_WEIGHTED_RANK_OWNER_ENDS_MISSING")?;
                match (route, &rotation.tail_counts) {
                    (DenseRotationRoute::Distinct(route), None) => crate::generic_native::checked!(
                        mgbfs_segmented_compact_rotation_weighted_rank_v1,
                        unsafe {
                            route(
                                &args,
                                rotation.program.ptr.cast(),
                                self.base.generators,
                                u32::from(rotation.codec.even()),
                                ends.device_ends.ptr.cast(),
                                scratch.ptr,
                                scratch.bytes,
                                transport.producer_rows,
                                stream,
                            )
                        }
                    )?,
                    (DenseRotationRoute::Multiset(route), Some((counts, symbols))) => {
                        crate::generic_native::checked!(
                            mgbfs_segmented_compact_rotation_multiset_rank_route_v1,
                            unsafe {
                                route(
                                    &args,
                                    rotation.program.ptr.cast(),
                                    self.base.generators,
                                    counts.ptr.cast(),
                                    *symbols,
                                    ends.device_ends.ptr.cast(),
                                    scratch.ptr,
                                    scratch.bytes,
                                    transport.producer_rows,
                                    stream,
                                )
                            }
                        )?;
                    }
                    _ => return Err("BITMAP_ROTATION_RANK_PROGRAM_MISMATCH".into()),
                }
            } else if let Some(route) = transport.config.ordinal_rank_route {
                let ends = bitmap
                    .weighted_owners
                    .as_ref()
                    .ok_or("BITMAP_WEIGHTED_RANK_OWNER_ENDS_MISSING")?;
                crate::generic_native::checked!(
                    mgbfs_segmented_compact_ordinal_weighted_rank_v1,
                    unsafe {
                        route(
                            &args,
                            self.base.perms.ptr.cast(),
                            self.base.generators,
                            ends.device_ends.ptr.cast(),
                            scratch.ptr,
                            scratch.bytes,
                            transport.producer_rows,
                            stream,
                        )
                    }
                )?;
            } else {
                let route = transport
                    .config
                    .adjacent_rank_route
                    .ok_or("BITMAP_RANK_ROUTE_MISSING")?;
                match route {
                    DenseAdjacentRoute::Standard(route) => crate::generic_native::checked!(
                        mgbfs_segmented_compact_adjacent_rank_v1,
                        unsafe {
                            route(
                                &args,
                                scratch.ptr,
                                scratch.bytes,
                                transport.producer_rows,
                                stream,
                            )
                        }
                    )?,
                    DenseAdjacentRoute::Weighted(route) => {
                        let ends = bitmap
                            .weighted_owners
                            .as_ref()
                            .ok_or("BITMAP_WEIGHTED_RANK_OWNER_ENDS_MISSING")?;
                        crate::generic_native::checked!(
                            mgbfs_segmented_compact_adjacent_weighted_rank_v1,
                            unsafe {
                                route(
                                    &args,
                                    ends.device_ends.ptr.cast(),
                                    scratch.ptr,
                                    scratch.bytes,
                                    transport.producer_rows,
                                    stream,
                                )
                            }
                        )?;
                    }
                }
            }
            if let Some(timing) = timing {
                timing.end.record(&self.route_stream)?;
            }
            if let Some(diagnostics) = &self.packet_pipeline_timing {
                diagnostics.end_route(slot, stream);
            }
            return Ok(());
        }
        let (parent, stride) = if let Some(received) = received {
            if self.bitmap.is_some() || self.ownership.is_some() || received.rank_owner.is_some() {
                return Err("SEGMENT_PACKET_BORROWED_PARENT_MODE".into());
            }
            let buffer = received.buffer;
            let rows =
                usize::try_from(range.end).map_err(|_| "SEGMENT_PACKET_BORROWED_PARENT_SIZE")?;
            let bytes = rows
                .checked_mul(p.elements as usize)
                .and_then(|n| n.checked_mul(p.state_bytes as usize))
                .ok_or("SEGMENT_PACKET_BORROWED_PARENT_SIZE")?;
            if bytes > buffer.bytes || range.begin != 0 {
                return Err("SEGMENT_PACKET_BORROWED_PARENT_BOUNDS".into());
            }
            let offset = cursor as usize * p.state_bytes as usize;
            (buffer.at::<u8>(offset).cast_const(), range.end)
        } else {
            self.route_parents(range, cursor, count, error, stream)?
        };
        let parent_base = if self.ownership.is_some() {
            range
                .logical_start
                .checked_add(cursor - range.begin)
                .ok_or("SEGMENTED_PATH_ROW_OVERFLOW")?
        } else {
            0
        };
        if let Some(affine) = &self.affine_packed {
            affine.dispatch(
                super::affine_packed::RouteArgs {
                    program: affine.program,
                    program_status: affine.status.ptr.cast(),
                    parents: parent.cast(),
                    parent_stride: stride,
                    parent_begin: parent_base,
                    seed: self.seed,
                    count,
                    world: p.world,
                    source: self.rank,
                    shards: p.shards,
                    queue_capacity: p.queue_capacity,
                    hash_bits: self.bits,
                    inline_payload: u32::from(p.packed_candidates()),
                    reserved: 0,
                    owner_to_rank: self.map.ptr.cast(),
                    owner_cuts: self.cuts.as_ref().map_or(ptr::null(), |v| v.ptr.cast()),
                    records: output.records.ptr,
                    payload: output.states.ptr.cast(),
                    counts: output.counts.ptr.cast(),
                    error,
                },
                scratch.ptr,
                scratch.bytes,
                transport.producer_rows,
                stream,
                false,
            )?;
        } else if let Some(route) = &self.loop_free_route {
            let route_bound = route.route_bound(self.base.generators);
            if u64::from(count) * u64::from(route_bound) > u64::from(transport.producer_rows) {
                return Err("SEGMENT_PACKET_PRODUCER_SIZE".into());
            }
            let kernel = if use_sender_prefilter {
                route
                    .wide_filter
                    .ok_or("SEGMENT_COMPACT_BOUNDARY_WIDE_FILTER_ABI_UNAVAILABLE")?
            } else {
                route.route
            };
            crate::generic_native::checked!(mgbfs_segmented_compact_loop_free_route_v1, unsafe {
                kernel(
                    p.state_bytes,
                    p.elements,
                    self.base.generators,
                    parent.cast(),
                    count,
                    stride,
                    self.base.perms.ptr.cast(),
                    route.generator_by_edge(),
                    route.moves,
                    self.seed,
                    self.bits,
                    p.world,
                    self.rank,
                    p.shards,
                    p.queue_capacity,
                    self.map.ptr.cast(),
                    self.cuts.as_ref().map_or(ptr::null(), |v| v.ptr.cast()),
                    output.records.ptr.cast(),
                    output.counts.ptr.cast(),
                    error,
                    output.states.ptr,
                    scratch.ptr,
                    scratch.bytes,
                    stream,
                )
            })?;
        } else if let Some(packed) = self.pack4 {
            let bitmap = self.bitmap.as_ref().ok_or("BITMAP_PACK4_REQUIRES_BITMAP")?;
            let route = transport
                .config
                .pack4_route
                .ok_or("SEGMENT_PACKET_PACK4_ABI_UNAVAILABLE")?;
            let args = Pack4RouteArgs {
                dictionary: packed.dictionary,
                domain: bitmap.domain,
                parents: parent.cast(),
                permutations: self.base.perms.ptr.cast(),
                count,
                generators: self.base.generators,
                world: p.world,
                source: self.rank,
                shards: p.shards,
                capacity: p.queue_capacity,
                state_bytes: p.state_bytes,
                grouped: 0,
                map: self.map.ptr.cast(),
                records: output.records.ptr.cast(),
                payload: output.states.ptr,
                counts: output.counts.ptr.cast(),
                error,
                owner_page: bitmap.owner_page,
                owner_boundary: bitmap.owner_boundary,
            };
            crate::generic_native::checked!(mgbfs_pack4_compact_route_v1, unsafe {
                route(
                    args,
                    scratch.ptr,
                    scratch.bytes,
                    transport.producer_rows,
                    stream,
                )
            })?;
        } else {
            let (bitmap, domain, page, boundary) = self.bitmap.as_ref().map_or(
                (
                    0,
                    BitmapDeviceDomain {
                        symbols: ptr::null(),
                        counts: ptr::null(),
                        distinct: 0,
                        elements: 0,
                        total: 0,
                    },
                    0,
                    0,
                ),
                |bitmap| (1, bitmap.domain, bitmap.owner_page, bitmap.owner_boundary),
            );
            let word_shard = u32::from(bitmap != 0 && self.strategy == SegmentStrategy::Batch);
            if let Some((call, masks)) = self.bitmap.as_ref().and_then(|bitmap| bitmap.xor.as_ref())
            {
                crate::generic_native::checked!(mgbfs_segmented_compact_route_xor_v1, unsafe {
                    call(
                        bitmap,
                        word_shard,
                        domain,
                        p.state_bytes,
                        self.base.kind,
                        p.elements,
                        self.base.rows,
                        self.base.cols,
                        self.base.generators,
                        parent.cast(),
                        count,
                        stride,
                        self.base.perms.ptr.cast(),
                        self.base.matrices.ptr.cast(),
                        self.base.moduli.ptr.cast(),
                        self.seed,
                        self.bits,
                        p.world,
                        self.rank,
                        p.shards,
                        p.queue_capacity,
                        parent_base,
                        self.map.ptr.cast(),
                        self.cuts.as_ref().map_or(ptr::null(), |v| v.ptr.cast()),
                        output.records.ptr.cast(),
                        output.counts.ptr.cast(),
                        error,
                        output.states.ptr,
                        scratch.ptr,
                        scratch.bytes,
                        stream,
                        page,
                        boundary,
                        transport.producer_rows,
                        masks.ptr.cast(),
                    )
                })?;
            } else {
                let route = transport
                    .config
                    .wide_sender_filter
                    .filter(|_| use_sender_prefilter)
                    .map(|filter| filter.route)
                    .or(transport.config.compact_route)
                    .ok_or("SEGMENT_PACKET_COMPACT_ROUTE_ABI_UNAVAILABLE")?;
                crate::generic_native::checked!(mgbfs_segmented_compact_route_v1, unsafe {
                    route(
                        bitmap,
                        word_shard,
                        domain,
                        p.state_bytes,
                        self.base.kind,
                        p.elements,
                        self.base.rows,
                        self.base.cols,
                        self.base.generators,
                        parent.cast(),
                        count,
                        stride,
                        self.base.perms.ptr.cast(),
                        self.base.matrices.ptr.cast(),
                        self.base.moduli.ptr.cast(),
                        self.seed,
                        self.bits,
                        p.world,
                        self.rank,
                        p.shards,
                        p.queue_capacity,
                        parent_base,
                        self.map.ptr.cast(),
                        self.cuts.as_ref().map_or(ptr::null(), |v| v.ptr.cast()),
                        output.records.ptr.cast(),
                        output.counts.ptr.cast(),
                        error,
                        output.states.ptr,
                        scratch.ptr,
                        scratch.bytes,
                        stream,
                        page,
                        boundary,
                        transport.producer_rows,
                    )
                })?;
            }
        }
        if let Some(timing) = timing {
            timing.end.record(&self.route_stream)?;
        }
        if let Some(diagnostics) = &self.packet_pipeline_timing {
            diagnostics.end_route(slot, stream);
        }
        Ok(())
    }

    fn stage_packet(
        &self,
        transport: &mut PacketRuntime,
        output: &Queue,
        slot: usize,
        destination: u32,
        runs: &[ShardRun],
        total_rows: u32,
        tile_begin: usize,
    ) -> Result<()> {
        let p = &self.plan;
        let first = runs.first().ok_or("SEGMENT_PACKET_EMPTY_RUNS")?;
        if runs.len() as u32 > p.shards.min(p.queue_capacity) {
            return Err("SEGMENT_PACKET_BUFFER_BOUNDS".into());
        }
        // Runs are consecutive nonempty shards in the sorted producer tile. Their
        // records and their SoA state planes form two contiguous source spans.
        let queue = destination as usize * p.shards as usize + first.shard as usize;
        let input = output.slice(queue, tile_begin, p);
        transport.stage_payload(
            slot,
            runs,
            total_rows,
            p.elements,
            p.queue_payload_bytes(),
            input,
        )
    }

    fn count_packet_owner_input(&mut self, shards: &[PacketOwnerShard]) -> Result<()> {
        if self.input_stats_active() {
            let rows = shards
                .iter()
                .map(|input| u64::from(input.rows))
                .sum::<u64>();
            self.input_valid = self
                .input_valid
                .checked_add(rows)
                .ok_or("SEGMENTED_INPUT_STATS_OVERFLOW")?;
        }
        Ok(())
    }

    fn packet_owner_status(&mut self, status: u32, config: PacketConfig) -> PacketResult<()> {
        match status {
            0 => return Ok(()),
            10 if !config.is_local_rank()
                && self.strategy == SegmentStrategy::Batch
                && self.bitmap.is_none()
                && self.nearest.is_none()
                && self.window.is_none()
                && self.ownership.is_none()
                && self.cold_history.is_none() => {}
            10 => return Err(PacketError::Terminal(10)),
            other => return Err(format!("SEGMENTED_OWNER_{other}").into()),
        }

        // No more claims for this layer. An allocation can fail in a replay
        // after earlier lanes read their spans. Retire all owner reads before
        // complete_owner_wave returns the RX credits. Do not block the wire or
        // route streams here: their peers still depend on packet progress.
        crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
            cudaStreamSynchronize(self.base.stream.ptr)
        })?;
        for lane in &self.lanes {
            crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                cudaStreamSynchronize(lane.stream.ptr)
            })?;
        }
        if crate::native_fault::failed() {
            return Err("SEGMENT_PACKET_RESOURCE_OWNER_FAULT".into());
        }
        self.packet_resource = true;
        Ok(())
    }

    fn packet_owner(
        &mut self,
        shards: &[PacketOwnerShard],
        future: u32,
        config: PacketConfig,
    ) -> PacketResult<()> {
        if self.packet_resource {
            return Ok(());
        }
        self.count_packet_owner_input(shards)?;
        let status = self.accept_input(OwnerInputs::Compact { shards, config }, future, None)?;
        self.packet_owner_status(status, config)
    }

    fn transfer_packet(
        &mut self,
        transport: &mut PacketRuntime,
        packet: Packet,
        outgoing: Option<StagedSend>,
        source_owner: &[PacketOwnerShard],
        future: u32,
        stats: &mut PacketLayerStats,
        stop: &impl Fn() -> u32,
    ) -> PacketResult<()> {
        let ctx = self.packet_wire_context(transport.epoch);
        let source = packet.source == ctx.rank;
        transport.submit_wire(ctx, packet, outgoing, 0)?;
        if source && transport.carousel.is_some() {
            // Keep the slot until progress observes NCCL completion and sends ACK.
            return Ok(());
        }
        if !source {
            transport.queue_unpack(ctx, packet, 0, transport.exchange_stream()?)?;
        }
        // Local rows and the outgoing packet occupy independent buffers.
        if source && !source_owner.is_empty() {
            self.packet_owner(source_owner, future, transport.config)?;
        }
        let stream = transport.exchange_stream()?.ptr;
        wait_packet_stream(transport.client()?, stream, stop)?;
        if source {
            transport.finish_rank_link_sample(packet);
        } else {
            if let Some(diagnostics) = &transport.wire_timing {
                diagnostics.collect(false);
            }
            transport.read_incoming(ctx, packet, 0, stats)?;
            self.packet_owner(
                &transport.incoming_owner,
                future,
                transport.remote_owner_config(),
            )?;
        }
        transport.client()?.send(PacketFrame::Ack(packet))?;
        Ok(())
    }

    pub(super) fn connect_packet_control(&mut self) -> Result<()> {
        if let Some(transport) = self
            .packet
            .as_mut()
            .filter(|transport| !transport.config.is_local_rank() && transport.client.is_none())
        {
            let p = &self.plan;
            let endpoint = transport.config.endpoint.ok_or("SEGMENT_PACKET_ENDPOINT")?;
            let client = endpoint.connect(
                self.rank,
                p.world,
                p.shards,
                p.queue_capacity,
                &transport.identity,
                p.compact_receive_slots,
            )?;
            crate::generic_native::checked!(mgbfs_nccl_bind_cancel, unsafe {
                mgbfs_nccl_bind_cancel(
                    self.comm.ptr,
                    Some(packet_cancel),
                    client.terminal_ptr().cast_mut().cast(),
                )
            })?;
            transport.client = Some(client);
        }
        Ok(())
    }

    fn service_source_grant(
        &mut self,
        transport: &mut PacketRuntime,
        future: u32,
        stats: &mut PacketLayerStats,
        stop: &impl Fn() -> u32,
    ) -> PacketResult<bool> {
        if transport.config.is_local_rank() {
            return Ok(false);
        }
        if transport.receive.is_some() {
            return self.service_receive_carousel(transport, future, stats, stop, false);
        }
        let terminal = transport.client()?.terminal_code();
        if terminal != 0 {
            return Err(PacketError::Terminal(terminal));
        }
        transport.flush_expired_csr_packet(self.rank, stats)?;
        let offered = match transport.poll_transmit()? {
            TransmitPoll::Progressed => return Ok(true),
            TransmitPoll::Waiting => return Ok(false),
            TransmitPoll::PollHub(offered) => offered,
        };
        match transport.client()?.next(None) {
            Some(PacketFrame::Grant(packet)) => {
                self.transfer_packet(transport, packet, offered, &[], future, stats, stop)?;
                if packet.source == self.rank {
                    transport.mark_transmit_submitted();
                }
                Ok(true)
            }
            Some(PacketFrame::Abort(code)) => Err(PacketError::Terminal(code)),
            Some(_) => Err("SEGMENT_PACKET_UNEXPECTED_SOURCE_FRAME".into()),
            None => Ok(false),
        }
    }

    fn wait_for_transmit_room(
        &mut self,
        transport: &mut PacketRuntime,
        limit: usize,
        future: u32,
        stats: &mut PacketLayerStats,
        stop: &impl Fn() -> u32,
    ) -> PacketResult<()> {
        while transport
            .carousel
            .as_ref()
            .is_some_and(|ring| ring.queue.len() >= limit)
        {
            check_packet_stop(stop)?;
            if !self.service_source_grant(transport, future, stats, stop)? {
                self.observe_packet_wait(PipelineWait::TxCapacity, || {
                    std::thread::sleep(Duration::from_micros(50))
                });
            }
        }
        Ok(())
    }

    fn wait_for_source_route(
        &mut self,
        transport: &mut PacketRuntime,
        slot: usize,
        future: u32,
        stats: &mut PacketLayerStats,
        stop: &impl Fn() -> u32,
        progress_during_route: bool,
    ) -> PacketResult<()> {
        let stream = self.route_stream.ptr;
        if !progress_during_route {
            self.observe_packet_wait(PipelineWait::SourceReady, || {
                crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                    cudaStreamSynchronize(stream)
                })
            })?;
            return Ok(());
        }
        let started = std::time::Instant::now();
        loop {
            check_packet_stop(stop)?;
            let ready = if let Some(prefetch) = &transport.route_prefetch {
                prefetch.ready[slot].is_ready()?
            } else {
                match unsafe { cudaStreamQuery(stream) } {
                    0 => true,
                    600 => false,
                    status => return Err(format!("SEGMENT_PACKET_ROUTE_STATUS_{status}").into()),
                }
            };
            if ready {
                break;
            }
            let elapsed = started.elapsed();
            if elapsed >= PACKET_TIMEOUT {
                return Err("SEGMENT_PACKET_ROUTE_TIMEOUT".into());
            }
            if !self.service_source_grant(transport, future, stats, stop)? {
                self.observe_packet_wait(PipelineWait::SourceReady, || {
                    if elapsed < std::time::Duration::from_micros(100) {
                        std::thread::yield_now();
                    } else {
                        std::thread::sleep(std::time::Duration::from_micros(50));
                    }
                });
            }
        }
        // Even short kernels give an incoming grant a chance to progress.
        self.service_source_grant(transport, future, stats, stop)?;
        Ok(())
    }

    fn copy_route_metadata(
        &self,
        transport: &PacketRuntime,
        slot: usize,
        metadata: *mut u32,
        words: usize,
    ) -> Result<()> {
        crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
            cudaMemcpyAsync(
                metadata.cast(),
                self.send[slot].counts.ptr,
                words * std::mem::size_of::<u32>(),
                2,
                self.route_stream.ptr,
            )
        })?;
        if let Some(prefetch) = &transport.route_prefetch {
            prefetch.ready[slot].record(&self.route_stream)?;
        }
        Ok(())
    }

    fn deliver_packet_route(
        &mut self,
        transport: &mut PacketRuntime,
        p: &Plan,
        slot: usize,
        local: std::ops::Range<usize>,
        spans: &[RouteSpan],
        local_owner: &mut Vec<PacketOwnerShard>,
        runs: &mut Vec<ShardRun>,
        mut packet_ends: Option<&mut Vec<u32>>,
        sequence: &mut u64,
        future: u32,
        overlap_local_owner: bool,
        stats_on: bool,
        stats: &mut PacketLayerStats,
        stop: &impl Fn() -> u32,
    ) -> PacketResult<()> {
        let local_end = local.end;
        let local_start = local.start;
        let rank = self.rank;
        for span in &spans[local_start..local_end] {
            let bucket = span.queue as usize;
            if stats_on {
                stats.received[bucket] += u64::from(span.rows);
            }
            stats.max_received_bucket = stats.max_received_bucket.max(span.rows);
            let queue = self.send[slot].slice(bucket, span.tile_begin as usize, p);
            local_owner.push(PacketOwnerShard {
                shard: (span.queue % p.shards) as usize,
                queue,
                rows: span.rows,
                byte_wire: false,
            });
        }
        let mut packed_tile = false;
        let mut peers = spans;
        while let Some(first) = peers.first() {
            let destination = first.queue / p.shards;
            let end = peers.partition_point(|span| span.queue / p.shards == destination);
            let (mut peer, remaining) = peers.split_at(end);
            peers = remaining;
            if destination == rank {
                continue;
            }
            if transport.config.is_local_rank() {
                return Err("DENSE_LOCAL_DIRECT_RANK_REMOTE_DESTINATION".into());
            }
            let last = peer.last().ok_or("SEGMENT_PACKET_EMPTY_PEER")?;
            let destination_rows = last.tile_begin + last.rows - first.tile_begin;
            if destination_rows > p.queue_capacity {
                transport.split_destination_windows = transport
                    .split_destination_windows
                    .checked_add(1)
                    .ok_or("SEGMENT_PACKET_COUNTER_OVERFLOW")?;
            }
            // Each credit bounds one send window. Keep a successfully routed
            // tile when a peer needs multiple windows; replay is only needed if
            // an individual shard could not fit during routing.
            while let Some(first) = peer.first() {
                let tile_begin = first.tile_begin;
                let (used, rows) = packet_window(peer, p.shards, p.queue_capacity, runs);
                if let Some(ends) = packet_ends.as_mut() {
                    // This is the actual partition into credit windows, including
                    // multi-packet peers. Each active queue is emitted just once.
                    ends.push(peer[used - 1].queue);
                }
                peer = &peer[used..];
                let outgoing = Packet {
                    depth: transport.epoch,
                    sequence: *sequence,
                    source: self.rank,
                    destination,
                    descriptors: runs.len() as u32,
                    rows,
                };
                *sequence = sequence
                    .checked_add(1)
                    .ok_or("SEGMENT_PACKET_SEQUENCE_OVERFLOW")?;
                let slots = transport.tx.len();
                self.wait_for_transmit_room(transport, slots, future, stats, stop)?;
                let transmit_slot = transport.carousel.as_ref().map_or(0, |ring| ring.next_slot);
                self.stage_packet(
                    transport,
                    &self.send[slot],
                    transmit_slot,
                    destination,
                    runs,
                    rows,
                    tile_begin as usize,
                )?;
                let staged = StagedSend {
                    packet: outgoing,
                    slot: transmit_slot,
                };
                if transport.carousel.is_some() {
                    transport.enqueue_transmit(staged)?;
                    packed_tile = true;
                    self.service_source_grant(transport, future, stats, stop)?;
                    continue;
                }
                if !overlap_local_owner && !local_owner.is_empty() {
                    self.packet_owner(local_owner, future, transport.config)?;
                    local_owner.clear();
                }
                transport.client()?.send(PacketFrame::Offer(outgoing))?;
                let grant_deadline = Instant::now() + PACKET_TIMEOUT;
                loop {
                    check_packet_stop(stop)?;
                    let remaining =
                        grant_deadline.saturating_duration_since(std::time::Instant::now());
                    if remaining.is_zero() {
                        return Err("SEGMENT_PACKET_WAIT_TIMEOUT".into());
                    }
                    let client = transport.client()?;
                    let Some(frame) = self.observe_packet_wait(PipelineWait::TxCapacity, || {
                        client.next(Some(remaining.min(std::time::Duration::from_millis(10))))
                    }) else {
                        continue;
                    };
                    match frame {
                        PacketFrame::Grant(packet) => {
                            self.transfer_packet(
                                transport,
                                packet,
                                Some(staged),
                                local_owner,
                                future,
                                stats,
                                stop,
                            )?;
                            // Send completion is local. TCP orders its ACK before the next offer.
                            if packet == outgoing {
                                local_owner.clear();
                                break;
                            }
                        }
                        PacketFrame::Abort(code) => return Err(PacketError::Terminal(code)),
                        _ => return Err("SEGMENT_PACKET_UNEXPECTED_PENDING_FRAME".into()),
                    }
                }
            }
        }
        if packed_tile {
            // Route reuse waits for all reads from this tile on the pack stream.
            let (event, pack) = transport.source_read_event(slot)?;
            event.record(pack)?;
        }
        if !local_owner.is_empty() {
            if transport.receive.is_some() {
                self.accept_local_leases(transport, slot, local_owner, future, stats, stop)?;
            } else {
                self.packet_owner(local_owner, future, transport.config)?;
            }
        }
        Ok(())
    }

    fn finish_packet_layer(
        &mut self,
        transport: &mut PacketRuntime,
        future: u32,
        mut stats: PacketLayerStats,
        donor_ready: Option<&PacketEvent>,
        stop: &impl Fn() -> u32,
    ) -> PacketResult<PacketLayerStats> {
        if transport.config.is_local_rank() {
            // The local owner waves have drained. A stop before commit leaves
            // the next bank private and does not invalidate a communicator.
            check_packet_stop(stop)?;
            return Ok(stats);
        }
        self.wait_for_transmit_room(transport, 1, future, &mut stats, stop)?;
        // Parent transfers do not hold a hub credit. Even a donor that sent
        // no candidate packets must finish reading its staging arena before Seal.
        if let Some(ready) = donor_ready {
            wait_packet_completion(transport.client()?, stop, || ready.is_ready())?;
        }
        // All local generation, packing and sends are complete here. The
        // remaining epoch time exposes owner/credit drain and peer waiting.
        stats.pipeline_source_ns = stats.pipeline_started.map_or(0, timing::elapsed_ns);
        let epoch = transport.epoch;
        transport.client()?.send(PacketFrame::Seal(epoch))?;
        if transport.receive.is_some() {
            return self.finish_receive_carousel(transport, future, stats, stop);
        }
        loop {
            let client = transport.client()?;
            match self.observe_packet_wait(PipelineWait::Sealed, || client.next_after_seal()) {
                PacketFrame::Grant(packet) => {
                    self.transfer_packet(transport, packet, None, &[], future, &mut stats, &|| 0)?
                }
                PacketFrame::Commit(depth) if depth == transport.epoch => {
                    self.note_sync(|counts| counts.packet_hub_layer_commits += 1);
                    return Ok(stats);
                }
                PacketFrame::Abort(code) => return Err(PacketError::Terminal(code)),
                _ => return Err("SEGMENT_PACKET_UNEXPECTED_SEALED_FRAME".into()),
            }
        }
    }

    fn advance_packets_inner(
        &mut self,
        transport: &mut PacketRuntime,
        work: &[Range],
        future: u32,
        batch: &mut u32,
        stats_on: bool,
        scratch: &mut PacketSourceScratch,
        generation: Option<&GenerationStaging>,
        incoming: Option<BorrowedRange>,
        stop: &impl Fn() -> u32,
        pipeline_started: Option<Instant>,
    ) -> PacketResult<PacketLayerStats> {
        let p = self.plan.clone();
        let queues = p.world * p.shards;
        let queue_count = queues as usize;
        let metadata_words = queue_count + PACKET_ROUTE_STATUS_WORDS
            + transport.prefilter_peer_words(p.world);
        let overlap_local_owner =
            std::env::var("MGBFS_SEGMENT_PACKET_OVERLAP_LOCAL").as_deref() != Ok("0");
        // Capacity enables locality sampling on every layer. The event covers
        // this epoch only on ranks participating in its parent exchange.
        let borrowed = generation.and_then(|staging| staging.buffer.as_ref());
        let parent_ready = generation.and_then(|staging| {
            staging.ready.as_ref().filter(|_| {
                let rank = self.rank as usize;
                staging
                    .pending_transfers
                    .iter()
                    .any(|transfer| transfer.source == rank || transfer.helper == rank)
            })
        });
        // Receive progress can overlap a route on the existing slot. Incoming
        // transfers and owner work do not touch the producer's pinned metadata.
        let ordinary_route_progress = transport.route_receive_progress;
        let PacketSourceScratch {
            pageable_metadata,
            spans,
            local_owner,
            runs,
        } = scratch;
        let primary_metadata = if let Some(pinned) = &transport.route_metadata {
            pinned.ptr
        } else {
            pageable_metadata.resize(metadata_words, 0u32);
            pageable_metadata.as_mut_ptr()
        };
        let metadata = [
            primary_metadata,
            transport
                .route_prefetch
                .as_ref()
                .map_or(primary_metadata, |prefetch| prefetch.alternate_metadata.ptr),
        ];
        let eager_route = transport.route_prefetch.is_some();
        let has_local_work = !work.is_empty();
        let longest_range = if self.generation_rates.is_empty() {
            0
        } else {
            work.iter()
                .map(|range| range.end - range.begin)
                .max()
                .or_else(|| incoming.map(|incoming| incoming.range.end - incoming.range.begin))
                .unwrap_or(0)
        };
        local_owner.clear();
        let mut stats = PacketLayerStats::default();
        stats.pipeline_started = pipeline_started;
        if stats_on {
            stats.sent = vec![0; queue_count];
            stats.received = vec![0; queue_count];
        }
        let route_generators = if transport.config.product_rank_route.is_some() {
            self.bitmap
                .as_ref()
                .and_then(|bitmap| bitmap.product_program.as_ref())
                .ok_or("BITMAP_PRODUCT_RANK_PROGRAM_MISSING")?
                .1
        } else {
            self.base.generators
        };
        let route_bound = self
            .loop_free_route
            .as_ref()
            .map_or(route_generators, |route| {
                route.route_bound(route_generators)
            });
        let auto = transport.auto_prefilter.is_some();
        let wide_sender_filter = transport.config.wide_sender_filter_enabled();
        let fixed_filter =
            (transport.config.rank_prefilter_enabled() || wide_sender_filter) && !auto;
        let dense_owner_sampling =
            self.dense_owner_adaptation_enabled && generation.is_none() && incoming.is_none();
        // Owner calibration slots remain on the unfiltered incumbent.
        let mut rate_sample_valid = true;
        let mut full_samples = match work {
            [range] if dense_owner_sampling && rate_sample_valid => {
                FullTileRouteSamples::new(range.begin, range.end, *batch)
            }
            _ => None,
        };
        let sample_diagnostics = full_samples.is_some()
            && self
                .packet_pipeline_timing
                .as_ref()
                .is_some_and(PipelineTiming::can_sample_routes);
        let timing = if rate_sample_valid
            && !sample_diagnostics
            && longest_range.min(u64::from(*batch)) >= MIN_GENERATION_TIMED_PARENTS
        {
            Some(RouteTiming::new(self.send[0].states.device)?)
        } else {
            None
        };
        let imported = if let Some(incoming) = incoming.as_ref() {
            let buffer = borrowed.ok_or("SEGMENT_PACKET_BORROWED_PARENT_STAGING")?;
            Some((
                &incoming.range,
                Some(ReceivedGeneration {
                    buffer,
                    rank_owner: incoming.rank_owner,
                }),
            ))
        } else {
            None
        };
        let mut sequence = 0u64;
        let mut route_winners = 0u64;
        let mut packet_ends = Vec::new();
        'ranges: for (range, received) in imported
            .filter(|_| parent_ready.is_none())
            .into_iter()
            .chain(work.iter().map(|range| (range, None)))
            .chain(imported.filter(|_| parent_ready.is_some()))
        {
            let borrowed_ready = parent_ready.filter(|_| received.is_some());
            if let Some(ready) = borrowed_ready {
                if transport.route_metadata.is_some() {
                    ready.wait_on(&self.route_stream)?;
                } else {
                    // Pageable route readback can block the host while enqueueing
                    // the copy. Stay abort-aware until the peer transfer finishes.
                    wait_packet_completion(transport.client()?, stop, || ready.is_ready())?;
                }
            }
            // A route waiting on its peer must stay cancellable even on TX1/RX1.
            let progress_during_route = ordinary_route_progress || borrowed_ready.is_some();
            let mut source = SourcePhase {
                rank: self.rank,
                world: p.world,
                shards: p.shards,
                source_depth: self.depth,
                depth: self.depth.saturating_add(1),
                epoch: transport.epoch,
                batch: *batch,
                begin: range.begin,
                end: range.end,
                shard: range.shard,
                segment: range.segment,
                bank: range.bank,
                borrowed: received.is_some(),
            };
            if let Some(dispatch) = &transport.product_launch {
                dispatch.reset(source, false);
            }
            if let Some(auto) = &mut transport.auto_prefilter {
                auto.begin_range(source);
            }
            let mut cursor = range.begin;
            let mut prefetched: Option<(usize, FilterChoice)> = None;
            while cursor < range.end {
                // Only a source that has not sealed can stop a layer. Once the hub
                // commits, every rank must complete its boundary collective.
                check_packet_stop(stop)?;
                if !transport.config.is_local_rank() && !progress_during_route {
                    while self.service_source_grant(transport, future, &mut stats, stop)? {}
                }
                // No fresh work once our private layer is unusable. A pending
                // route must still retire its metadata and source references.
                // Delegation requires servicing the scheduled parent transfer.
                if self.packet_resource && prefetched.is_none() && generation.is_none() {
                    break 'ranges;
                }
                let previous_prefetch = prefetched.take();
                // A borrowed hash row has the same route cost. A borrowed
                // Dense ID omits selection and cannot calibrate resident work.
                let expected_sample = longest_range.min(u64::from(*batch));
                let timer = if rate_sample_valid
                    && full_samples.is_none()
                    && stats.route_sample_parents == 0
                    && (received.is_none()
                        || (!has_local_work
                            && received.is_some_and(|parents| parents.rank_owner.is_none())))
                    && previous_prefetch.is_none()
                    && expected_sample >= MIN_GENERATION_TIMED_PARENTS
                    && range.end - cursor >= expected_sample
                {
                    timing.as_ref()
                } else {
                    None
                };
                let parents = (range.end - cursor).min(u64::from(*batch));
                let next_cursor = cursor + parents;
                let sample = full_samples
                    .as_ref()
                    .and_then(|samples| samples.index(cursor));
                let next_sample_timing = full_samples
                    .as_ref()
                    .and_then(|samples| samples.index(next_cursor))
                    .and(timing.as_ref());
                let (slot, choice) = match previous_prefetch {
                    Some(prefetch) => prefetch,
                    None => {
                        let choice = transport.choose_sender_filter(
                            fixed_filter,
                            cursor,
                            range.end,
                            *batch,
                            timer.is_some(),
                            full_samples.as_ref(),
                        );
                        self.start_packet_route_from(
                            transport,
                            0,
                            *range,
                            cursor,
                            *batch,
                            received,
                            timer.or(sample.and(timing.as_ref())),
                            full_samples.as_ref(),
                            choice,
                            future,
                        )?;
                        (0, choice)
                    }
                };
                let filtered = choice.filtered;
                if previous_prefetch.is_none() || !eager_route {
                    self.copy_route_metadata(transport,slot,metadata[slot],
                        transport.source_metadata_words(&p,choice))?;
                }
                let next_slot = 1 - slot;
                let issue_next = next_cursor < range.end && !self.packet_resource;
                let mut next_choice = FilterChoice::default();
                if eager_route && issue_next {
                    // Both tiles read the immutable current frontier. Queue the alternate
                    // copy before the host consumes this tile. Its event covers only
                    // this tile's metadata.
                    next_choice = transport.choose_sender_filter(
                        fixed_filter,
                        next_cursor,
                        range.end,
                        *batch,
                        false,
                        full_samples.as_ref(),
                    );
                    self.start_packet_route_from(
                        transport,
                        next_slot,
                        *range,
                        next_cursor,
                        *batch,
                        received,
                        next_sample_timing,
                        full_samples.as_ref(),
                        next_choice,
                        future,
                    )?;
                    self.copy_route_metadata(
                        transport,
                        next_slot,
                        metadata[next_slot],
                        transport.source_metadata_words(&p,next_choice),
                    )?;
                }
                self.wait_for_source_route(
                    transport,
                    slot,
                    future,
                    &mut stats,
                    stop,
                    progress_during_route,
                )?;
                // Metadata readiness follows the timed route on this same slot.
                let diagnostic_route_ns = self
                    .packet_pipeline_timing
                    .as_ref()
                    .and_then(|diagnostics| diagnostics.collect_route(slot));
                let published =
                    unsafe { std::slice::from_raw_parts(metadata[slot], transport.source_metadata_words(&p,choice)) };
                let (counts, errors) = published.split_at(queue_count);
                let claimed = !filtered
                    && transport
                        .product_launch
                        .as_ref()
                        .is_some_and(|d| d.claimed(slot));
                let peer_removed = if transport.peer_evidence(choice,p.world) {
                    Some(&errors[PACKET_ROUTE_STATUS_WORDS..])
                } else { None };
                let (regeneration_error, legacy_removed, local_winners) = if filtered {
                    (0, errors[1], 0)
                } else if claimed {
                    (0, 0, errors[1])
                } else {
                    (errors[1], 0, 0)
                };
                match crate::segmented_history::classify_route_and_regeneration(
                    errors[0],
                    regeneration_error,
                ) {
                    0 => {}
                    1 if claimed => return Err("SEGMENT_PACKET_DIRECT_UNEXPECTED_RETRY".into()),
                    1 if *batch > 1 => {
                        *batch = (*batch / 2).max(1);
                        source.batch = *batch;
                        source.begin = cursor;
                        if let Some(dispatch) = &transport.product_launch {
                            dispatch.reset(source, true);
                        }
                        if let Some(auto) = &mut transport.auto_prefilter {
                            auto.begin_range(source);
                        }
                        self.queue_batch_ceiling = self.queue_batch_ceiling.min(*batch);
                        self.source_retries += 1;
                        if dense_owner_sampling {
                            // Earlier timings and the speculative alternate
                            // no longer represent this layer's tile geometry.
                            rate_sample_valid = false;
                            full_samples = None;
                            stats.generation_rate = 0;
                            stats.route_sample_parents = 0;
                        }
                        // Drop the speculative alternate tile. Re-routing is ordered
                        // behind both copies on the same stream and nothing was offered.
                        continue;
                    }
                    status => return Err(format!("SEGMENTED_ROUTE_{status}").into()),
                }
                let removed=if let Some(peers)=peer_removed {
                    peer_removed_total(peers,p.world,self.rank,legacy_removed)?
                } else { legacy_removed };
                if let Some(timing) = timer {
                    let elapsed = timing.elapsed_ns()?;
                    stats.generation_rate = generation_rate_sample(elapsed, parents);
                    stats.route_sample_parents = parents;
                }
                if let Some((index, samples)) = sample.zip(full_samples.as_mut()) {
                    let elapsed = if sample_diagnostics {
                        diagnostic_route_ns
                    } else {
                        timing.as_ref().and_then(|timing| timing.elapsed_ns().ok())
                    };
                    samples.record(index, elapsed);
                }
                let bounded_rows = parents * u64::from(route_bound);
                let upper = bounded_rows.min(u64::from(p.queue_capacity)) as u32;
                spans.clear();
                let (produced, max_bucket) = read_route_counts(counts, upper, spans)?;
                if let Some(peers)=peer_removed {
                    validate_peer_removal_support(peers,p.shards,spans)?;
                }
                let attempted = parents * u64::from(route_generators);
                let generated = u64::from(produced) + u64::from(removed);
                let within_contract = if self.loop_free_route.is_some() {
                    // Inactive slots never enter a span or contribute to the filter count.
                    generated <= bounded_rows
                } else {
                    generated == attempted
                };
                if produced > transport.producer_rows || !within_contract {
                    return Err("SEGMENT_PACKET_PRODUCER_COUNT".into());
                }
                if peer_removed.is_some() {
                    transport.peer_sampled_waves=transport.peer_sampled_waves
                        .checked_add(1).ok_or("SEGMENT_PACKET_COUNTER_OVERFLOW")?;
                    transport.peer_sampled_removed=transport.peer_sampled_removed
                        .checked_add(u64::from(removed)).ok_or("SEGMENT_PACKET_COUNTER_OVERFLOW")?;
                }
                if let Some(dispatch) = &transport.product_launch {
                    let unissued = if eager_route && issue_next {
                        next_cursor.saturating_add(u64::from(*batch))
                    } else {
                        next_cursor
                    };
                    let full = range.end.saturating_sub(unissued) / u64::from(*batch);
                    let reserved = full_samples.as_ref().map_or(0, |s| s.remaining(unissued));
                    dispatch.observe(
                        slot,
                        parents as u32,
                        full.saturating_sub(reserved),
                        eager_route,
                    )?;
                }
                if transport.config.rank_action.is_some() {
                    transport.rank_route_candidates = transport
                        .rank_route_candidates
                        .checked_add(attempted)
                        .ok_or("SEGMENT_PACKET_COUNTER_OVERFLOW")?;
                    transport.rank_prefilter_removed = transport
                        .rank_prefilter_removed
                        .checked_add(u64::from(removed))
                        .ok_or("SEGMENT_PACKET_COUNTER_OVERFLOW")?;
                }
                if wide_sender_filter {
                    transport.wide_sender_filter_removed = transport
                        .wide_sender_filter_removed
                        .checked_add(u64::from(removed))
                        .ok_or("SEGMENT_PACKET_COUNTER_OVERFLOW")?;
                }
                if transport.route_lookahead && issue_next {
                    if !eager_route {
                        next_choice = transport.choose_sender_filter(
                            fixed_filter,
                            next_cursor,
                            range.end,
                            *batch,
                            false,
                            full_samples.as_ref(),
                        );
                        self.start_packet_route_from(
                            transport,
                            next_slot,
                            *range,
                            next_cursor,
                            *batch,
                            received,
                            next_sample_timing,
                            full_samples.as_ref(),
                            next_choice,
                            future,
                        )?;
                    }
                    prefetched = Some((next_slot, next_choice));
                    self.prefetched_chunks += 1;
                }
                stats.max_bucket = stats.max_bucket.max(max_bucket);
                // parents is bounded by the u32 source batch.
                stats.peak_parents_per_wave = stats.peak_parents_per_wave.max(parents as u32);
                stats.candidates = stats.candidates.saturating_add(u64::from(produced));
                stats.parents = stats
                    .parents
                    .checked_add(parents)
                    .ok_or("SEGMENT_PACKET_COUNTER_OVERFLOW")?;
                stats.waves = stats
                    .waves
                    .checked_add(1)
                    .ok_or("SEGMENT_PACKET_COUNTER_OVERFLOW")?;
                local_owner.clear();
                if stats_on {
                    for span in spans.iter() {
                        stats.sent[span.queue as usize] += u64::from(span.rows);
                    }
                }
                let rank = self.rank;
                let local_start = spans.partition_point(|span| span.queue / p.shards < rank);
                let local_end = spans.partition_point(|span| span.queue / p.shards <= rank);
                if borrowed.is_some() && received.is_none() {
                    let begin = spans
                        .get(local_start)
                        .map_or(produced, |span| span.tile_begin);
                    let end = spans
                        .get(local_end)
                        .map_or(produced, |span| span.tile_begin);
                    let local = u64::from(end - begin);
                    let sample = &mut stats.generation_route;
                    sample.parents += parents;
                    sample.local = sample.local.saturating_add(local);
                    sample.remote = sample.remote.saturating_add(u64::from(produced) - local);
                }
                if auto && filtered {
                    stats.rank_prefilter.filtered_waves += 1;
                    if !choice.sampled() {
                        stats.rank_prefilter.policy_filter_used = true;
                        stats.rank_prefilter.policy_removed_rows += u64::from(removed);
                    }
                }
                let local_rows = spans[local_start..local_end]
                    .iter()
                    .map(|span| u64::from(span.rows))
                    .sum::<u64>();
                let local_range = if claimed {
                    if u64::from(local_winners) > local_rows {
                        return Err("SEGMENT_PACKET_DIRECT_WINNERS".into());
                    }
                    route_winners = route_winners
                        .checked_add(u64::from(local_winners))
                        .ok_or("SEGMENT_PACKET_DIRECT_COUNTER_OVERFLOW")?;
                    for span in &spans[local_start..local_end] {
                        if stats_on {
                            stats.received[span.queue as usize] += u64::from(span.rows);
                        }
                        stats.max_received_bucket = stats.max_received_bucket.max(span.rows);
                    }
                    // Preserve remote descriptor offsets and traffic. Only
                    // suppress the owner read of the unstored local span.
                    local_start..local_start
                } else {
                    local_start..local_end
                };
                let first_sequence = sequence;
                packet_ends.clear();
                let trace = !filtered
                    && transport
                        .product_launch
                        .as_ref()
                        .is_some_and(|d| d.trace_packets(slot));
                self.deliver_packet_route(
                    transport,
                    &p,
                    slot,
                    local_range,
                    spans,
                    local_owner,
                    runs,
                    trace.then_some(&mut packet_ends),
                    &mut sequence,
                    future,
                    overlap_local_owner,
                    stats_on,
                    &mut stats,
                    stop,
                )?;
                let last = transport.outstanding_tail(first_sequence, sequence);
                transport.observe_sender_filter(
                    choice, spans, rank, p.shards, local_rows, removed, peer_removed, last,
                );
                if let Some(dispatch) = transport.product_launch.as_ref().filter(|_| !filtered) {
                    if dispatch.delivered(
                        slot,
                        local_rows,
                        local_winners,
                        &packet_ends,
                        spans,
                        last,
                    ) {
                        if let Some(auto) = &mut transport.auto_prefilter {
                            auto.invalidate_control();
                        }
                    }
                }
                cursor = next_cursor;
            }
        }
        if let Some((rate, parents)) = full_samples.and_then(FullTileRouteSamples::rate) {
            stats.generation_rate = rate;
            stats.route_sample_parents = parents;
        }
        let result = self.finish_packet_layer(
            transport,
            future,
            stats,
            parent_ready.filter(|_| incoming.is_none()),
            stop,
        )?;
        // RX may have claimed duplicates concurrently but its count was
        // independent. Publish their disjoint union once all readers retired.
        if route_winners != 0 {
            let started = Instant::now();
            let bank = future as usize;
            let seg = &mut self.segments[0][0];
            let total = seg.banks[bank]
                .checked_add(route_winners)
                .ok_or("SEGMENT_PACKET_DIRECT_TOTAL_OVERFLOW")?;
            let bitmap = self.bitmap.as_ref().ok_or("SEGMENT_PACKET_DIRECT_BITMAP")?;
            if total > bitmap.owner_len || self.bank_totals[bank] != seg.banks[bank] {
                return Err("SEGMENT_PACKET_DIRECT_COUNT_CONFLICT".into());
            }
            crate::generic_native::checked!(cudaMemcpy, unsafe {
                cudaMemcpy(
                    seg.counts.at::<c_void>(bank * 8),
                    (&total as *const u64).cast(),
                    8,
                    1,
                )
            })?;
            seg.banks[bank] = total;
            self.bank_totals[bank] = total;
            let live = self.bank_totals.iter().try_fold(0u64, |a, &v| {
                a.checked_add(v).ok_or("SEGMENTED_LIVE_COUNT_OVERFLOW")
            })?;
            self.peak_live_rows = self.peak_live_rows.max(live);
            if let Some(dispatch) = &transport.product_launch {
                dispatch.note_publication(started);
            }
        }
        Ok(result)
    }

    pub(super) fn advance_packets(
        &mut self,
        work: &[Range],
        future: u32,
        batch: &mut u32,
        stats: bool,
        stop: &impl Fn() -> u32,
        pipeline_started: Option<Instant>,
    ) -> Result<std::result::Result<PacketLayerStats, u32>> {
        let timing_started = self.packet_pipeline_timing.as_ref().map(|_| Instant::now());
        let wire_overlap_before = timing_started.and_then(|_| {
            self.packet
                .as_ref()?
                .receive
                .as_ref()
                .map(|ring| ring.overlap_wire)
        });
        let mut staging = self.generation_staging.take();
        let mut link_timing = None;
        // Explicit adjacency is held by the source owner. There is no
        // implicit generator or parent work donation for this packet source.
        let explicit_csr = self
            .packet
            .as_ref()
            .is_some_and(|packet| packet.config.csr_rank_route.is_some());
        let transfer = if explicit_csr {
            Ok(None)
        } else {
            self.prepare_generation_transfer(work, staging.as_mut(), &mut link_timing)
        };
        let Some(mut transport) = self.packet.take() else {
            self.generation_staging = staging;
            return Err("SEGMENT_PACKET_CONFIG_MISSING".into());
        };
        let mut scratch = std::mem::take(&mut transport.source_scratch);
        let mut csr = transport.csr.take();
        let execution = transfer.map_err(PacketError::Failure).and_then(|transfer| {
            let (retained, incoming) = transfer
                .as_ref()
                .map_or((work, None), |(ranges, incoming)| {
                    (ranges.as_slice(), *incoming)
                });
            let mut layer = if explicit_csr {
                self.advance_csr_packets(
                    &mut transport,
                    csr.as_mut().ok_or("CSR_PACKET_PRODUCER_MISSING")?,
                    retained,
                    future,
                    stats,
                    &mut scratch,
                    stop,
                )?
            } else {
                self.advance_packets_inner(
                    &mut transport,
                    retained,
                    future,
                    batch,
                    stats,
                    &mut scratch,
                    staging.as_ref(),
                    incoming,
                    stop,
                    pipeline_started,
                )?
            };
            layer.pipeline_wall_ns = layer.pipeline_started.map_or(0, timing::elapsed_ns);
            if let (Some(diagnostics), Some(started)) =
                (&self.packet_pipeline_timing, timing_started)
            {
                let overlap = wire_overlap_before.and_then(|before| {
                    transport
                        .receive
                        .as_ref()
                        .map(|ring| ring.overlap_wire.saturating_sub(before))
                });
                layer.pipeline_timing = Some(diagnostics.receipt(
                    timing::elapsed_ns(started),
                    transport.wire_timing.as_ref(),
                    overlap,
                ));
            }
            // The donor has completed the parent send before Seal.
            // Profiling is best effort after Commit, so it cannot reject this layer.
            if let Some(timing) = link_timing.as_ref() {
                layer.generation_transfer_ns = timing.elapsed_ns().unwrap_or(0);
            }
            if let Some(staging) = &mut staging {
                // Keep the age of the last real rate/locality observation.
                // Tiny tiles must not renew it for automatic transfer.
                staging.local_route_sample = if layer.generation_rate == 0 {
                    0
                } else {
                    layer.generation_route.encode(self.plan.world)
                };
            }
            Ok(layer)
        });
        transport.source_scratch = scratch;
        // Keep both pinned allocations and the reusable device tile alive
        // while either route stream cleanup or cancellation can reference them.
        transport.csr = csr;
        if execution.is_err() {
            // The draft has no offer. Abort/drain protects its device storage.
            transport.csr_batch = None;
        }
        self.remote_records_sent = transport.sent_rows;
        if execution.is_ok() {
            transport.epoch += 1;
        }
        if transport.config.is_local_rank() {
            self.packet = Some(transport);
            self.generation_staging = staging;
            if execution.is_err() {
                self.quiesce()?;
            }
            return match execution {
                Ok(stats) => Ok(Ok(stats)),
                Err(PacketError::Terminal(code)) if packet_prefix_stop(code) => Ok(Err(code)),
                Err(PacketError::Terminal(code)) => Err(format!("SEGMENTED_OWNER_{code}")),
                Err(PacketError::Failure(error)) => Err(error),
            };
        }
        let mut terminal = transport
            .client
            .as_ref()
            .map_or(0, PacketClient::terminal_code);
        if execution.is_err() {
            if let Some(client) = &mut transport.client {
                if terminal == 0 {
                    let code = if let Err(PacketError::Terminal(code)) = execution.as_ref() {
                        *code
                    } else {
                        REMOTE_FAILURE
                    };
                    let _ = client.send(PacketFrame::Fail(code));
                    if packet_prefix_stop(code) {
                        let deadline =
                            std::time::Instant::now() + std::time::Duration::from_secs(2);
                        while client.terminal_code() == 0 && std::time::Instant::now() < deadline {
                            std::thread::sleep(std::time::Duration::from_millis(1));
                        }
                    }
                }
                terminal = client.terminal_code();
            }
            self.comm.abort_once();
            // Both single-slot exchanges and carousels can still reference
            // producer buffers when a stop interrupts packet progress.
            let exchange = transport.drain_device_consumers();
            let route = crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                cudaStreamSynchronize(self.route_stream.ptr)
            });
            if let Err(error) = exchange.and(route) {
                self.packet = Some(transport);
                self.generation_staging = staging;
                return Err(error);
            }
        }
        self.packet = Some(transport);
        self.generation_staging = staging;
        match execution {
            Ok(stats) => Ok(Ok(stats)),
            Err(_) if packet_prefix_stop(terminal) => Ok(Err(terminal)),
            Err(PacketError::Terminal(code)) if packet_prefix_stop(code) => Err(format!(
                "SEGMENT_PACKET_PREFIX_STOP_UNCONFIRMED request={code} hub={terminal}"
            )),
            Err(PacketError::Terminal(code)) => {
                Err(format!("SEGMENT_PACKET_REMOTE_FAILURE_{code}"))
            }
            Err(PacketError::Failure(error)) => Err(error),
        }
    }
}
