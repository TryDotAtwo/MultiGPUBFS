//! Adapter from a completed Dense frontier readback to compact ranked routing.

use super::{
    check_packet_stop, cudaMemcpyAsync, cudaMemsetAsync, read_route_counts, DenseAdjacentRankArgs,
    DenseWeightedAdjacentRouteFn, PacketLayerStats, PacketResult, PacketRuntime,
    PacketSourceScratch, PinnedStatus, Range, RawBuffer, SegmentedDistributedBfs,
    PACKET_ROUTE_STATUS_BYTES, PACKET_ROUTE_STATUS_WORDS,
};
use crate::permutation_bitmap::BitmapOwnerIntervals;
use crate::segmented_distributed_native::WEIGHTED_RANK_INTERVAL_LAYOUT;
use mgbfs_core::{
    csr::{CsrEdge, CsrEdgeCursor, CsrShard, CsrShardSpec},
    Result,
};
use std::{ffi::c_void, mem::size_of, ptr, slice};

const TILE_ROWS: u32 = 4096;
pub(super) const PREEXPANDED_ROUTE_SYMBOL: &[u8] =
    b"mgbfs_segmented_compact_preexpanded_weighted_rank_v1\0";
pub(super) const LOCAL_PREEXPANDED_ROUTE_SYMBOL: &[u8] =
    b"mgbfs_segmented_compact_preexpanded_local_rank_v1\0";

pub(super) struct Producer {
    shard: CsrShard,
    parents: PinnedStatus,
    destinations: PinnedStatus,
    edges: Vec<CsrEdge>,
    device_ids: RawBuffer,
    tile_rows: u32,
    sender_filter: bool,
    committed_removed_remote_rows: u64,
    first_committed_removal_depth: Option<u64>,
}

impl Producer {
    pub(super) fn new(
        shard: CsrShard,
        queue_capacity: u32,
        producer_rows: u32,
        device: i32,
        sender_filter: bool,
    ) -> Result<Self> {
        let tile_rows = route_rows(queue_capacity, producer_rows).min(TILE_ROWS);
        if tile_rows == 0 {
            return Err("CSR_PACKET_TILE_CAPACITY".into());
        }
        let bytes = tile_rows as usize * size_of::<u64>();
        Ok(Self {
            shard,
            parents: PinnedStatus::try_new(bytes)?.ok_or("CSR_PACKET_PINNED_PARENTS")?,
            destinations: PinnedStatus::try_new(bytes)?.ok_or("CSR_PACKET_PINNED_DESTINATIONS")?,
            edges: vec![CsrEdge::default(); tile_rows as usize],
            device_ids: RawBuffer::try_new(bytes, device)?.ok_or("CSR_PACKET_DEVICE_IDS")?,
            tile_rows,
            sender_filter,
            committed_removed_remote_rows: 0,
            first_committed_removal_depth: None,
        })
    }

    pub(super) fn commit_sender_filter(&mut self, source_depth: u64, removed: u64) {
        if removed != 0 {
            self.committed_removed_remote_rows += removed;
            self.first_committed_removal_depth
                .get_or_insert(source_depth);
        }
    }

    pub(super) fn sender_filter_receipt(&self) -> serde_json::Value {
        serde_json::json!({
            "enabled": self.sender_filter,
            "committed_removed_remote_rows": self.committed_removed_remote_rows,
            "first_committed_removal_depth": self.first_committed_removal_depth,
        })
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
pub(super) struct PreexpandedRankRoute(DenseWeightedAdjacentRouteFn);

impl PreexpandedRankRoute {
    /// The caller must resolve a matching preexpanded route ABI and check it is non-null.
    pub(super) unsafe fn from_symbol(symbol: *mut c_void) -> Self {
        Self(unsafe { std::mem::transmute::<*mut c_void, DenseWeightedAdjacentRouteFn>(symbol) })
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
        let symbol = if args.world == 1 {
            "mgbfs_segmented_compact_preexpanded_local_rank_v1"
        } else {
            "mgbfs_segmented_compact_preexpanded_weighted_rank_v1"
        };
        crate::native_fault::begin(symbol, file!(), line!());
        let status =
            unsafe { (self.0)(&args, owner_ends, scratch, scratch_bytes, max_rows, stream) };
        crate::native_fault::finish(status)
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
        let route = transport
            .config
            .csr_rank_route
            .ok_or("CSR_PACKET_PREEXPANDED_ROUTE_ABI_UNAVAILABLE")?;
        let PacketSourceScratch {
            pageable_metadata,
            spans,
            local_owner,
            runs,
        } = scratch;
        let queues = p.world as usize;
        let metadata_words = queues + PACKET_ROUTE_STATUS_WORDS;
        let metadata = if let Some(pinned) = &transport.route_metadata {
            pinned.ptr
        } else {
            pageable_metadata.resize(metadata_words, 0);
            pageable_metadata.as_mut_ptr()
        };
        let overlap_local_owner =
            std::env::var("MGBFS_SEGMENT_PACKET_OVERLAP_LOCAL").as_deref() != Ok("0");
        let mut stats = PacketLayerStats::default();
        if stats_on {
            stats.sent.resize(queues, 0);
            stats.received.resize(queues, 0);
        }
        let mut sequence = 0;
        let slot = 0;
        let Producer {
            shard,
            parents,
            destinations,
            edges,
            device_ids,
            tile_rows: allocated_rows,
            sender_filter,
            ..
        } = producer;
        // The arena can negotiate smaller route scratch during GPU admission.
        let tile_rows = (*allocated_rows).min(self.admitted_batch);
        if tile_rows == 0 {
            return Err("CSR_PACKET_TILE_CAPACITY".into());
        }
        let ids = device_ids.ptr.cast::<u64>();
        let destinations = unsafe {
            slice::from_raw_parts_mut(destinations.ptr.cast::<u64>(), tile_rows as usize)
        };
        let extent = shard.spec();

        for range in work {
            let mut source = range.begin;
            while source < range.end {
                check_packet_stop(stop)?;
                let parents_count = (range.end - source).min(u64::from(tile_rows)) as u32;
                self.extract_csr_parents(slot, *range, source, parents_count, ids, parents)?;
                self.copy_route_metadata(transport, slot, metadata, metadata_words)?;
                self.wait_for_source_route(transport, slot, future, &mut stats, stop, true)?;
                let error = unsafe { *metadata.add(queues) };
                if error != 0 {
                    return Err(format!("CSR_PACKET_PARENT_SELECT_{error}").into());
                }
                let sources = unsafe {
                    slice::from_raw_parts_mut(parents.ptr.cast::<u64>(), parents_count as usize)
                };
                let mut cursor = {
                    let owners = self
                        .bitmap
                        .as_ref()
                        .and_then(|bitmap| bitmap.weighted_owners.as_ref())
                        .ok_or("CSR_PACKET_WEIGHTED_OWNERS")?;
                    parent_cursor(shard, &owners.intervals, rank, sources)?
                };
                // Do not change the source slab or advance its frontier offset
                // until every row, including a hub split over tiles, is drained.
                while !cursor.is_finished() {
                    check_packet_stop(stop)?;
                    self.service_source_grant(transport, future, &mut stats, stop)?;
                    let (rows, next) = read_destinations(
                        shard,
                        cursor,
                        edges,
                        destinations,
                        p.queue_capacity,
                        tile_rows,
                    )?;
                    if rows.is_empty() {
                        // Empty rows still move the bounded file cursor.
                        cursor = next;
                        continue;
                    }
                    let edges_count = rows.len();
                    let retained = if *sender_filter {
                        let kept = filter_remote_destinations(
                            rows,
                            extent.source_begin,
                            extent.source_end,
                        );
                        stats.rank_prefilter.csr_removed_remote_rows += (edges_count - kept) as u64;
                        kept
                    } else {
                        edges_count
                    };
                    self.start_csr_route(
                        transport,
                        route,
                        slot,
                        ids,
                        &rows[..retained],
                        tile_rows,
                    )?;
                    self.copy_route_metadata(transport, slot, metadata, metadata_words)?;
                    self.wait_for_source_route(transport, slot, future, &mut stats, stop, true)?;
                    if let Some(diagnostics) = &self.packet_pipeline_timing {
                        diagnostics.collect_route(slot);
                    }
                    let published = unsafe { slice::from_raw_parts(metadata, metadata_words) };
                    let (counts, errors) = published.split_at(queues);
                    if errors != [0, 0] {
                        // Even maximal destination skew fits the bounded tile.
                        // A bad status is a fault, and earlier offers are unreplayable.
                        return Err(
                            format!("CSR_PACKET_ROUTE_STATUS_{}_{}", errors[0], errors[1]).into(),
                        );
                    }
                    spans.clear();
                    let routed_rows = retained as u32;
                    let (produced, max_bucket) = read_route_counts(counts, routed_rows, spans)?;
                    if produced != routed_rows {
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
                    self.deliver_packet_route(
                        transport,
                        &p,
                        slot,
                        local_start..local_end,
                        spans,
                        local_owner,
                        runs,
                        &mut sequence,
                        future,
                        overlap_local_owner,
                        stats_on,
                        &mut stats,
                        stop,
                    )?;
                    cursor = next;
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
        self.finish_packet_layer(transport, future, stats, None, stop)
    }

    fn extract_csr_parents(
        &self,
        slot: usize,
        range: Range,
        begin: u64,
        rows: u32,
        ids: *mut u64,
        host: &PinnedStatus,
    ) -> Result<()> {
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
        crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
            cudaMemcpyAsync(
                host.ptr.cast(),
                ids.cast(),
                rows as usize * size_of::<u64>(),
                2,
                stream,
            )
        })
    }

    fn start_csr_route(
        &self,
        transport: &PacketRuntime,
        route: PreexpandedRankRoute,
        slot: usize,
        ids: *mut u64,
        destinations: &[u64],
        tile_rows: u32,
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
        crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
            cudaMemcpyAsync(
                ids.cast(),
                destinations.as_ptr().cast(),
                std::mem::size_of_val(destinations),
                1,
                stream,
            )
        })?;
        // The matching metadata wait protects the pinned upload and the
        // device input through kernel completion.
        let args = DenseAdjacentRankArgs {
            parent_locals: ids.cast_const(),
            owner_map: ptr::null(),
            domain: bitmap.domain.total,
            owner_rows: bitmap.owner_len,
            parents: destinations.len() as u32,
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
        unsafe {
            route.launch(
                args,
                owners.device_ends.ptr.cast(),
                scratch,
                tile_rows,
                stream,
            )
        }?;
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
