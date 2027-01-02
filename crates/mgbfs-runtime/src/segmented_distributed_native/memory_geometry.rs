//! Per-rank memory geometry, transport accounting and hash lookup diagnostics.

use super::{
    dense::{MIXED_RANK_INTERVAL_LAYOUT, RANK_INTERVAL_LAYOUT, RELATIVE_ORDER_LAYOUT},
    packet::PacketRuntime,
    SegmentedDistributedBfs, HASH_EXACT_MISS_BUCKETS, HASH_EXACT_MISS_LIMIT, HASH_MISS_BUCKETS,
};
use crate::{permutation_bitmap::BinaryMatrixRank, segmented_strategy::SegmentStrategy};
use mgbfs_cuda::ffi::cudaMemcpy;
use std::mem::size_of_val;

impl SegmentedDistributedBfs {
    fn hash_miss_summary(&self, exact: bool) -> serde_json::Value {
        let mut buckets = [0u64; HASH_EXACT_MISS_BUCKETS];
        let count = if exact {
            HASH_EXACT_MISS_BUCKETS
        } else {
            HASH_MISS_BUCKETS
        };
        let buckets = &mut buckets[..count];
        for timing in self.lanes.iter().filter_map(|lane| lane.timing.as_ref()) {
            let mut lane_buckets = [0u64; HASH_EXACT_MISS_BUCKETS];
            let lane_buckets = &mut lane_buckets[..count];
            let status = unsafe {
                cudaMemcpy(
                    lane_buckets.as_mut_ptr().cast(),
                    timing.misses.ptr,
                    size_of_val(lane_buckets),
                    2,
                )
            };
            if status != 0 {
                return serde_json::json!({"status":"UNVERIFIED","cuda_error":status});
            }
            for (total, lane_count) in buckets.iter_mut().zip(lane_buckets) {
                *total += *lane_count;
            }
        }
        let samples: u64 = buckets.iter().sum();
        let quantile = |percent: u64| {
            if samples == 0 {
                return None;
            }
            let mut cumulative = 0;
            for (bin, count) in buckets.iter().enumerate() {
                cumulative += count;
                if u128::from(cumulative) * 100 >= u128::from(samples) * u128::from(percent) {
                    return Some(bin);
                }
            }
            None
        };
        if exact {
            if buckets[HASH_EXACT_MISS_LIMIT + 1] != 0 {
                return serde_json::json!({"status":"UNVERIFIED","above_supported_limit":buckets[HASH_EXACT_MISS_LIMIT+1]});
            }
            return serde_json::json!({
             "misses":samples,"p95":quantile(95),"p99":quantile(99),"max":buckets.iter().rposition(|&n|n!=0),
             "histogram_by_checked_series":&buckets[..=HASH_EXACT_MISS_LIMIT],
             "scope":"every visited miss for tile-unique candidates in timed launches, including spill/retry; snapshots and raw runs passing metadata filters"
            });
        }
        let range = |p| {
            quantile(p).map(|bin| {
                if bin == 0 {
                    [0, 0]
                } else {
                    [1u64 << (bin - 1), (1u64 << bin) - 1]
                }
            })
        };
        serde_json::json!({
         "samples":samples,"p95_range":range(95),"p99_range":range(99),"log2_buckets":buckets,
         "scope":"one per 128 sorted slots within each timed launch, only unique candidates missing from visited; counts all snapshot probes plus raw runs passing metadata filters, including retries; excludes rejected raw directory entries"
        })
    }
    pub fn memory_geometry(&self) -> serde_json::Value {
        let (mut free, mut total) = (0usize, 0usize);
        let valid = unsafe { mgbfs_cuda::native_owner::cudaMemGetInfo(&mut free, &mut total) } == 0;
        let segment_rows = self
            .segments
            .iter()
            .map(|bucket| bucket.iter().map(|s| s.desc.capacity).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let mut out = serde_json::json!({"segment_strategy":self.strategy.name(),"resident_codec":if self.pack4.is_some(){"pack4-v1"}else{"unpacked-soa"},"rows_per_bank":self.layout.rows_per_bank,"segment_rows_per_bank_by_shard":segment_rows,"live_rows_by_bank":self.resident_bank_totals(),"peak_live_rows":self.peak_live_rows,"device_free_bytes":if valid{Some(free)}else{None},"device_total_bytes":if valid{Some(total)}else{None},"reserve_bytes":self.reserve_bytes,"resource_detail":self.last_resource,"configured_segment_rows":self.configured_rows,"banks":self.layout.banks,"compact_positions":self.compact_positions,"position_item_bytes_by_shard":self.segments.iter().map(|bucket|bucket.iter().map(|s|s.desc.position_item_bytes).collect::<Vec<_>>()).collect::<Vec<_>>(),"slots_per_segment":self.layout.slots,"bytes_per_segment":self.layout.device_bytes,"segment_count":self.segments.iter().map(Vec::len).sum::<usize>(),"storage_budget_bytes":self.storage_budget,"storage_allocated_bytes":self.storage_budget-self.remaining_bytes,"descriptor_cache_bytes":self.descriptor_cache.iter().filter_map(|c|c.as_ref()).map(|c|c.data.bytes as u64).sum::<u64>(), "capacity_limit_per_rank":self.capacity_limit,"capacity_limit_is_hard":true,"capacity_limit_scope":if self.layout.banks>1{"one next layer per rank"}else{"all visited states per rank"},"owner_lanes":self.lanes.len(), "batch_owner_tile":if self.strategy==SegmentStrategy::Batch{Some(self.batch_tile)}else{None},"batch_route_scratch_bytes":self.route_scratch.as_ref().map_or(0,|x|x.bytes),"batch_owner_scratch_bytes_by_lane":self.lanes.iter().map(|x|x.scratch.as_ref().map_or(0,|s|s.bytes)).collect::<Vec<_>>(),"owner_pinned_metadata":self.lanes.iter().filter(|v|v.host.is_some()).count(),"prefetched_chunks":self.prefetched_chunks,"queue_batch_ceiling":self.queue_batch_ceiling,"exact_exchange":self.exact_exchange,"transport_trace":self.transport_trace,"remote_records_sent":self.remote_records_sent,"remote_padded_records":self.remote_padded_records,"bitmap_bytes":self.bitmap.as_ref().map_or(0,|b|b.bits.bytes),"bitmap_domain":self.bitmap.as_ref().map(|b|b.domain.total),"bitmap_logical_owner":self.bitmap.as_ref().map(|b|b.owner),"bitmap_owner_rows":self.bitmap.as_ref().map(|b|b.owner_len),"bitmap_owner_page":self.bitmap.as_ref().map(|b|b.owner_page),"extra_send_bytes":(self.send[1].records.bytes+self.send[1].counts.bytes+self.send[1].states.bytes) as u64,"legacy_plan_capacity_is_not_the_segment_limit":true});
        if let Some(history)=&self.future_history {
            let (rows,bytes)=history.retirement();
            out["future_history"] = serde_json::json!({"retired_rows":rows,
                "retired_extent_bytes":bytes,"retired_rows_all_methods":self.future_retired_rows,
                "scan_peak_bytes":self.future_scan_peak_bytes,
                "all_time_distinct_rows":self.bank_totals[0],"cost":history.diagnostics()});
            if let Some(codec)=&self.affine_packed{
                out["future_history"]["route_labels"]=serde_json::json!(codec.host.route_labels);
            }
        }

        if let Some(history)=&self.return_history{
            let (rows,bytes)=history.retirement();
            out["return_radius_history"]=serde_json::json!({"retired_rows":rows,
                "retired_extent_bytes":bytes,"retired_rows_all_methods":self.future_retired_rows,
                "all_time_distinct_rows":self.bank_totals[0],"certificate":history.diagnostics()});
        }
        if self.packet_resource && !self.comm.aborted.get() {
            out["packet_capacity_drained"] = true.into();
        }
        if let Some(codec) = &self.affine_packed {
            out["resident_codec"] = "affine-packed-v1".into();
            out["affine_packed"] = codec.host.receipt.clone();
            out["affine_packed_execution"] = codec.execution();
        }
        if let Some(staging) = &self.generation_staging {
            staging.report(&self.plan, &mut out);
            if self
                .bitmap
                .as_ref()
                .is_some_and(|bitmap| bitmap.weighted_owners.is_some())
            {
                out["bitmap_weighted_generation_version"] = 1.into();
            }
        }
        if self.interval_generation_v2 {
            out["bitmap_mixed_interval_generation_version"] = 2.into();
        }
        if let Some(codec) = self
            .bitmap
            .as_ref()
            .and_then(|bitmap| BinaryMatrixRank::device_codec_name(bitmap.domain.distinct))
        {
            out["bitmap_coordinate_codec"] = codec.into();
        }
        if self
            .bitmap
            .as_ref()
            .is_some_and(|bitmap| bitmap.cyclic_phases)
        {
            out["bitmap_coordinate_codec"] = "cyclic-phase-product-v1".into();
        }
        if let Some(span) = self
            .bitmap
            .as_ref()
            .and_then(|bitmap| bitmap.prime_phase_span.as_ref())
        {
            out["bitmap_coordinate_codec"] = "prime-phase-span-v1".into();
            out["bitmap_prime_phase_span"] = span.clone();
        }
        if let Some(affine) = self
            .bitmap
            .as_ref()
            .and_then(|bitmap| bitmap.affine_coordinates.as_ref())
        {
            out["bitmap_coordinate_codec"] = if affine.get("layout").is_some() {
                "affine-layout-v1"
            } else if affine.get("adapter").and_then(serde_json::Value::as_str)
                == Some("matrix-residue")
            {
                "matrix-residue-v1"
            } else if affine.get("adapter").and_then(serde_json::Value::as_str)
                == Some("matrix-residue-span")
            {
                "matrix-residue-span-v1"
            } else if affine.get("adapter").and_then(serde_json::Value::as_str)
                == Some("matrix-quadratic")
            {
                "matrix-quadratic-v1"
            } else if affine.get("adapter").and_then(serde_json::Value::as_str)
                == Some("matrix-structural")
            {
                "matrix-structural-affine-v1"
            } else {
                "affine-coordinates-v1"
            }
            .into();
            out["bitmap_affine_coordinates"] = affine.clone();
        }
        if let Some(binary) = self
            .bitmap
            .as_ref()
            .and_then(|bitmap| bitmap.affine_binary_generation.as_ref())
        {
            out["bitmap_affine_binary_generation"] = binary.clone();
        }
        if let Some(sparse) = self
            .bitmap
            .as_ref()
            .and_then(|bitmap| bitmap.affine_sparse_generation.as_ref())
        {
            out["bitmap_affine_sparse_generation"] = sparse.clone();
        }
        if self.dense_pull_unseen_by_rank.is_some() && self.plan.shards == 1 {
            if let Some((bitmap, pull)) = self
                .bitmap
                .as_ref()
                .and_then(|bitmap| bitmap.dense_pull.as_ref().map(|pull| (bitmap, pull)))
            {
                let world = self.plan.world as usize;
                if let Some(bytes) = pull.exchange_workspace_bytes(bitmap.owner_len, world) {
                    // Predict only the next request. Admission and a committed
                    // Pull layer are separate facts verified by the consumer.
                    if self.packet.is_some() {
                        if let Ok(request) = self.dense_pull_request() {
                            out["dense_mixed_next_request"] = request.is_some().into();
                        }
                    }
                    out["dense_mixed_tail_policy"] = serde_json::json!({
                        "exchange": pull.exchange_name(),
                        "workspace_bytes_per_rank": bytes,
                    });
                }
            }
        }
        if self.dense_tail_pull_layers != 0 {
            out["dense_tail_pull_layers"] = self.dense_tail_pull_layers.into();
            out["dense_first_tail_pull_depth"] = self.dense_first_tail_pull_depth.into();
        }
        if self.dense_pull_layers != 0 {
            out["dense_pull_layers"] = self.dense_pull_layers.into();
            out["dense_xor_pull_grouping"] = serde_json::json!(self
                .bitmap
                .as_ref()
                .and_then(|bitmap| bitmap.dense_pull.as_ref())
                .and_then(|pull| pull.xor_grouping()));
            out["dense_pull_workspace_reused_layers"] =
                self.dense_pull_workspace_reused_layers.into();
            out["dense_pull_frontier_clear_bytes_avoided"] =
                self.dense_pull_frontier_clear_bytes_avoided.into();
            if let Some(depth) = self.dense_first_pull_depth {
                out["dense_first_pull_depth"] = depth.into();
            }
            if let Some((bitmap, pull)) = self
                .bitmap
                .as_ref()
                .and_then(|bitmap| bitmap.dense_pull.as_ref().map(|pull| (bitmap, pull)))
            {
                let world = self.plan.world as usize;
                // A compiled grouping is a source-request model, not measured
                // DRAM/NCCL traffic. Small domains execute the old scalar path.
                out["dense_xor_pull_grouped_active"] =
                    (pull.xor_grouping().is_some() && bitmap.owner_len >= 2048).into();
                let peer_slice_bytes = bitmap.owner_len.div_ceil(64) * 8;
                let peers = pull.received_slices(world) as u64;
                out["dense_pull_peer_payload_received_bytes"] = peer_slice_bytes
                    .saturating_mul(peers)
                    .saturating_mul(self.dense_pull_layers)
                    .into();
                out["dense_pull_remote_generators"] = pull.remote_generators.into();
                out["dense_pull_remote_generators_upper_bound"] = pull.mixed().into();
                out["dense_pull_action"] = if pull.mixed() { "mixed-radix" } else { "xor" }.into();
                out["dense_pull_exchange"] = pull.exchange_name().into();
                out["dense_pull_peer_planes_per_rank"] = peers.into();
                out["dense_pull_exchange_workspace_bytes_per_rank"] =
                    (peer_slice_bytes * pull.workspace_slices(world) as u64).into();
            }
        }
        self.dense_owner_migrations.report(
            &mut out,
            self.dense_owner_adaptation_enabled,
            &self.host_owner_map,
        );
        if let Some(bitmap) = &self.bitmap {
            if let Some(rotation) = &bitmap.rotation {
                out["bitmap_rotation_rank"] = rotation.codec.describe();
            }
            if let Some(owners) = &bitmap.weighted_owners {
                out["bitmap_owner_layout"] = "weighted-rank-interval".into();
                out["bitmap_owner_page"] = 0.into();
                out["bitmap_owner_begin"] = bitmap.owner_boundary.into();
                out["bitmap_weighted_owner_ends"] = serde_json::json!(owners.intervals.ends());
                out["bitmap_weighted_owner_digest"] = owners.intervals.digest().into();
            } else if bitmap.owner_page == MIXED_RANK_INTERVAL_LAYOUT {
                out["bitmap_owner_layout"] = "mixed-rank-interval".into();
                out["bitmap_owner_page"] = 0.into();
            } else if bitmap.owner_page == RELATIVE_ORDER_LAYOUT {
                out["bitmap_owner_layout"] = "relative-order-high-pair".into();
                out["bitmap_owner_page"] = 0.into();
            } else if bitmap.owner_page & !31 == RANK_INTERVAL_LAYOUT {
                let suffix = bitmap.owner_page & 31;
                out["bitmap_owner_layout"] = if suffix == 0 {
                    "lex-rank-interval"
                } else {
                    "suffix-interval"
                }
                .into();
                out["bitmap_owner_suffix"] = suffix.into();
                out["bitmap_owner_page"] = 0.into();
            }
        }
        if let Some(dense) = self
            .bitmap
            .as_ref()
            .and_then(|bitmap| bitmap.dense.as_ref())
        {
            let (banks, workspace) = dense.bytes();
            out["bitmap_frontier"] = "dense".into();
            out["resident_codec"] = "dense-ranked-v1".into();
            out["frontier_bitmap_bytes"] = banks.into();
            out["bitmap_storage_bits_per_state"] =
                (if dense.colored() { 2u32 } else { 3u32 }).into();
            out["bitmap_storage_bytes"] =
                (banks + self.bitmap.as_ref().map_or(0, |bitmap| bitmap.bits.bytes)).into();
            out["frontier_workspace_bytes"] = workspace.into();
            out["frontier_tile_index"] = dense.index_stats();
            if let Some(archive) = dense.archive_stats(self.plan.elements) {
                out["dense_archive"] = archive;
            }
        } else if self.bitmap.is_some() {
            out["bitmap_frontier"] = "queue".into();
        }
        let extra = serde_json::json!({"admitted_batch":self.admitted_batch,"batch_recovery":self.batch_recovery,"batch_recoveries":self.batch_recoveries,"storage_peak_requested_bytes":self.storage_peak_requested,
 "storage_peak_scope":"segment states, index, counters, run directory and descriptors; excludes queue, scratch, CUDA/NCCL internals",
 "segment_state_allocated_bytes":self.segments.iter().flatten().map(|v|v.state_bytes).sum::<u64>(),
 "segment_index_allocated_bytes":self.segments.iter().flatten().map(|v|v.index_bytes).sum::<u64>(),
 "segment_counter_allocated_bytes":self.segments.iter().flatten().map(|v|v.counts.bytes as u64).sum::<u64>(),
 "queues_allocated_bytes":self.send.iter().chain(std::iter::once(&self.recv)).map(|v|(v.records.bytes+v.counts.bytes+v.states.bytes) as u64).sum::<u64>(),
 "actual_queue_capacity":self.plan.queue_capacity,
 "owner_spill_allocated_bytes":self.lanes.iter().map(|v|(v.spill[0].bytes+v.spill[1].bytes) as u64).sum::<u64>(),
 "owner_control_allocated_bytes":self.lanes.iter().map(|v|v.control.bytes as u64).sum::<u64>(),
 "previous_snapshot_allocated_bytes":self.previous_snapshot.as_ref().map_or(0,|v|v.bytes as u64),
 "batch_input_layout":if self.strategy==SegmentStrategy::Batch{Some(if self.packet.is_some(){"compact_packet"}else if self.batch_offsets.is_some(){"dense"}else{"rectangular"})}else{None},
 "batch_offsets_allocated_bytes":self.batch_offsets.as_ref().map_or(0,|v|v.bytes),
 "batch_hash_merge_rows":if self.batch_merge_enabled{Some(self.batch_merge_rows)}else{None},
 "batch_hash_directory_bytes":self.hash_shards.iter().flatten().map(|v|v.dir.bytes as u64).sum::<u64>(),
 "batch_hash_view_bytes":self.hash_shards.iter().flatten().filter_map(|v|v.view.as_ref()).map(|v|v.data.bytes as u64).sum::<u64>(),
 "batch_hash_index_bytes":if self.strategy==SegmentStrategy::Batch&&self.bitmap.is_none(){self.segments.iter().flatten().map(|v|v.index_bytes).sum::<u64>()}else{0},
 "batch_hash_runs_by_shard":self.hash_shards.iter().map(|x|x.as_ref().map(|v|serde_json::json!({"live":v.host_count,"lookup_series_live":v.searched_series(),"lookup_series_max_observed":v.lookup_max_series,"snapshot_rebuilds":v.snapshot_rebuilds,"snapshot_retirements":v.snapshot_retirements,"snapshot_evicted_for_rebuild":v.snapshot_evicted_for_rebuild,"snapshot_rebuilds_deferred":v.snapshot_deferred,"snapshot_rebuild_seconds":v.snapshot_rebuild_seconds,"snapshot_deferred_seconds":v.snapshot_deferred_seconds,"max_observed":v.max_runs,"median_observed":v.median(),"timed_window_max_observed":if self.hash_timing_bounds.is_some(){Some(v.timed_max_runs)}else{None},"timed_window_median_observed":v.timed_median(),"timed_window_observations":v.timed_run_histogram.values().copied().sum::<u64>(),"merged":v.merged_runs,"deferred":v.deferred_merges}))).collect::<Vec<_>>()});
        out.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let exact_batch_candidates = self.exact_batch_route_count();
        let compact_batch = self.plan.compact_transport
            && self.strategy == SegmentStrategy::Batch
            && self.bitmap.is_none()
            && self.ownership.is_none();
        if exact_batch_candidates.is_some() || compact_batch {
            out["candidate_route"] = self
                .loop_free_route
                .as_ref()
                .map_or("all-generators", |route| route.kind)
                .into();
            out["boundary_moves_per_parent_bound"] = serde_json::json!(self
                .loop_free_route
                .as_ref()
                .and_then(|route| (route.moves != 0).then_some(route.moves)));
        }
        if let Some(routed) = exact_batch_candidates {
            out["exact_batch_routed_candidates"] = routed.into();
        }
        if compact_batch {
            out["compact_batch_routed_candidates"] = self.compact_batch_routed_candidates.into();
        }
        if let Some((_, generators)) = self
            .bitmap
            .as_ref()
            .and_then(|bitmap| bitmap.product_program.as_ref())
        {
            out["product_route_generators"] = (*generators).into();
        }
        if let Some(cuts) = &self.admitted_owner_cuts {
            out["admitted_owner_cuts"] = serde_json::json!(cuts);
        }
        if let Some(rows) = self.admitted_owner_weight_rows {
            out["admitted_owner_weight_rows"] = rows.into();
        }
        if let Some(pinned) = self.owner_weights_pinned {
            out["owner_weights_pinned"] = pinned.into();
            if !pinned {
                out["owner_pin_rejection"] = "SEGMENTED_OWNER_PIN_CAPACITY".into();
            }
        }
        let window_bytes = self.packet.as_ref().map_or(0, PacketRuntime::window_bytes);
        let queue_bytes = self
            .send
            .iter()
            .chain(std::iter::once(&self.recv))
            .map(|queue| {
                let extents = [queue.records.bytes, queue.states.bytes, queue.counts.bytes];
                if self.plan.dense_local_direct_rank {
                    extents.into_iter().map(|size| size.max(1)).sum::<usize>()
                } else {
                    extents.into_iter().sum::<usize>()
                }
            })
            .sum::<usize>();
        if self.plan.dense_local_direct_rank {
            out["queues_allocated_bytes"] = queue_bytes.into();
        }
        let scratch_bytes = self
            .route_scratch
            .as_ref()
            .map_or(0, |scratch| scratch.bytes)
            + self
                .batch_offsets
                .as_ref()
                .map_or(0, |offsets| offsets.bytes);
        out["transport_allocated_bytes"] =
            serde_json::json!(window_bytes + queue_bytes + scratch_bytes);
        let route_status_bytes = self
            .route_errors
            .iter()
            .map(|buffer| buffer.bytes)
            .sum::<usize>();
        out["transport_device_peak_bytes"] =
            serde_json::json!(window_bytes + queue_bytes + scratch_bytes + route_status_bytes);
        out["transport_device_peak_breakdown"] = serde_json::json!({
         "route_queues":queue_bytes,"packet_windows_and_counts":window_bytes,
         "route_scratch_and_offsets":scratch_bytes,"route_status":route_status_bytes,
         "scope":"fixed concurrently allocated application buffers; excludes shared BFS control, owner lanes and NCCL internal buffers"
        });
        out["bitmap_xor_route"] =
            serde_json::json!(self.bitmap.as_ref().is_some_and(|b| b.xor.is_some()));
        out["transport_allocated_scope"] = serde_json::json!(
            "route queues, packet windows and route scratch; excludes NCCL and owner storage"
        );
        out["remote_payload_transfers"] = serde_json::json!(self.packet.as_ref().map_or(
            self.remote_payload_transfers,
            PacketRuntime::submitted_packets
        ));
        let transfer_scope = if self.plan.dense_local_direct_rank {
            "single-rank local delivery"
        } else if self.uses_packet_transport() {
            "actual peer packet sends"
        } else if self.exact_exchange {
            "nonempty remote peer-shard bucket sends"
        } else {
            "padded remote peer-shard bucket sends"
        };
        out["remote_payload_transfers_scope"] = transfer_scope.into();
        let (candidate_bytes, data_bytes, metadata_bytes, sends) = self.transport_totals();
        out["remote_candidate_payload_bytes"] = candidate_bytes.into();
        out["remote_submitted_nccl_bytes"] = data_bytes.into();
        out["remote_submitted_nccl_metadata_bytes"] = metadata_bytes.into();
        out["remote_nccl_send_calls"] = sends.into();
        out["global_sync"] = serde_json::json!(self.global_sync.get());
        out["hash_lookup_series_limit"] = serde_json::json!(self.hash_lookup_limit);
        if self.parent_host_limit != 0 {
            out["path_parent_mapped_host_limit_bytes"] = self.parent_host_limit.into();
            out["path_parent_mapped_host_peak_bytes"] = self.parent_host_peak.into();
        }
        out["hash_index_vram_limit_bytes"] =
            serde_json::json!(self.hash_index_placement.vram_limit_bytes);
        out["hash_index_mapped_host_limit_bytes"] =
            self.hash_index_placement.mapped_host_limit_bytes.into();
        out["hash_index_mapped_host_opt_in"] =
            (self.hash_index_placement.mapped_host_limit_bytes != 0).into();
        out["hash_snapshot_installations"] = self.hash_snapshot_installations.into();
        out["hash_snapshot_suffix_rebuilds"] = self.hash_snapshot_suffix_rebuilds.into();
        out["hash_snapshot_reused_prefix_rows"] = self.hash_snapshot_reused_prefix_rows.into();
        out["hash_snapshot_reused_prefix_rebuilds"] =
            self.hash_snapshot_reused_prefix_rebuilds.into();
        out["hash_snapshot_storage_evictions"] = self.hash_snapshot_storage_evictions.into();
        out["hash_snapshot_rebuild_peak_bytes"] = self.hash_snapshot_rebuild_peak_bytes.into();
        out["hash_snapshot_mapped_peak_bytes"] = self.hash_snapshot_mapped_peak_bytes.into();
        out["hash_snapshot_mapped_host_installations"] =
            self.hash_snapshot_mapped_host_installations.into();
        out["hash_snapshot_device_to_host_migrations"] =
            self.hash_snapshot_device_migrations.into();
        out["hash_snapshot_device_to_host_bytes"] = self.hash_snapshot_migrated_device_bytes.into();
        out["hash_snapshot_mapped_host_bytes"] = self
            .hash_shards
            .iter()
            .flatten()
            .flat_map(|item| &item.snapshots)
            .map(|snapshot| snapshot.storage.mapped_bytes())
            .sum::<u64>()
            .into();
        out["hash_snapshot_rows_by_shard"] = serde_json::json!(self
            .hash_shards
            .iter()
            .map(|s| s.as_ref().map_or(0, |item| item
                .snapshots
                .iter()
                .map(|snap| u64::from(snap.view.length))
                .sum::<u64>()))
            .collect::<Vec<_>>());
        out["hash_snapshot_bytes"] = serde_json::json!(self
            .hash_shards
            .iter()
            .flatten()
            .flat_map(|item| &item.snapshots)
            .map(|snap| snap.storage.device_bytes())
            .sum::<u64>());
        out["hash_reclaimed_segments"] = self.hash_reclaimed_segments.into();
        out["hash_segment_reuses"] = self.hash_segment_reuses.into();
        out["hash_reclaimed_device_bytes"] = self.hash_reclaimed_device_bytes.into();
        if let Some(history) = &self.cold_history {
            out["exact_cold_history"] = history.stats();
        }
        out["batch_hash_prefix_probe"] = (self.bitmap.is_none()
            && self.strategy == SegmentStrategy::Batch
            && std::env::var("MGBFS_SEGMENT_HASH_PREFIX_PROBE").as_deref() == Ok("1"))
        .into();
        if let Some(local) = self
            .packet
            .as_ref()
            .filter(|_| self.plan.dense_local_direct_rank)
        {
            out["dense_local_direct_rank"] = true.into();
            out["dense_local_direct_action"] = local.direct_rank_action().into();
            out["dense_local_direct_candidates"] = local.direct_rank_candidates().into();
        }
        out["packet_transport"] = self
            .packet
            .as_ref()
            .filter(|_| self.uses_packet_transport())
            .map_or(serde_json::Value::Null, |packet| {
                packet.diagnostics(
                    self.send[0].records.bytes
                        + self.send[0].states.bytes
                        + self.send[0].counts.bytes,
                )
            });
        out["hash_miss_histogram_device_bytes"] = serde_json::json!(self
            .lanes
            .iter()
            .filter_map(|lane| lane.timing.as_ref())
            .map(|timing| timing.misses.bytes)
            .sum::<usize>());
        out["batch_hash_timing"] = if let Some((low, high)) = self.hash_timing_bounds {
            let denom = self.hash_owner_ms + self.hash_merge_ms;
            let lookup_directory_runs = self.hash_lookup_directory_runs.summary();
            let exact = self
                .lanes
                .iter()
                .filter_map(|lane| lane.timing.as_ref())
                .any(|timing| timing.exact.is_some());
            let mut timing = serde_json::json!({"target_depth_min":low,"target_depth_max":high,"owner_lane_ms":self.hash_owner_ms,"unique_probe_lane_ms":self.hash_lookup_ms,"merge_lane_ms":self.hash_merge_ms,"unique_probe_plus_merge_fraction_of_owner_and_merge":if denom>0.{Some((self.hash_lookup_ms+self.hash_merge_ms)/denom)}else{None},"tiles":lookup_directory_runs.samples,"tiles_with_snapshot":self.hash_snapshot_timed_lookups,"lookup_directory_runs":lookup_directory_runs,"lookup_directory_runs_scope":"per rank, searchable series at entry per timed lookup launch, including retries and any consolidated snapshot; directory entries scanned by a full miss; upper bound for a hit","method":"sum of CUDA-event intervals per lane; includes contention and scheduling gaps; overlaps between lanes are counted; not wall time"});
            timing[if exact {
                "exact_miss_runs"
            } else {
                "sampled_miss_runs"
            }] = self.hash_miss_summary(exact);
            timing
        } else {
            serde_json::Value::Null
        };
        out["batch_input_stats"] = if let Some((low, high)) = self.input_stats_bounds {
            serde_json::json!({"target_depth_min":low,"target_depth_max":high,"valid_received":self.input_valid,
   "raw_sort_scan_elements":self.input_raw_elements,"raw_tiles":self.input_raw_tiles,
   "spill_sort_scan_elements":self.input_spill_elements,"spill_tiles":self.input_spill_tiles,
   "empty_self_source_queues":self.input_empty_self,"empty_peer_source_queues":self.input_empty_peer,
   "scope":"per-rank host counts for active shard waves; raw and spill are separate actual launches"})
        } else {
            serde_json::Value::Null
        };
        out
    }
}
