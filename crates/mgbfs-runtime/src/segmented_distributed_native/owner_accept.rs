//! Owner lane maintenance, exact claims, compaction and replay before a layer vote.
use super::*;

impl SegmentedDistributedBfs {
    // The main stream and all owner lanes are drained before retiring or
    // rebuilding a segment. A shard has exactly one accepting lane at a time.
    pub(super) fn maintain(&mut self, bank: u32, prepared_dense_pull: bool) -> Result<u32> {
        let st = self.base.stream.ptr;
        let error = self.control.at::<u32>(8);
        if let Some(bitmap) = &self.bitmap {
            if let Some(dense) = &bitmap.dense {
                if !prepared_dense_pull || dense.full_pull_overwrite_bytes() == 0 {
                    dense.clear(bank, bitmap.owner_len, self.bank_totals[bank as usize], st)?;
                }
            }
            for bucket in &mut self.segments {
                for seg in bucket {
                    if seg.banks[bank as usize] != 0 {
                        seg.banks[bank as usize] = 0;
                        crate::generic_native::checked!(cudaMemsetAsync, unsafe {
                            cudaMemsetAsync(seg.counts.at::<c_void>(bank as usize * 8), 0, 8, st)
                        })?;
                    }
                }
            }
            if let (Some(dense), Some(current)) = (&bitmap.dense, self.current.first()) {
                dense.stage_count(current.bank, st)?;
            }
            crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                cudaStreamSynchronize(st)
            })?;
            self.bank_totals[bank as usize] = 0;
            return Ok(0);
        }
        if self.strategy == SegmentStrategy::Batch {
            if self.layout.banks == 1 {
                return Ok(0);
            }
            crate::generic_native::checked!(cudaMemsetAsync, unsafe {
                cudaMemsetAsync(error.cast(), 0, 4, st)
            })?;
            for shard in 0..self.segments.len() {
                let Some(item) = self.hash_shards[shard].as_ref() else {
                    continue;
                };
                if !self.segments[shard]
                    .iter()
                    .any(|seg| seg.banks[bank as usize] != 0)
                {
                    continue;
                }
                let view = item.view.as_ref().ok_or("SEGMENTED_HASH_VIEW_MISSING")?;
                crate::generic_native::checked!(mgbfs_hash_batch_retire_bank_v2, unsafe {
                    mgbfs_hash_batch_retire_bank_v2(
                        item.dir.ptr.cast(),
                        item.count_ptr(),
                        item.capacity,
                        view.data.ptr.cast(),
                        u32::try_from(view.count).map_err(|_| "SEGMENTED_DESCRIPTOR_SIZE")?,
                        bank,
                        error,
                        st,
                    )
                })?;
                for seg in &mut self.segments[shard] {
                    if seg.banks[bank as usize] != 0 {
                        seg.banks[bank as usize] = 0;
                        crate::generic_native::checked!(cudaMemsetAsync, unsafe {
                            cudaMemsetAsync(seg.counts.at::<c_void>(bank as usize * 8), 0, 8, st)
                        })?;
                    }
                }
            }
            let mut x = 0u32;
            crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                cudaMemcpyAsync((&mut x as *mut u32).cast(), error.cast(), 4, 2, st)
            })?;
            crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                cudaStreamSynchronize(st)
            })?;
            if x != 0 {
                return Ok(x);
            }
            for item in self.hash_shards.iter_mut().flatten() {
                if item
                    .snapshots
                    .first()
                    .map_or(false, |snapshot| snapshot.bank == bank)
                {
                    self.remaining_bytes += item.snapshots.remove(0).storage.device_bytes();
                    item.snapshot_retirements += 1;
                } else if item.snapshots.iter().any(|snapshot| snapshot.bank == bank) {
                    return Err("SEGMENTED_HASH_SERIES_BANK_ORDER".into());
                }
                let mut n = 0u32;
                crate::generic_native::checked!(cudaMemcpy, unsafe {
                    cudaMemcpy((&mut n as *mut u32).cast(), item.count_ptr().cast(), 4, 2)
                })?;
                if n > item.capacity {
                    return Err("SEGMENTED_HASH_DIRECTORY_CORRUPT".into());
                }
                item.observe(n, false);
            }
            self.bank_totals[bank as usize] = 0;
            return self.reclaim_empty_hash_segments();
        }
        crate::generic_native::checked!(cudaMemsetAsync, unsafe {
            cudaMemsetAsync(error.cast(), 0, 4, st)
        })?;
        for bucket in &mut self.segments {
            for seg in bucket {
                let count = if self.layout.banks == 3 {
                    seg.banks[bank as usize]
                } else {
                    0
                };
                if count != 0 {
                    seg.banks[bank as usize] = 0;
                    // Entirely retired segments are freed below. Their private hash table
                    // and device counters do not need to be rewritten first.
                    if seg.banks == [0; 3] {
                        continue;
                    }
                    crate::generic_native::checked!(mgbfs_segmented_retire, unsafe {
                        mgbfs_segmented_retire(seg.desc, bank, count, error, st)
                    })?;
                    seg.retired += u64::from(count);
                    crate::generic_native::checked!(cudaMemsetAsync, unsafe {
                        cudaMemsetAsync(seg.counts.at::<c_void>(bank as usize * 8), 0, 8, st)
                    })?;
                }
                if seg.retired >= seg.desc.slots_count / 4 {
                    let c = seg.banks;
                    let status = unsafe {
                        if self.plan.state_bytes == 1 {
                            mgbfs_segmented_rehash_u8(
                                self.plan.elements,
                                seg.desc,
                                c[0],
                                c[1],
                                c[2],
                                self.seed,
                                self.bits,
                                error,
                                st,
                            )
                        } else {
                            mgbfs_segmented_rehash_i64(
                                self.plan.elements,
                                seg.desc,
                                c[0],
                                c[1],
                                c[2],
                                self.seed,
                                self.bits,
                                error,
                                st,
                            )
                        }
                    };
                    crate::generic_native::checked!(mgbfs_segmented_rehash, status)?;
                    seg.retired = 0;
                }
            }
        }
        let mut x = 0u32;
        crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
            cudaMemcpyAsync((&mut x as *mut u32).cast(), error.cast(), 4, 2, st)
        })?;
        crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
            cudaStreamSynchronize(st)
        })?;
        if x != 0 {
            return Ok(x);
        }
        if self.layout.banks == 3 {
            self.bank_totals[bank as usize] = 0;
            return self.reclaim_empty_hash_segments();
        }
        Ok(0)
    }

    // A published tail may now satisfy the size rule again. All first merges
    // have drained; repeat only successful tails, parallel over independent shards.
    // No host intervention occurs between prepare, state write and publication.
    pub(super) fn input_stats_active(&self) -> bool {
        self.input_stats_bounds.map_or(false, |(a, b)| {
            let depth = self.depth.saturating_add(1);
            a <= depth && depth <= b
        })
    }
    fn hash_timing_active(&self) -> bool {
        self.hash_timing_bounds.map_or(false, |(a, b)| {
            let depth = self.depth.saturating_add(1);
            a <= depth && depth <= b
        })
    }
    fn compact_hash_more(
        &mut self,
        prepared: &[Option<OwnerPrepared>],
        progress: &[OwnerProgress],
        active: &mut [bool],
    ) -> Result<()> {
        let timed = self.hash_timing_active();
        while active.iter().any(|&v| v) {
            let mut launched = vec![false; active.len()];
            let submit = (|| -> Result<()> {
                for i in 0..active.len() {
                    if !active[i] {
                        continue;
                    }
                    let item = self.hash_shards[progress[i].shard]
                        .as_ref()
                        .ok_or("SEGMENTED_HASH_DIRECTORY_MISSING")?;
                    let replaced = item.replaced_runs();
                    if replaced != 0 && item.host_count.saturating_sub(replaced) < 2 {
                        active[i] = false;
                        continue;
                    }
                    let d = prepared[i].as_ref().ok_or("SEGMENTED_HASH_VIEW_MISSING")?;
                    let lane = &self.lanes[i];
                    let st = lane.stream.ptr;
                    let scratch = lane
                        .scratch
                        .as_ref()
                        .ok_or("SEGMENTED_BATCH_LANE_SCRATCH_MISSING")?;
                    crate::generic_native::checked!(cudaMemsetAsync, unsafe {
                        cudaMemsetAsync(lane.control.at::<c_void>(8), 0, 8, st)
                    })?;
                    if timed {
                        lane.timing
                            .as_ref()
                            .ok_or("SEGMENTED_HASH_TIMING_MISSING")?
                            .record(4, st)?;
                    }
                    crate::generic_native::checked!(mgbfs_hash_batch_compact_tail_v2, unsafe {
                        mgbfs_hash_batch_compact_tail_v2(
                            self.plan.state_bytes,
                            self.plan.elements,
                            d.hash_segments,
                            d.hash_count,
                            d.hash_runs,
                            d.hash_run_count,
                            self.batch_merge_rows,
                            scratch.ptr,
                            scratch.bytes,
                            lane.control.at(8),
                            lane.control.at(12),
                            st,
                        )
                    })?;
                    launched[i] = true;
                    if timed {
                        lane.timing
                            .as_ref()
                            .ok_or("SEGMENTED_HASH_TIMING_MISSING")?
                            .record(5, st)?;
                    }
                    if let Some(host) = &lane.host {
                        crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                            cudaMemcpyAsync(host.ptr.cast(), lane.control.at::<c_void>(8), 8, 2, st)
                        })?;
                        crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                            cudaMemcpyAsync(
                                host.ptr.add(2).cast(),
                                d.hash_run_count.cast(),
                                4,
                                2,
                                st,
                            )
                        })?;
                    }
                }
                Ok(())
            })();
            let mut failure = submit.err();
            for (i, lane) in self.lanes.iter().enumerate().take(active.len()) {
                if launched[i] {
                    if let Err(e) = crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                        cudaStreamSynchronize(lane.stream.ptr)
                    }) {
                        if failure.is_none() {
                            failure = Some(e)
                        }
                    }
                }
            }
            if let Some(e) = failure {
                return Err(e);
            }
            for i in 0..active.len() {
                if !launched[i] {
                    continue;
                }
                let lane = &self.lanes[i];
                let d = prepared[i].as_ref().ok_or("SEGMENTED_HASH_VIEW_MISSING")?;
                let mut values = [0u32; 3];
                if timed {
                    self.hash_merge_ms += lane
                        .timing
                        .as_ref()
                        .ok_or("SEGMENTED_HASH_TIMING_MISSING")?
                        .elapsed(4, 5)?;
                }
                if let Some(host) = &lane.host {
                    unsafe {
                        ptr::copy_nonoverlapping(host.ptr, values.as_mut_ptr(), 3);
                    }
                } else {
                    crate::generic_native::checked!(cudaMemcpy, unsafe {
                        cudaMemcpy(
                            values.as_mut_ptr().cast(),
                            lane.control.at::<c_void>(8),
                            8,
                            2,
                        )
                    })?;
                    crate::generic_native::checked!(cudaMemcpy, unsafe {
                        cudaMemcpy(
                            (&mut values[2] as *mut u32).cast(),
                            d.hash_run_count.cast(),
                            4,
                            2,
                        )
                    })?;
                }
                if values[1] != 0 {
                    return Err(format!("SEGMENTED_HASH_COMPACTION_ERROR_{}", values[1]));
                }
                let item = self.hash_shards[progress[i].shard]
                    .as_mut()
                    .ok_or("SEGMENTED_HASH_DIRECTORY_MISSING")?;
                if values[2] > item.capacity {
                    return Err("SEGMENTED_HASH_DIRECTORY_CORRUPT".into());
                }
                if values[0] == 1 && values[2].checked_add(1) != Some(item.host_count) {
                    return Err("SEGMENTED_HASH_COMPACTION_COUNT".into());
                }
                item.observe(values[2], timed);
                match values[0] {
                    0 => active[i] = false,
                    1 => {
                        item.merged_runs += 1;
                        active[i] = true
                    }
                    2 => {
                        item.deferred_merges += 1;
                        active[i] = false
                    }
                    _ => return Err("SEGMENTED_HASH_COMPACTION_RESULT".into()),
                }
            }
        }
        Ok(())
    }
    pub(super) fn accept_parallel(
        &mut self,
        slot: usize,
        shards: &[usize],
        bank: u32,
        visible: u32,
        probe: Option<&mut OverlapProbe>,
        boundary_stop: &dyn Fn() -> u32,
    ) -> Result<u32> {
        let local = self.send[slot].side();
        let remote = if self.plan.world == 1 {
            local
        } else {
            self.recv.side()
        };
        let inputs = OwnerInputs::Routed {
            local,
            remote,
            shards,
            visible,
        };
        self.accept_input_with_progress(inputs, bank, probe, None, None, Some(boundary_stop))
    }
    pub(super) fn accept_input(
        &mut self,
        inputs: OwnerInputs<'_>,
        bank: u32,
        probe: Option<&mut OverlapProbe>,
    ) -> Result<u32> {
        self.accept_input_with_progress(inputs, bank, probe, None, None, None)
    }
    pub(super) fn accept_input_with_progress(
        &mut self,
        inputs: OwnerInputs<'_>,
        bank: u32,
        mut probe: Option<&mut OverlapProbe>,
        mut pump: Option<&mut dyn FnMut(&[(usize, *mut c_void)]) -> Result<()>>,
        watchdog: Option<&OwnerWaveWatchdog>,
        boundary_stop: Option<&dyn Fn() -> u32>,
    ) -> Result<u32> {
        let p = self.plan.clone();
        let (shard_count, routed_rows, packet_config) = match &inputs {
            OwnerInputs::Routed {
                shards, visible, ..
            } => {
                let rows = p
                    .world
                    .checked_mul(*visible)
                    .ok_or("SEGMENTED_QUEUE_EXTENT")?;
                (shards.len(), rows, None)
            }
            OwnerInputs::Compact { shards, config } => (shards.len(), 0, Some(*config)),
        };
        debug_assert!(packet_config.is_none() || self.batch_offsets.is_none());
        let timed = self.hash_timing_active();
        for wave_start in (0..shard_count).step_by(self.lanes.len()) {
            let wave_end = (wave_start + self.lanes.len()).min(shard_count);
            self.peak_owner_lanes = self.peak_owner_lanes.max((wave_end - wave_start) as u32);
            let mut progress = (wave_start..wave_end)
                .map(|index| -> Result<OwnerProgress> {
                    let (shard, selected_max) = match &inputs {
                        OwnerInputs::Routed { shards, .. } => (shards[index], routed_rows),
                        OwnerInputs::Compact { shards, .. } => {
                            (shards[index].shard, shards[index].rows)
                        }
                    };
                    // When every bank is full, inspect existing history first. A chunk
                    // can consist entirely of visited candidates and require no new rows.
                    // New candidates spill and cause growth in the following round.
                    let segments = &self.segments[shard];
                    let pass = segments
                        .iter()
                        .position(|v| v.banks[bank as usize] < v.desc.capacity)
                        .unwrap_or_else(|| segments.len().saturating_sub(1));
                    let tile = if self.strategy == SegmentStrategy::Batch {
                        self.batch_tile
                    } else {
                        selected_max.max(1)
                    };
                    let source_total = if self.batch_offsets.is_some() {
                        self.batch_offsets_host[shard * (p.world as usize + 1) + p.world as usize]
                    } else {
                        selected_max
                    };
                    let mut raw = RawTileCursor::new(source_total, tile).map_err(str::to_owned)?;
                    let (raw_begin, selected) = raw.next_tile().unwrap_or((0, 0));
                    Ok(OwnerProgress {
                        shard,
                        pass,
                        round: 0,
                        selected,
                        cap_probe: false,
                        grow_runs: false,
                        raw_begin,
                        raw,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            while progress.iter().any(|v| v.selected != 0) {
                let _owner_lease = watchdog.map(OwnerWaveWatchdog::lease);
                let mut cold_filtered = self
                    .cold_history
                    .as_ref()
                    .filter(|cold| cold.rows() != 0)
                    .map(|_| vec![false; progress.len()]);
                if let Some(filtered) = &mut cold_filtered {
                    let OwnerInputs::Routed { local, remote, .. } = &inputs else {
                        return Err("EXACT_HISTORY_REQUIRES_BATCH_EXACT_TRAVERSAL".into());
                    };
                    // Payload completes on the base stream. A previous lane pass
                    // is already drained before either spill selection is reused.
                    crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                        cudaStreamSynchronize(self.base.stream.ptr)
                    })?;
                    for (i, v) in progress.iter_mut().enumerate() {
                        while v.round == 0 && v.selected != 0 {
                            let checkpoint =
                                || cold_history::checkpoint(boundary_stop.map_or(0, |stop| stop()));
                            match self.select_cold_misses(*local, *remote, v, i, checkpoint) {
                                Ok(0) => {
                                    (v.raw_begin, v.selected) = v.raw.next_tile().unwrap_or((0, 0));
                                }
                                Ok(count) => {
                                    v.selected = count;
                                    filtered[i] = true;
                                    break;
                                }
                                Err(error) => {
                                    match cold_history::stop_reason(&error) {
                                        1 => return Ok(cold_history::OWNER_CANCELLED),
                                        2 => return Ok(cold_history::OWNER_DEADLINE),
                                        _ => {}
                                    }
                                    self.last_resource = Some(serde_json::json!({
                                        "reason": "exact_cold_history_lookup",
                                        "detail": error,
                                        "rank": self.rank,
                                        "completed_depth": self.depth,
                                    }));
                                    return Ok(10);
                                }
                            }
                        }
                    }
                    if !progress.iter().any(|v| v.selected != 0) {
                        break;
                    }
                }
                // Prepare all descriptors and segment allocations before starting any lane.
                // cudaMemsetAsync initializes new segments on the main stream; that stream
                // must reach the barrier below before another stream observes them.
                let mut prepared: Vec<Option<OwnerPrepared>> =
                    (0..progress.len()).map(|_| None).collect();
                for (i, v) in progress.iter_mut().enumerate() {
                    if v.selected == 0 {
                        continue;
                    }
                    let inserted = v.pass == self.segments[v.shard].len();
                    let resolved = if inserted {
                        let spilled_rows = if v.round == 0 { 0 } else { v.selected };
                        self.make_segment_prepared(v.shard, v.grow_runs, spilled_rows)?
                    } else {
                        self.owner_prepared(v.shard, v.grow_runs)?
                    };
                    let Some(view) = resolved else {
                        eprintln!("SEGMENTED_RESOURCE rank={} phase=segment_or_descriptor_allocation detail={}",self.rank,self.last_resource.as_ref().map_or("unknown".to_owned(),|v|v.to_string()));
                        return Ok(10);
                    };
                    v.grow_runs = false;
                    prepared[i] = Some(view);
                }
                crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                    cudaStreamSynchronize(self.base.stream.ptr)
                })?;
                if let Some(max_lookup_series) = self.hash_lookup_limit {
                    // Preparation above can evict an index. Recheck each launching shard
                    // after all allocations. Rebuilding a snapshot only replaces snapshots
                    // of that shard, so successful consolidation needs one pass.
                    for v in progress.iter().filter(|v| v.selected != 0) {
                        let shard = v.shard;
                        let series = self.hash_shards[shard]
                            .as_ref()
                            .ok_or("SEGMENTED_HASH_DIRECTORY_MISSING")?
                            .searched_series();
                        if series <= max_lookup_series {
                            continue;
                        }
                        self.refresh_hash_series_snapshots(2, Some(shard))?;
                        let series = self.hash_shards[shard]
                            .as_ref()
                            .ok_or("SEGMENTED_HASH_DIRECTORY_MISSING")?
                            .searched_series();
                        if series > max_lookup_series {
                            self.last_resource = Some(serde_json::json!({
                             "reason":"hash_lookup_series_limit","rank":self.rank,
                             "completed_depth":self.depth,"shard":shard,
                             "series":series,"limit":max_lookup_series,
                            }));
                            return Ok(10);
                        }
                    }
                }
                if self.input_stats_active() {
                    for v in &progress {
                        if v.selected != 0 {
                            if v.round == 0 {
                                self.input_raw_tiles = self
                                    .input_raw_tiles
                                    .checked_add(1)
                                    .ok_or("SEGMENTED_INPUT_STATS_OVERFLOW")?;
                                self.input_raw_elements = self
                                    .input_raw_elements
                                    .checked_add(u64::from(v.selected))
                                    .ok_or("SEGMENTED_INPUT_STATS_OVERFLOW")?;
                            } else {
                                self.input_spill_tiles = self
                                    .input_spill_tiles
                                    .checked_add(1)
                                    .ok_or("SEGMENTED_INPUT_STATS_OVERFLOW")?;
                                self.input_spill_elements = self
                                    .input_spill_elements
                                    .checked_add(u64::from(v.selected))
                                    .ok_or("SEGMENTED_INPUT_STATS_OVERFLOW")?;
                            }
                        }
                    }
                }
                let mut launched = vec![false; progress.len()];
                let mut merge_launched = vec![false; progress.len()];
                let launch_result = (|| -> Result<()> {
                    for (i, v) in progress.iter().enumerate() {
                        if v.selected == 0 {
                            continue;
                        }
                        let lane = &self.lanes[i];
                        let st = lane.stream.ptr;
                        let active = &self.segments[v.shard][v.pass];
                        let d = prepared[i].as_ref().ok_or("SEGMENTED_DESCRIPTOR_MISSING")?;
                        // Drain this lane even when a later submission fails: the mapping kernel,
                        // memset and events may already be in flight.
                        launched[i] = true;
                        if i == 0 && v.round == 0 {
                            if let Some(q) = probe.as_deref_mut() {
                                q.start_owner(st)?;
                            }
                        }
                        if timed {
                            lane.timing
                                .as_ref()
                                .ok_or("SEGMENTED_HASH_TIMING_MISSING")?
                                .record(0, st)?;
                        }
                        let selection: *const u32 =
                            if cold_filtered.as_ref().is_some_and(|filtered| filtered[i]) {
                                lane.spill[1].ptr.cast()
                            } else if v.round == 0 {
                                if let Some(offsets) = &self.batch_offsets {
                                    let bytes = v
                                        .shard
                                        .checked_mul(p.world as usize + 1)
                                        .and_then(|x| x.checked_mul(4))
                                        .ok_or("SEGMENTED_OFFSET_SIZE")?;
                                    let out = lane.spill[1].ptr.cast::<u32>();
                                    let f = self
                                        .batch_dense_origins
                                        .ok_or("SEGMENT_STRATEGY_BATCH_NATIVE_ABI_MISSING")?;
                                    crate::generic_native::checked!(
                                        mgbfs_segmented_dense_origins,
                                        unsafe {
                                            f(
                                                offsets.at(bytes),
                                                p.world,
                                                p.queue_capacity,
                                                v.raw_begin,
                                                v.selected,
                                                out,
                                                st,
                                            )
                                        }
                                    )?;
                                    out.cast_const()
                                } else {
                                    ptr::null()
                                }
                            } else {
                                lane.spill[(v.round - 1) % 2].ptr.cast()
                            };
                        let raw_begin = if v.round == 0 && selection.is_null() {
                            v.raw_begin
                        } else {
                            0
                        };
                        let sealed = d.sealed;
                        crate::generic_native::checked!(cudaMemsetAsync, unsafe {
                            cudaMemsetAsync(lane.control.ptr, 0, 12, st)
                        })?;
                        let (
                            local,
                            remote,
                            route_rank,
                            route_world,
                            route_shard,
                            route_shards,
                            route_capacity,
                            visible,
                        ) = match &inputs {
                            OwnerInputs::Routed {
                                local,
                                remote,
                                visible,
                                ..
                            } => (
                                *local,
                                *remote,
                                self.rank,
                                p.world,
                                v.shard as u32,
                                p.shards,
                                p.queue_capacity,
                                *visible,
                            ),
                            OwnerInputs::Compact { shards, .. } => {
                                let input = shards[wave_start + i];
                                (input.queue, input.queue, 0, 1, 0, 1, input.rows, input.rows)
                            }
                        };
                        let byte_wire = match &inputs {
                            OwnerInputs::Compact { shards, config }
                                if shards[wave_start + i].byte_wire =>
                            {
                                config.byte_wire_owner
                            }
                            _ => None,
                        };
                        let packet_timing = self
                            .packet_pipeline_timing
                            .as_ref()
                            .filter(|_| packet_config.is_some());
                        if let Some(diagnostics) = packet_timing {
                            diagnostics.begin_owner(i, st);
                        }
                        let status = unsafe {
                            if let Some((bits, owner)) = byte_wire {
                                owner(
                                    bits,
                                    p.elements,
                                    u32::from(self.strategy == SegmentStrategy::Warp),
                                    local.records,
                                    route_capacity,
                                    selection,
                                    v.selected,
                                    sealed,
                                    d.descriptor_count,
                                    active.desc,
                                    bank,
                                    active.counts.at(bank as usize * 8),
                                    lane.spill[v.round % 2].ptr.cast(),
                                    lane.control.at(0),
                                    lane.control.at(4),
                                    if self.capacity_limit.is_some() {
                                        self.control.at(24)
                                    } else {
                                        ptr::null_mut()
                                    },
                                    self.capacity_limit.unwrap_or(0),
                                    st,
                                )
                            } else if let Some(b) = &self.bitmap {
                                let mut destination = active.desc;
                                if let Some(dense) = &b.dense {
                                    // Zero and u32::MAX are bitmap kinds. Only the
                                    // indexed kind has a header before its words.
                                    destination.banks = dense.destination_kind();
                                    destination.states = dense.bank(bank).cast();
                                }
                                if let Some(packed) = self.pack4.filter(|_| {
                                    packet_config
                                        .and_then(PacketConfig::direct_rank_action)
                                        .is_none()
                                }) {
                                    let owner = if let Some(config) = packet_config {
                                        config
                                            .pack4_owner
                                            .ok_or("SEGMENT_PACKET_PACK4_OWNER_ABI_UNAVAILABLE")?
                                    } else {
                                        packed.fns.owner
                                    };
                                    owner(
                                        Pack4OwnerArgs {
                                            dictionary: packed.dictionary,
                                            elements: p.elements,
                                            state_bytes: p.state_bytes,
                                            packed: u32::from(p.packed_candidates()),
                                            local: local.states,
                                            remote: remote.states,
                                            local_meta: local.records.cast(),
                                            remote_meta: remote.records.cast(),
                                            local_counts: local.counts.cast(),
                                            remote_counts: remote.counts.cast(),
                                            rank: self.rank,
                                            world: p.world,
                                            owner: b.owner,
                                            total: b.domain.total,
                                            owner_len: b.owner_len,
                                            bits: b.bits.ptr.cast(),
                                            shard: v.shard as u32,
                                            shards: p.shards,
                                            q: route_capacity,
                                            visible,
                                            selection,
                                            selected: v.selected,
                                            capacity: destination.capacity,
                                            banks: destination.banks,
                                            bank,
                                            rows: destination.states.cast(),
                                            accepted: active.counts.at(bank as usize * 8),
                                            global_count: if self.capacity_limit.is_some() {
                                                self.control.at(24)
                                            } else {
                                                ptr::null_mut()
                                            },
                                            global_limit: self.capacity_limit.unwrap_or(0),
                                            spill: lane.spill[v.round % 2].ptr.cast(),
                                            spill_count: lane.control.at(0),
                                            error: lane.control.at(4),
                                        },
                                        st,
                                    )
                                } else if let Some(config) = packet_config {
                                    let scratch = lane
                                        .scratch
                                        .as_ref()
                                        .map_or((ptr::null_mut(), 0), |scratch| {
                                            (scratch.ptr, scratch.bytes)
                                        });
                                    let args = BitmapPacketOwnerArgs {
                                        state_bytes: p.state_bytes,
                                        // Rank records carry the destination ID directly.
                                        packed: u32::from(
                                            p.packed_candidates() && b.weighted_owners.is_none(),
                                        ),
                                        elements: p.elements,
                                        states: local.states,
                                        records: local.records.cast(),
                                        counts: local.counts,
                                        world: p.world,
                                        owner: b.owner,
                                        shard: v.shard as u32,
                                        shards: p.shards,
                                        total: b.domain.total,
                                        owner_len: b.owner_len,
                                        bits: b.bits.ptr.cast(),
                                        capacity: route_capacity,
                                        visible,
                                        selection,
                                        selected: v.selected,
                                        raw_begin,
                                        active: destination,
                                        bank,
                                        accepted: active.counts.at(bank as usize * 8),
                                        spill: lane.spill[v.round % 2].ptr.cast(),
                                        spill_count: lane.control.at(0),
                                        error: lane.control.at(4),
                                        global_count: if self.capacity_limit.is_some() {
                                            self.control.at(24)
                                        } else {
                                            ptr::null_mut()
                                        },
                                        limit: self.capacity_limit.unwrap_or(0),
                                        scratch: scratch.0,
                                        scratch_bytes: scratch.1,
                                    };
                                    if let Some(f) = config.weighted_bitmap_owner {
                                        f(&args, 0, b.owner_boundary, st)
                                    } else if self.strategy == SegmentStrategy::Batch {
                                        let f = config
                                            .bitmap_batch
                                            .ok_or("SEGMENT_PACKET_BITMAP_OWNER_ABI_UNAVAILABLE")?;
                                        f(&args, st)
                                    } else {
                                        let f = config
                                            .bitmap_owner
                                            .ok_or("SEGMENT_PACKET_BITMAP_OWNER_ABI_UNAVAILABLE")?;
                                        f(
                                            &args,
                                            u32::from(self.strategy == SegmentStrategy::Warp),
                                            st,
                                        )
                                    }
                                } else if self.strategy == SegmentStrategy::Batch {
                                    let scratch = lane
                                        .scratch
                                        .as_ref()
                                        .ok_or("SEGMENTED_BATCH_LANE_SCRATCH_MISSING")?;
                                    mgbfs_bitmap_accept_batch(
                                        p.state_bytes,
                                        u32::from(p.packed_candidates()),
                                        p.elements,
                                        local.states,
                                        remote.states,
                                        local.records.cast(),
                                        remote.records.cast(),
                                        local.counts.cast(),
                                        remote.counts.cast(),
                                        route_rank,
                                        route_world,
                                        b.owner,
                                        b.domain.total,
                                        b.owner_len,
                                        b.bits.ptr.cast(),
                                        route_shard,
                                        route_shards,
                                        route_capacity,
                                        visible,
                                        selection,
                                        v.selected,
                                        raw_begin,
                                        destination,
                                        bank,
                                        active.counts.at(bank as usize * 8),
                                        lane.spill[v.round % 2].ptr.cast(),
                                        lane.control.at(0),
                                        lane.control.at(4),
                                        if self.capacity_limit.is_some() {
                                            self.control.at(24)
                                        } else {
                                            ptr::null_mut()
                                        },
                                        self.capacity_limit.unwrap_or(0),
                                        scratch.ptr,
                                        scratch.bytes,
                                        st,
                                    )
                                } else if self.strategy == SegmentStrategy::Warp {
                                    mgbfs_bitmap_accept_grouped(
                                        p.state_bytes,
                                        u32::from(p.packed_candidates()),
                                        p.elements,
                                        local.states,
                                        remote.states,
                                        local.records.cast(),
                                        remote.records.cast(),
                                        local.counts.cast(),
                                        remote.counts.cast(),
                                        route_rank,
                                        route_world,
                                        b.owner,
                                        b.domain.total,
                                        b.owner_len,
                                        b.bits.ptr.cast(),
                                        route_shard,
                                        route_shards,
                                        route_capacity,
                                        visible,
                                        selection,
                                        v.selected,
                                        destination,
                                        bank,
                                        active.counts.at(bank as usize * 8),
                                        lane.spill[v.round % 2].ptr.cast(),
                                        lane.control.at(0),
                                        lane.control.at(4),
                                        if self.capacity_limit.is_some() {
                                            self.control.at(24)
                                        } else {
                                            ptr::null_mut()
                                        },
                                        self.capacity_limit.unwrap_or(0),
                                        st,
                                    )
                                } else {
                                    mgbfs_bitmap_accept(
                                        p.state_bytes,
                                        u32::from(p.packed_candidates()),
                                        p.elements,
                                        local.states,
                                        remote.states,
                                        local.records.cast(),
                                        remote.records.cast(),
                                        local.counts.cast(),
                                        remote.counts.cast(),
                                        route_rank,
                                        route_world,
                                        b.owner,
                                        b.domain.total,
                                        b.owner_len,
                                        b.bits.ptr.cast(),
                                        route_shard,
                                        route_shards,
                                        route_capacity,
                                        visible,
                                        selection,
                                        v.selected,
                                        destination,
                                        bank,
                                        active.counts.at(bank as usize * 8),
                                        lane.spill[v.round % 2].ptr.cast(),
                                        lane.control.at(0),
                                        lane.control.at(4),
                                        if self.capacity_limit.is_some() {
                                            self.control.at(24)
                                        } else {
                                            ptr::null_mut()
                                        },
                                        self.capacity_limit.unwrap_or(0),
                                        st,
                                    )
                                }
                            } else if self.strategy == SegmentStrategy::Batch {
                                let scratch = lane
                                    .scratch
                                    .as_ref()
                                    .ok_or("SEGMENTED_BATCH_LANE_SCRATCH_MISSING")?;
                                let directory = self.hash_shards[v.shard]
                                    .as_ref()
                                    .map(|item| item.snapshot_directory());
                                let view = directory
                                    .as_ref()
                                    .map_or(ptr::null(), |view| view as *const HashSeriesDirectory);
                                let timing = lane.timing.as_ref().filter(|_| timed);
                                macro_rules! accept_batch {
        ($accept:expr $(,$extra:expr)*) => {
         ($accept)(p.state_bytes,u32::from(p.packed_candidates()),p.elements,
          local.states,remote.states,local.records.cast(),remote.records.cast(),local.counts.cast(),remote.counts.cast(),
          route_rank,route_world,route_shard,route_shards,route_capacity,visible,selection,v.selected,raw_begin,
          d.hash_segments,d.hash_count,u32::try_from(v.pass).map_err(|_|"SEGMENTED_DESCRIPTOR_SIZE")?,
          bank,d.hash_runs,d.hash_run_count,d.hash_run_capacity,active.counts.at(bank as usize*8),
          lane.spill[v.round%2].ptr.cast(),lane.control.at(0),lane.control.at(4),
          if self.capacity_limit.is_some(){self.control.at(24)}else{ptr::null_mut()},
          self.capacity_limit.unwrap_or(0),scratch.ptr,scratch.bytes,
          timing.map_or(ptr::null_mut(), |timing| timing.events[2]),
          timing.map_or(ptr::null_mut(), |timing| timing.events[3]),
          timing.map_or(ptr::null_mut(), |timing| timing.misses.ptr.cast()),st,view,
          self.hash_lookup_limit.unwrap_or(0) $(,$extra)*)
        };
       }
                                if let Some(nearest) = &self.nearest {
                                    accept_batch!(
                                        nearest.fns.accept,
                                        active.parents,
                                        p.world,
                                        self.base.generators
                                    )
                                } else {
                                    let accept = timing
                                        .and_then(|timing| timing.exact)
                                        .unwrap_or(mgbfs_hash_batch_accept_profiled_v6);
                                    accept_batch!(accept)
                                }
                            } else if p.state_bytes == 1 {
                                if self.strategy == SegmentStrategy::Warp {
                                    mgbfs_segmented_accept_routes_limited_grouped_u8(
                                        p.elements,
                                        local.states.cast(),
                                        remote.states.cast(),
                                        local.records.cast(),
                                        remote.records.cast(),
                                        local.counts.cast(),
                                        remote.counts.cast(),
                                        route_rank,
                                        route_world,
                                        route_shard,
                                        route_shards,
                                        route_capacity,
                                        visible,
                                        u32::from(p.packed_candidates()),
                                        selection,
                                        v.selected,
                                        sealed,
                                        d.descriptor_count,
                                        active.desc,
                                        bank,
                                        active.counts.at(bank as usize * 8),
                                        ptr::null_mut(),
                                        lane.spill[v.round % 2].ptr.cast(),
                                        lane.control.at(0),
                                        lane.control.at(4),
                                        if self.capacity_limit.is_some() {
                                            self.control.at(24)
                                        } else {
                                            ptr::null_mut()
                                        },
                                        self.capacity_limit.unwrap_or(0),
                                        st,
                                    )
                                } else {
                                    mgbfs_segmented_accept_routes_limited_u8(
                                        p.elements,
                                        local.states.cast(),
                                        remote.states.cast(),
                                        local.records.cast(),
                                        remote.records.cast(),
                                        local.counts.cast(),
                                        remote.counts.cast(),
                                        route_rank,
                                        route_world,
                                        route_shard,
                                        route_shards,
                                        route_capacity,
                                        visible,
                                        u32::from(p.packed_candidates()),
                                        selection,
                                        v.selected,
                                        sealed,
                                        d.descriptor_count,
                                        active.desc,
                                        bank,
                                        active.counts.at(bank as usize * 8),
                                        ptr::null_mut(),
                                        lane.spill[v.round % 2].ptr.cast(),
                                        lane.control.at(0),
                                        lane.control.at(4),
                                        if self.capacity_limit.is_some() {
                                            self.control.at(24)
                                        } else {
                                            ptr::null_mut()
                                        },
                                        self.capacity_limit.unwrap_or(0),
                                        st,
                                    )
                                }
                            } else {
                                if self.strategy == SegmentStrategy::Warp {
                                    mgbfs_segmented_accept_routes_limited_grouped_i64(
                                        p.elements,
                                        local.states.cast(),
                                        remote.states.cast(),
                                        local.records.cast(),
                                        remote.records.cast(),
                                        local.counts.cast(),
                                        remote.counts.cast(),
                                        route_rank,
                                        route_world,
                                        route_shard,
                                        route_shards,
                                        route_capacity,
                                        visible,
                                        selection,
                                        v.selected,
                                        sealed,
                                        d.descriptor_count,
                                        active.desc,
                                        bank,
                                        active.counts.at(bank as usize * 8),
                                        ptr::null_mut(),
                                        lane.spill[v.round % 2].ptr.cast(),
                                        lane.control.at(0),
                                        lane.control.at(4),
                                        if self.capacity_limit.is_some() {
                                            self.control.at(24)
                                        } else {
                                            ptr::null_mut()
                                        },
                                        self.capacity_limit.unwrap_or(0),
                                        st,
                                    )
                                } else {
                                    mgbfs_segmented_accept_routes_limited_i64(
                                        p.elements,
                                        local.states.cast(),
                                        remote.states.cast(),
                                        local.records.cast(),
                                        remote.records.cast(),
                                        local.counts.cast(),
                                        remote.counts.cast(),
                                        route_rank,
                                        route_world,
                                        route_shard,
                                        route_shards,
                                        route_capacity,
                                        visible,
                                        selection,
                                        v.selected,
                                        sealed,
                                        d.descriptor_count,
                                        active.desc,
                                        bank,
                                        active.counts.at(bank as usize * 8),
                                        ptr::null_mut(),
                                        lane.spill[v.round % 2].ptr.cast(),
                                        lane.control.at(0),
                                        lane.control.at(4),
                                        if self.capacity_limit.is_some() {
                                            self.control.at(24)
                                        } else {
                                            ptr::null_mut()
                                        },
                                        self.capacity_limit.unwrap_or(0),
                                        st,
                                    )
                                }
                            }
                        };
                        crate::generic_native::checked!(mgbfs_segmented_accept_routes, status)?;
                        if let Some(diagnostics) = packet_timing {
                            diagnostics.end_owner(i, st);
                        }
                        if timed {
                            lane.timing
                                .as_ref()
                                .ok_or("SEGMENTED_HASH_TIMING_MISSING")?
                                .record(1, st)?;
                        }
                        if !d.hash_run_count.is_null() && self.batch_merge_enabled {
                            let item = self.hash_shards[v.shard]
                                .as_ref()
                                .ok_or("SEGMENTED_HASH_DIRECTORY_MISSING")?;
                            // A directory-full tile spills all fresh candidates without
                            // publishing. Tail compaction can free an entry before replay.
                            // Never merge the first unindexed append with a run already in
                            // the snapshot. Both input runs must be strictly inside the tail.
                            let replaced = item.replaced_runs();
                            if (replaced == 0 && item.host_count > 0)
                                || item.host_count.saturating_sub(replaced) >= 2
                            {
                                let scratch = lane
                                    .scratch
                                    .as_ref()
                                    .ok_or("SEGMENTED_BATCH_LANE_SCRATCH_MISSING")?;
                                if timed {
                                    lane.timing
                                        .as_ref()
                                        .ok_or("SEGMENTED_HASH_TIMING_MISSING")?
                                        .record(4, st)?;
                                }
                                crate::generic_native::checked!(
                                    mgbfs_hash_batch_compact_tail_v2,
                                    unsafe {
                                        mgbfs_hash_batch_compact_tail_v2(
                                            p.state_bytes,
                                            p.elements,
                                            d.hash_segments,
                                            d.hash_count,
                                            d.hash_runs,
                                            d.hash_run_count,
                                            self.batch_merge_rows,
                                            scratch.ptr,
                                            scratch.bytes,
                                            lane.control.at(8),
                                            lane.control.at(4),
                                            st,
                                        )
                                    }
                                )?;
                                merge_launched[i] = true;
                                if timed {
                                    lane.timing
                                        .as_ref()
                                        .ok_or("SEGMENTED_HASH_TIMING_MISSING")?
                                        .record(5, st)?;
                                }
                            }
                        }
                        if i == 0 && v.round == 0 {
                            if let Some(q) = probe.as_deref_mut() {
                                q.end_owner(st)?;
                            }
                        }
                        if let Some(host) = &lane.host {
                            crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                                cudaMemcpyAsync(host.ptr.cast(), lane.control.ptr, 8, 2, st)
                            })?;
                            crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                                cudaMemcpyAsync(
                                    host.ptr.add(2).cast(),
                                    active.counts.at::<c_void>(bank as usize * 8),
                                    8,
                                    2,
                                    st,
                                )
                            })?;
                            if !d.hash_run_count.is_null() {
                                crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                                    cudaMemcpyAsync(
                                        host.ptr.add(4).cast(),
                                        d.hash_run_count.cast(),
                                        4,
                                        2,
                                        st,
                                    )
                                })?;
                                crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                                    cudaMemcpyAsync(
                                        host.ptr.add(5).cast(),
                                        lane.control.at::<c_void>(8),
                                        4,
                                        2,
                                        st,
                                    )
                                })?;
                            }
                        }
                    }
                    Ok(())
                })();
                // Drain every launched lane even if another launch failed, before its
                // descriptors or input queues can be freed or recycled.
                let mut failure = launch_result.err();
                let mut all_ready = false;
                if failure.is_none() {
                    if let Some(pump) = pump.as_mut() {
                        let started = std::time::Instant::now();
                        let mut pending: Vec<_> = self
                            .lanes
                            .iter()
                            .zip(&launched)
                            .zip(&progress)
                            .filter_map(|((lane, &submitted), entry)| {
                                submitted.then_some((entry.shard, lane.stream.ptr))
                            })
                            .collect();
                        while !pending.is_empty() {
                            pending.retain(|&(_, stream)| {
                                match unsafe { cudaStreamQuery(stream) } {
                                    0 => false,
                                    600 => true,
                                    status => {
                                        if failure.is_none() {
                                            failure = Some(format!(
                                                "SEGMENTED_OWNER_STREAM_QUERY_{status}"
                                            ));
                                        }
                                        false
                                    }
                                }
                            });
                            if failure.is_some() || pending.is_empty() {
                                break;
                            }
                            if let Err(error) = pump(&pending) {
                                failure = Some(error);
                                break;
                            }
                            if started.elapsed() < std::time::Duration::from_micros(100) {
                                std::thread::yield_now();
                            } else {
                                std::thread::sleep(std::time::Duration::from_micros(50));
                            }
                        }
                        all_ready = failure.is_none();
                    }
                }
                if !all_ready {
                    for (i, lane) in self.lanes.iter().enumerate().take(progress.len()) {
                        if launched[i] {
                            if let Err(e) =
                                crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                                    cudaStreamSynchronize(lane.stream.ptr)
                                })
                            {
                                if failure.is_none() {
                                    failure = Some(e)
                                }
                            }
                        }
                    }
                }
                if let Some(e) = failure {
                    return Err(e);
                }
                let mut owner_error = 0;
                let mut compact_repeat = vec![false; progress.len()];
                for (i, v) in progress.iter_mut().enumerate() {
                    if !launched[i] {
                        continue;
                    }
                    let lane = &self.lanes[i];
                    let active = &self.segments[v.shard][v.pass];
                    let mut values = [0u32; 6];
                    // The regular lane drain above already covers the timing
                    // events, including the last kernel of a replay pass.
                    if let Some(diagnostics) = self
                        .packet_pipeline_timing
                        .as_ref()
                        .filter(|_| packet_config.is_some())
                    {
                        diagnostics.collect_owner(i, v.round != 0);
                    }
                    if timed {
                        let t = lane
                            .timing
                            .as_ref()
                            .ok_or("SEGMENTED_HASH_TIMING_MISSING")?;
                        self.hash_owner_ms += t.elapsed(0, 1)?;
                        self.hash_lookup_ms += t.elapsed(2, 3)?;
                        if merge_launched[i] {
                            self.hash_merge_ms += t.elapsed(4, 5)?;
                        }
                    }
                    if let Some(host) = &lane.host {
                        unsafe {
                            ptr::copy_nonoverlapping(
                                host.ptr,
                                values.as_mut_ptr(),
                                if prepared[i].as_ref().unwrap().hash_run_count.is_null() {
                                    4
                                } else {
                                    6
                                },
                            );
                        }
                    } else {
                        crate::generic_native::checked!(cudaMemcpy, unsafe {
                            cudaMemcpy(values.as_mut_ptr().cast(), lane.control.ptr, 8, 2)
                        })?;
                        crate::generic_native::checked!(cudaMemcpy, unsafe {
                            cudaMemcpy(
                                (&mut values[2] as *mut u32).cast(),
                                active.counts.at::<c_void>(bank as usize * 8),
                                8,
                                2,
                            )
                        })?;
                        let d = prepared[i].as_ref().ok_or("SEGMENTED_DESCRIPTOR_MISSING")?;
                        if !d.hash_run_count.is_null() {
                            crate::generic_native::checked!(cudaMemcpy, unsafe {
                                cudaMemcpy(
                                    (&mut values[4] as *mut u32).cast(),
                                    d.hash_run_count.cast(),
                                    4,
                                    2,
                                )
                            })?;
                            crate::generic_native::checked!(cudaMemcpy, unsafe {
                                cudaMemcpy(
                                    (&mut values[5] as *mut u32).cast(),
                                    lane.control.at::<c_void>(8),
                                    4,
                                    2,
                                )
                            })?;
                        }
                    }
                    if self.layer_stats_active() {
                        // Spill records include retries, so this is traffic, not unique states.
                        self.profile_spill =
                            self.profile_spill.saturating_add(u64::from(values[0]));
                        self.profile_owner_passes = self.profile_owner_passes.saturating_add(1);
                    }
                    let accepted = u64::from(values[2]) | (u64::from(values[3]) << 32);
                    let sorted = self.strategy == SegmentStrategy::Batch && self.bitmap.is_none();
                    let allowed = if sorted {
                        8 | 16 | 256
                    } else if self.pack4.is_some()
                        || matches!(
                            self.strategy,
                            SegmentStrategy::Warp | SegmentStrategy::Batch
                        )
                    {
                        8 | 16
                    } else {
                        8
                    };
                    if values[0] > v.selected
                        || accepted > active.desc.capacity
                        || (values[1] & !allowed) != 0
                    {
                        owner_error = owner_error.max(100 + (values[1] & !allowed).max(1));
                        continue;
                    }
                    if sorted {
                        let hs = self.hash_shards[v.shard]
                            .as_mut()
                            .ok_or("SEGMENTED_HASH_DIRECTORY_MISSING")?;
                        if values[4] > hs.capacity {
                            owner_error = owner_error.max(104);
                            continue;
                        }
                        // This shard's single lane has drained. The host count still describes
                        // the lookup's input directory, before this tile's publish or merge.
                        let series = hs.searched_series();
                        hs.lookup_max_series = hs.lookup_max_series.max(series);
                        if timed {
                            self.hash_lookup_directory_runs.observe(series)?;
                            self.hash_snapshot_timed_lookups += u64::from(!hs.snapshots.is_empty());
                        }
                        hs.observe(values[4], timed);
                        match values[5] {
                            0 => {}
                            1 => {
                                hs.merged_runs += 1;
                                compact_repeat[i] = true
                            }
                            2 => hs.deferred_merges += 1,
                            _ => {
                                owner_error = owner_error.max(106);
                                continue;
                            }
                        }
                    }
                    let seg = &mut self.segments[v.shard][v.pass];
                    let old = seg.banks[bank as usize];
                    if accepted < old {
                        owner_error = owner_error.max(101);
                        continue;
                    }
                    self.bank_totals[bank as usize] = self.bank_totals[bank as usize]
                        .checked_add(accepted - old)
                        .ok_or("SEGMENTED_BANK_TOTAL_OVERFLOW")?;
                    let live = self.bank_totals.iter().try_fold(0u64, |a, &v| {
                        a.checked_add(v).ok_or("SEGMENTED_LIVE_COUNT_OVERFLOW")
                    })?;
                    self.peak_live_rows = self.peak_live_rows.max(live.checked_sub(self.future_retired_rows).ok_or("FUTURE_RETIRE_LOGICAL_COUNT")?);
                    seg.banks[bank as usize] = accepted;
                    if values[1] & 256 != 0 {
                        if !sorted || values[1] & (8 | 16) != 0 || values[0] == 0 || accepted != old
                        {
                            owner_error = owner_error.max(105);
                            continue;
                        }
                        v.selected = values[0];
                        v.round += 1;
                        v.grow_runs = true;
                        continue;
                    }
                    if values[1] & 8 != 0 {
                        let mut observed = 0u64;
                        crate::generic_native::checked!(cudaMemcpy, unsafe {
                            cudaMemcpy(
                                (&mut observed as *mut u64).cast(),
                                self.control.at::<c_void>(24),
                                8,
                                2,
                            )
                        })?;
                        if let Some(limit) = self.capacity_limit {
                            eprintln!(
                                "SEGMENTED_CAPACITY_OBSERVED rank={} limit={} count={}",
                                self.rank, limit, observed
                            );
                            if observed > limit {
                                owner_error = owner_error.max(199)
                            } else {
                                self.last_resource = Some(
                                    serde_json::json!({"reason":"user_capacity","rank":self.rank,"completed_depth":self.depth,"target_depth":self.depth.saturating_add(1),"shard":v.shard,"bank":bank,"limit_states":limit,"observed_states":observed}),
                                );
                                owner_error = owner_error.max(10)
                            }
                        } else {
                            owner_error = owner_error.max(199)
                        }
                        continue;
                    }
                    // Upper bound on possible tombstones, used for conservative rehashing.
                    seg.retired = seg.retired.saturating_add(u64::from(values[0]));
                    if self.pack4.is_some()
                        || matches!(
                            self.strategy,
                            SegmentStrategy::Warp | SegmentStrategy::Batch
                        )
                    {
                        let mut observed = 0u64;
                        if self.capacity_limit.is_some() {
                            crate::generic_native::checked!(cudaMemcpy, unsafe {
                                cudaMemcpy(
                                    (&mut observed as *mut u64).cast(),
                                    self.control.at::<c_void>(24),
                                    8,
                                    2,
                                )
                            })?;
                        }
                        let decision = owner_decision(
                            values[0],
                            self.capacity_limit,
                            observed,
                            accepted == seg.desc.capacity,
                            values[1] & 16 != 0,
                            v.cap_probe,
                            accepted > old,
                        )
                        .map_err(str::to_owned)?;
                        v.selected = values[0];
                        match decision {
                            OwnerDecision::Done => {
                                // Never advance the raw cursor until the filtered spill is drained.
                                // Keep the same bank even if full: the new tile may be duplicate-only.
                                if let Some((begin, count)) = v.raw.next_tile() {
                                    v.raw_begin = begin;
                                    v.selected = count;
                                    v.round = 0;
                                    v.cap_probe = false;
                                }
                            }
                            OwnerDecision::Same(probe) => {
                                v.cap_probe = probe;
                                v.round += 1;
                            }
                            OwnerDecision::Next => {
                                v.cap_probe = false;
                                v.pass += 1;
                                v.round += 1;
                            }
                            OwnerDecision::Exhausted => {
                                let limit = self
                                    .capacity_limit
                                    .ok_or("SEGMENT_CAP_RETRY_WITHOUT_LIMIT")?;
                                self.last_resource = Some(
                                    serde_json::json!({"reason":"user_capacity","rank":self.rank,"completed_depth":self.depth,"target_depth":self.depth.saturating_add(1),"shard":v.shard,"bank":bank,"limit_states":limit,"observed_states":observed}),
                                );
                                owner_error = owner_error.max(10);
                            }
                        }
                    } else {
                        v.selected = values[0];
                        v.pass += 1;
                        v.round += 1;
                    }
                }
                if owner_error != 0 {
                    return Ok(owner_error);
                }
                self.compact_hash_more(&prepared, &progress, &mut compact_repeat)?;
                for v in progress.iter_mut().filter(|v| v.grow_runs) {
                    let directory = self.hash_shards[v.shard]
                        .as_ref()
                        .ok_or("SEGMENTED_HASH_DIRECTORY_MISSING")?;
                    v.grow_runs = directory.host_count >= directory.capacity;
                }
            }
        }
        Ok(0)
    }
}
