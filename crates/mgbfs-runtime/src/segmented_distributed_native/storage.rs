//! Rank-local segment allocation, owner descriptors and empty extent reclamation.

use super::{
    dense::DenseBitmap,
    hash_index::{hash_directory_bytes, initial_hash_run_capacity},
    mgbfs_hash_extent_remap_v1, BatchHashRun, BatchHashSegment, DescriptorCache, OwnerPrepared,
    RawBuffer, Segment, SegmentDescriptor, SegmentedDistributedBfs, PATH_PARENT_BYTES,
};
use crate::{
    segmented_history::{
        fit_packed_bitmap_segment_layout, fit_segment_layout_compact,
        fit_sorted_segment_layout_with_row_metadata, SegmentLayout,
    },
    segmented_strategy::SegmentStrategy,
};
use mgbfs_core::Result;
use mgbfs_cuda::ffi::{cudaMemcpy, cudaMemcpyAsync, cudaMemsetAsync, cudaStreamSynchronize};
use std::{ffi::c_void, ptr};

impl SegmentedDistributedBfs {
    fn parent_host_bytes(&self) -> u64 {
        self.segments
            .iter()
            .flatten()
            .chain(self.spare_hash_segment.iter())
            .filter_map(|segment| segment.mapped_parents.as_ref())
            .map(RawBuffer::mapped_bytes)
            .sum()
    }

    pub(super) fn release_spare_hash_segment(&mut self) {
        if let Some(segment) = self.spare_hash_segment.take() {
            self.remaining_bytes += segment.device_bytes;
        }
    }

    fn make_segment_bounded(&mut self, shard: usize, max_rows: u64) -> Result<bool> {
        if max_rows == 0 {
            return Err("SEGMENTED_SEGMENT_RETRY_LIMIT".into());
        }
        let mapped = self.parent_host_limit != 0;
        let metadata_bytes = if self.nearest.is_some() && !mapped {
            PATH_PARENT_BYTES
        } else {
            0
        };
        // A private test failpoint triggers a real, bounded, oversized cudaMalloc
        // on this rank only after several complete layers. It never fills VRAM.
        if !self.test_oom_done {
            if let Ok(v) = std::env::var("MGBFS_SEGMENT_TEST_REAL_OOM_AFTER_DEPTH") {
                let threshold = v.parse::<u64>().map_err(|_| "SEGMENTED_TEST_OOM_DEPTH")?;
                if self.depth >= threshold {
                    self.test_oom_done = true;
                    let (mut free, mut total) = (0usize, 0usize);
                    crate::generic_native::checked!(cudaMemGetInfo, unsafe {
                        mgbfs_cuda::native_owner::cudaMemGetInfo(&mut free, &mut total)
                    })?;
                    let requested = total
                        .checked_add(1024 * 1024)
                        .ok_or("SEGMENTED_TEST_OOM_SIZE")?;
                    match RawBuffer::try_new(requested, self.base.device)? {
                        None => {
                            self.last_resource = Some(
                                serde_json::json!({"reason":"cuda_allocation_test","rank":self.rank,"depth":self.depth,"shard":shard,"requested_bytes":requested,"device_free_bytes":free,"device_total_bytes":total}),
                            );
                            eprintln!("SEGMENTED_TEST_REAL_OOM rank={} depth={} requested={} total={} code=2",self.rank,self.depth,requested,total);
                            return Ok(false);
                        }
                        Some(v) => {
                            drop(v);
                            return Err(
                                "SEGMENTED_TEST_OOM_INCONCLUSIVE_ALLOCATION_SUCCEEDED".into()
                            );
                        }
                    }
                }
            }
        }
        let descriptor_peak=self.next_extent_descriptor_bytes(shard)?;
        let sorted = self.strategy == SegmentStrategy::Batch && self.bitmap.is_none();
        let (mut free, mut total) = (0usize, 0usize);
        crate::generic_native::checked!(cudaMemGetInfo, unsafe {
            mgbfs_cuda::native_owner::cudaMemGetInfo(&mut free, &mut total)
        })?;
        let preferred = self.layout.rows_per_bank.min(max_rows);
        if let Some(spare) = self.spare_hash_segment.take() {
            let headroom = self
                .remaining_bytes
                .min((free as u64).saturating_sub(self.reserve_bytes));
            if spare.desc.capacity == preferred && descriptor_peak <= headroom {
                let mut spare = spare;
                if let Err(error) = spare.reset_hash_extent(self.base.stream.ptr) {
                    self.remaining_bytes += spare.device_bytes;
                    return Err(error);
                }
                self.segments[shard].push(spare);
                self.hash_segment_reuses += 1;
                return Ok(true);
            }
            self.remaining_bytes += spare.device_bytes;
            drop(spare);
            crate::generic_native::checked!(cudaMemGetInfo, unsafe {
                mgbfs_cuda::native_owner::cudaMemGetInfo(&mut free, &mut total)
            })?;
        }
        // All live parent columns are included. A compatible spare was reused
        // above and an incompatible one was dropped. A failed device allocation
        // drops its uncommitted host column before we retry with fewer rows.
        let host_used = if mapped { self.parent_host_bytes() } else { 0 };
        let host_row = PATH_PARENT_BYTES * u64::from(self.layout.banks);
        const PAGE: u64 = 4096;
        let preferred = if mapped {
            let remaining = self.parent_host_limit.saturating_sub(host_used);
            let available_rows = (remaining / PAGE * PAGE) / host_row;
            if available_rows == 0 {
                self.last_resource = Some(serde_json::json!({
                    "reason":"path_parent_host_budget","rank":self.rank,
                    "completed_depth":self.depth,"shard":shard,
                    "host_limit_bytes":self.parent_host_limit,"host_used_bytes":host_used,
                    "requested_bytes":PAGE
                }));
                return Ok(false);
            }
            preferred.min(available_rows)
        } else {
            preferred
        };
        if sorted {
            let preferred_bytes = SegmentLayout::sorted_with_row_metadata(
                self.plan.elements,
                self.plan.state_bytes,
                preferred,
                self.layout.banks,
                metadata_bytes,
            )
            .map_err(str::to_owned)?
            .device_bytes;
            let available = self
                .remaining_bytes
                .min((free as u64).saturating_sub(self.reserve_bytes));
            if preferred_bytes.saturating_add(descriptor_peak) > available {
                let reclaimable: u64 = self
                    .hash_shards
                    .iter()
                    .flatten()
                    .flat_map(|item| &item.snapshots)
                    .map(|snapshot| snapshot.storage.device_bytes())
                    .sum();
                if reclaimable != 0 {
                    let after_reclaim = self.remaining_bytes.saturating_add(reclaimable).min(
                        (free as u64)
                            .saturating_add(reclaimable)
                            .saturating_sub(self.reserve_bytes),
                    );
                    let recovered_layout = fit_sorted_segment_layout_with_row_metadata(
                        self.plan.elements,
                        self.plan.state_bytes,
                        self.layout.banks,
                        preferred,
                        after_reclaim.saturating_sub(descriptor_peak),
                        metadata_bytes,
                    )
                    .map_err(str::to_owned)?;
                    if let Some(layout) = recovered_layout {
                        if self.reclaim_snapshots_for_storage(
                            layout.device_bytes.saturating_add(descriptor_peak),
                            free as u64,
                        )? {
                            crate::generic_native::checked!(cudaMemGetInfo, unsafe {
                                mgbfs_cuda::native_owner::cudaMemGetInfo(&mut free, &mut total)
                            })?;
                        }
                    }
                }
            }
        }
        let available = self
            .remaining_bytes
            .min((free as u64).saturating_sub(self.reserve_bytes));
        let budget = available.saturating_sub(descriptor_peak);
        let mut upper = preferred;
        let dense = self
            .bitmap
            .as_ref()
            .is_some_and(|state| state.dense.is_some());
        let mut allocation_failed = false;
        loop {
            let sorted = self.strategy == SegmentStrategy::Batch && self.bitmap.is_none();
            let fit = |rows, budget| {
                if dense {
                    let layout = DenseBitmap::counter_layout(rows);
                    Ok((layout.device_bytes <= budget).then_some(layout))
                } else if sorted {
                    fit_sorted_segment_layout_with_row_metadata(
                        self.plan.elements,
                        self.plan.state_bytes,
                        self.layout.banks,
                        rows,
                        budget,
                        metadata_bytes,
                    )
                } else if self.pack4.is_some() {
                    fit_packed_bitmap_segment_layout(
                        self.plan.elements,
                        self.layout.banks,
                        rows,
                        budget,
                    )
                } else {
                    fit_segment_layout_compact(
                        self.bitmap.is_some(),
                        self.plan.elements,
                        self.plan.state_bytes,
                        self.layout.banks,
                        rows,
                        budget,
                        self.compact_positions,
                    )
                }
            };
            let layout = fit(upper, budget).map_err(str::to_owned)?;
            let Some(layout) = layout else {
                let minimum = fit(1, u64::MAX)
                    .map_err(str::to_owned)?
                    .ok_or("SEGMENTED_LAYOUT_RANGE")?
                    .device_bytes;
                self.last_resource = Some(
                    serde_json::json!({"reason":if allocation_failed{"cuda_allocation"}else{"segment_budget"},"rank":self.rank,"completed_depth":self.depth,"target_depth":self.depth.saturating_add(1),"shard":shard,"requested_bytes":minimum.saturating_add(descriptor_peak),"preferred_segment_bytes":self.layout.device_bytes,"remaining_budget_bytes":self.remaining_bytes,"device_free_bytes":free,"device_total_bytes":total,"reserve_bytes":self.reserve_bytes,"descriptor_transient_bytes":descriptor_peak}),
                );
                return Ok(false);
            };
            let mapped_parents = if mapped {
                let bytes = layout
                    .rows_per_bank
                    .checked_mul(host_row)
                    .and_then(|n| n.div_ceil(PAGE).checked_mul(PAGE))
                    .filter(|&n| n <= self.parent_host_limit - host_used)
                    .ok_or("SEGMENT_ALLOCATION_RANGE")?;
                let allocation = RawBuffer::try_mapped(
                    usize::try_from(bytes).map_err(|_| "SEGMENT_ALLOCATION_RANGE")?,
                    self.base.device,
                )?;
                if allocation.is_none() {
                    if bytes > PAGE {
                        upper = layout.rows_per_bank / 2;
                        continue;
                    }
                    self.last_resource = Some(serde_json::json!({
                        "reason":"path_parent_host_allocation","rank":self.rank,
                        "completed_depth":self.depth,"shard":shard,
                        "host_limit_bytes":self.parent_host_limit,"host_used_bytes":host_used,
                        "requested_bytes":bytes
                    }));
                    return Ok(false);
                }
                self.parent_host_peak = self.parent_host_peak.max(host_used + bytes);
                allocation
            } else {
                None
            };
            match Segment::try_new(
                layout,
                self.base.device,
                self.base.stream.ptr,
                sorted,
                self.nearest.is_some(),
                mapped_parents,
            )? {
                Some(seg) => {
                    self.remaining_bytes -= layout.device_bytes;
                    self.storage_peak_requested = self
                        .storage_peak_requested
                        .max(self.storage_budget - self.remaining_bytes);
                    self.segments[shard].push(seg);
                    return Ok(true);
                }
                None => {
                    allocation_failed = true;
                    if dense || layout.rows_per_bank == 1 {
                        let minimum = layout.device_bytes.saturating_add(descriptor_peak);
                        self.last_resource = Some(
                            serde_json::json!({"reason":"cuda_allocation","rank":self.rank,"completed_depth":self.depth,"target_depth":self.depth.saturating_add(1),"shard":shard,"requested_bytes":minimum,"remaining_budget_bytes":self.remaining_bytes,"device_free_bytes":free,"device_total_bytes":total,"reserve_bytes":self.reserve_bytes}),
                        );
                        return Ok(false);
                    }
                    upper = layout.rows_per_bank / 2;
                }
            }
        }
    }
    // Called only between drained waves. All descriptors for a shard remain
    // immutable until a segment is appended; no per-chunk cudaMalloc/cudaFree.
    fn descriptor_view(&mut self, shard: usize) -> Result<Option<(*const SegmentDescriptor, u32)>> {
        let count = self.segments[shard].len();
        if count <= 1 {
            return Ok(Some((ptr::null(), 0)));
        }
        if self.descriptor_cache[shard]
            .as_ref()
            .map_or(true, |c| c.count != count)
        {
            let item_size = std::mem::size_of::<SegmentDescriptor>();
            let bytes = count
                .checked_mul(item_size)
                .ok_or("SEGMENTED_DESCRIPTOR_SIZE")?;
            let old = self.descriptor_cache[shard]
                .as_ref()
                .map_or(0, |cache| cache.data.bytes);
            if bytes <= old {
                let cache = self.descriptor_cache[shard]
                    .as_mut()
                    .ok_or("SEGMENTED_DESCRIPTOR_MISSING")?;
                // Reclamation invalidates the cache, so a one-entry increase is an
                // append. Keep the existing prefix resident on the device.
                if cache.count.checked_add(1) == Some(count) {
                    let descriptor = &self.segments[shard][count - 1].desc;
                    let dst = cache.data.at::<c_void>(bytes - item_size);
                    crate::generic_native::checked!(cudaMemcpy, unsafe {
                        cudaMemcpy(
                            dst,
                            (descriptor as *const SegmentDescriptor).cast(),
                            item_size,
                            1,
                        )
                    })?;
                } else {
                    let descriptors = self.segments[shard]
                        .iter()
                        .map(|s| s.desc)
                        .collect::<Vec<_>>();
                    crate::generic_native::checked!(cudaMemcpy, unsafe {
                        cudaMemcpy(cache.data.ptr, descriptors.as_ptr().cast(), bytes, 1)
                    })?;
                }
                cache.count = count;
            } else {
                let (mut free, mut total) = (0usize, 0usize);
                crate::generic_native::checked!(cudaMemGetInfo, unsafe {
                    mgbfs_cuda::native_owner::cudaMemGetInfo(&mut free, &mut total)
                })?;
                let available = self
                    .remaining_bytes
                    .min((free as u64).saturating_sub(self.reserve_bytes));
                if bytes as u64 > available {
                    self.last_resource = Some(
                        serde_json::json!({"reason":"descriptor_budget","rank":self.rank,"completed_depth":self.depth,"shard":shard,"requested_bytes":bytes,"remaining_budget_bytes":self.remaining_bytes,"device_free_bytes":free,"device_total_bytes":total,"reserve_bytes":self.reserve_bytes}),
                    );
                    return Ok(None);
                }
                let grown = count
                    .checked_next_power_of_two()
                    .and_then(|rows| rows.checked_mul(item_size))
                    .unwrap_or(bytes);
                // Keep room for future descriptors when spare budget is available. Both arrays
                // coexist during replacement, so retry with the exact size if growth fails.
                let mut data = None;
                if grown > bytes && (grown as u64) <= available {
                    data = RawBuffer::try_new(grown, self.base.device)?;
                }
                let data = match data {
                    Some(buffer) => Some(buffer),
                    None => RawBuffer::try_new(bytes, self.base.device)?,
                };
                let Some(data) = data else {
                    self.last_resource = Some(
                        serde_json::json!({"reason":"descriptor_cuda_allocation","rank":self.rank,"completed_depth":self.depth,"shard":shard,"requested_bytes":bytes,"remaining_budget_bytes":self.remaining_bytes,"device_free_bytes":free,"device_total_bytes":total}),
                    );
                    return Ok(None);
                };
                let descriptors = self.segments[shard]
                    .iter()
                    .map(|s| s.desc)
                    .collect::<Vec<_>>();
                crate::generic_native::checked!(cudaMemcpy, unsafe {
                    cudaMemcpy(data.ptr, descriptors.as_ptr().cast(), bytes, 1)
                })?;
                self.storage_peak_requested = self.storage_peak_requested.max(
                    (self.storage_budget - self.remaining_bytes)
                        .checked_add(data.bytes as u64)
                        .ok_or("SEGMENTED_STORAGE_ACCOUNTING")?,
                );
                self.remaining_bytes -= (data.bytes - old) as u64;
                self.descriptor_cache[shard] = Some(DescriptorCache { data, count });
            }
        }
        let c = self.descriptor_cache[shard]
            .as_ref()
            .ok_or("SEGMENTED_DESCRIPTOR_MISSING")?;
        Ok(Some((
            c.data.ptr.cast(),
            u32::try_from(c.count).map_err(|_| "SEGMENTED_DESCRIPTOR_SIZE")?,
        )))
    }

    pub(super) fn storage_allocation(
        &mut self,
        bytes: usize,
        shard: usize,
        reason: &str,
    ) -> Result<Option<RawBuffer>> {
        let (mut free, mut total) = (0usize, 0usize);
        crate::generic_native::checked!(cudaMemGetInfo, unsafe {
            mgbfs_cuda::native_owner::cudaMemGetInfo(&mut free, &mut total)
        })?;
        if self.spare_hash_segment.is_some()
            && (bytes as u64)
                > self
                    .remaining_bytes
                    .min((free as u64).saturating_sub(self.reserve_bytes))
        {
            self.release_spare_hash_segment();
            crate::generic_native::checked!(cudaMemGetInfo, unsafe {
                mgbfs_cuda::native_owner::cudaMemGetInfo(&mut free, &mut total)
            })?;
        }
        if self.reclaim_snapshots_for_storage(bytes as u64, free as u64)? {
            crate::generic_native::checked!(cudaMemGetInfo, unsafe {
                mgbfs_cuda::native_owner::cudaMemGetInfo(&mut free, &mut total)
            })?;
        }
        let available = self
            .remaining_bytes
            .min((free as u64).saturating_sub(self.reserve_bytes));
        if bytes as u64 > available {
            self.last_resource = Some(
                serde_json::json!({"reason":reason,"rank":self.rank,"completed_depth":self.depth,"shard":shard,"requested_bytes":bytes,"remaining_budget_bytes":self.remaining_bytes,"device_free_bytes":free,"device_total_bytes":total,"reserve_bytes":self.reserve_bytes}),
            );
            return Ok(None);
        }
        let mut allocation = RawBuffer::try_new(bytes, self.base.device)?;
        // cudaMemGetInfo reports aggregate free bytes. Give CUDA another
        // chance after releasing the idle extent if fragmentation blocked it.
        if allocation.is_none() && self.spare_hash_segment.is_some() {
            self.release_spare_hash_segment();
            crate::generic_native::checked!(cudaMemGetInfo, unsafe {
                mgbfs_cuda::native_owner::cudaMemGetInfo(&mut free, &mut total)
            })?;
            allocation = RawBuffer::try_new(bytes, self.base.device)?;
        }
        match allocation {
            Some(v) => {
                let live = self
                    .storage_budget
                    .checked_sub(self.remaining_bytes)
                    .ok_or("SEGMENTED_STORAGE_ACCOUNTING")?;
                let transient = live
                    .checked_add(bytes as u64)
                    .ok_or("SEGMENTED_STORAGE_ACCOUNTING")?;
                self.storage_peak_requested = self.storage_peak_requested.max(transient);
                Ok(Some(v))
            }
            None => {
                self.last_resource = Some(
                    serde_json::json!({"reason":format!("{reason}_cuda_allocation"),"rank":self.rank,"completed_depth":self.depth,"shard":shard,"requested_bytes":bytes,"remaining_budget_bytes":self.remaining_bytes,"device_free_bytes":free,"device_total_bytes":total,"reserve_bytes":self.reserve_bytes}),
                );
                Ok(None)
            }
        }
    }
    // Allocate a segment and its owner metadata as one transaction. If metadata
    // no longer fits after the segment allocation, undo only the new segment and
    // retry a smaller one before declaring this rank out of capacity.
    pub(super) fn owner_prepared(
        &mut self,
        shard: usize,
        grow: bool,
    ) -> Result<Option<OwnerPrepared>> {
        if self.strategy == SegmentStrategy::Batch && self.bitmap.is_none() {
            self.hash_view(shard, grow)
        } else {
            let view = if self.bitmap.is_some() {
                Some((ptr::null(), 0))
            } else {
                self.descriptor_view(shard)?
            };
            Ok(view.map(|(sealed, descriptor_count)| OwnerPrepared {
                sealed,
                descriptor_count,
                hash_segments: ptr::null(),
                hash_count: 0,
                hash_runs: ptr::null_mut(),
                hash_run_count: ptr::null_mut(),
                hash_run_capacity: 0,
            }))
        }
    }
    pub(super) fn make_segment_prepared(
        &mut self,
        shard: usize,
        grow: bool,
        spilled_rows: u32,
    ) -> Result<Option<OwnerPrepared>> {
        self.make_segment_prepared_bounded(shard, grow, spilled_rows, self.layout.rows_per_bank)
    }
    pub(super) fn make_segment_prepared_bounded(
        &mut self,
        shard: usize,
        mut grow: bool,
        spilled_rows: u32,
        mut max_rows: u64,
    ) -> Result<Option<OwnerPrepared>> {
        if let Some(initial_rows) = self.initial_hash_extent_rows {
            let next_rows = self.segments[shard].last().map_or(initial_rows, |extent| {
                extent.desc.capacity.saturating_mul(2).max(initial_rows)
            });
            // A device-reported spill is already past the initial history lookup.
            // Let its size raise the next allocation quantum before replay.
            max_rows = max_rows.min(next_rows.max(u64::from(spilled_rows)));
        }
        loop {
            if !self.make_segment_bounded(shard, max_rows)? {
                return Ok(None);
            }
            // A directory may grow successfully even if allocating its segment view
            // then fails. Never grow the same directory twice during this retry.
            let before = if grow && self.strategy == SegmentStrategy::Batch && self.bitmap.is_none()
            {
                Some(
                    self.hash_shards[shard]
                        .as_ref()
                        .ok_or("SEGMENTED_HASH_GROW_WITHOUT_DIRECTORY")?
                        .capacity,
                )
            } else {
                None
            };
            let prepared = self.owner_prepared(shard, grow)?;
            if let Some(capacity) = before {
                if self.hash_shards[shard]
                    .as_ref()
                    .ok_or("SEGMENTED_HASH_DIRECTORY_MISSING")?
                    .capacity
                    > capacity
                {
                    grow = false;
                }
            }
            if prepared.is_some() {
                self.last_resource = None;
                return Ok(prepared);
            }
            crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                cudaStreamSynchronize(self.base.stream.ptr)
            })?;
            let released = self.segments[shard]
                .pop()
                .ok_or("SEGMENTED_ROLLBACK_MISSING")?;
            let failed_rows = released.desc.capacity;
            self.remaining_bytes = self
                .remaining_bytes
                .checked_add(released.device_bytes)
                .ok_or("SEGMENTED_ROLLBACK_OVERFLOW")?;
            drop(released);
            if failed_rows <= 1 {
                return Ok(None);
            }
            max_rows = failed_rows / 2;
            eprintln!(
                "SEGMENTED_SEGMENT_RETRY rank={} shard={} previous_rows={} next_max_rows={}",
                self.rank, shard, failed_rows, max_rows
            );
        }
    }

    pub(super) fn next_extent_descriptor_bytes(&self,shard:usize)->Result<u64>{
        // Growing a descriptor temporarily holds both the old and new arrays.
        // The old array is already charged; reserve the entire new array here.
        let next_count = self.segments[shard]
            .len()
            .checked_add(1)
            .ok_or("SEGMENTED_DESCRIPTOR_SIZE")?;
        let sorted = self.strategy == SegmentStrategy::Batch && self.bitmap.is_none();
        let descriptor_peak = if sorted {
            let bytes = next_count
                .checked_mul(std::mem::size_of::<BatchHashSegment>())
                .ok_or("SEGMENTED_DESCRIPTOR_SIZE")?;
            if let Some(directory) = &self.hash_shards[shard] {
                // Reclaiming extents keeps the descriptor buffer for a nonempty shard.
                // hash_view rewrites it in place when that capacity still fits.
                if directory
                    .view
                    .as_ref()
                    .is_some_and(|view| view.data.bytes >= bytes)
                {
                    0
                } else {
                    bytes as u64
                }
            } else {
                (bytes as u64)
                    .checked_add(hash_directory_bytes(initial_hash_run_capacity()?)? as u64)
                    .ok_or("SEGMENTED_DESCRIPTOR_SIZE")?
            }
        } else if self.bitmap.is_none() && next_count > 1 {
            let bytes = next_count
                .checked_mul(std::mem::size_of::<SegmentDescriptor>())
                .ok_or("SEGMENTED_DESCRIPTOR_SIZE")?;
            if self.descriptor_cache[shard]
                .as_ref()
                .is_some_and(|cache| cache.data.bytes >= bytes)
            {
                0
            } else {
                bytes as u64
            }
        } else {
            0
        };
        Ok(descriptor_peak)
    }

    // Called after owner and route streams have drained and the retired bank's
    // references have been erased. CUDA allocations and their byte charges
    // return to the rank, making this capacity available to any shard.
    pub(super) fn reclaim_empty_hash_segments(&mut self) -> Result<u32> {
        let sorted = self.strategy == SegmentStrategy::Batch;
        type RemapFn = unsafe extern "C" fn(
            *mut BatchHashRun,
            u32,
            *const u32,
            u32,
            *mut u32,
            *mut c_void,
        ) -> i32;
        let symbol = if sorted {
            unsafe {
                libc::dlsym(
                    libc::RTLD_DEFAULT,
                    b"mgbfs_hash_batch_remap_segments_v2\0".as_ptr().cast(),
                )
            }
        } else {
            ptr::null_mut()
        };
        let remap_runs = (!symbol.is_null())
            .then(|| unsafe { std::mem::transmute::<*mut c_void, RemapFn>(symbol) });
        let mut released = 0u64;
        let stream = self.base.stream.ptr;
        for (shard, bucket) in self.segments.iter_mut().enumerate() {
            if !bucket.iter().any(|segment| segment.banks == [0; 3]) {
                continue;
            }
            let n = u32::try_from(bucket.len()).map_err(|_| "SEGMENTED_DESCRIPTOR_SIZE")?;
            let banks = bucket
                .iter()
                .map(|segment| segment.banks)
                .collect::<Vec<_>>();
            let remap =
                crate::segmented_history::segment_remap(&banks, sorted && remap_runs.is_none());
            if !remap.contains(&u32::MAX) {
                continue;
            }
            for r in self
                .current
                .iter()
                .chain(&self.previous)
                .filter(|r| r.shard == shard)
            {
                if remap.get(r.segment).copied().unwrap_or(u32::MAX) == u32::MAX {
                    return Err("SEGMENTED_RECLAIM_LIVE_FRONTIER".into());
                }
            }
            let indices_moved = remap
                .iter()
                .enumerate()
                .any(|(i, &id)| id != u32::MAX && id != i as u32);
            if let (Some(remap_runs), Some(directory)) =
                (remap_runs, self.hash_shards[shard].as_ref())
            {
                // Validate removed IDs even when all retained IDs are unchanged,
                // such as when the released extent is at the end of the directory.
                if directory.host_count != 0 {
                    let view = directory
                        .view
                        .as_ref()
                        .ok_or("SEGMENTED_HASH_VIEW_MISSING")?;
                    let bytes = remap
                        .len()
                        .checked_mul(4)
                        .ok_or("SEGMENTED_DESCRIPTOR_SIZE")?;
                    if view.data.bytes < bytes {
                        return Err("SEGMENTED_DESCRIPTOR_SIZE".into());
                    }
                    // Rebuild the view after remapping. Its allocation already covers the
                    // temporary remap, including when the remaining device budget is zero.
                    crate::generic_native::checked!(cudaMemcpy, unsafe {
                        cudaMemcpy(view.data.ptr, remap.as_ptr().cast(), bytes, 1)
                    })?;
                    let error = self.control.at::<u32>(8);
                    crate::generic_native::checked!(cudaMemsetAsync, unsafe {
                        cudaMemsetAsync(error.cast(), 0, 4, stream)
                    })?;
                    crate::generic_native::checked!(mgbfs_hash_batch_remap_segments_v2, unsafe {
                        remap_runs(
                            directory.dir.ptr.cast(),
                            directory.host_count,
                            view.data.ptr.cast(),
                            n,
                            error,
                            stream,
                        )
                    })?;
                    if indices_moved {
                        for snapshot in &directory.snapshots {
                            let refs = snapshot.view.references as *mut c_void;
                            crate::generic_native::checked!(mgbfs_hash_extent_remap_v1, unsafe {
                                mgbfs_hash_extent_remap_v1(
                                    refs,
                                    snapshot.view.length,
                                    snapshot.view.reference_bytes,
                                    snapshot.view.row_bits,
                                    view.data.ptr.cast(),
                                    n,
                                    error,
                                    stream,
                                )
                            })?;
                        }
                    }
                    let mut code = 0u32;
                    crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                        cudaMemcpyAsync((&mut code as *mut u32).cast(), error.cast(), 4, 2, stream)
                    })?;
                    crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                        cudaStreamSynchronize(stream)
                    })?;
                    if code != 0 {
                        return Ok(code);
                    }
                }
            }
            for r in self
                .current
                .iter_mut()
                .chain(&mut self.previous)
                .filter(|r| r.shard == shard)
            {
                r.segment = remap[r.segment] as usize;
            }
            // Keep at most one regular-sized allocation, charged to the rank and
            // available to the next shard that grows. Smaller tail extents are freed.
            let spare_index = if self.reuse_hash_segments && self.spare_hash_segment.is_none() {
                bucket.iter().zip(&remap).position(|(seg, &id)| {
                    id == u32::MAX && seg.desc.capacity == self.layout.rows_per_bank
                })
            } else {
                None
            };
            let mut remap = remap;
            if let Some(i) = spare_index {
                self.spare_hash_segment = Some(bucket.remove(i));
                remap.remove(i);
                self.hash_reclaimed_segments = self.hash_reclaimed_segments.saturating_add(1);
            }
            let mut indices = remap.into_iter();
            bucket.retain(|segment| {
                if indices.next() == Some(u32::MAX) {
                    released += segment.device_bytes;
                    self.hash_reclaimed_segments = self.hash_reclaimed_segments.saturating_add(1);
                    self.hash_reclaimed_device_bytes = self
                        .hash_reclaimed_device_bytes
                        .saturating_add(segment.device_bytes);
                    false
                } else {
                    true
                }
            });
            if let Some(cache) = self.descriptor_cache[shard].take() {
                released += cache.data.bytes as u64;
            }
            if bucket.is_empty() {
                if let Some(directory) = self.hash_shards[shard].take() {
                    if directory.host_count != 0 {
                        return Err("SEGMENTED_RECLAIM_LIVE_DIRECTORY".into());
                    }
                    released += directory.dir.bytes as u64;
                    if let Some(view) = directory.view {
                        released += view.data.bytes as u64;
                    }
                }
            } else if let Some(directory) = self.hash_shards[shard].as_mut() {
                let view = directory
                    .view
                    .as_mut()
                    .ok_or("SEGMENTED_HASH_VIEW_MISSING")?;
                let descriptors = bucket.iter().map(Segment::sorted_view).collect::<Vec<_>>();
                let bytes = descriptors
                    .len()
                    .checked_mul(std::mem::size_of::<BatchHashSegment>())
                    .ok_or("SEGMENTED_DESCRIPTOR_SIZE")?;
                if view.data.bytes < bytes {
                    return Err("SEGMENTED_DESCRIPTOR_SIZE".into());
                }
                crate::generic_native::checked!(cudaMemcpy, unsafe {
                    cudaMemcpy(view.data.ptr, descriptors.as_ptr().cast(), bytes, 1)
                })?;
                view.count = descriptors.len();
            }
        }
        self.remaining_bytes = self
            .remaining_bytes
            .checked_add(released)
            .filter(|bytes| *bytes <= self.storage_budget)
            .ok_or("SEGMENTED_STORAGE_ACCOUNTING")?;
        Ok(0)
    }
}
