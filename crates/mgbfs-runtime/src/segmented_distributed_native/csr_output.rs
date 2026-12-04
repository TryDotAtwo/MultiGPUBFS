//! Export committed CSR vertices directly from the rank-local Dense frontier.

use super::SegmentedDistributedBfs;
use mgbfs_core::Result;
use mgbfs_cuda::ffi::{cudaMemcpy, cudaMemsetAsync, cudaStreamSynchronize};
use std::{ffi::c_void, mem::size_of};

impl SegmentedDistributedBfs {
    /// Visit the current committed layer's global vertex IDs on this rank.
    ///
    /// Call after construction or a successful layer advance, before the
    /// next advance can reuse the frontier bank. The caller owns publication
    /// and agreement across ranks. The slice is reused after the visitor returns.
    pub(crate) fn visit_csr_frontier(
        &mut self,
        visitor: &mut impl FnMut(&[u64]) -> Result<()>,
    ) -> Result<()> {
        if self
            .packet
            .as_ref()
            .and_then(|packet| packet.direct_rank_action())
            != Some("csr")
        {
            return Err("CSR_FRONTIER_ACTION_REQUIRED".into());
        }
        let bitmap = self.bitmap.as_ref().ok_or("CSR_FRONTIER_BITMAP_REQUIRED")?;
        let dense = bitmap.dense.as_ref().ok_or("CSR_FRONTIER_DENSE_REQUIRED")?;
        let owners = bitmap
            .weighted_owners
            .as_ref()
            .ok_or("CSR_FRONTIER_WEIGHTED_OWNERS_REQUIRED")?;
        let interval = owners.intervals.range(self.rank)?;
        if bitmap.owner != self.rank
            || owners.intervals.ends().len() != self.plan.world as usize
            || owners.intervals.ends().last() != Some(&bitmap.domain.total)
            || interval.end - interval.start != bitmap.owner_len
        {
            return Err("CSR_FRONTIER_OWNER_INTERVAL".into());
        }

        let local_count = *self
            .counts
            .get(self.rank as usize)
            .ok_or("CSR_FRONTIER_RANK_COUNT")?;
        let range = match self.current.as_slice() {
            [] if local_count == 0 => return Ok(()),
            [range]
                if range.begin == 0
                    && range.end == local_count
                    && range.bank < 2
                    && local_count > 0
                    && local_count <= bitmap.owner_len =>
            {
                *range
            }
            _ => return Err("CSR_FRONTIER_COMMITTED_RANGE".into()),
        };

        const MAX_ROWS: u32 = 4096;
        let batch = self.admitted_batch.min(MAX_ROWS);
        if batch == 0 {
            return Err("CSR_FRONTIER_BATCH_BOUND".into());
        }

        self.quiesce()?;
        let stream = self.route_stream.ptr;
        dense.index(range, bitmap.owner_len, false, stream)?;
        let error = self.route_errors[0].at::<u32>(0);
        let mut host = vec![0u64; local_count.min(u64::from(batch)) as usize];
        let mut cursor = range.begin;
        while cursor < range.end {
            let rows = (range.end - cursor).min(u64::from(batch)) as u32;
            let batch_ids = &mut host[..rows as usize];
            let selected = (|| {
                crate::generic_native::checked!(cudaMemsetAsync, unsafe {
                    cudaMemsetAsync(error.cast(), 0, size_of::<u32>(), stream)
                })?;
                dense.select_locals(bitmap, range.bank, cursor, rows, error, stream)
            })();
            let settled = crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                cudaStreamSynchronize(stream)
            });
            let locals = selected?;
            settled?;

            // The host storage participates only in synchronous copies. The
            // producer workspace can be reused once these reads finish.
            let mut status = 0u32;
            crate::generic_native::checked!(cudaMemcpy, unsafe {
                cudaMemcpy(
                    (&mut status as *mut u32).cast::<c_void>(),
                    error.cast(),
                    size_of::<u32>(),
                    2,
                )
            })?;
            if status != 0 {
                return Err(format!("CSR_FRONTIER_SELECT_STATUS_{status}"));
            }
            crate::generic_native::checked!(cudaMemcpy, unsafe {
                cudaMemcpy(
                    batch_ids.as_mut_ptr().cast(),
                    locals.cast(),
                    std::mem::size_of_val(batch_ids),
                    2,
                )
            })?;
            for id in &mut *batch_ids {
                *id = interval
                    .start
                    .checked_add(*id)
                    .filter(|&id| id < interval.end)
                    .ok_or("CSR_FRONTIER_LOCAL_ID_RANGE")?;
            }
            visitor(batch_ids)?;
            cursor += u64::from(rows);
        }
        Ok(())
    }
}
