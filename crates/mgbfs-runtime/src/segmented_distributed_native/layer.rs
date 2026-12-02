//! The completed-layer boundary after either candidate transport has drained.

use super::{Range, SegmentedDistributedBfs};
use crate::generic_distributed_native::DistributedAdvance;
use mgbfs_core::Result;
use mgbfs_cuda::ffi::{cudaMemcpyAsync, mgbfs_nccl_all_gather_pair_u64, mgbfs_nccl_all_gather_u64};
use std::ffi::c_void;

pub(super) struct CompletedLayer {
    current: Vec<Range>,
    counts: Vec<u64>,
    pub(super) local: u64,
    pub(super) global: u64,
}

fn total(counts: &[u64]) -> Result<u64> {
    counts.iter().try_fold(0u64, |sum, &count| {
        sum.checked_add(count)
            .ok_or_else(|| "SEGMENTED_GLOBAL_COUNT_OVERFLOW".into())
    })
}

impl SegmentedDistributedBfs {
    pub(super) fn prepare_layer_commit(
        &mut self,
        bank: u32,
        before: &[Vec<u64>],
        boundary_stop: &impl Fn() -> u32,
        next_stop: &mut u32,
        generation_rate: u32,
        generation_transfer_ns: u64,
    ) -> Result<CompletedLayer> {
        let mut current = Vec::new();
        let mut local = 0u64;
        for (shard, bucket) in self.segments.iter().enumerate() {
            for (segment, descriptor) in bucket.iter().enumerate() {
                let end = descriptor.banks[bank as usize];
                let begin = before
                    .get(shard)
                    .and_then(|rows| rows.get(segment))
                    .copied()
                    .unwrap_or(0);
                if end < begin {
                    return Err("SEGMENTED_COUNT_DECREASED".into());
                }
                if end > begin {
                    current.push(Range {
                        shard,
                        segment,
                        bank,
                        begin,
                        end,
                        logical_start: 0,
                    });
                    local = local
                        .checked_add(end - begin)
                        .ok_or("SEGMENTED_LOCAL_COUNT_OVERFLOW")?;
                }
            }
        }
        if local != 0
            && self
                .bitmap
                .as_ref()
                .is_some_and(|bitmap| bitmap.dense.is_some())
        {
            current.clear();
            current.push(Range {
                shard: 0,
                segment: 0,
                bank,
                begin: 0,
                end: local,
                logical_start: 0,
            });
        }
        if let Some(nearest) = &self.nearest {
            nearest.check_layer_size(local)?;
        }

        let counts = if self.plan.world == 1 {
            vec![local]
        } else {
            self.gather_layer_boundary(
                local,
                boundary_stop,
                next_stop,
                generation_rate,
                generation_transfer_ns,
            )?
        };
        let global = total(&counts)?;
        Ok(CompletedLayer {
            current,
            counts,
            local,
            global,
        })
    }

    fn gather_layer_boundary(
        &mut self,
        local: u64,
        boundary_stop: &impl Fn() -> u32,
        next_stop: &mut u32,
        generation_rate: u32,
        generation_transfer_ns: u64,
    ) -> Result<Vec<u64>> {
        let world = self.plan.world as usize;
        let stream = self.base.stream.ptr;
        let packet = self.uses_packet_transport();
        // Leave the full stop word intact. The low timing half encodes
        // generation ns per parent. The high half belongs to generation
        // staging or, without staging, the opt-in owner link calibration.
        let rate = u64::from(generation_rate.div_ceil(16).min(u32::from(u16::MAX)));
        let sample = self.generation_staging.as_ref().map_or_else(
            || self.owner_link_boundary_sample(),
            |staging| {
                staging.boundary_sample(self.rank as usize, self.depth, generation_transfer_ns)
            },
        );
        let boundary = [
            local,
            if packet {
                u64::from(boundary_stop()) | (rate << 32) | (u64::from(sample) << 48)
            } else {
                0
            },
        ];
        let words = if packet { 2 } else { 1 };
        crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
            cudaMemcpyAsync(
                self.control.at::<c_void>(32),
                boundary.as_ptr().cast(),
                words * 8,
                1,
                stream,
            )
        })?;
        self.note_sync(|counts| counts.nccl_layer_count_gathers += 1);
        if packet {
            crate::generic_native::checked!(mgbfs_nccl_all_gather_pair_u64, unsafe {
                mgbfs_nccl_all_gather_pair_u64(
                    self.comm.ptr,
                    self.control.at(32),
                    self.control.at(64),
                    stream,
                )
            })?;
        } else {
            crate::generic_native::checked!(mgbfs_nccl_all_gather_u64, unsafe {
                mgbfs_nccl_all_gather_u64(
                    self.comm.ptr,
                    self.control.at(32),
                    self.control.at(64),
                    stream,
                )
            })?;
        }
        let mut counts = vec![0u64; world * words];
        crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
            cudaMemcpyAsync(
                counts.as_mut_ptr().cast(),
                self.control.at::<c_void>(64),
                counts.len() * 8,
                2,
                stream,
            )
        })?;
        self.wait_boundary_stream()?;
        if packet {
            if let Some(staging) = &mut self.generation_staging {
                staging.record_committed_observations(self.rank, self.depth, &counts);
            } else {
                self.record_owner_link_boundary(&counts);
            }
            for rank in 0..world {
                let status_and_rate = counts[2 * rank + 1];
                *next_stop = (*next_stop).max(status_and_rate as u32);
                let rate = u32::from((status_and_rate >> 32) as u16) * 16;
                if rate != 0 && !self.generation_rates.is_empty() {
                    self.generation_rates[rank] = rate;
                }
                counts[rank] = counts[2 * rank];
            }
            counts.truncate(world);
        }
        Ok(counts)
    }

    pub(super) fn publish_layer(
        &mut self,
        mut layer: CompletedLayer,
    ) -> Result<DistributedAdvance> {
        self.previous_global = total(&self.counts)?;
        // Pull and owner migration are mutually exclusive. The committed
        // physical rank counts therefore track the same visited planes.
        if let Some(visited) = &mut self.dense_pull_visited_by_rank {
            let owner_len = self.bitmap.as_ref().ok_or("DENSE_PULL_BITMAP")?.owner_len;
            for (seen, &fresh) in visited.iter_mut().zip(&layer.counts) {
                *seen = seen
                    .checked_add(fresh)
                    .filter(|&seen| seen <= owner_len)
                    .ok_or("DENSE_PULL_VISITED_COUNT")?;
            }
        }
        if let Some(nearest) = &mut self.nearest {
            nearest.publish(&mut layer.current, &self.segments, self.depth + 1);
        }
        self.current = layer.current;
        self.number_window_roots()?;
        self.previous_snapshot_valid = false;
        self.dense_previous_snapshot = None;
        if self.dense_owner_adaptation_enabled {
            self.dense_owner_previous_counts = std::mem::replace(&mut self.counts, layer.counts);
        } else {
            self.counts = layer.counts;
        }
        self.depth += 1;
        Ok(DistributedAdvance::Layer {
            local: layer.local,
            global: layer.global,
        })
    }
}
