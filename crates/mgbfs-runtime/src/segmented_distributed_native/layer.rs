// Source time, wall time, submitted bytes and packet count accompany
// the two existing count/status words in one collective.
pub(super) const OWNER_BOUNDARY_WORDS: usize = 6;
pub(super) const GENERATION_BUDGET_BOUNDARY_WORDS:usize=9;
// The completed-layer boundary after either candidate transport has drained.

use super::{packet::GenerationStaging, Range, SegmentedDistributedBfs};
use crate::generic_distributed_native::DistributedAdvance;
use crate::segmented_strategy::{
    decode_boundary_generation_rate, encode_boundary_generation_rate, packet_discard_stop,
    PACKET_DISCARD_RESOURCE,
};
use mgbfs_core::Result;
use mgbfs_cuda::ffi::{cudaMemcpyAsync, mgbfs_nccl_all_gather_pair_u64, mgbfs_nccl_all_gather_u64};
use std::ffi::c_void;

pub(super) struct CompletedLayer {
    current: Vec<Range>,
    counts: Vec<u64>,
    owner_generation_rates: Option<Vec<u32>>,
    owner_pipeline_times: Option<Vec<[u64; 4]>>,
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
        owner_pipeline_times: [u64; 4],
    ) -> Result<Option<CompletedLayer>> {
        let mut current = Vec::new();
        let mut local = 0u64;
        for (shard, bucket) in self.segments.iter().enumerate() {
            if self.packet_resource {
                break;
            }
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

        let gathered = if self.plan.world == 1 {
            Some((vec![local], None, None))
        } else {
            self.gather_layer_boundary(
                local,
                boundary_stop,
                next_stop,
                generation_rate,
                generation_transfer_ns,
                owner_pipeline_times,
            )?
        };
        let Some((counts, owner_generation_rates, owner_pipeline_times)) = gathered else {
            self.packet_resource = true;
            return Ok(None);
        };
        let global = total(&counts)?;
        Ok(Some(CompletedLayer {
            current,
            counts,
            owner_generation_rates,
            owner_pipeline_times,
            local,
            global,
        }))
    }

    fn gather_layer_boundary(
        &mut self,
        local: u64,
        boundary_stop: &impl Fn() -> u32,
        next_stop: &mut u32,
        generation_rate: u32,
        generation_transfer_ns: u64,
        owner_pipeline_times: [u64; 4],
    ) -> Result<Option<(Vec<u64>, Option<Vec<u32>>, Option<Vec<[u64; 4]>>)>> {
        let world = self.plan.world as usize;
        let stream = self.base.stream.ptr;
        let packet = self.uses_packet_transport();
        let staged = self.generation_staging.is_some();
        let pipeline_gather = (packet && (self.dense_owner_adaptation_enabled || staged))
            .then(super::dense::owner_boundary_gather)
            .flatten();
        let budgeted=staged && world>=3 && super::packet::generation_serialized_mode()?==2;
        if budgeted && pipeline_gather.is_none(){return Err("GENERATION_BUDGET_GATHER_UNAVAILABLE".into());}
        let feedback=self.generation_staging.as_ref().map_or([0;3],|x|x.matching_feedback());
        let boundary = [
            local,
            if packet {
                let stop = boundary_stop();
                let status = self
                    .generation_staging
                    .as_ref()
                    .map_or(u64::from(stop), |staging| {
                        staging.boundary_sample(stop, generation_transfer_ns)
                    });
                let discard = if self.packet_resource {
                    PACKET_DISCARD_RESOURCE
                } else {
                    0
                };
                status | discard | encode_boundary_generation_rate(generation_rate, staged)
            } else {
                0
            },
            owner_pipeline_times[0],
            owner_pipeline_times[1],
            owner_pipeline_times[2],
            owner_pipeline_times[3],
            feedback[0],feedback[1],feedback[2],
        ];
        let words = if budgeted {
            GENERATION_BUDGET_BOUNDARY_WORDS
        } else if pipeline_gather.is_some() {
            OWNER_BOUNDARY_WORDS
        } else if packet {
            2
        } else {
            1
        };
        // Keep input at byte 32 disjoint from all gather destinations.
        let output_offset = if pipeline_gather.is_some() {
            32 + words * 8
        } else {
            64
        };
        let mut counts = vec![0u64; world * words];
        let submitted = (|| -> Result<()> {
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
            if let Some(gather) = pipeline_gather {
                crate::generic_native::checked!(mgbfs_nccl_all_gather_words_v1, unsafe {
                    gather(
                        self.comm.ptr,
                        self.control.at(32),
                        self.control.at(output_offset),
                        words,
                        stream,
                    )
                })?;
            } else if packet {
                crate::generic_native::checked!(mgbfs_nccl_all_gather_pair_u64, unsafe {
                    mgbfs_nccl_all_gather_pair_u64(
                        self.comm.ptr,
                        self.control.at(32),
                        self.control.at(output_offset),
                        stream,
                    )
                })?;
            } else {
                crate::generic_native::checked!(mgbfs_nccl_all_gather_u64, unsafe {
                    mgbfs_nccl_all_gather_u64(
                        self.comm.ptr,
                        self.control.at(32),
                        self.control.at(output_offset),
                        stream,
                    )
                })?;
            }
            crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                cudaMemcpyAsync(
                    counts.as_mut_ptr().cast(),
                    self.control.at::<c_void>(output_offset),
                    counts.len() * 8,
                    2,
                    stream,
                )
            })
        })();
        if let Err(error) = submitted.and_then(|()| self.wait_boundary_stream()) {
            // Earlier copies may still reference boundary or counts. Keep both
            // alive until the stream drains, aborting first to release peers.
            if !self.comm.aborted.get() {
                self.signal_packet_failure();
            }
            self.comm.abort_and_drain(stream);
            return Err(error);
        }
        let mut owner_rates = self.dense_owner_adaptation_enabled.then(|| vec![0; world]);
        let owner_pipeline_times = pipeline_gather.map(|_| {
            (0..world)
                .map(|rank| std::array::from_fn(|i| counts[words * rank + 2 + i]))
                .collect()
        });
        if packet {
            // Hub Commit only certifies drained traffic. A failed owner
            // invalidates the entire bank, including other ranks' counts
            // and observations for this generation.
            if let Some(stop) = packet_discard_stop(&counts, words, staged)? {
                *next_stop = stop;
                return Ok(None);
            }
            if let Some(staging) = &mut self.generation_staging {
                staging.record_committed_observations(self.rank, self.depth, &counts, words);
            }
            for rank in 0..world {
                let status_and_rate = counts[words * rank + 1];
                let stop = if staged {
                    GenerationStaging::boundary_stop(status_and_rate)?
                } else {
                    status_and_rate as u32
                };
                *next_stop = (*next_stop).max(stop);
                let rate = decode_boundary_generation_rate(status_and_rate, staged);
                if let Some(rates) = &mut owner_rates {
                    rates[rank] = rate;
                }
                if rate != 0 && !self.generation_rates.is_empty() {
                    self.generation_rates[rank] = rate;
                }
                counts[rank] = counts[words * rank];
            }
            counts.truncate(world);
        }
        Ok(Some((counts, owner_rates, owner_pipeline_times)))
    }

    pub(super) fn publish_layer(
        &mut self,
        mut layer: CompletedLayer,
    ) -> Result<DistributedAdvance> {
        self.previous_global = total(&self.counts)?;
        // Pull and owner migration are mutually exclusive. The committed
        // physical rank counts therefore track the same owner planes.
        if let Some(unseen) = &mut self.dense_pull_unseen_by_rank {
            for (remaining, &fresh) in unseen.iter_mut().zip(&layer.counts) {
                *remaining = remaining
                    .checked_sub(fresh)
                    .ok_or("DENSE_PULL_VISITED_COUNT")?;
            }
        }
        if let Some(nearest) = &mut self.nearest {
            nearest.publish(&mut layer.current, &self.segments, self.depth + 1);
        }
        if self.return_history.is_some() {
            let birth=self.depth.checked_add(1).ok_or("RETURN_HISTORY_DEPTH_OVERFLOW")?;
            for r in &layer.current {
                let page=self.segments.get_mut(r.shard).and_then(|bucket|bucket.get_mut(r.segment))
                    .ok_or("RETURN_HISTORY_BIRTH_PAGE")?;
                if r.bank!=0 || r.end!=page.banks[0] || r.begin>=r.end {
                    return Err("RETURN_HISTORY_BIRTH_RANGE".into());
                }
                page.last_committed_birth=birth;
            }
        }
        self.current = layer.current;
        self.number_window_roots()?;
        self.previous_snapshot_valid = false;
        self.dense_previous_snapshot = None;
        if let Some(rates) = layer.owner_generation_rates {
            self.dense_owner_migrations
                .record_generation_rates(rates, self.generation_staging.is_some());
        }
        if let Some(times) = layer.owner_pipeline_times {
            self.dense_owner_migrations.pipeline_times.record(times);
        }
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
