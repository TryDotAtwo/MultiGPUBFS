//! One layer of the shard A/B pipeline, from compact frontier generation to
//! owner settlement. The caller selects this path after collective admission.

use super::*;

impl DistributedNativeBfs {
    fn materialize_shard_selected_device(
        &self,
        parent: Option<Extent>,
        offset: u64,
        parents: u32,
        round: u32,
        group: usize,
    ) -> Result<()> {
        let h = self
            .shard_key_first
            .as_ref()
            .ok_or("SHARD_KEY_FIRST_STORAGE")?;
        let ab = self.shard_ab.as_ref().ok_or("SHARD_AB_MISSING")?;
        let view = self.lsa_view.ok_or("LSA_VIEW")?;
        let s = self.stream.0;
        let physical = parent.map_or(0, |e| e.begin + offset);
        let fatal = unsafe { self.ring.at(48).cast::<u32>() };
        let peer = self.cfg.rank ^ round;
        let gate = || -> Result<()> {
            check(unsafe {
                mgbfs_owner_lsa_fatal_gate(
                    self.comm.0,
                    self.ring.ptr.cast(),
                    self.control.ptr.cast(),
                    self.collective_send.ptr.cast(),
                    self.collective_recv.ptr.cast(),
                    s,
                )
            })
        };
        let import = |word| -> Result<()> {
            check(unsafe {
                mgbfs_owner_import_transport_fatal(
                    word,
                    self.ring.ptr.cast(),
                    self.control.ptr.cast(),
                    s,
                )
            })
        };
        check(unsafe {
            mgbfs_shard_ab_pipeline_row_requests(
                ab.handle,
                h.requests.ptr.cast(),
                h.count.ptr.cast(),
                self.candidates,
            )
        })?;
        gate()?;
        let responses = if group == 0 {
            check(unsafe {
                mgbfs_generate_selected_compact(
                    self.generate.as_ref().ok_or("GENERATION_PLAN")?.0,
                    self.states.at(physical as usize * self.stride).cast(),
                    parents,
                    self.route_banks[0].sorted_refs.ptr.cast(),
                    0,
                    self.candidates,
                    h.requests.ptr.cast(),
                    h.count.ptr.cast(),
                    self.candidates,
                    self.route_banks[0].packed_states.ptr.cast(),
                    fatal,
                    s,
                )
            })?;
            self.route_banks[0].packed_states.ptr
        } else {
            let logical_peer = self
                .cfg
                .logical_owner_to_rank
                .iter()
                .position(|&rank| rank == peer)
                .ok_or("OWNER_MAP")?;
            unsafe {
                check(cudaMemsetAsync(
                    h.device_counts.ptr,
                    0,
                    self.cfg.world as usize * 4,
                    s,
                ))?;
                check(cudaMemcpyAsync(
                    h.device_counts.at(logical_peer * 4),
                    h.count.ptr,
                    4,
                    3,
                    s,
                ))?;
            }
            check(unsafe {
                mgbfs_nccl_lsa_exchange_rows(
                    self.comm.0,
                    std::ptr::null(),
                    h.requests.ptr,
                    h.device_counts.ptr.cast(),
                    self.collective_recv.ptr.cast(),
                    logical_peer as u32,
                    peer,
                    4,
                    s,
                )
            })?;
            import(view.fatal)?;
            gate()?;
            check(unsafe {
                mgbfs_owner_window_from_counts(
                    self.cfg.world,
                    self.candidates,
                    logical_peer as u32,
                    self.route_banks[0].owner_counts.ptr.cast(),
                    self.route_banks[0].route_count.ptr.cast(),
                    h.source_begin.ptr.cast(),
                    self.collective_send.ptr.cast(),
                    s,
                )
            })?;
            check(unsafe {
                mgbfs_generate_selected_compact_device_base(
                    self.generate.as_ref().ok_or("GENERATION_PLAN")?.0,
                    self.states.at(physical as usize * self.stride).cast(),
                    parents,
                    self.route_banks[0].sorted_refs.ptr.cast(),
                    h.source_begin.ptr.cast(),
                    self.candidates,
                    view.states.cast(),
                    view.count,
                    self.candidates,
                    self.route_banks[0].packed_states.ptr.cast(),
                    fatal,
                    s,
                )
            })?;
            // Snapshot incoming count before the response exchange overwrites view.
            unsafe {
                check(cudaMemsetAsync(
                    h.device_counts.ptr,
                    0,
                    self.cfg.world as usize * 4,
                    s,
                ))?;
                check(cudaMemcpyAsync(
                    h.device_counts.at(logical_peer * 4),
                    view.count.cast(),
                    4,
                    3,
                    s,
                ))?;
            }
            gate()?;
            check(unsafe {
                mgbfs_nccl_lsa_exchange_rows(
                    self.comm.0,
                    std::ptr::null(),
                    self.route_banks[0].packed_states.ptr,
                    h.device_counts.ptr.cast(),
                    self.collective_recv.ptr.cast(),
                    logical_peer as u32,
                    peer,
                    self.stride as u32,
                    s,
                )
            })?;
            import(view.fatal)?;
            gate()?;
            view.states.cast()
        };
        gate()?;
        let response_count = if group == 0 {
            h.count.ptr.cast()
        } else {
            view.count
        };
        check(unsafe {
            mgbfs_shard_ab_pipeline_apply_responses(ab.handle, responses.cast(), response_count)
        })?;
        gate()?;
        Ok(())
    }
    fn materialize_shard_selected(
        &self,
        parent: Option<Extent>,
        offset: u64,
        parents: u32,
        round: u32,
        group: usize,
        source_base: u32,
    ) -> Result<()> {
        if self.lsa_view.is_some() {
            return self.materialize_shard_selected_device(parent, offset, parents, round, group);
        }
        let h = self
            .shard_key_first
            .as_ref()
            .ok_or("SHARD_KEY_FIRST_STORAGE")?;
        let ab = self.shard_ab.as_ref().ok_or("SHARD_AB_MISSING")?;
        let s = self.stream.0;
        let physical = parent.map_or(0, |e| e.begin + offset);
        let fatal = unsafe { self.ring.at(48).cast::<u32>() };
        check(unsafe {
            mgbfs_shard_ab_pipeline_row_requests(
                ab.handle,
                h.requests.ptr.cast(),
                h.count.ptr.cast(),
                self.candidates,
            )
        })?;
        // The local producer consumes device counts directly. Keep this stream
        // ordered; the following peer-selection vote (or depth finalization on
        // one rank) observes the sticky ring fatal before publishing anything.
        if group == 0 {
            check(unsafe {
                mgbfs_generate_selected_compact(
                    self.generate.as_ref().ok_or("GENERATION_PLAN")?.0,
                    self.states.at(physical as usize * self.stride).cast(),
                    parents,
                    self.route_banks[0].sorted_refs.ptr.cast(),
                    0,
                    self.candidates,
                    h.requests.ptr.cast(),
                    h.count.ptr.cast(),
                    self.candidates,
                    self.route_banks[0].packed_states.ptr.cast(),
                    fatal,
                    s,
                )
            })?;
            return check(unsafe {
                mgbfs_shard_ab_pipeline_apply_responses(
                    ab.handle,
                    self.route_banks[0].packed_states.ptr.cast(),
                    h.count.ptr.cast(),
                )
            });
        }
        let peer = self.cfg.rank ^ round;
        let received = self
            .recv_count
            .as_ref()
            .ok_or("LEGACY_RECEIVE_BUFFER_MISSING")?;
        let (count, incoming) = if self.cfg.world == 2 && h.peer_metadata_enabled {
            // Two peers receive the same pair of status words. Fatal and both
            // capacities are checked before either issues variable-size traffic.
            // Metadata stays leased on the producer stream until this round drains.
            unsafe {
                check(cudaMemcpyAsync(h.peer_metadata.ptr, h.count.ptr, 4, 3, s))?;
                check(cudaMemcpyAsync(
                    h.peer_metadata.at(4),
                    fatal.cast(),
                    4,
                    3,
                    s,
                ))?;
                check(mgbfs_nccl_send_recv(
                    self.comm.0,
                    h.peer_metadata.ptr,
                    8,
                    peer,
                    h.peer_metadata.at(8),
                    8,
                    s,
                ))?;
            }
            self.wait_comm_stream(s)?;
            let m = h.peer_metadata.one::<[u32; 4]>()?;
            let error = m[1].max(m[3]);
            if error != 0 {
                return Err(format!("SHARD_AB_PREPARE_FATAL_{error}"));
            }
            if m[0] > self.candidates || m[2] > self.candidates {
                return Err("SHARD_KEY_FIRST_REQUEST_CAPACITY".into());
            }
            check(unsafe { cudaMemcpyAsync(received.ptr, h.peer_metadata.at(8), 4, 3, s) })?;
            (m[0], m[2])
        } else {
            let selection_error = self.all_max_ring_fatal()?;
            if selection_error != 0 {
                return Err(format!("SHARD_AB_PREPARE_FATAL_{selection_error}"));
            }
            let count = h.count.one::<u32>()?;
            check(unsafe {
                mgbfs_nccl_send_recv(self.comm.0, h.count.ptr, 4, peer, received.ptr, 4, s)
            })?;
            self.wait_comm_stream(s)?;
            let incoming = received.one::<u32>()?;
            if self.all_max(u32::from(incoming > self.candidates))? != 0 {
                return Err("SHARD_KEY_FIRST_REQUEST_CAPACITY".into());
            }
            (count, incoming)
        };
        let response = {
            check(unsafe {
                mgbfs_nccl_send_recv(
                    self.comm.0,
                    h.requests.ptr,
                    u64::from(count) * 4,
                    peer,
                    h.received.ptr,
                    u64::from(incoming) * 4,
                    s,
                )
            })?;
            check(unsafe {
                mgbfs_generate_selected_compact(
                    self.generate.as_ref().ok_or("GENERATION_PLAN")?.0,
                    self.states.at(physical as usize * self.stride).cast(),
                    parents,
                    self.route_banks[0].sorted_refs.ptr.cast(),
                    source_base,
                    self.candidates,
                    h.received.ptr.cast(),
                    received.ptr.cast(),
                    self.candidates,
                    self.route_banks[0].packed_states.ptr.cast(),
                    fatal,
                    s,
                )
            })?;
            let output = self
                .recv_states
                .as_ref()
                .ok_or("LEGACY_RECEIVE_BUFFER_MISSING")?;
            check(unsafe {
                mgbfs_nccl_send_recv(
                    self.comm.0,
                    self.route_banks[0].packed_states.ptr,
                    u64::from(incoming) * self.stride as u64,
                    peer,
                    output.ptr,
                    u64::from(count) * self.stride as u64,
                    s,
                )
            })?;
            output.ptr
        };
        if !h.combined_status && self.all_max_ring_fatal()? != 0 {
            return Err("SHARD_KEY_FIRST_REGENERATION_FATAL".into());
        }
        check(unsafe {
            mgbfs_shard_ab_pipeline_apply_responses(ab.handle, response.cast(), h.count.ptr.cast())
        })?;
        Ok(())
    }

    fn enqueue_compact_frontier_generation(&mut self, batch: ParentBatch) -> Result<u64> {
        let sequence = self
            .generation_sequence
            .checked_add(1)
            .ok_or("GENERATION_SEQUENCE")?;
        let s = self.generation_stream.0;
        // The frontier range is still live in StateRing. Only the *previous*
        // parent batch may retire while these read-only operations are running.
        unsafe {
            if let Some(h) = self.hash_first.as_ref() {
                let d = h.device.as_ref().ok_or("HASH_FIRST_DEVICE_STORAGE")?;
                check(mgbfs_device_store_u32(
                    h.parent_count.ptr.cast(),
                    batch.count,
                    s,
                ))?;
                let generate = if self.hash_first_tensor_generation {
                    mgbfs_generate_hash_only_tc
                } else {
                    mgbfs_generate_hash_only
                };
                check(generate(
                    h.n,
                    self.moves,
                    h.modulus,
                    self.stride as u32,
                    self.cfg.batch,
                    self.candidates,
                    self.cfg.rank,
                    batch.sequence,
                    self.states.at(batch.begin as usize * self.stride).cast(),
                    h.generators.ptr.cast(),
                    h.coefficients.ptr.cast(),
                    h.offsets.ptr.cast(),
                    h.parent_count.ptr.cast(),
                    self.route_banks[0].child_hashes.ptr.cast(),
                    self.route_banks[0].children.ptr.cast(),
                    // Producer count must not overwrite the current owner's
                    // routed-count before its selected origins are committed.
                    self.route_banks[0].generation_control.at(4).cast(),
                    self.route_banks[0].generation_control.ptr.cast(),
                    s,
                ))?;
            } else if let Some(plan) = self.compact_direct_hash.as_ref() {
                check(mgbfs_compact_hash_run(
                    plan.0,
                    self.states.at(batch.begin as usize * self.stride).cast(),
                    self.route_banks[0].child_hashes.ptr.cast(),
                    batch.count,
                    s,
                ))?;
            } else {
                check(mgbfs_generate_run(
                    self.generate.as_ref().ok_or("DENSE_GENERATOR_MISSING")?.0,
                    self.states.at(batch.begin as usize * self.stride).cast(),
                    self.route_banks[0].children.ptr.cast(),
                    batch.count,
                    s,
                ))?;
                check(mgbfs_hash_run(
                    self.hash.as_ref().ok_or("DENSE_HASH_MISSING")?.0,
                    self.route_banks[0].children.ptr.cast(),
                    self.route_banks[0].child_hashes.ptr.cast(),
                    batch.count * self.moves,
                    s,
                ))?;
            }
            self.route_banks[0].generation_done.record(sequence, s)?;
        }
        self.generation_sequence = sequence;
        Ok(sequence)
    }
    pub(super) fn advance_shard_ab_inner(
        &mut self,
        mut archive: Option<&mut crate::pinned_archive::PinnedArchive>,
    ) -> Result<bool> {
        self.ensure_not_cancelled()?;
        // Diagnostic only: bracket the CUB route, pack, exchange and owner
        // phases without adding synchronizations to an ordinary run.
        let trace_route = std::env::var_os("MGBFS_TRACE_ROUTE").is_some();
        let trace_sync = trace_route && std::env::var_os("MGBFS_TRACE_ROUTE_NO_SYNC").is_none();
        let trace_ranges = std::env::var_os("MGBFS_TRACE_RANGES").is_some();
        if trace_ranges && unsafe { mgbfs_trace_ranges_available() } == 0 {
            return Err("PROFILE_NVTX_NOT_BUILT".into());
        }
        let mut batch_index = 0u64;
        if let Some(a) = archive.as_ref() {
            let error = if self.archived_depth == Some(self.depth) {
                Some("ARCHIVE_DEPTH_ALREADY_SUBMITTED".to_string())
            } else if a.width != self.width && self.permutation_n != u32::try_from(a.width).ok() {
                Some("ARCHIVE_STATE_WIDTH".to_string())
            } else {
                None
            };
            if self.all_max(u32::from(error.is_some()))? != 0 {
                return Err(error.unwrap_or_else(|| "REMOTE_ARCHIVE_FATAL".into()));
            }
        }
        let s = self.stream.0;
        if let Some(rank) = self.native_rank.as_ref() {
            // Depth-boundary upload only; no batch depends on a directory readback.
            rank.previous.put(&self.prev_dir)?;
            rank.current.put(&self.curr_dir)?;
        }
        unsafe {
            if let Some(owner) = self.owner.as_ref() {
                check(cudaMemsetAsync(
                    owner.lengths.ptr,
                    0,
                    self.cfg.buckets as usize * 4,
                    s,
                ))?;
            }
            check(cudaMemsetAsync(self.layer_count.ptr, 0, 4, s))?;
            if self.rank_owner_mode() {
                check(cudaMemsetAsync(
                    self.next_extent_count
                        .as_ref()
                        .ok_or("NEXT_EXTENT_COUNT_MISSING")?
                        .ptr,
                    0,
                    4,
                    s,
                ))?;
            }
        }
        #[cfg(feature = "library-owner")]
        if let Some(library) = self.library_owner.as_mut() {
            if library.closed {
                if library.rank_mode {
                    library.rank = unsafe {
                        create_rank_owner(
                            library,
                            &self.prev,
                            &self.curr,
                            self.cfg.shards,
                            self.candidates,
                            self.cfg.world,
                            s,
                        )?
                    };
                } else {
                    for shard in 0..library.shards.len() {
                        unsafe {
                            library.shards[shard].reopen_window(
                                history_view(
                                    &self.prev,
                                    library.plane_words,
                                    &library.previous[shard],
                                ),
                                history_view(
                                    &self.curr,
                                    library.plane_words,
                                    &library.current[shard],
                                ),
                                library.capacity,
                            )?;
                        }
                    }
                }
                library.closed = false;
            }
        }
        self.next.clear();
        // Frontier extents are fixed at this depth boundary. Agree once on
        // the maximum physical-batch count, then every rank issues the same
        // number of peer epochs; exhausted ranks send zero payloads. This
        // removes the host-observed `more` collective after every batch.
        let local_rounds = ParentCursor::round_count(&self.front, self.cfg.batch);
        if self.all_max(u32::from(local_rounds.is_err()))? != 0 {
            return Err(local_rounds
                .err()
                .unwrap_or_else(|| "REMOTE_PARENT_SCHEDULE_FATAL".into()));
        }
        let scheduled_rounds = self.all_max(local_rounds?)?;
        if self.shard_ab.is_some() {
            let largest = self.all_max(self.current_count)?;
            let generated = u64::from(largest)
                .checked_mul(u64::from(self.cfg.world))
                .and_then(|n| n.checked_mul(u64::from(self.moves)))
                .ok_or("SHARD_AB_INPUT_BOUND")?
                .max(1);
            let ab = self.shard_ab.as_mut().ok_or("SHARD_AB_MISSING")?;
            let shape = ab.shape;
            // Uniform owner hashing: largest rank frontier bounds average input;
            // retain 2x skew headroom without multiplying logical shards by
            // every GPU. Absolute input bound and explicit overflow stay intact.
            let expected = u64::from(largest)
                .checked_mul(u64::from(self.moves))
                .and_then(|v| v.checked_mul(u64::from(self.cfg.world.min(2))))
                .ok_or("SHARD_AB_INPUT_BOUND")?
                .max(1);
            // A large producer portion must also fit the bounded A/B staging arena.
            // Choose this once per depth; no host counts or reallocations per portion.
            let stage = u64::from(if shape.capacity < 256 {
                256
            } else {
                shape.capacity.min(131072)
            });
            let portion = u64::from(largest.min(self.cfg.batch))
                .checked_mul(u64::from(self.moves))
                .and_then(|v| v.checked_mul(u64::from(self.cfg.world.min(2))))
                .ok_or("SHARD_AB_INPUT_BOUND")?
                .max(1);
            let estimate = ((expected + u64::from(shape.capacity) - 1) / u64::from(shape.capacity))
                .max((portion + stage - 1) / stage)
                .max(1)
                .next_power_of_two()
                .min(u64::from(shape.maximum)) as u32;
            let active = shape.forced.unwrap_or(estimate);
            let bound = generated.min(u64::from(shape.capacity)).next_power_of_two() as u32;
            ab.input_bound = self
                .candidates
                .min(
                    u32::try_from(generated.min(u64::from(u32::MAX)))
                        .map_err(|_| "SHARD_AB_INPUT_BOUND")?,
                )
                .max(1);
            let owner = self
                .cfg
                .logical_owner_to_rank
                .iter()
                .position(|&rank| rank == self.cfg.rank)
                .ok_or("OWNER_MAP")? as u32;
            check(unsafe {
                mgbfs_shard_ab_indexed_bind(
                    ab.handle,
                    self.ring.ptr,
                    self.control.ptr,
                    self.extent.ptr,
                    self.states.ptr.cast(),
                    self.layer_count.ptr.cast(),
                    self.cfg.layer_capacity,
                    self.next_extent_count
                        .as_ref()
                        .ok_or("NEXT_EXTENT_COUNT_MISSING")?
                        .ptr
                        .cast(),
                    self.next_extents
                        .as_ref()
                        .ok_or("NEXT_EXTENTS_MISSING")?
                        .ptr,
                )
            })?;
            check(unsafe {
                mgbfs_shard_ab_pipeline_begin(
                    ab.handle,
                    active,
                    owner,
                    self.cfg.world,
                    self.prev.ptr,
                    self.prev_count,
                    self.curr.ptr,
                    self.current_count,
                    bound,
                    self.ring.at(48).cast(),
                )
            })?;
            eprintln!(
                "MGBFS_SHARD_AB_DEPTH rank={} depth={} shards={} slots={} job_bound={} capacity={}",
                self.cfg.rank, self.depth, active, shape.slots, bound, shape.capacity
            );
        }
        let mut cursor = ParentCursor::default();
        let mut prefetched: Option<(ParentBatch, u64)> = None;
        let mut archive_released = [false; 2];
        let mut lsa_owner_recorded = false;
        let device_epoch = self.lsa_view.is_some() && self.rank_owner_mode();
        let graph_requested = self.batch_graph.is_some();
        if self.shard_ab.is_some()
            && graph_requested
            && std::env::var_os("MGBFS_TEST_SHARD_AB_GRAPH").is_none()
        {
            return Err("SHARD_AB_GRAPH_NOT_YET_VALIDATED".into());
        }
        if graph_requested
            && (!device_epoch
                || self.hash_first.is_some()
                || trace_sync
                || std::env::var_os("MGBFS_TEST_OWNER_DAG_CAPTURE").is_some())
        {
            return Err("BATCH_GRAPH_REQUIRES_DENSE_DEVICE_COUNT_RANK_OWNER".into());
        }
        // Small frontiers cannot fill one window. Keep their existing direct
        // launch path instead of capturing/reinstantiating a short graph at
        // every early/late depth. This decision is shared once per layer.
        let graph_mode = graph_requested && scheduled_rounds >= 32;
        if graph_mode {
            if let Some(a) = archive.as_deref() {
                let credits = crate::reference_launch::graph_archive_credits(
                    scheduled_rounds,
                    self.cfg.batch,
                    a.rows,
                    self.epoch_completed.len(),
                )?;
                if a.credit_capacity() < credits {
                    return Err(format!(
                        "GRAPH_ARCHIVE_CREDIT_BUDGET required={credits} available={}",
                        a.credit_capacity()
                    ));
                }
            }
        }
        // The host-sized depth schedule above reuses collective_recv for a
        // nonzero round count. LSA reads this word as its device group-fatal
        // predicate before the first owner vote, so start each depth clean.
        if device_epoch {
            check(unsafe { cudaMemsetAsync(self.collective_recv.ptr, 0, 4, s) })?;
        }
        let mut epoch_serial = 0usize;
        for scheduled_round in 0..scheduled_rounds {
            let graph_mode = graph_mode && scheduled_round < (scheduled_rounds / 32) * 32;
            let _batch_range = TraceRange::new(trace_ranges, b"mgbfs.batch\0");
            self.ensure_not_cancelled()?;
            if device_epoch && self.epoch_outstanding.len() == self.epoch_completed.len() {
                let slot = *self.epoch_outstanding.front().ok_or("EPOCH_CREDIT_EMPTY")?;
                self.wait_epoch_credit(slot)?;
                self.epoch_outstanding.pop_front();
            }
            if graph_mode && scheduled_round % 32 == 0 {
                // The archive worker observes real D2H events, never captured
                // events. Stage only this bounded window while parents remain
                // live; owner retirement waits on those copies inside the graph.
                if let Some(a) = archive.as_deref_mut() {
                    let mut staged = cursor;
                    for _ in 0..(scheduled_rounds - scheduled_round).min(32) {
                        if let Some(batch) = staged.take(&self.front, self.cfg.batch)? {
                            self.archive_range(
                                a,
                                batch.begin,
                                u64::from(batch.count),
                                batch.extent,
                            )?;
                        }
                    }
                }
                unsafe {
                    self.batch_graph
                        .as_mut()
                        .ok_or("BATCH_GRAPH_MISSING")?
                        .begin(s, self.generation_stream.0, self.exchange_stream.0)?;
                    // Rebind the prior-consumer dependency into this capture.
                    // Earlier launches are already ordered on the owner stream.
                    check(cudaEventRecord(
                        self.owner_consumed
                            .as_ref()
                            .ok_or("LSA_OWNER_EVENT_MISSING")?
                            .0,
                        s,
                    ))?;
                }
                lsa_owner_recorded = true;
            }
            let work = cursor.take(&self.front, self.cfg.batch)?;
            let extent_index = work.map(|b| b.extent).unwrap_or(0);
            let extent_offset = work.map(|b| b.offset).unwrap_or(0);
            let parent = work.map(|b| self.front[b.extent]);
            let parents = work.map(|b| b.count).unwrap_or(0);
            let next_work = if graph_mode && (scheduled_round + 1) % 32 == 0 {
                None // Never export a captured generation into the next window.
            } else {
                cursor.peek(&self.front, self.cfg.batch)?
            };
            let mut generation = None;
            let candidate_count = parents * self.moves;
            if trace_route {
                eprintln!("MGBFS_ROUTE_TRACE rank={} depth={} batch={batch_index} stage=batch_begin parents={parents} candidates={candidate_count}", self.cfg.rank, self.depth);
            }
            if let Some(a) = archive.as_deref_mut() {
                if trace_route {
                    eprintln!("MGBFS_ROUTE_TRACE rank={} depth={} batch={batch_index} stage=archive_begin", self.cfg.rank, self.depth);
                }
                let error = if graph_mode {
                    None
                } else if let Some(extent) = parent {
                    self.archive_range(
                        a,
                        extent.begin + extent_offset,
                        u64::from(parents),
                        extent_index,
                    )
                    .err()
                } else {
                    None
                };
                if trace_route {
                    eprintln!("MGBFS_ROUTE_TRACE rank={} depth={} batch={batch_index} stage=archive_enqueued error={}", self.cfg.rank, self.depth, error.is_some());
                }
                // Both ranks issue this epoch even when one has no parents.
                // A local archive failure must not strand its peer in exchange.
                if device_epoch {
                    // Host/API failure may prevent any further GPU submission.
                    // Return to the sole dispatcher's notification + abort path
                    // before issuing a collective or waiting for GPU progress.
                    if let Some(error) = error {
                        return Err(error);
                    }
                    check(unsafe {
                        mgbfs_owner_lsa_fatal_gate(
                            self.comm.0,
                            self.ring.ptr.cast(),
                            self.control.ptr.cast(),
                            self.collective_send.ptr.cast(),
                            self.collective_recv.ptr.cast(),
                            s,
                        )
                    })?;
                    if trace_route {
                        eprintln!("MGBFS_ROUTE_TRACE rank={} depth={} batch={batch_index} stage=archive_vote_queued", self.cfg.rank, self.depth);
                    }
                } else if self.all_max(u32::from(error.is_some()))? != 0 {
                    return Err(error.unwrap_or_else(|| "REMOTE_ARCHIVE_FATAL".into()));
                }
            }
            if trace_route {
                eprintln!(
                    "MGBFS_ROUTE_TRACE rank={} depth={} batch={batch_index} stage=generate_begin",
                    self.cfg.rank, self.depth
                );
            }
            if self.hash_first.as_ref().is_some_and(|h| h.device.is_some()) && work.is_some() {
                let batch = work.ok_or("GENERATION_BATCH_MISSING")?;
                let sequence = match prefetched.take() {
                    Some((expected, sequence)) if expected == batch => sequence,
                    Some(_) => return Err("GENERATION_BATCH_IDENTITY".into()),
                    None => self.enqueue_compact_frontier_generation(batch)?,
                };
                unsafe {
                    self.route_banks[0].generation_done.wait(sequence, s)?;
                }
                generation = Some(sequence);
                let fatal = self.route_banks[0].generation_control.ptr.cast();
                check(unsafe {
                    mgbfs_owner_import_transport_fatal(
                        fatal,
                        self.ring.ptr.cast(),
                        self.control.ptr.cast(),
                        s,
                    )
                })?;
                check(unsafe {
                    mgbfs_owner_lsa_fatal_gate(
                        self.comm.0,
                        self.ring.ptr.cast(),
                        self.control.ptr.cast(),
                        self.collective_send.ptr.cast(),
                        self.collective_recv.ptr.cast(),
                        s,
                    )
                })?;
            } else if let Some(h) = self.hash_first.as_ref() {
                h.parent_count.put_u32(parents)?;
                let (begin, physical) = parent
                    .map(|e| (e.sequence + extent_offset, e.begin + extent_offset))
                    .unwrap_or((0, 0));
                unsafe {
                    let generate = if self.hash_first_tensor_generation {
                        mgbfs_generate_hash_only_tc
                    } else {
                        mgbfs_generate_hash_only
                    };
                    check(generate(
                        h.n,
                        self.moves,
                        h.modulus,
                        self.stride as u32,
                        self.cfg.batch,
                        self.candidates,
                        self.cfg.rank,
                        begin,
                        self.states.at(physical as usize * self.stride).cast(),
                        h.generators.ptr.cast(),
                        h.coefficients.ptr.cast(),
                        h.offsets.ptr.cast(),
                        h.parent_count.ptr.cast(),
                        self.route_banks[0].child_hashes.ptr.cast(),
                        self.route_banks[0].children.ptr.cast(),
                        self.route_banks[0].route_count.ptr.cast(),
                        h.local_fatal.ptr.cast(),
                        s,
                    ))?;
                    if !device_epoch {
                        check(cudaStreamSynchronize(s))?;
                    }
                }
                if device_epoch {
                    check(unsafe {
                        mgbfs_owner_import_transport_fatal(
                            h.local_fatal.ptr.cast(),
                            self.ring.ptr.cast(),
                            self.control.ptr.cast(),
                            s,
                        )
                    })?;
                    check(unsafe {
                        mgbfs_owner_lsa_fatal_gate(
                            self.comm.0,
                            self.ring.ptr.cast(),
                            self.control.ptr.cast(),
                            self.collective_send.ptr.cast(),
                            self.collective_recv.ptr.cast(),
                            s,
                        )
                    })?;
                } else if self.all_max(h.local_fatal.one::<u32>()?)? != 0 {
                    return Err("HASH_FIRST_GENERATION_FATAL".into());
                }
            } else if let Some(batch) = work {
                let sequence = match prefetched.take() {
                    Some((expected, sequence)) if expected == batch => sequence,
                    Some(_) => return Err("GENERATION_BATCH_IDENTITY".into()),
                    None => self.enqueue_compact_frontier_generation(batch)?,
                };
                unsafe {
                    self.route_banks[0].generation_done.wait(sequence, s)?;
                }
                generation = Some(sequence);
            }
            if trace_sync {
                check(unsafe { cudaStreamSynchronize(s) })?;
            }
            if trace_route {
                eprintln!(
                    "MGBFS_ROUTE_TRACE rank={} depth={} batch={batch_index} stage=generation_end",
                    self.cfg.rank, self.depth
                );
            }
            unsafe {
                if trace_route {
                    eprintln!(
                        "MGBFS_ROUTE_TRACE rank={} depth={} batch={batch_index} stage=route_begin",
                        self.cfg.rank, self.depth
                    );
                }
                if let Some(ab) = self.shard_ab.as_ref() {
                    if ab.sorted_merge {
                        // Full key order also preserves owner/shard prefixes.
                        // No pre-dedup: states and reference indices remain paired.
                        check(mgbfs_route_run(
                            self.route.0,
                            self.route_banks[0].child_hashes.ptr,
                            self.identity_refs.ptr.cast(),
                            self.route_banks[0].sorted_hashes.ptr,
                            self.route_banks[0].sorted_refs.ptr.cast(),
                            self.route_banks[0].route_count.ptr.cast(),
                            candidate_count,
                            0,
                            s,
                        ))?;
                    } else {
                        check(mgbfs_route_run_sharded(
                            self.route.0,
                            self.route_banks[0].child_hashes.ptr,
                            self.identity_refs.ptr.cast(),
                            self.route_banks[0].sorted_hashes.ptr,
                            self.route_banks[0].sorted_refs.ptr.cast(),
                            self.route_banks[0].route_count.ptr.cast(),
                            candidate_count,
                            self.cfg.world * ab.shape.maximum,
                            s,
                        ))?;
                    }
                } else {
                    check(mgbfs_route_run(
                        self.route.0,
                        self.route_banks[0].child_hashes.ptr,
                        self.identity_refs.ptr.cast(),
                        self.route_banks[0].sorted_hashes.ptr,
                        self.route_banks[0].sorted_refs.ptr.cast(),
                        self.route_banks[0].route_count.ptr.cast(),
                        candidate_count,
                        self.cfg.prededup as i32,
                        s,
                    ))?;
                }
            }
            let packet_stride = if self.hash_first.is_some() {
                16
            } else {
                self.stride
            };
            if self.shard_key_first.is_some() {
                check(unsafe {
                    mgbfs_exchange_count_device_n(
                        self.cfg.world,
                        self.candidates,
                        self.route_banks[0].sorted_hashes.ptr,
                        self.route_banks[0].route_count.ptr.cast(),
                        self.route_banks[0].owner_counts.ptr.cast(),
                        s,
                    )
                })?;
            } else {
                check(unsafe {
                    mgbfs_exchange_pack_device_n(
                        self.cfg.world,
                        packet_stride as u32,
                        self.candidates,
                        self.route_banks[0].children.ptr.cast(),
                        candidate_count,
                        self.route_banks[0].sorted_hashes.ptr,
                        self.route_banks[0].sorted_refs.ptr.cast(),
                        self.route_banks[0].route_count.ptr.cast(),
                        self.route_banks[0].packed_states.ptr.cast(),
                        self.route_banks[0].owner_counts.ptr.cast(),
                        s,
                    )
                })?;
            }
            if self.rank_owner_mode() {
                let window = self.owner_window.as_ref().ok_or("OWNER_WINDOW_MISSING")?;
                let logical_owner = self
                    .cfg
                    .logical_owner_to_rank
                    .iter()
                    .position(|&rank| rank == self.cfg.rank)
                    .ok_or("OWNER_MAP")? as u32;
                check(unsafe {
                    mgbfs_owner_window_from_counts(
                        self.cfg.world,
                        self.candidates,
                        logical_owner,
                        self.route_banks[0].owner_counts.ptr.cast(),
                        self.route_banks[0].route_count.ptr.cast(),
                        window.ptr.cast(),
                        window.at(4).cast(),
                        s,
                    )
                })?;
            }
            if self.lsa_view.is_some() {
                check(unsafe { cudaEventRecord(self.pack_done.0, s) })?;
            } else {
                self.wait_comm_stream(s)?;
            }
            let host_ranges = if self.lsa_view.is_none() {
                let routed = self.route_banks[0].route_count.one::<u32>()?;
                let mut owner_counts = [0u32; 8];
                self.route_banks[0]
                    .owner_counts
                    .read(&mut owner_counts[..self.cfg.world as usize])?;
                if crate::route_count::packed_count(
                    candidate_count,
                    &owner_counts[..self.cfg.world as usize],
                )? != routed
                {
                    return Err("EXCHANGE_COUNT_MISMATCH".into());
                }
                Some((
                    routed,
                    crate::route_count::packed_rank_ranges(
                        self.candidates,
                        &owner_counts[..self.cfg.world as usize],
                        &self.cfg.logical_owner_to_rank[..self.cfg.world as usize],
                    )?,
                ))
            } else {
                // LSA consumes the device counts and checks their sum/capacity
                // before copying. No D2H count is needed for this route.
                None
            };
            if trace_route {
                eprintln!("MGBFS_ROUTE_TRACE rank={} depth={} batch={batch_index} stage=route_end routed={:?}", self.cfg.rank, self.depth, host_ranges.as_ref().map(|(rows, _)| rows));
                eprintln!(
                    "MGBFS_ROUTE_TRACE rank={} depth={} batch={batch_index} stage=pack_end",
                    self.cfg.rank, self.depth
                );
            }
            if let Some(sequence) = generation {
                // Reuse children/child_hashes only after pack has finished.
                // LSA keeps this dependency entirely on GPU; legacy NCCL
                // retains the host-observed completion path.
                if self.lsa_view.is_some() {
                    unsafe {
                        self.route_banks[0]
                            .generation_done
                            .retire_after_device_barrier(
                                sequence,
                                self.generation_stream.0,
                                self.pack_done.0,
                            )?;
                    }
                } else {
                    if !self.route_banks[0].generation_done.poll(sequence)? {
                        return Err("GENERATION_PACK_ORDER".into());
                    }
                    self.route_banks[0].generation_done.retire(sequence)?;
                }
                if let Some(next) = next_work {
                    let sequence = self.enqueue_compact_frontier_generation(next)?;
                    prefetched = Some((next, sequence));
                    self.dense_lookahead = self
                        .dense_lookahead
                        .checked_add(1)
                        .ok_or("GENERATION_COUNTER_OVERFLOW")?;
                }
            }
            let world = self.cfg.world;
            let (local_offset, local_rows) = host_ranges
                .as_ref()
                .map_or((0, 0), |(_, ranges)| ranges[self.cfg.rank as usize]);
            // The same bounded receive slot serves every XOR peer round.
            // All ranks enter even when their parent batch or payload is empty.
            for round in 1..world.max(2) {
                self.ensure_not_cancelled()?;
                if trace_route {
                    eprintln!("MGBFS_ROUTE_TRACE rank={} depth={} batch={batch_index} round={round} stage=exchange_begin", self.cfg.rank, self.depth);
                }
                let exchange_peer = if world == 1 {
                    0
                } else {
                    crate::route_count::exchange_peer(world, self.cfg.rank, round)?
                };
                let (remote_offset, remote_rows) = host_ranges
                    .as_ref()
                    .map_or((0, 0), |(_, ranges)| ranges[exchange_peer as usize]);
                let lsa = self.lsa_view;
                let rank_mode = self.rank_owner_mode();
                let received = if self.cfg.world == 1 {
                    0
                } else if lsa.is_some() {
                    let logical_owner = self
                        .cfg
                        .logical_owner_to_rank
                        .iter()
                        .position(|&rank| rank == exchange_peer)
                        .ok_or("OWNER_MAP")? as u32;
                    check(unsafe {
                        cudaStreamWaitEvent(self.exchange_stream.0, self.pack_done.0, 0)
                    })?;
                    if lsa_owner_recorded {
                        check(unsafe {
                            cudaStreamWaitEvent(
                                self.exchange_stream.0,
                                self.owner_consumed
                                    .as_ref()
                                    .ok_or("LSA_OWNER_EVENT_MISSING")?
                                    .0,
                                0,
                            )
                        })?;
                    }
                    check(unsafe {
                        mgbfs_nccl_lsa_exchange_rows(
                            self.comm.0,
                            self.route_banks[0].sorted_hashes.ptr,
                            if self.shard_key_first.is_some() {
                                std::ptr::null()
                            } else {
                                self.route_banks[0].packed_states.ptr
                            },
                            self.route_banks[0].owner_counts.ptr.cast(),
                            self.collective_recv.ptr.cast(),
                            logical_owner,
                            exchange_peer,
                            packet_stride as u32,
                            self.exchange_stream.0,
                        )
                    })?;
                    check(unsafe {
                        cudaEventRecord(self.exchange_done.0, self.exchange_stream.0)
                    })?;
                    if trace_route {
                        eprintln!("MGBFS_ROUTE_TRACE rank={} depth={} batch={batch_index} round={round} stage=lsa_exchange_queued", self.cfg.rank, self.depth);
                    }
                    // The row count remains on device; no host-sized payload
                    // handshake or readback is needed for this peer round.
                    0
                } else {
                    let communication = self.exchange_stream.0;
                    let received = if let Some(h) = self
                        .shard_key_first
                        .as_ref()
                        .filter(|h| self.cfg.world == 2 && h.peer_metadata_enabled)
                    {
                        // Both peers inspect the same two counts and sticky status
                        // words before posting any variable-sized payload. The
                        // fixed metadata lease drains before its regeneration reuse.
                        check(unsafe {
                            mgbfs_device_store_u32(
                                h.peer_metadata.ptr.cast(),
                                remote_rows,
                                communication,
                            )
                        })?;
                        check(unsafe {
                            cudaMemcpyAsync(
                                h.peer_metadata.at(4),
                                self.ring.at(48),
                                4,
                                3,
                                communication,
                            )
                        })?;
                        check(unsafe {
                            mgbfs_nccl_send_recv(
                                self.comm.0,
                                h.peer_metadata.ptr,
                                8,
                                exchange_peer,
                                h.peer_metadata.at(8),
                                8,
                                communication,
                            )
                        })?;
                        self.wait_comm_stream(communication)?;
                        let m = h.peer_metadata.one::<[u32; 4]>()?;
                        let fatal = m[1].max(m[3]);
                        if fatal != 0 {
                            return Err(format!("GROUP_INITIAL_EXCHANGE_FATAL_{fatal}"));
                        }
                        if m[0] > self.candidates || m[2] > self.candidates {
                            return Err("GROUP_INITIAL_EXCHANGE_COUNT_CAPACITY".into());
                        }
                        let incoming = m[2];
                        check(unsafe {
                            mgbfs_device_store_u32(
                                self.recv_count
                                    .as_ref()
                                    .ok_or("LEGACY_RECEIVE_BUFFER_MISSING")?
                                    .ptr
                                    .cast(),
                                incoming,
                                communication,
                            )
                        })?;
                        incoming
                    } else {
                        // The count is a launch argument, not a borrowed host
                        // slice. Publish it on the consuming stream so the NCCL
                        // size exchange follows the store without a host drain.
                        check(unsafe {
                            mgbfs_device_store_u32(
                                self.collective_send.ptr.cast(),
                                remote_rows,
                                communication,
                            )
                        })?;
                        check(unsafe {
                            mgbfs_nccl_send_recv(
                                self.comm.0,
                                self.collective_send.ptr,
                                4,
                                exchange_peer,
                                self.recv_count
                                    .as_ref()
                                    .ok_or("LEGACY_RECEIVE_BUFFER_MISSING")?
                                    .ptr,
                                4,
                                communication,
                            )
                        })?;
                        self.wait_comm_stream(communication)?;
                        let received = self
                            .recv_count
                            .as_ref()
                            .ok_or("LEGACY_RECEIVE_BUFFER_MISSING")?
                            .one::<u32>()?;
                        if received > self.candidates {
                            return Err("EXCHANGE_CAPACITY".into());
                        }
                        received
                    };
                    check(unsafe {
                        mgbfs_nccl_send_recv(
                            self.comm.0,
                            self.route_banks[0]
                                .sorted_hashes
                                .at(remote_offset as usize * 16),
                            u64::from(remote_rows) * 16,
                            exchange_peer,
                            self.recv_hashes
                                .as_ref()
                                .ok_or("LEGACY_RECEIVE_BUFFER_MISSING")?
                                .ptr,
                            u64::from(received) * 16,
                            communication,
                        )
                    })?;
                    if self.shard_key_first.is_none() {
                        check(unsafe {
                            mgbfs_nccl_send_recv(
                                self.comm.0,
                                self.route_banks[0]
                                    .packed_states
                                    .at(remote_offset as usize * packet_stride),
                                u64::from(remote_rows) * packet_stride as u64,
                                exchange_peer,
                                self.recv_states
                                    .as_ref()
                                    .ok_or("LEGACY_RECEIVE_BUFFER_MISSING")?
                                    .ptr,
                                u64::from(received) * packet_stride as u64,
                                communication,
                            )
                        })?;
                    }
                    check(unsafe { cudaEventRecord(self.exchange_done.0, communication) })?;
                    received
                };
                if let Some(parent_extent) = parent.filter(|_| {
                    round == 1 && self.hash_first.is_none() && self.shard_key_first.is_none()
                }) {
                    if archive.is_some()
                        || (self.archived_depth == Some(self.depth)
                            && !archive_released[extent_index])
                    {
                        check(unsafe {
                            cudaStreamWaitEvent(
                                s,
                                self.archive_done[extent_index].0,
                                u32::from(graph_mode),
                            ) // cudaEventWaitExternal during capture
                        })?;
                        archive_released[extent_index] = true;
                    }
                    let mut live = parent_extent;
                    live.sequence += extent_offset;
                    live.begin = live.sequence % u64::from(self.cfg.state_ring_capacity);
                    live.count -= extent_offset;
                    live.granted_rows = live.count as u32;
                    check(unsafe {
                        mgbfs_state_retire_dense_prefix_value(
                            self.ring.ptr.cast(),
                            live,
                            u64::from(parents),
                            s,
                        )
                    })?;
                }
                // Key-first keeps parents live through materialization. The fixed
                // initial count/fatal packet has already gated hash exchange;
                // selection metadata and the post-owner vote gate regeneration
                // and retirement. No retirement occurs in this pre-owner block.
                // Keep the legacy vote for all other transports/configurations.
                if round == 1
                    && self.hash_first.is_none()
                    && !(self.lsa_view.is_none()
                        && self
                            .shard_key_first
                            .as_ref()
                            .is_some_and(|h| h.reuse_preowner_status))
                {
                    if world > 1 {
                        // The vote must follow this round's P2P on the same
                        // communicator, including zero-payload exchange.
                        check(unsafe { cudaStreamWaitEvent(s, self.exchange_done.0, 0) })?;
                    }
                    if let Some(view) = lsa {
                        check(unsafe {
                            mgbfs_owner_import_transport_fatal(
                                view.fatal,
                                self.ring.ptr.cast(),
                                self.control.ptr.cast(),
                                s,
                            )
                        })?;
                    }
                    if trace_route {
                        eprintln!("MGBFS_ROUTE_TRACE rank={} depth={} batch={batch_index} round={round} stage=retire_import_queued", self.cfg.rank, self.depth);
                    }
                    if device_epoch {
                        // The common result poisons ring/control on-device before
                        // any rank can commit this owner epoch. Host/API errors
                        // use the cancellation sideband instead of a batch vote.
                        check(unsafe {
                            mgbfs_owner_lsa_fatal_gate(
                                self.comm.0,
                                self.ring.ptr.cast(),
                                self.control.ptr.cast(),
                                self.collective_send.ptr.cast(),
                                self.collective_recv.ptr.cast(),
                                s,
                            )
                        })?;
                        if trace_route {
                            eprintln!("MGBFS_ROUTE_TRACE rank={} depth={} batch={batch_index} round={round} stage=preowner_vote_queued", self.cfg.rank, self.depth);
                        }
                    } else {
                        let code = self.all_max_ring_fatal()?;
                        if code != 0 {
                            return Err(format!("GROUP_STATE_RING_RETIRE_FATAL_{code}"));
                        }
                    }
                }
                if round != 1 || self.hash_first.is_some() {
                    if let Some(view) = lsa {
                        check(unsafe { cudaStreamWaitEvent(s, self.exchange_done.0, 0) })?;
                        check(unsafe {
                            mgbfs_owner_import_transport_fatal(
                                view.fatal,
                                self.ring.ptr.cast(),
                                self.control.ptr.cast(),
                                s,
                            )
                        })?;
                        if device_epoch {
                            check(unsafe {
                                mgbfs_owner_lsa_fatal_gate(
                                    self.comm.0,
                                    self.ring.ptr.cast(),
                                    self.control.ptr.cast(),
                                    self.collective_send.ptr.cast(),
                                    self.collective_recv.ptr.cast(),
                                    s,
                                )
                            })?;
                        } else if self.all_max_ring_fatal()? != 0 {
                            return Err("GROUP_LSA_TRANSPORT_FATAL".into());
                        }
                    } else {
                        self.wait_comm_stream(s)?;
                    }
                }
                let local_states: *const u8 = unsafe {
                    self.route_banks[0]
                        .packed_states
                        .at(local_offset as usize * packet_stride)
                        .cast()
                };
                let local_hashes: *const c_void = unsafe {
                    self.route_banks[0]
                        .sorted_hashes
                        .at(local_offset as usize * 16)
                };
                let (remote_states, remote_hashes, remote_count): (
                    *const u8,
                    *const c_void,
                    *const u32,
                ) = if let Some(view) = lsa {
                    (view.states, view.hashes, view.count)
                } else {
                    (
                        self.recv_states
                            .as_ref()
                            .ok_or("LEGACY_RECEIVE_BUFFER_MISSING")?
                            .ptr
                            .cast(),
                        self.recv_hashes
                            .as_ref()
                            .ok_or("LEGACY_RECEIVE_BUFFER_MISSING")?
                            .ptr,
                        self.recv_count
                            .as_ref()
                            .ok_or("LEGACY_RECEIVE_BUFFER_MISSING")?
                            .ptr
                            .cast(),
                    )
                };
                let remote_ready = self.exchange_done.0;
                let world = self.cfg.world;
                if trace_route {
                    eprintln!("MGBFS_ROUTE_TRACE rank={} depth={} batch={batch_index} round={round} stage=owner_begin received={received}", self.cfg.rank, self.depth);
                }
                let mut batch_error = process_owner_pair(
                    if device_epoch {
                        OwnerFailurePolicy::CancelGroup
                    } else {
                        OwnerFailurePolicy::CollectiveVote
                    },
                    (
                        0,
                        (
                            local_states,
                            local_hashes,
                            if round == 1 { local_rows } else { 0 },
                        ),
                    ),
                    (1, (remote_states, remote_hashes, received)),
                    |(group, (states, hashes, rows))| {
                        if rank_mode {
                            if !crate::route_count::rank_owner_group_active(world, round, group)? {
                                return Ok(());
                            }
                            #[cfg(debug_assertions)]
                            if group == 1
                                && round == 1
                                && scheduled_rounds > 1
                                && TEST_OWNER_HOST_FAULT.with(|flag| flag.replace(false))
                            {
                                return Err("TEST_INJECTED_OWNER_HOST_ERROR".into());
                            }
                            let window =
                                self.owner_window.as_ref().ok_or("OWNER_WINDOW_MISSING")?;
                            let (states, hashes, begin, rows, source_rows) = if group == 0 {
                                (
                                    self.route_banks[0].packed_states.ptr as *const u8,
                                    self.route_banks[0].sorted_hashes.ptr as *const c_void,
                                    window.ptr as *const u32,
                                    unsafe { window.at(4) } as *const u32,
                                    self.route_banks[0].route_count.ptr as *const u32,
                                )
                            } else {
                                (
                                    remote_states,
                                    remote_hashes,
                                    unsafe { window.at(8) } as *const u32,
                                    remote_count,
                                    remote_count,
                                )
                            };
                            if let Some(ab) = self.shard_ab.as_ref() {
                                if self.shard_key_first.is_some() {
                                    let handle = ab.handle;
                                    let bound = ab.input_bound;
                                    check(unsafe {
                                        mgbfs_shard_ab_pipeline_select(
                                            handle,
                                            hashes,
                                            begin,
                                            rows,
                                            source_rows,
                                            bound,
                                        )
                                    })?;
                                    return self.materialize_shard_selected(
                                        parent,
                                        extent_offset,
                                        parents,
                                        round,
                                        group,
                                        remote_offset,
                                    );
                                }
                                return check(unsafe {
                                    mgbfs_shard_ab_pipeline_push(
                                        ab.handle,
                                        hashes,
                                        states,
                                        begin,
                                        rows,
                                        source_rows,
                                        ab.input_bound,
                                    )
                                });
                            }
                            if self.native_rank.is_some() {
                                return self.commit_rank_native_batch(
                                    states,
                                    hashes,
                                    begin,
                                    rows,
                                    source_rows,
                                    group,
                                    None,
                                );
                            }
                            #[cfg(feature = "library-owner")]
                            return self.commit_rank_library_batch(
                                states,
                                hashes,
                                begin,
                                rows,
                                source_rows,
                                group,
                                None,
                            );
                            #[cfg(not(feature = "library-owner"))]
                            return Err("RANK_OWNER_BACKEND_MISSING".into());
                        }
                        self.commit_owner_batch(states, hashes, rows, group)
                    },
                    || {
                        if world > 1 {
                            // Executed even after a local owner failure and for
                            // empty receive payloads. The next failure collective
                            // on s therefore cannot overtake the P2P operations.
                            check(unsafe { cudaStreamWaitEvent(s, remote_ready, 0) })?;
                        }
                        Ok(())
                    },
                )
                .err();
                if trace_route {
                    eprintln!("MGBFS_ROUTE_TRACE rank={} depth={} batch={batch_index} round={round} stage=owner_end", self.cfg.rank, self.depth);
                }
                if device_epoch {
                    // A host/API error is not a device logical fatal: this rank
                    // may be unable to issue the next collective. Outer advance
                    // publishes cancellation before serialized communicator abort.
                    if let Some(error) = batch_error {
                        return Err(error);
                    }
                    // All ranks issue the post-owner vote, including an empty
                    // peer round. Its device result predicates the next LSA
                    // rendezvous without returning a count to the host.
                    check(unsafe {
                        mgbfs_owner_lsa_fatal_gate(
                            self.comm.0,
                            self.ring.ptr.cast(),
                            self.control.ptr.cast(),
                            self.collective_send.ptr.cast(),
                            self.collective_recv.ptr.cast(),
                            s,
                        )
                    })?;
                }
                if lsa.is_some()
                    && self.hash_first.is_none()
                    && (batch_error.is_none() || device_epoch)
                {
                    // Every rank waits for its own receive-slot consumer before
                    // entering the next all-rank LSA barrier. A record failure
                    // must participate in the existing group error vote.
                    let recorded = self
                        .owner_consumed
                        .as_ref()
                        .ok_or_else(|| "LSA_OWNER_EVENT_MISSING".to_string())
                        .and_then(|event| check(unsafe { cudaEventRecord(event.0, s) }));
                    match recorded {
                        Ok(()) => lsa_owner_recorded = true,
                        Err(error) => batch_error = Some(error),
                    }
                }
                if device_epoch {
                    if let Some(error) = batch_error {
                        // Recording the last-reader event itself failed. Do not
                        // wait for GPU progress before notifying and aborting.
                        return Err(error);
                    }
                } else {
                    if self.lsa_view.is_none()
                        && self
                            .shard_key_first
                            .as_ref()
                            .is_some_and(|h| h.combined_status)
                    {
                        // Fuse host enqueue status with sticky GPU regeneration failure.
                        // This all-rank gate is before current-parent retirement and
                        // before any publication. Failed peer responses can affect only
                        // the unfinished future; parents remain available for INCOMPLETE.
                        self.collective_send
                            .put_u32(u32::from(batch_error.is_some()))?;
                        check(unsafe {
                            mgbfs_owner_import_transport_fatal(
                                self.collective_send.ptr.cast(),
                                self.ring.ptr.cast(),
                                self.control.ptr.cast(),
                                s,
                            )
                        })?;
                        let code = self.all_max_ring_fatal()?;
                        if code != 0 {
                            return Err(batch_error.unwrap_or_else(|| {
                                format!("GROUP_STATE_RING_RETIRE_FATAL_{code}")
                            }));
                        }
                    } else {
                        vote_group_error(
                            batch_error.map_or(Ok(()), Err),
                            |failed| Ok(self.all_max(u32::from(failed))? != 0),
                            "REMOTE_OWNER_BATCH_FATAL".into(),
                        )?;
                    }
                }
                if self.hash_first.is_some() {
                    self.materialize_hash_first(parent, extent_offset, parents, round)?;
                    if lsa.is_some() {
                        check(unsafe {
                            cudaEventRecord(
                                self.owner_consumed
                                    .as_ref()
                                    .ok_or("LSA_OWNER_EVENT_MISSING")?
                                    .0,
                                s,
                            )
                        })?;
                        lsa_owner_recorded = true;
                    }
                }
            }
            if self.hash_first.is_some() || self.shard_key_first.is_some() {
                if let Some(parent_extent) = parent {
                    if archive.is_some()
                        || (self.archived_depth == Some(self.depth)
                            && !archive_released[extent_index])
                    {
                        check(unsafe {
                            cudaStreamWaitEvent(s, self.archive_done[extent_index].0, 0)
                        })?;
                        archive_released[extent_index] = true;
                    }
                    let mut live = parent_extent;
                    live.sequence += extent_offset;
                    live.begin = live.sequence % u64::from(self.cfg.state_ring_capacity);
                    live.count -= extent_offset;
                    live.granted_rows = live.count as u32;
                    check(unsafe {
                        mgbfs_state_retire_dense_prefix_value(
                            self.ring.ptr.cast(),
                            live,
                            u64::from(parents),
                            s,
                        )
                    })?;
                }
                if device_epoch {
                    check(unsafe {
                        mgbfs_owner_lsa_fatal_gate(
                            self.comm.0,
                            self.ring.ptr.cast(),
                            self.control.ptr.cast(),
                            self.collective_send.ptr.cast(),
                            self.collective_recv.ptr.cast(),
                            s,
                        )
                    })?;
                } else {
                    let retirement_error = self.all_max_ring_fatal()?;
                    if retirement_error != 0 {
                        return Err(format!("GROUP_STATE_RING_RETIRE_FATAL_{retirement_error}"));
                    }
                }
            }
            if graph_mode
                && ((scheduled_round + 1) % 32 == 0 || scheduled_round + 1 == scheduled_rounds)
            {
                self.batch_graph
                    .as_mut()
                    .ok_or("BATCH_GRAPH_MISSING")?
                    .submit(scheduled_round % 32 + 1)?;
                // Captured events encode graph edges; direct tail batches need
                // an ordinary completion record after the launched window.
                check(unsafe {
                    cudaEventRecord(
                        self.owner_consumed
                            .as_ref()
                            .ok_or("LSA_OWNER_EVENT_MISSING")?
                            .0,
                        s,
                    )
                })?;
                if scheduled_round + 1 == (scheduled_rounds / 32) * 32
                    && scheduled_round + 1 < scheduled_rounds
                {
                    // A graph launch does not enqueue its captured kernels on
                    // the original generation stream. Its first direct tail
                    // producer must not overwrite shared children/hash buffers
                    // while the launched window still reads them.
                    check(unsafe {
                        cudaStreamWaitEvent(
                            self.generation_stream.0,
                            self.owner_consumed
                                .as_ref()
                                .ok_or("LSA_OWNER_EVENT_MISSING")?
                                .0,
                            0,
                        )
                    })?;
                }
            }
            if device_epoch
                && (!graph_mode
                    || (scheduled_round + 1) % 32 == 0
                    || scheduled_round + 1 == scheduled_rounds)
            {
                let slot = epoch_serial % self.epoch_completed.len();
                check(unsafe { cudaEventRecord(self.epoch_completed[slot].0, s) })?;
                self.epoch_outstanding.push_back(slot);
                epoch_serial = epoch_serial.checked_add(1).ok_or("EPOCH_SEQUENCE")?;
            }
            if trace_route {
                batch_index = batch_index.checked_add(1).ok_or("TRACE_BATCH_OVERFLOW")?;
            }
        }
        let _finalize_range = TraceRange::new(trace_ranges, b"mgbfs.FinalizeDepth\0");
        while device_epoch && !self.epoch_outstanding.is_empty() {
            let slot = *self.epoch_outstanding.front().ok_or("EPOCH_CREDIT_EMPTY")?;
            self.wait_epoch_credit(slot)?;
            self.epoch_outstanding.pop_front();
        }
        if let Some(a) = archive.as_deref_mut() {
            let error = a
                .layer(u64::from(self.depth), u64::from(self.current_count))
                .err();
            if self.all_max(u32::from(error.is_some()))? != 0 {
                return Err(error.unwrap_or_else(|| "REMOTE_ARCHIVE_LAYER_FATAL".into()));
            }
            self.archived_depth = Some(self.depth);
        }
        if let Some(owner) = self.owner.as_ref() {
            unsafe {
                check(mgbfs_compact_hash_layer(
                    owner.accepted.ptr,
                    owner.lengths.ptr.cast(),
                    self.cfg.buckets,
                    self.cfg.bucket_capacity,
                    self.prev.ptr,
                    self.cfg.layer_capacity,
                    self.directory.ptr.cast(),
                    self.route_banks[0].route_count.ptr.cast(),
                    self.fatal.ptr.cast(),
                    s,
                ))?;
                check(cudaStreamSynchronize(s))?;
            }
        }
        if let Some(ab) = self.shard_ab.as_ref() {
            let mut keys = std::ptr::null_mut();
            let mut states = std::ptr::null_mut();
            let mut count = std::ptr::null();
            check(unsafe {
                mgbfs_shard_ab_pipeline_finalize(ab.handle, &mut keys, &mut states, &mut count)
            })?;
            check(unsafe {
                mgbfs_shard_ab_pipeline_prepare_publish(
                    ab.handle,
                    self.ring.ptr,
                    self.control.ptr,
                    self.extent.ptr,
                    self.layer_count.ptr.cast(),
                    self.cfg.layer_capacity,
                )
            })?;
            check(unsafe { cudaStreamSynchronize(s) })?;
            let prepared_control = self.control.one::<Control>()?;
            let prepared_ring = self.ring.one::<Ring>()?;
            let prepared_error = self.all_max(prepared_control.error.max(prepared_ring.fatal))?;
            if prepared_error != 0 {
                return Err(format!("SHARD_AB_PREPARE_FATAL_{prepared_error}"));
            }
            check(unsafe {
                mgbfs_shard_ab_pipeline_publish(
                    ab.handle,
                    self.ring.ptr,
                    self.control.ptr,
                    self.extent.ptr,
                    self.states.ptr.cast(),
                    self.prev.ptr,
                    self.layer_count.ptr.cast(),
                    self.cfg.layer_capacity,
                    self.next_extent_count
                        .as_ref()
                        .ok_or("NEXT_EXTENT_COUNT_MISSING")?
                        .ptr
                        .cast(),
                    self.next_extents
                        .as_ref()
                        .ok_or("NEXT_EXTENTS_MISSING")?
                        .ptr,
                    self.route_banks[0].route_count.ptr.cast(),
                )
            })?;
        }
        if self.rank_owner_mode() {
            let ready = (|| -> Result<Vec<Extent>> {
                check(unsafe { cudaStreamSynchronize(s) })?;
                let control = self.control.one::<Control>()?;
                let ring = self.ring.one::<Ring>()?;
                if control.error != 0 || ring.fatal != 0 {
                    return Err(format!(
                        "LIBRARY_RANK_DEPTH_FATAL_{}_{}",
                        control.error, ring.fatal
                    ));
                }
                let count = self
                    .next_extent_count
                    .as_ref()
                    .ok_or("NEXT_EXTENT_COUNT_MISSING")?
                    .one::<u32>()? as usize;
                if count > 2 || !self.next.is_empty() {
                    return Err("NEXT_EXTENT_CAPACITY".into());
                }
                let mut extents = vec![Extent::default(); count];
                self.next_extents
                    .as_ref()
                    .ok_or("NEXT_EXTENTS_MISSING")?
                    .read(&mut extents)?;
                if extents
                    .iter()
                    .any(|e| e.ready != 1 || e.count == 0 || e.granted_rows as u64 != e.count)
                    || extents.iter().map(|e| e.count).sum::<u64>()
                        != u64::from(self.layer_count.one::<u32>()?)
                {
                    return Err("NEXT_EXTENT_MISMATCH".into());
                }
                Ok(extents)
            })();
            if self.all_max(u32::from(ready.is_err()))? != 0 {
                return Err(ready
                    .err()
                    .unwrap_or_else(|| "REMOTE_NEXT_EXTENT_FATAL".into()));
            }
            self.next.extend(ready?);
            if self.shard_ab.is_some()
                && std::env::var_os("MGBFS_TEST_VERIFY_STATE_HASH_ALIGNMENT").is_some()
            {
                if std::env::var("MGBFS_SHARD_AB_DEDUP").ok().as_deref() == Some("SORT_MERGE") {
                    return Err("HASH_ALIGNMENT_REQUIRES_HASH_ORDER".into());
                }
                let mut ordinal = 0usize;
                for extent in &self.next {
                    let mut at = 0u64;
                    while at < extent.count {
                        let n = (extent.count - at).min(u64::from(self.cfg.batch)) as u32;
                        check(unsafe {
                            mgbfs_hash_run(
                                self.archive_hash.0,
                                self.states
                                    .at((extent.begin + at) as usize * self.stride)
                                    .cast(),
                                self.archive_hashes.ptr.cast(),
                                n,
                                s,
                            )
                        })?;
                        check(unsafe {
                            mgbfs_debug_hashes_equal(
                                self.prev.at(ordinal * 16),
                                self.archive_hashes.ptr,
                                n,
                                self.ring.at(48).cast(),
                                s,
                            )
                        })?;
                        at += u64::from(n);
                        ordinal += n as usize;
                    }
                }
                check(unsafe { cudaStreamSynchronize(s) })?;
                let error = self.all_max(self.ring.one::<Ring>()?.fatal)?;
                if error != 0 {
                    return Err(format!("STATE_HASH_ALIGNMENT_FATAL_{error}"));
                }
            }
        }
        #[cfg(feature = "library-owner")]
        if let Some(library) = self.library_owner.as_mut() {
            let target = unsafe {
                history_view(
                    &self.prev,
                    library.plane_words,
                    &(0..self.cfg.layer_capacity),
                )
            };
            let count = if library.rank_mode {
                unsafe { finalize_rank_owner(library, target, s)? }
            } else {
                unsafe { finalize_shards(&mut library.shards, target, &mut library.previous, s)? }
            };
            library.closed = true;
            std::mem::swap(&mut library.previous, &mut library.current);
            // Finalization reads this word through the synchronous host
            // snapshot immediately below, outside the producer stream.
            self.route_banks[0].route_count.put(&[count])?;
        }
        if self.fatal.one::<u32>()? != 0 {
            return Err("FINALIZE_FATAL".into());
        }
        let count = self.route_banks[0].route_count.one::<u32>()?;
        if self.layer_count.one::<u32>()? != count {
            return Err("LAYER_COUNT_MISMATCH".into());
        }
        if self.owner.is_some() {
            self.directory.read(&mut self.prev_dir)?;
            std::mem::swap(&mut self.prev_dir, &mut self.curr_dir);
        }
        std::mem::swap(&mut self.prev, &mut self.curr);
        std::mem::swap(&mut self.front, &mut self.next);
        self.prev_count = self.current_count;
        self.current_count = count;
        self.depth = self.depth.checked_add(1).ok_or("DEPTH_OVERFLOW")?;
        Ok(self.all_max((count > 0) as u32)? != 0)
    }
}
