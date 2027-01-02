//! Double-buffered source routing. Owner completion controls when a slot is reusable.
use super::*;

impl SegmentedDistributedBfs {
    // The sender slot is independent of the previous slot leased to owners.
    // Routing may run while those owners deduplicate; the slot is never reused
    // until the previous accept_parallel call has drained every owner lane.
    pub(super) fn start_route(
        &self,
        slot: usize,
        work: &[Range],
        wi: usize,
        cursor: u64,
        batch: u32,
    ) -> Result<()> {
        let st = self.route_stream.ptr;
        let p = &self.plan;
        let send = &self.send[slot];
        let errors = &self.route_errors[slot];
        crate::generic_native::checked!(cudaMemsetAsync, unsafe {
            cudaMemsetAsync(send.counts.ptr, 0, send.counts.bytes, st)
        })?;
        crate::generic_native::checked!(cudaMemsetAsync, unsafe {
            cudaMemsetAsync(errors.ptr, 0, 12, st)
        })?;
        if wi < work.len() {
            let r = work[wi];
            let count = u32::try_from(u64::from(batch).min(r.end - cursor))
                .map_err(|_| "SEGMENTED_BATCH_RANGE")?;
            let (parent, stride) = self.route_parents(r, cursor, count, errors.at(0), st)?;
            if let Some(affine) = &self.affine_packed {
                let scratch = self
                    .route_scratch
                    .as_ref()
                    .ok_or("SEGMENTED_BATCH_ROUTE_SCRATCH_MISSING")?;
                affine.dispatch(
                    affine_packed::RouteArgs {
                        program: affine.program,
                        program_status: affine.status.ptr.cast(),
                        parents: parent.cast(),
                        parent_stride: stride,
                        parent_begin: 0,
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
                        records: send.records.ptr,
                        payload: send.states.ptr.cast(),
                        counts: send.counts.ptr.cast(),
                        error: errors.at(0),
                    },
                    scratch.ptr,
                    scratch.bytes,
                    u32::try_from(send.records.bytes / 32)
                        .map_err(|_| "AFFINE_PACKED_ROUTE_SIZE")?,
                    st,
                    !p.packed_candidates(),
                )?;
            } else if let Some(packed) = self.pack4 {
                let b = self.bitmap.as_ref().ok_or("BITMAP_PACK4_REQUIRES_BITMAP")?;
                crate::generic_native::checked!(mgbfs_pack4_route, unsafe {
                    (packed.fns.route)(
                        Pack4RouteArgs {
                            dictionary: packed.dictionary,
                            domain: b.domain,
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
                            records: send.records.ptr.cast(),
                            payload: send.states.ptr,
                            counts: send.counts.ptr.cast(),
                            error: errors.at(0),
                            owner_page: b.owner_page,
                            owner_boundary: b.owner_boundary,
                        },
                        st,
                    )
                })?;
            } else if let Some(route) = &self.loop_free_route {
                let scratch = self
                    .route_scratch
                    .as_ref()
                    .ok_or("SEGMENTED_BATCH_ROUTE_SCRATCH_MISSING")?;
                crate::generic_native::checked!(mgbfs_segmented_loop_free_route_v1, unsafe {
                    (route.route)(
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
                        send.records.ptr.cast(),
                        send.counts.ptr.cast(),
                        errors.at(0),
                        send.states.ptr,
                        scratch.ptr,
                        scratch.bytes,
                        st,
                    )
                })?;
            } else if self.strategy == SegmentStrategy::Batch {
                let (bitmap, word_shard, domain) = if let Some(b) = &self.bitmap {
                    (1, 1, b.domain)
                } else {
                    (
                        0,
                        0,
                        BitmapDeviceDomain {
                            symbols: ptr::null(),
                            counts: ptr::null(),
                            distinct: 0,
                            elements: 0,
                            total: 0,
                        },
                    )
                };
                let scratch = self
                    .route_scratch
                    .as_ref()
                    .ok_or("SEGMENTED_BATCH_ROUTE_SCRATCH_MISSING")?;
                if let Some(b) = self
                    .bitmap
                    .as_ref()
                    .filter(|b| b.immutable_routes.is_some())
                {
                    let f = b.immutable_routes.unwrap().batch;
                    crate::generic_native::checked!(mgbfs_segmented_batch_route_v2, unsafe {
                        f(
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
                            0,
                            self.map.ptr.cast(),
                            self.cuts.as_ref().map_or(ptr::null(), |v| v.ptr.cast()),
                            send.records.ptr.cast(),
                            send.counts.ptr.cast(),
                            errors.at(0),
                            send.states.ptr,
                            scratch.ptr,
                            scratch.bytes,
                            st,
                            b.owner_page,
                            b.owner_boundary,
                        )
                    })?;
                } else {
                    crate::generic_native::checked!(mgbfs_segmented_batch_route, unsafe {
                        mgbfs_segmented_batch_route(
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
                            0,
                            self.map.ptr.cast(),
                            self.cuts.as_ref().map_or(ptr::null(), |v| v.ptr.cast()),
                            send.records.ptr.cast(),
                            send.counts.ptr.cast(),
                            errors.at(0),
                            send.states.ptr,
                            scratch.ptr,
                            scratch.bytes,
                            st,
                        )
                    })?;
                }
            } else if let Some(b) = &self.bitmap {
                if let Some(f) = b.immutable_routes {
                    let call = if self.strategy == SegmentStrategy::Warp {
                        f.grouped
                    } else {
                        f.normal
                    };
                    crate::generic_native::checked!(mgbfs_bitmap_route_v2, unsafe {
                        call(
                            p.state_bytes,
                            b.domain,
                            p.elements,
                            self.base.generators,
                            parent.cast(),
                            count,
                            stride,
                            self.base.perms.ptr.cast(),
                            p.world,
                            self.rank,
                            p.shards,
                            p.queue_capacity,
                            0,
                            self.map.ptr.cast(),
                            send.records.ptr.cast(),
                            send.counts.ptr.cast(),
                            errors.at(0),
                            st,
                            b.owner_page,
                            b.owner_boundary,
                        )
                    })?;
                } else {
                    if self.strategy == SegmentStrategy::Warp {
                        crate::generic_native::checked!(mgbfs_bitmap_route_grouped, unsafe {
                            mgbfs_bitmap_route_grouped(
                                p.state_bytes,
                                b.domain,
                                p.elements,
                                self.base.generators,
                                parent.cast(),
                                count,
                                stride,
                                self.base.perms.ptr.cast(),
                                p.world,
                                self.rank,
                                p.shards,
                                p.queue_capacity,
                                0,
                                self.map.ptr.cast(),
                                send.records.ptr.cast(),
                                send.counts.ptr.cast(),
                                errors.at(0),
                                st,
                            )
                        })?;
                    } else {
                        crate::generic_native::checked!(mgbfs_bitmap_route, unsafe {
                            mgbfs_bitmap_route(
                                p.state_bytes,
                                b.domain,
                                p.elements,
                                self.base.generators,
                                parent.cast(),
                                count,
                                stride,
                                self.base.perms.ptr.cast(),
                                p.world,
                                self.rank,
                                p.shards,
                                p.queue_capacity,
                                0,
                                self.map.ptr.cast(),
                                send.records.ptr.cast(),
                                send.counts.ptr.cast(),
                                errors.at(0),
                                st,
                            )
                        })?;
                    }
                }
            } else {
                if self.strategy == SegmentStrategy::Warp {
                    crate::generic_native::checked!(
                        mgbfs_segmented_route_storage_grouped,
                        unsafe {
                            mgbfs_segmented_route_storage_grouped(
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
                                0,
                                self.map.ptr.cast(),
                                self.cuts.as_ref().map_or(ptr::null(), |v| v.ptr.cast()),
                                send.records.ptr.cast(),
                                send.counts.ptr.cast(),
                                errors.at(0),
                                st,
                            )
                        }
                    )?;
                } else {
                    crate::generic_native::checked!(mgbfs_segmented_route_storage, unsafe {
                        mgbfs_segmented_route_storage(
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
                            0,
                            self.map.ptr.cast(),
                            self.cuts.as_ref().map_or(ptr::null(), |v| v.ptr.cast()),
                            send.records.ptr.cast(),
                            send.counts.ptr.cast(),
                            errors.at(0),
                            st,
                        )
                    })?;
                }
            }
            if self.pack4.is_none()
                && !p.packed_candidates()
                && self.strategy != SegmentStrategy::Batch
            {
                let queues = p
                    .world
                    .checked_mul(p.shards)
                    .ok_or("SEGMENTED_QUEUE_EXTENT")?;
                crate::generic_native::checked!(
                    mgbfs_generic_regenerate_all_routes_count_storage_wide_stride,
                    unsafe {
                        mgbfs_generic_regenerate_all_routes_count_storage_wide_stride(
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
                            self.rank,
                            0,
                            send.records.ptr.cast(),
                            send.counts.ptr.cast(),
                            p.queue_capacity,
                            queues,
                            send.states.ptr,
                            errors.at(4),
                            st,
                        )
                    }
                )?;
            }
        }
        let queues = p
            .world
            .checked_mul(p.shards)
            .ok_or("SEGMENTED_QUEUE_EXTENT")?;
        crate::generic_native::checked!(mgbfs_generic_max_queue_count, unsafe {
            mgbfs_generic_max_queue_count(send.counts.ptr.cast(), queues, errors.at(8), st)
        })?;
        Ok(())
    }
    pub(super) fn finish_route(&self, slot: usize) -> Result<[u32; 3]> {
        let st = self.route_stream.ptr;
        let mut errors = [0u32; 3];
        crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
            cudaMemcpyAsync(
                errors.as_mut_ptr().cast(),
                self.route_errors[slot].ptr,
                12,
                2,
                st,
            )
        })?;
        crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
            cudaStreamSynchronize(st)
        })?;
        Ok(errors)
    }
}
