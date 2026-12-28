//! Restore a committed hash layer through the normal compact owner ABI.
use super::*;

impl SegmentedDistributedBfs {
    // External workers may replace the planner's cuts after exchanging
    // actual device capacities. Compare the map installed by the arena.
    pub(crate) fn checkpoint_cuts_match(&self, requested: Option<&[u64]>, prior: &[u64]) -> bool {
        requested.is_some() && self.admitted_owner_cuts.as_deref().or(requested) == Some(prior)
    }

    pub(crate) fn supports_hash_restore(&self) -> bool {
        self.strategy == SegmentStrategy::Batch
            && self.layout.banks == 1
            && self.bitmap.is_none()
            && self.affine_packed.is_none()
            && self.nearest.is_none()
            && self.window.is_none()
            && self.ownership.is_none()
            && self.cold_history.is_none()
            && self.packet.is_some()
            && !self.plan.parent_transport
            && self.plan.elements > 0
            && matches!(self.plan.state_bytes, 1 | 8)
            && self.send[0].records.bytes >= size_of::<GenericRouteRecord>()
    }

    // The producer bank is idle until the next real expansion. Use it as
    // bounded staging; each shard consumes a separate column-major span.
    fn ingest_checkpoint_rows(&mut self, rows: &mut [(usize, u64, Vec<i64>)]) -> Result<u32> {
        rows.sort_unstable_by_key(|row| row.0);
        let p = &self.plan;
        let n = p.elements as usize;
        let mut records = Vec::with_capacity(rows.len());
        let mut states = Vec::with_capacity(rows.len() * p.queue_payload_bytes());
        let mut spans = Vec::new();
        let queue = &self.send[0];
        let mut head = 0;
        while head < rows.len() {
            let shard = rows[head].0;
            let count = rows[head..].partition_point(|row| row.0 == shard);
            let group = &rows[head..head + count];
            for (_, hash, state) in group {
                let mut record = GenericRouteRecord {
                    hash: *hash,
                    source: self.rank,
                    shard: shard as u32,
                    ..Default::default()
                };
                if p.packed_candidates() {
                    // packed_route_record.cuh: identity followed by 24 bytes.
                    let mut bytes = [0u8; 24];
                    for (dst, &src) in bytes.iter_mut().zip(state) {
                        *dst = src as u8;
                    }
                    record.parent = u64::from_le_bytes(bytes[..8].try_into().unwrap());
                    record.source = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
                    record.generator = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
                    record.shard = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
                    record.reserved = u32::from_le_bytes(bytes[20..].try_into().unwrap());
                }
                records.push(record);
            }
            if !p.packed_candidates() {
                for col in 0..n {
                    for (_, _, state) in group {
                        if p.state_bytes == 1 {
                            states.push(state[col] as u8);
                        } else {
                            states.extend_from_slice(&state[col].to_ne_bytes());
                        }
                    }
                }
            }
            spans.push(PacketOwnerShard {
                shard,
                queue: queue.slice(spans.len(), head, p),
                rows: count as u32,
                byte_wire: false,
            });
            head += count;
        }
        queue.records.upload(&records)?;
        if !states.is_empty() {
            queue.states.upload(&states)?;
        }
        queue
            .counts
            .upload(&spans.iter().map(|s| s.rows).collect::<Vec<_>>())?;
        let config = self.packet.as_ref().ok_or("CHECKPOINT_PACKET")?.config;
        let status = self.accept_input(
            OwnerInputs::Compact {
                shards: &spans,
                config,
            },
            0,
            None,
        );
        // A resource stop can leave earlier owner lanes reading the tile.
        self.quiesce()?;
        status
    }

    fn read_checkpoint_rows(
        &mut self,
        rows: &mut dyn FnMut(&mut dyn FnMut(&[i64]) -> Result<()>) -> Result<()>,
        expected_local: u64,
    ) -> Result<u32> {
        let cuts = if let Some(buffer) = &self.cuts {
            let mut cuts = vec![0u64; self.plan.world as usize + 1];
            if buffer.bytes != cuts.len() * 8 {
                return Err("CHECKPOINT_OWNER_CUTS".into());
            }
            crate::generic_native::checked!(cudaMemcpy, unsafe {
                cudaMemcpy(cuts.as_mut_ptr().cast(), buffer.ptr, buffer.bytes, 2)
            })?;
            if cuts[0] != 0
                || cuts.last() != Some(&(1u64 << 32))
                || cuts.windows(2).any(|w| w[0] > w[1])
            {
                return Err("CHECKPOINT_OWNER_CUTS".into());
            }
            Some(cuts)
        } else {
            None
        };
        let ownership = PathOwnership::new(self.host_owner_map.clone(), cuts);
        let n = self.plan.elements as usize;
        let cap = (self.send[0].records.bytes / size_of::<GenericRouteRecord>())
            .min(self.plan.queue_capacity as usize)
            .min(65536)
            .min((1048576 / n).max(1));
        if cap == 0 {
            return Err("CHECKPOINT_QUEUE_EMPTY".into());
        }
        let mut tile = Vec::with_capacity(cap);
        let mut status = 0;
        let mut remaining = expected_local;
        rows(&mut |state| {
            remaining = remaining.checked_sub(1).ok_or("CHECKPOINT_ROW_COUNT")?;
            if status != 0 {
                return Ok(());
            }
            if state.len() != n
                || (self.plan.state_bytes == 1 && state.iter().any(|&x| u8::try_from(x).is_err()))
            {
                return Err("CHECKPOINT_STATE_ENCODING".into());
            }
            let hash = nearest::state_hash(state, self.seed, self.bits);
            if ownership.rank_for(hash) != self.rank {
                return Err("CHECKPOINT_OWNER_MISMATCH".into());
            }
            let shard = ((u64::from(hash as u32) * u64::from(self.plan.shards)) >> 32) as usize;
            tile.push((shard, hash, state.to_vec()));
            if tile.len() == cap {
                status = self.ingest_checkpoint_rows(&mut tile)?;
                tile.clear();
            }
            Ok(())
        })?;
        if remaining != 0 {
            return Err("CHECKPOINT_ROW_COUNT".into());
        }
        if !tile.is_empty() {
            status = self.ingest_checkpoint_rows(&mut tile)?;
        }
        Ok(status)
    }

    pub(crate) fn restore_hash_layer(
        &mut self,
        rows: &mut dyn FnMut(&mut dyn FnMut(&[i64]) -> Result<()>) -> Result<()>,
        expected_local: u64,
        expected_global: u64,
    ) -> Result<DistributedAdvance> {
        self.connect_packet_control()?;
        let before = self
            .segments
            .iter()
            .map(|bucket| bucket.iter().map(|seg| seg.banks[0]).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let restored: Result<u32> = (|| {
            if !self.supports_hash_restore() {
                return Err("CHECKPOINT_HASH_LAYOUT".into());
            }
            if self.capacity_limit.is_some() {
                let initial = self.bank_totals[0];
                crate::generic_native::checked!(cudaMemcpy, unsafe {
                    cudaMemcpy(
                        self.control.at::<c_void>(24),
                        (&initial as *const u64).cast(),
                        8,
                        1,
                    )
                })?;
            }
            self.read_checkpoint_rows(rows, expected_local)
        })();
        match self.vote(match &restored {
            Ok(0) => 0,
            Ok(10) => 1,
            _ => 2,
        })? {
            0 => {}
            1 => return Ok(DistributedAdvance::Resource { fatal: 10 }),
            _ => {
                restored?;
                return Err("CHECKPOINT_IMPORT_FAILED".into());
            }
        }
        let mut stop = 0;
        let Some(layer) =
            self.prepare_layer_commit(0, &before, &|| 0, &mut stop, 0, 0, Default::default())?
        else {
            return Ok(DistributedAdvance::Resource { fatal: 10 });
        };
        if self.vote(u32::from(
            layer.local != expected_local || layer.global != expected_global,
        ))? != 0
        {
            return Err("CHECKPOINT_HASH_CARDINALITY".into());
        }
        let previous = std::mem::take(&mut self.current);
        let result = self.publish_layer(layer)?;
        self.previous = previous;
        Ok(result)
    }
}
