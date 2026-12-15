//! Read-only state decoding and retention of terminals before frontier bank reuse.
use super::*;

impl SegmentedDistributedBfs {
    pub(super) fn snapshot_previous_before_reuse(&mut self) -> Result<()> {
        if self.terminal_samples == TerminalSamples::Omitted {
            return Ok(());
        }
        if self
            .bitmap
            .as_ref()
            .is_some_and(|bitmap| bitmap.dense.is_some())
        {
            self.dense_previous_snapshot = if self.previous_global < 1000 {
                Some(self.sample_ranges(&self.previous, 1000)?)
            } else {
                None
            };
            return Ok(());
        }
        if self.previous_snapshot.is_none() || self.previous_global >= 1000 {
            self.previous_snapshot_valid = false;
            return Ok(());
        }
        let snapshot = self.previous_snapshot.as_ref().unwrap();
        let st = self.base.stream.ptr;
        let width = self.plan.elements as usize;
        let bytes = self.plan.state_bytes as usize;
        let mut offset = 0usize;
        if self.pack4.is_some() {
            for r in &self.previous {
                let seg = &self.segments[r.shard][r.segment];
                let n = usize::try_from(r.end - r.begin).map_err(|_| "BITMAP_SNAPSHOT_SIZE")?;
                if offset.checked_add(n).map_or(true, |x| x > 1000) {
                    return Err("BITMAP_SNAPSHOT_OVERFLOW".into());
                }
                let row = u64::from(r.bank)
                    .checked_mul(seg.desc.capacity)
                    .and_then(|v| v.checked_add(r.begin))
                    .ok_or("BITMAP_SNAPSHOT_SIZE")?;
                let src_off = usize::try_from(row.checked_mul(8).ok_or("BITMAP_SNAPSHOT_SIZE")?)
                    .map_err(|_| "BITMAP_SNAPSHOT_SIZE")?;
                let src = unsafe { seg.desc.states.cast::<u8>().add(src_off) };
                let dst = unsafe { snapshot.ptr.cast::<u8>().add(offset * 8) };
                crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                    cudaMemcpyAsync(dst.cast(), src.cast(), n * 8, 3, st)
                })?;
                offset += n;
            }
            crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                cudaStreamSynchronize(st)
            })?;
            self.previous_snapshot_rows = offset;
            self.previous_snapshot_valid = true;
            return Ok(());
        }
        for r in &self.previous {
            let seg = &self.segments[r.shard][r.segment];
            let n = usize::try_from(r.end - r.begin).map_err(|_| "BITMAP_SNAPSHOT_SIZE")?;
            if offset.checked_add(n).map_or(true, |x| x > 1000) {
                return Err("BITMAP_SNAPSHOT_OVERFLOW".into());
            }
            let stride = seg.desc.capacity as usize * seg.desc.banks as usize;
            let start = r.bank as usize * seg.desc.capacity as usize + r.begin as usize;
            for e in 0..width {
                let src = unsafe {
                    seg.desc
                        .states
                        .cast::<u8>()
                        .add((e * stride + start) * bytes)
                };
                let dst = unsafe { snapshot.ptr.cast::<u8>().add((e * 1000 + offset) * bytes) };
                crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                    cudaMemcpyAsync(dst.cast(), src.cast(), n * bytes, 3, st)
                })?;
            }
            offset += n;
        }
        crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
            cudaStreamSynchronize(st)
        })?;
        self.previous_snapshot_rows = offset;
        self.previous_snapshot_valid = true;
        Ok(())
    }
    fn sample_previous_snapshot(&self) -> Result<Vec<Vec<i64>>> {
        let snap = self
            .previous_snapshot
            .as_ref()
            .ok_or("BITMAP_SNAPSHOT_MISSING")?;
        let n = self.previous_snapshot_rows;
        let width = self.plan.elements as usize;
        let bytes = self.plan.state_bytes as usize;
        if let Some(codec) = &self.affine_packed {
            return codec.decode(snap.ptr.cast(), 1000, 0, n as u32, self.base.stream.ptr);
        }
        if let Some(packed) = self.pack4 {
            let mut words = vec![0u64; n];
            crate::generic_native::checked!(cudaMemcpy, unsafe {
                cudaMemcpy(words.as_mut_ptr().cast(), snap.ptr, n * 8, 2)
            })?;
            return words
                .into_iter()
                .map(|v| decode_pack4(packed.dictionary, v))
                .collect();
        }
        let mut rows = vec![vec![0i64; width]; n];
        for e in 0..width {
            let from = unsafe { snap.ptr.cast::<u8>().add(e * 1000 * bytes) };
            if bytes == 1 {
                let mut v = vec![0u8; n];
                crate::generic_native::checked!(cudaMemcpy, unsafe {
                    cudaMemcpy(v.as_mut_ptr().cast(), from.cast(), n, 2)
                })?;
                for i in 0..n {
                    rows[i][e] = i64::from(v[i]);
                }
            } else {
                let mut v = vec![0i64; n];
                crate::generic_native::checked!(cudaMemcpy, unsafe {
                    cudaMemcpy(v.as_mut_ptr().cast(), from.cast(), n * 8, 2)
                })?;
                for i in 0..n {
                    rows[i][e] = v[i];
                }
            }
        }
        Ok(rows)
    }
    fn sample_ranges(&self, ranges: &[Range], limit: u32) -> Result<Vec<Vec<i64>>> {
        if let Some(codec) = &self.affine_packed {
            let mut rows = Vec::new();
            for range in ranges {
                let count =
                    (range.end - range.begin).min(u64::from(limit) - rows.len() as u64) as u32;
                if count == 0 {
                    break;
                }
                let segment = &self.segments[range.shard][range.segment];
                let stride = segment
                    .desc
                    .capacity
                    .checked_mul(u64::from(segment.desc.banks))
                    .ok_or("AFFINE_PACKED_OUTPUT_RANGE")?;
                let begin = segment
                    .desc
                    .capacity
                    .checked_mul(u64::from(range.bank))
                    .and_then(|v| v.checked_add(range.begin))
                    .ok_or("AFFINE_PACKED_OUTPUT_RANGE")?;
                rows.extend(codec.decode(
                    segment.desc.states.cast(),
                    stride,
                    begin,
                    count,
                    self.base.stream.ptr,
                )?);
            }
            return Ok(rows);
        }
        if let Some(bitmap) = &self.bitmap {
            if let Some(dense) = &bitmap.dense {
                return dense.sample(
                    bitmap,
                    self.plan.world,
                    ranges,
                    limit,
                    self.base.device,
                    self.base.stream.ptr,
                );
            }
        }
        let width = self.plan.elements as usize;
        let bytes = self.plan.state_bytes as usize;
        let mut result = Vec::new();
        if let Some(packed) = self.pack4 {
            for r in ranges {
                let seg = &self.segments[r.shard][r.segment];
                let available =
                    usize::try_from(r.end - r.begin).map_err(|_| "BITMAP_PACK4_SAMPLE_RANGE")?;
                let n = available.min(limit as usize - result.len());
                if n == 0 {
                    break;
                }
                let row = u64::from(r.bank)
                    .checked_mul(seg.desc.capacity)
                    .and_then(|v| v.checked_add(r.begin))
                    .ok_or("BITMAP_PACK4_SAMPLE_RANGE")?;
                let offset =
                    usize::try_from(row.checked_mul(8).ok_or("BITMAP_PACK4_SAMPLE_RANGE")?)
                        .map_err(|_| "BITMAP_PACK4_SAMPLE_RANGE")?;
                let from = unsafe { seg.desc.states.cast::<u8>().add(offset) };
                let mut words = vec![0u64; n];
                crate::generic_native::checked!(cudaMemcpy, unsafe {
                    cudaMemcpy(words.as_mut_ptr().cast(), from.cast(), n * 8, 2)
                })?;
                for word in words {
                    result.push(decode_pack4(packed.dictionary, word)?)
                }
            }
            return Ok(result);
        }
        for r in ranges {
            let seg = &self.segments[r.shard][r.segment];
            let available = (r.end - r.begin) as usize;
            let n = available.min(limit as usize - result.len());
            if n == 0 {
                break;
            }
            let stride = seg.desc.capacity as usize * seg.desc.banks as usize;
            let start = r.bank as usize * seg.desc.capacity as usize + r.begin as usize;
            let mut rows = vec![vec![0i64; width]; n];
            for e in 0..width {
                let offset = (e * stride + start) * bytes;
                let from = unsafe { seg.desc.states.cast::<u8>().add(offset) };
                if bytes == 1 {
                    let mut values = vec![0u8; n];
                    crate::generic_native::checked!(cudaMemcpy, unsafe {
                        cudaMemcpy(values.as_mut_ptr().cast(), from.cast(), n, 2)
                    })?;
                    for i in 0..n {
                        rows[i][e] = i64::from(values[i]);
                    }
                } else {
                    let mut values = vec![0i64; n];
                    crate::generic_native::checked!(cudaMemcpy, unsafe {
                        cudaMemcpy(values.as_mut_ptr().cast(), from.cast(), n * 8, 2)
                    })?;
                    for i in 0..n {
                        rows[i][e] = values[i];
                    }
                }
            }
            result.extend(rows);
        }
        Ok(result)
    }
    pub fn sample_global(&self, limit: u32) -> Result<Vec<Vec<i64>>> {
        self.terminal_samples.require_signed_vectors()?;
        let preceding = self.counts[..self.rank as usize].iter().sum::<u64>();
        let quota = u64::from(limit)
            .saturating_sub(preceding)
            .min(self.counts[self.rank as usize]) as u32;
        self.sample_ranges(&self.current, quota)
    }

    pub(crate) fn archive_decode_stats(&self) -> [u64; 3] {
        self.affine_packed
            .as_ref()
            .map_or([0; 3], |codec| codec.decode_stats())
    }

    pub(crate) fn visit_archive_states(
        &self,
        emit: &mut dyn FnMut(&[Vec<i64>]) -> Result<()>,
    ) -> Result<()> {
        if let Some(bitmap) = &self.bitmap {
            if let Some(dense) = &bitmap.dense {
                if let Some(range) = self.current.first() {
                    return dense.visit_archive_states(
                        bitmap,
                        self.plan.world,
                        *range,
                        self.base.stream.ptr,
                        emit,
                    );
                }
                return Ok(());
            }
        }
        let chunk_rows = (crate::state_archive::CHUNK_BYTES
            / (self.plan.source_elements() as usize * size_of::<i64>()))
        .max(1) as u32;
        for range in &self.current {
            let mut cursor = *range;
            while cursor.begin < cursor.end {
                let count = (cursor.end - cursor.begin).min(u64::from(chunk_rows)) as u32;
                let states = self.sample_ranges(std::slice::from_ref(&cursor), count)?;
                emit(&states)?;
                cursor.begin += u64::from(count);
            }
        }
        Ok(())
    }

    pub(crate) fn archive_local_count(&self) -> u64 {
        self.counts[self.rank as usize]
    }

    pub fn previous_small_sample(&self, previous: u64) -> Result<Vec<Vec<i64>>> {
        self.terminal_samples.require_signed_vectors()?;
        if previous >= 1000 {
            Ok(vec![])
        } else if let Some(snapshot) = &self.dense_previous_snapshot {
            Ok(snapshot.clone())
        } else if self.previous_snapshot_valid {
            self.sample_previous_snapshot()
        } else {
            self.sample_ranges(&self.previous, previous as u32)
        }
    }

    // Call only at a committed boundary, before advance can reuse a rolling bank.
    // The caller has already bounded the global serialized size of both layers.
    pub(crate) fn terminal_layer_samples(&self) -> Result<(Vec<Vec<i64>>, Vec<Vec<i64>>)> {
        self.terminal_samples.require_signed_vectors()?;
        let count_error = || "PROFILE_TERMINAL_EVIDENCE_COUNT".to_owned();
        let sample = |ranges: &[Range], committed_count: Option<u64>| -> Result<_> {
            let count = ranges
                .iter()
                .try_fold(0u64, |rows, range| {
                    rows.checked_add(range.end.checked_sub(range.begin)?)
                })
                .ok_or_else(count_error)?;
            if committed_count.is_some_and(|expected| count != expected) {
                return Err(count_error());
            }
            let states =
                self.sample_ranges(ranges, u32::try_from(count).map_err(|_| count_error())?)?;
            if states.len() as u64 != count {
                return Err(count_error());
            }
            Ok(states)
        };
        Ok((
            sample(&self.current, Some(self.counts[self.rank as usize]))?,
            sample(&self.previous, None)?,
        ))
    }
}
