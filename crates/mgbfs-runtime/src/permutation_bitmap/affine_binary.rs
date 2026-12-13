//! Exact GF(2) generator lowering, independent of the physical coordinate codec.
use super::{AffineRank, MAX_PROGRAM};

pub(super) const TAG: u64 = u64::MAX - 1;

pub(crate) struct BinaryProgram {
    pub(crate) words: Vec<u64>,
    pub(crate) mixed: bool,
    changed_rows: Vec<usize>,
    mode: &'static str,
}
impl BinaryProgram {
    pub(crate) fn describe(&self, plan: &AffineRank) -> serde_json::Value {
        serde_json::json!({"schema":1,"mode":self.mode,"prime":2,
            "rank_bits":plan.basis.len(),"original_generators":plan.move_linear.len(),
            "program_words":self.words.len(),"program_bytes":self.words.len()*8,
            "changed_rows":self.changed_rows,"mixed_rank_action":self.mixed,
            "labels":"original-order-including-zero-and-duplicates",
            "source_semantics":"all-rows-read-original-rank",
            "measured_speed_status":"UNVERIFIED"})
    }
}

impl AffineRank {
    pub(crate) fn binary_requested() -> Result<bool, &'static str> {
        match std::env::var("MGBFS_DENSE_AFFINE_BINARY").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("0") => Ok(false),
            Ok("1") => Ok(true),
            _ => Err("BITMAP_AFFINE_BINARY_OPTION"),
        }
    }
    pub(crate) fn binary_program(&self) -> Result<BinaryProgram, &'static str> {
        if self.prime != 2 {
            return Err("BITMAP_AFFINE_BINARY_REQUIRES_PRIME_TWO");
        }
        let r = self.basis.len();
        if r > 63 || self.move_linear.len() != self.move_deltas.len() {
            return Err("BITMAP_AFFINE_BINARY_PROGRAM_SHAPE");
        }
        let mut moves = Vec::new();
        let mut changed_rows = Vec::new();
        for (map, delta) in self.move_linear.iter().zip(&self.move_deltas) {
            if map.len() != r || delta.len() != r || delta.iter().any(|&v| v > 1) {
                return Err("BITMAP_AFFINE_BINARY_PROGRAM_SHAPE");
            }
            let bias = delta
                .iter()
                .enumerate()
                .fold(0, |v, (i, &b)| v | (u64::from(b) << i));
            let mut rows = Vec::new();
            for (i, row) in map.iter().enumerate() {
                if row.len() != r || row.iter().any(|&v| v > 1) {
                    return Err("BITMAP_AFFINE_BINARY_PROGRAM_SHAPE");
                }
                let mask = row
                    .iter()
                    .enumerate()
                    .fold(1u64 << i, |v, (j, &b)| v ^ (u64::from(b) << j));
                if mask != 0 {
                    rows.push((i, mask));
                }
            }
            changed_rows.push(rows.len());
            moves.push((bias, rows));
        }
        if moves.is_empty() {
            return Err("BITMAP_AFFINE_BINARY_PROGRAM_SHAPE");
        }
        if changed_rows.iter().all(|&n| n == 0) {
            let words: Vec<_> = moves.iter().map(|(bias, _)| *bias).collect();
            if words.len() > MAX_PROGRAM {
                return Err("BITMAP_AFFINE_BINARY_PROGRAM_LIMIT");
            }
            return Ok(BinaryProgram {
                words,
                mixed: false,
                changed_rows,
                mode: "xor-masks-v1",
            });
        }
        let g = moves.len();
        // [tag,r,G,offsets[G+1]], each absolute span is [bias,n,(dst,mask)*n].
        let count = moves.iter().try_fold(
            4usize
                .checked_add(g)
                .ok_or("BITMAP_AFFINE_BINARY_PROGRAM_LIMIT")?,
            |sum, (_, rows)| {
                rows.len()
                    .checked_mul(2)
                    .and_then(|n| n.checked_add(2))
                    .and_then(|n| sum.checked_add(n))
                    .ok_or("BITMAP_AFFINE_BINARY_PROGRAM_LIMIT")
            },
        )?;
        // Dense maps may be cheaper as the historical exact program. Do not
        // claim sparse execution merely because the option was requested.
        if let Some(full) = self.transition_program() {
            if full.len() <= count {
                return Ok(BinaryProgram {
                    words: full,
                    mixed: true,
                    changed_rows,
                    mode: "tagged-affine-v1",
                });
            }
        }
        if count > MAX_PROGRAM {
            return Err("BITMAP_AFFINE_BINARY_PROGRAM_LIMIT");
        }
        let mut words = vec![TAG, r as u64, g as u64];
        words.resize(4 + g, 0);
        for (move_id, (bias, rows)) in moves.into_iter().enumerate() {
            words[3 + move_id] = words.len() as u64;
            words.extend([bias, rows.len() as u64]);
            for (dst, mask) in rows {
                words.extend([dst as u64, mask]);
            }
        }
        words[3 + g] = words.len() as u64;
        debug_assert_eq!(words.len(), count);
        Ok(BinaryProgram {
            words,
            mixed: true,
            changed_rows,
            mode: "binary-delta-rows-v1",
        })
    }
}
