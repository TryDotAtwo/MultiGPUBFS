//! Bounded exact sparse GF(p) steps, independent of the physical rank codec.
use super::{AffineRank, MAX_PROGRAM};

pub(super) const TAG: u64 = u64::MAX - 2;

pub(crate) struct SparseProgram {
    pub(crate) words: Vec<u64>,
    changed_rows: Vec<usize>,
    nonzero_biases: Vec<usize>,
    nonzero_coefficients: Vec<usize>,
    mode: &'static str,
}

impl SparseProgram {
    pub(crate) fn describe(&self, plan: &AffineRank) -> serde_json::Value {
        serde_json::json!({"schema":1,"mode":self.mode,"prime":plan.prime,
            "rank_digits":plan.basis.len(),"original_generators":plan.move_linear.len(),
            "program_words":self.words.len(),"program_bytes":self.words.len()*8,
            "changed_rows":self.changed_rows,"nonzero_biases":self.nonzero_biases,
            "nonzero_coefficients":self.nonzero_coefficients,"mixed_rank_action":true,
            "labels":"original-order-including-zero-and-duplicates",
            "source_semantics":"all-rows-read-original-rank",
            "measured_speed_status":"UNVERIFIED"})
    }
}

impl AffineRank {
    pub(crate) fn sparse_requested() -> Result<bool, &'static str> {
        match std::env::var("MGBFS_DENSE_AFFINE_SPARSE").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("0") => Ok(false),
            Ok("1") => Ok(true),
            _ => Err("BITMAP_AFFINE_SPARSE_OPTION"),
        }
    }

    pub(crate) fn sparse_program(&self) -> Result<SparseProgram, &'static str> {
        if matches!(
            self.physical,
            super::Physical::Residue | super::Physical::ResidueSpan | super::Physical::Quadratic(_)
        ) {
            return Err("BITMAP_MATRIX_RESIDUE_REQUIRES_DIRECT_PUSH");
        }
        let p = self.prime;
        let r = self.basis.len();
        let g = self.move_linear.len();
        if !(2..(1 << 31)).contains(&p) || r > 63 || g == 0 || g != self.move_deltas.len() {
            return Err("BITMAP_AFFINE_SPARSE_PROGRAM_SHAPE");
        }
        let mut size = 1u64;
        for _ in 0..r {
            size = size
                .checked_mul(u64::from(p))
                .ok_or("BITMAP_AFFINE_DOMAIN_OVERFLOW")?;
        }
        if size != self.size() {
            return Err("BITMAP_AFFINE_SPARSE_PROGRAM_SHAPE");
        }
        let mut moves = Vec::new();
        let mut changed_rows = Vec::new();
        let mut nonzero_biases = Vec::new();
        let mut nonzero_coefficients = Vec::new();
        let mut words = 5usize
            .checked_add(g)
            .ok_or("BITMAP_AFFINE_SPARSE_PROGRAM_LIMIT")?;
        for (map, delta) in self.move_linear.iter().zip(&self.move_deltas) {
            if map.len() != r || delta.len() != r || delta.iter().any(|&v| v >= p) {
                return Err("BITMAP_AFFINE_SPARSE_PROGRAM_SHAPE");
            }
            let biases: Vec<_> = delta
                .iter()
                .enumerate()
                .filter_map(|(i, &v)| (v != 0).then_some((i, v)))
                .collect();
            let mut rows = Vec::new();
            let mut coefficients = 0usize;
            for (i, row) in map.iter().enumerate() {
                if row.len() != r || row.iter().any(|&v| v >= p) {
                    return Err("BITMAP_AFFINE_SPARSE_PROGRAM_SHAPE");
                }
                let entries: Vec<_> = row
                    .iter()
                    .enumerate()
                    .filter_map(|(j, &v)| {
                        let value = (v + p - u32::from(i == j)) % p;
                        (value != 0).then_some((j, value))
                    })
                    .collect();
                coefficients = coefficients
                    .checked_add(entries.len())
                    .ok_or("BITMAP_AFFINE_SPARSE_PROGRAM_LIMIT")?;
                if !entries.is_empty() {
                    rows.push((i, entries));
                }
            }
            words = biases
                .len()
                .checked_add(rows.len())
                .and_then(|n| n.checked_add(coefficients))
                .and_then(|n| n.checked_mul(2))
                .and_then(|n| n.checked_add(2))
                .and_then(|n| words.checked_add(n))
                .ok_or("BITMAP_AFFINE_SPARSE_PROGRAM_LIMIT")?;
            changed_rows.push(rows.len());
            nonzero_biases.push(biases.len());
            nonzero_coefficients.push(coefficients);
            moves.push((biases, rows));
        }
        // A flag certifies the compiler, not a particular executed encoding.
        // Preserve the smaller historical tagged program, including exact ties.
        if let Some(full) = self.transition_program() {
            if full.len() <= words {
                return Ok(SparseProgram {
                    words: full,
                    changed_rows,
                    nonzero_biases,
                    nonzero_coefficients,
                    mode: "tagged-affine-v1",
                });
            }
        }
        if words > MAX_PROGRAM {
            return Err("BITMAP_AFFINE_SPARSE_PROGRAM_LIMIT");
        }
        // [tag,p,r,G,offsets[G+1]], each absolute action span is
        // [nbias,(digit,c)*nbias,nrows,(dst,nnz,(src,(M-I)[dst,src])*nnz)*nrows].
        let mut program = vec![TAG, u64::from(p), r as u64, g as u64];
        program.resize(5 + g, 0);
        for (label, (biases, rows)) in moves.into_iter().enumerate() {
            program[4 + label] = program.len() as u64;
            program.push(biases.len() as u64);
            for (digit, bias) in biases {
                program.extend([digit as u64, u64::from(bias)]);
            }
            program.push(rows.len() as u64);
            for (dst, entries) in rows {
                program.extend([dst as u64, entries.len() as u64]);
                for (src, coefficient) in entries {
                    program.extend([src as u64, u64::from(coefficient)]);
                }
            }
        }
        program[4 + g] = program.len() as u64;
        debug_assert_eq!(program.len(), words);
        Ok(SparseProgram {
            words: program,
            changed_rows,
            nonzero_biases,
            nonzero_coefficients,
            mode: "prime-delta-rows-v1",
        })
    }
}

#[cfg(test)]
pub(super) fn step(program: &SparseProgram, label: usize, source: u64) -> u64 {
    let words = &program.words;
    if words[0] == super::PROGRAM_TAG {
        return super::tests::step(words, label, source);
    }
    assert_eq!(words[0], TAG);
    let p = words[1];
    let r = words[2] as usize;
    assert!(label < words[3] as usize);
    assert!(source < p.checked_pow(r as u32).unwrap());
    let digits: Vec<_> = (0..r).map(|i| source / p.pow(i as u32) % p).collect();
    let mut child = digits.clone();
    let mut at = words[4 + label] as usize;
    let end = words[5 + label] as usize;
    let biases = words[at] as usize;
    at += 1;
    for pair in words[at..at + 2 * biases].chunks_exact(2) {
        child[pair[0] as usize] = (child[pair[0] as usize] + pair[1]) % p;
    }
    at += 2 * biases;
    let rows = words[at];
    at += 1;
    for _ in 0..rows {
        let dst = words[at] as usize;
        let count = words[at + 1] as usize;
        at += 2;
        for pair in words[at..at + 2 * count].chunks_exact(2) {
            // u128 is an independent wide arithmetic oracle for the GPU u64
            // multiply/add/reduce at every term (p < 2^31).
            child[dst] = ((u128::from(child[dst])
                + u128::from(digits[pair[0] as usize]) * u128::from(pair[1]))
                % u128::from(p)) as u64;
        }
        at += 2 * count;
    }
    assert_eq!(at, end);
    child.iter().rev().fold(0, |rank, &digit| rank * p + digit)
}
