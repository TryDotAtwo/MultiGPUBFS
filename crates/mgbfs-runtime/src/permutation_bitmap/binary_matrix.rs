//! Exact affine coordinates for a binary matrix orbit.
use mgbfs_core::graph_definition::{GraphAction, GraphDefinitionV2};
use std::collections::BTreeSet;

const MAX_WORDS: usize = 4;
type Bits = [u64; MAX_WORDS];

pub(crate) struct BinaryMatrixRank {
    words: usize,
    origin: Bits,
    basis: Vec<Bits>,
    pub(crate) program: Vec<u64>,
}

impl BinaryMatrixRank {
    pub(crate) const DEVICE_CODEC: u32 = 0x20000000;
    pub(crate) const WIDE_DEVICE_CODEC: u32 = 0x10000000;

    pub(crate) fn compile(graph: &GraphDefinitionV2) -> Option<Self> {
        let (origin, basis, deltas) = Self::certify(graph)?;
        let mut program: Vec<_> = deltas
            .into_iter()
            .filter(|&delta| delta != [0; MAX_WORDS])
            .map(|delta| encode(&basis, delta))
            .collect();
        program.sort_unstable();
        program.dedup();
        if program.is_empty() {
            program.push(0);
        }
        Some(Self {
            words: (graph.start.len() + 63) / 64,
            origin,
            basis,
            program,
        })
    }

    pub(crate) fn traversal_shifts(graph: &GraphDefinitionV2) -> Option<Vec<u64>> {
        Self::certify(graph).map(|(_, basis, shifts)| {
            shifts
                .into_iter()
                .map(|shift| encode(&basis, shift))
                .collect()
        })
    }

    fn certify(graph: &GraphDefinitionV2) -> Option<(Bits, Vec<Bits>, Vec<Bits>)> {
        let GraphAction::Matrix {
            rows,
            cols,
            generators,
        } = &graph.action
        else {
            return None;
        };
        let (rows, cols) = (*rows as usize, *cols as usize);
        let width = rows.checked_mul(cols)?;
        if !(1..=64 * MAX_WORDS).contains(&width)
            || rows.checked_mul(width)?.checked_mul(generators.len())? > 1 << 18
            || graph.start.len() != width
            || !graph.start.iter().all(|&entry| matches!(entry, 0 | 1))
            || generators.is_empty()
        {
            return None;
        }
        let mut origin = [0; MAX_WORDS];
        for (i, &entry) in graph.start.iter().enumerate() {
            if entry != 0 {
                toggle(&mut origin, i);
            }
        }
        let mut constraints = BTreeSet::new();
        let mut deltas = Vec::with_capacity(generators.len());
        let mut pivots = [None; 64 * MAX_WORDS];
        let mut dimensions = 0;
        for generator in generators {
            if generator.modulo != 2 || generator.matrix.len() != rows * rows {
                return None;
            }
            let mut delta = [0; MAX_WORDS];
            // Wrap-i64 arithmetic preserves parity. The residual forms for
            // A-I give the seed shifts and must annihilate their span.
            for (row, coefficients) in generator.matrix.chunks_exact(rows).enumerate() {
                let sources: Vec<_> = coefficients
                    .iter()
                    .enumerate()
                    .filter_map(|(source, &value)| {
                        ((value & 1 != 0) != (source == row)).then_some(source * cols)
                    })
                    .collect();
                if sources.is_empty() {
                    continue;
                }
                for col in 0..cols {
                    let mut form = [0; MAX_WORDS];
                    for &source in &sources {
                        toggle(&mut form, source + col);
                    }
                    if odd_overlap(&form, &origin) {
                        toggle(&mut delta, row * cols + col);
                    }
                    constraints.insert(form);
                }
            }
            deltas.push(delta);
            while let Some(pivot) = highest_bit(&delta) {
                if let Some(basis_row) = &pivots[pivot] {
                    xor(&mut delta, basis_row);
                } else {
                    pivots[pivot] = Some(delta);
                    dimensions += 1;
                    if dimensions == 64 {
                        return None;
                    }
                    break;
                }
            }
        }
        let basis: Vec<_> = pivots.into_iter().rev().flatten().collect();
        if constraints
            .iter()
            .any(|form| basis.iter().any(|row| odd_overlap(form, row)))
        {
            return None;
        }
        Some((origin, basis, deltas))
    }

    pub(crate) fn size(&self) -> u64 {
        1 << self.basis.len()
    }

    pub(crate) fn device_codec(&self) -> u32 {
        if self.words == 1 {
            Self::DEVICE_CODEC
        } else {
            Self::WIDE_DEVICE_CODEC
        }
    }

    pub(crate) fn device_codec_name(tag: u32) -> Option<&'static str> {
        match tag {
            Self::DEVICE_CODEC => Some("binary-matrix-affine-v1"),
            Self::WIDE_DEVICE_CODEC => Some("binary-matrix-wide-affine-v1"),
            _ => None,
        }
    }

    pub(crate) fn device_counts(&self) -> Vec<u32> {
        let dimensions = self.basis.len() as u32;
        if self.words == 1 {
            let origin = self.origin[0];
            let mut counts = vec![origin as u32, (origin >> 32) as u32, dimensions];
            for row in &self.basis {
                counts.extend([row[0] as u32, (row[0] >> 32) as u32]);
            }
            return counts;
        }
        // Wide device header: rank dimension, then origin and basis rows;
        // each row contains ceil(state_width/64) u64s split low/high.
        let mut counts = vec![dimensions];
        for row in std::iter::once(&self.origin).chain(&self.basis) {
            for &word in &row[..self.words] {
                counts.extend([word as u32, (word >> 32) as u32]);
            }
        }
        counts
    }
}

fn toggle(bits: &mut Bits, bit: usize) {
    bits[bit / 64] ^= 1 << (bit % 64);
}

fn odd_overlap(left: &Bits, right: &Bits) -> bool {
    left.iter()
        .zip(right)
        .fold(0, |acc, (a, b)| acc ^ (a & b))
        .count_ones()
        & 1
        != 0
}

fn highest_bit(row: &Bits) -> Option<usize> {
    let word = row.iter().rposition(|&word| word != 0)?;
    Some(word * 64 + 63 - row[word].leading_zeros() as usize)
}

fn xor(target: &mut Bits, row: &Bits) {
    for (word, &basis_word) in target.iter_mut().zip(row) {
        *word ^= basis_word;
    }
}

fn encode(basis: &[Bits], mut delta: Bits) -> u64 {
    let mut code = 0;
    for (i, row) in basis.iter().enumerate() {
        let pivot = highest_bit(row).expect("nonzero basis row");
        if delta[pivot / 64] >> (pivot % 64) & 1 != 0 {
            xor(&mut delta, row);
            code |= 1 << i;
        }
    }
    debug_assert_eq!(delta, [0; MAX_WORDS]);
    code
}

#[cfg(test)]
mod tests {
    use super::*;
    use mgbfs_core::graph_definition::MatrixGeneratorV2;

    #[test]
    fn affine_basis_restores_exact_binary_states_and_rejects_rotating_actions() {
        let mut generators = Vec::new();
        for shift in [0b011, 0b110, 0b101, 0b011, 0] {
            let mut matrix = vec![0; 16];
            for i in 0..4 {
                matrix[i * 4 + i] = 1;
            }
            for row in 0..3 {
                // The last coordinate stays one.
                matrix[row * 4 + 3] = -((shift >> row) & 1);
            }
            generators.push(MatrixGeneratorV2 { matrix, modulo: 2 });
        }
        let mut graph = GraphDefinitionV2 {
            schema: 2,
            name: "binary-affine".into(),
            generator_names: (0..generators.len()).map(|i| i.to_string()).collect(),
            action: GraphAction::Matrix {
                rows: 4,
                cols: 1,
                generators,
            },
            start: vec![1, 0, 0, 1],
            expected_max_unique_states: None,
        };
        let plan = BinaryMatrixRank::compile(&graph).unwrap();
        assert_eq!(plan.size(), 4);
        assert_eq!(plan.program, [1, 2, 3]);
        assert_eq!(plan.device_counts(), [9, 0, 2, 6, 0, 3, 0]);
        assert_eq!(BinaryMatrixRank::DEVICE_CODEC.count_ones(), 1);
        let mut restored: Vec<_> = (0..plan.size())
            .map(|code| {
                plan.basis
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| code & (1 << i) != 0)
                    .fold(plan.origin[0], |state, (_, row)| state ^ row[0])
            })
            .collect();
        restored.sort_unstable();
        assert_eq!(restored, [9, 10, 12, 15]);
        let GraphAction::Matrix { generators, .. } = &mut graph.action else {
            unreachable!()
        };
        // This map fixes the start but changes a reachable basis direction.
        generators[4].matrix.swap(5, 6);
        generators[4].matrix.swap(9, 10);
        assert!(BinaryMatrixRank::compile(&graph).is_none());
    }

    #[test]
    fn wide_affine_rows_cross_the_device_word_boundary() {
        const WIDTH: usize = 65;
        const ANCHOR: usize = 32;
        let mut start = vec![0; WIDTH];
        start[ANCHOR] = 1;
        start[64] = 1;
        let make_move = |positions: &[usize]| {
            let mut matrix = vec![0; WIDTH * WIDTH];
            for i in 0..WIDTH {
                matrix[i * WIDTH + i] = 1;
            }
            for &i in positions {
                matrix[i * WIDTH + ANCHOR] = -1;
            }
            MatrixGeneratorV2 { matrix, modulo: 2 }
        };
        let mut graph = GraphDefinitionV2 {
            schema: 2,
            name: "wide-binary-affine".into(),
            generator_names: (0..5).map(|i| i.to_string()).collect(),
            action: GraphAction::Matrix {
                rows: WIDTH as u32,
                cols: 1,
                generators: [&[0, 64][..], &[63, 64], &[0, 63], &[0, 64], &[]]
                    .into_iter()
                    .map(make_move)
                    .collect(),
            },
            start,
            expected_max_unique_states: None,
        };
        let plan = BinaryMatrixRank::compile(&graph).unwrap();
        assert_eq!(plan.device_codec(), BinaryMatrixRank::WIDE_DEVICE_CODEC);
        assert_eq!(plan.size(), 4);
        let shifts = BinaryMatrixRank::traversal_shifts(&graph).unwrap();
        assert_eq!(shifts, [1, 3, 2, 1, 0]);
        let counts = plan.device_counts();
        assert_eq!(counts.len(), 13);
        let decode = |rank: u64| -> Vec<i64> {
            (0..WIDTH)
                .map(|i| {
                    let word = i / 32;
                    let mut value = counts[1 + word];
                    for bit in 0..counts[0] as usize {
                        if rank & (1 << bit) != 0 {
                            value ^= counts[1 + (bit + 1) * 4 + word];
                        }
                    }
                    i64::from((value >> (i % 32)) & 1)
                })
                .collect()
        };
        assert_eq!(decode(0), graph.start);
        let mut decoded: Vec<_> = (0..plan.size()).map(decode).collect();
        let mut exact: Vec<_> = graph
            .exact_layers(4)
            .unwrap()
            .into_iter()
            .flatten()
            .collect();
        decoded.sort_unstable();
        exact.sort_unstable();
        assert_eq!(decoded, exact);
        for rank in 0..plan.size() {
            for (label, &shift) in shifts.iter().enumerate() {
                assert_eq!(
                    decode(rank ^ shift),
                    graph.successor(&decode(rank), label).unwrap()
                );
            }
        }
        let mut shear = make_move(&[]);
        shear.matrix[5 * WIDTH] = 1;
        let GraphAction::Matrix { generators, .. } = &mut graph.action else {
            unreachable!()
        };
        generators[4] = shear;
        assert_eq!(graph.successor(&graph.start, 4).unwrap(), graph.start);
        assert!(BinaryMatrixRank::compile(&graph).is_none());
    }
}
