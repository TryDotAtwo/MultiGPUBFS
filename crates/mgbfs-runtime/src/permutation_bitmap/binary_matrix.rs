//! Exact affine coordinates for a binary matrix orbit.
use super::xor_span;
use mgbfs_core::graph_definition::{GraphAction, GraphDefinitionV2};

pub(crate) struct BinaryMatrixRank {
    origin: u64,
    basis: Vec<u64>,
    pub(crate) program: Vec<u64>,
}

impl BinaryMatrixRank {
    pub(crate) const DEVICE_CODEC: u32 = 0x20000000;

    pub(crate) fn compile(graph: &GraphDefinitionV2) -> Option<Self> {
        let (origin, basis, deltas) = Self::certify(graph)?;
        let mut program: Vec<u64> = deltas
            .into_iter()
            .filter(|&delta| delta != 0)
            .map(|delta| encode(&basis, delta))
            .collect();
        program.sort_unstable();
        program.dedup();
        if program.is_empty() {
            program.push(0);
        }
        Some(Self {
            origin,
            basis,
            program,
        })
    }

    pub(crate) fn traversal_shifts(graph: &GraphDefinitionV2) -> Option<Vec<u64>> {
        Self::certify(graph).map(|(_, _, shifts)| shifts)
    }

    fn certify(graph: &GraphDefinitionV2) -> Option<(u64, Vec<u64>, Vec<u64>)> {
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
        if !(1..=64).contains(&width)
            || rows.checked_mul(width)?.checked_mul(generators.len())? > 1 << 18
            || graph.start.len() != width
            || !graph.start.iter().all(|&entry| matches!(entry, 0 | 1))
            || generators.is_empty()
        {
            return None;
        }
        let origin = graph
            .start
            .iter()
            .enumerate()
            .fold(0, |bits, (i, &entry)| bits | (entry as u64) << i);
        let mut matrices = Vec::with_capacity(generators.len());
        for generator in generators {
            if generator.modulo != 2 || generator.matrix.len() != rows * rows {
                return None;
            }
            // Wrap-i64 addition and multiplication preserve parity. Each row
            // mask therefore implements the declared dot product modulo two.
            let matrix: Vec<u64> = generator
                .matrix
                .chunks_exact(rows)
                .map(|row| {
                    row.iter()
                        .enumerate()
                        .fold(0, |bits, (i, &entry)| bits | ((entry as u64 & 1) << i))
                })
                .collect();
            matrices.push(matrix);
        }
        let deltas: Vec<u64> = matrices
            .iter()
            .map(|matrix| apply(matrix, cols, origin) ^ origin)
            .collect();
        let basis = xor_span(&deltas);
        if basis.len() >= 64 {
            return None;
        }
        if matrices
            .iter()
            .any(|matrix| basis.iter().any(|&row| apply(matrix, cols, row) != row))
        {
            return None;
        }
        // On origin + span, every generator is translation by its delta.
        Some((origin, basis, deltas))
    }

    pub(crate) fn size(&self) -> u64 {
        1 << self.basis.len()
    }

    pub(crate) fn device_counts(&self) -> Vec<u32> {
        let mut counts = vec![
            self.origin as u32,
            (self.origin >> 32) as u32,
            self.basis.len() as u32,
        ];
        for &row in &self.basis {
            counts.extend([row as u32, (row >> 32) as u32]);
        }
        counts
    }
}

fn apply(matrix: &[u64], cols: usize, bits: u64) -> u64 {
    let mut output = 0;
    let mask = u64::MAX >> (64 - cols);
    for (row, &sources) in matrix.iter().enumerate() {
        let mut sources = sources;
        while sources != 0 {
            let source = sources.trailing_zeros() as usize;
            // Shift one source row into its destination position.
            let source_bits = bits >> (source * cols);
            output ^= (source_bits & mask) << (row * cols);
            sources &= sources - 1;
        }
    }
    output
}

fn encode(basis: &[u64], mut delta: u64) -> u64 {
    let mut code = 0;
    for (i, &row) in basis.iter().enumerate() {
        if delta >> (63 - row.leading_zeros()) & 1 != 0 {
            delta ^= row;
            code |= 1 << i;
        }
    }
    debug_assert_eq!(delta, 0);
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
                    .fold(plan.origin, |state, (_, row)| state ^ row)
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
}
