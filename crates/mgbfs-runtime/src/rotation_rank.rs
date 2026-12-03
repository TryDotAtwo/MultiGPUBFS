//! Certified anchored coordinates for a full positional rotation.
use crate::segmented_strategy::BITMAP_ROTATION_RANK_MAX_DEGREE;
use mgbfs_core::{
    graph_definition::{GraphAction, GraphDefinitionV2},
    Result,
};

#[derive(Debug)]
pub(crate) struct RotationRank {
    coordinates: Vec<usize>,
    labels: Vec<i64>,
    even: bool,
    rings: u64,
    program: Vec<u32>,
}

fn factorial(n: usize) -> u64 {
    (1..=n as u64).product()
}

fn odd_permutation(tokens: &[usize]) -> bool {
    tokens
        .iter()
        .enumerate()
        .map(|(i, token)| {
            tokens[i + 1..]
                .iter()
                .filter(|other| token > *other)
                .count()
        })
        .sum::<usize>()
        % 2
        != 0
}

impl RotationRank {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    pub(crate) fn compile_for_native(graph: &GraphDefinitionV2) -> Result<Self> {
        let max_degree = crate::segmented_strategy::bitmap_dense_weighted_rotation_max_degree();
        if max_degree == 0 {
            return Err("BITMAP_WEIGHTED_INTERVAL_NATIVE_ABI_MISSING".into());
        }
        Self::compile(graph, max_degree)
    }

    fn compile(graph: &GraphDefinitionV2, max_degree: u32) -> Result<Self> {
        let GraphAction::Permutation { degree, generators } = &graph.action else {
            return Err("BITMAP_ROTATION_RANK_REQUIRES_PERMUTATIONS".into());
        };
        let n = *degree as usize;
        if !(3..=max_degree.min(BITMAP_ROTATION_RANK_MAX_DEGREE)).contains(degree) {
            return Err("BITMAP_ROTATION_RANK_DEGREE".into());
        }
        graph.validate()?;
        let mut distinct = graph.start.clone();
        distinct.sort_unstable();
        distinct.dedup();
        if distinct.len() != n {
            return Err("BITMAP_ROTATION_RANK_REQUIRES_DISTINCT_LABELS".into());
        }

        let cycle = generators
            .iter()
            .filter(|row| {
                let mut pos = row[0] as usize;
                let mut length = 1;
                while pos != 0 {
                    pos = row[pos] as usize;
                    length += 1;
                }
                length == n
            })
            .min()
            .ok_or("BITMAP_ROTATION_RANK_REQUIRES_FULL_CYCLE")?;
        let mut coordinates = Vec::with_capacity(n);
        let mut inverse = vec![0; n];
        let mut pos = 0;
        for i in 0..n {
            coordinates.push(pos);
            inverse[pos] = i;
            pos = cycle[pos] as usize;
        }

        let mut even = n % 2 != 0;
        let mut program = Vec::new();
        for row in generators {
            let sources: Vec<_> = coordinates
                .iter()
                .map(|&pos| inverse[row[pos] as usize])
                .collect();
            even &= !odd_permutation(&sources);
            let shift = sources[0];
            let shift_tag = if sources
                .iter()
                .enumerate()
                .all(|(i, &src)| src == (i + shift) % n)
            {
                1 + shift as u32
            } else {
                0
            };
            let mut destinations = vec![0u32; n];
            for (destination, &source) in sources.iter().enumerate() {
                destinations[source] = destination as u32;
            }
            program.push(shift_tag);
            program.extend(sources.iter().map(|&source| source as u32));
            program.extend(destinations);
        }
        Ok(Self {
            labels: coordinates.iter().map(|&pos| graph.start[pos]).collect(),
            coordinates,
            even,
            // An odd-width rotation is even. Canonical anchors preserve
            // parity; the last two tail labels distinguish each lex pair.
            rings: factorial(n - 1) / if even { 2 } else { 1 },
            program,
        })
    }

    pub(crate) fn phases(&self) -> u64 {
        self.coordinates.len() as u64
    }

    pub(crate) fn rings(&self) -> u64 {
        self.rings
    }

    pub(crate) fn total(&self) -> u64 {
        self.rings() * self.phases()
    }

    pub(crate) fn even(&self) -> bool {
        self.even
    }

    pub(crate) fn program(&self) -> &[u32] {
        &self.program
    }

    pub(crate) fn describe(&self) -> serde_json::Value {
        serde_json::json!({
            "codec": "cyclic-anchored-v1",
            "coordinates": self.coordinates,
            "phases_per_orbit": self.phases(),
            "orbit_count": self.rings(),
            "even_domain": self.even(),
        })
    }

    pub(crate) fn encode(&self, state: &[i64]) -> Result<u64> {
        let n = self.coordinates.len();
        if state.len() != n {
            return Err("BITMAP_ROTATION_RANK_STATE_SHAPE".into());
        }
        let tokens = self
            .coordinates
            .iter()
            .map(|&pos| self.labels.iter().position(|&label| label == state[pos]))
            .collect::<Option<Vec<_>>>()
            .ok_or("BITMAP_ROTATION_RANK_STATE_LABEL")?;
        if tokens.iter().fold(0u32, |mask, &token| mask | (1 << token)) != (1 << n) - 1
            || self.even && odd_permutation(&tokens)
        {
            return Err("BITMAP_ROTATION_RANK_STATE_DOMAIN".into());
        }
        let phase = tokens.iter().position(|&token| token == 0).unwrap();
        let mut remaining = (1u32 << n) - 2;
        let mut lex = 0;
        for col in 1..n {
            let bit = 1u32 << tokens[(phase + col) % n];
            lex = lex * (n - col) as u64 + u64::from((remaining & (bit - 1)).count_ones());
            remaining ^= bit;
        }
        let ring = lex / if self.even { 2 } else { 1 };
        Ok(ring * n as u64 + phase as u64)
    }

    pub(crate) fn decode(&self, rank: u64) -> Result<Vec<i64>> {
        if rank >= self.total() {
            return Err("BITMAP_ROTATION_RANK_RANGE".into());
        }
        let n = self.coordinates.len();
        let phase = (rank % n as u64) as usize;
        let mut lex = rank / n as u64 * if self.even { 2 } else { 1 };
        let mut remaining: Vec<_> = (1..n).collect();
        let mut tokens = vec![0; n];
        for (i, token) in tokens.iter_mut().enumerate().skip(1) {
            let scale = factorial(n - i - 1);
            *token = remaining.remove((lex / scale) as usize);
            lex %= scale;
        }
        if self.even && odd_permutation(&tokens) {
            tokens.swap(n - 2, n - 1);
        }
        let mut state = vec![0; n];
        for (column, &token) in tokens.iter().enumerate() {
            state[self.coordinates[(column + phase) % n]] = self.labels[token];
        }
        Ok(state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_rank_preserves_phases_and_signed_labels_in_original_coordinates() {
        let cycle = vec![2, 3, 4, 0, 1];
        let mut graph = GraphDefinitionV2 {
            schema: 2,
            name: "rotation-rank".into(),
            generator_names: vec!["rotate".into(), "even".into()],
            action: GraphAction::Permutation {
                degree: 5,
                generators: vec![cycle.clone(), vec![1, 2, 0, 3, 4]],
            },
            start: vec![-91, 8, 3, i64::MAX, i64::MIN],
            expected_max_unique_states: None,
        };
        for even in [true, false] {
            let codec = RotationRank::compile(&graph, 13).unwrap();
            assert_eq!(codec.even(), even);
            assert_eq!(codec.total(), if even { 60 } else { 120 });
            assert_eq!(codec.encode(&graph.start).unwrap(), 0);
            assert_eq!(codec.decode(0).unwrap(), graph.start);
            assert_eq!(codec.program()[0], 2);
            assert_eq!(codec.program()[11], 0);
            let mut seen = std::collections::HashSet::new();
            for rank in 0..codec.total() {
                let state = codec.decode(rank).unwrap();
                assert!(seen.insert(state.clone()));
                assert_eq!(codec.encode(&state).unwrap(), rank);
                let rotated: Vec<_> = cycle.iter().map(|&source| state[source as usize]).collect();
                assert_eq!(
                    codec.encode(&rotated).unwrap(),
                    rank / 5 * 5 + (rank + 4) % 5
                );
            }
            assert!(codec.decode(codec.total()).is_err());
            let GraphAction::Permutation { generators, .. } = &mut graph.action else {
                unreachable!();
            };
            generators[1] = vec![1, 0, 2, 3, 4];
        }
    }

    #[test]
    fn rotation_rank_checks_native_degree_and_preserves_wide_terminal_ids() {
        for degree in 14..=16 {
            let start: Vec<_> = (0..degree)
                .map(|token| i64::from(token) * 137 - 511)
                .collect();
            let graph = GraphDefinitionV2 {
                schema: 2,
                name: "wide-rotation-rank".into(),
                generator_names: vec!["rotate".into()],
                action: GraphAction::Permutation {
                    degree,
                    generators: vec![(1..degree).chain([0]).collect()],
                },
                start: start.clone(),
                expected_max_unique_states: None,
            };
            assert_eq!(
                RotationRank::compile(&graph, 13).unwrap_err(),
                "BITMAP_ROTATION_RANK_DEGREE"
            );
            let codec = RotationRank::compile(&graph, 16).unwrap();
            let last = codec.total() - 1;
            for rank in [0, (1 << 32) - 1, 1 << 32, (1 << 32) + 1, last] {
                assert_eq!(codec.encode(&codec.decode(rank).unwrap()).unwrap(), rank);
            }
            if degree == 16 {
                assert_eq!(codec.total(), 20_922_789_888_000);
                let expected: Vec<_> = start.iter().rev().copied().collect();
                assert_eq!(codec.decode(last).unwrap(), expected);
            }
        }
    }
}
