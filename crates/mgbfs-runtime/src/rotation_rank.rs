//! Certified anchored coordinates for a full positional rotation.
use crate::segmented_strategy::BITMAP_ROTATION_RANK_MAX_DEGREE;
use mgbfs_core::{
    graph_definition::{GraphAction, GraphDefinitionV2},
    Result,
};
use std::collections::BTreeSet;

#[derive(Debug)]
pub(crate) struct RotationRank {
    coordinates: Vec<usize>,
    labels: Vec<i64>,
    even: bool,
    tail_counts: Option<Vec<u64>>,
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

// Rows are validated permutations. Visiting all positions before returning
// to zero identifies one cycle on the full positional domain.
fn is_full_cycle(row: &[u32]) -> bool {
    let mut position = 0;
    for length in 1..=row.len() {
        position = row[position] as usize;
        if position == 0 {
            return length == row.len();
        }
    }
    false
}

fn rotation_cycle(generators: &[Vec<u32>]) -> Option<Vec<u32>> {
    if let Some(row) = generators.iter().filter(|row| is_full_cycle(row)).min() {
        return Some(row.clone());
    }
    // Nonidentity powers of a full cycle have no fixed points. Keep the
    // lexicographically first unique candidates with bounded work per pair.
    const LIMIT: usize = 32;
    let mut rows = BTreeSet::new();
    for row in generators {
        if row
            .iter()
            .enumerate()
            .all(|(i, &source)| i != source as usize)
        {
            rows.insert(row.as_slice());
            if rows.len() > LIMIT {
                rows.pop_last();
            }
        }
    }
    let rows: Vec<_> = rows.into_iter().collect();
    for (i, &left) in rows.iter().enumerate() {
        for &right in &rows[i + 1..] {
            if left
                .iter()
                .zip(right)
                .all(|(&l, &r)| left[r as usize] == right[l as usize])
            {
                let product: Vec<_> = right.iter().map(|&r| left[r as usize]).collect();
                if is_full_cycle(&product) {
                    return Some(product);
                }
            }
        }
    }
    None
}

// For a prefix with `ways` completions, this token starts exactly
// ways * copies / slots of them. All products fit u64 at degrees up to 16.
fn rank_multiset_tail(
    tokens: &[usize],
    phase: usize,
    counts: &[u64],
    mut ways: u64,
) -> Result<u64> {
    let n = tokens.len();
    let mut remaining = counts.to_vec();
    let mut rank = 0;
    for column in 1..n {
        let token = tokens[(phase + column) % n];
        if token == 0 || remaining[token - 1] == 0 {
            return Err("BITMAP_ROTATION_RANK_STATE_DOMAIN".into());
        }
        let (lower, available) = remaining.split_at_mut(token - 1);
        let slots = (n - column) as u64;
        rank += ways * lower.iter().sum::<u64>() / slots;
        ways = ways * available[0] / slots;
        available[0] -= 1;
    }
    Ok(rank)
}

fn unrank_multiset_tail(
    tail: &mut [usize],
    counts: &[u64],
    mut ways: u64,
    mut rank: u64,
) -> Result<()> {
    let length = tail.len();
    let mut remaining = counts.to_vec();
    for (column, token) in tail.iter_mut().enumerate() {
        let slots = (length - column) as u64;
        for (symbol, copies) in remaining.iter_mut().enumerate() {
            let bucket = ways * *copies / slots;
            if rank < bucket {
                *token = symbol + 1;
                *copies -= 1;
                ways = bucket;
                break;
            }
            rank -= bucket;
        }
        if *token == 0 {
            return Err("BITMAP_ROTATION_RANK_RANGE".into());
        }
    }
    Ok(())
}

impl RotationRank {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    pub(crate) fn compile_for_native(graph: &GraphDefinitionV2, multiset: bool) -> Result<Self> {
        use crate::segmented_strategy::{
            bitmap_dense_weighted_rotation_max_degree,
            bitmap_dense_weighted_rotation_multiset_max_degree,
        };

        let max_degree = if multiset {
            bitmap_dense_weighted_rotation_multiset_max_degree()
        } else {
            bitmap_dense_weighted_rotation_max_degree()
        };
        if max_degree == 0 {
            return Err("BITMAP_WEIGHTED_INTERVAL_NATIVE_ABI_MISSING".into());
        }
        if multiset {
            Self::compile_multiset(graph, max_degree)
        } else {
            Self::compile(graph, max_degree)
        }
    }

    fn compile(graph: &GraphDefinitionV2, max_degree: u32) -> Result<Self> {
        Self::compile_with_label_kind(graph, max_degree, false)
    }

    fn compile_multiset(graph: &GraphDefinitionV2, max_degree: u32) -> Result<Self> {
        Self::compile_with_label_kind(graph, max_degree, true)
    }

    fn compile_with_label_kind(
        graph: &GraphDefinitionV2,
        max_degree: u32,
        multiset: bool,
    ) -> Result<Self> {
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
        let anchor = if multiset {
            if distinct.len() == n {
                return Err("BITMAP_ROTATION_RANK_REQUIRES_REPEATED_LABELS".into());
            }
            graph
                .start
                .iter()
                .position(|label| graph.start.iter().filter(|other| label == *other).count() == 1)
                .ok_or("BITMAP_ROTATION_RANK_REQUIRES_SINGLETON_LABEL")?
        } else if distinct.len() != n {
            return Err("BITMAP_ROTATION_RANK_REQUIRES_DISTINCT_LABELS".into());
        } else {
            0
        };

        let cycle = rotation_cycle(generators).ok_or("BITMAP_ROTATION_RANK_REQUIRES_FULL_CYCLE")?;
        let mut coordinates = Vec::with_capacity(n);
        let mut inverse = vec![0; n];
        let mut pos = anchor;
        for i in 0..n {
            coordinates.push(pos);
            inverse[pos] = i;
            pos = cycle[pos] as usize;
        }

        let mut even = !multiset && n % 2 != 0;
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
        let (labels, tail_counts, rings) = if multiset {
            let mut labels = vec![graph.start[anchor]];
            let mut counts = Vec::new();
            for &pos in &coordinates[1..] {
                let label = graph.start[pos];
                if let Some(token) = labels.iter().position(|&known| known == label) {
                    counts[token - 1] += 1;
                } else {
                    labels.push(label);
                    counts.push(1u64);
                }
            }
            let permutations = counts.iter().map(|&copies| factorial(copies as usize));
            let rings = factorial(n - 1) / permutations.product::<u64>();
            (labels, Some(counts), rings)
        } else {
            let labels = coordinates.iter().map(|&pos| graph.start[pos]).collect();
            // An odd-width rotation is even. Canonical anchors preserve
            // parity; the last two tail labels distinguish each lex pair.
            let rings = factorial(n - 1) / if even { 2 } else { 1 };
            (labels, None, rings)
        };
        Ok(Self {
            labels,
            coordinates,
            even,
            tail_counts,
            rings,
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

    pub(crate) fn tail_counts(&self) -> Option<&[u64]> {
        self.tail_counts.as_deref()
    }

    pub(crate) fn device_program_bytes(&self) -> usize {
        std::mem::size_of_val(self.program())
            + self.tail_counts().map_or(0, |counts| counts.len()) * std::mem::size_of::<u32>()
    }

    pub(crate) fn describe(&self) -> serde_json::Value {
        if let Some(counts) = self.tail_counts() {
            return serde_json::json!({
                "codec": "cyclic-anchored-multiset-v1",
                "coordinates": self.coordinates,
                "phases_per_orbit": self.phases(),
                "orbit_count": self.rings(),
                "even_domain": false,
                "tail_counts": counts,
            });
        }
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
        if let Some(counts) = self.tail_counts() {
            let phase = tokens
                .iter()
                .position(|&token| token == 0)
                .ok_or("BITMAP_ROTATION_RANK_STATE_DOMAIN")?;
            let ring = rank_multiset_tail(&tokens, phase, counts, self.rings())?;
            return Ok(ring * self.phases() + phase as u64);
        }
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
        let mut tokens = vec![0; n];
        let ring = rank / self.phases();
        if let Some(counts) = self.tail_counts() {
            unrank_multiset_tail(&mut tokens[1..], counts, self.rings(), ring)?;
        } else {
            let mut lex = ring * if self.even { 2 } else { 1 };
            let mut remaining: Vec<_> = (1..n).collect();
            for (i, token) in tokens.iter_mut().enumerate().skip(1) {
                let scale = factorial(n - i - 1);
                *token = remaining.remove((lex / scale) as usize);
                lex %= scale;
            }
            if self.even && odd_permutation(&tokens) {
                tokens.swap(n - 2, n - 1);
            }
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
    fn anchored_multiset_rank_matches_exhaustive_raw_permutation_bfs() {
        use std::collections::{HashSet, VecDeque};

        let mut graph = GraphDefinitionV2 {
            schema: 2,
            name: "rotation-multiset".into(),
            generator_names: vec!["rotate".into(), "swap".into()],
            action: GraphAction::Permutation {
                degree: 6,
                generators: vec![vec![1, 2, 3, 4, 5, 0], vec![1, 0, 2, 3, 4, 5]],
            },
            start: vec![4, 1, 1, 4, 4, -7],
            expected_max_unique_states: None,
        };
        let codec = RotationRank::compile_multiset(&graph, 16).unwrap();
        assert_eq!(
            codec.describe(),
            serde_json::json!({
                "codec": "cyclic-anchored-multiset-v1",
                "coordinates": [5, 0, 1, 2, 3, 4],
                "phases_per_orbit": 6,
                "orbit_count": 10,
                "even_domain": false,
                "tail_counts": [3, 2],
            })
        );
        assert_eq!(codec.total(), 60);
        assert_eq!(codec.device_program_bytes(), 112);
        let root = codec.encode(&graph.start).unwrap();
        assert_eq!(root, 30);
        let owners = crate::permutation_bitmap::BitmapOwnerIntervals::from_orbit_aligned_ends(
            codec.rings(),
            codec.phases(),
            vec![30, 60],
        )
        .unwrap();
        let (owner, local) = owners.locate(root).unwrap();
        assert_eq!((owner, local), (1, 0));
        assert_eq!(
            codec
                .decode(owners.reconstruct(owner, local).unwrap())
                .unwrap(),
            graph.start
        );
        assert_eq!(codec.decode(0).unwrap(), vec![4, 4, 4, 1, 1, -7]);
        assert_eq!(codec.program()[0], 2);
        assert_eq!(&codec.program()[13..20], &[0, 0, 2, 1, 3, 4, 5]);
        assert_eq!(
            RotationRank::compile(&graph, 16).unwrap_err(),
            "BITMAP_ROTATION_RANK_REQUIRES_DISTINCT_LABELS"
        );

        let mut reached = HashSet::from([graph.start.clone()]);
        let mut queue = VecDeque::from([graph.start.clone()]);
        while let Some(state) = queue.pop_front() {
            for generator in 0..graph.generator_count() {
                let child = graph.successor(&state, generator).unwrap();
                if reached.insert(child.clone()) {
                    queue.push_back(child);
                }
            }
        }
        let mut decoded = HashSet::new();
        for id in 0..codec.total() {
            let state = codec.decode(id).unwrap();
            assert!(decoded.insert(state.clone()));
            assert_eq!(codec.encode(&state).unwrap(), id);
            let rotated = graph.successor(&state, 0).unwrap();
            assert_eq!(codec.encode(&rotated).unwrap(), id / 6 * 6 + (id + 5) % 6);
        }
        assert_eq!(decoded, reached);
        assert!(codec.decode(60).is_err());
        assert!(codec.encode(&[-7, 1, 1, 4, 4, -7]).is_err());
        assert!(codec.encode(&[4, 4, 1, 4, 4, -7]).is_err());
        graph.start[5] = 1;
        assert_eq!(
            RotationRank::compile_multiset(&graph, 16).unwrap_err(),
            "BITMAP_ROTATION_RANK_REQUIRES_SINGLETON_LABEL"
        );
    }

    #[test]
    fn composed_cycle_preserves_raw_layers_and_original_actions() {
        for (start, multiset, total) in [
            (vec![0, 1, 2, 3, 4, 5], false, 720),
            (vec![4, 1, 1, 4, 4, -7], true, 60),
        ] {
            let generators = vec![
                vec![2, 3, 4, 5, 0, 1],
                vec![3, 4, 5, 0, 1, 2],
                vec![1, 0, 2, 3, 4, 5],
            ];
            let mut direct = generators.clone();
            direct.push(vec![1, 2, 3, 4, 5, 0]);
            assert_eq!(rotation_cycle(&direct), Some(vec![1, 2, 3, 4, 5, 0]));
            let graph = GraphDefinitionV2 {
                schema: 2,
                name: "rotation-composed-cycle".into(),
                generator_names: vec!["left2".into(), "left3".into(), "swap".into()],
                action: GraphAction::Permutation {
                    degree: 6,
                    generators,
                },
                start,
                expected_max_unique_states: None,
            };
            let codec = RotationRank::compile_with_label_kind(&graph, 16, multiset).unwrap();
            assert_eq!(codec.total(), total);
            let program = codec.program();
            let stride = 13;
            assert_eq!(program.len(), stride * graph.generator_count());
            assert_eq!(
                (program[0], program[stride], program[stride * 2]),
                (5, 4, 0)
            );
            let composed_child = graph
                .successor(&graph.successor(&graph.start, 0).unwrap(), 1)
                .unwrap();

            let mut raw = BTreeSet::from([graph.start.clone()]);
            let mut ranked = BTreeSet::from([codec.encode(&graph.start).unwrap()]);
            let mut raw_visited = raw.clone();
            let mut ranked_visited = ranked.clone();
            let mut depth = 0;
            loop {
                let decoded: BTreeSet<_> =
                    ranked.iter().map(|&id| codec.decode(id).unwrap()).collect();
                assert_eq!(decoded, raw, "depth {depth}");
                if raw.is_empty() {
                    break;
                }
                if depth == 1 {
                    assert!(!decoded.contains(&composed_child));
                }
                let mut next_raw = BTreeSet::new();
                for state in &raw {
                    for generator in 0..graph.generator_count() {
                        let child = graph.successor(state, generator).unwrap();
                        if raw_visited.insert(child.clone()) {
                            next_raw.insert(child);
                        }
                    }
                }
                let mut next_ranked = BTreeSet::new();
                for state in decoded {
                    for action in program.chunks_exact(stride) {
                        let mut child = [0; 6];
                        for (column, &source) in action[1..7].iter().enumerate() {
                            child[codec.coordinates[column]] =
                                state[codec.coordinates[source as usize]];
                        }
                        let id = codec.encode(&child).unwrap();
                        if ranked_visited.insert(id) {
                            next_ranked.insert(id);
                        }
                    }
                }
                raw = next_raw;
                ranked = next_ranked;
                depth += 1;
            }
            assert_eq!(raw_visited.len() as u64, total);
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
