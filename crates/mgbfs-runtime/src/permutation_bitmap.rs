//! Checked exact multiset-permutation indexing and distributed bitmap layout.
//! This is a host-side contract and oracle. It is not a GPU BFS backend.
use std::collections::BTreeMap;

mod cyclic;
use cyclic::CyclicPhase;
mod prime;
pub(crate) use prime::PrimePhaseSpan;
#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
mod affine;
#[cfg(all(feature = "cuda", target_os = "linux"))]
pub(crate) use affine::AffineRank;
#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
pub(crate) use affine::{PackedAffine,PACKED_AFFINE_MAX_KEY_BYTES};

#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
mod binary_matrix;
#[cfg(all(feature = "cuda", target_os = "linux"))]
pub(crate) use binary_matrix::BinaryMatrixRank;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultisetDomain {
    symbols: Vec<i64>,
    counts: Vec<u32>,
    elements: usize,
    size: u64,
}

impl MultisetDomain {
    pub fn new(start: &[i64]) -> Result<Self, &'static str> {
        if start.is_empty() || start.len() > 64 {
            return Err("BITMAP_UNSUPPORTED_DEGREE");
        }
        let mut map = BTreeMap::<i64, u32>::new();
        for &v in start {
            *map.entry(v).or_default() += 1;
        }
        let (symbols, counts): (Vec<_>, Vec<_>) = map.into_iter().unzip();
        // Successively insert identical symbols. Every intermediate multinomial is
        // monotone and <= final size; u128 handles the bounded multiply before /k.
        let mut ways = 1u128;
        let mut previous = 0u128;
        for &count in &counts {
            for k in 1..=u128::from(count) {
                ways = ways
                    .checked_mul(previous + k)
                    .ok_or("BITMAP_DOMAIN_OVERFLOW")?
                    / k;
                if ways > u128::from(u64::MAX) {
                    return Err("BITMAP_DOMAIN_OVERFLOW");
                }
            }
            previous += u128::from(count);
        }
        Ok(Self {
            symbols,
            counts,
            elements: start.len(),
            size: ways as u64,
        })
    }
    pub fn size(&self) -> u64 {
        self.size
    }
    pub fn symbols(&self) -> &[i64] {
        &self.symbols
    }
    pub fn counts(&self) -> &[u32] {
        &self.counts
    }
    pub fn rank(&self, state: &[i64]) -> Result<u64, &'static str> {
        if state.len() != self.elements {
            return Err("BITMAP_STATE_LENGTH");
        }
        let mut counts = self.counts.clone();
        let mut ways = u128::from(self.size);
        let mut rank = 0u128;
        for (index, &symbol) in state.iter().enumerate() {
            let i = self
                .symbols
                .binary_search(&symbol)
                .map_err(|_| "BITMAP_STATE_SYMBOL")?;
            if counts[i] == 0 {
                return Err("BITMAP_STATE_MULTIPLICITY");
            }
            let n = (self.elements - index) as u128;
            let less: u128 = counts[..i].iter().map(|&c| u128::from(c)).sum();
            rank += ways * less / n;
            ways = ways * u128::from(counts[i]) / n;
            counts[i] -= 1;
        }
        if rank >= u128::from(self.size) {
            return Err("BITMAP_RANK_RANGE");
        }
        Ok(rank as u64)
    }
    pub fn unrank(&self, rank: u64) -> Result<Vec<i64>, &'static str> {
        if rank >= self.size {
            return Err("BITMAP_RANK_RANGE");
        }
        let mut counts = self.counts.clone();
        let mut ways = u128::from(self.size);
        let mut rem = u128::from(rank);
        let mut state = Vec::with_capacity(self.elements);
        for index in 0..self.elements {
            let n = (self.elements - index) as u128;
            let mut found = None;
            for i in 0..counts.len() {
                if counts[i] == 0 {
                    continue;
                }
                let block = ways * u128::from(counts[i]) / n;
                if rem >= block {
                    rem -= block
                } else {
                    found = Some((i, block));
                    break;
                }
            }
            let (i, block) = found.ok_or("BITMAP_UNRANK_INVARIANT")?;
            state.push(self.symbols[i]);
            counts[i] -= 1;
            ways = block;
        }
        if rem != 0 {
            return Err("BITMAP_UNRANK_INVARIANT");
        }
        Ok(state)
    }
}

/// Exact span of XOR actions, stored as descending pivot rows.
#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
pub(crate) fn xor_span(masks: &[u64]) -> Vec<u64> {
    let mut pivots = [0u64; 64];
    for &mask in masks {
        let mut row = mask;
        while row != 0 {
            let pivot = 63 - row.leading_zeros() as usize;
            if pivots[pivot] == 0 {
                pivots[pivot] = row;
                break;
            }
            row ^= pivots[pivot];
        }
    }
    pivots.into_iter().rev().filter(|&row| row != 0).collect()
}

#[cfg(test)]
#[test]
fn xor_span_matches_even_parity_orbit() {
    let moves: Vec<u64> = (0..8)
        .flat_map(|i| (0..i).map(move |j| (1 << i) | (1 << j)))
        .collect();
    let basis = xor_span(&moves);
    assert_eq!(basis.len(), 7);
    let mut decoded: Vec<u64> = (0..1 << basis.len())
        .map(|code| {
            basis
                .iter()
                .enumerate()
                .filter(|(i, _)| code & (1 << i) != 0)
                .fold(0, |state, (_, row)| state ^ row)
        })
        .collect();
    decoded.sort_unstable();
    assert_eq!(
        decoded,
        (0u64..256)
            .filter(|n| n.count_ones() % 2 == 0)
            .collect::<Vec<_>>()
    );
}

/// Component roots of the undirected graph connecting each position to its
/// source under each generator. Independent of any rank or bitmap width.
pub(crate) fn permutation_position_roots(
    degree: usize,
    generators: &[Vec<u32>],
) -> Result<Vec<usize>, &'static str> {
    fn root(parent: &mut [usize], mut position: usize) -> usize {
        while parent[position] != position {
            parent[position] = parent[parent[position]];
            position = parent[position];
        }
        position
    }

    let mut parent: Vec<_> = (0..degree).collect();
    let mut size = vec![1usize; degree];
    let mut used = vec![false; degree];
    for generator in generators {
        if generator.len() != degree {
            return Err("BITMAP_ORBIT_GENERATOR");
        }
        used.fill(false);
        for (position, &source) in generator.iter().enumerate() {
            let source = source as usize;
            if source >= degree || used[source] {
                return Err("BITMAP_ORBIT_GENERATOR");
            }
            used[source] = true;
            let mut a = root(&mut parent, position);
            let mut b = root(&mut parent, source);
            if a == b {
                continue;
            }
            if size[a] < size[b] {
                std::mem::swap(&mut a, &mut b);
            }
            parent[b] = a;
            size[a] = size[a] + size[b];
        }
    }
    Ok((0..degree)
        .map(|position| root(&mut parent, position))
        .collect())
}

/// For a closed mixed-radix domain, predecessor digits vary independently.
/// Return the number of moves that can change the cyclic owner and the
/// symmetric closure of their additive owner deltas for paired sends/receives.
#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
pub(crate) fn mixed_predecessor_peers(
    program: &[u64],
    moves: u32,
    world: u32,
) -> Option<(u32, Vec<u32>)> {
    if !(1..=128).contains(&world) {
        return None;
    }
    let mask = u128::MAX >> (128 - world);
    let modulus = u64::from(world);
    let mut remaining_work = 262_144usize;
    let mut remote_moves = 0;
    let mut peers = 0u128;
    for index in 0..moves as usize {
        let start = usize::try_from(*program.get(index)?).ok()?;
        let end = usize::try_from(*program.get(index + 1)?).ok()?;
        let ops = program.get(start..end)?;
        if ops.len() % 3 != 0 {
            return None;
        }
        let mut deltas = 1u128;
        for op in ops.chunks_exact(3) {
            let stride = op[0] % modulus;
            if stride == 0 {
                continue;
            }
            let radix = usize::try_from(op[1]).ok()?;
            let offset = usize::try_from(op[2]).ok()?;
            let table = program.get(offset..offset.checked_add(radix)?)?;
            remaining_work = remaining_work.checked_sub(radix)?;
            let mut shifts = 0u128;
            for (digit, &replacement) in table.iter().enumerate() {
                let change = (replacement % modulus + modulus - digit as u64 % modulus) % modulus;
                shifts |= 1u128 << ((change * stride) % modulus);
            }
            let mut next = 0;
            while shifts != 0 {
                let shift = shifts.trailing_zeros();
                next |= if shift == 0 {
                    deltas
                } else {
                    ((deltas << shift) | (deltas >> (world - shift))) & mask
                };
                shifts &= shifts - 1;
            }
            deltas = next;
        }
        remote_moves += u32::from(deltas & !1 != 0);
        peers |= deltas;
    }
    let deltas = (1..world)
        .filter(|&delta| peers & ((1u128 << delta) | (1u128 << (world - delta))) != 0)
        .collect();
    Some((remote_moves, deltas))
}

#[derive(Clone, Debug)]
enum ComponentDomain {
    Multiset(MultisetDomain),
    Cyclic(CyclicPhase),
}
impl ComponentDomain {
    fn size(&self) -> u64 {
        match self {
            Self::Multiset(domain) => domain.size(),
            Self::Cyclic(domain) => domain.size(),
        }
    }
    fn rank(&self, values: &[i64]) -> Result<u64, &'static str> {
        match self {
            Self::Multiset(domain) => domain.rank(values),
            Self::Cyclic(domain) => domain.rank(values),
        }
    }
    fn unrank(&self, rank: u64) -> Result<Vec<i64>, &'static str> {
        match self {
            Self::Multiset(domain) => domain.unrank(rank),
            Self::Cyclic(domain) => domain.unrank(rank),
        }
    }
    fn table_key(&self) -> Vec<u32> {
        match self {
            Self::Multiset(domain) => domain.counts().to_vec(),
            // Ordered multiplicities are at most 64; this marker cannot alias
            // a multiset key. Phase action depends on period and sources only.
            Self::Cyclic(domain) => vec![0x8000_0000, domain.size() as u32],
        }
    }
}

/// Exact closed product of component domains. Actions may couple components;
/// this is a closed superdomain, not proof that all combinations are reachable.
#[derive(Clone, Debug)]
pub struct PositionOrbitDomain {
    elements: usize,
    components: Vec<(Vec<u32>, ComponentDomain)>,
    size: u64,
    prime_phase_span: Option<PrimePhaseSpan>,
}
impl PositionOrbitDomain {
    #[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
    pub(crate) fn weighted_ordinal(
        start: &[i64],
        generators: &[Vec<u32>],
    ) -> Result<u64, &'static str> {
        let width = start.len();
        if !(2..=16).contains(&width) {
            return Err("BITMAP_WEIGHTED_ORDINAL_DEGREE");
        }
        let mut symbols = start.to_vec();
        symbols.sort_unstable();
        if !symbols.into_iter().eq(0..width as i64) {
            return Err("BITMAP_WEIGHTED_ORDINAL_SYMBOLS");
        }
        let domain = Self::new(start, generators)?;
        if domain.components.len() != 1 {
            return Err("BITMAP_WEIGHTED_ORDINAL_REQUIRES_ONE_POSITION_ORBIT");
        }
        Ok(domain.size())
    }

    pub fn new(start: &[i64], generators: &[Vec<u32>]) -> Result<Self, &'static str> {
        Self::compile(start, generators, false, false)
    }
    /// Exact closed product of certified phase and multiset components. An
    /// unproved component retains the full multiset codec independently.
    pub fn new_with_cyclic_phases(
        start: &[i64],
        generators: &[Vec<u32>],
    ) -> Result<Self, &'static str> {
        Self::compile(start, generators, true, false)
    }
    /// Exact reachable phase span, rather than its Cartesian superdomain.
    pub fn new_with_prime_phases(
        start: &[i64],
        generators: &[Vec<u32>],
    ) -> Result<Self, &'static str> {
        let mut domain = Self::compile(start, generators, true, true)?;
        let span = PrimePhaseSpan::compile(&domain, generators)?;
        domain.size = span.size();
        domain.prime_phase_span = Some(span);
        Ok(domain)
    }
    pub(crate) fn for_native(start: &[i64], generators: &[Vec<u32>]) -> Result<Self, &'static str> {
        if std::env::var("MGBFS_DENSE_PRIME_PHASE_SPAN").as_deref() == Ok("1") {
            if !crate::segmented_strategy::bitmap_dense_prime_phase_span_abi_ready() {
                return Err("BITMAP_PRIME_PHASE_NATIVE_ABI_MISSING");
            }
            return Self::new_with_prime_phases(start, generators);
        }
        if std::env::var("MGBFS_DENSE_CYCLIC_PHASE").as_deref() == Ok("1") {
            if !crate::segmented_strategy::bitmap_dense_cyclic_phase_abi_ready() {
                return Err("BITMAP_CYCLIC_PHASE_NATIVE_ABI_MISSING");
            }
            Self::new_with_cyclic_phases(start, generators)
        } else {
            Self::new(start, generators)
        }
    }
    fn compile(
        start: &[i64],
        generators: &[Vec<u32>],
        cyclic: bool,
        force_phase: bool,
    ) -> Result<Self, &'static str> {
        let n = start.len();
        if n == 0 || n > 64 || generators.is_empty() {
            return Err("BITMAP_ORBIT_SHAPE");
        }
        let mut groups = BTreeMap::<usize, Vec<u32>>::new();
        for (position, root) in permutation_position_roots(n, generators)?
            .into_iter()
            .enumerate()
        {
            groups.entry(root).or_default().push(position as u32);
        }
        let mut positions: Vec<_> = groups.into_values().collect();
        positions.sort_by_key(|p| p[0]);
        let mut components = Vec::with_capacity(positions.len());
        let mut size = 1u64;
        for mut pos in positions {
            let values: Vec<_> = pos.iter().map(|&i| start[i as usize]).collect();
            let multiset = MultisetDomain::new(&values);
            let phase = cyclic
                .then(|| CyclicPhase::compile(&pos, start, generators))
                .flatten();
            let domain = if let Some((order, phase)) = phase.filter(|(_, phase)| {
                multiset
                    .as_ref()
                    .map_or(true, |domain| phase.size() < domain.size() || force_phase)
            }) {
                pos = order;
                ComponentDomain::Cyclic(phase)
            } else {
                ComponentDomain::Multiset(multiset?)
            };
            size = size
                .checked_mul(domain.size())
                .ok_or("BITMAP_DOMAIN_OVERFLOW")?;
            components.push((pos, domain));
        }
        Ok(Self {
            elements: n,
            components,
            size,
            prime_phase_span: None,
        })
    }
    pub fn full(start: &[i64]) -> Result<Self, &'static str> {
        let domain = MultisetDomain::new(start)?;
        Ok(Self {
            elements: start.len(),
            components: vec![(
                (0..start.len() as u32).collect(),
                ComponentDomain::Multiset(domain.clone()),
            )],
            size: domain.size(),
            prime_phase_span: None,
        })
    }
    pub fn size(&self) -> u64 {
        self.size
    }
    pub(crate) fn has_cyclic_phases(&self) -> bool {
        self.components
            .iter()
            .any(|(_, domain)| matches!(domain, ComponentDomain::Cyclic(_)))
    }
    pub(crate) fn prime_phase_span(&self) -> Option<&PrimePhaseSpan> {
        self.prime_phase_span.as_ref()
    }
    pub fn rank(&self, state: &[i64]) -> Result<u64, &'static str> {
        if state.len() != self.elements {
            return Err("BITMAP_STATE_LENGTH");
        }
        if let Some(span) = &self.prime_phase_span {
            let mut phases = vec![0; span.component_indices.len()];
            for (index, (positions, domain)) in self.components.iter().enumerate() {
                let values: Vec<_> = positions.iter().map(|&i| state[i as usize]).collect();
                let digit = domain.rank(&values)?;
                if let Some(column) = span.component_indices.iter().position(|&i| i == index) {
                    phases[column] = digit as u32;
                } else if digit != 0 {
                    return Err("BITMAP_STATE_OUTSIDE_PRIME_PHASE_SPAN");
                }
            }
            return span.encode(&phases);
        }
        let mut rank = 0u64;
        for (positions, domain) in &self.components {
            let values: Vec<_> = positions.iter().map(|&i| state[i as usize]).collect();
            let digit = domain.rank(&values)?;
            rank = rank
                .checked_mul(domain.size())
                .and_then(|v| v.checked_add(digit))
                .ok_or("BITMAP_ORBIT_RANK")?;
        }
        if rank >= self.size {
            return Err("BITMAP_RANK_RANGE");
        }
        Ok(rank)
    }
    pub fn unrank(&self, rank: u64) -> Result<Vec<i64>, &'static str> {
        if rank >= self.size {
            return Err("BITMAP_RANK_RANGE");
        }
        if let Some(span) = &self.prime_phase_span {
            let phases = span.decode(rank)?;
            let mut state = vec![0; self.elements];
            for (index, (positions, domain)) in self.components.iter().enumerate() {
                let digit = span
                    .component_indices
                    .iter()
                    .position(|&i| i == index)
                    .map_or(0, |column| u64::from(phases[column]));
                for (&position, value) in positions.iter().zip(domain.unrank(digit)?) {
                    state[position as usize] = value;
                }
            }
            return Ok(state);
        }
        let mut remaining = rank;
        let mut state = vec![0i64; self.elements];
        for (positions, domain) in self.components.iter().rev() {
            let digit = remaining % domain.size();
            remaining /= domain.size();
            let values = domain.unrank(digit)?;
            for (&position, value) in positions.iter().zip(values) {
                state[position as usize] = value;
            }
        }
        if remaining != 0 {
            return Err("BITMAP_ORBIT_RANK");
        }
        Ok(state)
    }
    /// Returns exact generator masks when the variable components are pairs.
    /// Constant components consume no bits. The least significant bit belongs
    /// to the last nonconstant component.
    pub(crate) fn xor_generator_masks(&self, generators: &[Vec<u32>]) -> Option<Vec<u64>> {
        if self.prime_phase_span.is_some() {
            return None;
        }
        if !self.components.iter().all(|(positions, domain)| {
            domain.size() == 1 || (positions.len() == 2 && domain.size() == 2)
        }) {
            return None;
        }
        generators
            .iter()
            .map(|generator| {
                if generator.len() != self.elements {
                    return None;
                }
                let mut mask = 0;
                for (positions, domain) in &self.components {
                    if domain.size() == 1 {
                        if positions.iter().any(|&position| {
                            positions
                                .binary_search(&generator[position as usize])
                                .is_err()
                        }) {
                            return None;
                        }
                        continue;
                    }
                    let first = positions[0];
                    let second = positions[1];
                    let swapped = match (generator[first as usize], generator[second as usize]) {
                        pair if pair == (first, second) => false,
                        pair if pair == (second, first) => true,
                        _ => return None,
                    };
                    mask = (mask << 1) | u64::from(swapped);
                }
                Some(mask)
            })
            .collect()
    }
    /// Compiles a bounded program of exact mixed-radix digit substitutions.
    /// The first G+1 words delimit generator blocks of (stride, radix,
    /// table offset) triples. Table entries are replacement digits.
    #[cfg_attr(not(all(feature = "cuda", target_os = "linux")), allow(dead_code))]
    pub(crate) fn rank_transition_program(&self, generators: &[Vec<u32>]) -> Option<Vec<u64>> {
        if let Some(span) = &self.prime_phase_span {
            return span.transition_program(self, generators);
        }
        const MAX_WORDS: usize = 8192;
        let headers = generators.len().checked_add(1)?;
        if headers > MAX_WORDS {
            return None;
        }
        let mut program = vec![0; headers];
        let mut tables = Vec::new();
        let mut offsets = Vec::new();
        let mut compiled = BTreeMap::new();
        for (index, generator) in generators.iter().enumerate() {
            if generator.len() != self.elements {
                return None;
            }
            program[index] = program.len() as u64;
            let mut stride = 1u64;
            for (positions, component) in self.components.iter().rev() {
                let radix = component.size();
                let next_stride = stride.checked_mul(radix)?;
                let moved = radix > 1 && positions.iter().any(|&p| generator[p as usize] != p);
                if moved {
                    if program.len() + tables.len() + 3 > MAX_WORDS {
                        return None;
                    }
                    let permutation: Option<Vec<_>> = positions
                        .iter()
                        .map(|&p| {
                            positions
                                .iter()
                                .position(|&position| position == generator[p as usize])
                        })
                        .collect();
                    // Sorted symbol labels are immaterial to a digit permutation
                    // when the ordered multiplicities also match.
                    let key = (component.table_key(), permutation?);
                    let table_offset = if let Some(&offset) = compiled.get(&key) {
                        offset
                    } else {
                        let size = usize::try_from(radix).ok()?;
                        if size > MAX_WORDS - program.len() - tables.len() - 3 {
                            return None;
                        }
                        let offset = tables.len();
                        for digit in 0..radix {
                            let values = component.unrank(digit).ok()?;
                            let child: Vec<_> = key.1.iter().map(|&i| values[i]).collect();
                            tables.push(component.rank(&child).ok()?);
                        }
                        compiled.insert(key, offset);
                        offset
                    };
                    program.extend([stride, radix, 0]);
                    offsets.push((program.len() - 1, table_offset));
                }
                stride = next_stride;
            }
        }
        program[generators.len()] = program.len() as u64;
        let table_base = program.len();
        for (address, offset) in offsets {
            program[address] = (table_base + offset) as u64;
        }
        program.extend(tables);
        Some(program)
    }

    /// Compile the predecessor for each forward action, even when its inverse
    /// is not among the graph's generators.
    #[cfg_attr(not(all(feature = "cuda", target_os = "linux")), allow(dead_code))]
    pub(crate) fn predecessor_transition_program(
        &self,
        generators: &[Vec<u32>],
    ) -> Option<Vec<u64>> {
        let inverse: Option<Vec<_>> = generators
            .iter()
            .map(|generator| {
                let mut inverse = vec![u32::MAX; self.elements];
                if generator.len() != self.elements {
                    return None;
                }
                for (destination, &source) in generator.iter().enumerate() {
                    let position = inverse.get_mut(source as usize)?;
                    if *position != u32::MAX {
                        return None;
                    }
                    *position = u32::try_from(destination).ok()?;
                }
                Some(inverse)
            })
            .collect();
        self.rank_transition_program(&inverse?)
    }

    /// Layout consumed by a capability-checked CUDA bitmap rank implementation.
    /// The single-component layout is exactly the historical ABI. For multiple
    /// components, the high bit denotes descriptors of seven u32 words each:
    /// length, distinct, positions offset, symbols offset, counts offset,
    /// radix low, radix high. Offsets address flat, immutable per-job buffers.
    pub fn device_layout(&self) -> (Vec<i64>, Vec<u32>, u32) {
        let (symbols, metadata, kind) = self.product_device_layout();
        if let Some(span) = &self.prime_phase_span {
            let mut header = vec![
                span.prime,
                span.component_indices.len() as u32,
                span.basis.len() as u32,
                self.components.len() as u32,
                0,
            ];
            header.extend(span.pivot_columns.iter().map(|&column| column as u32));
            header.extend(span.basis.iter().flatten().copied());
            header.extend(span.component_indices.iter().map(|&index| index as u32));
            header[4] = header.len() as u32;
            header.extend(metadata);
            return (symbols, header, prime::DEVICE_CODEC);
        }
        (symbols, metadata, kind)
    }
    fn product_device_layout(&self) -> (Vec<i64>, Vec<u32>, u32) {
        if self.components.len() == 1 {
            if let ComponentDomain::Multiset(domain) = &self.components[0].1 {
                return (
                    domain.symbols().to_vec(),
                    domain.counts().to_vec(),
                    domain.symbols().len() as u32,
                );
            }
        }
        let mut symbols = Vec::new();
        let mut metadata = vec![0u32; self.components.len() * 7];
        for (i, (positions, domain)) in self.components.iter().enumerate() {
            let base = i * 7;
            metadata[base] = positions.len() as u32;
            metadata[base + 3] = symbols.len() as u32;
            match domain {
                ComponentDomain::Multiset(domain) => {
                    metadata[base + 1] = domain.symbols().len() as u32;
                    symbols.extend_from_slice(domain.symbols());
                    metadata[base + 4] = metadata.len() as u32;
                    metadata.extend_from_slice(domain.counts());
                }
                ComponentDomain::Cyclic(domain) => {
                    metadata[base + 1] = 0x8000_0000 | domain.size() as u32;
                    symbols.extend_from_slice(domain.seed());
                    // Counts offset is unused for a cyclic seed.
                    metadata[base + 4] = 0;
                }
            }
            metadata[base + 2] = metadata.len() as u32;
            metadata.extend_from_slice(positions);
            metadata[base + 5] = domain.size() as u32;
            metadata[base + 6] = (domain.size() >> 32) as u32;
        }
        (
            symbols,
            metadata,
            0x8000_0000u32 | self.components.len() as u32,
        )
    }
}

/// Ownership uses rank % world, with local row rank / world. Mapping from a
/// logical owner to a CUDA rank is separate and must be an actual bijection.
#[derive(Clone, Copy, Debug)]
pub struct BitmapPartition {
    total: u64,
    world: u32,
}
impl BitmapPartition {
    pub fn new(total: u64, world: u32) -> Result<Self, &'static str> {
        if total == 0 || world == 0 || world > 128 {
            return Err("BITMAP_PARTITION_RANGE");
        }
        Ok(Self { total, world })
    }
    pub fn owner_len(self, owner: u32) -> Result<u64, &'static str> {
        if owner >= self.world {
            return Err("BITMAP_OWNER_RANGE");
        }
        let w = u64::from(self.world);
        Ok(self.total / w + u64::from(u64::from(owner) < self.total % w))
    }
    pub fn owner_bytes(self, owner: u32) -> Result<u64, &'static str> {
        let n = self.owner_len(owner)?;
        (n / 64 + u64::from(n % 64 != 0))
            .checked_mul(8)
            .ok_or("BITMAP_SIZE_OVERFLOW")
    }
    #[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
    pub(crate) fn has_equal_nonempty_word_slices(self) -> bool {
        let world = u64::from(self.world);
        let shortest = self.total / world;
        let longest = self.total.div_ceil(world);
        shortest != 0
            && longest <= u64::MAX / world
            && shortest.div_ceil(64) == longest.div_ceil(64)
    }

    /// Place each logical owner's unseen capacity at its rank in the agreed bijection.
    #[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
    pub(crate) fn unseen_by_rank(
        self,
        owner_map: &[u32],
        visited_by_rank: &[u64],
    ) -> Result<Vec<u64>, &'static str> {
        let world = self.world as usize;
        if owner_map.len() != world || visited_by_rank.len() != world {
            return Err("DENSE_PULL_VISITED_COUNT");
        }
        let mut remaining = vec![0; world];
        for (owner, &rank) in owner_map.iter().enumerate() {
            let seen = *visited_by_rank
                .get(rank as usize)
                .ok_or("DENSE_PULL_VISITED_COUNT")?;
            remaining[rank as usize] = self
                .owner_len(owner as u32)?
                .checked_sub(seen)
                .ok_or("DENSE_PULL_VISITED_COUNT")?;
        }
        Ok(remaining)
    }

    pub fn locate(self, rank: u64) -> Result<(u32, u64), &'static str> {
        if rank >= self.total {
            return Err("BITMAP_RANK_RANGE");
        }
        let w = u64::from(self.world);
        Ok(((rank % w) as u32, rank / w))
    }
    pub fn reconstruct(self, owner: u32, local: u64) -> Result<u64, &'static str> {
        if local >= self.owner_len(owner)? {
            return Err("BITMAP_LOCAL_RANGE");
        }
        local
            .checked_mul(u64::from(self.world))
            .and_then(|v| v.checked_add(u64::from(owner)))
            .filter(|&r| r < self.total)
            .ok_or("BITMAP_RANK_OVERFLOW")
    }
}

/// Exact contiguous owner ranges, indexed by physical rank.
///
/// The ordered exclusive ends are the complete routing contract. A wire
/// record can carry the original global rank even when a skewed owner has
/// too many rows for the cyclic encoding `local * world + owner`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitmapOwnerIntervals {
    ends: Vec<u64>,
}

impl BitmapOwnerIntervals {
    pub fn from_ends(total: u64, ends: Vec<u64>) -> Result<Self, &'static str> {
        if ends.is_empty() || ends.len() > 128 || ends.last() != Some(&total) {
            return Err("BITMAP_OWNER_INTERVAL_SHAPE");
        }
        if ends[0] == 0 || ends.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err("BITMAP_OWNER_INTERVAL_ORDER");
        }
        Ok(Self { ends })
    }

    /// Keep the range lengths as even as the hard per-rank capacities allow.
    /// Capacities are expressed in rows after accounting for runtime buffers.
    /// Equal candidates receive the residual rows in physical rank order.
    pub fn fit(total: u64, capacities: &[u64]) -> Result<Self, &'static str> {
        if capacities.is_empty() || capacities.len() > 128 || total < capacities.len() as u64 {
            return Err("BITMAP_OWNER_INTERVAL_SHAPE");
        }
        let available_at = |rows| {
            capacities
                .iter()
                .map(|&cap| u128::from(cap.min(rows)))
                .sum::<u128>()
        };
        if capacities.contains(&0) || available_at(total) < u128::from(total) {
            return Err("BITMAP_OWNER_INTERVAL_CAPACITY");
        }
        let (mut low, mut high) = (1, total);
        while low < high {
            let middle = low + (high - low).div_ceil(2);
            if available_at(middle) <= u128::from(total) {
                low = middle;
            } else {
                high = middle - 1;
            }
        }
        let mut remaining = total - available_at(low) as u64;
        let mut end = 0u64;
        let mut ends = Vec::with_capacity(capacities.len());
        for &cap in capacities {
            let extra = u64::from(cap > low && remaining != 0);
            remaining -= extra;
            end = end
                .checked_add(cap.min(low) + extra)
                .ok_or("BITMAP_OWNER_INTERVAL_OVERFLOW")?;
            ends.push(end);
        }
        Self::from_ends(total, ends)
    }

    /// Fit whole orbits into row capacities. The exact ID of a phase is
    /// `orbit * phases_per_orbit + phase`, so every owner end must lie on an
    /// orbit boundary. Partial room for an orbit cannot be pooled across ranks.
    pub fn fit_orbits(
        orbit_count: u64,
        phases_per_orbit: u64,
        row_capacities: &[u64],
    ) -> Result<Self, &'static str> {
        let total = Self::orbit_rows(orbit_count, phases_per_orbit)?;
        let capacities: Vec<_> = row_capacities
            .iter()
            .map(|rows| rows / phases_per_orbit)
            .collect();
        let mut intervals = Self::fit(orbit_count, &capacities)?;
        // Every fitted end is at most orbit_count, whose product was checked.
        for end in &mut intervals.ends {
            *end *= phases_per_orbit;
        }
        debug_assert_eq!(intervals.ends.last(), Some(&total));
        Ok(intervals)
    }

    /// Check an agreed orbit layout. Ends use the existing global row units
    /// and rank order, so packet routing and the interval digest are unchanged.
    /// The caller must also agree on the exact codec and its phase count.
    pub fn from_orbit_aligned_ends(
        orbit_count: u64,
        phases_per_orbit: u64,
        ends: Vec<u64>,
    ) -> Result<Self, &'static str> {
        let total = Self::orbit_rows(orbit_count, phases_per_orbit)?;
        let intervals = Self::from_ends(total, ends)?;
        if intervals.ends.iter().any(|end| end % phases_per_orbit != 0) {
            return Err("BITMAP_OWNER_ORBIT_ALIGNMENT");
        }
        Ok(intervals)
    }

    fn orbit_rows(orbit_count: u64, phases_per_orbit: u64) -> Result<u64, &'static str> {
        if phases_per_orbit == 0 {
            return Err("BITMAP_OWNER_ORBIT_PHASE_COUNT");
        }
        orbit_count
            .checked_mul(phases_per_orbit)
            .ok_or("BITMAP_OWNER_INTERVAL_OVERFLOW")
    }

    pub fn ends(&self) -> &[u64] {
        &self.ends
    }

    pub(crate) fn digest(&self) -> String {
        use sha2::{Digest, Sha256};
        let mut digest = Sha256::new();
        digest.update(b"mgbfs-bitmap-owner-intervals-v1");
        for &end in &self.ends {
            digest.update(end.to_le_bytes());
        }
        format!("{:x}", digest.finalize())
    }

    pub fn range(&self, owner: u32) -> Result<std::ops::Range<u64>, &'static str> {
        let owner = owner as usize;
        let end = *self.ends.get(owner).ok_or("BITMAP_OWNER_RANGE")?;
        let begin = if owner == 0 { 0 } else { self.ends[owner - 1] };
        Ok(begin..end)
    }

    pub fn owner_bytes(&self, owner: u32) -> Result<u64, &'static str> {
        let range = self.range(owner)?;
        Ok((range.end - range.start).div_ceil(64) * 8)
    }

    pub fn locate(&self, rank: u64) -> Result<(u32, u64), &'static str> {
        let owner = self.ends.partition_point(|&end| end <= rank) as u32;
        let range = self.range(owner).map_err(|_| "BITMAP_RANK_RANGE")?;
        Ok((owner, rank - range.start))
    }

    pub fn reconstruct(&self, owner: u32, local: u64) -> Result<u64, &'static str> {
        let range = self.range(owner)?;
        range
            .start
            .checked_add(local)
            .filter(|rank| *rank < range.end)
            .ok_or("BITMAP_LOCAL_RANGE")
    }
}

#[test]
fn bitmap_owner_intervals_balance_only_within_rank_capacity() {
    let intervals = BitmapOwnerIntervals::fit(17, &[2, 9, 9]).unwrap();
    assert_eq!(intervals.ends(), &[2, 10, 17]);
    assert_eq!(
        BitmapOwnerIntervals::fit(3, &[1, 1, 1]).unwrap().ends(),
        &[1, 2, 3]
    );
    assert!(BitmapOwnerIntervals::fit(17, &[2, 9, 5]).is_err());
    assert!(BitmapOwnerIntervals::fit(17, &[0, 18]).is_err());
    assert!(BitmapOwnerIntervals::from_ends(17, vec![2, 2, 17]).is_err());
    assert!(BitmapOwnerIntervals::from_ends(17, vec![2, 9, 16]).is_err());
    for (owner, span) in [0..2, 2..10, 10..17].into_iter().enumerate() {
        for (local, rank) in span.enumerate() {
            assert_eq!(intervals.locate(rank), Ok((owner as u32, local as u64)));
        }
    }
    assert!(intervals.locate(17).is_err());
    assert!(intervals.reconstruct(1, 8).is_err());
}

#[test]
fn bitmap_owner_intervals_round_trip_wide_ranks_and_unequal_capacities() {
    let base: u64 = 1 << 33;
    for world in [2usize, 8, 100, 128] {
        let total = base * world as u64;
        let mut capacities = vec![base; world];
        capacities[0] /= 4;
        capacities[world - 1] *= 2;
        let intervals = BitmapOwnerIntervals::fit(total, &capacities).unwrap();
        assert_eq!(intervals.ends()[0], base / 4);
        assert_eq!(intervals.ends()[world - 1], total);
        let mut start = 0;
        for (index, &cap) in capacities.iter().enumerate() {
            let owner = index as u32;
            let range = intervals.range(owner).unwrap();
            let len = range.end - range.start;
            assert_eq!(range.start, start);
            assert!(len <= cap);
            assert_eq!(intervals.owner_bytes(owner).unwrap(), len.div_ceil(64) * 8);
            for (rank, local) in [(range.start, 0), (range.end - 1, len - 1)] {
                assert_eq!(intervals.locate(rank).unwrap(), (owner, local));
                assert_eq!(intervals.reconstruct(owner, local).unwrap(), rank);
            }
            start = range.end;
        }
    }
    let intervals = BitmapOwnerIntervals::fit(u64::MAX, &[1, u64::MAX]).unwrap();
    let (owner, local) = intervals.locate(u64::MAX - 1).unwrap();
    assert!(local.checked_mul(2).is_none());
    assert_eq!(intervals.reconstruct(owner, local).unwrap(), u64::MAX - 1);
    assert!(intervals.reconstruct(owner, u64::MAX).is_err());
}

#[test]
fn bitmap_owner_intervals_fit_indivisible_orbits_in_physical_rank_order() {
    let fitted = BitmapOwnerIntervals::fit_orbits(8, 6, &[7, 29, 29]).unwrap();
    assert_eq!(fitted.ends(), &[6, 30, 48]);
    let agreed = BitmapOwnerIntervals::from_orbit_aligned_ends(8, 6, vec![6, 30, 48]).unwrap();
    assert_eq!(fitted.digest(), agreed.digest());
    for orbit in 0..8 {
        let first = orbit * 6;
        let (owner, _) = fitted.locate(first).unwrap();
        for rank in first..first + 6 {
            let (phase_owner, local) = agreed.locate(rank).unwrap();
            assert_eq!(phase_owner, owner);
            assert_eq!(agreed.reconstruct(owner, local), Ok(rank));
        }
    }

    assert!(BitmapOwnerIntervals::fit(18, &[11, 7]).is_ok());
    assert_eq!(
        BitmapOwnerIntervals::fit_orbits(3, 6, &[11, 7]),
        Err("BITMAP_OWNER_INTERVAL_CAPACITY")
    );
    assert_eq!(
        BitmapOwnerIntervals::fit_orbits(1, 6, &[12, 12]),
        Err("BITMAP_OWNER_INTERVAL_SHAPE")
    );
    assert_eq!(
        BitmapOwnerIntervals::from_orbit_aligned_ends(8, 6, vec![7, 30, 48]),
        Err("BITMAP_OWNER_ORBIT_ALIGNMENT")
    );
    assert!(BitmapOwnerIntervals::from_orbit_aligned_ends(8, 6, vec![6, 6, 48]).is_err());
}

#[test]
fn bitmap_owner_orbit_intervals_check_wide_phase_rows() {
    let orbit_count = u64::MAX / 2;
    let fitted = BitmapOwnerIntervals::fit_orbits(orbit_count, 2, &[2, u64::MAX]).unwrap();
    assert_eq!(fitted.ends(), &[2, u64::MAX - 1]);
    let last = u64::MAX - 2;
    let (owner, local) = fitted.locate(last).unwrap();
    assert_eq!((owner, local), (1, last - 2));
    assert_eq!(fitted.reconstruct(owner, local), Ok(last));
    assert_eq!(
        BitmapOwnerIntervals::fit_orbits(orbit_count + 1, 2, &[2, u64::MAX]),
        Err("BITMAP_OWNER_INTERVAL_OVERFLOW")
    );
    assert_eq!(
        BitmapOwnerIntervals::fit_orbits(8, 0, &[u64::MAX]),
        Err("BITMAP_OWNER_ORBIT_PHASE_COUNT")
    );
}

/// A range-preserving permutation of exact IDs for optional bitmap ownership.
/// Full world*page stripes are rotated; the final incomplete stripe keeps the
/// cyclic layout. Thus the bitmap's size and rank-local lengths do not change.
#[derive(Clone, Copy, Debug)]
pub struct BitmapPageMap {
    total: u64,
    world: u32,
    page: u32,
    boundary: u64,
}
impl BitmapPageMap {
    pub fn new(total: u64, world: u32, page: u32) -> Result<Self, &'static str> {
        if total == 0
            || world == 0
            || world > 128
            || page > (1 << 20)
            || (page != 0 && !page.is_power_of_two())
        {
            return Err("BITMAP_PAGE_MAP_RANGE");
        }
        let boundary = if page == 0 {
            0
        } else {
            let stripe = u64::from(page) * u64::from(world);
            total - total % stripe
        };
        Ok(Self {
            total,
            world,
            page,
            boundary,
        })
    }
    pub fn boundary(self) -> u64 {
        self.boundary
    }
    fn rotation(stripe: u64, world: u32) -> u64 {
        let mut x = stripe;
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58476d1ce4e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d049bb133111eb);
        (x ^ (x >> 31)) % u64::from(world)
    }
    pub fn map(self, rank: u64) -> Result<u64, &'static str> {
        if rank >= self.total {
            return Err("BITMAP_RANK_RANGE");
        }
        if rank >= self.boundary {
            return Ok(rank);
        }
        let page = u64::from(self.page);
        let world = u64::from(self.world);
        let p = rank / page;
        let stripe = p / world;
        let slot = p % world;
        let owner = (slot + Self::rotation(stripe, self.world)) % world;
        let local = stripe
            .checked_mul(page)
            .and_then(|v| v.checked_add(rank % page))
            .ok_or("BITMAP_PAGE_MAP_OVERFLOW")?;
        local
            .checked_mul(world)
            .and_then(|v| v.checked_add(owner))
            .filter(|&v| v < self.boundary)
            .ok_or("BITMAP_PAGE_MAP_OVERFLOW")
    }
    pub fn unmap(self, mapped: u64) -> Result<u64, &'static str> {
        if mapped >= self.total {
            return Err("BITMAP_RANK_RANGE");
        }
        if mapped >= self.boundary {
            return Ok(mapped);
        }
        let page = u64::from(self.page);
        let world = u64::from(self.world);
        let owner = mapped % world;
        let local = mapped / world;
        let stripe = local / page;
        let slot = (owner + world - Self::rotation(stripe, self.world)) % world;
        stripe
            .checked_mul(world)
            .and_then(|v| v.checked_add(slot))
            .and_then(|v| v.checked_mul(page))
            .and_then(|v| v.checked_add(local % page))
            .filter(|&v| v < self.boundary)
            .ok_or("BITMAP_PAGE_MAP_OVERFLOW")
    }
}

#[cfg(test)]
mod page_map_tests {
    use super::{BitmapPageMap, BitmapPartition};
    #[test]
    fn page_map_is_a_bijection_with_a_cyclic_short_tail() {
        for world in [1u32, 3, 5, 7, 8] {
            for page in [0u32, 1, 2, 8, 32, 64] {
                for total in 1..=129u64 {
                    let map = BitmapPageMap::new(total, world, page).unwrap();
                    let partition = BitmapPartition::new(total, world).unwrap();
                    let mut seen = vec![false; total as usize];
                    for rank in 0..total {
                        let mapped = map.map(rank).unwrap();
                        assert!(mapped < total);
                        assert!(!seen[mapped as usize]);
                        seen[mapped as usize] = true;
                        assert_eq!(map.unmap(mapped).unwrap(), rank);
                        let (owner, local) = partition.locate(mapped).unwrap();
                        assert_eq!(partition.reconstruct(owner, local).unwrap(), mapped);
                    }
                    assert!(seen.into_iter().all(|v| v));
                }
            }
        }
    }
    #[test]
    fn page_map_handles_large_arithmetic_without_wrapping() {
        for world in [1u32, 3, 5, 7, 8, 127, 128] {
            for page in [0u32, 1, 8, 32, 64, 256, 1048576] {
                for total in [1u64, 1000, 1u64 << 32, (1u64 << 63) + 137, u64::MAX] {
                    let map = BitmapPageMap::new(total, world, page).unwrap();
                    for rank in [0, total / 2, total - 1] {
                        let mapped = map.map(rank).unwrap();
                        assert!(mapped < total);
                        assert_eq!(map.unmap(mapped).unwrap(), rank);
                    }
                }
            }
        }
        assert!(BitmapPageMap::new(4, 8, 3).is_err());
        assert!(BitmapPageMap::new(4, 8, 1 << 21).is_err());
        assert!(BitmapPageMap::new(4, 0, 1).is_err());
    }
}

#[cfg(test)]
mod position_orbit_tests {
    use super::{mixed_predecessor_peers, xor_span, BitmapPartition, PositionOrbitDomain};

    #[test]
    fn mixed_pull_partitions_match_words_and_track_uneven_owners_in_physical_order() {
        let partition = BitmapPartition::new(243, 8).unwrap();
        assert!(partition.has_equal_nonempty_word_slices());
        assert!(BitmapPartition::new(512, 8)
            .unwrap()
            .has_equal_nonempty_word_slices());
        assert!(!BitmapPartition::new(513, 8)
            .unwrap()
            .has_equal_nonempty_word_slices());
        assert!(!BitmapPartition::new(7, 8)
            .unwrap()
            .has_equal_nonempty_word_slices());

        // The start was owned by logical rank 7 before its move to rank 0.
        let owners = [7, 1, 2, 3, 4, 5, 6, 0];
        let visited = [30, 30, 31, 30, 30, 30, 29, 31];
        assert_eq!(
            partition.unseen_by_rank(&owners, &visited).unwrap(),
            [0, 1, 0, 0, 0, 0, 1, 0]
        );
        let mut invalid = visited;
        invalid[0] += 1;
        assert!(partition.unseen_by_rank(&owners, &invalid).is_err());
    }

    #[test]
    fn mixed_predecessor_peers_match_exact_edges_and_their_reciprocals() {
        let start = [0, 0, 1, 0, 0, 0, 0, 0, 1];
        let generators = vec![
            vec![1, 2, 0, 3, 4, 5, 6, 7, 8],
            vec![0, 1, 2, 4, 5, 6, 7, 8, 3],
            vec![1, 2, 0, 4, 5, 6, 7, 8, 3],
        ];
        let domain = PositionOrbitDomain::new(&start, &generators).unwrap();
        let predecessors = domain.predecessor_transition_program(&generators).unwrap();
        assert_eq!(
            mixed_predecessor_peers(&predecessors, 3, 6),
            Some((2, vec![1, 5]))
        );
        for world in [1u32, 2, 3, 6, 9, 18, 127, 128] {
            let modulus = u64::from(world);
            let mut remote_moves = 0;
            let mut expected = std::collections::BTreeSet::new();
            for generator in &generators {
                let mut crosses = false;
                for source in 0..domain.size() {
                    let parent = domain.unrank(source).unwrap();
                    let child: Vec<_> = generator.iter().map(|&p| parent[p as usize]).collect();
                    let target = domain.rank(&child).unwrap();
                    let delta = (source % modulus + modulus - target % modulus) % modulus;
                    if delta != 0 {
                        crosses = true;
                        expected.extend([delta as u32, (modulus - delta) as u32]);
                    }
                }
                remote_moves += u32::from(crosses);
            }
            assert_eq!(
                mixed_predecessor_peers(&predecessors, generators.len() as u32, world),
                Some((remote_moves, expected.into_iter().collect::<Vec<_>>()))
            );
        }
    }

    #[test]
    fn mixed_rank_program_matches_permutations_on_every_product_digit() {
        let start = [1, 0, 0, -1, 2, 3, 5, 4];
        let generators = vec![
            vec![1, 2, 0, 4, 5, 3, 7, 6],
            vec![0, 1, 2, 5, 4, 3, 6, 7],
            vec![0, 1, 2, 3, 4, 5, 6, 7],
        ];
        let domain = PositionOrbitDomain::new(&start, &generators).unwrap();
        assert_eq!(domain.size(), 36);
        assert!(domain.xor_generator_masks(&generators).is_none());
        let program = domain.rank_transition_program(&generators).unwrap();
        let predecessors = domain.predecessor_transition_program(&generators).unwrap();
        for parent in 0..domain.size() {
            let state = domain.unrank(parent).unwrap();
            for (index, generator) in generators.iter().enumerate() {
                let mut child = parent;
                for op in
                    program[program[index] as usize..program[index + 1] as usize].chunks_exact(3)
                {
                    let digit = (parent / op[0]) % op[1];
                    child = child - digit * op[0] + program[(op[2] + digit) as usize] * op[0];
                }
                let reference: Vec<_> = generator.iter().map(|&p| state[p as usize]).collect();
                assert_eq!(child, domain.rank(&reference).unwrap());
                let mut recovered = child;
                let ops =
                    &predecessors[predecessors[index] as usize..predecessors[index + 1] as usize];
                for op in ops.chunks_exact(3) {
                    let digit = (child / op[0]) % op[1];
                    recovered =
                        recovered - digit * op[0] + predecessors[(op[2] + digit) as usize] * op[0];
                }
                assert_eq!(recovered, parent);
            }
        }
        let wide = [0, 1, 2, 3, 4, 5, 6, 7];
        let cycle = vec![vec![1, 2, 3, 4, 5, 6, 7, 0]];
        assert!(PositionOrbitDomain::new(&wide, &cycle)
            .unwrap()
            .rank_transition_program(&cycle)
            .is_none());
    }

    fn check_closed(start: Vec<i64>, gens: Vec<Vec<u32>>, expected: u64) {
        let d = PositionOrbitDomain::new(&start, &gens).unwrap();
        assert_eq!(d.size(), expected);
        let mut seen = std::collections::BTreeSet::new();
        for rank in 0..d.size() {
            let state = d.unrank(rank).unwrap();
            assert!(seen.insert(state.clone()));
            assert_eq!(d.rank(&state).unwrap(), rank);
            for g in &gens {
                let child: Vec<_> = g.iter().map(|&i| state[i as usize]).collect();
                let child_rank = d.rank(&child).unwrap();
                assert_eq!(d.unrank(child_rank).unwrap(), child);
            }
        }
        assert_eq!(seen.len() as u64, expected);
        assert!(d.unrank(expected).is_err());
    }
    // Decode the flat descriptor independently of the domain's rank method;
    // this checks the exact metadata read by the CUDA product-domain path.
    fn metadata_rank(d: &PositionOrbitDomain, state: &[i64]) -> u64 {
        let (symbols, meta, kind) = d.device_layout();
        assert!(kind & 0x8000_0000 != 0);
        let components = (kind & 0x7fff_ffff) as usize;
        let mut value = 0u128;
        for i in 0..components {
            let m = &meta[i * 7..i * 7 + 7];
            let n = m[0] as usize;
            let count = m[1] as usize;
            let positions = &meta[m[2] as usize..m[2] as usize + n];
            if m[1] & 0x8000_0000 != 0 {
                let period = (m[1] & 0x7fff_ffff) as usize;
                assert!(period > 0 && period <= n && n % period == 0);
                assert_eq!(m[4], 0);
                assert_eq!(u64::from(m[5]) | (u64::from(m[6]) << 32), period as u64);
                let seed = &symbols[m[3] as usize..m[3] as usize + n];
                let phase = (0..period)
                    .find(|&phase| {
                        positions
                            .iter()
                            .enumerate()
                            .all(|(i, &p)| state[p as usize] == seed[(i + phase) % n])
                    })
                    .unwrap();
                value = value * period as u128 + phase as u128;
                continue;
            }
            let alphabet = &symbols[m[3] as usize..m[3] as usize + count];
            let mut counts = meta[m[4] as usize..m[4] as usize + count].to_vec();
            let radix = u128::from(m[5]) | (u128::from(m[6]) << 32);
            let mut ways = radix;
            let mut digit = 0u128;
            for (j, &p) in positions.iter().enumerate() {
                let value = state[p as usize];
                let k = alphabet.binary_search(&value).unwrap();
                let smaller: u128 = counts[..k].iter().map(|&c| u128::from(c)).sum();
                digit += ways * smaller / (n - j) as u128;
                ways = ways * u128::from(counts[k]) / (n - j) as u128;
                counts[k] -= 1;
            }
            value = value * radix + digit;
        }
        value as u64
    }

    #[test]
    fn cyclic_phase_codec_keeps_exact_period_metadata_and_original_labeled_steps() {
        // A periodic signed component, an unproved S3 component, a binary
        // component and a fixed coordinate coexist in the same exact product.
        let mixed_start = vec![-5, 7, 9, -5, 7, 9, 11, 22, 33, 10, 20, 100];
        let mixed_moves = vec![
            vec![1, 2, 3, 4, 5, 0, 7, 8, 6, 9, 10, 11],
            vec![0, 1, 2, 3, 4, 5, 7, 6, 8, 10, 9, 11],
            (0..12).collect(),
            vec![1, 2, 3, 4, 5, 0, 7, 8, 6, 9, 10, 11],
        ];
        // Neither original action is a full 12-cycle. The coprime powers
        // recover a valid cyclic order, independently checked for both moves.
        let composite_start = (0..12).map(i64::from).collect::<Vec<_>>();
        let composite_moves: Vec<Vec<u32>> = [4, 3]
            .into_iter()
            .map(|shift| (0..12).map(|p| (p + shift) % 12).collect())
            .collect();
        // The ambient 64! multiset rank overflows; a closed phase rank still
        // fits. A singleton cyclic component must use the product descriptor.
        let wide_start = (0..64).map(i64::from).collect::<Vec<_>>();
        let wide_moves: Vec<Vec<u32>> = [1, 17, 0]
            .into_iter()
            .map(|shift| (0..64).map(|p| (p + shift) % 64).collect())
            .collect();
        assert!(PositionOrbitDomain::new(&wide_start, &wide_moves).is_err());
        for (start, generators, expected) in [
            (mixed_start, mixed_moves, 36),
            (composite_start, composite_moves, 12),
            (wide_start, wide_moves, 64),
        ] {
            let domain = PositionOrbitDomain::new_with_cyclic_phases(&start, &generators).unwrap();
            assert!(domain.has_cyclic_phases());
            assert_eq!(domain.size(), expected);
            assert!(domain.device_layout().2 & 0x8000_0000 != 0);
            let program = domain.rank_transition_program(&generators).unwrap();
            let predecessors = domain.predecessor_transition_program(&generators).unwrap();
            let mut unique = std::collections::BTreeSet::new();
            for rank in 0..domain.size() {
                let state = domain.unrank(rank).unwrap();
                assert!(unique.insert(state.clone()));
                assert_eq!(domain.rank(&state).unwrap(), rank);
                assert_eq!(metadata_rank(&domain, &state), rank);
                for (label, generator) in generators.iter().enumerate() {
                    let reference: Vec<_> = generator.iter().map(|&p| state[p as usize]).collect();
                    let mut target = rank;
                    for op in program[program[label] as usize..program[label + 1] as usize]
                        .chunks_exact(3)
                    {
                        let digit = rank / op[0] % op[1];
                        target = target - digit * op[0] + program[(op[2] + digit) as usize] * op[0];
                    }
                    assert_eq!(domain.unrank(target).unwrap(), reference);
                    let mut restored = target;
                    for op in predecessors
                        [predecessors[label] as usize..predecessors[label + 1] as usize]
                        .chunks_exact(3)
                    {
                        let digit = target / op[0] % op[1];
                        restored = restored - digit * op[0]
                            + predecessors[(op[2] + digit) as usize] * op[0];
                    }
                    assert_eq!(restored, rank);
                }
            }
            assert_eq!(unique.len() as u64, expected);
            assert!(domain.unrank(expected).is_err());
            let mut invalid = start.clone();
            invalid[0] = i64::MIN;
            assert!(domain.rank(&invalid).is_err());
        }
    }
    #[test]
    fn metadata_matches_exact_host_rank_and_closed_children() {
        for (start, gens) in [
            (vec![-7, 8, 10, 12, 90, 91], vec![vec![1, 0, 3, 2, 4, 5]]),
            (
                vec![1, 1, 2, 3, 3],
                vec![vec![2, 1, 0, 4, 3], vec![1, 0, 2, 3, 4]],
            ),
            (vec![0, 1, 2, 3, 4, 5, 6], vec![vec![1, 2, 0, 4, 3, 6, 5]]),
        ] {
            let d = PositionOrbitDomain::new(&start, &gens).unwrap();
            for rank in 0..d.size() {
                let state = d.unrank(rank).unwrap();
                assert_eq!(metadata_rank(&d, &state), rank);
            }
        }
    }

    #[test]
    fn weighted_ordinal_admits_nonadjacent_permutations_with_a_wide_exact_rank() {
        let start: Vec<i64> = (0..14).rev().collect();
        let rotate: Vec<u32> = (1..14).chain(std::iter::once(0)).collect();
        let mut distant: Vec<u32> = (0..14).collect();
        distant.swap(1, 10);
        let actions = [rotate, distant.clone()];
        let size = PositionOrbitDomain::weighted_ordinal(&start, &actions).unwrap();
        assert_eq!(size, 87_178_291_200);
        let domain = PositionOrbitDomain::new(&start, &actions).unwrap();
        assert_eq!(domain.rank(&start).unwrap(), size - 1);
        let child: Vec<_> = distant.iter().map(|&index| start[index as usize]).collect();
        let child_rank = domain.rank(&child).unwrap();
        assert!(child_rank > u64::from(u32::MAX));
        assert_eq!(domain.unrank(child_rank).unwrap(), child);
        assert_eq!(
            PositionOrbitDomain::weighted_ordinal(&start, &[distant]),
            Err("BITMAP_WEIGHTED_ORDINAL_REQUIRES_ONE_POSITION_ORBIT")
        );
    }

    #[test]
    fn pair_orbit_masks_match_original_generator_ids_and_exact_ranks() {
        let start = [7, 99, -3, -15, 2];
        let generators = vec![
            vec![2, 1, 0, 4, 3],
            vec![0, 1, 2, 4, 3],
            vec![0, 1, 2, 3, 4],
        ];
        let domain = PositionOrbitDomain::new(&start, &generators).unwrap();
        let masks = domain.xor_generator_masks(&generators).unwrap();
        assert_eq!(masks, [3, 1, 0]);
        for rank in 0..domain.size() {
            let state = domain.unrank(rank).unwrap();
            for (generator, mask) in generators.iter().zip(&masks) {
                let child: Vec<_> = generator
                    .iter()
                    .map(|&position| state[position as usize])
                    .collect();
                assert_eq!(domain.rank(&child).unwrap(), rank ^ mask);
            }
        }
        assert!(domain.xor_generator_masks(&[vec![1, 0, 2, 3, 4]]).is_none());
        let cycle = vec![vec![1, 2, 0]];
        let ternary = PositionOrbitDomain::new(&[0, 1, 2], &cycle).unwrap();
        assert!(ternary.xor_generator_masks(&cycle).is_none());
    }
    #[test]
    fn pair_orbit_xor_span_ignores_frozen_cycles_and_decodes_exact_states() {
        use mgbfs_core::graph_definition::{GraphAction, GraphDefinitionV2};
        use std::collections::BTreeSet;

        let start = [8, 41, -11, 41, 14, -5, 8, 41, -23, 19];
        let generators = vec![
            vec![5, 3, 4, 7, 2, 0, 6, 1, 8, 9],
            vec![5, 1, 2, 3, 4, 0, 6, 7, 9, 8],
            vec![0, 7, 4, 1, 2, 5, 6, 3, 9, 8],
            vec![0, 3, 2, 7, 4, 5, 6, 1, 8, 9],
        ];
        let domain = PositionOrbitDomain::new(&start, &generators).unwrap();
        let origin = domain.rank(&start).unwrap();
        assert_eq!((domain.size(), origin), (8, 4));
        let masks = domain.xor_generator_masks(&generators).unwrap();
        assert_eq!(masks, [6, 5, 3, 0]);
        for rank in 0..domain.size() {
            let state = domain.unrank(rank).unwrap();
            assert_eq!(domain.rank(&state).unwrap(), rank);
            for (generator, &mask) in generators.iter().zip(&masks) {
                let expected_child: Vec<_> = generator
                    .iter()
                    .map(|&position| state[position as usize])
                    .collect();
                assert_eq!(domain.unrank(rank ^ mask).unwrap(), expected_child);
            }
        }

        let mut crossing = generators[3].clone();
        crossing.swap(1, 6);
        assert!(domain.xor_generator_masks(&[crossing]).is_none());

        let basis = xor_span(&masks);
        assert_eq!(basis.len(), 2);
        let decoded: BTreeSet<_> = (0..1 << basis.len())
            .map(|code| {
                let rank = basis
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| code & (1 << index) != 0)
                    .fold(origin, |rank, (_, row)| rank ^ row);
                domain.unrank(rank).unwrap()
            })
            .collect();
        let graph = GraphDefinitionV2 {
            schema: 2,
            name: "exact XOR with a frozen cycle".into(),
            generator_names: ["AB and cycle", "AC", "BC and cycle", "cycle"]
                .map(String::from)
                .to_vec(),
            action: GraphAction::Permutation {
                degree: start.len() as u32,
                generators,
            },
            start: start.to_vec(),
            expected_max_unique_states: Some(4),
        };
        let expected: BTreeSet<_> = graph
            .exact_layers(4)
            .unwrap()
            .into_iter()
            .flatten()
            .collect();
        assert_eq!(decoded, expected);
    }
    #[test]
    fn component_product_is_closed_even_when_generators_are_coupled() {
        check_closed(vec![-7, 8, 10, 12, 90, 91], vec![vec![1, 0, 3, 2, 4, 5]], 4);
        check_closed(
            vec![1, 1, 2, 3, 3],
            vec![vec![2, 1, 0, 4, 3], vec![1, 0, 2, 3, 4]],
            3,
        );
        check_closed(vec![2, 0, 1], vec![vec![1, 0, 2], vec![0, 2, 1]], 6);
    }
    #[test]
    fn fixed_positions_shrink_s10_plus_four_domain() {
        let start: Vec<i64> = (0..14).collect();
        let mut gens = Vec::new();
        for i in 0..9 {
            let mut g: Vec<u32> = (0..14).collect();
            g.swap(i, i + 1);
            gens.push(g);
        }
        let d = PositionOrbitDomain::new(&start, &gens).unwrap();
        assert_eq!(d.size(), 3628800);
        assert_eq!(
            BitmapPartition::new(d.size(), 8)
                .unwrap()
                .owner_bytes(0)
                .unwrap(),
            56704
        );
        for rank in [0, 1, 1024, d.size() - 1] {
            let s = d.unrank(rank).unwrap();
            assert_eq!(&s[10..], &start[10..]);
            assert_eq!(d.rank(&s).unwrap(), rank);
        }
        let mut invalid = start.clone();
        invalid.swap(0, 13);
        assert!(d.rank(&invalid).is_err());
    }
    #[test]
    fn arithmetic_checks_true_domain_and_validates_generators() {
        let start: Vec<i64> = (0..21).collect();
        let identity: Vec<u32> = (0..21).collect();
        assert_eq!(
            PositionOrbitDomain::new(&start, &[identity.clone()])
                .unwrap()
                .size(),
            1
        );
        let cycle: Vec<u32> = (0..21).map(|x| (x + 1) % 21).collect();
        assert!(PositionOrbitDomain::new(&start, &[cycle]).is_err());
        let mut bad = identity.clone();
        bad[0] = bad[1];
        assert!(PositionOrbitDomain::new(&start, &[bad]).is_err());
        assert!(PositionOrbitDomain::new(&start, &[vec![99; 21]]).is_err());
    }
}
