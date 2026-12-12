//! Exact reachable row-span of translations of equal-prime cyclic phases.
//! The certificate never identifies different physical states.
use super::{ComponentDomain, PositionOrbitDomain};

pub(super) const DEVICE_CODEC: u32 = 0x0800_0000;

#[derive(Clone, Debug)]
pub(crate) struct PrimePhaseSpan {
    pub(crate) prime: u32,
    pub(crate) component_indices: Vec<usize>,
    pub(crate) pivot_columns: Vec<usize>,
    pub(crate) basis: Vec<Vec<u32>>,
    pub(crate) move_deltas: Vec<Vec<u32>>,
    size: u64,
}

fn is_prime(value: u32) -> bool {
    value > 2 && (2..).take_while(|d| d * d <= value).all(|d| value % d != 0)
}

impl PrimePhaseSpan {
    pub(super) fn compile(
        domain: &PositionOrbitDomain,
        generators: &[Vec<u32>],
    ) -> Result<Self, &'static str> {
        let mut prime = None;
        let mut component_indices = Vec::new();
        for (index, (_, component)) in domain.components.iter().enumerate() {
            if component.size() == 1 {
                continue;
            }
            let ComponentDomain::Cyclic(phase) = component else {
                return Err("BITMAP_PRIME_PHASE_REQUIRES_PURE_CYCLIC_COMPONENTS");
            };
            let period = u32::try_from(phase.size()).map_err(|_| "BITMAP_PRIME_PHASE_PERIOD")?;
            if !is_prime(period) || prime.is_some_and(|p| p != period) {
                return Err("BITMAP_PRIME_PHASE_REQUIRES_COMMON_PRIME_PERIOD");
            }
            prime = Some(period);
            component_indices.push(index);
        }
        let prime = prime.ok_or("BITMAP_PRIME_PHASE_REQUIRES_VARIABLE_COMPONENT")?;
        let vectors = Self::vectors(domain, generators, prime, &component_indices)?;
        let mut basis = vectors.clone();
        let mut pivot_columns = Vec::new();
        for column in 0..component_indices.len() {
            let row = pivot_columns.len();
            let Some(found) = (row..basis.len()).find(|&i| basis[i][column] != 0) else {
                continue;
            };
            basis.swap(row, found);
            let inverse = (1..prime)
                .find(|&value| value * basis[row][column] % prime == 1)
                .ok_or("BITMAP_PRIME_PHASE_RREF")?;
            for entry in &mut basis[row] {
                *entry = *entry * inverse % prime;
            }
            let normalized = basis[row].clone();
            for (index, other) in basis.iter_mut().enumerate() {
                if index == row {
                    continue;
                }
                let factor = other[column];
                for (entry, &pivot) in other.iter_mut().zip(&normalized) {
                    *entry = (*entry + prime - factor * pivot % prime) % prime;
                }
            }
            pivot_columns.push(column);
        }
        basis.truncate(pivot_columns.len());
        let mut size = 1u64;
        for _ in &basis {
            size = size
                .checked_mul(u64::from(prime))
                .ok_or("BITMAP_DOMAIN_OVERFLOW")?;
        }
        let move_deltas = vectors
            .iter()
            .map(|row| pivot_columns.iter().map(|&column| row[column]).collect())
            .collect();
        Ok(Self {
            prime,
            component_indices,
            pivot_columns,
            basis,
            move_deltas,
            size,
        })
    }

    fn vectors(
        domain: &PositionOrbitDomain,
        generators: &[Vec<u32>],
        prime: u32,
        component_indices: &[usize],
    ) -> Result<Vec<Vec<u32>>, &'static str> {
        generators
            .iter()
            .map(|action| {
                if action.len() != domain.elements {
                    return Err("BITMAP_ORBIT_GENERATOR");
                }
                component_indices
                    .iter()
                    .map(|&index| {
                        let (positions, component) = &domain.components[index];
                        let ComponentDomain::Cyclic(phase) = component else {
                            return Err("BITMAP_PRIME_PHASE_REQUIRES_PURE_CYCLIC_COMPONENTS");
                        };
                        let shift = positions
                            .iter()
                            .position(|&p| p == action[positions[0] as usize])
                            .ok_or("BITMAP_ORBIT_GENERATOR")?;
                        if positions.iter().enumerate().any(|(i, &p)| {
                            action[p as usize] != positions[(i + shift) % positions.len()]
                        }) {
                            return Err("BITMAP_PRIME_PHASE_REQUIRES_TRANSLATIONS");
                        }
                        if phase.size() != u64::from(prime) {
                            return Err("BITMAP_PRIME_PHASE_PERIOD");
                        }
                        Ok(shift as u32 % prime)
                    })
                    .collect()
            })
            .collect()
    }

    pub(crate) fn size(&self) -> u64 {
        self.size
    }

    pub(super) fn encode(&self, phases: &[u32]) -> Result<u64, &'static str> {
        if phases.len() != self.component_indices.len() || phases.iter().any(|&v| v >= self.prime) {
            return Err("BITMAP_STATE_OUTSIDE_PRIME_PHASE_SPAN");
        }
        let mut rank = 0u64;
        let mut stride = 1u64;
        for &column in &self.pivot_columns {
            rank = rank
                .checked_add(u64::from(phases[column]) * stride)
                .ok_or("BITMAP_DOMAIN_OVERFLOW")?;
            stride = stride
                .checked_mul(u64::from(self.prime))
                .ok_or("BITMAP_DOMAIN_OVERFLOW")?;
        }
        if self.decode(rank)? != phases {
            return Err("BITMAP_STATE_OUTSIDE_PRIME_PHASE_SPAN");
        }
        Ok(rank)
    }

    pub(super) fn decode(&self, mut rank: u64) -> Result<Vec<u32>, &'static str> {
        if rank >= self.size {
            return Err("BITMAP_RANK_RANGE");
        }
        let mut phases = vec![0; self.component_indices.len()];
        for row in &self.basis {
            let digit = (rank % u64::from(self.prime)) as u32;
            rank /= u64::from(self.prime);
            for (phase, &value) in phases.iter_mut().zip(row) {
                *phase = (*phase + digit * value) % self.prime;
            }
        }
        Ok(phases)
    }

    /// Existing bounded mixed-digit ABI; modular digits never carry.
    pub(super) fn transition_program(
        &self,
        domain: &PositionOrbitDomain,
        generators: &[Vec<u32>],
    ) -> Option<Vec<u64>> {
        const LIMIT: usize = 8192;
        let vectors =
            Self::vectors(domain, generators, self.prime, &self.component_indices).ok()?;
        let headers = generators.len().checked_add(1)?;
        if headers > LIMIT {
            return None;
        }
        let mut program = vec![0; headers];
        let mut tables = Vec::new();
        let mut patches = Vec::new();
        let mut offsets = std::collections::BTreeMap::new();
        for (label, vector) in vectors.iter().enumerate() {
            program[label] = program.len() as u64;
            let mut stride = 1u64;
            for &column in &self.pivot_columns {
                let delta = vector[column];
                if delta != 0 {
                    let offset = if let Some(&offset) = offsets.get(&delta) {
                        offset
                    } else {
                        if program.len() + tables.len() + self.prime as usize + 3 > LIMIT {
                            return None;
                        }
                        let offset = tables.len();
                        tables.extend(
                            (0..self.prime).map(|digit| u64::from((digit + delta) % self.prime)),
                        );
                        offsets.insert(delta, offset);
                        offset
                    };
                    program.extend([stride, u64::from(self.prime), 0]);
                    patches.push((program.len() - 1, offset));
                    if program.len() + tables.len() > LIMIT {
                        return None;
                    }
                }
                stride = stride.checked_mul(u64::from(self.prime))?;
            }
        }
        program[generators.len()] = program.len() as u64;
        let base = program.len();
        for (address, offset) in patches {
            program[address] = (base + offset) as u64;
        }
        program.extend(tables);
        Some(program)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet, VecDeque};

    fn fixture(p: usize, repeated: bool) -> (Vec<i64>, Vec<Vec<u32>>) {
        let length = p * if repeated { 2 } else { 1 };
        let mut start = Vec::new();
        for component in 0..3 {
            for i in 0..length {
                let value = 100 + (component * 17 + i % p) as i64;
                start.push(if component % 2 == 0 { -value } else { value });
            }
        }
        // Original duplicate labels and a self-loop are deliberately retained.
        let vectors = [[1, 1, 0], [0, 1, 1], [1, 1, 0], [0, 0, 0]];
        let actions = vectors
            .into_iter()
            .map(|vector| {
                (0..start.len())
                    .map(|position| {
                        let block = position / length;
                        (block * length + (position % length + vector[block]) % length) as u32
                    })
                    .collect()
            })
            .collect();
        (start, actions)
    }

    fn apply(program: &[u64], label: usize, rank: u64) -> u64 {
        let mut result = rank;
        for op in program[program[label] as usize..program[label + 1] as usize].chunks_exact(3) {
            let digit = rank / op[0] % op[1];
            result = result - digit * op[0] + program[op[2] as usize + digit as usize] * op[0];
        }
        result
    }

    // Independent flat-ABI reader; no PositionOrbitDomain rank/unrank call.
    fn decode_metadata(domain: &PositionOrbitDomain, mut code: u64) -> Vec<i64> {
        let (symbols, meta, kind) = domain.device_layout();
        assert_eq!(kind, DEVICE_CODEC);
        let (p, m, r, count, offset) = (
            meta[0],
            meta[1] as usize,
            meta[2] as usize,
            meta[3] as usize,
            meta[4] as usize,
        );
        assert_eq!(offset, 5 + r + r * m + m);
        let mut phases = vec![0; m];
        for i in 0..r {
            let digit = (code % u64::from(p)) as u32;
            code /= u64::from(p);
            for j in 0..m {
                phases[j] = (phases[j] + digit * meta[5 + r + i * m + j]) % p;
            }
        }
        assert_eq!(code, 0);
        let mut digits = vec![0; count];
        for j in 0..m {
            digits[meta[5 + r + r * m + j] as usize] = phases[j];
        }
        let descriptors = &meta[offset..];
        let mut state = vec![0; domain.elements];
        for (i, &phase) in digits.iter().enumerate() {
            let descriptor = &descriptors[i * 7..i * 7 + 7];
            let length = descriptor[0] as usize;
            for j in 0..length {
                let position = descriptors[descriptor[2] as usize + j] as usize;
                state[position] = if descriptor[1] & 0x8000_0000 != 0 {
                    symbols[descriptor[3] as usize + (j + phase as usize) % length]
                } else {
                    assert_eq!(
                        u64::from(descriptor[5]) | (u64::from(descriptor[6]) << 32),
                        1
                    );
                    symbols[descriptor[3] as usize]
                };
            }
        }
        state
    }

    #[test]
    fn dependent_prime_phases_preserve_exact_states_layers_labels_and_device_abi() {
        for (p, repeated) in [(3, false), (3, true), (5, true), (7, false)] {
            let (mut start, mut actions) = fixture(p, repeated);
            // A fixed signed coordinate is allowed and must survive decode.
            for action in &mut actions {
                action.push(start.len() as u32);
            }
            start.push(-9999);
            let product = PositionOrbitDomain::new_with_cyclic_phases(&start, &actions).unwrap();
            let domain = PositionOrbitDomain::new_with_prime_phases(&start, &actions).unwrap();
            let span = domain.prime_phase_span().unwrap();
            assert_eq!(product.size(), (p as u64).pow(3));
            assert_eq!(domain.size(), (p as u64).pow(2));
            assert_eq!(span.pivot_columns, [0, 1]);
            assert_eq!(span.basis, [vec![1, 0, p as u32 - 1], vec![0, 1, 1]]);
            assert_eq!(
                span.move_deltas,
                [vec![1, 1], vec![0, 1], vec![1, 1], vec![0, 0]]
            );
            let forward = domain.rank_transition_program(&actions).unwrap();
            let inverse = domain.predecessor_transition_program(&actions).unwrap();
            assert!(forward.len() > actions.len());
            let mut queue = VecDeque::from([start.clone()]);
            let mut distances = BTreeMap::from([(start.clone(), 0usize)]);
            while let Some(state) = queue.pop_front() {
                let depth = distances[&state];
                for action in &actions {
                    let child: Vec<_> = action
                        .iter()
                        .map(|&position| state[position as usize])
                        .collect();
                    if !distances.contains_key(&child) {
                        distances.insert(child.clone(), depth + 1);
                        queue.push_back(child);
                    }
                }
            }
            assert_eq!(distances.len() as u64, domain.size());
            let mut decoded = BTreeSet::new();
            let mut layer_sizes = BTreeMap::<usize, usize>::new();
            for rank in 0..domain.size() {
                let state = domain.unrank(rank).unwrap();
                assert_eq!(decode_metadata(&domain, rank), state);
                assert_eq!(domain.rank(&state).unwrap(), rank);
                *layer_sizes.entry(distances[&state]).or_default() += 1;
                for (label, action) in actions.iter().enumerate() {
                    let child: Vec<_> = action
                        .iter()
                        .map(|&position| state[position as usize])
                        .collect();
                    let target = domain.rank(&child).unwrap();
                    assert_eq!(apply(&forward, label, rank), target);
                    assert_eq!(apply(&inverse, label, target), rank);
                }
                decoded.insert(state);
            }
            assert_eq!(decoded, distances.into_keys().collect());
            assert_eq!(layer_sizes.values().sum::<usize>() as u64, domain.size());
            assert_eq!(
                domain.rank(&product.unrank(1).unwrap()),
                Err("BITMAP_STATE_OUTSIDE_PRIME_PHASE_SPAN")
            );
        }
    }

    #[test]
    fn equal_size_one_marker_cycle_is_certified_but_ordinary_defaults_stay_unchanged() {
        let start = [-5, -5, 9, 100];
        let actions = [vec![1, 2, 0, 3], vec![0, 1, 2, 3]];
        let ordinary = PositionOrbitDomain::new_with_cyclic_phases(&start, &actions).unwrap();
        assert!(!ordinary.has_cyclic_phases());
        let prime = PositionOrbitDomain::new_with_prime_phases(&start, &actions).unwrap();
        assert_eq!(ordinary.size(), 3);
        assert_eq!(prime.size(), 3);
        assert_eq!(prime.device_layout().2, DEVICE_CODEC);
        for rank in 0..prime.size() {
            let state = prime.unrank(rank).unwrap();
            assert_eq!(prime.rank(&state).unwrap(), rank);
            assert_eq!(decode_metadata(&prime, rank), state);
        }
        let composite = [vec![1, 2, 3, 0]];
        assert!(PositionOrbitDomain::new_with_prime_phases(&[0, 1, 2, 3], &composite).is_err());
        let nonabelian = [vec![1, 2, 0], vec![1, 0, 2]];
        assert!(PositionOrbitDomain::new_with_prime_phases(&[0, 1, 2], &nonabelian).is_err());
        assert!(PositionOrbitDomain::new(&[0, 1, 2], &nonabelian).is_ok());
    }
}
