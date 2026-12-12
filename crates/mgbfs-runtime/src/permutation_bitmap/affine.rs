//! Bounded, exact invariant affine hulls. A hull is not an orbit certificate.
use super::{cyclic::CyclicPhase, permutation_position_roots};
use mgbfs_core::graph_definition::{GraphAction, GraphDefinitionV2};
use std::collections::{BTreeMap, VecDeque};

pub(crate) const DEVICE_CODEC: u32 = 0x0400_0000;
pub(crate) const LAYOUT_DEVICE_CODEC: u32 = 0x0200_0000;
pub(crate) const PROGRAM_TAG: u64 = u64::MAX;
#[path = "affine_layout.rs"]
mod layout;
// Ambient physical width is independent of the compressed scalar rank width.
const MAX_WIDTH: usize = 256;
const MAX_WORK: usize = 2_000_000;
const MAX_PROGRAM: usize = 8192;

#[derive(Clone, Debug)]
enum Physical {
    Canonical,
    Alphabet(Vec<i64>),
    Phases {
        start: Vec<i64>,
        components: Vec<(Vec<u32>, CyclicPhase)>,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct AffineRank {
    pub(crate) prime: u32,
    pub(crate) origin: Vec<u32>,
    pub(crate) pivot_columns: Vec<usize>,
    pub(crate) basis: Vec<Vec<u32>>,
    pub(crate) move_linear: Vec<Vec<Vec<u32>>>,
    pub(crate) move_deltas: Vec<Vec<u32>>,
    physical: Physical,
    size: u64,
    layout: Option<layout::Layout>,
}

struct Budget(usize);
impl Budget {
    fn charge(&mut self, work: usize) -> Result<(), &'static str> {
        self.0 = self
            .0
            .checked_sub(work)
            .ok_or("BITMAP_AFFINE_COMPILE_WORK_LIMIT")?;
        Ok(())
    }
}
fn is_prime(p: u32) -> bool {
    p >= 2
        && p < 1 << 31
        && (2..)
            .take_while(|d| u64::from(*d) * u64::from(*d) <= u64::from(p))
            .all(|d| p % d != 0)
}
fn addmul(a: u32, b: u32, c: u32, p: u32) -> u32 {
    ((u64::from(a) + u64::from(b) * u64::from(c)) % u64::from(p)) as u32
}
fn matvec(
    a: &[Vec<u32>],
    x: &[u32],
    p: u32,
    budget: &mut Budget,
) -> Result<Vec<u32>, &'static str> {
    budget.charge(
        a.len()
            .checked_mul(x.len())
            .ok_or("BITMAP_AFFINE_COMPILE_WORK_LIMIT")?,
    )?;
    Ok(a.iter()
        .map(|row| {
            row.iter()
                .zip(x)
                .fold(0, |sum, (&a, &b)| addmul(sum, a, b, p))
        })
        .collect())
}
fn insert(
    rows: &mut BTreeMap<usize, Vec<u32>>,
    pending: &mut VecDeque<Vec<u32>>,
    mut x: Vec<u32>,
    p: u32,
    budget: &mut Budget,
) -> Result<(), &'static str> {
    for (&pivot, row) in rows.iter() {
        let coefficient = x[pivot];
        if coefficient != 0 {
            budget.charge(x.len())?;
            for (value, &basis) in x.iter_mut().zip(row) {
                *value = addmul(*value, p - coefficient, basis, p);
            }
        }
    }
    let Some(pivot) = x.iter().position(|&v| v != 0) else {
        return Ok(());
    };
    budget.charge(x.len())?;
    // Fermat exponentiation avoids an O(p) inverse search for large primes.
    let (mut value, mut power, mut inverse) = (u64::from(x[pivot]), p - 2, 1u64);
    while power != 0 {
        if power & 1 != 0 {
            inverse = inverse * value % u64::from(p);
        }
        value = value * value % u64::from(p);
        power >>= 1;
    }
    for value in &mut x {
        *value = (u64::from(*value) * inverse % u64::from(p)) as u32;
    }
    for row in rows.values_mut() {
        let coefficient = row[pivot];
        if coefficient != 0 {
            budget.charge(x.len())?;
            for (value, &basis) in row.iter_mut().zip(&x) {
                *value = addmul(*value, p - coefficient, basis, p);
            }
        }
    }
    // Queue an immutable residual, not an RREF row later changed by insertion.
    pending.push_back(x.clone());
    rows.insert(pivot, x);
    Ok(())
}

impl AffineRank {
    pub(crate) fn requested() -> Result<Option<&'static str>, &'static str> {
        match std::env::var("MGBFS_DENSE_AFFINE_COORDINATES").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("0") => Ok(None),
            Ok("matrix") => Ok(Some("matrix")),
            Ok("cyclic") => Ok(Some("cyclic")),
            Ok("permutation") => Ok(Some("permutation")),
            _ => Err("BITMAP_AFFINE_ADAPTER_INVALID"),
        }
    }
    pub(crate) fn compile(graph: &GraphDefinitionV2, adapter: &str) -> Result<Self, &'static str> {
        let width = graph.start.len();
        if !(1..=MAX_WIDTH).contains(&width) || graph.generator_names.is_empty() {
            return Err("BITMAP_AFFINE_DIMENSION_LIMIT");
        }
        let mut budget = Budget(MAX_WORK);
        let (p, origin, maps, translations, physical) = match (&graph.action, adapter) {
            (
                GraphAction::Matrix {
                    rows,
                    cols,
                    generators,
                },
                "matrix",
            ) => {
                let p = generators
                    .first()
                    .ok_or("BITMAP_AFFINE_GENERATOR_SHAPE")?
                    .modulo;
                if !is_prime(p)
                    || generators.iter().any(|g| g.modulo != p)
                    || graph.start.iter().any(|&v| v < 0 || v >= i64::from(p))
                {
                    return Err("BITMAP_AFFINE_MATRIX_CANONICAL_PRIME");
                }
                let (rows, cols) = (*rows as usize, *cols as usize);
                if rows.checked_mul(cols) != Some(width) {
                    return Err("BITMAP_AFFINE_GENERATOR_SHAPE");
                }
                budget.charge(width * width * generators.len())?;
                let mut maps = Vec::new();
                for g in generators {
                    if g.matrix.len() != rows * rows
                        || (p != 2
                            && g.matrix.chunks_exact(rows).any(|row| {
                                row.iter()
                                    .try_fold(0u128, |s, &v| {
                                        s.checked_add(u128::from(v.unsigned_abs()))
                                    })
                                    .and_then(|s| s.checked_mul(u128::from(p - 1)))
                                    .map_or(true, |v| v > i64::MAX as u128)
                            }))
                    {
                        return Err("BITMAP_AFFINE_MATRIX_WRAP_PROOF");
                    }
                    maps.push(
                        (0..width)
                            .map(|target| {
                                (0..width)
                                    .map(|source| {
                                        if target % cols == source % cols {
                                            g.matrix[(target / cols) * rows + source / cols]
                                                .rem_euclid(i64::from(p))
                                                as u32
                                        } else {
                                            0
                                        }
                                    })
                                    .collect()
                            })
                            .collect(),
                    );
                }
                (
                    p,
                    graph.start.iter().map(|&v| v as u32).collect(),
                    maps,
                    vec![vec![0; width]; generators.len()],
                    Physical::Canonical,
                )
            }
            (GraphAction::Permutation { generators, .. }, "permutation") => {
                permutation_position_roots(width, generators)?;
                let mut symbols = graph.start.clone();
                symbols.sort_unstable();
                symbols.dedup();
                let mut p = symbols.len().max(2) as u32;
                while !is_prime(p) {
                    p += 1;
                }
                budget.charge(width * width * generators.len())?;
                let maps = generators
                    .iter()
                    .map(|g| {
                        (0..width)
                            .map(|i| (0..width).map(|j| u32::from(g[i] as usize == j)).collect())
                            .collect()
                    })
                    .collect();
                let origin = graph
                    .start
                    .iter()
                    .map(|v| symbols.binary_search(v).unwrap() as u32)
                    .collect();
                (
                    p,
                    origin,
                    maps,
                    vec![vec![0; width]; generators.len()],
                    Physical::Alphabet(symbols),
                )
            }
            (GraphAction::Permutation { generators, .. }, "cyclic") => {
                let mut groups = BTreeMap::<usize, Vec<u32>>::new();
                for (i, root) in permutation_position_roots(width, generators)?
                    .into_iter()
                    .enumerate()
                {
                    groups.entry(root).or_default().push(i as u32);
                }
                let mut blocks: Vec<_> = groups.into_values().collect();
                blocks.sort_by_key(|v| v[0]);
                let mut p = None;
                let mut components = Vec::new();
                let mut tables = vec![Vec::new(); generators.len()];
                for block in blocks {
                    if block
                        .iter()
                        .all(|&i| graph.start[i as usize] == graph.start[block[0] as usize])
                    {
                        continue;
                    }
                    let (order, phase) = CyclicPhase::candidate(&block, &graph.start, generators)
                        .ok_or("BITMAP_AFFINE_CYCLIC_ORDER")?;
                    let period = phase.size() as u32;
                    if !is_prime(period) || p.is_some_and(|p| p != period) {
                        return Err("BITMAP_AFFINE_COMMON_PRIME_PERIOD");
                    }
                    p = Some(period);
                    for (g, table) in generators.iter().zip(&mut tables) {
                        let sources: Vec<_> = order
                            .iter()
                            .map(|&i| {
                                order
                                    .iter()
                                    .position(|&j| j == g[i as usize])
                                    .ok_or("BITMAP_AFFINE_CYCLIC_ACTION")
                            })
                            .collect::<Result<_, _>>()?;
                        let mut local = Vec::new();
                        for digit in 0..u64::from(period) {
                            budget.charge(order.len())?;
                            let values = phase.unrank(digit)?;
                            let child: Vec<_> = sources.iter().map(|&i| values[i]).collect();
                            local.push(phase.rank(&child)? as u32);
                        }
                        let (offset, scale) = (local[0], (local[1] + period - local[0]) % period);
                        if local
                            .iter()
                            .enumerate()
                            .any(|(i, &v)| v != addmul(offset, scale, i as u32, period))
                        {
                            return Err("BITMAP_AFFINE_NONAFFINE_LOCAL_ACTION");
                        }
                        table.push((scale, offset));
                    }
                    components.push((order, phase));
                }
                let p = p.ok_or("BITMAP_AFFINE_VARIABLE_COMPONENT_REQUIRED")?;
                let m = components.len();
                let maps = tables
                    .iter()
                    .map(|tables| {
                        (0..m)
                            .map(|i| {
                                (0..m)
                                    .map(|j| if i == j { tables[i].0 } else { 0 })
                                    .collect()
                            })
                            .collect()
                    })
                    .collect();
                let translations = tables
                    .iter()
                    .map(|tables| tables.iter().map(|&(_, offset)| offset).collect())
                    .collect();
                (
                    p,
                    vec![0; m],
                    maps,
                    translations,
                    Physical::Phases {
                        start: graph.start.clone(),
                        components,
                    },
                )
            }
            _ => return Err("BITMAP_AFFINE_ADAPTER_ACTION_MISMATCH"),
        };
        Self::lower(p, origin, maps, translations, physical, &mut budget)
    }
    fn lower(
        p: u32,
        origin: Vec<u32>,
        maps: Vec<Vec<Vec<u32>>>,
        translations: Vec<Vec<u32>>,
        physical: Physical,
        budget: &mut Budget,
    ) -> Result<Self, &'static str> {
        let width = origin.len();
        let mut rows = BTreeMap::new();
        let mut pending = VecDeque::new();
        let mut displacements = Vec::new();
        for (map, translation) in maps.iter().zip(&translations) {
            let image = matvec(map, &origin, p, budget)?;
            let displacement: Vec<_> = image
                .iter()
                .zip(translation)
                .zip(&origin)
                .map(|((&a, &b), &o)| {
                    ((u64::from(a) + u64::from(b) + u64::from(p) - u64::from(o)) % u64::from(p))
                        as u32
                })
                .collect();
            insert(&mut rows, &mut pending, displacement.clone(), p, budget)?;
            displacements.push(displacement);
        }
        while let Some(vector) = pending.pop_front() {
            for map in &maps {
                insert(
                    &mut rows,
                    &mut pending,
                    matvec(map, &vector, p, budget)?,
                    p,
                    budget,
                )?;
            }
        }
        let pivot_columns: Vec<_> = rows.keys().copied().collect();
        let basis: Vec<_> = rows.into_values().collect();
        let mut move_linear = Vec::new();
        let mut move_deltas = Vec::new();
        for (map, displacement) in maps.iter().zip(&displacements) {
            let images = basis
                .iter()
                .map(|row| matvec(map, row, p, budget))
                .collect::<Result<Vec<_>, _>>()?;
            let linear: Vec<Vec<_>> = pivot_columns
                .iter()
                .map(|&pivot| images.iter().map(|image| image[pivot]).collect())
                .collect();
            let delta: Vec<_> = pivot_columns
                .iter()
                .map(|&pivot| displacement[pivot])
                .collect();
            for (target, coefficients) in std::iter::once((displacement.clone(), delta.clone()))
                .chain(
                    images
                        .into_iter()
                        .enumerate()
                        .map(|(i, image)| (image, linear.iter().map(|row| row[i]).collect())),
                )
            {
                budget.charge(width * basis.len())?;
                for j in 0..width {
                    if coefficients
                        .iter()
                        .zip(&basis)
                        .fold(0, |s, (&v, row)| addmul(s, v, row[j], p))
                        != target[j]
                    {
                        return Err("BITMAP_AFFINE_INVARIANCE_PROOF");
                    }
                }
            }
            move_linear.push(linear);
            move_deltas.push(delta);
        }
        let mut size = 1u64;
        for _ in &basis {
            size = size
                .checked_mul(u64::from(p))
                .ok_or("BITMAP_AFFINE_DOMAIN_OVERFLOW")?;
        }
        Ok(Self {
            prime: p,
            origin,
            pivot_columns,
            basis,
            move_linear,
            move_deltas,
            physical,
            size,
            layout: None,
        })
    }
    pub(crate) fn size(&self) -> u64 {
        self.size
    }
    pub(crate) fn full_orbit(&self) -> bool {
        self.move_linear.iter().all(|m| {
            m.iter()
                .enumerate()
                .all(|(i, row)| row.iter().enumerate().all(|(j, &v)| v == u32::from(i == j)))
        })
    }
    pub(crate) fn adapter(&self) -> &'static str {
        match self.physical {
            Physical::Canonical => "matrix-left-gx",
            Physical::Alphabet(_) => "permutation-symbols",
            Physical::Phases { .. } => "cyclic-complete-local-tables",
        }
    }
    fn ambient(&self, rank: u64) -> Result<Vec<u32>, &'static str> {
        if rank >= self.size {
            return Err("BITMAP_AFFINE_RANK_RANGE");
        }
        let mut remaining = rank;
        let mut x = self.origin.clone();
        for row in &self.basis {
            let digit = (remaining % u64::from(self.prime)) as u32;
            remaining /= u64::from(self.prime);
            for (value, &coefficient) in x.iter_mut().zip(row) {
                *value = addmul(*value, digit, coefficient, self.prime);
            }
        }
        Ok(x)
    }
    pub(crate) fn unrank(&self, rank: u64) -> Result<Vec<i64>, &'static str> {
        let x = self.ambient(rank)?;
        match &self.physical {
            Physical::Canonical => Ok(x.into_iter().map(i64::from).collect()),
            Physical::Alphabet(symbols) => x
                .into_iter()
                .map(|v| {
                    symbols
                        .get(v as usize)
                        .copied()
                        .ok_or("BITMAP_AFFINE_UNUSED_HULL_SLOT")
                })
                .collect(),
            Physical::Phases { start, components } => {
                let mut state = start.clone();
                for ((positions, phase), digit) in components.iter().zip(x) {
                    for (&position, value) in positions.iter().zip(phase.unrank(u64::from(digit))?)
                    {
                        state[position as usize] = value;
                    }
                }
                Ok(state)
            }
        }
    }
    pub(crate) fn rank(&self, state: &[i64]) -> Result<u64, &'static str> {
        let x: Vec<u32> = match &self.physical {
            Physical::Canonical => state
                .iter()
                .map(|&v| {
                    if v >= 0 && v < i64::from(self.prime) {
                        Ok(v as u32)
                    } else {
                        Err("BITMAP_AFFINE_STATE_CANONICAL")
                    }
                })
                .collect::<Result<_, _>>()?,
            Physical::Alphabet(symbols) => state
                .iter()
                .map(|v| {
                    symbols
                        .binary_search(v)
                        .map(|v| v as u32)
                        .map_err(|_| "BITMAP_AFFINE_STATE_ALPHABET")
                })
                .collect::<Result<_, _>>()?,
            Physical::Phases { start, components } => {
                if start.len() != state.len() {
                    return Err("BITMAP_STATE_LENGTH");
                }
                let mut restored = start.clone();
                let mut phases = Vec::new();
                for (positions, phase) in components {
                    let values: Vec<_> = positions.iter().map(|&i| state[i as usize]).collect();
                    phases.push(phase.rank(&values)? as u32);
                    for (&i, value) in positions.iter().zip(values) {
                        restored[i as usize] = value;
                    }
                }
                if restored != state {
                    return Err("BITMAP_AFFINE_STATE_FIXED_COORDINATE");
                }
                phases
            }
        };
        if x.len() != self.origin.len() {
            return Err("BITMAP_STATE_LENGTH");
        }
        let digits: Vec<_> = self
            .pivot_columns
            .iter()
            .map(|&pivot| (x[pivot] + self.prime - self.origin[pivot]) % self.prime)
            .collect();
        let digits = if let Some(layout) = &self.layout {
            matvec(
                &layout.transform,
                &digits,
                self.prime,
                &mut Budget(MAX_WORK),
            )?
        } else {
            digits
        };
        let mut code = 0;
        let mut stride = 1u64;
        for digit in digits {
            code += u64::from(digit) * stride;
            stride = stride
                .checked_mul(u64::from(self.prime))
                .ok_or("BITMAP_AFFINE_DOMAIN_OVERFLOW")?;
        }
        if self.ambient(code)? != x {
            return Err("BITMAP_STATE_OUTSIDE_AFFINE_HULL");
        }
        Ok(code)
    }
    pub(crate) fn transition_program(&self) -> Option<Vec<u64>> {
        let r = self.basis.len();
        let g = self.move_linear.len();
        let words = 4usize.checked_add(g.checked_mul(r.checked_mul(r)?.checked_add(r)?)?)?;
        if words > MAX_PROGRAM {
            return None;
        }
        let mut program = vec![PROGRAM_TAG, u64::from(self.prime), r as u64, g as u64];
        for (map, delta) in self.move_linear.iter().zip(&self.move_deltas) {
            program.extend(delta.iter().map(|&v| u64::from(v)));
            program.extend(map.iter().flatten().map(|&v| u64::from(v)));
        }
        Some(program)
    }
    pub(crate) fn device_layout(&self) -> (Vec<i64>, Vec<u32>, u32) {
        let (kind, k, symbols) = match &self.physical {
            Physical::Canonical => (0, 0, vec![0]),
            Physical::Alphabet(symbols) => (1, symbols.len() as u32, symbols.clone()),
            Physical::Phases { start, .. } => (2, start.len() as u32, start.clone()),
        };
        let mut metadata = vec![
            self.prime,
            self.origin.len() as u32,
            self.basis.len() as u32,
            kind,
            k,
            0,
        ];
        metadata.extend(&self.origin);
        metadata.extend(self.pivot_columns.iter().map(|&v| v as u32));
        metadata.extend(self.basis.iter().flatten());
        if let Some(layout) = &self.layout {
            metadata.extend(layout.transform.iter().flatten());
        }
        metadata[5] = metadata.len() as u32;
        let mut symbols = symbols;
        if let Physical::Phases { components, .. } = &self.physical {
            let base = metadata.len();
            metadata.resize(base + components.len() * 3, 0);
            for (i, (positions, phase)) in components.iter().enumerate() {
                metadata[base + 3 * i] = positions.len() as u32;
                metadata[base + 3 * i + 1] = metadata.len() as u32;
                metadata[base + 3 * i + 2] = symbols.len() as u32;
                metadata.extend(positions);
                symbols.extend(phase.seed());
            }
        }
        (
            symbols,
            metadata,
            if self.layout.is_some() {
                LAYOUT_DEVICE_CODEC
            } else {
                DEVICE_CODEC
            },
        )
    }
    pub(crate) fn describe(&self) -> serde_json::Value {
        let mut value = serde_json::json!({"prime":self.prime,"origin":self.origin,"pivot_columns":self.pivot_columns,"basis":self.basis,"move_linear":self.move_linear,"move_deltas":self.move_deltas,"domain":self.size,"adapter":self.adapter(),"domain_kind":"invariant-affine-hull","full_reachable_orbit_certified":self.full_orbit()});
        if let Some(layout) = &self.layout {
            value["layout"] = layout.describe(&self.pivot_columns, self.origin.len());
        }
        value
    }
    pub(crate) fn codec_name(&self) -> &'static str {
        if self.layout.is_some() {
            "affine-layout-v1"
        } else {
            "affine-coordinates-v1"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mgbfs_core::graph_definition::MatrixGeneratorV2;
    use std::collections::{BTreeMap, BTreeSet};

    fn make_graph(start: Vec<i64>, action: GraphAction) -> GraphDefinitionV2 {
        let count = match &action {
            GraphAction::Permutation { generators, .. } => generators.len(),
            GraphAction::Matrix { generators, .. } => generators.len(),
        };
        GraphDefinitionV2 {
            schema: 2,
            name: "not-a-codec-selector".into(),
            generator_names: (0..count).map(|i| format!("original-{i}")).collect(),
            action,
            start,
            expected_max_unique_states: None,
        }
    }
    // Independent consumer for the tagged flat program used by the CUDA route.
    fn step(program: &[u64], label: usize, mut rank: u64) -> u64 {
        assert_eq!(program[0], u64::MAX);
        let (p, r, g) = (program[1], program[2] as usize, program[3] as usize);
        assert!(label < g);
        assert_eq!(program.len(), 4 + g * (r + r * r));
        let mut digits = Vec::new();
        for _ in 0..r {
            digits.push(rank % p);
            rank /= p;
        }
        assert_eq!(rank, 0);
        let values = &program[4 + label * (r + r * r)..4 + (label + 1) * (r + r * r)];
        let mut code = 0;
        let mut stride = 1;
        for i in 0..r {
            let value = (values[i]
                + (0..r)
                    .map(|j| values[r + i * r + j] * digits[j])
                    .sum::<u64>())
                % p;
            code += value * stride;
            stride *= p;
        }
        code
    }
    // Independent reader of the physical ABI, distinct from host unrank.
    fn decode_flat(plan: &AffineRank, mut rank: u64) -> Result<Vec<i64>, &'static str> {
        let (symbols, metadata, kind) = plan.device_layout();
        assert!(kind == DEVICE_CODEC || kind == LAYOUT_DEVICE_CODEC);
        let (p, m, r, adapter, k, aux) = (
            metadata[0],
            metadata[1] as usize,
            metadata[2] as usize,
            metadata[3],
            metadata[4] as usize,
            metadata[5] as usize,
        );
        assert_eq!(
            aux,
            6 + m
                + r
                + r * m
                + if kind == LAYOUT_DEVICE_CODEC {
                    r * r
                } else {
                    0
                }
        );
        let mut x = metadata[6..6 + m].to_vec();
        for i in 0..r {
            let digit = (rank % u64::from(p)) as u32;
            rank /= u64::from(p);
            for j in 0..m {
                x[j] = (x[j] + digit * metadata[6 + m + r + i * m + j]) % p;
            }
        }
        assert_eq!(rank, 0);
        match adapter {
            0 => Ok(x.into_iter().map(i64::from).collect()),
            1 => x
                .into_iter()
                .map(|digit| {
                    symbols
                        .get(digit as usize)
                        .copied()
                        .ok_or("BITMAP_AFFINE_UNUSED_HULL_SLOT")
                })
                .collect(),
            2 => {
                let mut state = symbols[..k].to_vec();
                for j in 0..m {
                    let base = aux + j * 3;
                    for i in 0..metadata[base] as usize {
                        let position = metadata[metadata[base + 1] as usize + i] as usize;
                        state[position] = symbols[metadata[base + 2] as usize
                            + (i + x[j] as usize) % metadata[base] as usize];
                    }
                }
                Ok(state)
            }
            _ => panic!("invalid codec"),
        }
    }
    // Independent reader of the materialized receiver's pivot+Q projection.
    fn rank_flat(plan: &AffineRank, state: &[i64]) -> Result<u64, &'static str> {
        let (symbols, metadata, kind) = plan.device_layout();
        let (p, m, r) = (metadata[0], metadata[1] as usize, metadata[2] as usize);
        let mut x = Vec::new();
        for column in 0..m {
            let value = match metadata[3] {
                0 => u32::try_from(state[column]).ok().filter(|&v| v < p),
                1 => symbols
                    .iter()
                    .position(|&v| v == state[column])
                    .map(|v| v as u32),
                2 => {
                    let at = metadata[5] as usize + 3 * column;
                    let n = metadata[at] as usize;
                    (0..p).find(|&phase| {
                        (0..n).all(|i| {
                            state[metadata[metadata[at + 1] as usize + i] as usize]
                                == symbols[metadata[at + 2] as usize + (i + phase as usize) % n]
                        })
                    })
                }
                _ => None,
            }
            .ok_or("invalid physical coordinate")?;
            x.push(value);
        }
        let digits: Vec<_> = (0..r)
            .map(|i| {
                let pivot = metadata[6 + m + i] as usize;
                (x[pivot] + p - metadata[6 + pivot]) % p
            })
            .collect();
        let q = &metadata[6 + m + r + r * m..];
        let mut rank = 0;
        let mut stride = 1;
        for i in 0..r {
            let digit = if kind == LAYOUT_DEVICE_CODEC {
                (0..r).fold(0u64, |sum, j| {
                    (sum + u64::from(q[i * r + j]) * u64::from(digits[j])) % u64::from(p)
                })
            } else {
                u64::from(digits[i])
            };
            rank += digit * stride;
            stride *= u64::from(p);
        }
        if decode_flat(plan, rank)? != state {
            return Err("state outside exact physical hull");
        }
        Ok(rank)
    }
    fn compare_original(graph: &GraphDefinitionV2, adapter: &str, count: usize) -> AffineRank {
        graph.validate().unwrap();
        let plan = AffineRank::compile(graph, adapter).unwrap();
        compare_plan(graph, plan, count)
    }
    fn compare_plan(graph: &GraphDefinitionV2, plan: AffineRank, count: usize) -> AffineRank {
        let program = plan.transition_program().unwrap();
        let mut queue = VecDeque::from([graph.start.clone()]);
        let mut distances = BTreeMap::from([(graph.start.clone(), 0)]);
        while let Some(state) = queue.pop_front() {
            let depth = distances[&state];
            for label in 0..graph.generator_names.len() {
                let child = graph.successor(&state, label).unwrap();
                if !distances.contains_key(&child) {
                    distances.insert(child.clone(), depth + 1);
                    queue.push_back(child);
                }
            }
        }
        assert_eq!(distances.len(), count);
        let root = plan.rank(&graph.start).unwrap();
        assert_eq!(root, 0);
        let mut frontier = BTreeSet::from([root]);
        let mut seen = frontier.clone();
        let mut depth = 0;
        while !frontier.is_empty() {
            let expected: BTreeSet<_> = distances
                .iter()
                .filter(|(_, d)| **d == depth)
                .map(|(s, _)| s.clone())
                .collect();
            let actual: BTreeSet<_> = frontier
                .iter()
                .map(|&code| plan.unrank(code).unwrap())
                .collect();
            assert_eq!(actual, expected);
            let mut future = BTreeSet::new();
            for &code in &frontier {
                let state = plan.unrank(code).unwrap();
                assert_eq!(decode_flat(&plan, code).unwrap(), state);
                assert_eq!(rank_flat(&plan, &state).unwrap(), code);
                assert_eq!(plan.rank(&state).unwrap(), code);
                for label in 0..graph.generator_names.len() {
                    let target = step(&program, label, code);
                    let child = graph.successor(&state, label).unwrap();
                    assert_eq!(plan.unrank(target).unwrap(), child);
                    assert_eq!(plan.rank(&child).unwrap(), target);
                    future.insert(target);
                }
            }
            frontier = future.difference(&seen).copied().collect();
            seen.extend(&frontier);
            depth += 1;
        }
        assert_eq!(seen.len(), count);
        plan
    }
    fn phase_fixture(p: usize, periodic: bool) -> GraphDefinitionV2 {
        let n = p * if periodic { 2 } else { 1 };
        let mut start = Vec::new();
        for block in 0..3 {
            for i in 0..n {
                start.push(if i % p == 0 { 100 + block } else { -10 - block });
            }
        }
        start.push(-999);
        let mut rotate: Vec<_> = (0..start.len() as u32).collect();
        let mut reflect = rotate.clone();
        for block in 0..3 {
            for i in 0..n {
                rotate[block * n + i] = (block * n + (i + 1) % n) as u32;
                if block != 0 {
                    reflect[block * n + i] = (block * n + (n - i) % n) as u32;
                }
            }
        }
        let moves = vec![
            rotate.clone(),
            reflect,
            rotate,
            (0..start.len() as u32).collect(),
        ];
        make_graph(
            start,
            GraphAction::Permutation {
                degree: (3 * n + 1) as u32,
                generators: moves,
            },
        )
    }
    fn layout_request(
        plan: &AffineRank,
        q: &[Vec<u32>],
        inverse: &[Vec<u32>],
        owners: &[usize],
    ) -> String {
        serde_json::json!({"schema":1,"prime":plan.prime,"r":plan.basis.len(),
            "transform":q,"inverse_transform":inverse,"owner_axes":owners,
            "canonical_digest":layout::canonical_digest(&plan.describe())})
        .to_string()
    }
    #[test]
    fn complete_phase_tables_retain_seed_fixing_reflections_and_original_labels() {
        for (p, periodic) in [(2, false), (3, false), (3, true), (5, true), (7, false)] {
            let graph = phase_fixture(p, periodic);
            assert_eq!(graph.successor(&graph.start, 1).unwrap(), graph.start);
            let count = if p == 2 { 2 } else { p * p };
            let plan = compare_original(&graph, "cyclic", count);
            if p == 2 {
                assert!(plan.full_orbit());
            } else {
                assert!(!plan.full_orbit());
                assert_eq!(plan.basis, [vec![1, 0, 0], vec![0, 1, 1]]);
                assert_eq!(plan.move_deltas[1], [0, 0]);
                assert_ne!(plan.move_linear[0], plan.move_linear[1]);
            }
            assert_eq!(plan.move_linear.len(), 4);
            if p > 2 {
                // Q mixes two field digits: integer carry/add is incorrect.
                let q = vec![vec![1, 1], vec![0, 1]];
                let inverse = vec![vec![1, p as u32 - 1], vec![0, 1]];
                let request = layout_request(&plan, &q, &inverse, &[]);
                let changed = plan.clone().with_layout(&request, 1).unwrap();
                assert_eq!(changed.codec_name(), "affine-layout-v1");
                assert_eq!(changed.size(), plan.size());
                assert_eq!(changed.move_deltas[1], [0, 0]);
                assert_ne!(changed.move_linear[1], plan.move_linear[1]);
                let mut outside = graph.start.clone();
                *outside.last_mut().unwrap() = -998;
                assert!(changed.rank(&outside).is_err());
                assert!(rank_flat(&changed, &outside).is_err());
                compare_plan(&graph, changed, count);
            }
            let mut outside = graph.start.clone();
            outside[0] = -123456;
            assert!(plan.rank(&outside).is_err());
        }
    }
    #[test]
    fn matrix_closure_creates_nonseed_unitriangular_direction() {
        let identity = vec![1, 0, 0, 0, 1, 0, 0, 0, 1];
        let mut first = identity.clone();
        let mut second = identity.clone();
        first[1] = 1;
        second[5] = 1;
        let graph = make_graph(
            identity,
            GraphAction::Matrix {
                rows: 3,
                cols: 3,
                generators: vec![
                    MatrixGeneratorV2 {
                        matrix: first,
                        modulo: 2,
                    },
                    MatrixGeneratorV2 {
                        matrix: second,
                        modulo: 2,
                    },
                ],
            },
        );
        let plan = compare_original(&graph, "matrix", 8);
        assert_eq!(plan.pivot_columns, [1, 2, 5]);
        assert!(!plan.full_orbit());
        assert_eq!(plan.size(), 8);
        assert!(plan.basis.iter().any(|row| row[2] != 0));
        let mut outside = graph.start.clone();
        outside[0] = 0;
        assert!(plan.rank(&outside).is_err());
        let q = vec![vec![1, 0, 0], vec![0, 1, 1], vec![0, 0, 1]];
        let request = layout_request(&plan, &q, &q, &[0]);
        let changed = plan.clone().with_layout(&request, 2).unwrap();
        assert_eq!(
            changed.device_layout().1.len(),
            plan.device_layout().1.len() + 9
        );
        for code in 0..plan.size() {
            let state = plan.unrank(code).unwrap();
            assert_eq!(changed.rank(&state).unwrap() % 2, code % 2);
            assert_eq!(
                rank_flat(&changed, &state).unwrap(),
                changed.rank(&state).unwrap()
            );
        }
        compare_plan(&graph, changed, 8);
        // Ambient m=81 must not inherit the compressed scalar rank limit.
        let mut identity = vec![0; 81];
        let mut shear = identity.clone();
        for i in 0..9 {
            identity[i * 9 + i] = 1;
            shear[i * 9 + i] = 1;
        }
        shear[1] = 1;
        let wide = make_graph(
            identity,
            GraphAction::Matrix {
                rows: 9,
                cols: 9,
                generators: vec![MatrixGeneratorV2 {
                    matrix: shear,
                    modulo: 2,
                }],
            },
        );
        let wide_plan = compare_original(&wide, "matrix", 2);
        assert_eq!(wide_plan.origin.len(), 81);
        assert_eq!(wide_plan.basis.len(), 1);
    }
    #[test]
    fn explicit_layout_rejects_bad_binding_projection_owners_and_transport() {
        let graph = phase_fixture(5, true);
        let plan = AffineRank::compile(&graph, "cyclic").unwrap();
        let q = vec![vec![1, 0], vec![0, 2]];
        let inverse = vec![vec![1, 0], vec![0, 3]];
        let request = layout_request(&plan, &q, &inverse, &[0]);
        let changed = plan.clone().with_layout(&request, 5).unwrap();
        for code in 0..plan.size() {
            assert_eq!(
                changed.rank(&plan.unrank(code).unwrap()).unwrap() % 5,
                code % 5
            );
        }
        assert!(plan
            .clone()
            .with_layout(&request, 2)
            .unwrap_err()
            .contains("OWNER_GEOMETRY"));
        let mut bad: serde_json::Value = serde_json::from_str(&request).unwrap();
        for field in ["schema", "prime", "r"] {
            let mut item = bad.clone();
            item[field] = 0.into();
            assert!(plan.clone().with_layout(&item.to_string(), 5).is_err());
        }
        bad["canonical_digest"] = "00".repeat(32).into();
        assert!(plan
            .clone()
            .with_layout(&bad.to_string(), 5)
            .unwrap_err()
            .contains("CANONICAL_MISMATCH"));
        let singular = vec![vec![1, 0], vec![0, 0]];
        assert!(plan
            .clone()
            .with_layout(&layout_request(&plan, &singular, &inverse, &[]), 1)
            .unwrap_err()
            .contains("INVERSE_PROOF"));
        let mixed = vec![vec![1, 0], vec![1, 1]];
        let inv = vec![vec![1, 0], vec![4, 1]];
        assert!(plan
            .clone()
            .with_layout(&layout_request(&plan, &mixed, &inv, &[0]), 5)
            .unwrap_err()
            .contains("OWNER_PROOF"));
        assert!(plan
            .clone()
            .with_layout(&layout_request(&plan, &q, &inverse, &[1]), 5)
            .unwrap_err()
            .contains("OWNER_AXES"));
        let noncanonical = vec![vec![5, 0], vec![0, 1]];
        assert!(plan
            .clone()
            .with_layout(&layout_request(&plan, &noncanonical, &inverse, &[]), 1)
            .unwrap_err()
            .contains("MATRIX_SHAPE"));
        assert!(plan
            .with_layout(&" ".repeat(24 * 1024 + 1), 1)
            .unwrap_err()
            .contains("REQUEST_LIMIT"));
        // Normative cross-language sorted compact JSON binding, no floats.
        use sha2::{Digest, Sha256};
        assert_eq!(
            layout::canonical_digest(&serde_json::json!({"z":[0,1,true],"a":"ascii"})),
            format!("{:x}", Sha256::digest(br#"{"a":"ascii","z":[0,1,true]}"#))
        );
    }
    #[test]
    fn hull_can_strictly_exceed_orbit_and_keeps_signed_alphabet() {
        for start in [vec![1, 0, 0], vec![-7, 100, -7]] {
            let graph = make_graph(
                start,
                GraphAction::Permutation {
                    degree: 3,
                    generators: vec![vec![1, 2, 0]],
                },
            );
            let plan = compare_original(&graph, "permutation", 3);
            assert_eq!(plan.size(), 4);
            assert!(!plan.full_orbit());
        }
        let graph = make_graph(
            vec![1],
            GraphAction::Matrix {
                rows: 1,
                cols: 1,
                generators: vec![MatrixGeneratorV2 {
                    matrix: vec![-1],
                    modulo: 5,
                }],
            },
        );
        let plan = compare_original(&graph, "matrix", 2);
        assert_eq!(plan.size(), 5);
        assert!(!plan.full_orbit());
        let graph = make_graph(
            vec![1, 1],
            GraphAction::Matrix {
                rows: 2,
                cols: 1,
                generators: vec![MatrixGeneratorV2 {
                    matrix: vec![i64::MAX, i64::MAX, 1, 0],
                    modulo: 2,
                }],
            },
        );
        compare_original(&graph, "matrix", 3);
    }
    #[test]
    fn unsupported_models_reject_without_replacing_historical_codecs() {
        let graph = make_graph(
            vec![1, 0, 0, 0, 0],
            GraphAction::Permutation {
                degree: 5,
                generators: vec![vec![1, 2, 3, 4, 0], vec![0, 2, 1, 3, 4]],
            },
        );
        assert!(AffineRank::compile(&graph, "cyclic").is_err());
        assert!(super::super::PositionOrbitDomain::new(
            &graph.start,
            match &graph.action {
                GraphAction::Permutation { generators, .. } => generators,
                _ => unreachable!(),
            }
        )
        .is_ok());
        for (coefficient, modulo, start) in [(1, 4, 1), (i64::MAX, 3, 2), (1, 3, 3)] {
            let graph = make_graph(
                vec![start],
                GraphAction::Matrix {
                    rows: 1,
                    cols: 1,
                    generators: vec![MatrixGeneratorV2 {
                        matrix: vec![coefficient],
                        modulo,
                    }],
                },
            );
            assert!(AffineRank::compile(&graph, "matrix").is_err());
        }
        let composite = make_graph(
            vec![1, 0, 0, 0],
            GraphAction::Permutation {
                degree: 4,
                generators: vec![vec![1, 2, 3, 0]],
            },
        );
        assert!(AffineRank::compile(&composite, "cyclic").is_err());
        let mut budget = Budget(1);
        assert!(budget.charge(2).is_err());
    }
}
