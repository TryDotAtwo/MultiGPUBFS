//! Bounded, exact invariant affine hulls. A hull is not an orbit certificate.
use super::{cyclic::CyclicPhase, permutation_position_roots};
use mgbfs_core::graph_definition::{GraphAction, GraphDefinitionV2};
use std::collections::{BTreeMap, VecDeque};

pub(crate) const DEVICE_CODEC: u32 = 0x0400_0000;
pub(crate) const LAYOUT_DEVICE_CODEC: u32 = 0x0200_0000;
pub(crate) const PROGRAM_TAG: u64 = u64::MAX;
#[path = "affine_binary.rs"]
mod binary;
#[path = "affine_layout.rs"]
mod layout;
#[path = "affine_packed.rs"]
mod packed;
#[path = "affine_inverse_history.rs"]
mod inverse_history;
#[path = "matrix_quadratic.rs"]
mod quadratic;
#[path = "matrix_residue_span.rs"]
mod residue_span;
#[path = "affine_sparse.rs"]
mod sparse;
#[path = "matrix_structural.rs"]
mod structural;
pub(crate) use packed::{PackedAffine,MAX_KEY_BYTES as PACKED_AFFINE_MAX_KEY_BYTES};
// Ambient physical width is independent of the compressed scalar rank width.
const MAX_WIDTH: usize = 256;
// CUDA bounds each final absolute offset in permutation_bitmap.cuh and
// bitmap_affine_parent.cuh. The limit counts u64 words, including the header.
const MAX_PROGRAM: usize = 8192;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProgramMode {
    Auto,
    Delta,
}

impl ProgramMode {
    // Length is the historical compatibility rule only. An explicit trial
    // must produce the measured format or report that it cannot be lowered.
    fn legacy_tagged(self, plan: &AffineRank, delta_words: usize) -> Option<Vec<u64>> {
        match self {
            Self::Auto => plan.transition_program().filter(|v| v.len() <= delta_words),
            Self::Delta => None,
        }
    }
}

#[derive(Clone, Debug)]
enum Physical {
    Canonical,
    // Same physical i64 layout, but no field or orbit certificate.
    Residue,
    ResidueSpan,
    Quadratic(Vec<u32>),
    Structural(structural::MatrixStructure),
    Alphabet(Vec<i64>),
    Phases {
        start: Vec<i64>,
        components: Vec<(Vec<u32>, CyclicPhase)>,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct AffineCoordinates {
    pub(crate) prime: u32,
    pub(crate) origin: Vec<u32>,
    pub(crate) pivot_columns: Vec<usize>,
    pub(crate) basis: Vec<Vec<u32>>,
    pub(crate) move_linear: Vec<Vec<Vec<u32>>>,
    pub(crate) move_deltas: Vec<Vec<u32>>,
    physical: Physical,
}

/// Dense is one checked lowering of the exact coordinate codec. The codec
/// itself does not require the affine hull to have a scalar u64 address.
#[derive(Clone, Debug)]
pub(crate) struct AffineRank {
    coordinates: AffineCoordinates,
    size: u64,
    layout: Option<layout::Layout>,
}

impl std::ops::Deref for AffineRank {
    type Target = AffineCoordinates;
    fn deref(&self) -> &Self::Target {
        &self.coordinates
    }
}
impl std::ops::DerefMut for AffineRank {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.coordinates
    }
}

// The admission caller owns its wall deadline. Closure can enqueue at
// most one independent vector per ambient dimension. The two layout
// products per nonidentity label have a fixed rank and do not search.
// An explicitly supplied work limit still refuses a partial certificate.
#[derive(Default)]
struct Budget(Option<usize>);
impl Budget {
    fn charge(&mut self, work: usize) -> Result<(), &'static str> {
        if let Some(remaining) = &mut self.0 {
            *remaining = remaining
                .checked_sub(work)
                .ok_or("BITMAP_AFFINE_COMPILE_WORK_LIMIT")?;
        }
        Ok(())
    }
}

// Even the scalar contents of the simultaneously resident maps must fit
// the address space. Actual device storage remains a live admission test.
fn map_entries(width: usize, labels: usize) -> Result<usize, &'static str> {
    let entries = width
        .checked_mul(width)
        .and_then(|n| n.checked_mul(labels))
        .ok_or("BITMAP_AFFINE_DIMENSION_LIMIT")?;
    entries
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or("BITMAP_AFFINE_DIMENSION_LIMIT")?;
    Ok(entries)
}
// Same first noncommuting pair as the Python compiler. The resulting
// permutation orders positions only. It never becomes a graph generator.
fn implicit_prime_order(
    block: &[u32],
    start: &[i64],
    generators: &[Vec<u32>],
) -> Option<(Vec<u32>, CyclicPhase)> {
    let pivot = generators
        .iter()
        .find(|g| block.iter().any(|&i| g[i as usize] != i))?;
    let mut translation: Vec<_> = (0..start.len() as u32).collect();
    for g in generators {
        let mut changed = false;
        for &i in block {
            let a = *g.get(*pivot.get(i as usize)? as usize)?;
            let b = *pivot.get(*g.get(i as usize)? as usize)?;
            *translation.get_mut(a as usize)? = b;
            changed |= a != b;
        }
        if changed {
            return CyclicPhase::candidate(block, start, &[translation]);
        }
    }
    None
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
fn row_may_wrap(row: &[i64], modulus: u32) -> bool {
    row.iter()
        .try_fold(0u128, |s, &v| s.checked_add(u128::from(v.unsigned_abs())))
        .and_then(|s| s.checked_mul(u128::from(modulus - 1)))
        .map_or(true, |v| v > i64::MAX as u128)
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
fn binary_pack(x: &[u32], budget: &mut Budget) -> Result<Vec<u64>, &'static str> {
    budget.charge(x.len())?;
    let mut packed = vec![0; (x.len() + 63) / 64];
    for (column, &value) in x.iter().enumerate() {
        packed[column / 64] |= u64::from(value & 1) << (column % 64);
    }
    Ok(packed)
}
fn binary_unpack(x: &[u64], width: usize, budget: &mut Budget) -> Result<Vec<u32>, &'static str> {
    budget.charge(width)?;
    Ok((0..width)
        .map(|column| ((x[column / 64] >> (column % 64)) & 1) as u32)
        .collect())
}
struct BinaryMap(Vec<Vec<u64>>);
impl BinaryMap {
    fn new(map: &[Vec<u32>], budget: &mut Budget) -> Result<Self, &'static str> {
        Ok(Self(
            map.iter()
                .map(|row| binary_pack(row, budget))
                .collect::<Result<_, _>>()?,
        ))
    }
    fn apply(&self, x: &[u32], budget: &mut Budget) -> Result<Vec<u32>, &'static str> {
        let packed = binary_pack(x, budget)?;
        budget.charge(self.0.len() * packed.len().max(1))?;
        Ok(self
            .0
            .iter()
            .map(|row| {
                row.iter()
                    .zip(&packed)
                    .fold(0, |parity, (&a, &b)| parity ^ ((a & b).count_ones() & 1))
            })
            .collect())
    }
}
fn apply_map(
    map: &[Vec<u32>],
    binary: Option<&BinaryMap>,
    x: &[u32],
    p: u32,
    budget: &mut Budget,
) -> Result<Vec<u32>, &'static str> {
    match binary {
        Some(map) => map.apply(x, budget),
        None => matvec(map, x, p, budget),
    }
}
fn insert_binary(
    rows: &mut BTreeMap<usize, Vec<u64>>,
    pending: &mut VecDeque<Vec<u32>>,
    x: Vec<u32>,
    budget: &mut Budget,
) -> Result<(), &'static str> {
    let width = x.len();
    let mut x = binary_pack(&x, budget)?;
    for (&pivot, row) in rows.iter() {
        budget.charge(1)?;
        if x[pivot / 64] & (1u64 << (pivot % 64)) != 0 {
            budget.charge(x.len())?;
            for (value, &basis) in x.iter_mut().zip(row) {
                *value ^= basis;
            }
        }
    }
    budget.charge(x.len())?;
    let Some(pivot) = x
        .iter()
        .enumerate()
        .find(|(_, value)| **value != 0)
        .map(|(word, value)| word * 64 + value.trailing_zeros() as usize)
    else {
        return Ok(());
    };
    for row in rows.values_mut() {
        budget.charge(1)?;
        if row[pivot / 64] & (1u64 << (pivot % 64)) != 0 {
            budget.charge(x.len())?;
            for (value, &basis) in row.iter_mut().zip(&x) {
                *value ^= basis;
            }
        }
    }
    pending.push_back(binary_unpack(&x, width, budget)?);
    rows.insert(pivot, x);
    Ok(())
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
    pub(crate) fn program_mode(
        value: Option<&std::ffi::OsStr>,
        binary: bool,
        sparse: bool,
    ) -> Result<ProgramMode, &'static str> {
        if binary && sparse {
            return Err("BITMAP_AFFINE_GENERATION_OPTIONS_CONFLICT");
        }
        match value {
            None => Ok(ProgramMode::Auto),
            Some(v) if v == "auto" => Ok(ProgramMode::Auto),
            Some(v) if v == "delta" && (binary || sparse) => Ok(ProgramMode::Delta),
            Some(v) if v == "delta" => Err("BITMAP_AFFINE_DELTA_REQUIRES_GENERATOR"),
            _ => Err("BITMAP_AFFINE_PROGRAM_OPTION"),
        }
    }

    pub(crate) fn requested() -> Result<Option<&'static str>, &'static str> {
        match std::env::var("MGBFS_DENSE_AFFINE_COORDINATES").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("0") => Ok(None),
            Ok("matrix") => Ok(Some("matrix")),
            Ok("matrix-quadratic") => Ok(Some("matrix-quadratic")),
            Ok("matrix-residue") => Ok(Some("matrix-residue")),
            Ok("matrix-residue-span") => Ok(Some("matrix-residue-span")),
            Ok("matrix-structural") => Ok(Some("matrix-structural")),
            Ok("cyclic") => Ok(Some("cyclic")),
            Ok("permutation") => Ok(Some("permutation")),
            _ => Err("BITMAP_AFFINE_ADAPTER_INVALID"),
        }
    }
    pub(crate) fn compile(graph: &GraphDefinitionV2, adapter: &str) -> Result<Self, &'static str> {
        // Dense's physical CUDA decoder remains bounded independently of a
        // structural model's much smaller affine ambient / packed HASH key.
        if graph.start.len() > MAX_WIDTH {
            return Err("BITMAP_AFFINE_PHYSICAL_WIDTH_LIMIT");
        }
        if adapter == "matrix-quadratic" {
            return Self::from_coordinates(quadratic::compile(graph)?);
        }
        if matches!(adapter, "matrix-residue" | "matrix-residue-span") {
            let coordinates =
                AffineCoordinates::residue_coordinates(graph, adapter == "matrix-residue-span", false)?;
            return Self::from_coordinates(coordinates);
        }
        Self::from_coordinates(AffineCoordinates::compile(graph, adapter)?)
    }
    fn from_coordinates(coordinates: AffineCoordinates) -> Result<Self, &'static str> {
        let mut size = 1u64;
        for _ in &coordinates.basis {
            size = size
                .checked_mul(u64::from(coordinates.prime))
                .ok_or("BITMAP_AFFINE_DOMAIN_OVERFLOW")?;
        }
        Ok(Self {
            coordinates,
            size,
            layout: None,
        })
    }
}

impl AffineCoordinates {
    /// A closed box or free submodule over Z/qZ. Dense direct push and packed hash
    /// call this constructor. Never send a composite modulus to field reduction.
    fn residue_coordinates(graph: &GraphDefinitionV2, span: bool, packed_extended: bool) -> Result<Self, &'static str> {
        let GraphAction::Matrix {
            rows,
            cols,
            generators,
        } = &graph.action
        else {
            return Err("BITMAP_AFFINE_ADAPTER_ACTION_MISMATCH");
        };
        let (rows, cols) = (*rows as usize, *cols as usize);
        let width = graph.start.len();
        let extended = packed_extended && !span;
        let width_limit=if extended { MAX_WIDTH } else { 64 };
        if !(1..=width_limit).contains(&width)
            || rows.checked_mul(cols) != Some(width)
            || generators.is_empty()
            || generators.len() != graph.generator_names.len()
        {
            return Err("BITMAP_MATRIX_RESIDUE_DIMENSION_LIMIT");
        }
        let q = generators[0].modulo;
        if !(2..(1 << 31)).contains(&q)
            || (!extended && is_prime(q))
            || generators.iter().any(|g| g.modulo != q)
            || graph.start.iter().any(|&v| v < 0 || v >= i64::from(q))
        {
            return Err("BITMAP_MATRIX_RESIDUE_CANONICAL_COMPOSITE");
        }
        let mut budget = Budget::default();
        budget.charge(
            (width * rows)
                .checked_mul(generators.len())
                .ok_or("BITMAP_AFFINE_COMPILE_WORK_LIMIT")?,
        )?;
        let origin: Vec<_> = graph.start.iter().map(|&v| v as u32).collect();
        let mut dependents = vec![vec![false;width];width];
        let mut variable = vec![false;width];
        let mut biases = Vec::with_capacity(generators.len());
        for g in generators {
            if g.matrix.len() != rows * rows
                || (!(extended && q.is_power_of_two()) &&
                    g.matrix.chunks_exact(rows).any(|row| row_may_wrap(row, q)))
            {
                return Err("BITMAP_AFFINE_MATRIX_WRAP_PROOF");
            }
            let mut bias = Vec::with_capacity(width);
            for dst in 0..width {
                let mut image = 0;
                for k in 0..rows {
                    let src = k * cols + dst % cols;
                    let a = g.matrix[(dst / cols) * rows + k].rem_euclid(i64::from(q)) as u32;
                    if a != 0 {
                        dependents[src][dst] = true;
                        image = addmul(image, a, origin[src], q);
                    }
                }
                if image != origin[dst] {
                    variable[dst] = true;
                }
                bias.push((image + q - origin[dst]) % q);
            }
            biases.push(bias);
        }
        // For an omitted destination every seed displacement vanishes and
        // every coefficient from a variable source is zero modulo q. Hence
        // that coordinate remains exactly at its original value for all words.
        let mut pending:VecDeque<_>=(0..width).filter(|&i|variable[i]).collect();
        while let Some(src)=pending.pop_front() {
            for (dst,&reads) in dependents[src].iter().enumerate() {
                if reads && !variable[dst] {
                    variable[dst]=true;
                    pending.push_back(dst);
                }
            }
        }
        // The closed box itself need not fit a scalar rank or program. Its
        // smaller invariant submodule has independent ABI and size checks.
        if span {
            return residue_span::compile(
                generators,
                cols,
                origin,
                biases,
                variable.iter().filter(|&&v|v).count(),
                &mut budget,
            );
        }
        let pivot_columns: Vec<_> = (0..width)
            .filter(|&i| variable[i])
            .collect();
        let r = pivot_columns.len();
        if !extended && generators.len() * r * (r + 1) + 4 > MAX_PROGRAM {
            return Err("BITMAP_MATRIX_RESIDUE_PROGRAM_LIMIT");
        }
        let map_bytes=map_entries(r,generators.len())?
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or("BITMAP_AFFINE_DIMENSION_LIMIT")?;
        if extended && map_bytes>MAX_PROGRAM*std::mem::size_of::<u64>() {
            #[cfg(target_os="linux")]
            let available=crate::future_host_memory::live_headroom();
            #[cfg(not(target_os="linux"))]
            let available=None::<u64>;
            if available.is_some_and(|n|map_bytes as u128>u128::from(n)) {
                return Err("AFFINE_PACKED_PROGRAM_HOST_MEMORY");
            }
        }
        budget.charge(r * width + generators.len() * r * (r + 1))?;
        let basis = pivot_columns
            .iter()
            .map(|&i| {
                let mut row = vec![0; width];
                row[i] = 1;
                row
            })
            .collect();
        let move_deltas = biases
            .iter()
            .map(|bias| pivot_columns.iter().map(|&i| bias[i]).collect())
            .collect();
        // The source already carries the same physical matrix dimensions.
        // Reserve every new dense host row fallibly; larger native program
        // allocations still undergo the existing explicit live headroom
        // requirement in PackedAffine.
        let mut move_linear=Vec::new();
        move_linear.try_reserve_exact(generators.len()).map_err(|_|"AFFINE_PACKED_PROGRAM_HOST_MEMORY")?;
        for g in generators {
            let mut map=Vec::new();
            map.try_reserve_exact(r).map_err(|_|"AFFINE_PACKED_PROGRAM_HOST_MEMORY")?;
            for &dst in &pivot_columns {
                let mut row=Vec::new();
                row.try_reserve_exact(r).map_err(|_|"AFFINE_PACKED_PROGRAM_HOST_MEMORY")?;
                for &src in &pivot_columns {
                    row.push(if src%cols==dst%cols {
                        g.matrix[dst/cols*rows+src/cols].rem_euclid(i64::from(q)) as u32
                    }else{0});
                }
                map.push(row);
            }
            move_linear.push(map);
        }
        Ok(Self {
            prime: q,
            origin,
            pivot_columns,
            basis,
            move_linear,
            move_deltas,
            physical: Physical::Residue,
        })
    }

    pub(crate) fn compile(graph: &GraphDefinitionV2, adapter: &str) -> Result<Self, &'static str> {
        let width = graph.start.len();
        if width == 0 || graph.generator_names.is_empty() {
            return Err("BITMAP_AFFINE_DIMENSION_LIMIT");
        }
        let mut budget = Budget::default();
        if adapter == "matrix-structural" {
            return structural::compile(graph, &mut budget);
        }
        if width > MAX_WIDTH {
            return Err("BITMAP_AFFINE_DIMENSION_LIMIT");
        }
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
                budget.charge(map_entries(width, generators.len())?)?;
                let mut maps = Vec::new();
                for g in generators {
                    if g.matrix.len() != rows * rows
                        || (p != 2 && g.matrix.chunks_exact(rows).any(|row| row_may_wrap(row, p)))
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
                budget.charge(map_entries(width, generators.len())?)?;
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
                    let mut candidate = CyclicPhase::candidate(&block, &graph.start, generators);
                    if candidate.is_none() && is_prime(block.len() as u32) {
                        budget.charge(4 * block.len() * generators.len())?;
                        candidate = implicit_prime_order(&block, &graph.start, generators);
                    }
                    let (order, phase) = candidate.ok_or("BITMAP_AFFINE_CYCLIC_ORDER")?;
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
                budget.charge(map_entries(m, generators.len())?)?;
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
        let binary_maps = if p == 2 {
            Some(
                maps.iter()
                    .map(|map| BinaryMap::new(map, budget))
                    .collect::<Result<Vec<_>, _>>()?,
            )
        } else {
            None
        };
        let mut rows = BTreeMap::new();
        let mut binary_rows = BTreeMap::new();
        let mut pending = VecDeque::new();
        let mut displacements = Vec::new();
        for (index, (map, translation)) in maps.iter().zip(&translations).enumerate() {
            let image = apply_map(
                map,
                binary_maps.as_ref().map(|maps| &maps[index]),
                &origin,
                p,
                budget,
            )?;
            let displacement: Vec<_> = image
                .iter()
                .zip(translation)
                .zip(&origin)
                .map(|((&a, &b), &o)| {
                    ((u64::from(a) + u64::from(b) + u64::from(p) - u64::from(o)) % u64::from(p))
                        as u32
                })
                .collect();
            if p == 2 {
                insert_binary(&mut binary_rows, &mut pending, displacement.clone(), budget)?;
            } else {
                insert(&mut rows, &mut pending, displacement.clone(), p, budget)?;
            }
            displacements.push(displacement);
        }
        while let Some(vector) = pending.pop_front() {
            for (index, map) in maps.iter().enumerate() {
                let image = apply_map(
                    map,
                    binary_maps.as_ref().map(|maps| &maps[index]),
                    &vector,
                    p,
                    budget,
                )?;
                if p == 2 {
                    insert_binary(&mut binary_rows, &mut pending, image, budget)?;
                } else {
                    insert(&mut rows, &mut pending, image, p, budget)?;
                }
            }
        }
        if p == 2 {
            rows = binary_rows
                .iter()
                .map(|(&pivot, row)| Ok((pivot, binary_unpack(row, width, budget)?)))
                .collect::<Result<_, &'static str>>()?;
        }
        let pivot_columns: Vec<_> = rows.keys().copied().collect();
        let basis: Vec<_> = rows.into_values().collect();
        let packed_basis: Vec<_> = binary_rows.values().collect();
        let mut move_linear = Vec::new();
        let mut move_deltas = Vec::new();
        for (index, (map, displacement)) in maps.iter().zip(&displacements).enumerate() {
            let images = basis
                .iter()
                .map(|row| {
                    apply_map(
                        map,
                        binary_maps.as_ref().map(|maps| &maps[index]),
                        row,
                        p,
                        budget,
                    )
                })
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
                if p == 2 {
                    budget.charge(coefficients.len())?;
                    let mut recovered = vec![0; (width + 63) / 64];
                    budget.charge(recovered.len())?;
                    for (&coefficient, row) in coefficients.iter().zip(&packed_basis) {
                        if coefficient != 0 {
                            budget.charge(recovered.len())?;
                            for (value, &basis) in recovered.iter_mut().zip(row.iter()) {
                                *value ^= basis;
                            }
                        }
                    }
                    if recovered != binary_pack(&target, budget)? {
                        return Err("BITMAP_AFFINE_INVARIANCE_PROOF");
                    }
                    continue;
                }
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
        Ok(Self {
            prime: p,
            origin,
            pivot_columns,
            basis,
            move_linear,
            move_deltas,
            physical,
        })
    }
    pub(crate) fn full_orbit(&self) -> bool {
        if matches!(
            self.physical,
            Physical::Residue | Physical::ResidueSpan | Physical::Quadratic(_)
        ) {
            return false;
        }
        self.move_linear.iter().all(|m| {
            m.iter()
                .enumerate()
                .all(|(i, row)| row.iter().enumerate().all(|(j, &v)| v == u32::from(i == j)))
        })
    }
    pub(crate) fn adapter(&self) -> &'static str {
        match self.physical {
            Physical::Canonical => "matrix-left-gx",
            Physical::Residue => "matrix-residue",
            Physical::ResidueSpan => "matrix-residue-span",
            Physical::Quadratic(_) => "matrix-quadratic",
            Physical::Structural(_) => "matrix-structural",
            Physical::Alphabet(_) => "permutation-symbols",
            Physical::Phases { .. } => "cyclic-complete-local-tables",
        }
    }
    fn ambient_digits(&self, digits: &[u32]) -> Result<Vec<u32>, &'static str> {
        if digits.len() != self.basis.len() || digits.iter().any(|&v| v >= self.prime) {
            return Err("BITMAP_AFFINE_DIGIT_RANGE");
        }
        let mut x = self.origin.clone();
        for (row, &digit) in self.basis.iter().zip(digits) {
            for (value, &coefficient) in x.iter_mut().zip(row) {
                *value = addmul(*value, digit, coefficient, self.prime);
            }
        }
        if let Physical::Quadratic(curvature) = &self.physical {
            let z = digits[0];
            let term = addmul(0, z, z + self.prime - 1, self.prime);
            for (v, &b) in x.iter_mut().zip(curvature) {
                *v = addmul(*v, b, term, self.prime);
            }
        }
        Ok(x)
    }
    pub(crate) fn decode_digits(&self, digits: &[u32]) -> Result<Vec<i64>, &'static str> {
        let x = self.ambient_digits(digits)?;
        match &self.physical {
            Physical::Canonical
            | Physical::Residue
            | Physical::ResidueSpan
            | Physical::Quadratic(_) => Ok(x.into_iter().map(i64::from).collect()),
            Physical::Structural(model) => model.decode(&x, self.prime),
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
    fn physical_coordinates(&self, state: &[i64]) -> Result<Vec<u32>, &'static str> {
        let x: Vec<u32> = match &self.physical {
            Physical::Structural(model) => model.encode(state, self.prime)?,
            Physical::Canonical
            | Physical::Residue
            | Physical::ResidueSpan
            | Physical::Quadratic(_) => state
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
        Ok(x)
    }
    pub(crate) fn encode_digits(&self, state: &[i64]) -> Result<Vec<u32>, &'static str> {
        let x = self.physical_coordinates(state)?;
        let digits: Vec<_> = self
            .pivot_columns
            .iter()
            .map(|&pivot| (x[pivot] + self.prime - self.origin[pivot]) % self.prime)
            .collect();
        if self.ambient_digits(&digits)? != x {
            return Err("BITMAP_STATE_OUTSIDE_AFFINE_HULL");
        }
        Ok(digits)
    }
}

impl AffineRank {
    pub(crate) fn size(&self) -> u64 {
        self.size
    }
    fn ambient(&self, rank: u64) -> Result<Vec<u32>, &'static str> {
        if rank >= self.size {
            return Err("BITMAP_AFFINE_RANK_RANGE");
        }
        let mut remaining = rank;
        let digits: Vec<_> = (0..self.basis.len())
            .map(|_| {
                let digit = (remaining % u64::from(self.prime)) as u32;
                remaining /= u64::from(self.prime);
                digit
            })
            .collect();
        self.ambient_digits(&digits)
    }
    pub(crate) fn unrank(&self, rank: u64) -> Result<Vec<i64>, &'static str> {
        if rank >= self.size {
            return Err("BITMAP_AFFINE_RANK_RANGE");
        }
        let mut remaining = rank;
        let digits: Vec<_> = (0..self.basis.len())
            .map(|_| {
                let digit = (remaining % u64::from(self.prime)) as u32;
                remaining /= u64::from(self.prime);
                digit
            })
            .collect();
        self.decode_digits(&digits)
    }
    pub(crate) fn rank(&self, state: &[i64]) -> Result<u64, &'static str> {
        let x = self.physical_coordinates(state)?;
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
                &mut Budget::default(),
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
}

impl AffineCoordinates {
    fn source_device_layout(&self, layout: Option<&layout::Layout>) -> (Vec<i64>, Vec<u32>, u32) {
        let (kind, k, symbols) = match &self.physical {
            Physical::Canonical | Physical::Residue | Physical::ResidueSpan => (0, 0, vec![0]),
            Physical::Quadratic(_) => (4, 0, vec![0]),
            Physical::Structural(model) => (3, model.physical_width() as u32, vec![0]),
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
        if let Some(layout) = layout {
            metadata.extend(layout.transform.iter().flatten());
        }
        metadata[5] = metadata.len() as u32;
        let mut symbols = symbols;
        if let Physical::Quadratic(curvature) = &self.physical {
            metadata.extend(curvature);
        }
        if let Physical::Structural(model) = &self.physical {
            metadata.extend(model.metadata());
        }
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
            if layout.is_some() {
                LAYOUT_DEVICE_CODEC
            } else {
                DEVICE_CODEC
            },
        )
    }
}

impl AffineRank {
    pub(crate) fn device_layout(&self) -> (Vec<i64>, Vec<u32>, u32) {
        self.coordinates.source_device_layout(self.layout.as_ref())
    }
    pub(crate) fn describe(&self) -> serde_json::Value {
        let mut value = serde_json::json!({"origin":self.origin,"pivot_columns":self.pivot_columns,"basis":self.basis,"move_linear":self.move_linear,"move_deltas":self.move_deltas,"domain":self.size,"adapter":self.adapter(),"full_reachable_orbit_certified":self.full_orbit()});
        if matches!(
            self.physical,
            Physical::Residue | Physical::ResidueSpan | Physical::Quadratic(_)
        ) {
            value["modulus"] = self.prime.into();
            if let Physical::Quadratic(curvature) = &self.physical {
                value["curvature"] = serde_json::json!(curvature);
            }
            value["domain_kind"] = if matches!(self.physical, Physical::Quadratic(_)) {
                "closed-quadratic-curve".into()
            } else if matches!(self.physical, Physical::ResidueSpan) {
                "closed-free-submodule".into()
            } else {
                "closed-modular-box".into()
            };
        } else {
            value["prime"] = self.prime.into();
            value["domain_kind"] = "invariant-affine-hull".into();
        }
        if let Physical::Structural(model) = &self.physical {
            value["matrix_structure"] = model.describe();
            value["device_metadata_words"] = self.device_layout().1.len().into();
        }
        if let Some(layout) = &self.layout {
            value["layout"] = layout.describe(&self.pivot_columns, self.origin.len());
        }
        value
    }
    pub(crate) fn codec_name(&self) -> &'static str {
        if self.layout.is_some() {
            "affine-layout-v1"
        } else if matches!(self.physical, Physical::Structural(_)) {
            "matrix-structural-affine-v1"
        } else if matches!(self.physical, Physical::Residue) {
            "matrix-residue-v1"
        } else if matches!(self.physical, Physical::ResidueSpan) {
            "matrix-residue-span-v1"
        } else if matches!(self.physical, Physical::Quadratic(_)) {
            "matrix-quadratic-v1"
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

    #[test]
    fn binary_closure_budget_refuses_instead_of_returning_an_initial_span() {
        // Setup admits the first displacement, but the next closure action
        // exhausts the same work guard. No partial coordinate plan escapes.
        let mut budget = Budget(Some(15));
        let result = AffineCoordinates::lower(
            2,
            vec![0, 0],
            vec![vec![vec![1, 0], vec![0, 1]]],
            vec![vec![1, 0]],
            Physical::Canonical,
            &mut budget,
        );
        assert_eq!(result.err(), Some("BITMAP_AFFINE_COMPILE_WORK_LIMIT"));
    }

    #[test]
    fn coordinate_hull_survives_scalar_overflow_without_claiming_full_orbit() {
        let mut start = vec![0; 67];
        start[0] = 1;
        let graph = make_graph(
            start,
            GraphAction::Permutation {
                degree: 67,
                generators: vec![(0..67).map(|i| (i + 1) % 67).collect()],
            },
        );
        let coordinates = AffineCoordinates::compile(&graph, "permutation").unwrap();
        assert_eq!(coordinates.basis.len(), 66);
        assert!(!coordinates.full_orbit());
        assert_eq!(
            AffineRank::compile(&graph, "permutation").err(),
            Some("BITMAP_AFFINE_DOMAIN_OVERFLOW")
        );
        let mut state = graph.start.clone();
        for _ in 0..67 {
            let digits = coordinates.encode_digits(&state).unwrap();
            assert_eq!(coordinates.decode_digits(&digits).unwrap(), state);
            let next: Vec<_> = coordinates.move_linear[0]
                .iter()
                .zip(&coordinates.move_deltas[0])
                .map(|(row, &bias)| {
                    row.iter()
                        .zip(&digits)
                        .fold(bias, |sum, (&a, &b)| addmul(sum, a, b, coordinates.prime))
                })
                .collect();
            state = graph.successor(&state, 0).unwrap();
            assert_eq!(coordinates.decode_digits(&next).unwrap(), state);
        }
        assert_eq!(state, graph.start);
    }

    fn check_host_bridge_fixture(plan: &AffineRank, name: &str) {
        let fixtures: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../tests/fixtures/matrix-structural-native-v1.json"
        ))
        .unwrap();
        assert_eq!(plan.describe(), fixtures[name]);
        assert_eq!(
            serde_json::json!(plan.device_layout().1),
            fixtures["device_metadata"][name]
        );
    }

    #[test]
    fn quadratic_projection_matches_original_labels_and_device_metadata() {
        for (q, stride) in [
            (12u32, 1),
            (17, 1),
            ((1 << 25) + 32, 1),
            (1024, 5),
            (1009, 7),
        ] {
            let mut moves: Vec<_> = [0i64, stride, stride]
                .into_iter()
                .map(|b| MatrixGeneratorV2 {
                    matrix: vec![2, 0, b, 4 * b, 4, b * b, 0, 0, 1],
                    modulo: q,
                })
                .collect();
            let graph = make_graph(
                vec![0, 0, 1],
                GraphAction::Matrix {
                    rows: 3,
                    cols: 1,
                    generators: moves.clone(),
                },
            );
            let plan = AffineRank::compile(&graph, "matrix-quadratic").unwrap();
            assert_eq!(plan.size(), u64::from(q));
            assert!(!plan.full_orbit());
            let (_, meta, codec) = plan.device_layout();
            assert_eq!(codec, DEVICE_CODEC);
            assert_eq!(meta[3], 4);
            assert_eq!(&meta[meta[5] as usize..], &[0, 1, 0]);
            assert_eq!(plan.describe()["curvature"], serde_json::json!([0, 1, 0]));
            assert!(plan.rank(&[0, 1, 1]).is_err());
            let program = plan.transition_program().unwrap();
            for x in (0..q.min(17)).chain([q - 1]) {
                let id = u64::from(x);
                let state = plan.unrank(id).unwrap();
                assert_eq!(state, vec![id as i64, (id * id % u64::from(q)) as i64, 1]);
                assert_eq!(plan.rank(&state).unwrap(), id);
                for label in 0..moves.len() {
                    assert_eq!(
                        plan.unrank(step(&program, label, id)).unwrap(),
                        graph.successor(&state, label).unwrap()
                    );
                }
            }
            moves.push(MatrixGeneratorV2 {
                matrix: vec![1, 0, 0, 1, 1, 0, 0, 0, 1],
                modulo: q,
            });
            let bad = make_graph(
                vec![0, 0, 1],
                GraphAction::Matrix {
                    rows: 3,
                    cols: 1,
                    generators: moves,
                },
            );
            assert!(AffineRank::compile(&bad, "matrix-quadratic").is_err());
        }
    }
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
    pub(super) fn step(program: &[u64], label: usize, mut rank: u64) -> u64 {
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
    // Independent reader of the sparse binary wire format. Compare against
    // original physical actions, not the compiler's internal matrix evaluator.
    fn binary_step(program: &binary::BinaryProgram, label: usize, source: u64) -> u64 {
        let words = &program.words;
        if !program.mixed {
            return source ^ words[label];
        }
        if words[0] == PROGRAM_TAG {
            return step(words, label, source);
        }
        assert_eq!(words[0], binary::TAG);
        let r = words[1] as usize;
        assert!(source < 1u64 << r);
        assert!(label < words[2] as usize);
        let begin = words[3 + label] as usize;
        let end = words[4 + label] as usize;
        assert_eq!(end - begin, 2 + 2 * words[begin + 1] as usize);
        let mut target = source ^ words[begin];
        for pair in words[begin + 2..end].chunks_exact(2) {
            let mut parity = 0;
            for bit in 0..r {
                parity ^= ((source >> bit) & (pair[1] >> bit)) & 1;
            }
            target ^= parity << pair[0];
        }
        target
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
            3 => {
                assert_eq!(metadata[aux], 1);
                let width = metadata[aux + 1] as usize;
                let e = metadata[aux + 2] as usize;
                let offsets = aux + 4 + width + m + 1 + 2 * e;
                let data = offsets + width + 1;
                Ok((0..width)
                    .map(|row| {
                        let mut value = metadata[aux + 4 + row];
                        for at in
                            metadata[offsets + row] as usize..metadata[offsets + row + 1] as usize
                        {
                            value = addmul(
                                value,
                                metadata[data + 2 * at + 1],
                                x[metadata[data + 2 * at] as usize],
                                p,
                            );
                        }
                        i64::from(value)
                    })
                    .collect())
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
                3 => {
                    let aux = metadata[5] as usize;
                    let width = metadata[aux + 1] as usize;
                    let offsets = aux + 4 + width;
                    let data = offsets + m + 1;
                    let mut sum = 0;
                    for at in
                        metadata[offsets + column] as usize..metadata[offsets + column + 1] as usize
                    {
                        let physical = state[metadata[data + 2 * at] as usize];
                        if physical < 0 || physical >= i64::from(p) {
                            return Err("noncanonical physical coordinate");
                        }
                        sum = addmul(sum, metadata[data + 2 * at + 1], physical as u32, p);
                    }
                    Some(sum)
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
    #[test]
    fn structural_heisenberg_fits_native_proof_budget() {
        let mut start = vec![0; 256];
        for i in 0..16 {
            start[i * 17] = 1;
        }
        let mut generators = Vec::new();
        for k in 1..15 {
            for index in [k, 16 * k + 15] {
                let mut matrix = start.clone();
                matrix[index] = 1;
                generators.push(MatrixGeneratorV2 { matrix, modulo: 2 });
            }
        }
        let graph = make_graph(
            start,
            GraphAction::Matrix {
                rows: 16,
                cols: 16,
                generators,
            },
        );
        let plan = AffineRank::compile(&graph, "matrix-structural").unwrap();
        assert_eq!(plan.describe()["matrix_structure"]["ambient_elements"], 29);
    }

    fn compare_original(graph: &GraphDefinitionV2, adapter: &str, count: usize) -> AffineRank {
        graph.validate().unwrap();
        let plan = AffineRank::compile(graph, adapter).unwrap();
        compare_plan(graph, plan, count)
    }
    fn compare_plan(graph: &GraphDefinitionV2, plan: AffineRank, count: usize) -> AffineRank {
        let program = plan.transition_program().unwrap();
        let sparse = plan.sparse_program().unwrap();
        assert_eq!(
            sparse.describe(&plan)["original_generators"],
            graph.generator_names.len()
        );
        let binary = (plan.prime == 2).then(|| plan.binary_program().unwrap());
        if let Some(binary) = &binary {
            assert_eq!(
                binary.describe(&plan)["original_generators"],
                graph.generator_names.len()
            );
        }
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
                    assert_eq!(sparse::step(&sparse, label, code), target);
                    if let Some(binary) = &binary {
                        assert_eq!(binary_step(binary, label, code), target);
                    }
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
    #[test]
    fn binary_translations_use_original_masks_and_layout_without_losing_labels() {
        let graph = make_graph(
            vec![-7, 19, -7, 19, -7, 19],
            GraphAction::Permutation {
                degree: 6,
                generators: vec![
                    vec![1, 0, 2, 3, 4, 5],
                    vec![0, 1, 3, 2, 4, 5],
                    vec![0, 1, 2, 3, 5, 4],
                    vec![1, 0, 2, 3, 4, 5],
                    vec![0, 1, 2, 3, 4, 5],
                ],
            },
        );
        let plan = compare_original(&graph, "cyclic", 8);
        let compiled = plan.binary_program().unwrap();
        assert!(!compiled.mixed);
        assert_eq!(compiled.words, vec![1, 2, 4, 1, 0]);
        assert_eq!(compiled.describe(&plan)["mode"], "xor-masks-v1");
        let forced = plan.compile_binary(ProgramMode::Delta).unwrap();
        assert!(forced.mixed);
        assert_eq!(forced.describe(&plan)["mode"], "binary-delta-rows-v1");
        for code in 0..plan.size() {
            for label in 0..graph.generator_names.len() {
                assert_eq!(
                    binary_step(&forced, label, code),
                    code ^ compiled.words[label]
                );
            }
        }
        let q = vec![vec![1, 0, 0], vec![0, 1, 1], vec![0, 0, 1]];
        let changed = plan
            .clone()
            .with_layout(&layout_request(&plan, &q, &q, &[0]), 2)
            .unwrap();
        let changed = compare_plan(&graph, changed, 8);
        assert_eq!(changed.binary_program().unwrap().words, vec![1, 2, 6, 1, 0]);
        // A nonbinary certificate remains executable using old tagged code.
        let p3 = AffineRank::compile(&phase_fixture(3, true), "cyclic").unwrap();
        assert_eq!(
            p3.binary_program().err(),
            Some("BITMAP_AFFINE_BINARY_REQUIRES_PRIME_TWO")
        );
        // A one-digit noninvertible action has a smaller full tagged program;
        // the truthful selected mode must remain full affine in that case.
        let reset = make_graph(
            vec![1],
            GraphAction::Matrix {
                rows: 1,
                cols: 1,
                generators: vec![
                    MatrixGeneratorV2 {
                        matrix: vec![0],
                        modulo: 2,
                    },
                    MatrixGeneratorV2 {
                        matrix: vec![1],
                        modulo: 2,
                    },
                ],
            },
        );
        let reset = compare_original(&reset, "matrix", 2);
        assert_eq!(
            reset.binary_program().unwrap().describe(&reset)["mode"],
            "tagged-affine-v1"
        );
        assert_eq!(
            reset.sparse_program().unwrap().describe(&reset)["mode"],
            "tagged-affine-v1"
        );
    }
    #[test]
    fn delta_program_request_obeys_decoder_and_program_limits() {
        use std::ffi::OsStr;

        let delta = Some(OsStr::new("delta"));
        let auto = Some(OsStr::new("auto"));
        for value in [None, auto] {
            assert_eq!(
                AffineRank::program_mode(value, false, false),
                Ok(ProgramMode::Auto)
            );
        }
        assert_eq!(
            AffineRank::program_mode(delta, false, false),
            Err("BITMAP_AFFINE_DELTA_REQUIRES_GENERATOR")
        );
        assert_eq!(
            AffineRank::program_mode(delta, true, true),
            Err("BITMAP_AFFINE_GENERATION_OPTIONS_CONFLICT")
        );
        assert_eq!(
            AffineRank::program_mode(Some(OsStr::new("unknown")), true, false),
            Err("BITMAP_AFFINE_PROGRAM_OPTION")
        );

        // Each label adds an offset and two counts (or bias and count).
        // Reset adds a single changed row in GF(2), or one bias, row and
        // coefficient for prime delta. Identity labels add nothing else.
        for binary in [true, false] {
            let mode = AffineRank::program_mode(delta, binary, !binary).unwrap();
            assert_eq!(mode, ProgramMode::Delta);
            let (prime, resets, words) = if binary {
                (2, 2, 4 + 2 * 2)
            } else {
                (3, 1, 5 + 2 * 3)
            };
            let labels = (MAX_PROGRAM - words) / 3;
            let graph = make_graph(
                vec![1],
                GraphAction::Matrix {
                    rows: 1,
                    cols: 1,
                    generators: (0..labels)
                        .map(|i| MatrixGeneratorV2 {
                            matrix: vec![i64::from(i >= resets)],
                            modulo: prime,
                        })
                        .collect(),
                },
            );
            graph.validate().unwrap();
            let mut plan = AffineRank::compile(&graph, "matrix").unwrap();
            let check = |receipt: serde_json::Value, step: &dyn Fn(usize, u64) -> u64| {
                assert_eq!(receipt["program_words"], MAX_PROGRAM);
                assert_eq!(receipt["original_generators"], labels);
                for code in 0..plan.size() {
                    let state = plan.unrank(code).unwrap();
                    // Check both distinct actions and the final offset.
                    for label in [0, resets, labels - 1] {
                        let child = graph.successor(&state, label).unwrap();
                        assert_eq!(plan.unrank(step(label, code)).unwrap(), child);
                    }
                }
            };
            if binary {
                let p = plan.compile_binary(mode).unwrap();
                assert_eq!(p.describe(&plan)["mode"], "binary-delta-rows-v1");
                check(p.describe(&plan), &|label, code| {
                    binary_step(&p, label, code)
                });
            } else {
                let p = plan.compile_sparse(mode).unwrap();
                assert_eq!(p.describe(&plan)["mode"], "prime-delta-rows-v1");
                check(p.describe(&plan), &|label, code| {
                    sparse::step(&p, label, code)
                });
            }

            // One additional identity would exceed the decoder's bound.
            // The smaller historical program still fits, but cannot replace
            // an explicitly requested representation.
            plan.move_linear.push(vec![vec![1]]);
            plan.move_deltas.push(vec![0]);
            if binary {
                assert_eq!(plan.binary_program().unwrap().words[0], PROGRAM_TAG);
                assert_eq!(
                    plan.compile_binary(mode).err(),
                    Some("BITMAP_AFFINE_BINARY_PROGRAM_LIMIT")
                );
            } else {
                assert_eq!(plan.sparse_program().unwrap().words[0], PROGRAM_TAG);
                assert_eq!(
                    plan.compile_sparse(mode).err(),
                    Some("BITMAP_AFFINE_SPARSE_PROGRAM_LIMIT")
                );
            }
        }
    }

    fn independent_phase_fixture(p: usize, blocks: usize, periodic: bool) -> GraphDefinitionV2 {
        let n = p * if periodic { 2 } else { 1 };
        let mut start = Vec::new();
        for block in 0..blocks {
            for i in 0..n {
                start.push(if i % p == 0 {
                    (1i64 << 40) + block as i64
                } else {
                    -40 - block as i64
                });
            }
        }
        let mut moves = Vec::new();
        for block in 0..blocks {
            for reflection in [false, true] {
                let mut action: Vec<_> = (0..start.len() as u32).collect();
                for i in 0..n {
                    let target = if reflection { (n - i) % n } else { (i + 1) % n };
                    action[block * n + i] = (block * n + target) as u32;
                }
                moves.push(action);
            }
        }
        make_graph(
            start,
            GraphAction::Permutation {
                degree: (blocks * n) as u32,
                generators: moves,
            },
        )
    }
    #[test]
    fn prime_sparse_rows_match_original_actions_layers_labels_and_layout() {
        for p in [3usize, 5, 7] {
            let mut graph = independent_phase_fixture(p, 3, true);
            if let GraphAction::Permutation { generators, .. } = &mut graph.action {
                generators.push(generators[0].clone());
                generators.push((0..graph.start.len() as u32).collect());
            }
            graph.generator_names.push("duplicate-rotation".into());
            graph.generator_names.push("identity".into());
            assert_eq!(graph.successor(&graph.start, 1).unwrap(), graph.start);
            let plan = compare_original(&graph, "cyclic", p.pow(3));
            assert_eq!(plan.basis.len(), 3);
            let program = plan.sparse_program().unwrap();
            let receipt = program.describe(&plan);
            assert_eq!(receipt["mode"], "prime-delta-rows-v1");
            assert_eq!(receipt["program_words"], 49);
            assert_eq!(
                receipt["changed_rows"],
                serde_json::json!([0, 1, 0, 1, 0, 1, 0, 0])
            );
            assert_eq!(receipt["nonzero_coefficients"], receipt["changed_rows"]);
            assert_eq!(
                receipt["nonzero_biases"],
                serde_json::json!([1, 0, 1, 0, 1, 0, 1, 0])
            );
            // Both transformed rows read the old first digit. Sequential
            // in-place updates would change the second row's source value.
            let q = vec![vec![1, 1, 0], vec![1, 2, 0], vec![0, 0, 1]];
            let inverse = vec![
                vec![2, p as u32 - 1, 0],
                vec![p as u32 - 1, 1, 0],
                vec![0, 0, 1],
            ];
            let changed = plan
                .clone()
                .with_layout(&layout_request(&plan, &q, &inverse, &[]), 1)
                .unwrap();
            assert_eq!(
                changed.sparse_program().unwrap().describe(&changed)["mode"],
                "prime-delta-rows-v1"
            );
            compare_plan(&graph, changed, p.pow(3));
        }
    }
    #[test]
    fn prime_sparse_program_removes_full_matrix_word_limit_without_changing_domain() {
        let graph = independent_phase_fixture(3, 18, false);
        graph.validate().unwrap();
        let plan = AffineRank::compile(&graph, "cyclic").unwrap();
        assert_eq!(plan.size(), 3u64.pow(18));
        assert_eq!(plan.basis.len(), 18);
        assert!(plan.transition_program().is_none());
        let program = plan.sparse_program().unwrap();
        assert_eq!(program.describe(&plan)["mode"], "prime-delta-rows-v1");
        assert_eq!(program.words.len(), 221);
        // This is a compilation-boundary witness, not a second large BFS.
        // Check real original actions at rank and owner-interval boundaries.
        for code in [0, 1, 3u64.pow(17) - 1, 3u64.pow(17), plan.size() - 1] {
            let state = plan.unrank(code).unwrap();
            assert_eq!(plan.rank(&state).unwrap(), code);
            for label in 0..graph.generator_names.len() {
                let child = graph.successor(&state, label).unwrap();
                let target = sparse::step(&program, label, code);
                assert_eq!(plan.unrank(target).unwrap(), child);
                assert_eq!(plan.rank(&child).unwrap(), target);
            }
        }
        let mut malformed = plan.clone();
        malformed.move_linear[0][0][0] = malformed.prime;
        assert_eq!(
            malformed.sparse_program().err(),
            Some("BITMAP_AFFINE_SPARSE_PROGRAM_SHAPE")
        );
        let mut overflow = plan.clone();
        overflow.basis.resize(41, vec![0; 18]);
        assert_eq!(
            overflow.sparse_program().err(),
            Some("BITMAP_AFFINE_DOMAIN_OVERFLOW")
        );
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
    fn hidden_translation_keeps_all_original_labels() {
        let graph = make_graph(
            vec![1, 0, 0, 0, 0, 1, 0, 0, 0, 0],
            GraphAction::Permutation {
                degree: 10,
                generators: vec![
                    vec![0, 4, 3, 2, 1, 5, 9, 8, 7, 6],
                    vec![1, 0, 4, 3, 2, 6, 5, 9, 8, 7],
                    vec![1, 0, 4, 3, 2, 6, 5, 9, 8, 7],
                ],
            },
        );
        let plan = compare_original(&graph, "cyclic", 5);
        assert_eq!(plan.basis.len(), 1);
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
    fn residue_span_binds_the_rank_and_decodes_full_output_before_box_size_checks() {
        let q = (1u32 << 21) + 32;
        // Simultaneous x -> 2x+b, y -> 2y+3b. The extra two coordinates
        // in the second case take the ambient box beyond u64.
        for weights in [vec![1, 3], vec![1, 3, 5, 7]] {
            let n = weights.len() + 1;
            let mut start = vec![0; n];
            start[n - 1] = 1;
            let mut generators = Vec::new();
            for b in 0..2 {
                let mut matrix = vec![0; n * n];
                for (i, &w) in weights.iter().enumerate() {
                    matrix[i * n + i] = 2;
                    matrix[i * n + n - 1] = i64::from(w) * b;
                }
                matrix[n * n - 1] = 1;
                generators.push(MatrixGeneratorV2 { matrix, modulo: q });
            }
            let graph = make_graph(
                start,
                GraphAction::Matrix {
                    rows: n as u32,
                    cols: 1,
                    generators,
                },
            );
            graph.validate().unwrap();
            let plan = AffineRank::compile(&graph, "matrix-residue-span").unwrap();
            let mut row = weights;
            row.push(0);
            assert_eq!(plan.codec_name(), "matrix-residue-span-v1");
            assert_eq!(
                plan.describe(),
                serde_json::json!({
                    "adapter": "matrix-residue-span", "modulus": q, "origin": graph.start,
                    "domain_kind": "closed-free-submodule", "domain": q,
                    "pivot_columns": [0], "basis": [row],
                    "move_deltas": [[0],[1]], "move_linear": [[[2]],[[2]]],
                    "full_reachable_orbit_certified": false,
                })
            );
            let box_plan = AffineRank::compile(&graph, "matrix-residue");
            if n == 3 {
                assert_eq!(box_plan.unwrap().size(), u64::from(q).pow(2));
            } else {
                assert_eq!(box_plan.unwrap_err(), "BITMAP_AFFINE_DOMAIN_OVERFLOW");
            }
            let program = plan.transition_program().unwrap();
            let domain = u64::from(q);
            assert_eq!(program, vec![u64::MAX, domain, 1, 2, 0, 2, 1, 2]);
            for id in [0, 1, domain / 2, domain - 1] {
                let state = decode_flat(&plan, id).unwrap();
                assert_eq!(state[0], id as i64);
                assert_eq!(state[1], (3 * id % domain) as i64);
                assert_eq!(state[n - 1], 1);
                assert_eq!(rank_flat(&plan, &state).unwrap(), id);
                for label in 0..graph.generator_count() {
                    let child = graph.successor(&state, label).unwrap();
                    assert_eq!(
                        decode_flat(&plan, step(&program, label, id)).unwrap(),
                        child
                    );
                }
            }
            let mut invalid = graph.start.clone();
            invalid[1] = 1;
            assert!(plan.rank(&invalid).is_err());
            assert!(plan.sparse_program().is_err());
            assert!(plan.binary_program().is_err());
            assert!(plan.with_layout("{}", 2).is_err());
            assert!(PackedAffine::compile(&graph, "matrix-residue-span").is_err());
        }
    }

    #[test]
    fn residue_span_closes_before_canonical_pivot_order_and_preserves_original_labels() {
        let graph_with = |moves: Vec<Vec<i64>>| {
            make_graph(
                vec![0, 0, 0, 1],
                GraphAction::Matrix {
                    rows: 4,
                    cols: 1,
                    generators: moves
                        .into_iter()
                        .map(|matrix| MatrixGeneratorV2 { matrix, modulo: 6 })
                        .collect(),
                },
            )
        };
        let shift = |a, b, c| vec![1, 0, 0, a, 0, 1, 0, b, 0, 0, 1, c, 0, 0, 0, 1];
        // First pivot is 1 (2 is not a unit). Inverting 5 gives [4,1,5,0].
        // The second pivot is 0. Back substitution must clear the 4 before
        // the pivot pairs are sorted for the existing device rank decoder.
        let shifts = graph_with(vec![shift(2, 5, 1), shift(1, 0, 0)]);
        let plan = AffineRank::compile(&shifts, "matrix-residue-span").unwrap();
        assert_eq!(plan.pivot_columns, vec![0, 1]);
        assert_eq!(plan.basis, vec![vec![1, 0, 0, 0], vec![0, 1, 5, 0]]);
        assert_eq!(plan.move_deltas, vec![vec![2, 5], vec![1, 0]]);
        assert!(!plan.full_orbit());
        // Seed-fixing x += y generates a second direction after shifting y,z.
        let shear = vec![1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
        let coupled = graph_with(vec![shear, shift(0, 1, 1), shift(0, 1, 1)]);
        let plan = AffineRank::compile(&coupled, "matrix-residue-span").unwrap();
        assert_eq!(plan.basis, vec![vec![1, 0, 0, 0], vec![0, 1, 1, 0]]);
        assert_eq!(plan.move_linear[0], vec![vec![1, 1], vec![0, 1]]);
        for graph in [&shifts, &coupled] {
            graph.validate().unwrap();
            let plan = AffineRank::compile(graph, "matrix-residue-span").unwrap();
            assert_eq!(plan.size(), 36);
            let program = plan.transition_program().unwrap();
            for id in 0..plan.size() {
                let state = decode_flat(&plan, id).unwrap();
                assert_eq!(plan.rank(&state).unwrap(), id);
                assert_eq!(rank_flat(&plan, &state).unwrap(), id);
                for label in 0..graph.generator_count() {
                    let child = graph.successor(&state, label).unwrap();
                    assert_eq!(plan.unrank(step(&program, label, id)).unwrap(), child);
                }
            }
        }
        // A nonzero non-unit residual after a successful first insertion is
        // not a dependency. Refuse this proposal without disabling the box.
        let torsion = graph_with(vec![shift(1, 0, 0), shift(1, 2, 4)]);
        assert_eq!(
            AffineRank::compile(&torsion, "matrix-residue-span").unwrap_err(),
            "BITMAP_MATRIX_RESIDUE_SPAN_NO_UNIT_PIVOT"
        );
        assert_eq!(
            AffineRank::compile(&torsion, "matrix-residue")
                .unwrap()
                .size(),
            216
        );
        let full = graph_with(vec![shift(1, 0, 0), shift(0, 1, 0)]);
        assert_eq!(
            AffineRank::compile(&full, "matrix-residue-span").unwrap_err(),
            "BITMAP_MATRIX_RESIDUE_SPAN_NOT_SMALLER"
        );
    }

    #[test]
    fn matrix_residue_push_has_the_exact_i64_archive_codec_and_label_order() {
        let q = (1u32 << 25) + 32;
        let graph = make_graph(
            vec![0, 1],
            GraphAction::Matrix {
                rows: 2,
                cols: 1,
                generators: vec![
                    MatrixGeneratorV2 {
                        matrix: vec![2, 0, 0, 1],
                        modulo: q,
                    },
                    MatrixGeneratorV2 {
                        matrix: vec![2, 1, 0, 1],
                        modulo: q,
                    },
                ],
            },
        );
        graph.validate().unwrap();
        let plan = AffineRank::compile(&graph, "matrix-residue").unwrap();
        assert_eq!(plan.codec_name(), "matrix-residue-v1");
        assert_eq!(
            plan.describe(),
            serde_json::json!({
                "adapter": "matrix-residue", "modulus": q, "origin": [0,1],
                "domain_kind": "closed-modular-box", "domain": q,
                "pivot_columns": [0], "basis": [[1,0]],
                "move_deltas": [[0],[1]], "move_linear": [[[2]],[[2]]],
                "full_reachable_orbit_certified": false,
            })
        );
        let program = plan.transition_program().unwrap();
        let q = u64::from(q);
        assert_eq!(program, vec![u64::MAX, q, 1, 2, 0, 2, 1, 2]);
        for rank in [0, 1, 63, 64, q / 2 - 1, q / 2, q - 1] {
            let state = vec![rank as i64, 1];
            assert_eq!(decode_flat(&plan, rank).unwrap(), state);
            assert_eq!(rank_flat(&plan, &state).unwrap(), rank);
            for label in 0..2 {
                let child = graph.successor(&state, label).unwrap();
                let child_rank = step(&program, label, rank);
                assert_eq!(child_rank, plan.rank(&child).unwrap());
                assert_eq!(decode_flat(&plan, child_rank).unwrap(), child);
            }
        }
        assert!(plan.rank(&[0, 0]).is_err());
        assert!(plan.sparse_program().is_err());
        assert!(plan.binary_program().is_err());
        assert!(plan.with_layout("{}", 2).is_err());
        let packed = PackedAffine::compile(&graph, "matrix-residue").unwrap();
        assert_eq!(packed.receipt["domain_kind"], "closed-modular-box");
        assert!(AffineRank::compile(&graph, "matrix").is_err());
    }

    #[test]
    fn residue_closure_preserves_frozen_columns_and_does_not_certify_reachability() {
        // The first generator fixes the seed. The second changes y by -2,
        // exposing x' = x + 2y. The 6x in the last row always vanishes.
        let graph = make_graph(
            vec![1, 0, 0, 0, 1, 0],
            GraphAction::Matrix {
                rows: 3,
                cols: 2,
                generators: vec![
                    MatrixGeneratorV2 {
                        matrix: vec![1, 2, 0, 0, 1, 0, 6, 0, 1],
                        modulo: 6,
                    },
                    MatrixGeneratorV2 {
                        matrix: vec![1, 0, 0, 0, 1, -2, 0, 0, 1],
                        modulo: 6,
                    },
                ],
            },
        );
        graph.validate().unwrap();
        let plan = AffineRank::compile(&graph, "matrix-residue").unwrap();
        assert_eq!(plan.pivot_columns, vec![0, 2]);
        assert_eq!(plan.size(), 36);
        assert!(!plan.full_orbit());
        let program = plan.transition_program().unwrap();
        for code in 0..plan.size() {
            let state = decode_flat(&plan, code).unwrap();
            assert_eq!(plan.rank(&state).unwrap(), code);
            for label in 0..graph.generator_count() {
                assert_eq!(
                    plan.unrank(step(&program, label, code)).unwrap(),
                    graph.successor(&state, label).unwrap()
                );
            }
        }
        let mut seen = BTreeSet::from([0]);
        let mut queue = VecDeque::from([0]);
        while let Some(rank) = queue.pop_front() {
            for label in 0..graph.generator_count() {
                let next = step(&program, label, rank);
                if seen.insert(next) {
                    queue.push_back(next);
                }
            }
        }
        assert_eq!(seen.len(), 9);
        let shift = make_graph(
            vec![0, 1],
            GraphAction::Matrix {
                rows: 2,
                cols: 1,
                generators: vec![MatrixGeneratorV2 {
                    matrix: vec![1, 2, 0, 1],
                    modulo: 6,
                }],
            },
        );
        assert!(!AffineRank::compile(&shift, "matrix-residue")
            .unwrap()
            .full_orbit());
    }

    #[test]
    fn residue_rejects_invalid_or_unrepresentable_actions_before_lowering() {
        let compile = |seed: Vec<i64>, coefficient: i64, a: u32, b: u32| {
            let graph = make_graph(
                seed.clone(),
                GraphAction::Matrix {
                    rows: 1,
                    cols: seed.len() as u32,
                    generators: vec![
                        MatrixGeneratorV2 {
                            matrix: vec![coefficient],
                            modulo: a,
                        },
                        MatrixGeneratorV2 {
                            matrix: vec![2],
                            modulo: b,
                        },
                    ],
                },
            );
            AffineRank::compile(&graph, "matrix-residue")
        };
        for q in [0, 1, 2, 7, 1 << 31] {
            assert!(compile(vec![1], 3, q, q).is_err());
        }
        assert!(compile(vec![1], 3, 6, 9).is_err());
        assert!(compile(vec![-1], 3, 6, 6).is_err());
        assert!(compile(vec![6], 3, 6, 6).is_err());
        assert!(compile(vec![0; 65], 3, 6, 6).is_err());
        assert_eq!(
            compile(vec![1], i64::MIN, 6, 6).unwrap_err(),
            "BITMAP_AFFINE_MATRIX_WRAP_PROOF"
        );
        assert_eq!(
            compile(vec![1; 3], 2, 1 << 30, 1 << 30).unwrap_err(),
            "BITMAP_AFFINE_DOMAIN_OVERFLOW"
        );
        let mut last = vec![0; 64];
        last[63] = 1;
        assert_eq!(compile(last, 2, 6, 6).unwrap().pivot_columns, vec![63]);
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
        assert_eq!(
            plan.binary_program().unwrap().describe(&plan)["mode"],
            "binary-delta-rows-v1"
        );
        assert_eq!(plan.pivot_columns, [1, 2, 5]);
        assert!(!plan.full_orbit());
        assert_eq!(plan.size(), 8);
        assert!(plan.basis.iter().any(|row| row[2] != 0));
        let mut outside = graph.start.clone();
        outside[0] = 0;
        assert!(plan.rank(&outside).is_err());
        let structural = compare_original(&graph, "matrix-structural", 8);
        assert_eq!(structural.origin.len(), 3);
        assert_eq!(structural.size(), plan.size());
        check_host_bridge_fixture(&structural, "upper");
        assert!(!structural.full_orbit());
        assert!(structural.rank(&outside).is_err());
        assert!(rank_flat(&structural, &outside).is_err());
        assert_eq!(
            structural.describe()["matrix_structure"]["variable_entries"],
            serde_json::json!([1, 2, 5])
        );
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
    fn cyclic_rank_layout_preserves_sparse_orbit_when_owners_change() {
        use super::super::BitmapPartition;

        // Independent sign changes reach four points of the nine-slot hull.
        // A shear moves one child from rank 3 to 4, crossing owners at P=2.
        let graph = make_graph(
            vec![1, 1],
            GraphAction::Matrix {
                rows: 2,
                cols: 1,
                generators: vec![
                    MatrixGeneratorV2 {
                        matrix: vec![2, 0, 0, 1],
                        modulo: 3,
                    },
                    MatrixGeneratorV2 {
                        matrix: vec![1, 0, 0, 2],
                        modulo: 3,
                    },
                ],
            },
        );
        let plan = AffineRank::compile(&graph, "matrix").unwrap();
        let q = vec![vec![1, 1], vec![0, 1]];
        let inverse = vec![vec![1, 2], vec![0, 1]];
        let mut request: serde_json::Value =
            serde_json::from_str(&layout_request(&plan, &q, &inverse, &[])).unwrap();
        request["schema"] = 2.into();
        request["owner_mode"] = "cyclic_rank".into();
        request["owner_world"] = 2.into();
        let changed = plan.clone().with_layout(&request.to_string(), 2).unwrap();
        assert_eq!(changed.codec_name(), "affine-layout-v1");
        assert_eq!(changed.size(), 9);
        assert!(!changed.full_orbit());
        let description = changed.describe();
        let proof = &description["layout"];
        assert_eq!(proof["execution_status"], "NATIVE_CYCLIC_LAYOUT_V2");
        for key in ["schema", "owner_axes", "owner_mode", "owner_world"] {
            assert_eq!(proof[key], request[key]);
        }
        let partition = BitmapPartition::new(changed.size(), 2).unwrap();
        let child = graph.successor(&graph.start, 1).unwrap();
        assert_eq!(
            partition.locate(plan.rank(&child).unwrap()).unwrap(),
            (1, 1)
        );
        assert_eq!(
            partition.locate(changed.rank(&child).unwrap()).unwrap(),
            (0, 2)
        );
        for code in 0..plan.size() {
            let state = plan.unrank(code).unwrap();
            let (owner, local) = partition.locate(changed.rank(&state).unwrap()).unwrap();
            let routed = partition.reconstruct(owner, local).unwrap();
            assert_eq!(changed.unrank(routed).unwrap(), state);
        }
        // Compares every labelled edge, sparse program and decoded layer to GX.
        compare_plan(&graph, changed, 4);
    }

    #[test]
    fn interval_rank_layout_routes_transformed_labelled_actions() {
        use super::super::BitmapPartition;
        use crate::segmented_strategy::{balanced_interval_ordinal, balanced_interval_owner_id};

        // Noncommuting generators, an identity and a duplicate. The shear
        // transfers a low digit into the high digit across unequal intervals.
        for (prime, adapter) in [(2, "matrix"), (3, "matrix-structural")] {
            let identity = vec![1, 0, 0, 0, 1, 0, 0, 0, 1];
            let mut a = identity.clone();
            let mut b = identity.clone();
            a[1] = 1;
            b[5] = 1;
            let graph = make_graph(
                identity.clone(),
                GraphAction::Matrix {
                    rows: 3,
                    cols: 3,
                    generators: [a.clone(), identity, b, a]
                        .into_iter()
                        .map(|matrix| MatrixGeneratorV2 {
                            matrix,
                            modulo: prime,
                        })
                        .collect(),
                },
            );
            let plan = AffineRank::compile(&graph, adapter).unwrap();
            let world = prime + 1;
            let total = plan.size();
            assert_eq!(total, u64::from(prime).pow(3));
            let q = vec![vec![1, 0, 0], vec![0, 1, 0], vec![1, 0, 1]];
            let inverse = vec![vec![1, 0, 0], vec![0, 1, 0], vec![prime - 1, 0, 1]];
            let mut request: serde_json::Value =
                serde_json::from_str(&layout_request(&plan, &q, &inverse, &[])).unwrap();
            request["schema"] = 3.into();
            request["owner_mode"] = "interval_rank".into();
            request["owner_world"] = world.into();
            let changed = plan
                .clone()
                .with_route_layout(&request.to_string(), world, true)
                .unwrap();
            assert_eq!(changed.codec_name(), "affine-layout-v1");
            let proof = &changed.describe()["layout"];
            assert_eq!(proof["execution_status"], "NATIVE_INTERVAL_LAYOUT_V3");
            for key in ["schema", "owner_axes", "owner_mode", "owner_world"] {
                assert_eq!(proof[key], request[key]);
            }

            let partition = BitmapPartition::new(total, world).unwrap();
            let route = |rank| {
                let packet = balanced_interval_owner_id(rank, world, total).unwrap();
                let (owner, local) = partition.locate(packet).unwrap();
                assert!(local < partition.owner_len(owner).unwrap());
                let ordinal = balanced_interval_ordinal(owner, local, world, total).unwrap();
                assert_eq!(ordinal, rank);
                (owner, ordinal)
            };
            let full = changed.transition_program().unwrap();
            let sparse = changed.compile_sparse(ProgramMode::Delta).unwrap();
            let binary = (prime == 2).then(|| changed.compile_binary(ProgramMode::Delta).unwrap());
            let mut moved_owner = false;
            for code in 0..total {
                let state = plan.unrank(code).unwrap();
                let rank = changed.rank(&state).unwrap();
                let (owner, source) = route(rank);
                moved_owner |= owner != route(code).0;
                assert_eq!(rank_flat(&changed, &state).unwrap(), source);
                assert_eq!(decode_flat(&changed, source).unwrap(), state);
                for label in 0..graph.generator_names.len() {
                    let target = step(&full, label, source);
                    assert_eq!(sparse::step(&sparse, label, source), target);
                    if let Some(binary) = &binary {
                        assert!(binary.mixed);
                        assert_eq!(binary_step(binary, label, source), target);
                    }
                    let child = graph.successor(&state, label).unwrap();
                    assert_eq!(changed.unrank(route(target).1).unwrap(), child);
                }
            }
            assert!(moved_owner);
        }
    }

    #[test]
    fn interval_rank_layout_requires_matching_route_and_world() {
        let plan = AffineRank::compile(&phase_fixture(5, true), "cyclic").unwrap();
        let q = vec![vec![0, 1], vec![1, 0]];
        let mut request: serde_json::Value =
            serde_json::from_str(&layout_request(&plan, &q, &q, &[])).unwrap();
        let apply = |v: &serde_json::Value, world, interval| {
            plan.clone()
                .with_route_layout(&v.to_string(), world, interval)
        };
        assert!(apply(&request, 1, true).is_err());
        request["schema"] = 2.into();
        request["owner_world"] = 3.into();
        request["owner_mode"] = "cyclic_rank".into();
        assert!(apply(&request, 3, true).is_err());
        request["schema"] = 3.into();
        assert!(apply(&request, 3, true).is_err());
        request["owner_mode"] = "interval_rank".into();
        assert!(apply(&request, 3, true).is_ok());
        assert!(apply(&request, 3, false).is_err());
        assert!(apply(&request, 2, true).is_err());
        for (key, value) in [
            ("owner_axes", serde_json::json!([0])),
            ("canonical_digest", "foreign".into()),
            ("inverse_transform", serde_json::json!([[1, 0], [0, 1]])),
        ] {
            let mut invalid = request.clone();
            invalid[key] = value;
            assert!(apply(&invalid, 3, true).is_err());
        }
    }

    #[test]
    fn cyclic_rank_layout_binds_world_and_separates_owner_protocols() {
        let plan = AffineRank::compile(&phase_fixture(5, true), "cyclic").unwrap();
        let q = vec![vec![0, 1], vec![1, 0]];
        let mut request: serde_json::Value =
            serde_json::from_str(&layout_request(&plan, &q, &q, &[])).unwrap();
        for (key, value) in [
            ("owner_world", 2.into()),
            ("owner_mode", "cyclic_rank".into()),
        ] {
            let mut v1 = request.clone();
            v1[key] = value;
            assert!(plan.clone().with_layout(&v1.to_string(), 1).is_err());
            v1[key] = serde_json::Value::Null;
            assert!(plan.clone().with_layout(&v1.to_string(), 1).is_err());
        }
        request["schema"] = 2.into();
        request["owner_mode"] = "cyclic_rank".into();
        for world in [1u32, 129] {
            request["owner_world"] = world.into();
            assert!(plan
                .clone()
                .with_layout(&request.to_string(), world)
                .is_err());
        }
        request["owner_world"] = 128.into();
        assert!(plan.clone().with_layout(&request.to_string(), 128).is_ok());
        assert!(plan.clone().with_layout(&request.to_string(), 2).is_err());
        for (key, value) in [
            ("owner_axes", serde_json::json!([0])),
            ("owner_mode", "unknown".into()),
            ("inverse_transform", serde_json::json!([[1, 0], [0, 1]])),
        ] {
            let mut invalid = request.clone();
            invalid[key] = value;
            assert!(plan.clone().with_layout(&invalid.to_string(), 128).is_err());
        }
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
    fn structural_matrix_physical_codec_matches_original_labeled_graphs() {
        let row = vec![1, 2, 0, 1, 2, 1];
        let graph = make_graph(
            row.iter().chain(&row).copied().collect(),
            GraphAction::Matrix {
                rows: 2,
                cols: 6,
                generators: vec![MatrixGeneratorV2 {
                    matrix: vec![1, 1, 0, 1],
                    modulo: 3,
                }],
            },
        );
        let plain = AffineRank::compile(&graph, "matrix").unwrap();
        let factored = compare_original(&graph, "matrix-structural", 3);
        assert_eq!((plain.origin.len(), factored.origin.len()), (12, 1));
        assert_eq!(plain.size(), factored.size());
        let descriptor = factored.describe();
        assert_eq!(
            descriptor["matrix_structure"]["independent_columns"],
            serde_json::json!([0])
        );
        assert_eq!(descriptor["matrix_structure"]["precompressed_elements"], 2);
        for index in [2, 6] {
            let mut bad = graph.start.clone();
            bad[index] = (bad[index] + 1) % 3;
            assert!(factored.rank(&bad).is_err());
            assert!(rank_flat(&factored, &bad).is_err());
        }

        // Common flag is recovered from lower unitriangular actions, without
        // relying on graph names or losing an original identity label.
        let identity = vec![1, 0, 0, 0, 1, 0, 0, 0, 1];
        let mut first = identity.clone();
        first[3] = 1;
        let mut second = identity.clone();
        second[7] = 1;
        let lower = make_graph(
            identity.clone(),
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
                    MatrixGeneratorV2 {
                        matrix: identity,
                        modulo: 2,
                    },
                ],
            },
        );
        let lower_plan = compare_original(&lower, "matrix-structural", 8);
        check_host_bridge_fixture(&lower_plan, "lower");
        assert_eq!(lower_plan.origin.len(), 3);
        assert_eq!(
            lower_plan.describe()["matrix_structure"]["basis_search"],
            "CERTIFIED"
        );
        assert!(!lower_plan.full_orbit());

        // Unreachable hull slots remain capacity, never an orbit claim.
        for (matrix, kind, search) in [
            (vec![2, 0, 0, 1], "triangular", "NOT_NEEDED"),
            (
                vec![0, 1, 1, 0],
                "general-fixed-mask",
                "NO_COMMON_UNITRIANGULAR_FLAG",
            ),
        ] {
            let graph = make_graph(
                vec![1, 0, 0, 1],
                GraphAction::Matrix {
                    rows: 2,
                    cols: 2,
                    generators: vec![MatrixGeneratorV2 { matrix, modulo: 3 }],
                },
            );
            let plan = compare_original(&graph, "matrix-structural", 2);
            assert!(!plan.full_orbit());
            assert_eq!(plan.describe()["matrix_structure"]["kind"], kind);
            assert_eq!(plan.describe()["matrix_structure"]["basis_search"], search);
        }
        let zero = make_graph(
            vec![0; 4],
            GraphAction::Matrix {
                rows: 2,
                cols: 2,
                generators: vec![MatrixGeneratorV2 {
                    matrix: vec![1, -3, 0, 1],
                    modulo: 3,
                }],
            },
        );
        let zero_plan = compare_original(&zero, "matrix-structural", 1);
        assert!(zero_plan.origin.is_empty());
        assert_eq!(zero_plan.size(), 1);
        assert!(structural::compile(&lower, &mut Budget(Some(1))).is_err());

        // A nontrivial reduced rank gives actual total descriptor savings,
        // rather than inferring them solely from the smaller ambient width.
        let mut unit = vec![0; 81];
        for i in 0..9 {
            unit[i * 9 + i] = 1;
        }
        let mut a = unit.clone();
        a[1] = 1;
        let mut b = unit.clone();
        b[11] = 1;
        let graph = make_graph(
            unit,
            GraphAction::Matrix {
                rows: 9,
                cols: 9,
                generators: vec![
                    MatrixGeneratorV2 {
                        matrix: a,
                        modulo: 2,
                    },
                    MatrixGeneratorV2 {
                        matrix: b,
                        modulo: 2,
                    },
                ],
            },
        );
        let old = AffineRank::compile(&graph, "matrix").unwrap();
        let new = compare_original(&graph, "matrix-structural", 8);
        assert_eq!(new.size(), old.size());
        assert_eq!((old.origin.len(), new.origin.len()), (81, 3));
        assert!(new.device_layout().1.len() < old.device_layout().1.len());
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
        compare_original(&graph, "matrix-structural", 3);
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
            assert!(AffineRank::compile(&graph, "matrix-structural").is_err());
        }
        let composite = make_graph(
            vec![1, 0, 0, 0],
            GraphAction::Permutation {
                degree: 4,
                generators: vec![vec![1, 2, 3, 0]],
            },
        );
        assert!(AffineRank::compile(&composite, "cyclic").is_err());
        let mut budget = Budget(Some(1));
        assert!(budget.charge(2).is_err());
    }
}
