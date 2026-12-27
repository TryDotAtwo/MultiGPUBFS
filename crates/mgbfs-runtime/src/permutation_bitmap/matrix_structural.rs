//! Proved physical matrix compression, before the common exact affine hull.
use super::{addmul, is_prime, AffineCoordinates, Budget, Physical, MAX_WIDTH};
use mgbfs_core::graph_definition::{GraphAction, GraphDefinitionV2};
use std::collections::{BTreeSet, VecDeque};

type Matrix = Vec<Vec<u32>>;
const MAX_DESCRIPTOR_WORDS: usize = 65_536;
const MAX_SOURCE_ELEMENTS: usize = 4096;

#[derive(Clone, Debug)]
pub(super) struct MatrixStructure {
    rows: usize,
    columns: usize,
    selected: Vec<usize>,
    coefficients: Matrix,
    change: Matrix,
    inverse: Matrix,
    right: Matrix,
    right_inverse: Matrix,
    variable: Vec<usize>,
    constants: Vec<(usize, u32)>,
    kind: &'static str,
    basis_search: &'static str,
    // Exact sparse physical x=E X; X=h+D x. No fingerprints or quotients.
    encode: Vec<Vec<(usize, u32)>>,
    decode: Vec<Vec<(usize, u32)>>,
    physical_constant: Vec<u32>,
}

fn identity(n: usize) -> Matrix {
    (0..n)
        .map(|i| (0..n).map(|j| u32::from(i == j)).collect())
        .collect()
}
fn transpose(a: &Matrix) -> Matrix {
    if a.is_empty() {
        return Vec::new();
    }
    (0..a[0].len())
        .map(|j| a.iter().map(|row| row[j]).collect())
        .collect()
}
fn product(a: &Matrix, b: &Matrix, p: u32, budget: &mut Budget) -> Result<Matrix, &'static str> {
    let columns = b.first().map_or(0, Vec::len);
    budget.charge(
        a.len()
            .checked_mul(b.len())
            .and_then(|n| n.checked_mul(columns))
            .ok_or("BITMAP_AFFINE_COMPILE_WORK_LIMIT")?,
    )?;
    if a.iter().any(|row| row.len() != b.len()) || b.iter().any(|row| row.len() != columns) {
        return Err("BITMAP_MATRIX_STRUCTURAL_SHAPE");
    }
    Ok(a.iter()
        .map(|row| {
            (0..columns)
                .map(|j| {
                    row.iter()
                        .zip(b)
                        .fold(0, |sum, (&v, right)| addmul(sum, v, right[j], p))
                })
                .collect()
        })
        .collect())
}
fn reciprocal(value: u32, p: u32) -> u32 {
    let (mut value, mut power, mut inverse) = (u64::from(value), p - 2, 1u64);
    while power != 0 {
        if power & 1 != 0 {
            inverse = inverse * value % u64::from(p);
        }
        value = value * value % u64::from(p);
        power >>= 1;
    }
    inverse as u32
}
fn rref(
    vectors: &Matrix,
    width: usize,
    p: u32,
    budget: &mut Budget,
) -> Result<(Matrix, Vec<usize>), &'static str> {
    budget.charge(vectors.len() * width)?;
    let mut rows: Matrix = vectors
        .iter()
        .filter(|row| row.iter().any(|&v| v != 0))
        .cloned()
        .collect();
    let mut pivots = Vec::new();
    for column in 0..width {
        let Some(pivot) = (pivots.len()..rows.len()).find(|&i| rows[i][column] != 0) else {
            continue;
        };
        let at = pivots.len();
        rows.swap(at, pivot);
        budget.charge(width)?;
        let inverse = reciprocal(rows[at][column], p);
        for value in &mut rows[at] {
            *value = addmul(0, *value, inverse, p);
        }
        let basis = rows[at].clone();
        for (i, row) in rows.iter_mut().enumerate() {
            if i != at && row[column] != 0 {
                budget.charge(width)?;
                let scale = p - row[column];
                for (value, &b) in row.iter_mut().zip(&basis) {
                    *value = addmul(*value, scale, b, p);
                }
            }
        }
        pivots.push(column);
    }
    rows.truncate(pivots.len());
    Ok((rows, pivots))
}
fn inverse(a: &Matrix, p: u32, budget: &mut Budget) -> Result<Matrix, &'static str> {
    let n = a.len();
    let unit = identity(n);
    let augmented: Matrix = a
        .iter()
        .zip(&unit)
        .map(|(row, one)| row.iter().chain(one).copied().collect())
        .collect();
    let (reduced, pivots) = rref(&augmented, 2 * n, p, budget)?;
    if reduced.len() != n
        || pivots != (0..n).collect::<Vec<_>>()
        || reduced.iter().zip(&unit).any(|(row, one)| &row[..n] != one)
    {
        return Err("BITMAP_MATRIX_STRUCTURAL_SINGULAR");
    }
    Ok(reduced.into_iter().map(|row| row[n..].to_vec()).collect())
}
fn independent(
    vectors: &Matrix,
    width: usize,
    p: u32,
    budget: &mut Budget,
) -> Result<Vec<usize>, &'static str> {
    let (mut basis, mut selected) = (Vec::new(), Vec::new());
    for (index, vector) in vectors.iter().enumerate() {
        let mut trial = basis.clone();
        trial.push(vector.clone());
        let (candidate, _) = rref(&trial, width, p, budget)?;
        if candidate.len() > basis.len() {
            basis = candidate;
            selected.push(index);
        }
    }
    Ok(selected)
}
fn upper(matrices: &[Matrix]) -> bool {
    matrices.iter().all(|matrix| {
        matrix
            .iter()
            .enumerate()
            .all(|(i, row)| row[..i].iter().all(|&v| v == 0))
    })
}
// V_{i+1} is the common preimage of V_i under every G-I. Each strict
// increase adds a dimension. Containing the seed is sufficient even when
// the action on an unreachable complement has no unipotent flag.
fn unitriangular(
    matrices: &[Matrix],
    seed: &Matrix,
    p: u32,
    budget: &mut Budget,
) -> Result<Option<(Matrix, Matrix, Vec<Matrix>, usize)>, &'static str> {
    let n = matrices[0].len();
    let (mut current, mut pivots, mut ordered): (Matrix, Vec<usize>, Matrix) =
        (Vec::new(), Vec::new(), Vec::new());
    while current.len() < n {
        let mut constraints = Vec::new();
        for matrix in matrices {
            budget.charge(n * n)?;
            let difference: Matrix = matrix
                .iter()
                .enumerate()
                .map(|(i, row)| {
                    row.iter()
                        .enumerate()
                        .map(|(j, &v)| (v + p - u32::from(i == j)) % p)
                        .collect()
                })
                .collect();
            for row in 0..n {
                if pivots.contains(&row) {
                    continue;
                }
                budget.charge(n * (1 + current.len()))?;
                constraints.push(
                    (0..n)
                        .map(|column| {
                            current.iter().zip(&pivots).fold(
                                difference[row][column],
                                |sum, (v, &pivot)| {
                                    addmul(sum, p - v[row], difference[pivot][column], p)
                                },
                            )
                        })
                        .collect(),
                );
            }
        }
        let (reduced, columns) = rref(&constraints, n, p, budget)?;
        budget.charge(n * n)?;
        let following: Matrix = (0..n)
            .filter(|j| !columns.contains(j))
            .map(|free| {
                (0..n)
                    .map(|column| {
                        if column == free {
                            1
                        } else if let Some(at) = columns.iter().position(|&v| v == column) {
                            (p - reduced[at][free]) % p
                        } else {
                            0
                        }
                    })
                    .collect()
            })
            .collect();
        if following.len() <= current.len() {
            return Ok(None);
        }
        let (mut span, _) = rref(&ordered, n, p, budget)?;
        for vector in &following {
            let mut trial = span.clone();
            trial.push(vector.clone());
            let (extended, _) = rref(&trial, n, p, budget)?;
            if extended.len() > span.len() {
                ordered.push(vector.clone());
                span = extended;
            }
        }
        (current, pivots) = rref(&following, n, p, budget)?;
        if seed[0].len() <= current.len() && current.len() < n {
            let projected = pivots.iter().map(|&i| seed[i].clone()).collect();
            if product(&transpose(&current), &projected, p, budget)? == *seed {
                break;
            }
        }
    }
    let active = current.len();
    if active < n {
        for j in 0..n {
            if !pivots.contains(&j) {
                ordered.push((0..n).map(|i| u32::from(i == j)).collect());
            }
        }
    }
    let change = transpose(&ordered);
    let inv = inverse(&change, p, budget)?;
    let transformed = matrices
        .iter()
        .map(|g| product(&product(&inv, g, p, budget)?, &change, p, budget))
        .collect::<Result<Vec<_>, _>>()?;
    if transformed
        .iter()
        .any(|g| (0..active).any(|j| (j..n).any(|i| g[i][j] != u32::from(i == j))))
    {
        return Err("BITMAP_MATRIX_STRUCTURAL_FLAG_PROOF");
    }
    Ok(Some((change, inv, transformed, active)))
}

// Right multiplication commutes with every original left action. Pivot
// on rows from the bottom so column j vanishes below its chosen pivot.
fn flag_column_chart(
    projected: &Matrix,
    p: u32,
    budget: &mut Budget,
) -> Result<(Matrix, Matrix), &'static str> {
    let n = projected.len();
    let mut columns = transpose(projected);
    for col in &mut columns {
        col.reverse();
    }
    let (_, pivots) = rref(&columns, n, p, budget)?;
    if pivots.len() != projected[0].len() {
        return Err("BITMAP_MATRIX_STRUCTURAL_COLUMN_PROOF");
    }
    let chart: Matrix = pivots
        .iter()
        .rev()
        .map(|&i| projected[n - 1 - i].clone())
        .collect();
    Ok((inverse(&chart, p, budget)?, chart))
}

// Exact sparse E and D descriptor lengths. A smaller ambient mask can
// still be inadmissible if the change of chart densifies the physical maps.
fn chart_cost(
    change: &Matrix,
    inv: &Matrix,
    right: &Matrix,
    reverse: &Matrix,
    coefficients: &Matrix,
    variable: &[usize],
    p: u32,
    budget: &mut Budget,
) -> Result<(bool, usize, usize), &'static str> {
    if variable.len() > MAX_WIDTH {
        return Ok((true, variable.len(), 0));
    }
    let folded = product(reverse, coefficients, p, budget)?;
    let width = change.len() * coefficients[0].len();
    let mut words = 4 + width + variable.len() + 1 + width + 1;
    for &index in variable {
        let (i, j) = (index / right.len(), index % right.len());
        budget.charge(inv[i].len() + right.len() + change.len() + folded[j].len())?;
        let e = inv[i].iter().filter(|&&v| v != 0).count()
            * right.iter().filter(|row| row[j] != 0).count();
        let d = change.iter().filter(|row| row[i] != 0).count()
            * folded[j].iter().filter(|&&v| v != 0).count();
        words += 2 * (e + d);
    }
    Ok((words > MAX_DESCRIPTOR_WORDS, variable.len(), words))
}

fn variable_mask(
    matrices: &[Matrix],
    origin: &Matrix,
    p: u32,
    budget: &mut Budget,
) -> Result<Vec<usize>, &'static str> {
    let (n, k) = (origin.len(), origin.first().map_or(0, Vec::len));
    let mut variable = BTreeSet::new();
    for g in matrices {
        let image = product(g, origin, p, budget)?;
        for i in 0..n {
            for j in 0..k {
                if image[i][j] != origin[i][j] {
                    variable.insert(i * k + j);
                }
            }
        }
    }
    let mut pending: VecDeque<_> = variable.iter().copied().collect();
    while let Some(index) = pending.pop_front() {
        let (source, column) = (index / k, index % k);
        for g in matrices {
            budget.charge(n)?;
            for (target, row) in g.iter().enumerate() {
                if row[source] != 0 && variable.insert(target * k + column) {
                    pending.push_back(target * k + column);
                }
            }
        }
    }
    for g in matrices {
        let image = product(g, origin, p, budget)?;
        for row in 0..n {
            for column in 0..k {
                if !variable.contains(&(row * k + column)) {
                    budget.charge(n)?;
                    if image[row][column] != origin[row][column]
                        || (0..n).any(|source| {
                            g[row][source] != 0 && variable.contains(&(source * k + column))
                        })
                    {
                        return Err("BITMAP_MATRIX_STRUCTURAL_CONSTANT_PROOF");
                    }
                }
            }
        }
    }
    Ok(variable.into_iter().collect())
}

pub(super) fn compile(
    graph: &GraphDefinitionV2,
    budget: &mut Budget,
) -> Result<AffineCoordinates, &'static str> {
    let GraphAction::Matrix {
        rows,
        cols,
        generators,
    } = &graph.action
    else {
        return Err("BITMAP_AFFINE_ADAPTER_ACTION_MISMATCH");
    };
    let (n, columns, width) = (*rows as usize, *cols as usize, graph.start.len());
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
    if n.checked_mul(columns) != Some(width) || width == 0 || width > MAX_SOURCE_ELEMENTS {
        return Err("BITMAP_AFFINE_DIMENSION_LIMIT");
    }
    budget.charge(super::map_entries(n, generators.len())?)?;
    let mut matrices = Vec::new();
    for g in generators {
        if g.matrix.len() != n * n
            || (p != 2
                && g.matrix.chunks_exact(n).any(|row| {
                    row.iter()
                        .try_fold(0u128, |s, &v| s.checked_add(u128::from(v.unsigned_abs())))
                        .and_then(|s| s.checked_mul(u128::from(p - 1)))
                        .map_or(true, |v| v > i64::MAX as u128)
                }))
        {
            return Err("BITMAP_AFFINE_MATRIX_WRAP_PROOF");
        }
        matrices.push(
            g.matrix
                .chunks_exact(n)
                .map(|row| {
                    row.iter()
                        .map(|v| v.rem_euclid(i64::from(p)) as u32)
                        .collect()
                })
                .collect::<Matrix>(),
        );
    }
    let start: Matrix = graph
        .start
        .chunks_exact(columns)
        .map(|row| row.iter().map(|&v| v as u32).collect())
        .collect();
    let selected = independent(&transpose(&start), n, p, budget)?;
    let k = selected.len();
    let left: Matrix = start
        .iter()
        .map(|row| selected.iter().map(|&j| row[j]).collect())
        .collect();
    let coefficients = if k == 0 {
        Vec::new()
    } else {
        let (_, pivot_rows) = rref(&transpose(&left), n, p, budget)?;
        let square: Matrix = pivot_rows.iter().map(|&row| left[row].clone()).collect();
        let picked: Matrix = pivot_rows.iter().map(|&row| start[row].clone()).collect();
        product(&inverse(&square, p, budget)?, &picked, p, budget)?
    };
    if k != 0
        && (product(&left, &coefficients, p, budget)? != start
            || coefficients.iter().enumerate().any(|(i, row)| {
                selected
                    .iter()
                    .enumerate()
                    .any(|(j, &column)| row[column] != u32::from(i == j))
            }))
    {
        return Err("BITMAP_MATRIX_STRUCTURAL_COLUMN_PROOF");
    }
    let (mut change, mut inv, mut transformed, mut search) =
        (identity(n), identity(n), matrices.clone(), "NOT_NEEDED");
    let triangular = upper(&matrices);
    let nonunit = matrices.iter().any(|g| (0..n).any(|i| g[i][i] != 1));
    if k != 0 && (!triangular || (k < n && nonunit)) {
        if let Some((s, inverse, g, active)) = unitriangular(&matrices, &left, p, budget)? {
            change = s;
            inv = inverse;
            transformed = g;
            search = if active < n {
                "CERTIFIED_SEED_FLAG"
            } else {
                "CERTIFIED"
            };
        } else {
            search = "NO_COMMON_UNITRIANGULAR_FLAG";
        }
    }
    let (mut right, mut right_inverse) = if k == n {
        (
            product(&inverse(&left, p, budget)?, &change, p, budget)?,
            product(&inv, &left, p, budget)?,
        )
    } else {
        (identity(k), identity(k))
    };
    let projected = product(&inv, &left, p, budget)?;
    let mut origin_matrix = if k == 0 {
        vec![Vec::new(); n]
    } else {
        product(&projected, &right, p, budget)?
    };
    let mut variable = variable_mask(&transformed, &origin_matrix, p, budget)?;
    if k != 0
        && k < n
        && !variable.is_empty()
        && (triangular || matches!(search, "CERTIFIED" | "CERTIFIED_SEED_FLAG"))
    {
        let (trial, reverse) = flag_column_chart(&projected, p, budget)?;
        if trial != right {
            let candidate = product(&projected, &trial, p, budget)?;
            let mask = variable_mask(&transformed, &candidate, p, budget)?;
            let old_cost = chart_cost(
                &change,
                &inv,
                &right,
                &right_inverse,
                &coefficients,
                &variable,
                p,
                budget,
            )?;
            let new_cost = chart_cost(
                &change,
                &inv,
                &trial,
                &reverse,
                &coefficients,
                &mask,
                p,
                budget,
            )?;
            if new_cost < old_cost {
                right = trial;
                right_inverse = reverse;
                origin_matrix = candidate;
                variable = mask;
            }
        }
    }
    if variable.len() > MAX_WIDTH {
        return Err("BITMAP_AFFINE_DIMENSION_LIMIT");
    }
    let flat: Vec<_> = origin_matrix.iter().flatten().copied().collect();
    let constants = flat
        .iter()
        .enumerate()
        .filter(|(i, _)| !variable.contains(i))
        .map(|(i, &v)| (i, v))
        .collect();
    super::map_entries(variable.len(), transformed.len())?;
    let mut maps = Vec::new();
    let mut translations = Vec::new();
    for g in &transformed {
        budget.charge(variable.len() * variable.len() + variable.len() * n)?;
        maps.push(
            variable
                .iter()
                .map(|&target| {
                    variable
                        .iter()
                        .map(|&source| {
                            if target % k == source % k {
                                g[target / k][source / k]
                            } else {
                                0
                            }
                        })
                        .collect()
                })
                .collect(),
        );
        translations.push(
            variable
                .iter()
                .map(|&target| {
                    (0..n)
                        .filter(|&source| !variable.contains(&(source * k + target % k)))
                        .fold(0, |sum, source| {
                            addmul(
                                sum,
                                g[target / k][source],
                                origin_matrix[source][target % k],
                                p,
                            )
                        })
                })
                .collect(),
        );
    }
    let kind = if k == 0 {
        "zero"
    } else if upper(&transformed) {
        if transformed.iter().all(|g| (0..n).all(|i| g[i][i] == 1)) {
            "unitriangular"
        } else {
            "triangular"
        }
    } else {
        "general-fixed-mask"
    };
    let mut encode = vec![Vec::new(); variable.len()];
    let mut decode = vec![Vec::new(); width];
    budget.charge(variable.len() * n * k + variable.len() * width)?;
    for (at, &index) in variable.iter().enumerate() {
        for row in 0..n {
            for (column, &physical) in selected.iter().enumerate() {
                let value = addmul(0, inv[index / k][row], right[column][index % k], p);
                if value != 0 {
                    encode[at].push((row * columns + physical, value));
                }
            }
        }
    }
    let folded = if k == 0 {
        Vec::new()
    } else {
        product(&right_inverse, &coefficients, p, budget)?
    };
    for row in 0..n {
        for column in 0..columns {
            for (at, &index) in variable.iter().enumerate() {
                let value = addmul(0, change[row][index / k], folded[index % k][column], p);
                if value != 0 {
                    decode[row * columns + column].push((at, value));
                }
            }
        }
    }
    let origin: Vec<_> = variable.iter().map(|&index| flat[index]).collect();
    let physical_constant: Vec<_> = start
        .iter()
        .flatten()
        .enumerate()
        .map(|(i, &v)| {
            decode[i].iter().fold(v, |sum, &(at, coefficient)| {
                addmul(sum, p - coefficient, origin[at], p)
            })
        })
        .collect();
    let physical = MatrixStructure {
        rows: n,
        columns,
        selected,
        coefficients,
        change,
        inverse: inv,
        right,
        right_inverse,
        variable,
        constants,
        kind,
        basis_search: search,
        encode,
        decode,
        physical_constant,
    };
    physical.prove(&matrices, &maps, &translations, p, budget)?;
    if physical.metadata().len() > MAX_DESCRIPTOR_WORDS {
        return Err("BITMAP_MATRIX_STRUCTURAL_METADATA_LIMIT");
    }
    AffineCoordinates::lower(
        p,
        origin,
        maps,
        translations,
        Physical::Structural(physical),
        budget,
    )
}

impl MatrixStructure {
    pub(super) fn physical_width(&self) -> usize {
        self.rows * self.columns
    }
    pub(super) fn inverse_row(&self, row: usize) -> (&[(usize, u32)], u32) {
        (&self.decode[row], self.physical_constant[row])
    }
    fn prove(
        &self,
        generators: &[Matrix],
        maps: &[Matrix],
        translations: &[Vec<u32>],
        p: u32,
        budget: &mut Budget,
    ) -> Result<(), &'static str> {
        let (width, ambient) = (self.rows * self.columns, self.variable.len());
        let mut e = vec![vec![0; width]; ambient];
        let mut d = vec![vec![0; ambient]; width];
        for (row, entries) in self.encode.iter().enumerate() {
            for &(column, value) in entries {
                e[row][column] = value;
            }
        }
        for (row, entries) in self.decode.iter().enumerate() {
            for &(column, value) in entries {
                d[row][column] = value;
            }
        }
        if ambient != 0 && product(&e, &d, p, budget)? != identity(ambient) {
            return Err("BITMAP_MATRIX_STRUCTURAL_INJECTIVITY_PROOF");
        }
        for row in &self.encode {
            budget.charge(row.len())?;
            if row.iter().fold(0, |sum, &(column, value)| {
                addmul(sum, value, self.physical_constant[column], p)
            }) != 0
            {
                return Err("BITMAP_MATRIX_STRUCTURAL_ORIGIN_PROOF");
            }
        }
        let mut coefficients = vec![0; ambient];
        for (generator, (map, translation)) in generators.iter().zip(maps.iter().zip(translations))
        {
            budget.charge(width * (self.rows + ambient))?;
            for target in 0..width {
                let (row, column) = (target / self.columns, target % self.columns);
                coefficients.fill(0);
                let mut actual = 0;
                for (source, &a) in generator[row].iter().enumerate() {
                    if a == 0 {
                        continue;
                    }
                    let physical = source * self.columns + column;
                    budget.charge(self.decode[physical].len())?;
                    actual = addmul(actual, a, self.physical_constant[physical], p);
                    for &(j, value) in &self.decode[physical] {
                        coefficients[j] = addmul(coefficients[j], a, value, p);
                    }
                }
                budget.charge(self.decode[target].len() * (ambient + 1))?;
                let expected = self.decode[target]
                    .iter()
                    .fold(self.physical_constant[target], |sum, &(i, value)| {
                        addmul(sum, value, translation[i], p)
                    });
                if actual != expected {
                    return Err("BITMAP_MATRIX_STRUCTURAL_ACTION_PROOF");
                }
                for (j, &actual) in coefficients.iter().enumerate() {
                    let expected = self.decode[target]
                        .iter()
                        .fold(0, |sum, &(i, value)| addmul(sum, value, map[i][j], p));
                    if actual != expected {
                        return Err("BITMAP_MATRIX_STRUCTURAL_ACTION_PROOF");
                    }
                }
            }
        }
        Ok(())
    }
    pub(super) fn encode(&self, state: &[i64], p: u32) -> Result<Vec<u32>, &'static str> {
        if state.len() != self.rows * self.columns
            || state.iter().any(|&v| v < 0 || v >= i64::from(p))
        {
            return Err("BITMAP_AFFINE_STATE_CANONICAL");
        }
        let values: Vec<_> = self
            .encode
            .iter()
            .map(|row| {
                row.iter()
                    .fold(0, |sum, &(j, value)| addmul(sum, value, state[j] as u32, p))
            })
            .collect();
        if self
            .decode(&values, p)?
            .iter()
            .zip(state)
            .any(|(&a, &b)| a != b)
        {
            return Err("BITMAP_MATRIX_STRUCTURAL_STATE_OUTSIDE_IMAGE");
        }
        Ok(values)
    }
    pub(super) fn decode(&self, values: &[u32], p: u32) -> Result<Vec<i64>, &'static str> {
        if values.len() != self.variable.len() || values.iter().any(|&v| v >= p) {
            return Err("BITMAP_MATRIX_STRUCTURAL_AMBIENT_RANGE");
        }
        Ok(self
            .decode
            .iter()
            .zip(&self.physical_constant)
            .map(|(row, &constant)| {
                i64::from(row.iter().fold(constant, |sum, &(j, value)| {
                    addmul(sum, value, values[j], p)
                }))
            })
            .collect())
    }
    pub(super) fn metadata(&self) -> Vec<u32> {
        // Version, physical width, E nonzeros, D nonzeros; h[width], E CSR,
        // then D CSR. Each pair is exact (source index, field coefficient).
        let mut out = vec![
            1,
            self.physical_constant.len() as u32,
            self.encode.iter().map(Vec::len).sum::<usize>() as u32,
            self.decode.iter().map(Vec::len).sum::<usize>() as u32,
        ];
        out.extend(&self.physical_constant);
        for rows in [&self.encode, &self.decode] {
            let mut offset = 0u32;
            out.push(offset);
            for row in rows {
                offset += row.len() as u32;
                out.push(offset);
            }
            for row in rows {
                for &(index, value) in row {
                    out.extend([index as u32, value]);
                }
            }
        }
        out
    }
    pub(super) fn describe(&self) -> serde_json::Value {
        serde_json::json!({"schema":1,"rows":self.rows,"columns":self.columns,"independent_columns":self.selected,"column_coefficients":self.coefficients,"basis_change":self.change,"inverse_basis":self.inverse,"right_change":self.right,"right_inverse":self.right_inverse,"variable_entries":self.variable,"constant_entries":self.constants,"kind":self.kind,"basis_search":self.basis_search,"physical_elements":self.rows*self.columns,"precompressed_elements":self.rows*self.selected.len(),"ambient_elements":self.variable.len(),"physical_codec":"sparse-exact-affine-v1","physical_projection":self.encode,"physical_reconstruction":self.decode,"physical_constant":self.physical_constant,"physical_metadata_words":self.metadata().len(),"physical_action_certified":true})
    }
}
