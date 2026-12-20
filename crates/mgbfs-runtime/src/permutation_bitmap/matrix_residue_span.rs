//! Direct coordinates for a certified free submodule of (Z/qZ)^width.
//! The shared residue compiler already checked shape, modulus and i64 bounds.
use super::{addmul, AffineCoordinates, Budget, Physical, MAX_PROGRAM};
use mgbfs_core::graph_definition::MatrixGeneratorV2;

// Extended Euclid on canonical coordinates. With q < 2^31, the coefficient
// products and signed differences fit in i64. A zero divisor is never a pivot.
pub(super) fn unit_inverse(value: u32, q: u32) -> Option<u32> {
    let (mut a, mut b) = (i64::from(q), i64::from(value));
    let (mut x, mut y) = (0i64, 1i64);
    while b != 0 {
        let k = a / b;
        (a, b) = (b, a % b);
        (x, y) = (y, x - k * y);
    }
    (a == 1).then(|| x.rem_euclid(i64::from(q)) as u32)
}

fn eliminate(v: &mut [u32], row: &[u32], pivot: usize, q: u32) {
    if v[pivot] != 0 {
        let factor = q - v[pivot];
        for (x, &y) in v.iter_mut().zip(row) {
            *x = addmul(*x, factor, y, q);
        }
    }
}

fn insert(
    mut v: Vec<u32>,
    basis: &mut Vec<Vec<u32>>,
    pivots: &mut Vec<usize>,
    q: u32,
    variable_count: usize,
    generator_count: usize,
    budget: &mut Budget,
) -> Result<(), &'static str> {
    budget.charge(v.len() * (basis.len() + 1))?;
    for (row, &pivot) in basis.iter().zip(pivots.iter()) {
        eliminate(&mut v, row, pivot, q);
    }
    if v.iter().all(|&x| x == 0) {
        return Ok(());
    }
    let (pivot, inverse) = v
        .iter()
        .enumerate()
        .find_map(|(i, &x)| unit_inverse(x, q).map(|inv| (i, inv)))
        .ok_or("BITMAP_MATRIX_RESIDUE_SPAN_NO_UNIT_PIVOT")?;
    let r = basis.len() + 1;
    if r >= variable_count {
        return Err("BITMAP_MATRIX_RESIDUE_SPAN_NOT_SMALLER");
    }
    if u64::from(q).checked_pow(r as u32).is_none() {
        return Err("BITMAP_AFFINE_DOMAIN_OVERFLOW");
    }
    if generator_count > (MAX_PROGRAM - 4) / (r * (r + 1)) {
        return Err("BITMAP_MATRIX_RESIDUE_SPAN_PROGRAM_LIMIT");
    }
    for x in &mut v {
        *x = addmul(0, *x, inverse, q);
    }
    pivots.push(pivot);
    basis.push(v);
    Ok(())
}

fn image(
    g: &MatrixGeneratorV2,
    cols: usize,
    v: &[u32],
    budget: &mut Budget,
) -> Result<Vec<u32>, &'static str> {
    let rows = v.len() / cols;
    budget.charge(rows * v.len())?;
    let mut out = vec![0; v.len()];
    for (i, row) in g.matrix.chunks_exact(rows).enumerate() {
        for (k, &entry) in row.iter().enumerate() {
            let a = entry.rem_euclid(i64::from(g.modulo)) as u32;
            if a != 0 {
                for j in 0..cols {
                    let dst = &mut out[i * cols + j];
                    *dst = addmul(*dst, a, v[k * cols + j], g.modulo);
                }
            }
        }
    }
    Ok(out)
}

pub(super) fn compile(
    generators: &[MatrixGeneratorV2],
    cols: usize,
    origin: Vec<u32>,
    biases: Vec<Vec<u32>>,
    variable_count: usize,
    budget: &mut Budget,
) -> Result<AffineCoordinates, &'static str> {
    let q = generators[0].modulo;
    let width = origin.len();
    if variable_count < 2 {
        return Err("BITMAP_MATRIX_RESIDUE_SPAN_NOT_SMALLER");
    }
    let mut basis = Vec::new();
    let mut pivots = Vec::new();
    for delta in &biases {
        insert(
            delta.clone(),
            &mut basis,
            &mut pivots,
            q,
            variable_count,
            generators.len(),
            budget,
        )?;
    }
    // The append-only basis itself is the FIFO. Never back-substitute into
    // an earlier row while closing under all original, ordered generators.
    let mut next = 0;
    while next < basis.len() {
        for g in generators {
            let v = image(g, cols, &basis[next], budget)?;
            insert(
                v,
                &mut basis,
                &mut pivots,
                q,
                variable_count,
                generators.len(),
                budget,
            )?;
        }
        next += 1;
    }
    let r = basis.len();
    if r == 0 {
        return Err("BITMAP_MATRIX_RESIDUE_SPAN_NOT_SMALLER");
    }
    budget.charge(width * r * r)?;
    for last in (0..r).rev() {
        let (earlier, tail) = basis.split_at_mut(last);
        for row in earlier {
            eliminate(row, &tail[0], pivots[last], q);
        }
    }
    // CUDA reads physical pivot positions in increasing order. Reorder pairs
    // only after closure and back-substitution, before projecting any actions.
    let mut pairs: Vec<_> = pivots.into_iter().zip(basis).collect();
    pairs.sort_unstable_by_key(|&(pivot, _)| pivot);
    let (pivots, basis): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
    for (i, row) in basis.iter().enumerate() {
        if pivots
            .iter()
            .enumerate()
            .any(|(j, &col)| row[col] != u32::from(i == j))
        {
            return Err("BITMAP_MATRIX_RESIDUE_SPAN_PIVOT_INVERSE");
        }
    }

    // Reading the pivots is now a left inverse. Verify that every seed
    // displacement and every image of a final basis row decodes exactly.
    let project = |v: Vec<u32>, budget: &mut Budget| -> Result<Vec<u32>, &'static str> {
        budget.charge(width * r)?;
        let digits: Vec<_> = pivots.iter().map(|&j| v[j]).collect();
        for (j, &value) in v.iter().enumerate() {
            let lifted = basis
                .iter()
                .zip(&digits)
                .fold(0, |s, (row, &d)| addmul(s, row[j], d, q));
            if lifted != value {
                return Err("BITMAP_MATRIX_RESIDUE_SPAN_CLOSURE_PROOF");
            }
        }
        Ok(digits)
    };
    let mut move_linear = Vec::with_capacity(generators.len());
    let mut move_deltas = Vec::with_capacity(generators.len());
    for (g, delta) in generators.iter().zip(biases) {
        move_deltas.push(project(delta, budget)?);
        let mut map = vec![vec![0; r]; r];
        for (j, row) in basis.iter().enumerate() {
            let digits = project(image(g, cols, row, budget)?, budget)?;
            for (i, digit) in digits.into_iter().enumerate() {
                map[i][j] = digit;
            }
        }
        move_linear.push(map);
    }
    Ok(AffineCoordinates {
        prime: q,
        origin,
        pivot_columns: pivots,
        basis,
        move_linear,
        move_deltas,
        physical: Physical::ResidueSpan,
    })
}
