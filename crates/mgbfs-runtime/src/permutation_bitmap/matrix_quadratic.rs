//! Certify an invariant quadratic graph over one modular coordinate.
//! Samples only propose a decoder. Every label must satisfy the full identity.
use super::*;

pub(super) fn compile(graph: &GraphDefinitionV2) -> Result<AffineCoordinates, &'static str> {
    let GraphAction::Matrix {
        rows,
        cols,
        generators,
    } = &graph.action
    else {
        return Err("BITMAP_AFFINE_ADAPTER_ACTION_MISMATCH");
    };
    let n = *rows as usize;
    let width = graph.start.len();
    if !(2..=64).contains(&width)
        || n.checked_mul(*cols as usize) != Some(width)
        || generators.is_empty()
        || generators.len() != graph.generator_names.len()
        || generators.len() > (MAX_PROGRAM - 4) / 2
    {
        return Err("BITMAP_MATRIX_QUADRATIC_DIMENSION_LIMIT");
    }
    let q = generators[0].modulo;
    if !(3..(1 << 31)).contains(&q) || graph.start.iter().any(|&x| x < 0 || x >= i64::from(q)) {
        return Err("BITMAP_MATRIX_QUADRATIC_DOMAIN");
    }
    let mut budget = Budget::default();
    budget.charge(1)?;
    for g in generators {
        budget.charge(n * n)?;
        if g.modulo != q
            || g.matrix.len() != n * n
            || g.matrix.chunks_exact(n).any(|row| row_may_wrap(row, q))
        {
            return Err("BITMAP_AFFINE_MATRIX_WRAP_PROOF");
        }
    }
    // Calling GraphDefinitionV2::successor here would validate every
    // generator for every probe, defeating the bounded work accounting.
    let cols = *cols as usize;
    let image = |x: &[i64], label: usize, budget: &mut Budget| -> Result<Vec<i64>, &'static str> {
        budget.charge(width * (n + 2))?;
        let matrix = &generators[label].matrix;
        Ok((0..width)
            .map(|dst| {
                let row = &matrix[dst / cols * n..][..n];
                row.iter()
                    .enumerate()
                    .map(|(k, &a)| a * x[k * cols + dst % cols])
                    .sum::<i64>()
                    .rem_euclid(i64::from(q))
            })
            .collect())
    };
    let mut samples = vec![graph.start.clone()];
    let mut next = 0;
    while next < samples.len() && samples.len() < 32 {
        for label in 0..generators.len() {
            let y = image(&samples[next], label, &mut budget)?;
            if !samples.contains(&y) {
                samples.push(y);
                if samples.len() == 32 {
                    break;
                }
            }
        }
        next += 1;
    }
    let seeds = (0..generators.len())
        .map(|label| image(&graph.start, label, &mut budget))
        .collect::<Result<Vec<_>, _>>()?;
    let reduce = |x: i64| x.rem_euclid(i64::from(q)) as u32;
    // Try all original pivots before proposing a different sampling stride.
    'pivot: for trial in 0..2 * width {
        let pivot = trial % width;
        budget.charge(samples.len() * width)?;
        let digit = |x: &[i64]| reduce(x[pivot] - graph.start[pivot]);
        let mut values = std::collections::BTreeMap::new();
        for x in &samples {
            if values.insert(digit(x), x).is_some() {
                continue 'pivot;
            }
        }
        let (step, inv) = if trial < width {
            (1, 1)
        } else {
            budget.charge(64 * samples.len())?;
            let Some(pair) = values.keys().copied().find_map(|h| {
                if h <= 1 || !values.contains_key(&((2 * h) % q)) {
                    return None;
                }
                residue_span::unit_inverse(h, q).map(|inverse| (h, inverse))
            }) else {
                continue;
            };
            pair
        };
        let (Some(&first), Some(&second)) = (values.get(&step), values.get(&((2 * step) % q)))
        else {
            continue;
        };
        let mut slope = Vec::with_capacity(width);
        let mut curvature = Vec::with_capacity(width);
        for j in 0..width {
            let a = reduce(first[j] - graph.start[j]);
            let d = reduce(second[j] - graph.start[j] - 2 * i64::from(a));
            if q % 2 == 0 && d % 2 == 1 {
                continue 'pivot;
            }
            // Both lifts for even q agree on every z(z-1).
            let b = (d + (d % 2) * q) / 2;
            slope.push(addmul(0, addmul(a, b, inv - 1, q), inv, q));
            curvature.push(addmul(0, addmul(0, b, inv, q), inv, q));
        }
        let mut plan = AffineCoordinates {
            prime: q,
            origin: graph.start.iter().map(|&x| x as u32).collect(),
            pivot_columns: vec![pivot],
            basis: vec![slope],
            move_linear: Vec::new(),
            move_deltas: Vec::new(),
            physical: Physical::Quadratic(curvature),
        };
        for (label, seed) in seeds.iter().enumerate() {
            let y = image(first, label, &mut budget)?;
            let t = image(second, label, &mut budget)?;
            let bias = digit(seed);
            let factor = addmul(0, reduce(y[pivot] - seed[pivot]), inv, q);
            budget.charge(3 * width)?;
            // Check 0,1,2 in t where z = step*t. Finite differences
            // prove equality for every t, and the unit step covers all z.
            for (j, target) in [seed, &y, &t].into_iter().enumerate() {
                if plan
                    .decode_digits(&[addmul(bias, factor, step * j as u32, q)])?
                    .as_slice()
                    != target.as_slice()
                {
                    continue 'pivot;
                }
            }
            plan.move_linear.push(vec![vec![factor]]);
            plan.move_deltas.push(vec![bias]);
        }
        return Ok(plan);
    }
    Err("BITMAP_MATRIX_QUADRATIC_UNCERTIFIED")
}
