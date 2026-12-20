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
    let mut budget = Budget(MAX_WORK);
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
    'pivot: for pivot in 0..width {
        budget.charge(samples.len() * width)?;
        let digit = |x: &[i64]| reduce(x[pivot] - graph.start[pivot]);
        let mut values = std::collections::BTreeMap::new();
        for x in &samples {
            if values.insert(digit(x), x).is_some() {
                continue 'pivot;
            }
        }
        let (Some(&first), Some(&second)) = (values.get(&1), values.get(&2)) else {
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
            slope.push(a);
            // Both lifts for even q agree on every z(z-1).
            curvature.push((d + (d % 2) * q) / 2);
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
            let factor = reduce(y[pivot] - seed[pivot]);
            budget.charge(3 * width)?;
            // Two quadratic polynomials agreeing at 0,1,2 agree at every
            // nonnegative integer by finite differences, even over a ring.
            for (j, target) in [seed, &y, &t].into_iter().enumerate() {
                if plan
                    .decode_digits(&[addmul(bias, factor, j as u32, q)])?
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
