//! Independent, exact admission of algebraic future-target covers.
//! A proposal is not evidence: every source basis and labelled operator
//! must have a checked factorization through a target basis. Only the
//! verified necessary congruences may reach a detector-retirement kernel.

#[derive(Clone, Debug)]
pub(crate) struct Image {
    /// Column vectors spanning a module over the physical residue ring.
    pub columns: Vec<Vec<u64>>,
    /// (divisor, sparse linear form); zero divisor denotes 2^64.
    pub constraints: Vec<(u64, Vec<(usize, u64)>)>,
}
#[derive(Clone, Debug)]
pub(crate) struct Inclusion {
    pub target: usize,
    /// For each source column x, coefficients for A*x in target columns.
    pub coefficients: Vec<Vec<u64>>,
}

#[derive(Debug)]
pub(crate) struct CheckedCover {
    rows: usize,
    cols: usize,
    q: u64, // zero denotes 2^64
    earliest_depth: u64,
    fixed_span: bool,
    images: Vec<Image>,
}
impl CheckedCover {
    pub(crate) fn fixed_span(&self) -> bool {
        self.fixed_span
    }
    pub(crate) fn earliest_depth(&self) -> u64 {
        self.earliest_depth
    }
    pub(crate) fn informative(&self) -> bool {
        self.images.iter().all(|im| !im.constraints.is_empty())
    }
    pub(crate) fn shape(&self) -> (usize, usize, u64) {
        (self.rows, self.cols, self.q)
    }
    pub(crate) fn at_depth(&self, depth: u64) -> Option<&[Image]> {
        (depth >= self.earliest_depth).then_some(&self.images)
    }
}

// A physical modulo q which does not divide 2^64 requires an independent
// no-wrap certificate over the canonical residue domain.
fn no_wrap(a: &[i64], n: usize, q: u32) -> bool {
    let bound = i128::from(q - 1);
    a.chunks_exact(n).all(|row| {
        let (mut lo, mut hi) = (0i128, 0i128);
        for &a in row {
            let v = i128::from(a) * bound;
            let Some(next_lo) = lo.checked_add(v.min(0)) else {
                return false;
            };
            let Some(next_hi) = hi.checked_add(v.max(0)) else {
                return false;
            };
            lo = next_lo;
            hi = next_hi;
        }
        lo >= i128::from(i64::MIN) && hi <= i128::from(i64::MAX)
    })
}
fn canonical(x: u64, q: u64) -> bool {
    q == 0 || x < q
}
fn residue(x: i64, q: u64) -> u64 {
    if q == 0 {
        x as u64
    } else {
        x.rem_euclid(q as i64) as u64
    }
}
fn plus_prod(acc: u64, a: u64, b: u64, q: u64) -> u64 {
    if q == 0 {
        acc.wrapping_add(a.wrapping_mul(b))
    } else {
        ((u128::from(acc) + u128::from(a) * u128::from(b)) % u128::from(q)) as u64
    }
}
fn valid_divisor(q: u64, d: u64) -> bool {
    if q == 0 {
        d == 0 || d > 1 && d.is_power_of_two()
    } else {
        d > 1 && q % d == 0
    }
}

pub(crate) struct CoverVerifier {
    rows: usize,
    cols: usize,
    q: u64,
    offset: u64,
    level: u64,
    exact_span_chain: bool,
    // Operators and source bases are fixed by the checked induction,
    // not supplied again by a later proposal.
    moves: Vec<Vec<u64>>,
    bases: Vec<Image>,
}
impl CoverVerifier {
    /// Call only with the graph's actual physical matrix action and root;
    /// mixed moduli, uncertified wrap, and other resident codecs decline.
    pub(crate) fn new(
        rows: usize,
        cols: usize,
        root: &[i64],
        operators: &[(u32, &[i64])],
    ) -> Option<Self> {
        let q = operators.first()?.0;
        if rows == 0
            || cols == 0
            || q == 1
            || q > 1 << 31
            || root.len() != rows.checked_mul(cols)?
            || root.len() > u32::MAX as usize
        {
            return None;
        }
        let square = rows.checked_mul(rows)?;
        for &(p, a) in operators {
            if p != q
                || a.len() != square
                || (q != 0 && !q.is_power_of_two() && !no_wrap(a, rows, q))
            {
                return None;
            }
        }
        let q = u64::from(q);
        // Conservatively discard the first physical step from the
        // linear suffix if the root is exceptional. After it, all
        // positive-modulus states are canonical, even on int64 wrap.
        let offset = u64::from(q != 0 && root.iter().any(|&x| x < 0 || x as u64 >= q));
        let columns = (0..rows)
            .map(|i| (0..rows).map(|j| u64::from(i == j)).collect())
            .collect();
        Some(Self {
            rows,
            cols,
            q,
            offset,
            level: 0,
            exact_span_chain: true,
            moves: operators
                .iter()
                .map(|(_, a)| a.iter().map(|&v| residue(v, q)).collect())
                .collect(),
            bases: vec![Image {
                columns,
                constraints: vec![],
            }],
        })
    }

    fn check_images(&self, target: &[Image]) -> Option<()> {
        if target.is_empty() {
            return None;
        }
        let n = self.rows;
        let q = self.q;
        for im in target {
            if !im
                .columns
                .iter()
                .all(|x| x.len() == n && x.iter().all(|&v| canonical(v, q)))
            {
                return None;
            }
            for (d, form) in &im.constraints {
                if !valid_divisor(q, *d)
                    || form
                        .iter()
                        .any(|&(r, a)| r >= n || a == 0 || !canonical(a, *d))
                {
                    return None;
                }
                for x in &im.columns {
                    let mut sum = 0;
                    for &(r, a) in form {
                        let v = if *d == 0 { x[r] } else { x[r] % *d };
                        sum = plus_prod(sum, a, v, *d);
                    }
                    if sum != 0 {
                        return None;
                    }
                }
            }
        }
        Some(())
    }
    fn check_column(&self, a: &[u64], x: &[u64], dst: &[Vec<u64>], c: &[u64]) -> Option<()> {
        let n = self.rows;
        let q = self.q;
        if c.len() != dst.len() || !c.iter().all(|&v| canonical(v, q)) {
            return None;
        }
        for i in 0..n {
            let lhs = a[i * n..(i + 1) * n]
                .iter()
                .zip(x)
                .fold(0, |s, (&a, &b)| plus_prod(s, a, b, q));
            let rhs = dst
                .iter()
                .zip(c)
                .fold(0, |s, (y, &b)| plus_prod(s, y[i], b, q));
            if lhs != rhs {
                return None;
            }
        }
        Some(())
    }
    fn commit(&mut self, target: Vec<Image>, fixed_span: bool) -> Option<CheckedCover> {
        let earliest_depth = self.level.checked_add(self.offset)?.max(1);
        let level = self.level.checked_add(1)?;
        // Only columns are needed in the next verification. Preserve
        // congruences in the independently checked immutable receipt.
        self.bases = target
            .iter()
            .map(|im| Image {
                columns: im.columns.clone(),
                constraints: vec![],
            })
            .collect();
        self.level = level;
        Some(CheckedCover {
            rows: self.rows,
            cols: self.cols,
            q: self.q,
            earliest_depth,
            fixed_span,
            images: target,
        })
    }
    /// One forward induction. A failed proposal cannot mutate the source
    /// certificate or advance its depth. No assumption on exactness or
    /// minimality of a proposed membership representation is needed.
    pub(crate) fn advance(
        &mut self,
        target: Vec<Image>,
        inclusions: &[Vec<Inclusion>],
    ) -> Option<CheckedCover> {
        self.check_images(&target)?;
        if inclusions.len() != self.bases.len() {
            return None;
        }
        for (src, witnesses) in self.bases.iter().zip(inclusions) {
            if witnesses.len() != self.moves.len() {
                return None;
            }
            for (a, w) in self.moves.iter().zip(witnesses) {
                let dst = &target.get(w.target)?.columns;
                if w.coefficients.len() != src.columns.len() {
                    return None;
                }
                for (x, c) in src.columns.iter().zip(&w.coefficients) {
                    self.check_column(a, x, dst, c)?;
                }
            }
        }
        let result = self.commit(target, false)?;
        self.exact_span_chain = false;
        Some(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn shift_image(q: u64, first: bool) -> (Vec<Image>, Vec<Vec<Inclusion>>) {
        let d = q;
        if first {
            (
                vec![Image {
                    columns: vec![vec![0, 1]],
                    constraints: vec![(d, vec![(0, 1)])],
                }],
                vec![vec![Inclusion {
                    target: 0,
                    coefficients: vec![vec![1], vec![0]],
                }]],
            )
        } else {
            (
                vec![Image {
                    columns: vec![],
                    constraints: vec![(d, vec![(0, 1)]), (d, vec![(1, 1)])],
                }],
                vec![vec![Inclusion {
                    target: 0,
                    coefficients: vec![vec![]],
                }]],
            )
        }
    }
    #[test]
    fn checked_shift_all_supported_rings() {
        let a = [0, 0, 1, 0];
        for q in [0, 2, 3, 4, 6, 17, 1 << 31] {
            let mut v = CoverVerifier::new(2, 1, &[1, 0], &[(q, &a)]).unwrap();
            let (t, w) = shift_image(u64::from(q), true);
            let cover = v.advance(t, &w).unwrap();
            assert_eq!(cover.shape(), (2, 1, u64::from(q)));
            assert!(cover.at_depth(0).is_none());
            assert_eq!(cover.at_depth(1).unwrap()[0].columns.len(), 1);
            let (t, w) = shift_image(u64::from(q), false);
            assert_eq!(
                v.advance(t, &w).unwrap().at_depth(1).unwrap()[0]
                    .columns
                    .len(),
                0
            );
        }
    }
    #[test]
    fn reject_forgery_and_preserve_level() {
        let a = [0, 0, 1, 0];
        let mut v = CoverVerifier::new(2, 1, &[-1, 0], &[(3, &a)]).unwrap();
        let (mut t, w) = shift_image(3, true);
        t[0].constraints.push((3, vec![(1, 1)]));
        assert!(v.advance(t, &w).is_none());
        let (t, mut w) = shift_image(3, true);
        w[0][0].coefficients[0][0] = 0;
        assert!(v.advance(t, &w).is_none());
        let (t, w) = shift_image(3, true);
        assert!(v.advance(t, &w).unwrap().at_depth(1).is_some());
        let (t, w) = shift_image(3, false);
        let r = v.advance(t, &w).unwrap();
        assert!(r.at_depth(1).is_none());
        assert!(r.at_depth(2).is_some());
    }
    #[test]
    fn must_cover_every_label_and_component() {
        let a = [0, 0, 1, 0];
        let b = [0, 1, 0, 0];
        let mut v = CoverVerifier::new(2, 1, &[1, 0], &[(4, &a), (4, &b)]).unwrap();
        let (mut t, mut w) = shift_image(4, true);
        assert!(v.advance(t.clone(), &w).is_none());
        t.push(Image {
            columns: vec![vec![1, 0]],
            constraints: vec![(4, vec![(1, 1)])],
        });
        w[0].push(Inclusion {
            target: 1,
            coefficients: vec![vec![0], vec![1]],
        });
        assert!(v.advance(t.clone(), &w).is_some());
        // B swaps the first image back; an omitted source branch fails.
        assert!(v.advance(t, &w).is_none());
    }
    #[test]
    fn physical_nonpower_wrap_declines() {
        assert!(CoverVerifier::new(1, 1, &[1], &[(3, &[i64::MAX])]).is_none());
        assert!(CoverVerifier::new(1, 1, &[1], &[(4, &[i64::MAX])]).is_some());
        assert!(CoverVerifier::new(1, 1, &[1], &[(3, &[1]), (4, &[1])]).is_none());
    }
}

// A factoring-free proposal builder. All values are canonical residues;
// signed Bezout coefficients are reduced before multiplication.
fn normal(a: i128, q: u64) -> u64 {
    if q == 0 {
        a as u64
    } else {
        a.rem_euclid(i128::from(q)) as u64
    }
}
fn bezout(a: u64, b: u64) -> (u64, i128, i128) {
    let (mut r, mut v) = (i128::from(a), i128::from(b));
    let (mut s, mut t) = (1i128, 0i128);
    let (mut u, mut w) = (0i128, 1i128);
    while v != 0 {
        let k = r / v;
        (r, v) = (v, r - k * v);
        (s, t) = (t, s - k * t);
        (u, w) = (w, u - k * w);
    }
    (r as u64, s, u)
}
fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}
fn lin(x: u64, y: u64, a: i128, b: i128, q: u64) -> u64 {
    plus_prod(plus_prod(0, x, normal(a, q), q), y, normal(b, q), q)
}
fn identity(n: usize) -> Vec<Vec<u64>> {
    (0..n)
        .map(|i| (0..n).map(|j| u64::from(i == j)).collect())
        .collect()
}

struct BasisForm {
    // D=U*A*V, W=U^-1. Active diagonal generators form W*diag(gcd(D,q)).
    u: Vec<Vec<u64>>,
    divisors: Vec<u128>,
    image: Image,
}
impl BasisForm {
    #[cfg(test)]
    fn compile(columns: &[Vec<u64>], n: usize, q: u64) -> Self {
        Self::compile_checked(columns, n, q, &|| true).unwrap()
    }
    fn compile_checked(
        columns: &[Vec<u64>],
        n: usize,
        q: u64,
        proceed: &impl Fn() -> bool,
    ) -> Option<Self> {
        if !proceed() {
            return None;
        }
        let k = columns.len();
        let mut a: Vec<Vec<u64>> = (0..n)
            .map(|i| columns.iter().map(|v| v[i]).collect())
            .collect();
        let mut u = identity(n);
        let mut w = identity(n);
        let modulus = if q == 0 { 1u128 << 64 } else { u128::from(q) };
        let mut divisors = vec![modulus; n];
        for p in 0..n.min(k) {
            if !proceed() {
                return None;
            }
            let Some((i, j)) = (p..n).find_map(|i| (p..k).find(|&j| a[i][j] != 0).map(|j| (i, j)))
            else {
                break;
            };
            a.swap(i, p);
            u.swap(i, p);
            for r in &mut w {
                r.swap(i, p)
            }
            for r in &mut a {
                r.swap(j, p)
            }
            loop {
                for i in p + 1..n {
                    if !proceed() {
                        return None;
                    }
                    let (pivot, b) = (a[p][p], a[i][p]);
                    if b == 0 {
                        continue;
                    }
                    let (g, s, t) = if b % pivot == 0 {
                        (pivot, 1, 0)
                    } else {
                        bezout(pivot, b)
                    };
                    let (c, d) = (-(i128::from(b / g)), i128::from(pivot / g));
                    // [[s,t],[c,d]] has determinant one, including
                    // integral quotient elimination as the t=0 case.
                    for matrix in [&mut a, &mut u] {
                        for j in 0..matrix[p].len() {
                            let (x, y) = (matrix[p][j], matrix[i][j]);
                            matrix[p][j] = lin(x, y, s, t, q);
                            matrix[i][j] = lin(x, y, c, d, q);
                        }
                    }
                    for row in &mut w {
                        let (x, y) = (row[p], row[i]);
                        row[p] = lin(x, y, d, -c, q);
                        row[i] = lin(x, y, -t, s, q);
                    }
                }
                let mut revisit = false;
                for j in p + 1..k {
                    if !proceed() {
                        return None;
                    }
                    let (pivot, b) = (a[p][p], a[p][j]);
                    if b == 0 {
                        continue;
                    }
                    let (g, s, t) = if b % pivot == 0 {
                        (pivot, 1, 0)
                    } else {
                        bezout(pivot, b)
                    };
                    let (c, d) = (-(i128::from(b / g)), i128::from(pivot / g));
                    for row in &mut a {
                        let (x, y) = (row[p], row[j]);
                        row[p] = lin(x, y, s, t, q);
                        row[j] = lin(x, y, c, d, q);
                    }
                    if t != 0 {
                        revisit = true;
                        break;
                    }
                }
                if !revisit {
                    break;
                }
            }
            divisors[p] = gcd(u128::from(a[p][p]), modulus);
        }
        let columns = (0..n)
            .filter(|&i| divisors[i] < modulus)
            .map(|i| {
                w.iter()
                    .map(|row| plus_prod(0, row[i], divisors[i] as u64, q))
                    .collect()
            })
            .collect();
        let constraints = (0..n)
            .filter(|&i| divisors[i] > 1)
            .map(|i| {
                let d = divisors[i] as u64;
                let terms = u[i]
                    .iter()
                    .enumerate()
                    .filter_map(|(j, &v)| {
                        let v = if d == 0 { v } else { v % d };
                        (v != 0).then_some((j, v))
                    })
                    .collect();
                (d, terms)
            })
            .collect();
        Some(Self {
            u,
            divisors,
            image: Image {
                columns,
                constraints,
            },
        })
    }
    /// A checked integer quotient in the diagonal ring coordinates.
    /// The independently checked factorization later verifies it.
    fn coefficients(&self, x: &[u64], q: u64) -> Option<Vec<u64>> {
        let modulus = if q == 0 { 1u128 << 64 } else { u128::from(q) };
        let mut c = vec![];
        for (row, &d) in self.u.iter().zip(&self.divisors) {
            let v = u128::from(
                row.iter()
                    .zip(x)
                    .fold(0, |s, (&a, &b)| plus_prod(s, a, b, q)),
            );
            if v % d != 0 {
                return None;
            }
            if d < modulus {
                c.push((v / d) as u64);
            }
        }
        Some(c)
    }
}
fn applied(a: &[u64], x: &[u64], n: usize, q: u64) -> Vec<u64> {
    a.chunks_exact(n)
        .map(|row| {
            row.iter()
                .zip(x)
                .fold(0, |s, (&a, &b)| plus_prod(s, a, b, q))
        })
        .collect()
}

impl CoverVerifier {
    /// An admitted span step on the same physical graph. The merge retains
    /// at most n basis columns, even when labels or prior modules are many.
    /// For resource admission the caller still needs to price the complete
    /// preparation and checked witnesses against available memory and work.
    #[cfg(test)]
    pub(crate) fn advance_span(&mut self) -> Option<CheckedCover> {
        self.advance_span_with(&|| true)
    }
    pub(crate) fn advance_span_with(
        &mut self,
        proceed: &impl Fn() -> bool,
    ) -> Option<CheckedCover> {
        let n = self.rows;
        let q = self.q;
        let mut dst = BasisForm::compile_checked(&[], n, q, proceed)?;
        for src in &self.bases {
            for a in &self.moves {
                let mut union = dst.image.columns.clone();
                let mut changed = false;
                for x in &src.columns {
                    if !proceed() {
                        return None;
                    }
                    let y = applied(a, x, n, q);
                    if dst.coefficients(&y, q).is_none() {
                        union.push(y);
                        changed = true;
                    }
                }
                if changed {
                    dst = BasisForm::compile_checked(&union, n, q, proceed)?
                }
            }
        }
        // Independent witness checking is streamed per column; never
        // retain all g*n*n coefficients. The full matrix product is
        // conservatively recomputed by check_column.
        self.check_images(std::slice::from_ref(&dst.image))?;
        for src in &self.bases {
            for a in &self.moves {
                for x in &src.columns {
                    if !proceed() {
                        return None;
                    }
                    let c = dst.coefficients(&applied(a, x, n, q), q)?;
                    self.check_column(a, x, &dst.image.columns, &c)?;
                }
            }
        }
        // In the exact span chain started at the ambient module, the
        // next span is contained in the prior one. Reverse inclusion
        // certifies the fixed point; this is a stopping optimization only.
        let fixed = self.exact_span_chain
            && self.bases.len() == 1
            && self.bases[0].columns.iter().all(|x| {
                dst.coefficients(x, q).is_some_and(|c| {
                    (0..n).all(|i| {
                        dst.image
                            .columns
                            .iter()
                            .zip(&c)
                            .fold(0, |s, (y, &v)| plus_prod(s, y[i], v, q))
                            == x[i]
                    })
                })
            });
        if !proceed() {
            return None;
        }
        self.commit(vec![dst.image], fixed)
    }
}

#[cfg(test)]
mod proposal_tests {
    use super::*;
    use std::collections::BTreeSet;
    fn vectors(q: u64, n: usize) -> Vec<Vec<u64>> {
        (0..q.pow(n as u32))
            .map(|mut v| {
                (0..n)
                    .map(|_| {
                        let x = v % q;
                        v /= q;
                        x
                    })
                    .collect()
            })
            .collect()
    }
    fn span(columns: &[Vec<u64>], n: usize, q: u64) -> BTreeSet<Vec<u64>> {
        vectors(q, columns.len())
            .into_iter()
            .map(|coeff| {
                (0..n)
                    .map(|i| {
                        columns
                            .iter()
                            .zip(&coeff)
                            .map(|(x, c)| x[i] * c)
                            .sum::<u64>()
                            % q
                    })
                    .collect()
            })
            .collect()
    }
    #[test]
    fn all_small_maps_exact_and_checked() {
        let mut count = 0;
        for q in [2, 3, 4] {
            for a in vectors(q, 4) {
                let columns = vec![vec![a[0], a[2]], vec![a[1], a[3]]];
                let form = BasisForm::compile(&columns, 2, q);
                let expected = span(&columns, 2, q);
                assert_eq!(span(&form.image.columns, 2, q), expected);
                for x in vectors(q, 2) {
                    assert_eq!(form.coefficients(&x, q).is_some(), expected.contains(&x));
                    let member = form.image.constraints.iter().all(|(d, terms)| {
                        terms.iter().map(|(i, c)| x[*i] * c).sum::<u64>() % d == 0
                    });
                    assert_eq!(member, expected.contains(&x));
                }
                let a: Vec<_> = a.into_iter().map(|v| v as i64).collect();
                let mut v = CoverVerifier::new(2, 1, &[1, 0], &[(q as u32, &a)]).unwrap();
                for _ in 0..3 {
                    assert!(v.advance_span().is_some());
                }
                count += 1;
            }
        }
        assert_eq!(count, 353);
    }
    #[test]
    fn branching_span_matches_independent_set_oracle() {
        let mut seed = 17u64;
        let mut random = |q: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 32) % q
        };
        for q in [2, 3, 4, 6] {
            for _ in 0..50 {
                let a: Vec<i64> = (0..9).map(|_| random(q) as i64).collect();
                let b: Vec<i64> = (0..9).map(|_| random(q) as i64).collect();
                let mut v = CoverVerifier::new(3, 1, &[1, 0, 0], &[(q as u32, &a), (q as u32, &b)])
                    .unwrap();
                let mut source: BTreeSet<_> = vectors(q, 3).into_iter().collect();
                for level in 1..=4 {
                    let mut targets = BTreeSet::from([vec![0u64; 3]]);
                    for m in [&a, &b] {
                        for x in &source {
                            let y: Vec<u64> = m
                                .chunks_exact(3)
                                .map(|r| {
                                    r.iter().zip(x).map(|(&a, &b)| a as u64 * b).sum::<u64>() % q
                                })
                                .collect();
                            if targets.contains(&y) {
                                continue;
                            }
                            let previous: Vec<_> = targets.iter().cloned().collect();
                            for t in previous {
                                for c in 1..q {
                                    targets.insert(
                                        t.iter().zip(&y).map(|(a, b)| (a + c * b) % q).collect(),
                                    );
                                }
                            }
                        }
                    }
                    let cover = v.advance_span().unwrap();
                    let im = &cover.at_depth(level).unwrap()[0];
                    assert_eq!(span(&im.columns, 3, q), targets);
                    assert_eq!(im.columns.len().min(3), im.columns.len());
                    for y in vectors(q, 3) {
                        let member = im.constraints.iter().all(|(d, terms)| {
                            terms.iter().map(|(i, c)| y[*i] * c).sum::<u64>() % d == 0
                        });
                        assert_eq!(member, targets.contains(&y));
                    }
                    source = targets;
                }
            }
        }
    }
    #[test]
    fn cancelled_proposal_is_not_committed() {
        let mut v = CoverVerifier::new(2, 1, &[1, 0], &[(4, &[0, 0, 1, 0])]).unwrap();
        let ticks = std::cell::Cell::new(0);
        assert!(v
            .advance_span_with(&|| {
                ticks.set(ticks.get() + 1);
                ticks.get() < 5
            })
            .is_none());
        let c = v.advance_span().unwrap();
        assert_eq!(c.at_depth(1).unwrap()[0].columns, vec![vec![0, 1]]);
    }
    #[test]
    fn exact_span_fixed_point() {
        let mut v = CoverVerifier::new(2, 1, &[1, 0], &[(4, &[0, 0, 1, 0])]).unwrap();
        assert!(!v.advance_span().unwrap().fixed_span());
        assert!(!v.advance_span().unwrap().fixed_span());
        assert!(v.advance_span().unwrap().fixed_span());
        let mut v = CoverVerifier::new(2, 1, &[1, 0], &[(4, &[0, 1, 1, 0])]).unwrap();
        let c = v.advance_span().unwrap();
        assert!(c.fixed_span() && !c.informative());
    }
    #[test]
    fn word_ring_nonunit_and_composite() {
        for q in [0, 6, 12, 1 << 31] {
            let q128 = if q == 0 { 1u128 << 64 } else { u128::from(q) };
            let a = [2, 0, 0, 3];
            let mut v = CoverVerifier::new(2, 1, &[1, 1], &[(q, &a)]).unwrap();
            let first = v.advance_span().unwrap();
            let image = &first.at_depth(1).unwrap()[0];
            assert_eq!(image.constraints.len(), if q128 % 3 == 0 { 2 } else { 1 });
            for _ in 0..10 {
                assert!(v.advance_span().is_some());
            }
        }
    }
}

// Owned, fixed-layout native table built only from a checked receipt.
// Do not pass external proposal tables directly to the CUDA kernel.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct WireTerm {
    pub row: u32,
    pub reserved: u32,
    pub coefficient: u64,
}
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct WireConstraint {
    pub divisor: u64,
    pub begin: u32,
    pub count: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct WireImage {
    pub begin: u32,
    pub count: u32,
}
pub(crate) struct WireCover {
    pub modulus: u64,
    pub rows: u32,
    pub cols: u32,
    pub images: Vec<WireImage>,
    pub constraints: Vec<WireConstraint>,
    pub terms: Vec<WireTerm>,
}
impl CheckedCover {
    pub(crate) fn wire(&self, depth: u64, budget: usize) -> Option<WireCover> {
        let images = self.at_depth(depth)?;
        let terms_count = images.iter().try_fold(0usize, |sum, im| {
            im.constraints
                .iter()
                .try_fold(sum, |sum, (_, form)| sum.checked_add(form.len()))
        })?;
        let constraints_count = images
            .iter()
            .try_fold(0usize, |sum, im| sum.checked_add(im.constraints.len()))?;
        u32::try_from(terms_count).ok()?;
        u32::try_from(constraints_count).ok()?;
        u32::try_from(images.len()).ok()?;
        let bytes = terms_count
            .checked_mul(std::mem::size_of::<WireTerm>())?
            .checked_add(constraints_count.checked_mul(std::mem::size_of::<WireConstraint>())?)?
            .checked_add(images.len().checked_mul(std::mem::size_of::<WireImage>())?)?;
        // Charge both host staging and eventual device copies.
        if bytes.checked_mul(2)? > budget {
            return None;
        }
        let mut out = WireCover {
            modulus: self.q,
            rows: u32::try_from(self.rows).ok()?,
            cols: u32::try_from(self.cols).ok()?,
            images: vec![],
            constraints: vec![],
            terms: vec![],
        };
        out.images.try_reserve_exact(images.len()).ok()?;
        out.constraints.try_reserve_exact(constraints_count).ok()?;
        out.terms.try_reserve_exact(terms_count).ok()?;
        for im in images {
            let begin = out.constraints.len() as u32;
            for (d, form) in &im.constraints {
                let tbegin = out.terms.len() as u32;
                for &(row, coefficient) in form {
                    out.terms.push(WireTerm {
                        row: u32::try_from(row).ok()?,
                        reserved: 0,
                        coefficient,
                    });
                }
                out.constraints.push(WireConstraint {
                    divisor: *d,
                    begin: tbegin,
                    count: form.len() as u32,
                });
            }
            out.images.push(WireImage {
                begin,
                count: im.constraints.len() as u32,
            });
        }
        Some(out)
    }
}

#[cfg(test)]
mod wire_tests {
    use super::*;
    #[test]
    fn checked_wire_and_exact_peak_budget() {
        assert_eq!(std::mem::size_of::<WireTerm>(), 16);
        assert_eq!(std::mem::size_of::<WireConstraint>(), 16);
        assert_eq!(std::mem::size_of::<WireImage>(), 8);
        let mut v = CoverVerifier::new(2, 1, &[1, 0], &[(0, &[0, 0, 1, 0])]).unwrap();
        let cover = v.advance_span().unwrap();
        assert!(cover.wire(0, 80).is_none());
        assert!(cover.wire(1, 79).is_none());
        let w = cover.wire(1, 80).unwrap();
        assert_eq!((w.modulus, w.rows, w.cols), (0, 2, 1));
        assert_eq!((w.images[0].begin, w.images[0].count), (0, 1));
        assert_eq!((w.constraints[0].divisor, w.constraints[0].count), (0, 1));
        assert_eq!(
            (w.terms[0].row, w.terms[0].reserved, w.terms[0].coefficient),
            (0, 0, 1)
        );
    }
}
