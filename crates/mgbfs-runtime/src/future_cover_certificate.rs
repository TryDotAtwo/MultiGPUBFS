//! Independent, exact admission of algebraic future-target covers.
//! A proposal is not evidence: every source basis and labelled operator
//! must have a checked factorization through a target basis. Only the
//! verified necessary congruences may reach a detector-retirement kernel.

pub(crate) mod packed_product;
pub(crate) mod packed_stream_span;
pub(crate) mod packed_direct_local;
pub(crate) mod packed_root_span;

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
    q: u64,              // zero denotes 2^64
    physical_bound: u64, // zero denotes signed full word
    range_exclusion: bool,
    earliest_depth: u64,
    fixed_span: bool,
    images: Vec<Image>,
    branch_bounds: Option<Vec<u64>>,
}
impl CheckedCover {
    pub(crate) fn fixed_span(&self) -> bool {
        self.fixed_span
    }
    pub(crate) fn earliest_depth(&self) -> u64 {
        self.earliest_depth
    }
    pub(crate) fn informative(&self) -> bool {
        self.range_exclusion
            || self.images.iter().enumerate().all(|(i, im)| {
                !im.constraints.is_empty()
                    || self
                        .branch_bounds
                        .as_ref()
                        .is_some_and(|b| b[i] != self.physical_bound)
            })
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
    physical_bound: u64,
    range_exclusion: bool,
    offset: u64,
    level: u64,
    exact_span_chain: bool,
    exact_union_chain: bool,
    exact_span_fixed: bool,
    // Operators and source bases are fixed by the checked induction,
    // not supplied again by a later proposal.
    moves: Vec<Vec<u64>>,
    bases: Vec<Image>,
}
impl CoverVerifier {
    /// Derive a common quotient of the actual physical graph, not a
    /// uniform-modulus assumption. For every positive modulus m,
    /// reduction modulo q commutes with reduction modulo m when q|m.
    /// Word overflow commutes with q|2^64; an odd factor instead
    /// requires a no-wrap proof over the post-action physical domain.
    pub(crate) fn new(
        rows: usize,
        cols: usize,
        root: &[i64],
        operators: &[(u32, &[i64])],
    ) -> Option<Self> {
        if rows == 0
            || cols == 0
            || operators.is_empty()
            || root.len() != rows.checked_mul(cols)?
            || root.len() > u32::MAX as usize
        {
            return None;
        }
        let square = rows.checked_mul(rows)?;
        let mut common = 0u64;
        let mut maximum = 0u32;
        let mut has_word = false;
        for &(p, a) in operators {
            if p == 1 || p > 1 << 31 || a.len() != square {
                return None;
            }
            if p == 0 {
                has_word = true
            } else {
                common = gcd(u128::from(common), u128::from(p)) as u64;
                maximum = maximum.max(p);
            }
        }
        let physical_bound = if has_word { 0 } else { u64::from(maximum) };
        let range_exclusion =
            physical_bound != 0 && root.iter().any(|&x| x < 0 || x as u64 >= physical_bound);
        let q = if common == 0 {
            0
        } else if common.is_power_of_two()
            || (!has_word && operators.iter().all(|(_, a)| no_wrap(a, rows, maximum)))
        {
            common
        } else {
            // Largest power of two dividing the common modulus:
            // all signed-word wrapping is preserved exactly.
            common & common.wrapping_neg()
        };
        // No nontrivial quotient or physical range exclusion.
        if q == 1 && !range_exclusion {
            return None;
        }
        // A noncanonical root need not obey a no-wrap proof. Drop the
        // first physical edge only for a quotient with an odd factor.
        let offset = u64::from(range_exclusion && q != 0 && !q.is_power_of_two());
        let columns = if q == 1 {
            Vec::new()
        } else {
            (0..rows)
                .map(|i| (0..rows).map(|j| u64::from(i == j)).collect())
                .collect()
        };
        Some(Self {
            rows,
            cols,
            q,
            physical_bound,
            range_exclusion,
            offset,
            level: 0,
            exact_span_chain: true,exact_union_chain:false,exact_span_fixed:false,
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

    /// Exact homogeneous lift of the already certified packed resident
    /// action. Arithmetic is native modular arithmetic, not signed i64
    /// multiplication, so no physical no-wrap hypothesis is needed.
    /// This constructor checks the exact normalized chart shape; the
    /// caller binds it to the actual validated resident program.
    pub(crate) fn packed_homogeneous(
        rank:usize, modulus:u32, maps:&[Vec<Vec<u32>>], deltas:&[Vec<u32>],
        route_labels:Option<&[usize]>, proceed:&impl Fn()->bool,
    )->Option<Self>{
        if modulus<2 || maps.is_empty() || maps.len()!=deltas.len(){
            return None;
        }
        let n=rank.checked_add(1)?;
        let square=n.checked_mul(n)?;
        let count=route_labels.map_or(maps.len(),|r|r.len());
        if count==0 || route_labels.is_some_and(|r|r.windows(2).any(|w|w[0]>=w[1])){return None;}
        let mut moves=Vec::new();
        moves.try_reserve_exact(count).ok()?;
        for i in 0..count{
            if !proceed(){return None;}
            let label=route_labels.map_or(i,|r|r[i]);
            let m=maps.get(label)?;let b=deltas.get(label)?;
            if m.len()!=rank || b.len()!=rank || b.iter().any(|&x|x>=modulus)
                || m.iter().any(|row|row.len()!=rank || row.iter().any(|&x|x>=modulus)){
                return None;
            }
            let mut homogeneous=Vec::new();
            homogeneous.try_reserve_exact(square).ok()?;
            for (row,&shift) in m.iter().zip(b){
                homogeneous.extend(row.iter().map(|&v|u64::from(v)));
                homogeneous.push(u64::from(shift));
            }
            homogeneous.resize(square-1,0);homogeneous.push(1);
            moves.push(homogeneous);
        }
        let columns=(0..n).map(|i|(0..n).map(|j|u64::from(i==j)).collect()).collect();
        Some(Self{rows:n,cols:1,q:u64::from(modulus),physical_bound:u64::from(modulus),
            range_exclusion:false,offset:0,level:0,exact_span_chain:true,exact_union_chain:false,exact_span_fixed:false,moves,
            bases:vec![Image{columns,constraints:vec![]}]})
    }

    pub(crate) fn next_earliest_depth(&self) -> Option<u64> {
        Some(self.level.checked_add(self.offset)?.max(1))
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
        self.commit_at(target,fixed_span,self.level)
    }
    fn commit_at(&mut self,target:Vec<Image>,fixed_span:bool,source_level:u64)->Option<CheckedCover>{
        let earliest_depth = source_level.checked_add(self.offset)?.max(1);
        let level = source_level.checked_add(1)?;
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
            physical_bound: self.physical_bound,
            range_exclusion: self.range_exclusion,
            earliest_depth,
            fixed_span,
            images: target,
            branch_bounds: None,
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
        if self.exact_union_chain{return None;}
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

fn image_span(bases:&[Image],moves:&[Vec<u64>],n:usize,q:u64,
    proceed:&impl Fn()->bool)->Option<BasisForm>{
    let mut dst=BasisForm::compile_checked(&[],n,q,proceed)?;
    for src in bases{
        for a in moves{
            let mut union=dst.image.columns.clone();
            let mut changed=false;
            for x in &src.columns{
                if !proceed(){return None;}
                let y=applied(a,x,n,q);
                if dst.coefficients(&y,q).is_none(){union.push(y);changed=true;}
            }
            if changed{dst=BasisForm::compile_checked(&union,n,q,proceed)?;}
        }
    }
    Some(dst)
}

pub(crate) enum RootRebaseOutcome{
    Ready(CheckedCover),
    Declined,
    Deferred,
}
impl CoverVerifier{
    #[cfg(test)]
    pub(crate) fn root_rebase(&mut self,start:&[i64],against_fixed:bool,proceed:&impl Fn()->bool)->RootRebaseOutcome{
        self.root_rebase_with(start,against_fixed,None,proceed)
    }
    pub(crate) fn compatible_root_evidence(&self,e:&RootModuleEvidence)->bool{
        self.offset==0&&self.q==e.q&&self.rows==e.n
    }
    pub(crate) fn root_rebase_with(&mut self,start:&[i64],against_fixed:bool,evidence:Option<&RootModuleEvidence>,
        proceed:&impl Fn()->bool)->RootRebaseOutcome{
        use RootRebaseOutcome::*;
        // Offset means the exceptional first physical edge did not have
        // a checked quotient. Keep the ambient proof in that case.
        if self.offset!=0||self.q==1||start.len()!=self.rows.saturating_mul(self.cols){
            return Declined;
        }
        if self.exact_union_chain{return RootRebaseOutcome::Declined;}
        let n=self.rows;let q=self.q;
        let build=||->Option<Option<Image>>{
            let owned;
            let root=if let Some(e)=evidence.filter(|e|self.compatible_root_evidence(e)){
                check_root_form(&e.form,n,self.cols,start,&self.moves,q,proceed)?;
                &e.form
            }else{
                owned=root_module_form(n,self.cols,start,&self.moves,q,proceed)?;
                &owned
            };
            self.check_images(std::slice::from_ref(&root.image))?;
            // If the already certified fixed ambient module S lies in M,
            // F^t(M) contains S for every t. Replaying the root chain cannot
            // beat that exact receipt, and would waste pressure work.
            if against_fixed&&self.bases.iter().all(|im|im.columns.iter()
                .all(|x|exact_reconstruct(root,x,q))){return Some(None);}
            let dst=image_span(std::slice::from_ref(&root.image),&self.moves,n,q,proceed)?;
            self.check_images(std::slice::from_ref(&dst.image))?;
            for a in &self.moves{
                for x in &root.image.columns{
                    if !proceed(){return None;}
                    let y=applied(a,x,n,q);
                    let c=dst.coefficients(&y,q)?;
                    self.check_column(a,x,&dst.image.columns,&c)?;
                }
            }
            // F(M)=M gives no new root-derived exclusion: every visited
            // state already lies in M. Distinguish no benefit from an
            // interrupted computation. Also check F(M) subset M directly.
            if !dst.image.columns.iter().all(|x|exact_reconstruct(root,x,q)){
                return None;
            }
            if !proceed(){return None;}
            if root.image.columns.iter().all(|x|exact_reconstruct(&dst,x,q)){
                return Some(None);
            }
            Some(Some(dst.image))
        };
        match build(){
            None=>Deferred,
            Some(None)=>Declined,
            Some(Some(image))=>{
                // Every physical path is now certified within M, so
                // F(M) covers all positive-length targets. Old per-page
                // cursor exclusions came from earlier *true* future sets
                // and remain permanently safe, regardless of envelope.
                self.level=0;
                self.exact_span_chain=true;
                self.exact_span_fixed=false;
                match self.commit(vec![image],false){
                    Some(c)=>Ready(c),None=>Deferred,
                }
            }
        }
    }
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
        if self.exact_union_chain{return None;}
        let n = self.rows;
        let q = self.q;
        let dst = image_span(&self.bases,&self.moves,n,q,proceed)?;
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
        let checked=self.commit(vec![dst.image],fixed)?;
        self.exact_span_fixed=fixed;
        Some(checked)
    }

    fn union_source_level(&self)->Option<u64>{
        // The last fixed-span proof certified equality with its source;
        // that earlier level is already a valid seed for the union.
        if self.exact_span_chain&&self.exact_span_fixed{self.level.checked_sub(1)}else{Some(self.level)}
    }
    pub(crate) fn next_union_earliest_depth(&self)->Option<u64>{
        Some(self.union_source_level()?.checked_add(self.offset)?.max(1))
    }

    /// Exact label-separated image union. Every source/label image is
    /// formed in the same ring, then removed only by witnessed module
    /// containment in another image. A fixed common span or any exact
    /// nested span-chain level is a valid seed; the next exact image
    /// union is a subset of that span. Later unions remain nested.
    /// The caller has already reserved the one-candidate linear-algebra
    /// workspace; budget covers additional live antichain and receipt.
    /// Failure/cancellation leaves the preceding proof unchanged.
    pub(crate) fn advance_union_with(&mut self,budget:usize,proceed:&impl Fn()->bool)
        ->Option<(CheckedCover,usize)>{
        if !self.exact_span_chain&&!self.exact_union_chain{return None;}
        if budget<std::mem::size_of::<LiftBranch>()*2{return None;}
        let n=self.rows;let q=self.q;
        let mut target:Vec<LiftBranch>=Vec::new();let mut retained=0usize;
        for source in &self.bases{
            for a in &self.moves{
                if !proceed(){return None;}
                let mut generated=Vec::new();
                generated.try_reserve_exact(source.columns.len()).ok()?;
                for x in &source.columns{
                    if !proceed(){return None;}
                    generated.push(applied(a,x,n,q));
                }
                let form=BasisForm::compile_checked(&generated,n,q,proceed)?;
                if !verified_lift_image(&form.image,n,q,proceed)
                    || !generated.iter().all(|x|proceed()&&exact_reconstruct(&form,x,q)){
                    return None;
                }
                let candidate=LiftBranch{bound:self.physical_bound,form};
                if lift_covered(&candidate,&target,q,proceed)?{continue;}
                let mut i=0;
                while i<target.len(){
                    if lift_contains(&candidate,&target[i],q,proceed)?{
                        retained=retained.checked_sub(lift_branch_charge(&target[i])?)?;
                        target.remove(i);
                    }else{i+=1;}
                }
                let next=retained.checked_add(lift_branch_charge(&candidate)?)?;
                let slots=target.capacity().max(target.len().checked_add(1)?)
                    .checked_mul(std::mem::size_of::<LiftBranch>()*2)?;
                if next.checked_add(slots)?>budget{return None;}
                target.try_reserve_exact(1).ok()?;
                let slots=target.capacity().checked_mul(std::mem::size_of::<LiftBranch>()*2)?;
                if next.checked_add(slots)?>budget{return None;}
                retained=next;target.push(candidate);
            }
        }
        if target.is_empty()||!proceed(){return None;}
        // Because the union chain is nested, covering every previous
        // source module by one retained image is sufficient for equality.
        // It is not necessary for equality of general unions.
        let mut fixed=true;
        for source in &self.bases{
            let mut covered=false;
            for dst in &target{
                if !proceed(){return None;}
                if source.columns.iter().all(|x|proceed()&&exact_reconstruct(&dst.form,x,q)){
                    covered=true;break;
                }
            }
            if !covered{fixed=false;break;}
        }
        if !proceed(){return None;}
        let charge=retained.checked_add(target.capacity().checked_mul(std::mem::size_of::<LiftBranch>()*2)?)?;
        let images=target.into_iter().map(|b|b.form.image).collect::<Vec<_>>();
        let checked=self.commit_at(images,fixed,self.union_source_level()?)?;
        self.exact_span_chain=false;self.exact_span_fixed=false;self.exact_union_chain=true;
        Some((checked,charge))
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
    fn root_rebase_breaks_a_blind_ambient_fixed_point(){
        for q in [0,2,3,4,6,7]{
            // A: e0->e1, e1->0, e2->e2; B: e0->e1,e1->0,e2->e0.
            // F(ambient)=ambient, but F(span(e0,e1))=span(e1).
            let a=[0,0,0,1,0,0,0,0,1];
            let b=[0,0,1,1,0,0,0,0,0];
            let root=[1,0,0];
            let mut v=CoverVerifier::new(3,1,&root,&[(q,&a),(q,&b)]).unwrap();
            let old=v.advance_span().unwrap();
            assert!(old.fixed_span()&&!old.informative());
            assert!(matches!(v.root_rebase(&root,true,&||false),RootRebaseOutcome::Deferred));
            assert_eq!(v.level,1);
            let RootRebaseOutcome::Ready(c)=v.root_rebase(&root,true,&||true) else{panic!("root rebase")};
            assert!(c.informative()&&!c.fixed_span());assert_eq!(v.level,1);
            let im=&c.at_depth(1).unwrap()[0];
            assert_eq!(im.columns,vec![vec![0,1,0]]);
            assert!(!im.constraints.is_empty());
            let next=v.advance_span().unwrap();
            assert!(next.at_depth(1).unwrap()[0].columns.is_empty());
            assert!(v.advance_span().unwrap().fixed_span());
        }
        // Surjective action on the root module: F(M)=M, no new exclusion.
        let root=[1,0];
        let mut v=CoverVerifier::new(2,1,&root,&[(4,&[1,0,0,1])]).unwrap();
        assert!(v.advance_span().unwrap().fixed_span());
        assert!(matches!(v.root_rebase(&root,true,&||true),RootRebaseOutcome::Declined));
        assert_eq!(v.level,1);
        // The old fixed image is zero, hence lies in the root span.
        // Even a transient root must not buy an already exhausted chain.
        let mut v=CoverVerifier::new(2,1,&root,&[(4,&[0,0,1,0])]).unwrap();
        for _ in 0..2{assert!(!v.advance_span().unwrap().fixed_span());}
        assert!(v.advance_span().unwrap().fixed_span());
        let level=v.level;
        assert!(matches!(v.root_rebase(&root,true,&||true),RootRebaseOutcome::Declined));
        assert_eq!(v.level,level);
        // Exceptional noncanonical root in odd quotient cannot seed this proof.
        let mut v=CoverVerifier::new(2,1,&[-1,0],&[(3,&[1,0,0,1])]).unwrap();
        assert!(matches!(v.root_rebase(&[-1,0],true,&||true),RootRebaseOutcome::Declined));
    }
    #[test]
    fn root_rebase_pressure_chain_one_row_per_page(){
        let n=32usize;let rows=n+1;let q=7u32;
        let a=(0..rows).flat_map(|i|(0..rows).map(move|j|
            i64::from((i==j+1&&i<n)||i==j&&i==n))).collect::<Vec<_>>();
        let b=(0..rows).flat_map(|i|(0..rows).map(move|j|
            i64::from((i==j+1&&i<n)||i==0&&j==n))).collect::<Vec<_>>();
        let exact=(0..=n).map(|i|(0..rows).map(|j|u64::from(i<n&&i==j))
            .collect::<Vec<_>>()).collect::<Vec<_>>();
        let root=exact[0].iter().map(|&x|x as i64).collect::<Vec<_>>();
        let ops=[(q,a.as_slice()),(q,b.as_slice())];
        let mut v=CoverVerifier::new(rows,1,&root,&ops).unwrap();
        let old=v.advance_span().unwrap();
        assert!(old.fixed_span()&&!old.informative());
        // Independently check the physical path itself.
        for i in 0..n{
            for op in [&a,&b]{
                assert_eq!(op.chunks_exact(rows).map(|row|row.iter().zip(&exact[i])
                    .map(|(&a,&x)|a as u64*x).sum::<u64>()%u64::from(q)).collect::<Vec<_>>(),exact[i+1]);
            }
        }
        let started=std::time::Instant::now();
        let RootRebaseOutcome::Ready(mut c)=v.root_rebase(&root,true,&||true) else{panic!("root rebase")};
        let prep=started.elapsed();
        let mut pages=vec![0,1,2];let mut peak=pages.len();
        for d in 2..n{
            if d>2{c=v.advance_span().unwrap();}
            let im=&c.at_depth(d as u64).unwrap()[0];
            let member=|x:&[u64]|im.constraints.iter().all(|(m,terms)|terms.iter()
                .map(|&(i,a)|a*x[i]).sum::<u64>()%*m==0);
            assert!(exact[d+1..].iter().all(|x|member(x)));
            pages.retain(|&i|i+1>=d||member(&exact[i]));
            assert_eq!(pages,vec![d-1,d]);
            pages.push(d+1);peak=peak.max(pages.len());
        }
        println!("root-seeded chain: states={} model_peak_pages={peak} baseline_pages={} prep={prep:?} full={:?}",exact.len(),exact.len(),started.elapsed());
        assert_eq!(peak,3);
    }
    #[test]
    fn root_rebase_matches_independent_future_spans(){
        let mut seed=29u64;
        let mut rng=|q|{seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1);(seed>>32)%q};
        let mut ready=0;
        for q in [2,3,4,6]{
            for _ in 0..35{
                let root:Vec<i64>=(0..3).map(|_|rng(q) as i64).collect();
                let a:Vec<i64>=(0..9).map(|_|rng(q) as i64).collect();
                let b:Vec<i64>=(0..9).map(|_|rng(q) as i64).collect();
                let ops=[(q as u32,a.as_slice()),(q as u32,b.as_slice())];
                let mut v=CoverVerifier::new(3,1,&root,&ops).unwrap();
                // Independent finite exact semigroup orbit, then span.
                let root_u=root.iter().map(|&x|x as u64).collect::<Vec<_>>();
                let apply=|m:&[i64],x:&[u64]|m.chunks_exact(3).map(|r|
                    r.iter().zip(x).map(|(&a,&b)|a as u64*b).sum::<u64>()%q).collect::<Vec<_>>();
                let mut orbit=BTreeSet::from([root_u.clone()]);
                let mut frontier=vec![root_u];
                while let Some(x)=frontier.pop(){
                    for m in [&a,&b]{
                        let y=apply(m,&x);
                        if orbit.insert(y.clone()){frontier.push(y);}
                    }
                }
                // Independent closure under scalar addition, no modular basis routine.
                let mut module=BTreeSet::from([vec![0u64;3]]);
                for x in orbit{
                    if module.contains(&x){continue;}
                    let previous=module.iter().cloned().collect::<Vec<_>>();
                    for z in previous{
                        for c in 1..q{
                            module.insert(z.iter().zip(&x).map(|(&a,&b)|(a+c*b)%q).collect());
                        }
                    }
                }
                let step=|source:&BTreeSet<Vec<u64>>|{
                    let mut target=BTreeSet::from([vec![0u64;3]]);
                    for m in [&a,&b]{
                        for x in source{
                            let y=apply(m,x);
                            if target.contains(&y){continue;}
                            let previous=target.iter().cloned().collect::<Vec<_>>();
                            for z in previous{for c in 1..q{
                                target.insert(z.iter().zip(&y).map(|(&a,&b)|(a+c*b)%q).collect());
                            }}
                        }
                    }target
                };
                let mut expected=step(&module);
                match v.root_rebase(&root,false,&||true){
                    RootRebaseOutcome::Declined=>assert_eq!(expected,module),
                    RootRebaseOutcome::Deferred=>panic!("unexpected CPU refusal"),
                    RootRebaseOutcome::Ready(mut c)=>{
                        ready+=1;assert!(expected.len()<module.len());
                        for level in 1..=4{
                            let im=&c.at_depth(level).unwrap()[0];
                            assert_eq!(span(&im.columns,3,q),expected);
                            expected=step(&expected);
                            c=v.advance_span().unwrap();
                        }
                    }
                }
            }
        }
        println!("root rebase strict image: {ready}/140");
        assert!(ready>0);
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
    pub physical_bound: u64,
    pub rows: u32,
    pub cols: u32,
    pub images: Vec<WireImage>,
    pub constraints: Vec<WireConstraint>,
    pub terms: Vec<WireTerm>,
}
impl CheckedCover {
    pub(crate) fn wire(&self, depth: u64, budget: usize) -> Option<WireCover> {
        if self.branch_bounds.is_some() {
            return None;
        }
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
            physical_bound: self.physical_bound,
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

#[cfg(test)]
mod projection_tests {
    use super::*;
    fn member(c: &CheckedCover, x: &[i64], depth: u64) -> bool {
        if c.physical_bound != 0 && x.iter().any(|&v| v < 0 || v as u64 >= c.physical_bound) {
            return false;
        }
        c.at_depth(depth).unwrap().iter().any(|im| {
            im.constraints.iter().all(|(d, terms)| {
                (0..c.cols).all(|col| {
                    terms.iter().fold(0, |s, &(row, a)| {
                        plus_prod(s, residue(x[row * c.cols + col], *d), a, *d)
                    }) == 0
                })
            })
        })
    }
    #[test]
    fn packed_exact_image_union_matches_independent_ambient_word_oracle(){
        // Shift a two-register word, insert one of two residues. For q=2
        // the full union can equal the ambient space without any single
        // branch doing so; pairwise fixed-point detection is sufficient
        // only and may keep refining. Composite rings are exact too.
        use std::collections::BTreeSet;
        let maps=vec![vec![vec![0,0],vec![1,0]],vec![vec![0,0],vec![1,0]]];
        let deltas=vec![vec![0,0],vec![1,0]];
        for q in [2u32,3,4,6,7]{
            let mut v=CoverVerifier::packed_homogeneous(2,q,&maps,&deltas,None,&||true).unwrap();
            let blind=v.advance_span_with(&||true).unwrap();assert!(blind.fixed_span()&&!blind.informative());
            let mut exact=(0..q).flat_map(|x|(0..q).map(move |y|[x,y])).collect::<BTreeSet<_>>();
            for step in 1..=4{
                exact=exact.iter().flat_map(|z|[[0,z[0]],[1,z[0]]]).collect();
                let (cover,charge)=v.advance_union_with(usize::MAX,&||true).unwrap();
                assert!(charge>0);
                let depth=step.max(1);
                for x in 0..q{for y in 0..q{
                    assert_eq!(member(&cover,&[i64::from(x),i64::from(y),1],depth),exact.contains(&[x,y]));
                }}
            }
        }
    }

    #[test]
    fn packed_homogeneous_ring_receipt_uses_actual_labels_and_affine_constant(){
        // T(x,y)=(x+1,1) over the resident ring; full labelled action
        // also contains an identity, so only the selected route may use
        // the strictly smaller image. The constant is essential.
        let maps=vec![vec![vec![1,0],vec![0,0]],vec![vec![1,0],vec![0,1]]];
        let shifts=vec![vec![1,1],vec![0,0]];
        for q in [2u32,3,4,6,257,2147483647,4294967291]{
            let mut v=CoverVerifier::packed_homogeneous(2,q,&maps,&shifts,Some(&[0]),&||true).unwrap();
            let c=v.advance_span_with(&||true).unwrap();
            assert_eq!(c.shape(),(3,1,u64::from(q)));
            for x in [0i64,1,i64::from(q)-1]{
                assert!(member(&c,&[x,1,1],1));
                assert!(!member(&c,&[x,0,1],1));
            }
            assert!(v.advance_span_with(&||true).unwrap().fixed_span());
            let mut full=CoverVerifier::packed_homogeneous(2,q,&maps,&shifts,None,&||true).unwrap();
            assert!(!full.advance_span_with(&||true).unwrap().informative());
            assert!(CoverVerifier::packed_homogeneous(2,q,&maps,&shifts,Some(&[1,0]),&||true).is_none());
            assert!(CoverVerifier::packed_homogeneous(2,q,&maps,&shifts,Some(&[3]),&||true).is_none());
        }
        assert!(CoverVerifier::packed_homogeneous(2,3,&maps,&shifts,None,&||false).is_none());
    }
    fn physical(a: &[i64], x: &[i64], n: usize, m: usize, q: u32) -> Vec<i64> {
        (0..n)
            .flat_map(|i| {
                (0..m).map(move |j| {
                    let s = (0..n).fold(0i64, |s, k| {
                        s.wrapping_add(a[i * n + k].wrapping_mul(x[k * m + j]))
                    });
                    if q == 0 {
                        s
                    } else {
                        s.rem_euclid(i64::from(q))
                    }
                })
            })
            .collect()
    }
    #[test]
    fn mixed_modulus_projection_never_excludes_physical_successors() {
        let mut seed = 91u64;
        let mut random = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            seed
        };
        for (qa, qb) in [
            (4, 6),
            (6, 9),
            (4, 8),
            (3, 6),
            (6, 10),
            (0, 6),
            (0, 8),
            (6, 6),
        ] {
            for trial in 0..50 {
                let a: Vec<_> = (0..4)
                    .map(|_| {
                        if trial % 2 == 0 {
                            (random() % 11) as i64 - 5
                        } else {
                            random() as i64
                        }
                    })
                    .collect();
                let b: Vec<_> = (0..4)
                    .map(|_| {
                        if trial % 2 == 0 {
                            (random() % 11) as i64 - 5
                        } else {
                            random() as i64
                        }
                    })
                    .collect();
                let root = vec![i64::MAX, i64::MIN, 13, -2];
                let ops = [(qa, a.as_slice()), (qb, b.as_slice())];
                let Some(mut v) = CoverVerifier::new(2, 2, &root, &ops) else {
                    continue;
                };
                let mut states = vec![root];
                // Covers are for future targets; after the optional
                // exceptional root edge the exact physical expansion
                // is independently evaluated, including signed wrap.
                for step in 1..=5 {
                    let next: Vec<_> = states
                        .iter()
                        .flat_map(|x| ops.iter().map(|&(q, a)| physical(a, x, 2, 2, q)))
                        .collect();
                    states = next;
                    let c = v.advance_span().unwrap();
                    let extra_states = if c.earliest_depth() >= step as u64 {
                        states
                            .iter()
                            .flat_map(|x| ops.iter().map(|&(q, a)| physical(a, x, 2, 2, q)))
                            .collect::<Vec<_>>()
                    } else {
                        states.clone()
                    };
                    let depth = c.earliest_depth().max(step as u64 - 1);
                    for x in &extra_states {
                        assert!(member(&c, x, depth), "{qa} {qb} {trial} {step}");
                    }
                }
            }
        }
    }
    #[test]
    fn mixed_quotient_range_is_not_the_quotient_modulus() {
        let a = [0, 0, 1, 0];
        let mut v = CoverVerifier::new(2, 1, &[1, 0], &[(6, &a), (9, &a)]).unwrap();
        let c = v.advance_span().unwrap();
        assert_eq!(c.shape(), (2, 1, 3));
        assert_eq!(c.physical_bound, 9);
        assert!(member(&c, &[3, 8], 1)); // residues (0,2) are in the quotient image
        assert!(!member(&c, &[1, 8], 1));
        assert!(!member(&c, &[0, 9], 1));
        let mut v = CoverVerifier::new(1, 1, &[-5], &[(2, &[1]), (3, &[1])]).unwrap();
        let c = v.advance_span().unwrap();
        assert!(c.informative());
        assert!(member(&c, &[2], 1));
        assert!(!member(&c, &[-5], 1));
    }
}

// Label-separated image lifts. All certificate construction stays in
// the same exact modular arithmetic as the common-quotient verifier.
struct LiftBranch {
    bound: u64,
    form: BasisForm,
}
fn vec_matrix_bytes(a: &Vec<Vec<u64>>) -> Option<usize> {
    a.iter().try_fold(
        a.capacity().checked_mul(std::mem::size_of::<Vec<u64>>())?,
        |s, r| s.checked_add(r.capacity().checked_mul(std::mem::size_of::<u64>())?),
    )
}
fn image_payload(im: &Image) -> Option<usize> {
    let mut size = vec_matrix_bytes(&im.columns)?.checked_add(
        im.constraints
            .capacity()
            .checked_mul(std::mem::size_of::<(u64, Vec<(usize, u64)>)>())?,
    )?;
    for (_, terms) in &im.constraints {
        size = size.checked_add(
            terms
                .capacity()
                .checked_mul(std::mem::size_of::<(usize, u64)>())?,
        )?;
    }
    Some(size)
}
fn lift_branch_charge(b: &LiftBranch) -> Option<usize> {
    // Candidate form and retained receipt coexist. Include their
    // vector headers and two branch slots during Vec relocation.
    image_payload(&b.form.image)?
        .checked_mul(2)?
        .checked_add(vec_matrix_bytes(&b.form.u)?)?
        .checked_add(
            b.form
                .divisors
                .capacity()
                .checked_mul(std::mem::size_of::<u128>())?,
        )?
        .checked_add(std::mem::size_of::<LiftBranch>().checked_mul(2)?)?
        .checked_add(std::mem::size_of::<Image>())?
        .checked_add(std::mem::size_of::<u64>())
}
fn exact_reconstruct(form: &BasisForm, x: &[u64], q: u64) -> bool {
    form.coefficients(x, q).is_some_and(|c| {
        c.len() == form.image.columns.len()
            && x.iter().enumerate().all(|(i, &v)| {
                form.image
                    .columns
                    .iter()
                    .zip(&c)
                    .fold(0, |s, (y, &a)| plus_prod(s, y[i], a, q))
                    == v
            })
    })
}
/// Exact invariant root span for an already admitted quotient action.
fn root_module_form(n:usize,cols:usize,start:&[i64],moves:&[Vec<u64>],q:u64,
    proceed:&impl Fn()->bool)->Option<BasisForm>{
    let mut form=BasisForm::compile_checked(&[],n,q,proceed)?;
    for j in 0..cols{
        if !proceed(){return None;}
        let x=(0..n).map(|i|residue(start[i*cols+j],q)).collect::<Vec<_>>();
        if !exact_reconstruct(&form,&x,q){
            let mut union=form.image.columns.clone();union.push(x);
            form=BasisForm::compile_checked(&union,n,q,proceed)?;
        }
    }
    loop{
        let mut changed=false;
        for a in moves{
            if !proceed(){return None;}
            let mut union=form.image.columns.clone();
            for x in &form.image.columns{
                if !proceed(){return None;}
                let y=applied(a,x,n,q);
                if !exact_reconstruct(&form,&y,q){union.push(y);changed=true;}
            }
            if union.len()>form.image.columns.len(){
                let next=BasisForm::compile_checked(&union,n,q,proceed)?;
                if !union.iter().all(|x|exact_reconstruct(&next,x,q)){return None;}
                form=next;
            }
        }
        if !changed{break;}
    }
    check_root_form(&form,n,cols,start,moves,q,proceed)?;
    Some(form)
}

fn check_root_form(form:&BasisForm,n:usize,cols:usize,start:&[i64],moves:&[Vec<u64>],q:u64,
    proceed:&impl Fn()->bool)->Option<()>{
    // Independent sufficient induction: actual root membership and all
    // actual labelled images in the returned module.
    for j in 0..cols{
        if !proceed(){return None;}
        let x=(0..n).map(|i|residue(start[i*cols+j],q)).collect::<Vec<_>>();
        if !exact_reconstruct(form,&x,q){return None;}
    }
    for a in moves{
        for x in &form.image.columns{
            if !proceed()||!exact_reconstruct(form,&applied(a,x,n,q),q){return None;}
        }
    }
    Some(())
}

// This artifact is produced only by checked root-module construction. It
// may be borrowed by a second certificate, never supplied by a graph hint.
pub(crate) struct RootModuleEvidence{n:usize,q:u64,form:BasisForm}
pub(crate) enum ReturnRootOutcome{
    Bijective(Vec<Vec<u64>>,Vec<Vec<u64>>,u64),
    NonSurjective(RootModuleEvidence),
    Declined,
    Deferred,
}

/// Construct a sound invariant module containing all root columns. If every
/// actual operator maps this finite module onto itself, a right return word
/// is also a left return word. Reuse the existing exact modular basis and
/// independently reconstruct every root/image column before admitting it.
/// A non-surjective restriction preserves its checked invariant basis
/// for the alternative future-image proof; unsupported physical ring
/// semantics do not produce evidence.
pub(crate) fn return_root_module(
    n:usize,cols:usize,start:&[i64],operators:&[(u32,&[i64])],
    proceed:&impl Fn()->bool,
)->ReturnRootOutcome{
    use ReturnRootOutcome::*;
    let Some(first)=operators.first() else{return Declined};
    let q=u64::from(first.0);
    if n==0||cols==0||Some(start.len())!=n.checked_mul(cols)||
        operators.iter().any(|(m,a)|u64::from(*m)!=q||a.len()!=n.checked_mul(n).unwrap_or(0))||
        (q!=0&&start.iter().any(|&x|x<0||x as u64>=q))||
        (q!=0&&!q.is_power_of_two()&&operators.iter().any(|(_,a)|!no_wrap(a,n,q as u32))){
        return Declined;
    }
    let moves:Vec<Vec<u64>>=operators.iter().map(|(_,a)|a.iter().map(|&x|residue(x,q)).collect()).collect();
    let Some(form)=root_module_form(n,cols,start,&moves,q,proceed) else{return Deferred};
    for a in &moves{
        if !proceed(){return Deferred;}
        let image=form.image.columns.iter().map(|x|applied(a,x,n,q)).collect::<Vec<_>>();
        let Some(dst)=BasisForm::compile_checked(&image,n,q,proceed) else{return Deferred};
        // The source basis and image basis are exact spans. If the image
        // does not span the source, no uniform positive inverse on this
        // invariant module can be found by this method.
        if !form.image.columns.iter().all(|x|exact_reconstruct(&dst,x,q)){
            return NonSurjective(RootModuleEvidence{n,q,form});
        }
    }
    Bijective(moves,form.image.columns,q)
}

fn verified_lift_image(im: &Image, n: usize, q: u64, proceed: &impl Fn() -> bool) -> bool {
    if !im
        .columns
        .iter()
        .all(|x| x.len() == n && x.iter().all(|&v| canonical(v, q)))
    {
        return false;
    }
    for (d, terms) in &im.constraints {
        if !proceed()
            || !valid_divisor(q, *d)
            || terms
                .iter()
                .any(|&(i, a)| i >= n || a == 0 || !canonical(a, *d))
        {
            return false;
        }
        for col in &im.columns {
            let s = terms.iter().fold(0, |s, &(i, a)| {
                let x = if *d == 0 { col[i] } else { col[i] % *d };
                plus_prod(s, x, a, *d)
            });
            if s != 0 {
                return false;
            }
        }
    }
    true
}
fn lift_contains(
    outer: &LiftBranch,
    inner: &LiftBranch,
    q: u64,
    proceed: &impl Fn() -> bool,
) -> Option<bool> {
    if !(outer.bound == 0 || inner.bound != 0 && inner.bound <= outer.bound) {
        return Some(false);
    }
    for x in &inner.form.image.columns {
        if !proceed() {
            return None;
        }
        if !exact_reconstruct(&outer.form, x, q) {
            return Some(false);
        }
    }
    Some(true)
}
fn lift_covered(
    inner: &LiftBranch,
    outer: &[LiftBranch],
    q: u64,
    proceed: &impl Fn() -> bool,
) -> Option<bool> {
    for branch in outer {
        if lift_contains(branch, inner, q, proceed)? {
            return Some(true);
        }
    }
    Some(false)
}

// Exact equality of coefficient rows in a certified quotient. Sort
// indices, not materialized signatures: O(n) extra index storage.
fn row_classes(
    columns: &[Vec<u64>],
    n: usize,
    modulus: u64,
    proceed: &impl Fn() -> bool,
) -> Option<Vec<usize>> {
    if !proceed() {
        return None;
    }
    let value = |x: u64| if modulus == 0 { x } else { x % modulus };
    let cmp = |i: usize, j: usize| {
        columns
            .iter()
            .map(|x| value(x[i]))
            .cmp(columns.iter().map(|x| value(x[j])))
    };
    let mut order: Vec<_> = (0..n).collect();
    order.sort_unstable_by(|&i, &j| cmp(i, j).then(i.cmp(&j)));
    let mut reps = vec![0; n];
    let mut prev = None;
    let mut rep = 0;
    for i in order {
        if !proceed() {
            return None;
        }
        if prev.map_or(true, |j| cmp(i, j) != std::cmp::Ordering::Equal) {
            rep = i
        }
        reps[i] = rep;
        prev = Some(i);
    }
    Some(reps)
}

pub(crate) struct LiftVerifier {
    n: usize,
    m: usize,
    q: u64,
    global_bound: u64,
    no_wrap_all: bool,
    range_exclusion: bool,
    offset: u64,
    level: u64,
    moves: Vec<(u64, Vec<u64>)>,
    branches: Vec<LiftBranch>,
}
impl LiftVerifier {
    /// Word ring is universally valid. When every positive action has
    /// a signed no-wrap proof, use the lcm if it fits the native modulus
    /// representation; otherwise retain the exact word-ring fallback.
    pub(crate) fn new(
        n: usize,
        m: usize,
        root: &[i64],
        operators: &[(u32, &[i64])],
    ) -> Option<Self> {
        if n == 0
            || m == 0
            || operators.is_empty()
            || root.len() != n.checked_mul(m)?
            || root.len() > u32::MAX as usize
        {
            return None;
        }
        let square = n.checked_mul(n)?;
        if operators
            .iter()
            .any(|(p, a)| *p == 1 || *p > 1 << 31 || a.len() != square)
        {
            return None;
        }
        let maximum = operators.iter().map(|(p, _)| *p).max()?;
        let has_word = operators.iter().any(|(p, _)| *p == 0);
        let global_bound = if has_word { 0 } else { u64::from(maximum) };
        let range_exclusion =
            global_bound != 0 && root.iter().any(|&x| x < 0 || x as u64 >= global_bound);
        let mut q = 0u64;
        let no_wrap_all = !has_word && operators.iter().all(|(_, a)| no_wrap(a, n, maximum));
        if no_wrap_all {
            let mut lcm = 1u128;
            for &(p, _) in operators {
                lcm = (lcm / gcd(lcm, u128::from(p))) * u128::from(p);
                if lcm > u128::from(u32::MAX) {
                    lcm = 0;
                    break;
                }
            }
            q = lcm as u64;
        }
        let offset = u64::from(q != 0 && !q.is_power_of_two() && range_exclusion);
        let identity = identity(n);
        let ambient = BasisForm {
            u: identity.clone(),
            divisors: vec![1; n],
            image: Image {
                columns: identity,
                constraints: vec![],
            },
        };
        let mut moves: Vec<(u64, Vec<u64>)> = operators
            .iter()
            .map(|(p, a)| (u64::from(*p), a.iter().map(|&x| residue(x, q)).collect()))
            .collect();
        // Exact projection aliases have identical cover implications;
        // actual BFS retains every labelled generator occurrence.
        moves.sort_unstable();
        moves.dedup();
        Some(Self {
            n,
            m,
            q,
            global_bound,
            no_wrap_all,
            range_exclusion,
            offset,
            level: 0,
            moves,
            branches: vec![LiftBranch {
                bound: 0,
                form: ambient,
            }],
        })
    }
    pub(crate) fn next_earliest_depth(&self) -> Option<u64> {
        Some(self.level.checked_add(self.offset)?.max(1))
    }
    /// Cheaper common quotient of the same immutable physical proof.
    /// The ring already certifies wrap/no-wrap; reduce the retained
    /// coefficients again, without copying the original physical graph.
    pub(crate) fn common_fallback(&self) -> Option<CoverVerifier> {
        let mut common = 0u64;
        for (p, _) in &self.moves {
            if *p != 0 {
                common = gcd(u128::from(common), u128::from(*p)) as u64;
            }
        }
        let q = if self.q == 0 && common != 0 && !self.no_wrap_all {
            common & common.wrapping_neg()
        } else {
            common
        };
        if q == 1 && !self.range_exclusion {
            return None;
        }
        let offset = u64::from(self.range_exclusion && q != 0 && !q.is_power_of_two());
        let columns = if q == 1 { vec![] } else { identity(self.n) };
        Some(CoverVerifier {
            rows: self.n,
            cols: self.m,
            q,
            physical_bound: self.global_bound,
            range_exclusion: self.range_exclusion,
            offset,
            level: 0,
            exact_span_chain: true,exact_union_chain:false,exact_span_fixed:false,
            moves: self
                .moves
                .iter()
                .map(|(_, a)| {
                    a.iter()
                        .map(|&v| {
                            if q == 0 {
                                v
                            } else if self.q == 0 && !q.is_power_of_two() {
                                residue(v as i64, q)
                            } else {
                                v % q
                            }
                        })
                        .collect()
                })
                .collect(),
            bases: vec![Image {
                columns,
                constraints: vec![],
            }],
        })
    }
    pub(crate) fn advance_with(
        &mut self,
        budget: usize,
        proceed: &impl Fn() -> bool,
    ) -> Option<CheckedCover> {
        let n = self.n;
        let q = self.q;
        let modulus = if q == 0 { 1u128 << 64 } else { u128::from(q) };
        let mut target: Vec<LiftBranch> = Vec::new();
        let mut retained = 0usize;
        for source in &self.branches {
            if !proceed() {
                return None;
            }
            let mut projected = source.form.image.columns.clone();
            if source.bound != 0 {
                for i in 0..n {
                    if !proceed() {
                        return None;
                    }
                    // All values in that coordinate are multiples of
                    // this ideal divisor. Canonical physical bound
                    // forces zero whenever the divisor reaches it.
                    let d = projected
                        .iter()
                        .fold(modulus, |d, x| gcd(d, u128::from(x[i])));
                    if d >= u128::from(source.bound) {
                        for x in &mut projected {
                            x[i] = 0
                        }
                    }
                }
                // On the actual positive physical interval, equality
                // modulo any divisor at least the bound is exact.
                // The lcm admits the bound itself; the word ring
                // admits the smallest covering power of two.
                let d = if q == 0 {
                    source.bound.next_power_of_two()
                } else {
                    source.bound
                };
                let reps = row_classes(&projected, n, d, proceed)?;
                for col in &mut projected {
                    for i in 0..n {
                        col[i] = col[reps[i]]
                    }
                }
            }
            for (bound, a) in &self.moves {
                if !proceed() {
                    return None;
                }
                let mut generated = Vec::with_capacity(projected.len());
                for x in &projected {
                    if !proceed() {
                        return None;
                    }
                    generated.push(applied(a, x, n, q));
                }
                if *bound != 0 {
                    let d = gcd(modulus, u128::from(*bound));
                    // Equality of projected dot rows in the word
                    // ring (or mod m under the no-wrap lcm) proves
                    // exact equality of their physical outputs.
                    let comparison = if q == 0 { 0 } else { *bound };
                    let reps = row_classes(&generated, n, comparison, proceed)?;
                    let zero: Vec<_> = (0..n)
                        .map(|i| {
                            generated.iter().all(|x| {
                                if comparison == 0 {
                                    x[i] == 0
                                } else {
                                    x[i] % comparison == 0
                                }
                            })
                        })
                        .collect();
                    // Every physical output is fixed by copying its
                    // representative, and by zeroing proven zeros.
                    for col in &mut generated {
                        for i in 0..n {
                            col[i] = if zero[reps[i]] { 0 } else { col[reps[i]] };
                        }
                    }
                    if d < modulus {
                        for i in 0..n {
                            if !proceed() {
                                return None;
                            }
                            if reps[i] == i && !zero[i] {
                                let v = (0..n)
                                    .map(|j| if reps[j] == i { d as u64 } else { 0 })
                                    .collect();
                                generated.push(v);
                            }
                        }
                    }
                }
                let form = BasisForm::compile_checked(&generated, n, q, proceed)?;
                if !verified_lift_image(&form.image, n, q, proceed)
                    || !generated
                        .iter()
                        .all(|x| proceed() && exact_reconstruct(&form, x, q))
                {
                    return None;
                }
                let candidate = LiftBranch {
                    bound: *bound,
                    form,
                };
                if lift_covered(&candidate, &target, q, proceed)? {
                    continue;
                }
                // Discard only a fully witnessed inclusion, never a
                // heuristic score or a partial algebraic preparation.
                let mut i = 0;
                while i < target.len() {
                    if lift_contains(&candidate, &target[i], q, proceed)? {
                        retained = retained.checked_sub(lift_branch_charge(&target[i])?)?;
                        target.remove(i);
                    } else {
                        i += 1
                    }
                }
                let next = retained.checked_add(lift_branch_charge(&candidate)?)?;
                // The vector's high-water capacity survives removals.
                // Account separately for old/new slot allocations.
                let slots = target
                    .capacity()
                    .max(target.len().checked_add(1)?)
                    .checked_mul(std::mem::size_of::<LiftBranch>() * 2)?;
                if next.checked_add(slots)? > budget {
                    return None;
                }
                target.try_reserve_exact(1).ok()?;
                let actual_slots = target
                    .capacity()
                    .checked_mul(std::mem::size_of::<LiftBranch>() * 2)?;
                if next.checked_add(actual_slots)? > budget {
                    return None;
                }
                target.push(candidate);
                retained = next;
            }
        }
        if target.is_empty() || !proceed() {
            return None;
        }
        let mut fixed = true;
        for source in &self.branches {
            if !lift_covered(source, &target, q, proceed)? {
                fixed = false;
                break;
            }
        }
        if fixed {
            for t in &target {
                if !lift_covered(t, &self.branches, q, proceed)? {
                    fixed = false;
                    break;
                }
            }
        }
        let earliest_depth = self.level.checked_add(self.offset)?.max(1);
        let level = self.level.checked_add(1)?;
        let images = target.iter().map(|b| b.form.image.clone()).collect();
        let bounds = target.iter().map(|b| b.bound).collect();
        if !proceed() {
            return None;
        }
        self.level = level;
        self.branches = target;
        Some(CheckedCover {
            rows: n,
            cols: self.m,
            q,
            physical_bound: self.global_bound,
            range_exclusion: self.range_exclusion,
            earliest_depth,
            fixed_span: fixed,
            images,
            branch_bounds: Some(bounds),
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct WireBranch {
    pub physical_bound: u64,
    pub begin: u32,
    pub count: u32,
}
pub(crate) struct WireCoverV3 {
    pub modulus: u64,
    pub rows: u32,
    pub cols: u32,
    pub images: Vec<WireBranch>,
    pub constraints: Vec<WireConstraint>,
    pub terms: Vec<WireTerm>,
}
impl CheckedCover {
    // The native v3 ABI covers both uniform and label-specific receipts.
    pub(crate) fn wire_v3(&self, depth: u64, budget: usize) -> Option<WireCoverV3> {
        let images = self.at_depth(depth)?;
        let nk = images
            .iter()
            .try_fold(0usize, |s, im| s.checked_add(im.constraints.len()))?;
        let nt = images.iter().try_fold(0usize, |sum, im| {
            im.constraints
                .iter()
                .try_fold(sum, |s, (_, f)| s.checked_add(f.len()))
        })?;
        u32::try_from(images.len()).ok()?;
        u32::try_from(nk).ok()?;
        u32::try_from(nt).ok()?;
        let bytes = images
            .len()
            .checked_mul(std::mem::size_of::<WireBranch>())?
            .checked_add(nk.checked_mul(std::mem::size_of::<WireConstraint>())?)?
            .checked_add(nt.checked_mul(std::mem::size_of::<WireTerm>())?)?;
        if bytes.checked_mul(2)? > budget {
            return None;
        }
        let mut w = WireCoverV3 {
            modulus: self.q,
            rows: u32::try_from(self.rows).ok()?,
            cols: u32::try_from(self.cols).ok()?,
            images: vec![],
            constraints: vec![],
            terms: vec![],
        };
        w.images.try_reserve_exact(images.len()).ok()?;
        w.constraints.try_reserve_exact(nk).ok()?;
        w.terms.try_reserve_exact(nt).ok()?;
        for (i, im) in images.iter().enumerate() {
            let begin = w.constraints.len() as u32;
            let bound = self
                .branch_bounds
                .as_ref()
                .map_or(self.physical_bound, |b| b[i]);
            for (d, form) in &im.constraints {
                let tbegin = w.terms.len() as u32;
                for &(row, coefficient) in form {
                    w.terms.push(WireTerm {
                        row: u32::try_from(row).ok()?,
                        reserved: 0,
                        coefficient,
                    });
                }
                w.constraints.push(WireConstraint {
                    divisor: *d,
                    begin: tbegin,
                    count: form.len() as u32,
                });
            }
            w.images.push(WireBranch {
                physical_bound: bound,
                begin,
                count: im.constraints.len() as u32,
            });
        }
        Some(w)
    }
}

#[cfg(test)]
mod lift_tests {
    use super::*;
    fn member(c: &CheckedCover, x: &[i64], depth: u64) -> bool {
        c.at_depth(depth)
            .unwrap()
            .iter()
            .enumerate()
            .any(|(i, im)| {
                let bound = c.branch_bounds.as_ref().map_or(c.physical_bound, |b| b[i]);
                (bound == 0 || x.iter().all(|&v| v >= 0 && (v as u64) < bound))
                    && im.constraints.iter().all(|(d, terms)| {
                        (0..c.cols).all(|col| {
                            terms.iter().fold(0, |s, &(r, a)| {
                                plus_prod(s, residue(x[r * c.cols + col], *d), a, *d)
                            }) == 0
                        })
                    })
            })
    }
    fn physical(a: &[i64], x: &[i64], n: usize, m: usize, q: u32) -> Vec<i64> {
        (0..n)
            .flat_map(|i| {
                (0..m).map(move |j| {
                    let value = (0..n).fold(0i64, |s, k| {
                        s.wrapping_add(a[i * n + k].wrapping_mul(x[k * m + j]))
                    });
                    if q == 0 {
                        value
                    } else {
                        value.rem_euclid(i64::from(q))
                    }
                })
            })
            .collect()
    }
    #[test]
    fn coprime_shift_proves_all_dead_prefixes_and_range() {
        let n = 32;
        let a: Vec<i64> = (0..n)
            .flat_map(|i| (0..n).map(move |j| i64::from(i == j + 1)))
            .collect();
        let mut root = vec![0; n];
        root[0] = 1;
        let mut v = LiftVerifier::new(n, 1, &root, &[(2, &a), (3, &a)]).unwrap();
        assert!(v.common_fallback().is_none());
        for k in 0..n {
            let c = v.advance_with(usize::MAX, &|| true).unwrap();
            for j in 0..=k {
                let mut old = vec![0; n];
                old[j] = 1;
                assert!(!member(&c, &old, c.earliest_depth()));
            }
            if k + 1 < n {
                let mut next = vec![0; n];
                next[k + 1] = 1;
                assert!(member(&c, &next, c.earliest_depth()));
            }
            let w = c.wire_v3(c.earliest_depth(), usize::MAX).unwrap();
            assert_eq!(w.modulus, 6);
            assert!(w
                .images
                .iter()
                .all(|b| b.physical_bound == 2 || b.physical_bound == 3));
        }
        let mut v = LiftVerifier::new(1, 1, &[3], &[(3, &[1]), (4, &[2])]).unwrap();
        let c = v.advance_with(usize::MAX, &|| true).unwrap();
        assert!(!member(&c, &[3], 1));
        assert!(member(&c, &[2], 1));
        assert!(member(&c, &[1], 1));
        assert!(c.wire(1, usize::MAX).is_none());
        assert_eq!(std::mem::size_of::<WireBranch>(), 16);
    }
    #[test]
    fn lifted_physical_word_oracle_and_budget_abort() {
        let mut seed = 941u64;
        let mut random = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            seed
        };
        for (qa, qb) in [
            (2, 3),
            (3, 4),
            (4, 6),
            (5, 7),
            (0, 3),
            (0, 4),
            (6, 9),
            (0, 0),
            (2147483647, 2147483629),
        ] {
            for trial in 0..30 {
                let a: Vec<_> = (0..4)
                    .map(|_| {
                        if trial % 2 == 0 {
                            (random() % 9) as i64 - 4
                        } else {
                            random() as i64
                        }
                    })
                    .collect();
                let b: Vec<_> = (0..4)
                    .map(|_| {
                        if trial % 2 == 0 {
                            (random() % 9) as i64 - 4
                        } else {
                            random() as i64
                        }
                    })
                    .collect();
                let root = vec![i64::MAX, i64::MIN, 13, -2];
                let ops = [(qa, a.as_slice()), (qb, b.as_slice())];
                let mut v = LiftVerifier::new(2, 2, &root, &ops).unwrap();
                assert!(v.advance_with(0, &|| true).is_none());
                assert_eq!(v.level, 0);
                let mut states = vec![root];
                for step in 1..=5 {
                    states = states
                        .iter()
                        .flat_map(|x| ops.iter().map(|&(q, a)| physical(a, x, 2, 2, q)))
                        .collect();
                    let c = v.advance_with(usize::MAX, &|| true).unwrap();
                    let targets = if c.earliest_depth() >= step as u64 {
                        states
                            .iter()
                            .flat_map(|x| ops.iter().map(|&(q, a)| physical(a, x, 2, 2, q)))
                            .collect::<Vec<_>>()
                    } else {
                        states.clone()
                    };
                    let depth = c.earliest_depth().max(step as u64 - 1);
                    assert!(
                        targets.iter().all(|x| member(&c, x, depth)),
                        "{qa} {qb} {trial} {step}"
                    );
                }
            }
        }
    }
    #[test]
    fn tied_physical_rows_survive_coprime_reduction() {
        // A duplicates the physical output rows. Its modulo two
        // correction is shared, not independent. D annihilates that
        // equality modulo three even though the moduli are coprime.
        let mut v =
            LiftVerifier::new(2, 1, &[1, 0], &[(2, &[1, 0, 1, 0]), (3, &[1, -1, 1, -1])]).unwrap();
        let c = v.advance_with(usize::MAX, &|| true).unwrap();
        for a in 0..3 {
            for b in 0..3 {
                if a != b {
                    assert!(!member(&c, &[a, b], 1))
                }
            }
        }
        let c = v.advance_with(usize::MAX, &|| true).unwrap();
        // All physical rows remain equal, including signed coefficients.
        assert!(!member(&c, &[0, 1], 1));
    }
    #[test]
    fn fallback_common_reuses_certified_ring_without_raw_graph() {
        let a = [0, 0, 1, 0];
        let mut v = LiftVerifier::new(2, 1, &[1, 0], &[(6, &a), (9, &a)])
            .unwrap()
            .common_fallback()
            .unwrap();
        let c = v.advance_span().unwrap();
        assert_eq!(c.shape(), (2, 1, 3));
        assert!(member(&c, &[3, 8], 1));
        let a = [0, i64::MAX, 1, 0];
        let mut v = LiftVerifier::new(2, 1, &[1, 0], &[(6, &a), (10, &a)])
            .unwrap()
            .common_fallback()
            .unwrap();
        assert_eq!(v.advance_span().unwrap().shape(), (2, 1, 2));
    }
}
