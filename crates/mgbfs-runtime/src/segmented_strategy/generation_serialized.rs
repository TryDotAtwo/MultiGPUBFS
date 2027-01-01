//! Joint parent-transfer sizing under the existing serialized-wire forecast.
//!
//! Each rank may participate in at most one directed lease. The solver
//! changes only the row partition and helper choice, not graph ownership.
//! Times are conditional on the already acquired boundary/link observations.

pub(crate) type Pair = (usize, usize, u32);

#[derive(Clone, Copy, Debug)]
pub(crate) struct Lease {
    pub(crate) donor_rows: u64,
    pub(crate) donor_rate: u64,
    pub(crate) helper_time: u128,
    pub(crate) helper_rate: u64,
    pub(crate) startup: u64,
    pub(crate) wire_row: u64,
    pub(crate) cap: u32,
}

impl Lease {
    fn donor_time(self) -> u128 {
        u128::from(self.donor_rows) * u128::from(self.donor_rate)
    }

    fn point(self, x: u32) -> Option<(u128, u128)> {
        if x == 0 || x > self.cap || u64::from(x) >= self.donor_rows {
            return None;
        }
        let x = u128::from(x);
        let donor = self
            .donor_time()
            .checked_sub(x * u128::from(self.donor_rate))?;
        let helper = self
            .helper_time
            .checked_add(x * u128::from(self.helper_rate))?;
        let wire = u128::from(self.startup).checked_add(x * u128::from(self.wire_row))?;
        Some((donor.max(helper), wire))
    }

    fn valid(self) -> bool {
        self.cap != 0
            && self.donor_rate > self.wire_row
            && self.helper_rate != 0
            && (self.cap as u64) < self.donor_rows
            && self.donor_time() > self.helper_time
    }

    // At a fixed compute peak, every feasible transfer needs at least this
    // many rows. Larger transfers cannot reduce wire or helper work.
    fn at_peak(self, peak: u128) -> Option<(u32, u128)> {
        if !self.valid() {
            return None;
        }
        let x = self
            .donor_time()
            .saturating_sub(peak)
            .div_ceil(u128::from(self.donor_rate))
            .max(1);
        let x = u32::try_from(x).ok()?;
        let (actual, wire) = self.point(x)?;
        (actual <= peak).then_some((x, wire))
    }

    fn minimum_peak(self) -> Option<u128> {
        if !self.valid() {
            return None;
        }
        let t = self.donor_time().checked_sub(self.helper_time)?
            / (u128::from(self.donor_rate) + u128::from(self.helper_rate));
        let x = t.max(1).min(u128::from(self.cap)) as u32;
        [x, x.saturating_add(1).min(self.cap)]
            .into_iter()
            .filter_map(|x| self.point(x).map(|(p, _)| p))
            .min()
    }
}

fn price(
    times: &[u128],
    pairs: &[Pair],
    quote: &impl Fn(usize, usize) -> Option<Lease>,
) -> Option<(u128, u128, u128)> {
    let mut busy = vec![false; times.len()];
    let mut peak = 0u128;
    let mut wire = 0u128;
    for &(i, j, x) in pairs {
        if i == j || *busy.get(i)? || *busy.get(j)? {
            return None;
        }
        busy[i] = true;
        busy[j] = true;
        let (p, w) = quote(i, j)?.point(x)?;
        peak = peak.max(p);
        wire = wire.checked_add(w)?;
    }
    let untouched = times
        .iter()
        .zip(busy)
        .filter(|(_, used)| !used)
        .map(|(&t, _)| t)
        .max()
        .unwrap_or(0);
    Some((untouched.max(peak.checked_add(wire)?), peak, wire))
}

// Rectangular minimum-cost assignment with forbidden edges. Potentials and
// reduced costs use checked signed arithmetic; an unrepresentable quote
// declines the optional refinement, not the incumbent native plan.
fn min_assignment(cost: &[Vec<Option<u128>>]) -> Option<Vec<usize>> {
    let n = cost.len();
    if n == 0 {
        return Some(Vec::new());
    }
    let m = cost[0].len();
    if n > m || cost.iter().any(|row| row.len() != m) {
        return None;
    }
    let mut u = vec![0i128; n + 1];
    let mut v = vec![0i128; m + 1];
    let mut p = vec![0usize; m + 1];
    let mut way = vec![0usize; m + 1];
    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0;
        let mut minv = vec![None::<i128>; m + 1];
        let mut used = vec![false; m + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut next = None;
            for j in 1..=m {
                if used[j] {
                    continue;
                }
                if let Some(c) = cost[i0 - 1][j - 1] {
                    let cur = i128::try_from(c)
                        .ok()?
                        .checked_sub(u[i0])?
                        .checked_sub(v[j])?;
                    if minv[j].map_or(true, |old| cur < old) {
                        minv[j] = Some(cur);
                        way[j] = j0;
                    }
                }
                if let Some(value) = minv[j] {
                    if next.map_or(true, |old: (i128, usize)| (value, j) < old) {
                        next = Some((value, j));
                    }
                }
            }
            let (delta, j1) = next?;
            for j in 0..=m {
                if used[j] {
                    u[p[j]] = u[p[j]].checked_add(delta)?;
                    v[j] = v[j].checked_sub(delta)?;
                } else if let Some(x) = minv[j] {
                    minv[j] = Some(x.checked_sub(delta)?);
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    let mut out = vec![usize::MAX; n];
    for j in 1..=m {
        if p[j] != 0 {
            out[p[j] - 1] = j - 1;
        }
    }
    out.iter().all(|&j| j < m).then_some(out)
}

/// Measured calls, not an invented timing prior. Only the actually
/// observed rectangular shape and the slowest call are reusable.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MatchingEvidence {
    pub(crate) calls: u64,
    pub(crate) max_ns: u64,
    pub(crate) donors: u32,
    pub(crate) helpers: u32,
}
impl MatchingEvidence {
    fn observe(&mut self, d: usize, h: usize, elapsed: u64) {
        self.calls = self.calls.saturating_add(1);
        self.max_ns = self.max_ns.max(elapsed);
        let shape = (d as u32, h as u32);
        let work = |(a, b): (u32, u32)| (u128::from(a) * u128::from(a) * u128::from(b), a, b);
        if work(shape) > work((self.donors, self.helpers)) {
            (self.donors, self.helpers) = shape;
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub(crate) struct SearchPrice {
    pub(crate) ns_per_call: u64,
    pub(crate) donors: u32,
    pub(crate) helpers: u32,
    pub(crate) net_gain_ns: u64,
    pub(crate) calls: u32,
}
impl SearchPrice {
    pub(crate) fn budget(self, possible_gain: u128) -> u64 {
        let credit = u128::from(self.net_gain_ns).min(possible_gain);
        if self.ns_per_call == 0 {
            return 0;
        }
        // Strictly less than the previous observed positive net model
        // gain, bounded also by that committed layer's actual call count.
        ((credit.saturating_sub(1) / u128::from(self.ns_per_call)).min(u128::from(self.calls)))
            as u64
    }
}
impl MatchingEvidence {
    pub(crate) fn feedback(self, net: u64) -> [u64; 3] {
        [
            self.max_ns,
            (u64::from(self.donors) << 48)
                | (u64::from(self.helpers) << 32)
                | self.calls.min(u64::from(u32::MAX)),
            net,
        ]
    }
}
pub(crate) fn common_price(rows: &[[u64; 3]]) -> Option<SearchPrice> {
    let shape = rows.first()?[1];
    if rows.iter().any(|r| r[1] != shape || r[0] == 0 || r[2] == 0) {
        return None;
    }
    let donors = (shape >> 48) as u32;
    let helpers = ((shape >> 32) & 0xffff) as u32;
    let calls = shape as u32;
    if donors == 0 || helpers == 0 || calls == 0 {
        return None;
    }
    Some(SearchPrice {
        ns_per_call: rows.iter().map(|r| r[0]).max()?,
        donors,
        helpers,
        calls,
        net_gain_ns: rows.iter().map(|r| r[2]).min()?,
    })
}
#[derive(Clone, Copy, Debug)]
struct CallBudget {
    remaining: u64,
    donors: u32,
    helpers: u32,
}
enum Match {
    Feasible(Vec<Pair>, u128),
    Impossible,
    Unverified,
}

// Exact minimum wire at a prescribed compute peak and strict completion
// target. No forbidden or unpriced edge is manufactured.
fn matching_at_peak(
    times: &[u128],
    target: u128,
    peak: u128,
    quote: &impl Fn(usize, usize) -> Option<Lease>,
    stats: &mut MatchingEvidence,
    budget: Option<&mut CallBudget>,
) -> Match {
    if peak >= target {
        return Match::Impossible;
    }
    let donors: Vec<_> = (0..times.len()).filter(|&i| times[i] >= target).collect();
    let helpers: Vec<_> = (0..times.len())
        .filter(|&i| times[i] < target && times[i] < peak)
        .collect();
    if donors.is_empty() || donors.len() > helpers.len() {
        return Match::Impossible;
    }
    if let Some(b) = budget {
        if b.remaining == 0
            || donors.len() > b.donors as usize
            || helpers.len() > b.helpers as usize
        {
            return Match::Unverified;
        }
        b.remaining -= 1;
    }
    let started = std::time::Instant::now();
    let offers: Vec<Vec<_>> = donors
        .iter()
        .map(|&i| {
            helpers
                .iter()
                .map(|&j| quote(i, j).and_then(|e| e.at_peak(peak)))
                .collect()
        })
        .collect();
    let costs: Vec<Vec<_>> = offers
        .iter()
        .map(|row| row.iter().map(|o| o.map(|(_, w)| w)).collect())
        .collect();
    // On the native domain n<=128 and wire<=u64::MAX*(u32::MAX+1).
    // Also guard non-native callers: bound every potential/reduced-cost
    // operation by a conservative quadratic multiple of maximum edge cost.
    let max = costs.iter().flatten().filter_map(|x| *x).max().unwrap_or(0);
    let dim = (donors.len() + helpers.len() + 1) as u128;
    if max
        .checked_mul(dim)
        .and_then(|v| v.checked_mul(dim))
        .map_or(true, |v| v > i128::MAX as u128)
    {
        return Match::Unverified;
    }
    let assignment = min_assignment(&costs);
    let ns = started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
    stats.observe(donors.len(), helpers.len(), ns);
    let Some(assignment) = assignment else {
        return Match::Impossible;
    };
    let mut out = Vec::new();
    let mut total = 0u128;
    for (i, j) in assignment.into_iter().enumerate() {
        let Some((rows, wire)) = offers[i][j] else {
            return Match::Unverified;
        };
        let Some(next) = total.checked_add(wire) else {
            return Match::Unverified;
        };
        total = next;
        out.push((donors[i], helpers[j], rows));
    }
    Match::Feasible(out, total)
}

fn at_target(
    times: &[u128],
    target: u128,
    peak: u128,
    quote: &impl Fn(usize, usize) -> Option<Lease>,
    stats: &mut MatchingEvidence,
) -> Option<Vec<Pair>> {
    match matching_at_peak(times, target, peak, quote, stats, None) {
        Match::Feasible(pairs, _) if price(times, &pairs, quote)?.0 < target => Some(pairs),
        _ => None,
    }
}
// Fixed-assignment candidates: the continuous relaxation is convex piecewise
// linear, with breakpoints where a donor reaches its compulsory one row.
// The integer feasible minimum compute peak is another endpoint. Rounding
// row counts up adds <= sum(wire_row) to the relaxed objective. Evaluate
// these actual INTEGER plans, always retaining the old exact forecast.
fn fixed_peaks(seed: &[Pair], quote: &impl Fn(usize, usize) -> Option<Lease>) -> Option<Vec<u128>> {
    let mut minimum = 0;
    let mut current = 0;
    let mut levels = Vec::new();
    for &(i, j, x) in seed {
        let e = quote(i, j)?;
        minimum = minimum.max(e.minimum_peak()?);
        current = current.max(e.point(x)?.0);
        levels.push(e.donor_time().checked_sub(u128::from(e.donor_rate))?);
    }
    levels.push(minimum);
    levels.push(current);
    levels.retain(|&p| p >= minimum);
    levels.sort_unstable();
    levels.dedup();
    Some(levels)
}

/// Improve an existing legal plan without increasing its predicted cost.
/// Fixed-assignment sizing is followed by a min-wire reassignment at the
/// best discovered compute peak. This is not an unrestricted global optimum.
pub(crate) fn refine(
    times: &[u128],
    incumbent: u128,
    seeds: &[Vec<Pair>],
    quote: impl Fn(usize, usize) -> Option<Lease>,
) -> Option<(u128, Vec<Pair>)> {
    refine_measured(
        times,
        incumbent,
        seeds,
        quote,
        &mut MatchingEvidence::default(),
    )
}

pub(crate) fn refine_measured(
    times: &[u128],
    incumbent: u128,
    seeds: &[Vec<Pair>],
    quote: impl Fn(usize, usize) -> Option<Lease>,
    stats: &mut MatchingEvidence,
) -> Option<(u128, Vec<Pair>)> {
    if times.len() < 3 || incumbent == 0 {
        return None;
    }
    let mut best = incumbent;
    let mut winner = None;
    let mut candidate_peak = None::<(u128, u128)>;
    for seed in seeds.iter().filter(|s| !s.is_empty()) {
        let Some(levels) = fixed_peaks(seed, &quote) else {
            continue;
        };
        for peak in levels {
            let Some(mut pairs) = seed
                .iter()
                .map(|&(i, j, _)| quote(i, j)?.at_peak(peak).map(|(x, _)| (i, j, x)))
                .collect::<Option<Vec<_>>>()
            else {
                continue;
            };
            let Some((mut time, _, _)) = price(times, &pairs, &quote) else {
                continue;
            };
            // A donor already no slower than the current makespan can be
            // left untouched. Removing it cannot increase this forecast;
            // other ranks retain their exact disjoint leases.
            while let Some(at) = pairs.iter().position(|&(i, _, _)| times[i] <= time) {
                pairs.remove(at);
                let Some((new, _, _)) = price(times, &pairs, &quote) else {
                    break;
                };
                time = new;
            }
            if candidate_peak.map_or(true, |old| (time, peak) < old) {
                candidate_peak = Some((time, peak));
            }
            if time < best {
                best = time;
                winner = Some(pairs);
            }
        }
    }
    // With no seed, the largest individual necessary compute floor is a
    // useful exact candidate. Missing quotes are not filled with guesses.
    let peak = if let Some((_, p)) = candidate_peak {
        p
    } else {
        let mut floor = 0;
        for i in 0..times.len() {
            if times[i] < incumbent {
                continue;
            }
            let p = (0..times.len())
                .filter(|&j| times[j] < incumbent)
                .filter_map(|j| quote(i, j)?.minimum_peak())
                .min();
            let Some(p) = p else {
                return winner.map(|w| (best, w));
            };
            floor = floor.max(p);
        }
        floor
    };
    let mut previous_donors = 0;
    loop {
        let donors = times.iter().filter(|&&t| t >= best).count();
        if donors == 0 || donors == previous_donors || donors > times.len() - donors {
            break;
        }
        previous_donors = donors;
        let Some(pairs) = at_target(times, best, peak, &quote, stats) else {
            break;
        };
        let Some((time, _, _)) = price(times, &pairs, &quote) else {
            break;
        };
        if time >= best {
            break;
        }
        best = time;
        winner = Some(pairs);
    }
    winner.map(|w| (best, w))
}

/// Result of a bounded exact search. A certified optimum is relative to
/// the disjoint-lease model and available directed quotes, not hardware.
#[derive(Debug)]
pub(crate) struct ExactSearch {
    pub(crate) estimate: u128,
    pub(crate) pairs: Vec<Pair>,
    pub(crate) optimal: bool,
    pub(crate) calls: u64,
    pub(crate) work_units: u64,
}
enum Target {
    Improvement(u128, Vec<Pair>),
    Impossible,
    Unverified,
}

// At the upper endpoint U every edge feasible anywhere in [L,U] is
// feasible, with no larger wire than at a smaller peak. Thus the minimum
// wire W(U) lower bounds every plan in the interval. L+W(U)>=H excludes
// the entire interval. No matching at U excludes the interval as well.
fn search_target(
    times: &[u128],
    target: u128,
    quote: &impl Fn(usize, usize) -> Option<Lease>,
    stats: &mut MatchingEvidence,
    budget: &mut CallBudget,
) -> Target {
    if target == 0 {
        return Target::Impossible;
    }
    let required: Vec<_> = (0..times.len()).filter(|&i| times[i] >= target).collect();
    if required.is_empty() || required.len() > times.len() - required.len() {
        return Target::Impossible;
    }
    // Even constructing the quote matrix must lie inside the observed
    // comparable rectangle. An unpriced larger scan is unverified.
    if required.len() > budget.donors as usize
        || times.len() - required.len() > budget.helpers as usize
    {
        return Target::Unverified;
    }
    if budget.remaining == 0 {
        return Target::Unverified;
    }
    // One full rectangular quote scan is charged as a matching-call
    // equivalent. It is no larger than constructing and solving that
    // same priced rectangle, and is not silently free.
    budget.remaining -= 1;
    let mut lower = 0u128;
    // Bound away all peaks below the largest individual minimum.
    for i in required {
        let p = (0..times.len())
            .filter(|&j| times[j] < target)
            .filter_map(|j| quote(i, j)?.minimum_peak())
            .min();
        let Some(p) = p else {
            return Target::Impossible;
        };
        lower = lower.max(p);
    }
    if lower >= target {
        return Target::Impossible;
    }
    let mut intervals = vec![(lower, target - 1)];
    while let Some((l, u)) = intervals.pop() {
        // Each nontrivial interval needs one paid assignment. Geometry and
        // available-call budget are checked before any matrix is built.
        match matching_at_peak(times, target, u, quote, stats, Some(budget)) {
            Match::Impossible => continue,
            Match::Unverified => return Target::Unverified,
            Match::Feasible(pairs, w) => {
                let Some((actual, realized_peak, actual_wire)) = price(times, &pairs, quote) else {
                    return Target::Unverified;
                };
                if actual_wire != w || realized_peak > u {
                    return Target::Unverified;
                }
                if actual < target {
                    return Target::Improvement(actual, pairs);
                }
                if l.checked_add(w).map_or(true, |v| v >= target) {
                    continue;
                }
                // This same minimum-wire matching remains feasible at every
                // peak >= its realized compute peak. Monotonicity proves
                // W(P)=W(U) over that whole interval. Since its exact price
                // did not improve, discharge that plateau without another
                // assignment. Only the interval below it can still win.
                if realized_peak <= l {
                    continue;
                }
                let upper = realized_peak - 1;
                if upper < l {
                    continue;
                }
                if upper == l {
                    intervals.push((l, l));
                    continue;
                }
                let mid = l + (upper - l) / 2;
                intervals.push((mid + 1, upper));
                intervals.push((l, mid));
            }
        }
    }
    Target::Impossible
}

pub(crate) fn exact_bounded(
    times: &[u128],
    incumbent: u128,
    pairs: Vec<Pair>,
    quote: impl Fn(usize, usize) -> Option<Lease>,
    calls: u64,
    donors: u32,
    helpers: u32,
    stats: &mut MatchingEvidence,
) -> ExactSearch {
    let mut result = ExactSearch {
        estimate: incumbent,
        pairs,
        optimal: false,
        calls: 0,
        work_units: 0,
    };
    let calls_before = stats.calls;
    let mut budget = CallBudget {
        remaining: calls,
        donors,
        helpers,
    };
    loop {
        match search_target(times, result.estimate, &quote, stats, &mut budget) {
            Target::Improvement(estimate, pairs) => {
                result.estimate = estimate;
                result.pairs = pairs;
            }
            Target::Impossible => {
                result.optimal = true;
                break;
            }
            Target::Unverified => break,
        }
    }
    result.work_units = calls - budget.remaining;
    result.calls = stats.calls - calls_before;
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn common_feedback_uses_slowest_price_smallest_net_and_actual_call_budget() {
        let e = MatchingEvidence {
            calls: 4,
            max_ns: 12,
            donors: 2,
            helpers: 3,
        };
        let mut f = e.feedback(100);
        f[0] = 20;
        f[2] = 90;
        let price = common_price(&[e.feedback(100), f]).unwrap();
        assert_eq!(price.ns_per_call, 20);
        assert_eq!(price.budget(1000), 4);
        assert_eq!(price.budget(40), 1);
        assert_eq!(price.budget(20), 0);
        assert!(common_price(&[e.feedback(100), [20, f[1] + 1, 90]]).is_none());
        assert!(common_price(&[e.feedback(100), [20, f[1], 0]]).is_none());
    }

    #[test]
    fn exact_intervals_match_independent_disjoint_enumeration() {
        // Deterministic test instances vary rates, capacities and missing
        // directed links. The optimizer sees only the physical quote.
        let mut seed = 7u64;
        let mut rng = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            seed >> 32
        };
        for n in [3usize, 4, 5] {
            for _ in 0..150 {
                let counts: Vec<_> = (0..n).map(|_| 2 + rng() % 7).collect();
                let rates: Vec<_> = (0..n).map(|_| 1 + rng() % 5).collect();
                let times: Vec<_> = (0..n).map(|i| u128::from(counts[i] * rates[i])).collect();
                let mut quotes = vec![vec![None; n]; n];
                for i in 0..n {
                    for j in 0..n {
                        if times[i] > times[j] && rng() % 4 != 0 {
                            quotes[i][j] = Some(Lease {
                                donor_rows: counts[i],
                                donor_rate: rates[i],
                                helper_time: times[j],
                                helper_rate: rates[j],
                                startup: rng() % 5,
                                wire_row: rng() % rates[i],
                                cap: (1 + rng() % (counts[i] - 1)) as u32,
                            });
                        }
                    }
                }
                let quote = |i: usize, j: usize| quotes[i][j];
                fn brute(
                    times: &[u128],
                    quote: &impl Fn(usize, usize) -> Option<Lease>,
                    used: &mut [bool],
                    pairs: &mut Vec<Pair>,
                    best: &mut u128,
                ) {
                    *best = (*best).min(price(times, pairs, quote).unwrap().0);
                    let Some(i) = used.iter().position(|x| !*x) else {
                        return;
                    };
                    used[i] = true;
                    brute(times, quote, used, pairs, best);
                    for j in 0..times.len() {
                        if used[j] {
                            continue;
                        }
                        for (a, b) in [(i, j), (j, i)] {
                            if let Some(e) = quote(a, b) {
                                if !e.valid() {
                                    continue;
                                }
                                used[j] = true;
                                for x in 1..=e.cap {
                                    pairs.push((a, b, x));
                                    brute(times, quote, used, pairs, best);
                                    pairs.pop();
                                }
                                used[j] = false;
                            }
                        }
                    }
                    used[i] = false;
                }
                let baseline = *times.iter().max().unwrap();
                let mut best = baseline;
                brute(
                    &times,
                    &quote,
                    &mut vec![false; n],
                    &mut Vec::new(),
                    &mut best,
                );
                let mut stats = MatchingEvidence::default();
                let actual = exact_bounded(
                    &times,
                    baseline,
                    vec![],
                    quote,
                    u64::MAX,
                    n as u32,
                    n as u32,
                    &mut stats,
                );
                assert!(actual.optimal);
                assert_eq!(actual.estimate, best);
                let limited = exact_bounded(
                    &times,
                    baseline,
                    vec![],
                    quote,
                    1,
                    n as u32,
                    n as u32,
                    &mut stats,
                );
                assert!(
                    limited.work_units <= 1
                        && limited.calls <= limited.work_units
                        && limited.estimate >= best
                        && limited.estimate <= baseline
                );
                if limited.optimal {
                    assert_eq!(limited.estimate, best);
                }
            }
        }
    }

    #[test]
    fn global_sizes_reduce_serialized_wire() {
        let times = [1000, 900, 0, 0];
        let quote = |i, j| match (i, j) {
            (0, 2) => Some(Lease {
                donor_rows: 100,
                donor_rate: 10,
                helper_time: 0,
                helper_rate: 10,
                startup: 0,
                wire_row: 1,
                cap: 99,
            }),
            (1, 3) => Some(Lease {
                donor_rows: 90,
                donor_rate: 10,
                helper_time: 0,
                helper_rate: 1,
                startup: 0,
                wire_row: 5,
                cap: 89,
            }),
            _ => None,
        };
        let seed = vec![(0, 2, 50), (1, 3, 81)];
        assert_eq!(price(&times, &seed, &quote).unwrap().0, 955);
        let (time, pairs) = refine(&times, 900, &[seed], quote).unwrap();
        assert_eq!(time, 750);
        assert_eq!(pairs, vec![(0, 2, 50), (1, 3, 40)]);
    }
    #[test]
    fn matching_minimizes_total_wire_with_missing_edges() {
        let a = vec![vec![Some(1), Some(2), None], vec![Some(1), Some(100), None]];
        assert_eq!(min_assignment(&a), Some(vec![1, 0]));
        assert_eq!(
            min_assignment(&[vec![None, Some(1)], vec![None, Some(2)]]),
            None
        );
    }
    #[test]
    fn assignment_matches_exhaustive_small_rectangular_problems() {
        // All 3x3 matrices over {forbidden,0,1}; independent permutation oracle.
        for mask in 0..3u32.pow(9) {
            let mut x = mask;
            let mut matrix = vec![vec![None; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    matrix[i][j] = match x % 3 {
                        0 => None,
                        1 => Some(0u128),
                        _ => Some(1u128),
                    };
                    x /= 3;
                }
            }
            let mut expected = None;
            for a in 0..3 {
                for b in 0..3 {
                    for c in 0..3 {
                        if a == b || a == c || b == c {
                            continue;
                        }
                        if let (Some(i), Some(j), Some(k)) =
                            (matrix[0][a], matrix[1][b], matrix[2][c])
                        {
                            let cost = i + j + k;
                            expected = Some(expected.map_or(cost, |old: u128| old.min(cost)));
                        }
                    }
                }
            }
            let actual = min_assignment(&matrix).map(|p| {
                assert_ne!(p[0], p[1]);
                assert_ne!(p[0], p[2]);
                assert_ne!(p[1], p[2]);
                (0..3).map(|i| matrix[i][p[i]].unwrap()).sum::<u128>()
            });
            assert_eq!(actual, expected);
        }
    }
    #[test]
    fn fixed_peak_matches_exhaustive_integer_leases() {
        for a in 1..=5u64 {
            for b in 1..=5u64 {
                for w in 0..a {
                    for s in 0..=3u64 {
                        for d in 2..=8u64 {
                            for h in 0..d * a {
                                let e = Lease {
                                    donor_rows: d,
                                    donor_rate: a,
                                    helper_time: h as u128,
                                    helper_rate: b,
                                    startup: s,
                                    wire_row: w,
                                    cap: (d - 1) as u32,
                                };
                                for peak in 0..=(d * a) as u128 {
                                    let direct = (1..=e.cap)
                                        .filter_map(|x| {
                                            let (p, w) = e.point(x)?;
                                            (p <= peak).then_some((x, w))
                                        })
                                        .min_by_key(|&(x, w)| (w, x));
                                    assert_eq!(e.at_peak(peak), direct);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
