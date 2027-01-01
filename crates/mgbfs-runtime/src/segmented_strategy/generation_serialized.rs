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

// Exact best serialized-wire matching at one prescribed compute peak and
// strict completion target. Donors with time >= target are compulsory;
// optional transfers cannot make a feasible solution to this target worse
// by being removed. The remaining ranks are available as helpers.
fn at_target(
    times: &[u128],
    target: u128,
    peak: u128,
    quote: &impl Fn(usize, usize) -> Option<Lease>,
) -> Option<Vec<Pair>> {
    if peak >= target {
        return None;
    }
    let donors: Vec<_> = (0..times.len()).filter(|&i| times[i] >= target).collect();
    let helpers: Vec<_> = (0..times.len())
        .filter(|&i| times[i] < target && times[i] < peak)
        .collect();
    if donors.is_empty() || donors.len() > helpers.len() {
        return None;
    }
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
    let assignment = min_assignment(&costs)?;
    let mut out = Vec::new();
    for (i, j) in assignment.into_iter().enumerate() {
        out.push((donors[i], helpers[j], offers[i][j]?.0));
    }
    let estimate = price(times, &out, quote)?.0;
    (estimate < target).then_some(out)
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
        let Some(pairs) = at_target(times, best, peak, &quote) else {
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

#[cfg(test)]
mod tests {
    use super::*;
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
