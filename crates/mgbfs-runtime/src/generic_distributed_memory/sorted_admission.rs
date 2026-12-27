//! Negotiate sorted history and the physical parent batch on one rank.
//!
//! A larger width need not be faster. This is a memory-admission decision
//! before timing, not a throughput estimate or a ceiling for later tuning.
//! Each rank uses its own live owner shape. The second negotiation fixes the
//! common width and reclaims all remaining capacity on each different GPU.

use mgbfs_core::Result;

/// Largest admitted integer on a feasible prefix. Repeated values and
/// discontinuous upward steps are allowed. A hardware-informed first
/// query only orders the search; neither side is excluded without a test.
fn last(
    mut low: u32,
    mut high: u32,
    mut first: Option<u32>,
    mut fits: impl FnMut(u32) -> Result<bool>,
) -> Result<u32> {
    while low < high {
        let mid = first
            .take()
            .filter(|&n| low < n && n <= high)
            .unwrap_or_else(|| low + (high - low).div_ceil(2));
        if fits(mid)? {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    Ok(low)
}

/// With no performance evidence, maximize the worst relative coverage
/// over nonnegative prices of history rows and parent rows. Its value is
/// min(C/C*, B/B*): each pure price realizes one ratio and any mixture
/// covers at least their minimum. This objective is conditional on the
/// local admission frontier, not on the reachability of a state bound.
pub(super) fn choose(
    ceiling: u32,
    full_bound: bool,
    requested_batch: Option<u32>,
    parallel_parents: Option<u32>,
    mut fits: impl FnMut(u32, u32) -> Result<bool>,
) -> Result<(u32, u32)> {
    if ceiling == 0 {
        return Err("SORTED_EMPTY_BOUND".into());
    }
    if requested_batch == Some(0) {
        return Err("SORTED_BATCH_TARGET".into());
    }
    if !fits(1, 1)? {
        return Err("SORTED_ADMISSION_NO_CAPACITY".into());
    }
    if let Some(batch) = requested_batch {
        if batch > ceiling || !fits(batch, batch)? {
            return Err("REQUESTED_BATCH_EXCEEDS_SORTED_ADMISSION".into());
        }
        return Ok((last(batch, ceiling, None, |c| fits(c, batch))?, batch));
    }
    if full_bound && fits(ceiling, 1)? {
        // Preserve a requested capacity or a complete proven bound whenever
        // possible. Substituting batch = capacity could reject a feasible job.
        let width = last(1, ceiling, parallel_parents, |b| fits(ceiling, b))?;
        return Ok((ceiling, width));
    }

    let rows = last(1, ceiling, None, |c| fits(c, 1))?;
    let width = last(1, rows, parallel_parents, |b| fits(b, b))?;
    // Along the frontier, C(B) is nonincreasing and B/B* increasing.
    // Find the last b with C(b)/C* >= b/B*. The adjacent integer can
    // be better at a quantized step. Test strict superiority by integer
    // cross multiplication; all products of u32 extents fit in u64.
    let scaled = |b| u64::from(rows) * u64::from(b);
    let divisor = u64::from(width);
    let mut batch = last(1, width, None, |b| {
        fits(scaled(b).div_ceil(divisor) as u32, b)
    })?;
    if batch < width && fits((scaled(batch) / divisor) as u32 + 1, batch + 1)? {
        batch += 1;
    }
    // First break ties by history capacity, then by batch at that capacity.
    let capacity = last(batch, rows, None, |c| fits(c, batch))?;
    let batch = last(batch, capacity.min(width), None, |b| fits(capacity, b))?;
    Ok((capacity, batch))
}

#[cfg(test)]
mod tests {
    use super::choose;

    #[test]
    fn frontier_matches_all_discrete_pairs_with_rounded_queues_and_history_pools() {
        // Exhaust feasible staircases, including plateaus and abrupt jumps.
        // A hardware pivot cannot change the objective or cut off larger batches.
        for budget in 2..=72 {
            let fits = |c: u32, b: u32| c.next_power_of_two() + 3 * b.div_ceil(2) <= budget;
            let feasible: Vec<_> = (1..=budget)
                .flat_map(|c| (1..=c).map(move |b| (c, b)))
                .filter(|&(c, b)| fits(c, b))
                .collect();
            if feasible.is_empty() {
                assert!(choose(budget, false, None, None, |c, b| Ok(fits(c, b))).is_err());
                continue;
            }
            let c_max = feasible.iter().map(|&(c, _)| c).max().unwrap();
            let b_max = feasible.iter().map(|&(_, b)| b).max().unwrap();
            let best = feasible
                .into_iter()
                .max_by_key(|&(c, b)| ((b * c_max).min(c * b_max), c, b))
                .unwrap();
            let plan = choose(budget, false, None, Some(2), |c, b| Ok(fits(c, b))).unwrap();
            assert_eq!(plan, best);
        }
    }

    #[test]
    fn preserve_the_full_bound_then_reprice_the_common_width() {
        let plan = |upper: u32, budget: u32, batch| {
            choose(upper, true, batch, Some(1024), |c, b| {
                Ok(c + 2 * b <= budget)
            })
        };
        // The full capacity fits with a batch far larger than the old edge cap.
        let full = 1 << 24;
        assert_eq!(plan(full, 2 * full, None).unwrap(), (full, full / 2));
        assert_eq!(plan(full, full + 2, None).unwrap(), (full, 1));
        let local = [90, 192].map(|budget| plan(256, budget, None).unwrap());
        let common = local[0].1.min(local[1].1);
        let larger = plan(256, 192, Some(common)).unwrap();
        assert_eq!(larger, (192 - common * 2, common));
        assert!(larger.0 > local[1].0);
        assert!(plan(256, 90, Some(31)).is_err());
    }
}
