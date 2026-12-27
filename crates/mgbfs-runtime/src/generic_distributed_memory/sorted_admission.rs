//! Negotiate sorted history and the physical parent batch on one rank.
//!
//! A larger width need not be faster. This is a memory-admission decision
//! before timing, not a throughput estimate or a ceiling for later tuning.
//! Each rank uses its own live owner shape. The second negotiation fixes the
//! common width and reclaims all remaining capacity on each different GPU.

use mgbfs_core::Result;

/// Unmeasured startup only. The native origin pass visits world * queue
/// rows per shard, including padding. Among widths preserving the chosen
/// history and batch, use the fewest lanes exposing one nominal thread
/// wave, or as much of it as fits. Streams serialize shards modulo the
/// lane count. A measured/explicit plan can use any width up to shards,
/// including a larger width for overlapping carries or load imbalance.
pub(super) fn seed_lanes(
    shards: u32,
    origin_rows: u64,
    thread_slots: Option<u64>,
    lane_bytes: u64,
    spare_bytes: u64,
) -> Result<u32> {
    if shards == 0 || origin_rows == 0 || lane_bytes == 0 {
        return Err("SORTED_OWNER_GEOMETRY".into());
    }
    let extra = (spare_bytes / lane_bytes).min(u64::from(shards - 1));
    let wave = thread_slots.unwrap_or_default().div_ceil(origin_rows).max(1);
    Ok(wave.min(1 + extra) as u32)
}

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
    use super::{choose, seed_lanes};

    #[test]
    fn plan_preserves_non_power_of_two_lanes_up_to_the_shard_count() {
        use super::super::GenericDistributedMemoryPlan as Plan;
        let base = Plan::new(4, 2, 17, 1000, 20, 3, 100).unwrap();
        let plan = base.clone().with_sorted_admission(11, 100, 128 << 20).unwrap();
        assert_eq!(plan.owner_lanes, 11);
        plan.validate(3).unwrap();
        assert!(base.clone().with_sorted_admission(17, 100, 128 << 20).is_ok());
        assert!(base.with_sorted_admission(18, 100, 128 << 20).is_err());
    }

    #[test]
    fn one_wave_preserves_history_and_spends_only_spare_lane_bytes() {
        // No device name, power-of-two stream count, or global lane cap.
        let n = |slots, spare| seed_lanes(17, 100, slots, 16, spare).unwrap();
        assert_eq!(n(Some(1001), 160), 11);
        assert_eq!(n(Some(1001), 159), 10);
        assert_eq!(n(Some(1001), 0), 1);
        assert_eq!(n(None, u64::MAX), 1);
        assert_eq!(n(Some(u64::MAX), u64::MAX), 17);
    }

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
