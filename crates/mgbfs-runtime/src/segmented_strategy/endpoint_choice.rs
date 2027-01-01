//! Per-range CTA supply and the price of a paired width experiment.

// Two distinct observations are the minimum support for an empirical
// spread. Compare each ordering once to avoid choosing by issue order.
pub(crate) const CROSS: [bool; 4] = [false, true, true, false];
pub(crate) const SUPPORT: usize = 2;

// Readiness and GPU controls use distinct tiles. Each tile advances the
// BFS once. Even with zero lag and free instrumentation a crossover needs
// a subsequent unreserved full tile to deploy the measured width.
pub(crate) const WIDTH_OBSERVATIONS: u64 = (SUPPORT + SUPPORT + CROSS.len()) as u64;

pub(crate) fn can_deploy_width(full: u64) -> bool {
    full > WIDTH_OBSERVATIONS
}

// Exchangeable empirical timing sensitivity, applied separately to host
// readiness and GPU time. Bootstrap the two observed endpoints. Each has
// one observation, hence the slow fraction is Beta(1,1). In two new tiles
// each arm sees 0,1,2 slow events with probability 1/3 each. Both orders
// strictly favor B only in (2,0), with posterior mean gap span/2. Thus
// the value of this decision per deployable tile is span / (3*3*2).
// Two B tiles risk positive paired loss span/4 apiece. Charge instrumentation
// and foregone speculation separately. No assumed clock noise or speedup.
pub(crate) fn offer(pair: [u64; SUPPORT], deploy: u64, charge: u64) -> (f64, f64) {
    let gap = pair[0].abs_diff(pair[1]) as f64;
    let outcomes = (SUPPORT + 1) as f64;
    let gain = deploy as f64 * gap / (outcomes * outcomes * SUPPORT as f64);
    let cost = charge as f64 + gap / SUPPORT as f64;
    (gain, cost)
}

pub(crate) fn delivery_offer(
    pair: [u64; SUPPORT],
    downside: u64,
    deploy: u64,
    charge: u64,
    review: u64,
) -> (f64, f64) {
    let (gain, base) = offer(pair, deploy, charge);
    // Each B trial has a one-in-four adverse mixed outcome under
    // this empirical model. Replace the symmetric gap by the measured
    // downside when the two metrics or row counts differ.
    let extra = downside.saturating_sub(pair[0].abs_diff(pair[1])) as f64 / SUPPORT as f64;
    // In the same two-endpoint sensitivity model, only the strict
    // win in both orders deploys the new monitoring work.
    let outcomes = (SUPPORT + 1) as f64;
    (
        gain,
        base + extra + deploy as f64 * review as f64 / (outcomes * outcomes),
    )
}

pub(crate) fn profile_worthwhile(query: (f64, f64), direct: Option<(f64, f64)>) -> bool {
    let alternative = direct.map_or(0.0, |(gain, charge)| (gain - charge).max(0.0));
    query.0 - query.1 > alternative
}

pub(crate) fn passes(pair: [u64; SUPPORT], deploy: u64, charge: u64) -> bool {
    // Cold sensitivity bound, not a probability of a faster width.
    // Even eliminating the incumbent's entire measured tile time
    // must pay for instrumentation at both observed operating points.
    // The span of one program says nothing about another program.
    u128::from(pair[0].min(pair[1])) * u128::from(deploy) > u128::from(charge)
}

pub(crate) fn choose_challenger(times: [u64; CROSS.len()]) -> bool {
    let [a0, b0, b1, a1] = times;
    b0 != 0 && b1 != 0 && b0 < a0 && b1 < a1
}

pub(crate) fn widths(
    active: &[u32],
    parents: u32,
    warp: u32,
    sm: u32,
    max_grid: u32,
    compact: u32,
) -> Vec<u32> {
    let supply = Supply::new(parents, warp, sm, max_grid);
    let mut choices = Vec::new();
    for (i, &per_sm) in active.iter().enumerate() {
        let warps = i as u32 + 1;
        let t = warps * warp;
        // Idle lanes reduce useful supply below, but do not make a
        // launch illegal. The compiled kernel's residency is decisive.
        if per_sm == 0 || t == compact {
            continue;
        }
        let (lanes, processors) = supply.parallelism(t, per_sm);
        choices.push((lanes, processors, std::cmp::Reverse(t)));
    }
    choices.sort_unstable();
    choices.into_iter().map(|x| x.2 .0).collect()
}

// A tile can run out of work, legal grid blocks or resident
// blocks. These are exact supply constraints, not timing thresholds.
// Compare the direction of the supply change against the same leader.
// Sharing timings within such a class remains a modelling assumption.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Supply {
    parents: u32,
    warp: u32,
    sm: u32,
    grid: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Regime {
    work: bool,
    grid: bool,
    resident: bool,
    lanes: std::cmp::Ordering,
    processors: std::cmp::Ordering,
}

impl Supply {
    pub(crate) fn new(parents: u32, warp: u32, sm: u32, grid: u32) -> Self {
        Self {
            parents,
            warp,
            sm,
            grid,
        }
    }

    fn limits(self, threads: u32, active: u32) -> (u64, u64, u64) {
        let work = u64::from(1 + (self.parents - 1) / threads);
        let grid = u64::from(self.grid);
        let resident = u64::from(self.sm) * u64::from(active);
        (work, grid, resident)
    }

    fn parallelism(self, threads: u32, active: u32) -> (u64, u32) {
        let (work, grid, resident) = self.limits(threads, active);
        let blocks = work.min(grid).min(resident);
        (
            (blocks * u64::from(threads)).min(u64::from(self.parents)),
            self.sm.min(blocks as u32),
        )
    }

    pub(crate) fn regime(self, active: &[u32], leader: u32, other: u32) -> Option<Regime> {
        if self.warp == 0 || self.parents == 0 {
            return None;
        }
        let occupancy = |t: u32| {
            let index = (t / self.warp).checked_sub(1)?;
            active.get(index as usize).copied().filter(|&x| x != 0)
        };
        let base = self.parallelism(leader, occupancy(leader)?);
        let per_sm = occupancy(other)?;
        let candidate = self.parallelism(other, per_sm);
        let (work, grid, resident) = self.limits(other, per_sm);
        let limit = work.min(grid).min(resident);
        Some(Regime {
            work: work == limit,
            grid: grid == limit,
            resident: resident == limit,
            lanes: candidate.0.cmp(&base.0),
            processors: candidate.1.cmp(&base.1),
        })
    }
}

#[derive(Default)]
pub(crate) struct WidthBook {
    observations: Vec<(Regime, WidthRisk)>,
}

impl WidthBook {
    pub(crate) fn observe(
        &mut self,
        regime: Option<Regime>,
        cross: [u64; CROSS.len()],
        promoted: bool,
    ) -> WidthRisk {
        if promoted {
            self.observations.clear();
            return WidthRisk::default();
        }
        let mut risk = WidthRisk::default();
        if let Some(key) = regime {
            if let Some((_, known)) = self.observations.iter_mut().find(|(k, _)| *k == key) {
                known.update(cross, false);
                return *known;
            }
            risk.update(cross, false);
            self.observations.push((key, risk));
        }
        risk
    }

    pub(crate) fn next(
        &self,
        pending: &[u32],
        classify: impl Fn(u32) -> Option<Regime>,
        control: [u64; SUPPORT],
        deploy: u64,
        cost: u64,
    ) -> Option<usize> {
        pending
            .iter()
            .rposition(|&t| self.risk(classify(t)).funds(control, deploy, cost))
    }

    pub(crate) fn risk(&self, regime: Option<Regime>) -> WidthRisk {
        self.observations
            .iter()
            .find(|(k, _)| Some(*k) == regime)
            .map(|(_, risk)| *risk)
            .unwrap_or_default()
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct WidthRisk {
    pub(crate) loss_ns: u128,
    pub(crate) loss_pairs: u32,
    pub(crate) saving_ns: u128,
    pub(crate) wins: u64,
}

impl WidthRisk {
    pub(crate) fn update(&mut self, cross: [u64; CROSS.len()], promoted: bool) {
        if promoted {
            *self = Self::default();
        } else if !cross.contains(&0) {
            let [a, b, c, d] = cross;
            for (control, challenger) in [(a, b), (d, c)] {
                self.loss_ns += u128::from(challenger.saturating_sub(control));
                self.saving_ns += u128::from(control.saturating_sub(challenger));
                self.wins += u64::from(challenger < control);
            }
            self.loss_pairs += 1;
        }
    }

    pub(crate) fn funds(&self, control: [u64; SUPPORT], deploy: u64, cost: u64) -> bool {
        if !passes(control, deploy, cost) {
            return false;
        }
        if self.loss_pairs == 0 {
            return true;
        }
        let probability = self.win_probability().unwrap();
        if probability == 0.0 {
            return false;
        }
        let w = self.wins as f64;
        let n = f64::from(self.loss_pairs) * SUPPORT as f64;
        let gain = self.saving_ns as f64;
        let loss = self.loss_ns as f64;
        let conditional = (gain - loss + SUPPORT as f64 * gain / w) / (n + SUPPORT as f64);
        let exposure = SUPPORT as f64 * loss / n;
        deploy as f64 * probability * conditional > cost as f64 + exposure
    }

    fn win_probability(&self) -> Option<f64> {
        if self.loss_pairs == 0 {
            return None;
        }
        // Conditional on exchangeable signed control-minus-challenger
        // differences within this incumbent/range. Bootstrap the observed
        // differences, not the two control times. Under Dirichlet(1,...,1)
        // weights the predictive chance of two strict wins is
        // w(w+1)/[n(n+1)]. Given those wins the posterior expected signed
        // saving adds two observations at the mean of the winning subset.
        // Charge adverse B tiles even if the width is never promoted.
        let w = self.wins as f64;
        let n = f64::from(self.loss_pairs) * SUPPORT as f64;
        Some((w / n) * ((w + 1.0) / (n + 1.0)))
    }
}

// Score only the crossovers actually issued. The shadow model pools
// supply classes within one range and leader, never across devices.
// Both forecasts see exactly the same held-out comparison and neither
// sees its outcome until after the forecasts have been frozen.
#[derive(Default)]
pub(crate) struct WidthScore {
    pub(crate) cold: u64,
    pub(crate) unresolved: u64,
    pub(crate) matched: u64,
    pub(crate) strict_wins: u64,
    pub(crate) expected: f64,
    pub(crate) brier_sum: f64,
    pub(crate) pooled_brier_sum: f64,
}

impl WidthScore {
    pub(crate) fn record(&mut self, local: WidthRisk, pooled: WidthRisk, cross: [u64; CROSS.len()]) {
        if cross.contains(&0) {
            self.unresolved += 1;
            return;
        }
        let (Some(p), Some(q)) = (local.win_probability(), pooled.win_probability()) else {
            self.cold += 1;
            return;
        };
        let win = u64::from(choose_challenger(cross));
        self.matched += 1;
        self.strict_wins += win;
        self.expected += p;
        self.brier_sum += (p - win as f64).powi(2);
        self.pooled_brier_sum += (q - win as f64).powi(2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_width_comparison_needs_work_after_both_orders() {
        let measured = (SUPPORT + SUPPORT + CROSS.len()) as u64;
        assert!(!can_deploy_width(measured));
        assert!(can_deploy_width(measured + 1));
    }

    #[test]
    fn profile_competes_with_current_delivery_and_stopping() {
        let direct = delivery_offer([100, 118], 18, 100, 0, 0);
        let query = delivery_offer([100, 118], 18, 99, 50, 0);
        assert!(profile_worthwhile(query, None));
        assert!(!profile_worthwhile(query, Some(direct)));
        assert!(!profile_worthwhile(query, Some(query)));
        let costly = delivery_offer([100, 118], 18, 100, 100, 0);
        assert!(profile_worthwhile(query, Some(costly)));
        assert!(!profile_worthwhile(costly, None));
    }

    #[test]
    fn legal_widths_and_downside_follow_the_current_incumbent() {
        assert_eq!(widths(&[4, 2, 0, 1], 1, 32, 2, u32::MAX, 32), [128, 64]);
        let mut risk = WidthRisk::default();
        risk.update([100, 200, 218, 118], false);
        assert!(!risk.funds([100, 118], 200, 0));
        assert!(!risk.funds([100, 118], u64::MAX, 0));
        risk.update([100, 80, 90, 118], true);
        assert!(risk.funds([80, 90], 200, 0));
    }

    #[test]
    fn observation_value_pays_for_both_orders_and_the_unissued_horizon() {
        let pair = [100, 118];
        assert!(!passes(pair, 1, 100));
        assert!(passes(pair, 1, 99));
        assert!(passes([100, 100], 1, 99));
        assert!(!passes([100, 10000], 1, 100));
        assert!(!passes([0, 100], u64::MAX, 0));
    }

    #[test]
    fn paired_outcomes_price_deployment_even_when_controls_are_identical() {
        // Differences +12 and -4: P(promote)=1/3, conditional mean=8,
        // trial downside=4. Three tiles pay eight, including four overhead.
        for cross in [[100, 88, 104, 100], [100, 104, 88, 100]] {
            let mut risk = WidthRisk::default();
            risk.update(cross, false);
            assert!(!risk.funds([100, 100], 3, 4));
            assert!(risk.funds([100, 100], 4, 4));
            risk.update([100, 200, 200, 100], false);
            assert!(!risk.funds([100, 10000], u64::MAX, 4));
        }
    }

    #[test]
    fn losing_supply_class_cannot_veto_an_unmeasured_bottleneck() {
        let supply = Supply::new(1024, 32, 2, u32::MAX);
        let active = [8, 4, 2, 2, 0, 0, 0, 2];
        let classify = |t| supply.regime(&active, 32, t);
        let mut book = WidthBook::default();
        assert_eq!(classify(64), classify(128));
        assert_ne!(classify(64), classify(256));
        book.observe(classify(64), [100, 200, 200, 100], false);
        let pending = [256, 128];
        assert_eq!(book.next(&pending, classify, [100, 100], 8, 1), Some(0));
        assert_eq!(book.next(&pending, classify, [100, 100], 0, 1), None);
        book.observe(classify(256), [100, 80, 80, 100], true);
        assert_eq!(book.next(&pending, classify, [80, 80], 8, 1), Some(1));
    }

    #[test]
    fn score_uses_only_prior_comparisons_on_common_support() {
        let mut score = WidthScore::default();
        let mut local = WidthRisk::default();
        let mut pooled = WidthRisk::default();
        let win = [100, 80, 80, 100];
        score.record(local, pooled, win);
        local.update([100, 88, 104, 100], false);
        pooled = local;
        pooled.update([100, 110, 110, 100], false);
        score.record(local, pooled, [100, 0, 80, 100]);
        score.record(local, pooled, win);
        assert_eq!((score.cold, score.unresolved, score.matched), (1, 1, 1));
        assert_eq!(score.strict_wins, 1);
        assert_eq!(score.expected, 1.0 / 3.0);
        assert_eq!(score.brier_sum, (1.0_f64 - 1.0 / 3.0).powi(2));
        assert_eq!(score.pooled_brier_sum, (1.0_f64 - 0.1).powi(2));
    }

    #[test]
    fn neither_monotone_drift_nor_one_outlier_changes_the_fallback() {
        assert!(!choose_challenger([8, 7, 6, 5]));
        assert!(!choose_challenger([5, 6, 7, 8]));
        assert!(!choose_challenger([9, 1, 8, 7]));
        assert!(choose_challenger([9, 8, 5, 7]));
    }
}
