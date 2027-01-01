//! Adaptive removal of remote duplicates on the compact producer.
//!
//! One scope is one resident or borrowed range, one owner layout, batch
//! and unfiltered launch. A new range or retry starts without a price or
//! winner. Every observation is a real tile, including the ones used for
//! calibration. The sender pays no synthetic replay or stream fence.
//!
//! Times run from issue to BOTH local delivery and retirement of the last
//! outgoing packet on this source. They include packing, credits, link and
//! overlapping work. This is a local decision about the sender pipeline.
//! It does not estimate a remote owner's finish time or a layer barrier.

use super::source_timing::{nanos, PacketId, SourcePhase, Stamp, Window};
use serde::Serialize;
type Sample = super::source_timing::Sample<Work>;
use std::time::Instant;

// Two observations give an empirical spread. One adjacent comparison in
// each order is the smallest design that exposes a reversal with order.
const CONTROL: usize = 2;
const CROSS: [bool; 4] = [false, true, true, false];
const PAIRS: usize = CROSS.len() / CONTROL;

pub(crate) type Incumbent = (&'static str, Option<u32>);

#[derive(Clone, Copy, Default)]
pub(crate) struct Choice {
    pub(crate) filtered: bool,
    stamp: Option<Stamp>,
}

impl Choice {
    pub(crate) fn fixed(filtered: bool) -> Self {
        Self {
            filtered,
            stamp: None,
        }
    }

    pub(crate) fn sampled(self) -> bool {
        self.stamp.is_some()
    }
}

#[derive(Default)]
pub(crate) struct Work {
    pub(crate) local: u64,
    pub(crate) removed: u64,
    // Present only for the v2 sampled route; indexed by physical rank.
    pub(crate) removed_by_peer: Option<Vec<u32>>,
    // Sorted by physical destination. Each retained queue contains at
    // least one exact identity, so empty and singleton queues cannot
    // benefit from a per-tile duplicate filter.
    remote: Vec<(u32, u64)>,
    pub(crate) active_queues: Vec<u32>,
    queues: u64,
}

impl Work {
    pub(crate) fn add_queue(&mut self, peer: u32, rows: u32) {
        self.queues += 1;
        if let Some(last) = self.remote.last_mut() {
            if last.0 == peer {
                last.1 += u64::from(rows);
                return;
            }
        }
        self.remote.push((peer, u64::from(rows)));
    }

    fn possible_duplicates(&self) -> bool {
        self.remote.iter().map(|(_, n)| n).sum::<u64>() > self.queues
    }

    fn same_peers(&self, other: &Self) -> bool {
        self.active_queues == other.active_queues
            && self
                .remote
                .iter()
                .map(|p| p.0)
                .eq(other.remote.iter().map(|p| p.0))
    }

    // For a common nonnegative setup and nonnegative marginal local and
    // per-peer row costs, this lower-bounds the scale of control work on
    // B's input. A sampled v2 route supplies exact per-peer removals;
    // older routes only know their total, attributable with one peer.
    // In particular we never impute a rate
    // from a different peer. Nonlinear contention can violate this model.
    fn control_scale(&self, other: &Self) -> Option<f64> {
        if self.remote.is_empty() || !self.same_peers(other) {
            return None;
        }
        let mut scale = 1.0_f64;
        if self.local != 0 {
            scale = scale.min(other.local as f64 / self.local as f64);
        }
        let known = if self.remote.len() == 1 {
            other.removed
        } else {
            0
        };
        for ((peer, a), (_, b)) in self.remote.iter().zip(&other.remote) {
            let removed = match &other.removed_by_peer {
                Some(rows) => u64::from(*rows.get(*peer as usize)?),
                None => known,
            };
            scale = scale.min((b + removed) as f64 / *a as f64);
        }
        Some(scale)
    }
}

impl Sample {
    fn saving(&self, filtered: &Self) -> Option<f64> {
        let scale = self.work.control_scale(&filtered.work)?;
        let service = self.service as f64 * scale - filtered.service as f64;
        let latency = self.elapsed as f64 * scale - filtered.elapsed as f64;
        Some(service.min(latency))
    }
}

#[derive(Clone, Copy, Serialize)]
struct Offer {
    model: &'static str,
    deployable_full_tiles: u64,
    expected_gain_ns: f64,
    expected_charge_ns: f64,
    approved: bool,
}

impl Offer {
    fn new(model: &'static str, tiles: u64, per_tile: f64, charge: f64) -> Self {
        let gain = tiles as f64 * per_tile.max(0.0);
        Self {
            model,
            deployable_full_tiles: tiles,
            expected_gain_ns: gain,
            expected_charge_ns: charge,
            approved: tiles != 0 && gain > charge,
        }
    }

    // Cold start: conditional sensitivity, not a measured B speed. Bootstrap
    // the two actual control endpoints independently for both arms. With one
    // observation at each endpoint each arm has Beta(1,1) slow mass, giving
    // 0,1,2 slow outcomes with equal predictive probability. Strict benefit
    // in both orders needs (2,0), then the posterior mean gap is half the
    // span. Each of the two B tiles risks a positive loss span/4. In addition
    // reserve one observed cold-control latency for the unseen first launch.
    fn initial(samples: &[Sample], tiles: u64, overhead: f64, review: f64) -> Option<Self> {
        let [a, b] = samples else { return None };
        if !a.work.same_peers(&b.work)
            || !(a.work.possible_duplicates() || b.work.possible_duplicates())
        {
            return None;
        }
        // The same observation must improve both latency and service.
        // Opposite orderings do not justify buying a crossover.
        let ab = a.saving(b)?;
        let ba = b.saving(a)?;
        let span = ab.max(ba).max(0.0);
        let outcomes = (CONTROL + 1) as f64;
        let value = (span / CONTROL as f64 - review).max(0.0) / (outcomes * outcomes);
        let risk = (-ab.min(ba)).max(0.0) / CONTROL as f64;
        Some(Self::new(
            "empirical_control_endpoints",
            tiles,
            value,
            overhead + risk + a.elapsed.max(b.elapsed) as f64,
        ))
    }
}

// The two presentation orders keep separate means. To price another
// productive crossover, bootstrap the observed signed benefits from the
// current scope. Positive and nonpositive outcomes are represented by
// their observed conditional means. Their counts are the Dirichlet
// parameters. A missing class gets no invented mass.
#[derive(Default)]
struct Posterior {
    n: [u64; 2],
    sums: [f64; 2],
    by_order: [f64; PAIRS],
    removed: u64,
}

impl Posterior {
    fn update(&mut self, gaps: [f64; PAIRS], removed: u64) {
        for (order, delta) in gaps.into_iter().enumerate() {
            let sign = usize::from(delta > 0.0);
            self.n[sign] += 1;
            self.sums[sign] += delta;
            self.by_order[order] += delta;
        }
        self.removed = self.removed.saturating_add(removed);
    }

    fn count(&self) -> f64 {
        (self.n[0] + self.n[1]) as f64
    }

    fn advantage(&self) -> f64 {
        self.by_order[0].min(self.by_order[1]) / (self.count() / PAIRS as f64)
    }

    fn next(&self, tiles: u64, overhead: f64) -> Offer {
        let count = self.count();
        let per_order = count / PAIRS as f64;
        let filtering = self.advantage() > 0.0;
        let mut posterior = 0.0;
        for i in 0..self.n.len() {
            if self.n[i] == 0 {
                continue;
            }
            for j in 0..self.n.len() {
                if self.n[j] == 0 {
                    continue;
                }
                let weight = self.n[i] as f64 / count
                    * ((self.n[j] + u64::from(i == j)) as f64 / (count + 1.0));
                let ab = self.by_order[0] + self.sums[i] / self.n[i] as f64;
                let ba = self.by_order[1] + self.sums[j] / self.n[j] as f64;
                // Reprice both decisions on the very same posterior.
                // A different forecast for the same winner is worth
                // nothing: observing it cannot improve the action.
                let delta = ab.min(ba) / (per_order + 1.0);
                let switch_gain = if filtering { -delta } else { delta };
                posterior += weight * switch_gain.max(0.0);
            }
        }
        // The planned comparison runs two tiles on each route. Charge
        // the two on the other route for their observed positive regret.
        let risk = if filtering {
            self.sums[1]
        } else {
            -self.sums[0]
        };
        Offer::new(
            "paired_retirement_bootstrap",
            tiles,
            posterior,
            overhead + PAIRS as f64 * risk / count,
        )
    }
}

#[derive(Clone, Copy, Serialize)]
struct Comparison {
    source: Option<SourcePhase>,
    epoch: u64,
    batch: u32,
    incumbent: Incumbent,
    service_ns: [u64; CROSS.len()],
    issue_to_retirement_ns: [u64; CROSS.len()],
    paired_saving_ns: [f64; PAIRS],
    removed_rows: u64,
    peer_attributed_removed_rows: u64,
    deployment_review_ns: u64,
    order_mean_lower_ns: f64,
    remaining_unissued_full_tiles: u64,
    accepted: bool,
}

#[derive(Default)]
struct Scope {
    context: Option<(u64, u32, Incumbent)>,
    peers: Vec<u32>,
    active_queues: Vec<u32>,
    fixed: bool,
    selected: bool,
    issued: usize,
    tiles: u64,
    issue_ns: u64,
    capture_ns: u64,
    retire_ns: u64,
    window: Window<Work>,
    posterior: Posterior,
    comparing: bool,
}

#[derive(Default)]
pub(crate) struct AutoSenderPrefilter {
    scope: Scope,
    source: Option<SourcePhase>,
    offer: Option<Offer>,
    comparison: Option<Comparison>,
    link_override_ns_per_kib: Option<u64>,
    trials: u64,
    compared: u64,
    unmatched: u64,
    unresolved: u64,
    observed: u64,
    deferred: u64,
    changed_peers: u64,
    changed_queues: u64,
    applied_layers: u64,
    filtered_layers: u64,
    filtered_waves: u64,
    first_depth: Option<u64>,
    first_removal: Option<u64>,
    pub(crate) committed_policy_removed_rows: u64,
}

impl AutoSenderPrefilter {
    pub(crate) fn new(link_override_ns_per_kib: Option<u64>) -> Self {
        Self {
            link_override_ns_per_kib,
            ..Default::default()
        }
    }

    pub(crate) fn reset(&mut self) {
        self.scope = Scope::default();
        self.source = None;
    }

    pub(crate) fn begin_range(&mut self, source: SourcePhase) {
        self.reset();
        self.source = Some(source);
    }

    // A queued successor keeps its choice. Discard its observation
    // until a fresh, settled physical control is available.
    pub(crate) fn invalidate_control(&mut self) {
        self.scope = Scope {
            fixed: true,
            ..Scope::default()
        };
    }

    // Called at issuance, including speculative issuance. A later policy
    // decision cannot change which kernel produced a prefetched tile.
    pub(crate) fn choose(
        &mut self,
        epoch: u64,
        batch: u32,
        full: u64,
        incumbent: Incumbent,
    ) -> Choice {
        if full == 0 {
            return Choice::default();
        }
        let context = (epoch, batch, incumbent);
        if self.scope.context != Some(context) {
            self.scope = Scope::default();
            self.source = self.source.filter(|s| s.epoch == epoch && s.batch == batch);
            self.scope.context = Some(context);
        }
        if self.scope.fixed {
            return Choice::fixed(self.scope.selected);
        }
        let start = Instant::now();
        let target = if self.scope.comparing {
            CROSS.len()
        } else {
            CONTROL
        };
        if self.scope.window.samples.len() == target {
            self.decide(epoch, batch, full);
        }
        let scope = &mut self.scope;
        scope.tiles += 1;
        if scope.fixed {
            return Choice::fixed(scope.selected);
        }
        if !scope.comparing && scope.issued == 0 && full <= (CONTROL + CROSS.len()) as u64 {
            // Both orders, support and some unissued work must be possible.
            scope.fixed = true;
            return Choice::default();
        }
        let filtered = if scope.comparing {
            let Some(&filtered) = CROSS.get(scope.issued) else {
                return Choice::fixed(scope.selected);
            };
            filtered
        } else {
            if scope.issued == CONTROL {
                return Choice::default();
            }
            false
        };
        scope.issued += 1;
        let issued_at = Instant::now();
        scope.issue_ns = scope.issue_ns.max(nanos(start, issued_at));
        Choice {
            filtered,
            stamp: Some(Stamp {
                start: issued_at,
                issue: scope.tiles,
            }),
        }
    }

    fn decide(&mut self, epoch: u64, batch: u32, full: u64) {
        let s = &mut self.scope;
        s.fixed = true;
        s.issued = 0;
        let rows = std::mem::take(&mut s.window.samples);
        let deploy = full.saturating_sub((CROSS.len() as u64).saturating_add(s.window.lag));
        let overhead =
            (s.issue_ns as f64 + s.capture_ns as f64 + s.retire_ns as f64) * CROSS.len() as f64;
        if !s.comparing {
            self.offer = Offer::initial(&rows, deploy, overhead, s.capture_ns as f64);
            if self.offer.is_some() {
                s.peers = rows[0].work.remote.iter().map(|entry| entry.0).collect();
                s.active_queues.clone_from(&rows[0].work.active_queues);
            }
        } else {
            let [a, b, c, d] = rows.as_slice() else {
                unreachable!()
            };
            // Filtering can shorten credit windows. It cannot change the
            // set of active queues or which physical links they use.
            if !rows.iter().all(|r| {
                r.work.active_queues == s.active_queues
                    && r.work
                        .remote
                        .iter()
                        .map(|entry| entry.0)
                        .eq(s.peers.iter().copied())
            }) {
                self.unmatched += 1;
                s.selected = false;
                self.offer = None;
                return;
            }
            let (Some(ab), Some(ba)) = (a.saving(b), d.saving(c)) else {
                self.unresolved += 1;
                s.selected = false;
                self.offer = None;
                return;
            };
            self.compared += 1;
            let removed = b.work.removed + c.work.removed;
            // Production checks the active peers. Use the largest measured
            // capture cost (which also builds the sample) as its price scenario.
            let gaps = [ab, ba].map(|saving| saving - s.capture_ns as f64);
            s.posterior.update(gaps, removed);
            let gain = s.posterior.advantage();
            s.selected = s.posterior.removed != 0 && gain > 0.0;
            self.comparison = Some(Comparison {
                source: self.source,
                epoch,
                batch,
                incumbent: s.context.unwrap().2,
                service_ns: [a.service, b.service, c.service, d.service],
                issue_to_retirement_ns: [a.elapsed, b.elapsed, c.elapsed, d.elapsed],
                paired_saving_ns: gaps,
                removed_rows: removed,
                peer_attributed_removed_rows: [&b.work,&c.work].into_iter()
                    .filter(|work|work.removed_by_peer.is_some()).map(|work|work.removed).sum(),
                deployment_review_ns: s.capture_ns,
                order_mean_lower_ns: gain,
                remaining_unissued_full_tiles: full,
                accepted: s.selected,
            });
            // No demonstrated filtering action, no projected filtering gain.
            self.offer = (s.posterior.removed != 0).then(|| s.posterior.next(deploy, overhead));
        }
        if self.offer.is_some_and(|offer| offer.approved) {
            self.trials += 1;
            s.comparing = true;
            s.fixed = false;
        }
    }

    // Exact identities have exactly one physical queue. Keeping one
    // representative therefore preserves the set of active peers, even
    // when many rows were filtered. Ignore a different fan-out from here
    // on. Already issued tiles retain their original decisions.
    pub(crate) fn deployed(
        &mut self,
        peers: impl Iterator<Item = u32>,
        queues: impl Iterator<Item = u32>,
    ) {
        let s = &mut self.scope;
        if !s.selected {
            return;
        }
        let mut previous = None;
        let unique = peers.filter(|&peer| {
            let new = previous != Some(peer);
            previous = Some(peer);
            new
        });
        let links_changed = !unique.eq(s.peers.iter().copied());
        let queues_changed = !queues.eq(s.active_queues.iter().copied());
        if links_changed || queues_changed {
            s.selected = false;
            s.fixed = true;
            s.window = Window::default();
            self.changed_peers += u64::from(links_changed);
            self.changed_queues += u64::from(queues_changed);
        }
    }

    pub(crate) fn delivered(
        &mut self,
        choice: Choice,
        work: Work,
        last: Option<PacketId>,
        started: Instant,
    ) {
        let Some(stamp) = choice.stamp else {
            return;
        };
        let s = &mut self.scope;
        if s.fixed {
            return;
        }
        s.window.delivered(stamp, work, last, started);
        if last.is_some() {
            self.deferred += 1;
        }
        self.complete_ready();
        let s = &mut self.scope;
        s.capture_ns = s.capture_ns.max(nanos(started, Instant::now()));
    }

    pub(crate) fn retired(&mut self, id: PacketId) {
        let Some(started) = self.scope.window.retired(id) else {
            return;
        };
        self.complete_ready();
        let s = &mut self.scope;
        s.retire_ns = s.retire_ns.max(nanos(started, Instant::now()));
    }

    fn complete_ready(&mut self) {
        let s = &mut self.scope;
        if let Some(n) = s.window.collect(s.tiles) {
            self.observed += n;
        } else {
            self.unresolved += 1;
            s.fixed = true;
            s.selected = false;
            self.offer = None;
        }
    }

    // Only the owner of the committed layer may contribute counters
    // consumed by the outer evidence selector. Trial removals are excluded.
    pub(crate) fn commit(&mut self, depth: u64, waves: u64, applied: bool, removed: u64) {
        self.filtered_waves = self.filtered_waves.saturating_add(waves);
        self.filtered_layers += u64::from(waves != 0);
        if applied {
            self.applied_layers += 1;
            self.first_depth.get_or_insert(depth);
            self.committed_policy_removed_rows =
                self.committed_policy_removed_rows.saturating_add(removed);
            if removed != 0 {
                self.first_removal.get_or_insert(depth);
            }
        }
        self.reset();
    }

    pub(crate) fn diagnostics(&self) -> serde_json::Value {
        serde_json::json!({
            "model": "current_range_sender_retirement",
            "trial_attempts": self.trials, "trials": self.trials,
            "comparable_trials": self.compared, "unmatched_peer_trials": self.unmatched,
            "unresolved_samples": self.unresolved, "observed_tiles": self.observed,
            "deferred_until_last_tx": self.deferred, "changed_deployment_peers": self.changed_peers,
            "changed_deployment_queues":self.changed_queues,
            "active_after_last_commit": false, "accepted_batch": null,
            "committed_filtered_layers": self.filtered_layers,
            "committed_filtered_waves": self.filtered_waves,
            "committed_policy_layers": self.applied_layers,
            "committed_policy_removed_rows": self.committed_policy_removed_rows,
            "first_committed_policy_removal_depth": self.first_removal,
            "first_committed_policy_depth": self.first_depth,
            // Direct observations already include local TX completion.
            // Adding a separate link price would double charge the wire.
            "link_ns_per_kib": null, "link_cost_source": "included_in_retirement",
            "link_override_ns_per_kib": self.link_override_ns_per_kib,
            "last_offer": self.offer, "last_comparable_trial": self.comparison,
            "last_decision": self.comparison,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(ns: u64, peer: u32, removed: u64) -> Sample {
        let mut work = Work::default();
        work.add_queue(peer, 11 - removed as u32);
        work.removed = removed;
        Sample {
            elapsed: ns,
            service: ns,
            work,
        }
    }

    #[test]
    fn sender_prefilter_charges_the_crossover_and_tx_lag_on_the_actual_horizon() {
        let route = ("counting", Some(96));
        let mut s = AutoSenderPrefilter::new(None);
        // No fixed row gate. This batch has 11 rows and duplicates can survive.
        let submit = |s: &mut AutoSenderPrefilter| {
            s.scope.context = Some((1, 11, route));
            s.scope.window.samples = vec![sample(1000, 7, 0), sample(2000, 7, 0)];
            s.scope.issued = CONTROL;
            s.scope.issue_ns = 10;
        };
        submit(&mut s);
        s.scope.window.lag = 2;
        let horizon = CROSS.len() as u64 + s.scope.window.lag + 1;
        assert!(!s.choose(1, 11, horizon, route).sampled());
        assert_eq!(s.offer.unwrap().deployable_full_tiles, 1);
        assert!(!s.offer.unwrap().approved);
        s.reset();
        submit(&mut s);
        for (idx, filtered) in CROSS.into_iter().enumerate() {
            let action = s.choose(1, 11, 200 - idx as u64, route);
            assert!(action.sampled());
            assert_eq!(action.filtered, filtered);
        }
        // The lookahead may already be in flight. Its recorded choice
        // cannot be relabeled as a production removal after the decision.
        let lookahead = s.choose(1, 11, 196, route);
        s.scope.window.samples = vec![
            sample(1800, 7, 0),
            sample(1100, 7, 1),
            sample(1200, 7, 1),
            sample(1700, 7, 0),
        ];
        let selected = s.choose(1, 11, 195, route);
        assert!(selected.filtered && !selected.sampled());
        assert!(!lookahead.filtered && !lookahead.sampled());
        s.deployed([7, 7].into_iter(), std::iter::empty());
        assert!(s.choose(1, 11, 194, route).filtered);
        s.deployed([7, 8].into_iter(), std::iter::empty());
        assert!(!s.choose(1, 11, 193, route).filtered);
        assert_eq!(s.committed_policy_removed_rows, 0);
        s.commit(1, 3, true, 1);
        assert_eq!(s.committed_policy_removed_rows, 1);
        assert_eq!(s.first_removal, Some(1));
        assert!(!s.choose(2, 11, 195, route).filtered);
    }

    #[test]
    fn sender_prefilter_uses_exact_peer_attribution_instead_of_imputing() {
        let mut a=Work::default();
        a.add_queue(1,100);
        a.add_queue(2,100);
        let mut b=Work::default();
        b.add_queue(1,20);
        b.add_queue(2,100);
        b.removed=80;
        // Legacy bound assumes none of the 80 removals belong to peer1.
        assert_eq!(a.control_scale(&b),Some(0.2));
        b.removed_by_peer=Some(vec![0,80,0]);
        assert_eq!(a.control_scale(&b),Some(1.0));
        let control=Sample{elapsed:1000,service:1000,work:a};
        let filtered=Sample{elapsed:500,service:500,work:b};
        assert_eq!(control.saving(&filtered),Some(500.0));
    }

    #[test]
    fn sender_prefilter_does_not_price_missing_peers_or_cheaper_input_as_savings() {
        let mut opposed = sample(1000, 3, 0);
        opposed.service = 100;
        assert!(
            !Offer::initial(&[opposed, sample(500, 3, 0)], u64::MAX, 0.0, 0.0)
                .unwrap()
                .approved
        );
        let mut same_peer = sample(500, 3, 1);
        same_peer.work.active_queues.push(7);
        let a = sample(1000, 3, 0);
        assert!(a.saving(&same_peer).is_none());
        assert!(a.saving(&sample(200, 2, 4)).is_none());
        let mut b = sample(800, 3, 1);
        b.work.remote[0].1 = 7;
        assert!(a.saving(&b).unwrap() < 0.0);
        b.work.remote[0].1 = 10;
        assert!(a.saving(&b).unwrap() > 0.0);
        // Unknown allocation of removals across multiple peers is not
        // assigned to whichever peer makes filtering look best.
        let mut a = a;
        a.work.add_queue(8, 5);
        b.work.add_queue(8, 1);
        b.work.removed += 4;
        assert!(a.saving(&b).unwrap() < 0.0);
        assert!(AutoSenderPrefilter::new(None).diagnostics()["link_ns_per_kib"].is_null());
    }

    #[test]
    fn sender_prefilter_waits_for_last_local_tx_and_forgets_an_aborted_batch() {
        let mut s = AutoSenderPrefilter::new(None);
        let route = ("radix", Some(64));
        let issue = s.choose(8, 11, 100, route);
        s.delivered(issue, sample(500, 5, 0).work, Some((8, 9)), Instant::now());
        s.retired((8, 8));
        s.retired((7, 9));
        assert_eq!(s.scope.window.pending_count(), 1);
        assert!(s.scope.window.samples.is_empty());
        s.retired((8, 9));
        assert_eq!(s.scope.window.pending_count(), 0);
        assert_eq!(s.observed, 1);
        let next = s.choose(8, 11, 99, route);
        s.delivered(next, sample(500, 5, 0).work, Some((8, 10)), Instant::now());
        s.reset();
        s.retired((8, 10));
        assert!(s.scope.window.samples.is_empty());
        assert_eq!(s.observed, 1);
        assert_eq!(s.trials, 0);
    }

    #[test]
    fn sender_prefilter_reprices_disagreement_without_a_retry_limit() {
        let mut unanimous = Posterior::default();
        unanimous.update([700.0, 500.0], 2);
        // Re-estimating an unchanged winner has zero decision value.
        assert_eq!(unanimous.next(u64::MAX, 0.0).expected_gain_ns, 0.0);
        let mut p = Posterior::default();
        p.update([900.0, -100.0], 1);
        assert!(p.advantage() < 0.0);
        assert!(!p.next(1, 1000.0).approved);
        assert!(p.next(1000, 1000.0).approved);
        p.update([600.0, 800.0], 2);
        assert!(p.advantage() > 0.0);
        assert!(!p.next(0, 0.0).approved);
    }
}
