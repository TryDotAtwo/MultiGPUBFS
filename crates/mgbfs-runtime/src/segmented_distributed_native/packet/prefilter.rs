//! Compares two productive routes on the same rank and full-tile range.
//! Only a committed decision contributes to the public pilot evidence.
use super::{
    endpoint::{price_cross, Price, CROSS, SUPPORT},
    GenericRouteRecord, Instant, RankPrefilterLayerStats, Result, RouteTiming,
};

#[derive(Clone, Copy, Default, serde::Serialize)]
pub(super) struct Sample {
    elapsed_ns: u64,
    raw_rows: u64,
    removed: u64,
}

impl Sample {
    fn score(self, wire_ns_per_kib: Option<u64>, row: u64) -> f64 {
        // The default scope includes pipeline waiting through delivery.
        // Explicit rates instead price CUDA route time plus payload once.
        self.elapsed_ns as f64
            + wire_ns_per_kib.map_or(0.0, |ns| {
                ns as f64 * row as f64 * (self.raw_rows - self.removed) as f64 / 1024.0
            })
    }
    fn wins(self, baseline: Self, rate: Option<u64>, row: u64) -> bool {
        if self.raw_rows == 0
            || baseline.raw_rows == 0
            || self.removed == 0
            || self.removed > self.raw_rows
            || self.raw_rows - self.removed >= baseline.raw_rows
        {
            return false;
        }
        // Test both endpoints of a nonnegative fixed plus proportional
        // response to volume. A lighter input must also win per raw row.
        let test = self.score(rate, row);
        let reference = baseline.score(rate, row);
        test < reference && test * (baseline.raw_rows as f64) < reference * self.raw_rows as f64
    }
}

#[derive(Clone, Copy, serde::Serialize)]
pub(super) struct Decision {
    pub(super) batch: u32,
    pub(super) accepted: bool,
    price: Price,
    abba: [Sample; CROSS.len()],
    link_ns_per_kib: Option<u64>,
    scope: &'static str,
    wire_row_bytes: u64,
    peers: usize,
}

pub(super) struct AutoSenderPrefilter {
    pub(super) timing: Option<[RouteTiming; 2]>,
    pub(super) link_override_ns_per_kib: Option<u64>,
    pub(super) trials: u64,
    pub(super) comparable_trials: u64,
    pub(super) unmatched_peer_trials: u64,
    pub(super) committed_filtered_layers: u64,
    pub(super) committed_filtered_waves: u64,
    pub(super) committed_policy_layers: u64,
    pub(super) committed_policy_removed_rows: u64,
    pub(super) first_committed_policy_removal_depth: Option<u64>,
    pub(super) first_committed_policy_depth: Option<u64>,
    pub(super) last_decision: Option<Decision>,
    pub(super) promotions: u64,
    pub(super) withdrawals: u64,
}

impl AutoSenderPrefilter {
    pub(super) fn new(device: i32, link_override_ns_per_kib: Option<u64>) -> Result<Self> {
        let timing = if link_override_ns_per_kib.is_some() {
            Some([RouteTiming::new(device)?, RouteTiming::new(device)?])
        } else {
            None
        };
        Ok(Self {
            timing,
            link_override_ns_per_kib,
            trials: 0,
            comparable_trials: 0,
            unmatched_peer_trials: 0,
            committed_filtered_layers: 0,
            committed_filtered_waves: 0,
            committed_policy_layers: 0,
            committed_policy_removed_rows: 0,
            first_committed_policy_removal_depth: None,
            first_committed_policy_depth: None,
            last_decision: None,
            promotions: 0,
            withdrawals: 0,
        })
    }

    pub(super) fn commit(&mut self, depth: u64, layer: RankPrefilterLayerStats) {
        self.trials += layer.trials;
        self.comparable_trials += layer.comparable;
        self.unmatched_peer_trials += layer.unmatched;
        self.promotions += layer.promotions;
        self.withdrawals += layer.withdrawals;
        if let Some(decision) = layer.decision {
            self.last_decision = Some(decision);
        }
        self.committed_filtered_layers += u64::from(layer.filtered_waves != 0);
        self.committed_filtered_waves = self
            .committed_filtered_waves
            .saturating_add(layer.filtered_waves);
        if layer.policy_filter_used {
            self.committed_policy_layers += 1;
            self.committed_policy_removed_rows = self
                .committed_policy_removed_rows
                .saturating_add(layer.policy_removed_rows);
            if layer.policy_removed_rows != 0 {
                self.first_committed_policy_removal_depth
                    .get_or_insert(depth);
            }
            self.first_committed_policy_depth.get_or_insert(depth);
        }
    }
}

#[derive(Default, Clone, Copy)]
pub(super) struct Choice {
    pub(super) filtered: bool,
    pub(super) timing: Option<usize>,
    sample: Option<(usize, Instant)>,
    deployed: bool,
}

#[derive(Default)]
pub(super) struct Window {
    pub(super) observing: bool,
    pub(super) selected: bool,
    issued: usize,
    control: [u64; SUPPORT],
    pair: [Sample; CROSS.len()],
    price: Option<Price>,
    peers: Vec<u32>,
    overhead_ns: u64,
    low: f64,
    high: f64,
}

fn ns(start: Instant) -> u64 {
    start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64
}

impl Window {
    pub(super) fn possible(full: u64) -> bool {
        full > (SUPPORT + CROSS.len()) as u64
    }

    pub(super) fn new(enabled: bool, full: u64) -> Self {
        Self {
            observing: enabled && Self::possible(full),
            ..Self::default()
        }
    }

    pub(super) fn issue(&mut self, slot: usize, full: bool, fixed: bool, explicit: bool) -> Choice {
        if fixed || !full {
            return Choice {
                filtered: fixed,
                ..Choice::default()
            };
        }
        if self.selected {
            return Choice {
                filtered: true,
                deployed: true,
                ..Choice::default()
            };
        }
        let len = if self.price.is_some() {
            CROSS.len()
        } else {
            SUPPORT
        };
        if !self.observing || self.issued >= len {
            return Choice::default();
        }
        let start = Instant::now();
        let i = self.issued;
        self.issued += 1;
        let decision = Choice {
            filtered: self.price.is_some() && CROSS[i],
            timing: explicit.then_some(slot),
            sample: Some((i, start)),
            deployed: false,
        };
        self.overhead_ns = self.overhead_ns.max(ns(start));
        decision
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn observe(
        &mut self,
        choice: Choice,
        stats: &mut RankPrefilterLayerStats,
        batch: u32,
        available: u64,
        lookahead: bool,
        raw_rows: u64,
        removed: u64,
        generated: u64,
        destinations: impl Iterator<Item = u32>,
        route_ns: Option<u64>,
        override_ns: Option<u64>,
        row_bytes: u64,
        scratch: usize,
    ) {
        let finish = Instant::now();
        if choice.filtered {
            stats.filtered_waves += 1;
            if choice.deployed {
                stats.policy_filter_used = true;
                stats.policy_removed_rows += removed;
            }
        }
        if !choice.deployed && (!self.observing || choice.sample.is_none()) {
            return;
        }
        // Sorted spans can have multiple shards per peer. A change in the
        // participating endpoints invalidates the transfer comparison.
        let first = self.peers.is_empty();
        let mut last = None;
        let mut peers = 0;
        let mut matched = true;
        for peer in destinations {
            if Some(peer) != last {
                if first {
                    self.peers.push(peer);
                } else {
                    matched &= self.peers.get(peers) == Some(&peer);
                }
                last = Some(peer);
                peers += 1;
            }
        }
        matched &= peers == self.peers.len() && peers != 0;
        if choice.deployed {
            // Nothing removable or a changed link set ends this deployment.
            // A speculative tile already in flight keeps its original choice.
            if self.selected && (!matched || removed == 0) {
                self.selected = false;
                stats.withdrawals += 1;
            }
            return;
        }
        let Some((i, start)) = choice.sample else {
            return;
        };
        let elapsed_ns = if override_ns.is_some() {
            route_ns.unwrap_or(0)
        } else {
            finish
                .duration_since(start)
                .as_nanos()
                .min(u128::from(u64::MAX)) as u64
        };
        if !matched || elapsed_ns == 0 || raw_rows == 0 || removed > raw_rows {
            stats.unmatched += u64::from(self.price.is_some() && !matched);
            self.observing = false;
            return;
        }
        let sample = Sample {
            elapsed_ns,
            raw_rows,
            removed,
        };
        if let Some(price) = self.price {
            self.pair[i] = sample;
            if i + 1 == CROSS.len() {
                self.observing = false;
                let [a, b, c, d] = self.pair;
                self.selected = available > 0
                    && b.wins(a, override_ns, row_bytes)
                    && c.wins(d, override_ns, row_bytes);
                stats.comparable += 1;
                stats.promotions += u64::from(self.selected);
                stats.decision = Some(Decision {
                    batch,
                    accepted: self.selected,
                    price,
                    abba: self.pair,
                    link_ns_per_kib: override_ns,
                    scope: if override_ns.is_some() {
                        "cuda_route_plus_explicit_payload"
                    } else {
                        "host_issue_through_delivery"
                    },
                    wire_row_bytes: row_bytes,
                    peers,
                });
            }
            return;
        }
        // Payload-dominated extreme: even complete dedup leaves a row
        // per nonempty destination. Memory-dominated stress case: stream
        // the whole allocated route workspace in addition to the output
        // records. This is a sensitivity model, not a DRAM or link bound.
        if generated == 0 || raw_rows <= peers as u64 || scratch == 0 {
            self.observing = false;
            return;
        }
        self.low = self.low.max(peers as f64 / raw_rows as f64);
        let bytes = generated as f64 * std::mem::size_of::<GenericRouteRecord>() as f64;
        self.high = self.high.max(1.0 + scratch as f64 / bytes);
        self.control[i] = sample.score(override_ns, row_bytes).round() as u64;
        self.overhead_ns = self.overhead_ns.max(ns(finish));
        if i + 1 == SUPPORT {
            let horizon = available.saturating_sub(CROSS.len() as u64 + u64::from(lookahead));
            let instrument = self
                .overhead_ns
                .saturating_mul(CROSS.len() as u64)
                .saturating_mul(2);
            self.price = price_cross(self.control, horizon, instrument, self.low, self.high)
                .filter(|p| p.worthwhile());
            self.observing = self.price.is_some();
            stats.trials += u64::from(self.observing);
            self.issued = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn volume_alone_cannot_win_and_an_explicit_price_counts_once() {
        let control = Sample {
            elapsed_ns: 100,
            raw_rows: 10,
            removed: 0,
        };
        let light = Sample {
            elapsed_ns: 60,
            raw_rows: 5,
            removed: 1,
        };
        assert!(!light.wins(control, None, 8));
        assert!(Sample {
            elapsed_ns: 49,
            ..light
        }
        .wins(control, None, 8));
        let heavy = Sample {
            elapsed_ns: 110,
            raw_rows: 10,
            removed: 2,
        };
        assert!(!heavy.wins(control, None, 8));
        assert!(heavy.wins(control, Some(1024), 8));
        assert!(!Sample {
            removed: 0,
            ..light
        }
        .wins(control, Some(1024), 8));
    }

    #[test]
    fn decisions_are_local_to_issued_full_tiles_and_reset_with_the_range() {
        let mut window = Window::new(true, 1000);
        let mut stats = RankPrefilterLayerStats::default();
        for (i, filtered) in [false, false, false, true, true, false]
            .into_iter()
            .enumerate()
        {
            let c = window.issue(i % 2, true, false, true);
            assert_eq!(c.filtered, filtered);
            window.observe(
                c,
                &mut stats,
                8,
                900,
                true,
                10,
                if filtered { 2 } else { 0 },
                12,
                [3, 3, 5].into_iter(),
                Some(if filtered { 500000 } else { 1000000 }),
                Some(0),
                8,
                128,
            );
        }
        assert!(window.selected && stats.comparable == 1 && stats.policy_removed_rows == 0);
        assert!(!window.issue(0, false, false, true).filtered);
        let pending = window.issue(0, true, false, true);
        assert!(pending.filtered);
        window.observe(
            pending,
            &mut stats,
            8,
            880,
            true,
            10,
            2,
            12,
            [3, 7].into_iter(),
            None,
            Some(0),
            8,
            128,
        );
        assert!(!window.selected && stats.withdrawals == 1 && stats.policy_removed_rows == 2);
        assert!(!Window::new(true, 1000).issue(0, true, false, true).filtered);
        assert!(!Window::new(true, (SUPPORT + CROSS.len()) as u64).observing);
    }
}
