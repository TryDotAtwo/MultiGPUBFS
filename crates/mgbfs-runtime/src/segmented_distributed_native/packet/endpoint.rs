//! Per-rank product route decisions on useful, count-checked tiles.
//! A range belongs to one layer, producer, program, owner and batch.
//! No performance evidence crosses a range, retry or sender-filter trial.
use super::{c_void, DenseProductRankArgs, Instant, Result, RouteTiming, Stream};
use crate::segmented_strategy::source_timing::{
    PacketId, Sample, SourcePhase, Stamp, Traffic, Window,
};
use std::cell::RefCell;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Geometry {
    sm: u32,
    warp: u32,
    max_grid: u32,
    max_threads: u32,
    regs: u32,
    shared_bytes: u32,
    local_bytes: u32,
    compact: u32,
    compact_active: u32,
    wide: u32,
    wide_active: u32,
    threads: u32,
    blocks: u32,
}
const _: [(); 13 * 4] = [(); std::mem::size_of::<Geometry>()];

type Launch = unsafe extern "C" fn(
    *const DenseProductRankArgs,
    *const u64,
    u32,
    *mut c_void,
    usize,
    u32,
    *mut c_void,
    u32,
    *mut Geometry,
) -> i32;

// Two distinct observations are the minimum support for an empirical
// spread. Compare each ordering once to avoid choosing by issue order.
const CROSS: [bool; 4] = [false, true, true, false];
const SUPPORT: usize = 2;

#[derive(Clone, Copy, PartialEq, Default)]
enum Phase {
    Host,
    Control,
    Cross,
    #[default]
    Fixed,
}

#[repr(C)]
struct Schedule {
    active: *mut u32,
    capacity: u32,
    threads: u32,
}

type ScheduleLaunch = unsafe extern "C" fn(
    *const DenseProductRankArgs,
    *const u64,
    u32,
    *mut c_void,
    usize,
    u32,
    *mut c_void,
    *const Schedule,
    *mut Geometry,
    *const c_void,
) -> i32;

// Optional ABI. Older libraries continue through their original radix
// route. One invocation owns all passes up to the ordered output queue.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PartitionInfo {
    scan_bytes: u64,
    available_bytes: u64,
    tiles: u32,
    cells: u32,
    eligible: u32,
    active: u32,
}
const _: [(); 32] = [(); std::mem::size_of::<PartitionInfo>()];

type PartitionLaunch = unsafe extern "C" fn(
    *const DenseProductRankArgs,
    *const u64,
    u32,
    *mut c_void,
    usize,
    u32,
    *mut c_void,
    *const Schedule,
    *mut Geometry,
    u32,
    *mut PartitionInfo,
) -> i32;

// Register lifetimes and delivery methods form a Cartesian product. The
// table is filled by the loaded CUDA kernels for the current device.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Profiles {
    mode: [[Geometry; 2]; 2],
}
const _: [(); 4 * 13 * 4] = [(); std::mem::size_of::<Profiles>()];

#[repr(C)]
struct RegisterPolicy {
    inspect: *mut Profiles,
    split: u32,
    active: u32,
    workers: u32,
    inspect_mask: u32,
}
const _: [(); 24] = [(); std::mem::size_of::<RegisterPolicy>()];

type RegisterLaunch = unsafe extern "C" fn(
    *const DenseProductRankArgs,
    *const u64,
    u32,
    *mut c_void,
    usize,
    u32,
    *mut c_void,
    *const Schedule,
    *mut Geometry,
    *const Claim,
    u32,
    *mut PartitionInfo,
    *mut RegisterPolicy,
) -> i32;

#[derive(Clone, Copy, Default, Eq, PartialEq, serde::Serialize)]
struct Mode {
    alternate: bool,
    split: bool,
}

impl Mode {
    fn bit(self) -> u32 {
        // Row-major index into Profiles::mode[alternate][split].
        1 << (2 * u32::from(self.alternate) + u32::from(self.split))
    }

    fn name(self, interior: bool) -> &'static str {
        match (interior, self.alternate, self.split) {
            (true, false, false) => "radix",
            (true, true, false) => "counting",
            (false, false, false) => "endpoint",
            (false, true, false) => "endpoint_claim",
            (true, false, true) => "radix_split",
            (true, true, true) => "counting_split",
            (false, false, true) => "endpoint_split",
            (false, true, true) => "endpoint_claim_split",
        }
    }

    fn geometry(self, profiles: &Profiles) -> Geometry {
        profiles.mode[self.alternate as usize][self.split as usize]
    }
}

#[derive(Default)]
struct RegisterStats {
    launches: [[u64; 2]; 2],
    last_profiles: Option<Profiles>,
    setup_calls: u64,
    setup_ns: u64,
    setup_offer: Option<serde_json::Value>,
    comparisons: u64,
    promotions: u64,
    last_decision: Option<serde_json::Value>,
}

impl RegisterStats {
    fn report(&self, interior: bool) -> serde_json::Value {
        let mut modes = serde_json::Map::new();
        for alternate in [false, true] {
            for split in [false, true] {
                let mode = Mode { alternate, split };
                let kernel = self
                    .last_profiles
                    .as_ref()
                    .map(|p| mode.geometry(p))
                    .filter(|g| g.threads != 0)
                    .map(Geometry::record);
                modes.insert(
                    mode.name(interior).into(),
                    serde_json::json!({
                        "launches": self.launches[alternate as usize][split as usize],
                        "last_inspected_shape": kernel,
                    }),
                );
            }
        }
        serde_json::json!({
            "modes": modes, "profile_queries": self.setup_calls, "last_profile_offer": self.setup_offer,
            "setup_including_productive_submission_ns": self.setup_ns,
            "crossovers": self.comparisons, "promotions": self.promotions,
            "last_comparison": self.last_decision,
        })
    }
}

#[derive(Default)]
struct PartitionStats {
    last_full: PartitionInfo,
    radix: Geometry,
    counting: Geometry,
    radix_calls: u64,
    counting_calls: u64,
    no_workspace: u64,
}

impl PartitionStats {
    fn record(&mut self, info: PartitionInfo, shape: Geometry, full: bool) {
        if full {
            self.last_full = info;
        }
        if info.eligible == 0 {
            self.no_workspace += 1;
        }
        if info.active != 0 {
            self.counting = shape;
            self.counting_calls += 1;
        } else {
            self.radix = shape;
            self.radix_calls += 1;
        }
    }

    fn report(&self, trial: &Delivery) -> serde_json::Value {
        serde_json::json!({
            "scope": "product_queues_with_interior_buckets",
            "radix_launches": self.radix_calls, "radix_last": self.radix.record(),
            "counting_launches": self.counting_calls, "counting_last": self.counting.record(),
            "workspace_fallbacks": self.no_workspace,
            "last_full_tiles_per_label": self.last_full.tiles, "cells": self.last_full.cells,
            "required_bytes": self.last_full.scan_bytes,
            "available_bytes": self.last_full.available_bytes,
            "crossovers": trial.comparisons, "promotions": trial.promotions,
            "last_offer": trial.offer, "last_comparison": trial.decision,
        })
    }
}

#[derive(Default)]
struct Widths {
    active: Vec<u32>,
    collected: bool,
    pending: Vec<u32>,
    incumbent: u32,
    challenger: u32,
    tested: Vec<u32>,
}

impl Widths {
    // Rank every valid, distinct granularity. Occupancy prices parallel
    // supply; a tie prefers more independently schedulable CTAs. Lower
    // supply is not a correctness exclusion.
    fn rank(&mut self, g: Geometry, parents: u32) {
        let mut choices = Vec::new();
        for (i, &per_sm) in self.active.iter().enumerate() {
            let warps = i as u32 + 1;
            let t = warps * g.warp;
            // Idle lanes reduce useful supply below, but do not make a
            // launch illegal. The compiled kernel's residency is decisive.
            if per_sm == 0 || t == g.compact {
                continue;
            }
            let blocks = (1 + (parents - 1) / t).min(g.max_grid);
            let lanes = (u64::from(blocks).min(u64::from(g.sm) * u64::from(per_sm)) * u64::from(t))
                .min(u64::from(parents));
            choices.push((lanes, g.sm.min(blocks), std::cmp::Reverse(t)));
        }
        choices.sort_unstable();
        self.pending = choices.into_iter().map(|x| x.2 .0).collect();
        self.incumbent = g.compact;
        self.collected = true;
    }

    fn prepare(&mut self, scheduled: bool, full: bool, cross: bool) -> Schedule {
        let request = scheduled && full && !self.collected && !self.active.is_empty();
        Schedule {
            active: if request {
                self.active.as_mut_ptr()
            } else {
                std::ptr::null_mut()
            },
            capacity: if request { self.active.len() as u32 } else { 0 },
            threads: if !full {
                0
            } else if cross {
                self.challenger
            } else {
                self.incumbent
            },
        }
    }

    fn accept(
        &mut self,
        g: Geometry,
        full: bool,
        parents: u32,
        schedule: Option<Schedule>,
    ) -> Result<()> {
        if !full || self.collected {
            return Ok(());
        }
        match schedule {
            Some(plan) if plan.capacity != 0 => {
                if plan.capacity != g.max_threads / g.warp || g.threads != g.compact {
                    return Err("SEGMENT_PACKET_ENDPOINT_PROFILE_CHANGED".into());
                }
                self.rank(g, parents);
            }
            Some(_) => self.active.resize((g.max_threads / g.warp) as usize, 0),
            None => {
                self.incumbent = g.compact;
                if g.wide != g.compact {
                    self.pending.push(g.wide);
                }
                self.collected = true;
            }
        }
        Ok(())
    }
}

impl Round {
    fn update_downside(&mut self, promoted: bool) {
        if promoted {
            self.loss_ns = 0;
            self.loss_pairs = 0;
        } else if !self.cross.contains(&0) {
            let [a, b, c, d] = self.cross;
            self.loss_ns += u128::from(b.saturating_sub(a)) + u128::from(c.saturating_sub(d));
            self.loss_pairs += 1;
        }
    }

    fn propose(&mut self, available: u64, extra: u64) {
        self.phase = Phase::Fixed;
        self.issued = 0;
        let planned = CROSS.len() as u64;
        let deploy = available.saturating_sub(planned + extra);
        let cost = self.record_ns.saturating_mul(planned);
        // Two sensitivity models, no prior odds. The original endpoint
        // model prices an unseen width. Under exchangeable paired losses
        // against this incumbent, the Bayesian bootstrap predictive mean
        // is the average positive loss per ABBA experiment. Use the larger
        // risk, never add the same opportunity cost twice.
        let (gain, _) = offer(self.control, deploy, cost);
        let observed = if self.loss_pairs == 0 {
            0.0
        } else {
            self.loss_ns as f64 / self.loss_pairs as f64
        };
        if passes(self.control, deploy, cost) && gain > cost as f64 + observed {
            if let Some(candidate) = self.widths.pending.pop() {
                self.widths.challenger = candidate;
                self.phase = Phase::Cross;
            }
        }
    }
}

#[derive(Default)]
struct Round {
    phase: Phase,
    issued: usize,
    span: [u64; SUPPORT],
    control: [u64; SUPPORT],
    cross: [u64; CROSS.len()],
    record_ns: u64,
    widths: Widths,
    loss_ns: u128,
    loss_pairs: u32,
    verify_selection: bool,
}

struct Pending {
    index: usize,
    start: Instant,
    host_cost: u64,
    geometry: Geometry,
    work: u32,
    partitioned: bool,
    split: bool,
}

#[derive(Default)]
struct State {
    round: Round,
    timers: [Option<RouteTiming>; 2],
    pending: [Option<Pending>; 2],
    delivery: Delivery,
    partition: PartitionStats,
    calls: std::collections::BTreeMap<u32, u64>,
    observed: u64,
    comparisons: u64,
    promotions: u64,
    restarts: u64,
    last: Geometry,
    decision: Option<serde_json::Value>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Claim {
    pub(super) visited: *mut u64,
    pub(super) frontier: *mut u64,
    pub(super) accepted: *mut u32,
    pub(super) banks: u32,
    pub(super) rank: u32,
}
const _: [(); 32] = [(); std::mem::size_of::<Claim>()];

type ClaimLaunch = unsafe extern "C" fn(
    *const DenseProductRankArgs,
    *const u64,
    u32,
    *mut c_void,
    usize,
    u32,
    *mut c_void,
    u32,
    *mut Geometry,
    *const Claim,
) -> i32;

#[derive(Default)]
struct Handling {
    source: SourcePhase,
    phase: Phase,
    issued: usize,
    span: [u64; SUPPORT],
    downside_ns: u64,
    clocks: u64,
    capture_ns: u64,
    retire_ns: u64,
    review_ns: u64,
    latency_ns: u64,
    local_control: u64,
    issued_tiles: u64,
    window: Window<Traffic>,
    phase_input: Option<Traffic>,
    selected: Mode,
    challenger: Mode,
    profiles: Option<Profiles>,
    inspectable: bool,
    inspect_mask: u32,
    claim_pending: bool,
    alternate_legal: bool,
    submit_ns: u64,
    tried: [[bool; 2]; 2],
    workers: [[u32; 2]; 2],
    unavailable: bool,
    slot: [Mode; 2],
    pending: [Option<Stamp>; 2],
}

impl Handling {
    fn monitoring_cost(&self) -> u64 {
        // Deployment uses a read-only queue/window check. Price the
        // extra check with a measured full capture of those same fields.
        if self.selected == Mode::default() {
            self.capture_ns
        } else {
            0
        }
    }

    fn target(&self) -> usize {
        match self.phase {
            Phase::Host => SUPPORT,
            Phase::Control => 1, // One in-band profile request.
            Phase::Cross => CROSS.len(),
            Phase::Fixed => 0,
        }
    }

    fn work(&mut self, info: PartitionInfo, product: &DenseProductRankArgs, warp: u32) {
        let parents = product.base.parents;
        for alternate in [false, true] {
            let active = if alternate && info.eligible != 0 {
                parents.min(info.tiles.saturating_mul(warp))
            } else {
                parents
            };
            // Checked on entry by the producer: parents * generators < INT_MAX.
            self.workers[alternate as usize] = [active, active.saturating_mul(product.generators)];
        }
    }

    fn inspect(&mut self, profiles: Profiles, submitted: u64) {
        let saved = self.profiles.get_or_insert_with(Profiles::default);
        saved.mode[0][0] = profiles.mode[0][0];
        for alternate in [false, true] {
            for split in [false, true] {
                let mode = Mode { alternate, split };
                if self.inspect_mask & mode.bit() == 0 {
                    continue;
                }
                let g = mode.geometry(&profiles);
                saved.mode[alternate as usize][split as usize] = g;
                // Unqueried, unavailable and previously compared are distinct.
                // Only an explicit negative receipt makes a kernel unavailable.
                if g.threads == 0 {
                    self.tried[alternate as usize][split as usize] = true;
                }
            }
        }
        let queries = u64::from(self.inspect_mask.count_ones());
        if queries != 0 {
            // Inclusive host cost per queried kernel, not a throughput estimate.
            self.submit_ns = self.submit_ns.max(submitted.div_ceil(queries));
        }
        self.inspect_mask = 0;
    }

    fn publication(&self, mode: Mode, interior: bool, join_ns: u64) -> u64 {
        if !interior && mode.alternate && !self.selected.alternate && !self.claim_pending {
            join_ns
        } else {
            0
        }
    }

    fn unseen(&self, interior: bool, join_ns: u64) -> Vec<(Mode, u64)> {
        let mut modes = Vec::new();
        for alternate in [false, true] {
            for split in [false, true] {
                let m = Mode { alternate, split };
                if m == Mode::default()
                    || (alternate && !self.alternate_legal)
                    || self.tried[alternate as usize][split as usize]
                    || self
                        .profiles
                        .as_ref()
                        .is_some_and(|p| m.geometry(p).threads != 0)
                {
                    continue;
                }
                modes.push((m, self.publication(m, interior, join_ns)));
            }
        }
        // Before a profile exists, use productive work exposed by each
        // mapping to order equally priced queries. It does not predict time.
        modes.sort_by_key(|&(m, cost)| {
            (
                cost,
                std::cmp::Reverse(self.workers[m.alternate as usize][m.split as usize]),
            )
        });
        modes
    }

    // No target-time conversion from occupancy or register counts.
    // They break an acquisition tie between equally priced unmeasured
    // modes. Every resident option remains eligible for a later comparison.
    fn candidate(&self, interior: bool, join_ns: u64) -> Option<(Mode, u64)> {
        let mut candidates = Vec::new();
        for alternate in [false, true] {
            for split in [false, true] {
                let mode = Mode { alternate, split };
                if mode == Mode::default() || self.tried[alternate as usize][split as usize] {
                    continue;
                }
                let g = if let Some(profiles) = &self.profiles {
                    let g = mode.geometry(profiles);
                    if g.threads == 0 {
                        continue;
                    }
                    g
                } else {
                    // V1 libraries have just the original delivery crossover.
                    if self.inspectable || split || !self.alternate_legal || self.submit_ns == 0 {
                        continue;
                    }
                    Geometry::default()
                };
                let needs_claim = !interior && alternate;
                if needs_claim && self.local_control == 0 && self.profiles.is_none() {
                    continue;
                }
                let setup = if self.profiles.is_none() {
                    self.submit_ns
                } else {
                    0
                };
                let extra = self
                    .publication(mode, interior, join_ns)
                    .saturating_add(setup);
                let workers = self.workers[alternate as usize][split as usize];
                let blocks = u64::from(g.blocks).min(u64::from(g.sm) * u64::from(g.compact_active));
                let lanes = (blocks * u64::from(g.threads)).min(u64::from(workers));
                let key = (
                    std::cmp::Reverse(extra),
                    lanes,
                    g.sm.min(g.blocks),
                    std::cmp::Reverse(g.local_bytes),
                    std::cmp::Reverse(g.regs),
                );
                candidates.push((key, mode, extra));
            }
        }
        candidates
            .into_iter()
            .max_by_key(|x| x.0)
            .map(|(_, mode, cost)| (mode, cost))
    }
}

#[derive(Default)]
struct Delivery {
    round: Handling,
    tiles: u64,
    local: u64,
    winners: u64,
    comparisons: u64,
    promotions: u64,
    decision: Option<serde_json::Value>,
    join_ns: u64,
    offer: Option<serde_json::Value>,
    registers: RegisterStats,
    retired_samples: u64,
    deferred_samples: u64,
    unresolved: u64,
    changed_phase: u64,
}

impl Delivery {
    // Each slot stores the issued choice. An eager successor never changes
    // meaning when a comparison retires before its metadata becomes ready.
    fn start(&mut self, slot: usize, eligible: bool, calibration: bool) -> (Mode, bool) {
        let r = &mut self.round;
        r.slot[slot] = Mode::default();
        if !eligible {
            return (Mode::default(), calibration);
        }
        let n = r.target();
        if n != 0 && !calibration {
            r.issued_tiles += 1;
        }
        let blocked = n != 0;
        if !calibration && r.issued < n {
            let i = r.issued;
            let stamp = Instant::now();
            r.pending[slot] = Some(Stamp {
                start: stamp,
                issue: r.issued_tiles,
            });
            r.slot[slot] = if r.phase == Phase::Cross && CROSS[i] {
                r.challenger
            } else {
                r.selected
            };
            r.issued += 1;
            r.clocks = r.clocks.max(elapsed(stamp));
        } else {
            r.slot[slot] = r.selected;
        }
        (r.slot[slot], calibration || blocked)
    }

    fn propose(&mut self, available: u64, interior: bool) {
        let r = &mut self.round;
        r.phase = Phase::Fixed;
        r.issued = 0;
        let n = CROSS.len() as u64;
        // Proposals happen at the next free issue point. 'available'
        // already excludes prefetched and reserved calibration tiles.
        let lag = r.window.lag;
        let deploy = available.saturating_sub(n.saturating_add(lag));
        let per_observation = r
            .clocks
            .saturating_mul(2)
            .saturating_add(r.capture_ns)
            .saturating_add(r.retire_ns);
        let clocks = per_observation
            .saturating_mul(n)
            .saturating_add(r.review_ns);
        // The bank publication is only observed after this layer ends.
        // Keep it in diagnostics. Price a new publication with the
        // current range's measured issue-to-completion envelope.
        let join = r.latency_ns.max(r.span[0]).max(r.span[1]);
        let candidate = r.candidate(interior, join);
        let review = r.monitoring_cost();
        if r.inspectable && candidate.is_none() {
            let unseen = r.unseen(interior, join);
            if unseen.is_empty() {
                return;
            }
            // The first deployment alone has to pay for collecting the
            // ranking data. If a complete table is too costly, collect only
            // affordable entries. Every deferred mode can be priced again
            // after the current comparison changes the evidence and horizon.
            let after_inspect = deploy.saturating_sub(1u64.saturating_add(lag));
            let fixed = clocks
                .saturating_add(per_observation)
                .saturating_add(unseen[0].1);
            let mut mask = 0;
            let mut cost = fixed.saturating_add(r.submit_ns);
            for (mode, _) in &unseen {
                let next = mask | mode.bit();
                let quotation =
                    fixed.saturating_add(r.submit_ns.saturating_mul(u64::from(next.count_ones())));
                let (benefit, price) =
                    delivery_offer(r.span, r.downside_ns, after_inspect, quotation, review);
                if r.submit_ns == 0 || r.span.contains(&0) || benefit <= price {
                    break;
                }
                mask = next;
                cost = quotation;
            }
            let (gain, charge) = delivery_offer(r.span, r.downside_ns, after_inspect, cost, review);
            self.registers.setup_offer = Some(serde_json::json!({
                "scope":"profile_then_compare", "control_ns":r.span,
                "source":r.source, "deployment_review_ns":review,"downside_ns":r.downside_ns,
                "completion_lag_tiles":lag, "observation_ns":per_observation,
                "max_submission_per_kernel_ns":r.submit_ns,
                "unseen_kernels":unseen.len(), "requested_mask":mask,
                "additional_kernels":mask.count_ones(),
                "deployable_full_tiles":after_inspect,"expected_gain_ns":gain,
                "expected_charge_ns":charge,"approved":mask != 0,
            }));
            if mask != 0 {
                r.inspect_mask = mask;
                r.phase = Phase::Control;
            }
            return;
        }
        let Some((candidate, extra)) = candidate else {
            return;
        };
        let cost = clocks.saturating_add(extra);
        let (gain, charge) = delivery_offer(r.span, r.downside_ns, deploy, cost, review);
        let approved = !r.span.contains(&0) && gain > charge;
        self.offer = Some(serde_json::json!({
            "model": "empirical_service_endpoints", "control_ns": r.span,
            "source":r.source, "deployment_review_ns":review,"downside_ns":r.downside_ns,
            "completion_lag_tiles":lag,"observation_ns":per_observation,
            "publication_scenario_ns":join,
            "incumbent": r.selected.name(interior), "challenger": candidate.name(interior),
            "deployable_full_tiles": deploy, "expected_gain_ns": gain,
            "expected_charge_ns": charge, "approved": approved,
        }));
        if approved {
            r.challenger = candidate;
            r.tried[candidate.alternate as usize][candidate.split as usize] = true;
            r.phase = Phase::Cross;
        }
    }

    fn collect(&mut self) {
        let r = &mut self.round;
        if let Some(n) = r.window.collect(r.issued_tiles) {
            self.retired_samples += n;
        } else {
            // A local-only tile can be completely hidden behind a
            // preceding TX. Its zero exposed time is not a measurement.
            self.unresolved += 1;
            r.phase = Phase::Fixed;
            r.pending = [None, None];
        }
    }

    fn delivered(
        &mut self,
        slot: usize,
        local: u64,
        winners: u32,
        packet_ends: &[u32],
        spans: &[super::RouteSpan],
        last: Option<PacketId>,
        interior: bool,
    ) {
        let r = &mut self.round;
        if r.slot[slot].alternate {
            self.tiles += 1;
            self.local += local;
            self.winners += u64::from(winners);
            r.claim_pending |= !interior && winners != 0;
        }
        let Some(stamp) = r.pending[slot].take() else {
            return;
        };
        let at = Instant::now();
        if r.phase == Phase::Host {
            r.local_control += local;
        }
        let work = Traffic::capture(packet_ends, spans.iter().map(|s| (s.queue, s.rows)));
        r.window.delivered(stamp, work, last, at);
        self.deferred_samples += u64::from(last.is_some());
        self.collect();
        self.round.capture_ns = self.round.capture_ns.max(elapsed(at));
    }

    fn retired(&mut self, id: PacketId) {
        let Some(at) = self.round.window.retired(id) else {
            return;
        };
        self.collect();
        self.round.retire_ns = self.round.retire_ns.max(elapsed(at));
    }

    fn review(&mut self, available: u64, interior: bool) {
        let r = &mut self.round;
        let target = r.target();
        if target == 0 || r.window.samples.len() != target {
            return;
        }
        let at = Instant::now();
        let samples = std::mem::take(&mut r.window.samples);
        let reference = r.phase_input.as_ref().unwrap_or(&samples[0].work);
        if !samples.iter().all(|s| reference.same_phase(&s.work)) {
            // Every already queued slot retains its original interpretation.
            // Never carry a timing gain across different sets of queues.
            self.changed_phase += 1;
            r.selected = Mode::default();
            r.phase = Phase::Fixed;
            return;
        }
        if r.phase != Phase::Control {
            for s in &samples {
                r.latency_ns = r.latency_ns.max(s.elapsed);
            }
        }
        if r.phase == Phase::Host {
            (r.span, r.downside_ns) = Sample::support(&samples[0], &samples[1]);
            r.phase_input = samples.into_iter().next().map(|s| s.work);
        } else if r.phase == Phase::Cross {
            let [a, b, c, d] = samples.as_slice() else {
                unreachable!()
            };
            let old = r.selected;
            let next = r.challenger;
            let review = r.monitoring_cost();
            let promote = available != 0 && b.wins_over(a, review) && c.wins_over(d, review);
            if promote {
                r.selected = next;
            }
            let evidence = serde_json::json!({
                "scope":"same_range_source_delivery_and_last_local_tx",
                "source": r.source, "deployment_review_ns":review,"downside_ns":r.downside_ns,
                "control_ns":r.span, "abba_ns":[a.elapsed,b.elapsed,c.elapsed,d.elapsed],
                "service_ns":[a.service,b.service,c.service,d.service],
                "completion_lag_tiles":r.window.lag,
                "incumbent": old.name(interior), "challenger": next.name(interior),
                "winner":r.selected.name(interior), "selected_split": r.selected.split,
                "selected_counting":interior && r.selected.alternate,
                "selected_direct":!interior && r.selected.alternate,
                "remaining_unissued_full_tiles":available,
            });
            if old.alternate != next.alternate {
                self.comparisons += 1;
                self.promotions += u64::from(promote);
                self.decision = Some(evidence.clone());
            }
            if old.split != next.split {
                self.registers.comparisons += 1;
                self.registers.promotions += u64::from(promote);
                self.registers.last_decision = Some(evidence);
            }
            (r.span, r.downside_ns) = if promote {
                Sample::support(b, c)
            } else {
                Sample::support(a, d)
            };
        }
        r.review_ns = r.review_ns.max(elapsed(at));
        self.propose(available, interior);
    }
}

pub(super) struct Dispatch {
    launch: Launch,
    schedule: Option<ScheduleLaunch>,
    claim: Option<ClaimLaunch>,
    partition: Option<PartitionLaunch>,
    register: Option<RegisterLaunch>,
    state: RefCell<State>,
}

fn elapsed(start: Instant) -> u64 {
    start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64
}

// Exchangeable empirical timing sensitivity, applied separately to host
// readiness and GPU time. Bootstrap the two observed endpoints. Each has
// one observation, hence the slow fraction is Beta(1,1). In two new tiles
// each arm sees 0,1,2 slow events with probability 1/3 each. Both orders
// strictly favor B only in (2,0), with posterior mean gap span/2. Thus
// the value of this decision per deployable tile is span / (3*3*2).
// Two B tiles risk positive paired loss span/4 apiece. Charge instrumentation
// and foregone speculation separately. No assumed clock noise or speedup.
fn offer(pair: [u64; SUPPORT], deploy: u64, charge: u64) -> (f64, f64) {
    let gap = pair[0].abs_diff(pair[1]) as f64;
    let outcomes = (SUPPORT + 1) as f64;
    let gain = deploy as f64 * gap / (outcomes * outcomes * SUPPORT as f64);
    let cost = charge as f64 + gap / SUPPORT as f64;
    (gain, cost)
}

fn delivery_offer(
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

fn passes(pair: [u64; SUPPORT], deploy: u64, charge: u64) -> bool {
    let (gain, cost) = offer(pair, deploy, charge);
    pair.iter().all(|&t| t != 0) && gain > cost
}

fn choose_challenger(times: [u64; CROSS.len()]) -> bool {
    let [a0, b0, b1, a1] = times;
    b0 != 0 && b1 != 0 && b0 < a0 && b1 < a1
}

impl Geometry {
    fn record(self) -> serde_json::Value {
        serde_json::json!({
            "sm": self.sm, "warp": self.warp, "max_grid": self.max_grid,
            "thread_limit": self.max_threads, "registers": self.regs,
            "shared_bytes": self.shared_bytes, "local_bytes": self.local_bytes,
            "compact": self.compact, "wide": self.wide,
            "compact_blocks_per_sm": self.compact_active,
            "wide_blocks_per_sm": self.wide_active,
            "launched_threads": self.threads, "launched_blocks": self.blocks,
        })
    }
}

impl Dispatch {
    pub(super) fn resolve(interior: bool) -> Option<Self> {
        let symbol = unsafe {
            libc::dlsym(
                libc::RTLD_DEFAULT,
                b"mgbfs_segmented_endpoint_launch_v1\0".as_ptr().cast(),
            )
        };
        let claim = unsafe {
            libc::dlsym(
                libc::RTLD_DEFAULT,
                b"mgbfs_segmented_endpoint_claim_v1\0".as_ptr().cast(),
            )
        };
        let schedule = unsafe {
            libc::dlsym(
                libc::RTLD_DEFAULT,
                b"mgbfs_segmented_endpoint_schedule_v1\0".as_ptr().cast(),
            )
        };
        let partition = if interior {
            let symbol = unsafe {
                libc::dlsym(
                    libc::RTLD_DEFAULT,
                    b"mgbfs_segmented_product_partition_v1\0".as_ptr().cast(),
                )
            };
            if symbol.is_null() {
                return None;
            }
            Some(unsafe { std::mem::transmute::<*mut c_void, PartitionLaunch>(symbol) })
        } else {
            None
        };
        let register = unsafe {
            libc::dlsym(
                libc::RTLD_DEFAULT,
                b"mgbfs_segmented_product_register_v1\0".as_ptr().cast(),
            )
        };
        (!symbol.is_null()).then(|| Self {
            register: (!register.is_null())
                .then(|| unsafe { std::mem::transmute::<*mut c_void, RegisterLaunch>(register) }),
            partition,
            schedule: (!schedule.is_null())
                .then(|| unsafe { std::mem::transmute::<*mut c_void, ScheduleLaunch>(schedule) }),
            claim: (!interior && !claim.is_null())
                .then(|| unsafe { std::mem::transmute::<*mut c_void, ClaimLaunch>(claim) }),
            launch: unsafe { std::mem::transmute::<*mut c_void, Launch>(symbol) },
            state: RefCell::default(),
        })
    }

    fn scheduled(&self) -> bool {
        self.register.is_some() || self.schedule.is_some() || self.partition.is_some()
    }

    pub(super) fn reset(&self, source: SourcePhase, retry: bool) {
        let mut s = self.state.borrow_mut();
        s.pending = [None, None];
        s.round = Round {
            phase: Phase::Host,
            ..Round::default()
        };
        s.delivery.round = Handling {
            source,
            phase: Phase::Host,
            inspectable: self.register.is_some(),
            ..Handling::default()
        };
        s.restarts += u64::from(retry);
    }

    pub(super) fn trace_packets(&self, slot: usize) -> bool {
        let s = self.state.borrow();
        let r = &s.delivery.round;
        r.pending[slot].is_some() || (r.slot[slot] != Mode::default() && r.phase_input.is_some())
    }

    // During an active comparison there is no single unfiltered control
    // to price against the distinct filtered radix ABI. An untouched host
    // phase is possible when this range cannot make a private owner claim.
    pub(super) fn incumbent(&self) -> Option<(&'static str, Option<u32>)> {
        let s = self.state.borrow();
        let d = &s.delivery.round;
        if s.round.phase != Phase::Fixed
            || s.round.verify_selection
            || !(d.phase == Phase::Fixed || (d.phase == Phase::Host && d.issued == 0))
        {
            return None;
        }
        let route = d.selected.name(self.partition.is_some());
        Some((route, Some(s.round.widths.incumbent)))
    }

    pub(super) fn claimed(&self, slot: usize) -> bool {
        self.partition.is_none() && self.state.borrow().delivery.round.slot[slot].alternate
    }

    pub(super) fn delivered(
        &self,
        slot: usize,
        local: u64,
        winners: u32,
        packet_ends: &[u32],
        spans: &[super::RouteSpan],
        last: Option<PacketId>,
    ) -> bool {
        let mut s = self.state.borrow_mut();
        let r = &s.delivery.round;
        let changed = r.pending[slot].is_none()
            && r.slot[slot] != Mode::default()
            && r.phase_input
                .as_ref()
                .is_some_and(|p| !p.matches(packet_ends, spans.iter().map(|span| span.queue)));
        s.delivery.delivered(
            slot,
            local,
            winners,
            packet_ends,
            spans,
            last,
            self.partition.is_some(),
        );
        if changed {
            // A prefetch may already have claimed its local rows. Preserve
            // the issued mode bits until its count-checked delivery while
            // dropping all timing data from the previous traffic pattern.
            let r = &s.delivery.round;
            s.delivery.round = Handling {
                source: r.source,
                slot: r.slot,
                claim_pending: r.claim_pending,
                phase: Phase::Host,
                inspectable: self.register.is_some(),
                ..Handling::default()
            };
            s.pending = [None, None];
            s.round = Round {
                phase: Phase::Host,
                ..Round::default()
            };
            s.delivery.changed_phase += 1;
        }
        changed
    }

    pub(super) fn retired(&self, id: PacketId) {
        self.state.borrow_mut().delivery.retired(id);
    }

    pub(super) fn note_publication(&self, started: Instant) {
        self.state.borrow_mut().delivery.join_ns = elapsed(started);
    }

    pub(super) fn report(&self) -> serde_json::Value {
        let s = self.state.borrow();
        let mut report = serde_json::json!({
            "launches_by_threads": s.calls, "full_profile": self.scheduled(),
            "source_measurements": {
                "end":"delivery_and_last_local_tx", "remote_finish_observed":false,
                "observed":s.delivery.retired_samples,
                "deferred":s.delivery.deferred_samples,
                "hidden_or_unresolved":s.delivery.unresolved,
                "phase_changes":s.delivery.changed_phase,
            },
            "gpu_observations": s.observed, "crossovers": s.comparisons,
            "promotions": s.promotions, "retries": s.restarts,
            "last_launch": s.last.record(), "last_comparison": s.decision,
            "direct": {
                "available": self.claim.is_some(), "tiles": s.delivery.tiles,
                "local_rows": s.delivery.local, "winners": s.delivery.winners,
                "crossovers": s.delivery.comparisons, "promotions": s.delivery.promotions,
                "last_comparison": s.delivery.decision, "last_join_ns": s.delivery.join_ns,
            },
        });
        if self.partition.is_some() {
            report["direct"] = serde_json::json!({"available": false});
            report["partition"] = s.partition.report(&s.delivery);
        }
        if self.register.is_some() {
            report["registers"] = s.delivery.registers.report(self.partition.is_some());
            report["registers"]["last_offer"] = serde_json::json!(s.delivery.offer);
        }
        report
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn route(
        &self,
        product: &DenseProductRankArgs,
        ends: *const u64,
        mixed: bool,
        scratch: *mut c_void,
        bytes: usize,
        rows: u32,
        stream: &Stream,
        device: i32,
        slot: usize,
        full: u64,
        calibration: bool,
        claim: Option<Claim>,
    ) -> Result<()> {
        let mut s = self.state.borrow_mut();
        let partition = self.partition.is_some();
        let legal = if partition {
            !s.delivery.round.unavailable
        } else {
            self.claim.is_some() && claim.is_some()
        };
        let eligible = full > 0 && (legal || self.register.is_some());
        if eligible && !calibration {
            let r = &mut s.delivery.round;
            let minimum = SUPPORT + CROSS.len() + usize::from(r.inspectable);
            if r.phase == Phase::Host && r.issued == 0 && full <= minimum as u64 {
                // There cannot be any deployment after observing support,
                // a mandatory first profile and both comparison orders.
                r.phase = Phase::Fixed;
            }
            s.delivery.review(full, partition);
        }
        let inspect = full > 0
            && !calibration
            && s.delivery.round.phase == Phase::Control
            && s.delivery.round.issued == 0;
        let meter = full > 0
            && !calibration
            && (legal || s.delivery.round.inspectable)
            && s.delivery.round.phase == Phase::Host
            && s.delivery.round.issued < SUPPORT;
        let (mode, calibration) = s.delivery.start(slot, eligible, calibration);
        let alternate = mode.alternate;
        let r = &s.round;
        let n = match r.phase {
            Phase::Host | Phase::Control => SUPPORT,
            Phase::Cross => CROSS.len(),
            Phase::Fixed => 0,
        };
        let index = r.issued;
        let probing = !calibration && full > 0 && index < n;
        let cross = probing && r.phase == Phase::Cross && CROSS[index];
        let applied = full > 0 && !calibration && r.verify_selection;
        let timed = probing && r.phase != Phase::Host;
        let stamp = probing.then(Instant::now);
        let full_sample = full > 0 && !calibration;
        let schedule = s.round.widths.prepare(self.scheduled(), full_sample, cross);
        let wide = schedule.threads != 0 && schedule.threads != s.last.compact;

        if timed {
            if s.timers[slot].is_none() {
                s.timers[slot] = Some(RouteTiming::new(device)?);
            }
            s.timers[slot].as_ref().unwrap().begin.record(stream)?;
        }
        let mut host_cost = stamp.map_or(0, elapsed);
        let mut geometry = Geometry::default();
        let started = probing.then(Instant::now);
        // A change of partitioning or of local claiming starts with its own
        // resource-derived width. Width comparisons start only after that
        // decision, so no timing crosses algorithm or allocation boundaries.
        let mut info = PartitionInfo::default();
        let mut profiles = Profiles::default();
        let mut policy = RegisterPolicy {
            inspect: if inspect {
                &mut profiles
            } else {
                std::ptr::null_mut()
            },
            split: mode.split.into(),
            active: 0,
            workers: 0,
            inspect_mask: if inspect {
                s.delivery.round.inspect_mask
            } else {
                0
            },
        };
        let setup = (meter || inspect).then(Instant::now);
        let status = if let Some(register_fn) = self.register {
            let admissible = if partition || !legal {
                std::ptr::null()
            } else {
                claim
                    .as_ref()
                    .map_or(std::ptr::null(), |c| c as *const Claim)
            };
            unsafe {
                register_fn(
                    product,
                    ends,
                    mixed.into(),
                    scratch,
                    bytes,
                    rows,
                    stream.ptr,
                    &schedule,
                    &mut geometry,
                    admissible,
                    alternate.into(),
                    &mut info,
                    &mut policy,
                )
            }
        } else if let Some(partition_fn) = self.partition {
            unsafe {
                partition_fn(
                    product,
                    ends,
                    mixed.into(),
                    scratch,
                    bytes,
                    rows,
                    stream.ptr,
                    &schedule,
                    &mut geometry,
                    alternate.into(),
                    &mut info,
                )
            }
        } else if let Some(schedule_fn) = self.schedule {
            let claim_ptr: *const c_void = if alternate {
                (claim.as_ref().unwrap() as *const Claim).cast()
            } else {
                std::ptr::null()
            };
            unsafe {
                schedule_fn(
                    product,
                    ends,
                    mixed.into(),
                    scratch,
                    bytes,
                    rows,
                    stream.ptr,
                    &schedule,
                    &mut geometry,
                    claim_ptr,
                )
            }
        } else if alternate {
            unsafe {
                (self.claim.unwrap())(
                    product,
                    ends,
                    mixed.into(),
                    scratch,
                    bytes,
                    rows,
                    stream.ptr,
                    wide.into(),
                    &mut geometry,
                    &claim.unwrap(),
                )
            }
        } else {
            unsafe {
                (self.launch)(
                    product,
                    ends,
                    mixed.into(),
                    scratch,
                    bytes,
                    rows,
                    stream.ptr,
                    wide.into(),
                    &mut geometry,
                )
            }
        };
        if status != 0 {
            return Err(format!("SEGMENT_PACKET_ENDPOINT_LAUNCH_{status}"));
        }
        let submitted = setup.map_or(0, elapsed);
        if full > 0 {
            let d = &mut s.delivery.round;
            d.alternate_legal = if partition { info.eligible != 0 } else { legal };
            if meter {
                d.submit_ns = d.submit_ns.max(submitted);
                d.work(info, product, geometry.warp);
            }
        }
        let mut work = product.base.parents;
        if partition {
            if info.active != u32::from(alternate) {
                return Err("SEGMENT_PACKET_PARTITION_CHANGED".into());
            }
            if self.register.is_none() && full > 0 && info.eligible == 0 {
                // The CUDA fallback ran the exact control. Its timing
                // cannot qualify a variant that does not fit this geometry.
                s.delivery.round = Handling {
                    unavailable: true,
                    ..Handling::default()
                };
            }
            if info.active != 0 {
                work = work.min(info.tiles.saturating_mul(geometry.warp));
            }
            s.partition.record(info, geometry, full > 0);
        }
        if self.register.is_some() {
            if mode.split {
                work = work
                    .checked_mul(product.generators)
                    .ok_or("SEGMENT_PACKET_PRODUCT_WORK_OVERFLOW")?;
            }
            if policy.workers != work || policy.active != u32::from(mode.split) {
                return Err("SEGMENT_PACKET_PRODUCT_LIFETIME_MISMATCH".into());
            }
            if inspect {
                s.delivery.round.inspect(profiles, submitted);
                let collected = s.delivery.round.profiles;
                let stats = &mut s.delivery.registers;
                stats.last_profiles = collected;
                stats.setup_calls += 1;
                stats.setup_ns = stats.setup_ns.saturating_add(submitted);
            }
            s.delivery.registers.launches[mode.alternate as usize][mode.split as usize] += 1;
        }
        if schedule.threads != 0 && schedule.threads != geometry.threads {
            return Err("SEGMENT_PACKET_ENDPOINT_WIDTH_MISMATCH".into());
        }
        let supplied = self.scheduled().then_some(schedule);
        s.round
            .widths
            .accept(geometry, full_sample, work, supplied)?;
        *s.calls.entry(geometry.threads).or_default() += 1;
        s.last = geometry;
        if applied {
            if let Some(ref mut decision) = s.decision {
                decision["actual_selected_launch"] = geometry.record();
            }
            s.round.verify_selection = false;
        }
        if let Some(start) = started {
            if timed {
                let stop = Instant::now();
                s.timers[slot].as_ref().unwrap().end.record(stream)?;
                host_cost = host_cost.saturating_add(elapsed(stop));
            } else {
                // Until events exist use the measured submission as a
                // scheduling cost scenario. Include the host clock reads.
                host_cost = host_cost.saturating_add(elapsed(start));
            }
            s.round.issued += 1;
            s.pending[slot] = Some(Pending {
                index,
                start,
                host_cost,
                geometry,
                work,
                partitioned: info.active != 0,
                split: mode.split,
            });
        }
        Ok(())
    }

    // Called only after normal metadata readiness AND the produced-count check.
    // A speculative successor has already been issued and cannot benefit.
    pub(super) fn observe(
        &self,
        slot: usize,
        parents: u32,
        available: u64,
        eager: bool,
    ) -> Result<()> {
        let mut s = self.state.borrow_mut();
        let Some(p) = s.pending[slot].take() else {
            return Ok(());
        };
        if p.geometry.compact == p.geometry.wide && !self.scheduled() {
            s.round.phase = Phase::Fixed;
            s.pending = [None, None];
            return Ok(());
        }
        let phase = s.round.phase;
        let i = p.index;
        let extra = u64::from(eager);
        if phase == Phase::Host {
            let r = &mut s.round;
            r.span[i] = elapsed(p.start);
            r.record_ns = r.record_ns.max(p.host_cost);
            if i + 1 == SUPPORT {
                let planned = (SUPPORT + CROSS.len()) as u64;
                let deploy = available.saturating_sub(planned + 2 * extra);
                r.phase = if passes(r.span, deploy, r.record_ns.saturating_mul(planned)) {
                    Phase::Control
                } else {
                    Phase::Fixed
                };
                r.issued = 0;
                r.record_ns = 0;
            }
            return Ok(());
        }
        let read = Instant::now();
        let ns = s.timers[slot].as_ref().unwrap().elapsed_ns()?;
        let cost = p.host_cost.saturating_add(elapsed(read));
        s.observed += 1;
        let r = &mut s.round;
        r.record_ns = r.record_ns.max(cost);
        if phase == Phase::Control {
            r.control[i] = ns;
            if i + 1 == SUPPORT {
                r.propose(available, extra);
            }
        } else if phase == Phase::Cross {
            r.cross[i] = ns;
            if i + 1 == CROSS.len() {
                let chosen = available > 0 && choose_challenger(r.cross);
                let old = r.widths.incumbent;
                let other = r.widths.challenger;
                r.widths.tested.push(other);
                let selected = if chosen { other } else { old };
                r.update_downside(chosen);
                let evidence = serde_json::json!({
                    "scope": "same_rank_range_full_tiles",
                    "geometry": p.geometry.record(), "parents": parents,
                    "readiness_ns": r.span, "control_gpu_ns": r.control,
                    "abba_gpu_ns": r.cross, "max_observation_host_ns": r.record_ns,
                    "remaining_unissued_full_tiles": available,
                    "incumbent": old, "challenger": other,
                    "tried_in_range": r.widths.tested, "blocks_per_sm_by_warps": r.widths.active,
                    "paired_loss_ns": r.loss_ns as f64, "paired_loss_count": r.loss_pairs,
                    "chosen_threads": selected,
                    "chosen_blocks": (1 + (p.work - 1) / selected).min(p.geometry.max_grid),
                    "counting_partition": p.partitioned,
                    "split_labels": p.split,
                });
                r.widths.incumbent = selected;
                r.verify_selection = true;
                r.control = if chosen {
                    [r.cross[1], r.cross[2]]
                } else {
                    [r.cross[0], r.cross[3]]
                };
                r.propose(available, extra);
                s.comparisons += 1;
                s.promotions += u64::from(chosen);
                s.decision = Some(evidence);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delivery_waits_for_source_tx_and_never_deploys_a_hidden_win() {
        let mut d = Delivery::default();
        d.round.phase = Phase::Cross;
        d.round.challenger.split = true;
        let sample = |elapsed, service| Sample {
            work: Traffic::capture(&[1], [(0, 1), (1, 1)].into_iter()),
            elapsed,
            service,
        };
        d.round.window.samples = vec![
            sample(90, 60),
            sample(80, 40),
            sample(80, 75),
            sample(90, 60),
        ];
        d.review(1, true);
        assert!(!d.round.selected.split);
        assert_eq!(d.registers.comparisons, 1);
        d.round.phase = Phase::Host;
        d.start(0, true, false);
        d.delivered(0, 0, 0, &[1], &[], Some((5, 11)), true);
        d.retired((5, 10));
        assert!(d.round.window.samples.is_empty());
        d.retired((5, 11));
        assert_eq!(d.round.window.samples.len(), 1);
    }

    #[test]
    fn profile_price_can_admit_an_individual_query_and_reprice_the_rest() {
        let mut d = Delivery::default();
        d.round.inspectable = true;
        d.round.alternate_legal = true;
        d.round.span = [100, 118];
        d.round.workers = [[64, 1024], [32, 512]];
        d.round.submit_ns = 100;
        d.propose(100, true);
        assert!(d.round.phase == Phase::Fixed && d.round.inspect_mask == 0);

        d.round.submit_ns = 50;
        d.propose(100, true);
        let first = Mode {
            alternate: false,
            split: true,
        };
        assert!(d.round.phase == Phase::Control && d.round.inspect_mask == first.bit());
        let mut profiles = Profiles::default();
        profiles.mode[0][1].threads = 32;
        d.round.inspect(profiles, 50);
        d.propose(99, true);
        assert!(d.round.phase == Phase::Cross && d.round.challenger == first);
        // New unissued work and timings can pay for both deferred profiles.
        d.round.span = [100, 154];
        d.propose(95, true);
        assert!(d.round.phase == Phase::Control);
        assert_eq!(d.round.inspect_mask.count_ones(), 2);
        assert_eq!(d.round.inspect_mask & first.bit(), 0);

        // Legacy launchers must price a cold submission too.
        let mut legacy = Delivery::default();
        legacy.round.alternate_legal = true;
        legacy.round.span = [100, 118];
        legacy.round.submit_ns = 100;
        legacy.propose(100, true);
        assert!(legacy.round.phase == Phase::Fixed);
        legacy.round.submit_ns = 50;
        legacy.propose(100, true);
        assert!(legacy.round.phase == Phase::Cross && legacy.round.challenger.alternate);
    }

    #[test]
    fn split_lifetime_remains_eligible_without_partition_scratch() {
        let g = Geometry {
            sm: 2,
            compact_active: 2,
            threads: 64,
            blocks: 4,
            ..Geometry::default()
        };
        let mut d = Delivery::default();
        d.round.span = [100, 118];
        d.round.profiles = Some(Profiles {
            mode: [[g, Geometry { regs: 42, ..g }], [Geometry::default(); 2]],
        });
        d.round.workers = [[64, 1024], [0, 0]];
        d.propose(100, true);
        assert!(d.round.phase == Phase::Cross);
        assert!(!d.round.challenger.alternate && d.round.challenger.split);
        d.start(0, true, false);
        d.start(1, true, false);
        assert!(!d.round.slot[0].split && d.round.slot[1].split);
        assert!(d.round.candidate(true, 0).is_none());
    }

    #[test]
    fn hardware_table_keeps_intermediate_widths_and_reprices_the_next_pair() {
        let g = Geometry {
            sm: 2,
            warp: 32,
            max_grid: u32::MAX,
            compact: 32,
            ..Geometry::default()
        };
        let mut round = Round::default();
        round.widths.active = vec![12, 6, 4, 3, 0, 1];
        round.widths.rank(g, 4096);
        assert_eq!(round.widths.pending, [192, 128, 96, 64]);
        round.control = [20, 110];
        round.propose(100, 1);
        assert_eq!(round.widths.challenger, 64);
        round.propose(CROSS.len() as u64 + 1, 1);
        assert!(round.phase == Phase::Fixed);
        assert_eq!(round.widths.pending, [192, 128, 96]);
    }

    #[test]
    fn measured_width_losses_can_stop_a_cross_and_expire_on_promotion() {
        let g = Geometry {
            sm: 2,
            warp: 32,
            max_grid: u32::MAX,
            compact: 32,
            ..Geometry::default()
        };
        let mut round = Round::default();
        round.widths.active = vec![4, 2, 0, 1];
        round.widths.rank(g, 1);
        assert_eq!(round.widths.pending, [128, 64]);
        round.control = [100, 118];
        round.cross = [100, 200, 218, 118];
        round.update_downside(false);
        // One ns per deployable tile against two observed 100 ns losses.
        let horizon = CROSS.len() as u64 + 200;
        round.propose(horizon, 0);
        assert!(round.phase == Phase::Fixed);
        round.propose(horizon + 1, 0);
        assert!(round.phase == Phase::Cross);
        round.update_downside(true);
        round.propose(horizon, 0);
        assert_eq!(round.widths.challenger, 128);
    }

    #[test]
    fn observation_value_pays_for_both_orders_and_the_unissued_horizon() {
        let pair = [100, 118];
        // One ns per future tile, nine ns expected opportunity cost.
        assert!(!passes(pair, 16, 7));
        assert!(passes(pair, 17, 7));
        assert!(!passes([100, 100], u64::MAX, 0));
        assert!(!passes([0, 100], u64::MAX, 0));
    }

    #[test]
    fn neither_monotone_drift_nor_one_outlier_changes_the_fallback() {
        assert!(!choose_challenger([8, 7, 6, 5]));
        assert!(!choose_challenger([5, 6, 7, 8]));
        assert!(!choose_challenger([9, 1, 8, 7]));
        assert!(choose_challenger([9, 8, 5, 7]));
    }
}
