//! Per-rank endpoint launch decisions on useful, count-checked tiles.
//! A range belongs to one layer, producer, program, owner and batch.
//! No performance evidence crosses a range, retry or sender-filter trial.
use super::{c_void, DenseProductRankArgs, Instant, Result, RouteTiming, Stream};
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
pub(super) const CROSS: [bool; 4] = [false, true, true, false];
pub(super) const SUPPORT: usize = 2;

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

#[derive(Default)]
struct Widths {
    geometry: Geometry,
    parents: u32,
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
        self.geometry = g;
        self.parents = parents;
        let mut choices = Vec::new();
        let useful_warps = 1 + (parents - 1) / g.warp;
        for (i, &per_sm) in self.active.iter().enumerate() {
            let warps = i as u32 + 1;
            let t = warps * g.warp;
            if per_sm == 0 || warps > useful_warps || t == g.compact {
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
                self.geometry = g;
                self.parents = parents;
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

// A stable time for the incumbent does not identify the effect of a
// different granularity. For the same work, consider nonnegative cost
// shares for unchanged work, issued blocks, residency waves, and serial
// warps within one block. The mixture's time ratio lies between the
// extreme resource ratios. This is a scenario model, not a hardware bound.
#[derive(Clone, Copy, serde::Serialize)]
pub(super) struct Price {
    min_ratio: f64,
    max_ratio: f64,
    deploy: u64,
    observation_ns: u64,
    skip_regret_ns: f64,
    probe_regret_ns: f64,
}

impl Price {
    pub(super) fn worthwhile(self) -> bool {
        self.skip_regret_ns > self.probe_regret_ns
    }
}

// Shared Bayesian bootstrap on the two control observations. For a
// conditional speed ratio r, B takes r times a draw from that support.
// Require BOTH crossed orders to win. At r<1 a miss in either pair needs
// A=fast and B=slow. At r>1 a false promotion needs exactly the opposite
// in both pairs. The probability of a specified mixed pair is E[p(1-p)]
// and that of two is E[p²(1-p)²], p ~ Beta(1,1) from the two observations.
// These events add equal fast and slow counts, preserving the future mean.
// With no odds over bottlenecks, minimize worst posterior expected regret.
pub(super) fn price_cross(
    pair: [u64; SUPPORT],
    deploy: u64,
    observation_ns: u64,
    low: f64,
    high: f64,
) -> Option<Price> {
    let fast = pair[0].min(pair[1]) as f64;
    let slow = pair[0].max(pair[1]) as f64;
    if fast == 0.0 || low <= 0.0 || low >= 1.0 || high < 1.0 || deploy == 0 {
        return None;
    }
    let mean = (fast + slow) / SUPPORT as f64;
    let opposite = 1.0 / 2.0 * 1.0 / 3.0;
    let both = opposite * 2.0 / 4.0 * 2.0 / 5.0;
    let power = if low * slow < fast {
        1.0
    } else {
        1.0 - 2.0 * opposite + both
    };
    let loss = high - 1.0;
    let challenger_tiles = CROSS.iter().filter(|&&b| b).count() as f64;
    let risk = challenger_tiles * loss;
    // Supremum across the two adverse endpoints: when r >= slow/fast
    // the two strict wins are impossible, however costly the trial.
    let mistake = loss.min(slow / fast - 1.0);
    let adverse = risk.max((challenger_tiles + deploy as f64 * both) * mistake);
    Some(Price {
        min_ratio: low,
        max_ratio: high,
        deploy,
        observation_ns,
        // Challenger tiles perform useful work during the comparison.
        skip_regret_ns: (mean * (deploy as f64 * power + challenger_tiles) * (1.0 - low)
            - observation_ns as f64)
            .max(0.0),
        probe_regret_ns: observation_ns as f64 + mean * adverse,
    })
}

impl Widths {
    fn resources(&self, t: u32) -> Option<[f64; 3]> {
        let g = self.geometry;
        if t == 0 || g.warp == 0 || self.parents == 0 {
            return None;
        }
        let active = if let Some(&n) = self.active.get((t / g.warp - 1) as usize) {
            n
        } else if t == g.compact {
            g.compact_active
        } else if t == g.wide {
            g.wide_active
        } else {
            return None;
        };
        let grid = self.parents.div_ceil(t).min(g.max_grid);
        let concurrent = u64::from(grid).min(u64::from(g.sm) * u64::from(active));
        if concurrent == 0 {
            return None;
        }
        let waves = u64::from(self.parents.div_ceil(t)).div_ceil(concurrent);
        Some([grid as f64, waves as f64, (t / g.warp) as f64])
    }

    fn price(&self, pair: [u64; SUPPORT], candidate: u32, deploy: u64, cost: u64) -> Option<Price> {
        let incumbent = self.resources(self.incumbent)?;
        let other = self.resources(candidate)?;
        let mut low = 1.0_f64;
        let mut high = 1.0_f64;
        for (a, b) in incumbent.into_iter().zip(other) {
            let ratio = b / a;
            low = low.min(ratio);
            high = high.max(ratio);
        }
        price_cross(pair, deploy, cost, low, high)
    }
}

impl Round {
    fn offer(&self, pair: [u64; SUPPORT], deploy: u64, cost: u64) -> Option<(usize, Price)> {
        self.widths
            .pending
            .iter()
            .enumerate()
            .rev()
            .find_map(|(i, &t)| {
                let price = self.widths.price(pair, t, deploy, cost)?;
                price.worthwhile().then_some((i, price))
            })
    }

    fn propose(&mut self, available: u64, extra: u64) {
        self.phase = Phase::Fixed;
        self.issued = 0;
        let planned = CROSS.len() as u64;
        let deploy = available.saturating_sub(planned + extra);
        let cost = self.record_ns.saturating_mul(planned);
        if let Some((index, price)) = self.offer(self.control, deploy, cost) {
            self.widths.challenger = self.widths.pending.remove(index);
            self.price = Some(price);
            self.phase = Phase::Cross;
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
    price: Option<Price>,
    verify_selection: bool,
}

struct Pending {
    index: usize,
    start: Instant,
    host_cost: u64,
    geometry: Geometry,
}

#[derive(Default)]
struct State {
    round: Round,
    timers: [Option<RouteTiming>; 2],
    pending: [Option<Pending>; 2],
    direct: Direct,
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
    phase: Phase,
    issued: usize,
    span: [u64; SUPPORT],
    cross: [u64; CROSS.len()],
    clocks: u64,
    local_control: u64,
    fused: bool,
    slot: [bool; 2],
    pending: [Option<(Instant, usize)>; 2],
}

#[derive(Default)]
struct Direct {
    round: Handling,
    tiles: u64,
    local: u64,
    winners: u64,
    comparisons: u64,
    promotions: u64,
    decision: Option<serde_json::Value>,
    join_ns: u64,
}

impl Direct {
    // Compare complete work up to delivery. A route-only event would
    // incorrectly treat the extra work done by the fused kernel as loss.
    fn start(&mut self, slot: usize, eligible: bool, calibration: bool) -> (bool, bool) {
        let r = &mut self.round;
        r.slot[slot] = false;
        if !eligible {
            return (false, calibration);
        }
        let n = match r.phase {
            Phase::Host => SUPPORT,
            Phase::Cross => CROSS.len(),
            _ => 0,
        };
        let blocked = n != 0;
        if !calibration && r.issued < n {
            let i = r.issued;
            let stamp = Instant::now();
            r.pending[slot] = Some((stamp, i));
            r.slot[slot] = r.phase == Phase::Cross && CROSS[i];
            r.issued += 1;
            r.clocks = r.clocks.max(elapsed(stamp));
        } else {
            r.slot[slot] = r.fused;
        }
        (r.slot[slot], calibration || blocked)
    }

    fn delivered(&mut self, slot: usize, local: u64, winners: u32, available: u64, eager: bool) {
        let r = &mut self.round;
        if r.slot[slot] {
            self.tiles += 1;
            self.local += local;
            self.winners += u64::from(winners);
        }
        let Some((start, i)) = r.pending[slot].take() else {
            return;
        };
        let end = Instant::now();
        let ns = elapsed(start);
        if r.phase == Phase::Host {
            r.span[i] = ns;
            r.local_control += local;
            r.clocks = r.clocks.max(elapsed(end));
            if i + 1 == SUPPORT {
                // One marginal count publication per layer. Until observed,
                // budget a complete measured tile as its cost scenario.
                let join = if self.join_ns == 0 {
                    r.span[0].max(r.span[1])
                } else {
                    self.join_ns
                };
                let n = CROSS.len() as u64;
                let deploy = available.saturating_sub(n + u64::from(eager));
                let clocks = r.clocks.saturating_mul(n).saturating_mul(2);
                r.phase =
                    if r.local_control > 0 && passes(r.span, deploy, clocks.saturating_add(join)) {
                        Phase::Cross
                    } else {
                        Phase::Fixed
                    };
                r.issued = 0;
            }
        } else if r.phase == Phase::Cross {
            r.cross[i] = ns;
            if i + 1 == CROSS.len() {
                r.fused = available != 0 && choose_challenger(r.cross);
                r.phase = Phase::Fixed;
                self.comparisons += 1;
                self.promotions += u64::from(r.fused);
                self.decision = Some(serde_json::json!({
                    "scope": "issue_through_delivery_with_pipeline",
                    "control_ns": r.span, "abba_ns": r.cross, "selected_direct": r.fused,
                    "remaining_unissued_full_tiles": available,
                }));
            }
        }
    }
}

pub(super) struct Dispatch {
    launch: Launch,
    schedule: Option<ScheduleLaunch>,
    claim: Option<ClaimLaunch>,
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
    pub(super) fn resolve() -> Option<Self> {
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
        (!symbol.is_null()).then(|| Self {
            schedule: (!schedule.is_null())
                .then(|| unsafe { std::mem::transmute::<*mut c_void, ScheduleLaunch>(schedule) }),
            claim: (!claim.is_null())
                .then(|| unsafe { std::mem::transmute::<*mut c_void, ClaimLaunch>(claim) }),
            launch: unsafe { std::mem::transmute::<*mut c_void, Launch>(symbol) },
            state: RefCell::default(),
        })
    }

    pub(super) fn reset(&self, enabled: bool, retry: bool) {
        let mut s = self.state.borrow_mut();
        s.pending = [None, None];
        s.round = Round::default();
        s.direct.round = Handling::default();
        s.restarts += u64::from(retry);
        if enabled {
            s.round.phase = Phase::Host;
            s.direct.round.phase = Phase::Host;
        }
    }

    pub(super) fn claimed(&self, slot: usize) -> bool {
        self.state.borrow().direct.round.slot[slot]
    }

    pub(super) fn delivered(
        &self,
        slot: usize,
        local: u64,
        winners: u32,
        available: u64,
        eager: bool,
    ) {
        self.state
            .borrow_mut()
            .direct
            .delivered(slot, local, winners, available, eager);
    }

    pub(super) fn note_publication(&self, started: Instant) {
        self.state.borrow_mut().direct.join_ns = elapsed(started);
    }

    pub(super) fn report(&self) -> serde_json::Value {
        let s = self.state.borrow();
        serde_json::json!({
            "launches_by_threads": s.calls, "full_profile": self.schedule.is_some(),
            "gpu_observations": s.observed, "crossovers": s.comparisons,
            "promotions": s.promotions, "retries": s.restarts,
            "last_launch": s.last.record(), "last_comparison": s.decision,
            "direct": {
                "available": self.claim.is_some(), "tiles": s.direct.tiles,
                "local_rows": s.direct.local, "winners": s.direct.winners,
                "crossovers": s.direct.comparisons, "promotions": s.direct.promotions,
                "last_comparison": s.direct.decision, "last_join_ns": s.direct.join_ns,
            },
        })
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
        let eligible = full > 0 && self.claim.is_some() && claim.is_some();
        let (fuse, calibration) = s.direct.start(slot, eligible, calibration);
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
        let schedule = s
            .round
            .widths
            .prepare(self.schedule.is_some(), full_sample, cross);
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
        let status = if let Some(schedule_fn) = self.schedule {
            let claim_ptr: *const c_void = if fuse {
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
        } else if fuse {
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
        if schedule.threads != 0 && schedule.threads != geometry.threads {
            return Err("SEGMENT_PACKET_ENDPOINT_WIDTH_MISMATCH".into());
        }
        s.round.widths.accept(
            geometry,
            full_sample,
            product.base.parents,
            self.schedule.map(|_| schedule),
        )?;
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
        if p.geometry.compact == p.geometry.wide && self.schedule.is_none() {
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
                r.phase = if r
                    .offer(r.span, deploy, r.record_ns.saturating_mul(planned))
                    .is_some()
                {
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
                let evidence = serde_json::json!({
                    "scope": "same_rank_range_full_tiles", "resource_price": r.price,
                    "geometry": p.geometry.record(), "parents": parents,
                    "readiness_ns": r.span, "control_gpu_ns": r.control,
                    "abba_gpu_ns": r.cross, "max_observation_host_ns": r.record_ns,
                    "remaining_unissued_full_tiles": available,
                    "incumbent": old, "challenger": other,
                    "tried_in_range": r.widths.tested, "blocks_per_sm_by_warps": r.widths.active,
                    "chosen_threads": selected,
                    "chosen_blocks": (1 + (parents - 1) / selected).min(p.geometry.max_grid),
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
    fn stable_controls_leave_the_challenger_unknown() {
        let same = [100, 100];
        // A half-sized grid may double serialization inside a block.
        // Two trial B tiles cost at most 200 ns plus observation.
        let short = price_cross(same, 2, 5, 0.5, 2.0).unwrap();
        assert_eq!(short.skip_regret_ns, 195.0);
        assert_eq!(short.probe_regret_ns, 205.0);
        assert!(!short.worthwhile());
        assert!(price_cross(same, 3, 5, 0.5, 2.0).unwrap().worthwhile());
        assert!(!price_cross(same, 3, 50, 0.5, 2.0).unwrap().worthwhile());
        assert!(price_cross(same, u64::MAX, 0, 1.0, 1.0).is_none());
        assert!(price_cross(same, 0, 0, 0.5, 2.0).is_none());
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
