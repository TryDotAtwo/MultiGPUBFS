//! Per-rank product route decisions on useful, count-checked tiles.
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
    fn propose(&mut self, available: u64, extra: u64) {
        self.phase = Phase::Fixed;
        self.issued = 0;
        let planned = CROSS.len() as u64;
        let deploy = available.saturating_sub(planned + extra);
        let cost = self.record_ns.saturating_mul(planned);
        if passes(self.control, deploy, cost) {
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
    verify_selection: bool,
}

struct Pending {
    index: usize,
    start: Instant,
    host_cost: u64,
    geometry: Geometry,
    work: u32,
    partitioned: bool,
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
    phase: Phase,
    issued: usize,
    span: [u64; SUPPORT],
    cross: [u64; CROSS.len()],
    clocks: u64,
    local_control: u64,
    selected: bool,
    unavailable: bool,
    slot: [bool; 2],
    pending: [Option<(Instant, usize)>; 2],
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
}

impl Delivery {
    // Issue through delivery includes histogram clear, generation, scan
    // or radix, capacity validation, scatter and the packet consumer.
    // A route-only event could also penalize work done by a fused claim.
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
            r.slot[slot] = r.selected;
        }
        (r.slot[slot], calibration || blocked)
    }

    fn delivered(
        &mut self,
        slot: usize,
        local: u64,
        winners: u32,
        available: u64,
        eager: bool,
        partition: bool,
    ) {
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
                // A counting scatter has no separate count publication.
                // For a fused claim, budget a measured tile until the first
                // marginal publication has been observed on this rank.
                let join = if partition {
                    0
                } else if self.join_ns == 0 {
                    r.span[0].max(r.span[1])
                } else {
                    self.join_ns
                };
                let n = CROSS.len() as u64;
                let deploy = available.saturating_sub(n + u64::from(eager));
                let clocks = r.clocks.saturating_mul(n).saturating_mul(2);
                let cost = clocks.saturating_add(join);
                let approved = (partition || r.local_control > 0) && passes(r.span, deploy, cost);
                if partition {
                    let (gain, charge) = offer(r.span, deploy, cost);
                    self.offer = Some(serde_json::json!({
                        "model": "empirical_timing_endpoints",
                        "control_ns": r.span, "deployable_full_tiles": deploy,
                        "expected_gain_ns": gain, "expected_charge_ns": charge,
                        "approved": approved,
                    }));
                }
                r.phase = if approved { Phase::Cross } else { Phase::Fixed };
                r.issued = 0;
            }
        } else if r.phase == Phase::Cross {
            r.cross[i] = ns;
            if i + 1 == CROSS.len() {
                r.selected = available != 0 && choose_challenger(r.cross);
                r.phase = Phase::Fixed;
                self.comparisons += 1;
                self.promotions += u64::from(r.selected);
                self.decision = Some(if partition {
                    serde_json::json!({
                        "scope": "issue_through_delivery_with_pipeline",
                        "control_ns": r.span, "abba_ns": r.cross, "selected_counting": r.selected,
                        "remaining_unissued_full_tiles": available,
                    })
                } else {
                    serde_json::json!({
                        "scope": "issue_through_delivery_with_pipeline",
                        "control_ns": r.span, "abba_ns": r.cross, "selected_direct": r.selected,
                        "remaining_unissued_full_tiles": available,
                    })
                });
            }
        }
    }
}

pub(super) struct Dispatch {
    launch: Launch,
    schedule: Option<ScheduleLaunch>,
    claim: Option<ClaimLaunch>,
    partition: Option<PartitionLaunch>,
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
        (!symbol.is_null()).then(|| Self {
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
        self.schedule.is_some() || self.partition.is_some()
    }

    pub(super) fn reset(&self, enabled: bool, retry: bool) {
        let mut s = self.state.borrow_mut();
        s.pending = [None, None];
        s.round = Round::default();
        s.delivery.round = Handling::default();
        s.restarts += u64::from(retry);
        if enabled {
            s.round.phase = Phase::Host;
            s.delivery.round.phase = Phase::Host;
        }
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
        let route = match (self.partition.is_some(), d.selected) {
            (true, false) => "radix",
            (true, true) => "counting",
            (false, false) => "endpoint",
            (false, true) => "endpoint_claim",
        };
        Some((route, Some(s.round.widths.incumbent)))
    }

    pub(super) fn claimed(&self, slot: usize) -> bool {
        self.partition.is_none() && self.state.borrow().delivery.round.slot[slot]
    }

    pub(super) fn delivered(
        &self,
        slot: usize,
        local: u64,
        winners: u32,
        available: u64,
        eager: bool,
    ) {
        self.state.borrow_mut().delivery.delivered(
            slot,
            local,
            winners,
            available,
            eager,
            self.partition.is_some(),
        );
    }

    pub(super) fn note_publication(&self, started: Instant) {
        self.state.borrow_mut().delivery.join_ns = elapsed(started);
    }

    pub(super) fn report(&self) -> serde_json::Value {
        let s = self.state.borrow();
        let mut report = serde_json::json!({
            "launches_by_threads": s.calls, "full_profile": self.scheduled(),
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
        let eligible = full > 0 && legal;
        let (alternate, calibration) = s.delivery.start(slot, eligible, calibration);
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
        let status = if let Some(partition_fn) = self.partition {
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
        let mut work = product.base.parents;
        if partition {
            if info.active != u32::from(alternate) {
                return Err("SEGMENT_PACKET_PARTITION_CHANGED".into());
            }
            if full > 0 && info.eligible == 0 {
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
                let evidence = serde_json::json!({
                    "scope": "same_rank_range_full_tiles",
                    "geometry": p.geometry.record(), "parents": parents,
                    "readiness_ns": r.span, "control_gpu_ns": r.control,
                    "abba_gpu_ns": r.cross, "max_observation_host_ns": r.record_ns,
                    "remaining_unissued_full_tiles": available,
                    "incumbent": old, "challenger": other,
                    "tried_in_range": r.widths.tested, "blocks_per_sm_by_warps": r.widths.active,
                    "chosen_threads": selected,
                    "chosen_blocks": (1 + (p.work - 1) / selected).min(p.geometry.max_grid),
                    "counting_partition": p.partitioned,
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
