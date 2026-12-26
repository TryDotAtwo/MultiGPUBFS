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

#[derive(Default)]
struct Round {
    phase: Phase,
    issued: usize,
    span: [u64; SUPPORT],
    control: [u64; SUPPORT],
    cross: [u64; CROSS.len()],
    record_ns: u64,
    wide: bool,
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
    calls: [u64; 2],
    observed: u64,
    comparisons: u64,
    promotions: u64,
    restarts: u64,
    last: Geometry,
    decision: Option<serde_json::Value>,
}

pub(super) struct Dispatch {
    launch: Launch,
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

fn choose_wide(times: [u64; CROSS.len()]) -> bool {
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
        (!symbol.is_null()).then(|| Self {
            launch: unsafe { std::mem::transmute::<*mut c_void, Launch>(symbol) },
            state: RefCell::default(),
        })
    }

    pub(super) fn reset(&self, enabled: bool, retry: bool) {
        let mut s = self.state.borrow_mut();
        s.pending = [None, None];
        s.round = Round::default();
        s.restarts += u64::from(retry);
        if enabled {
            s.round.phase = Phase::Host;
        }
    }

    pub(super) fn report(&self) -> serde_json::Value {
        let s = self.state.borrow();
        serde_json::json!({
            "compact_launches": s.calls[0], "wide_launches": s.calls[1],
            "gpu_observations": s.observed, "crossovers": s.comparisons,
            "promotions": s.promotions, "retries": s.restarts,
            "last_launch": s.last.record(), "last_comparison": s.decision,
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
    ) -> Result<()> {
        let mut s = self.state.borrow_mut();
        let r = &s.round;
        let n = match r.phase {
            Phase::Host | Phase::Control => SUPPORT,
            Phase::Cross => CROSS.len(),
            Phase::Fixed => 0,
        };
        let index = r.issued;
        let probing = !calibration && full > 0 && index < n;
        let wide = full > 0
            && !calibration
            && (r.wide || (probing && r.phase == Phase::Cross && CROSS[index]));
        let applied = full > 0 && !calibration && r.verify_selection;
        let timed = probing && r.phase != Phase::Host;
        let stamp = probing.then(Instant::now);
        if timed {
            if s.timers[slot].is_none() {
                s.timers[slot] = Some(RouteTiming::new(device)?);
            }
            s.timers[slot].as_ref().unwrap().begin.record(stream)?;
        }
        let mut host_cost = stamp.map_or(0, elapsed);
        let mut geometry = Geometry::default();
        let started = probing.then(Instant::now);
        let status = unsafe {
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
        };
        if status != 0 {
            return Err(format!("SEGMENT_PACKET_ENDPOINT_LAUNCH_{status}"));
        }
        s.calls[usize::from(wide)] += 1;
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
        if p.geometry.compact == p.geometry.wide {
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
                let planned = CROSS.len() as u64;
                let deploy = available.saturating_sub(planned + extra);
                r.phase = if passes(r.control, deploy, r.record_ns.saturating_mul(planned)) {
                    Phase::Cross
                } else {
                    Phase::Fixed
                };
                r.issued = 0;
            }
        } else if phase == Phase::Cross {
            r.cross[i] = ns;
            if i + 1 == CROSS.len() {
                r.wide = available > 0 && choose_wide(r.cross);
                r.phase = Phase::Fixed;
                r.verify_selection = true;
                let wide = r.wide;
                let selected = if wide {
                    p.geometry.wide
                } else {
                    p.geometry.compact
                };
                let evidence = serde_json::json!({
                    "scope": "same_rank_range_full_tiles",
                    "geometry": p.geometry.record(), "parents": parents,
                    "readiness_ns": r.span, "control_gpu_ns": r.control,
                    "abba_gpu_ns": r.cross, "max_observation_host_ns": r.record_ns,
                    "remaining_unissued_full_tiles": available,
                    "chosen_threads": selected,
                    "chosen_blocks": (1 + (parents - 1) / selected).min(p.geometry.max_grid),
                });
                s.comparisons += 1;
                s.promotions += u64::from(wide);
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
        assert!(!choose_wide([8, 7, 6, 5]));
        assert!(!choose_wide([5, 6, 7, 8]));
        assert!(!choose_wide([9, 1, 8, 7]));
        assert!(choose_wide([9, 8, 5, 7]));
    }
}
