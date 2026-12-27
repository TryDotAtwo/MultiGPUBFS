//! Diagnostics for actual compact routes and ownership, with storage bounded
//! by the two producer slots and the admitted owner lanes.

use super::{Result, RouteTiming};
use crate::segmented_strategy::{generation_rate_sample, MIN_GENERATION_TIMED_PARENTS};
use mgbfs_cuda::ffi::cudaEventRecord;
use serde::Serialize;
use std::{cell::Cell, ffi::c_void, time::Instant};

pub(super) struct FullTileRouteSamples {
    parents: u64,
    cursors: [u64; 3],
    elapsed_ns: [u64; 3],
}

impl FullTileRouteSamples {
    pub(super) fn new(begin: u64, end: u64, batch: u32) -> Option<Self> {
        let parents = u64::from(batch);
        if parents < MIN_GENERATION_TIMED_PARENTS {
            return None;
        }
        let full_tiles = end.checked_sub(begin)? / parents;
        // Leave an untimed tile between samples so a one-tile lookahead
        // cannot re-record the event pair before the preceding sample is read.
        if full_tiles < 5 {
            return None;
        }
        Some(Self {
            parents,
            cursors: [0, full_tiles / 2, full_tiles - 1].map(|tile| begin + tile * parents),
            elapsed_ns: [0; 3],
        })
    }

    pub(super) fn index(&self, cursor: u64) -> Option<usize> {
        self.cursors.iter().position(|&selected| selected == cursor)
    }

    pub(super) fn remaining(&self, cursor: u64) -> u64 {
        self.cursors.iter().filter(|&&at| at >= cursor).count() as u64
    }

    pub(super) fn record(&mut self, index: usize, elapsed_ns: Option<u64>) {
        self.elapsed_ns[index] = elapsed_ns.unwrap_or(0);
    }

    pub(super) fn rate(mut self) -> Option<(u32, u64)> {
        if self.elapsed_ns.contains(&0) {
            return None;
        }
        self.elapsed_ns.sort_unstable();
        Some((
            generation_rate_sample(self.elapsed_ns[1], self.parents),
            3 * self.parents,
        ))
    }
}

#[derive(Clone, Copy)]
pub(in super::super) enum PipelineWait {
    SourceReady,
    TxCapacity,
    Sealed,
}

struct Interval {
    events: RouteTiming,
    recorded: Cell<bool>,
}

impl Interval {
    fn new(device: i32) -> Result<Self> {
        Ok(Self {
            events: RouteTiming::new(device)?,
            recorded: Cell::new(false),
        })
    }

    fn begin(&self, stream: *mut c_void) {
        self.recorded
            .set(unsafe { cudaEventRecord(self.events.begin.ptr, stream) } == 0);
    }

    fn end(&self, stream: *mut c_void) {
        if self.recorded.get() {
            self.recorded
                .set(unsafe { cudaEventRecord(self.events.end.ptr, stream) } == 0);
        }
    }

    fn read(&self) -> Option<u64> {
        self.recorded
            .replace(false)
            .then(|| self.events.elapsed_ns().ok())
            .flatten()
    }
}

#[derive(Clone, Copy, Default, Serialize)]
struct StageTimes {
    interval_ns: u64,
    intervals: u64,
    unavailable_intervals: u64,
}

impl StageTimes {
    fn add(&mut self, elapsed: Option<u64>) {
        if let Some(ns) = elapsed {
            self.interval_ns = self.interval_ns.saturating_add(ns);
            self.intervals += 1;
        } else {
            self.unavailable_intervals += 1;
        }
    }
}

#[derive(Clone, Copy, Default, Serialize)]
struct HostWaits {
    source_ready: u64,
    tx_capacity_or_grant: u64,
    sealed: u64,
}

// The hub admits one in-flight exchange per endpoint. A receive release is
// measured at wire completion, separately from unpack and the owner credit.
pub(super) struct WireTiming {
    send: Option<Interval>,
    receive: Option<Interval>,
    send_times: Cell<StageTimes>,
    receive_times: Cell<StageTimes>,
}

impl WireTiming {
    pub(super) fn new(device: i32) -> Self {
        Self {
            send: Interval::new(device).ok(),
            receive: Interval::new(device).ok(),
            send_times: Cell::default(),
            receive_times: Cell::default(),
        }
    }

    pub(super) fn reset(&self) {
        for interval in [&self.send, &self.receive].into_iter().flatten() {
            interval.recorded.set(false);
        }
        self.send_times.set(StageTimes::default());
        self.receive_times.set(StageTimes::default());
    }

    fn interval(&self, source: bool) -> Option<&Interval> {
        if source {
            self.send.as_ref()
        } else {
            self.receive.as_ref()
        }
    }

    pub(super) fn begin(&self, source: bool, stream: *mut c_void) {
        if let Some(interval) = self.interval(source) {
            interval.begin(stream);
        }
    }

    pub(super) fn end(&self, source: bool, stream: *mut c_void) {
        if let Some(interval) = self.interval(source) {
            interval.end(stream);
        }
    }

    pub(super) fn collect(&self, source: bool) {
        let counter = if source {
            &self.send_times
        } else {
            &self.receive_times
        };
        let mut totals = counter.get();
        totals.add(self.interval(source).and_then(Interval::read));
        counter.set(totals);
    }
}

pub(in super::super) struct PipelineTiming {
    route: [Option<Interval>; 2],
    owner: Vec<Option<Interval>>,
    route_times: Cell<StageTimes>,
    owner_times: Vec<Cell<StageTimes>>,
    replay_times: Cell<StageTimes>,
    host_waits: Cell<HostWaits>,
}

impl PipelineTiming {
    pub(in super::super) fn new(device: i32, lanes: usize) -> Self {
        Self {
            route: std::array::from_fn(|_| Interval::new(device).ok()),
            owner: (0..lanes).map(|_| Interval::new(device).ok()).collect(),
            route_times: Cell::default(),
            owner_times: vec![Cell::default(); lanes],
            replay_times: Cell::default(),
            host_waits: Cell::default(),
        }
    }

    pub(in super::super) fn reset(&self) {
        for interval in self.route.iter().chain(&self.owner).flatten() {
            interval.recorded.set(false);
        }
        self.route_times.set(StageTimes::default());
        for timing in &self.owner_times {
            timing.set(StageTimes::default());
        }
        self.replay_times.set(StageTimes::default());
        self.host_waits.set(HostWaits::default());
    }

    pub(super) fn begin_route(&self, slot: usize, stream: *mut c_void) {
        if let Some(interval) = &self.route[slot] {
            interval.begin(stream);
        }
    }

    pub(super) fn end_route(&self, slot: usize, stream: *mut c_void) {
        if let Some(interval) = &self.route[slot] {
            interval.end(stream);
        }
    }

    pub(super) fn can_sample_routes(&self) -> bool {
        self.route.iter().all(Option::is_some)
    }

    pub(super) fn collect_route(&self, slot: usize) -> Option<u64> {
        let elapsed = self.route[slot].as_ref().and_then(Interval::read);
        let mut totals = self.route_times.get();
        totals.add(elapsed);
        self.route_times.set(totals);
        elapsed
    }

    pub(in super::super) fn begin_owner(&self, lane: usize, stream: *mut c_void) {
        if let Some(interval) = &self.owner[lane] {
            interval.begin(stream);
        }
    }

    pub(in super::super) fn end_owner(&self, lane: usize, stream: *mut c_void) {
        if let Some(interval) = &self.owner[lane] {
            interval.end(stream);
        }
    }

    pub(in super::super) fn collect_owner(&self, lane: usize, replay: bool) {
        let elapsed = self.owner[lane].as_ref().and_then(Interval::read);
        let mut totals = self.owner_times[lane].get();
        totals.add(elapsed);
        self.owner_times[lane].set(totals);
        if replay {
            let mut totals = self.replay_times.get();
            totals.add(elapsed);
            self.replay_times.set(totals);
        }
    }

    pub(in super::super) fn wait<T>(
        &self,
        scope: PipelineWait,
        operation: impl FnOnce() -> T,
    ) -> T {
        let started = Instant::now();
        let result = operation();
        let mut waits = self.host_waits.get();
        let counter = match scope {
            PipelineWait::SourceReady => &mut waits.source_ready,
            PipelineWait::TxCapacity => &mut waits.tx_capacity_or_grant,
            PipelineWait::Sealed => &mut waits.sealed,
        };
        *counter = (*counter).saturating_add(elapsed_ns(started));
        self.host_waits.set(waits);
        result
    }

    pub(super) fn receipt(
        &self,
        wall_ns: u64,
        wire: Option<&WireTiming>,
        completed_wires_while_owner_pending: Option<u64>,
    ) -> serde_json::Value {
        serde_json::json!({
            "scope": "compact_packet_epoch_before_layer_count_commit",
            "exchange_wall_ns": wall_ns,
            "route_cuda": self.route_times.get(),
            "owner_accept_cuda_by_lane": self.owner_times.iter().map(Cell::get).collect::<Vec<_>>(),
            "owner_accept_replay_cuda": self.replay_times.get(),
            "child_send_cuda": wire.map(|wire| wire.send_times.get()),
            "child_receive_cuda": wire.map(|wire| wire.receive_times.get()),
            "host_no_progress_ns": self.host_waits.get(),
            "received_wire_completions_while_owner_pending": completed_wires_while_owner_pending,
            "method": "CUDA event intervals on each stream can overlap. Route includes consumed route attempts, excluding discarded speculative attempts and metadata readback. Owner includes accept kernels and their replay passes, excluding separate index merge and status readback. Child wire brackets NCCL, excludes pack/unpack and can include peer rendezvous. Host waits count only observed pauses without local progress, including synchronous route readiness when applicable. The waits can overlap the GPU intervals."
        })
    }
}

pub(super) fn elapsed_ns(started: Instant) -> u64 {
    started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64
}
