"""Local trial timing. Only the caller owns the absolute monotonic deadline.

No throughput priors. Observations are private to one request and arm.
A control round trip is a scheduling proxy, never a certified bound on
GPU work or on the time for a collective to acknowledge cancellation.
"""

import json
from math import isfinite
from time import get_clock_info

from .process_control import ProfileBudgetExpired


_RESOLUTION = get_clock_info("monotonic").resolution


def _valid(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def ensure_time(end, now):
    if now >= end:
        raise ProfileBudgetExpired("AUTOTUNE_STARTUP_DEADLINE")
    return end - now


class ControlTimes:
    """Control replies from one live worker generation, excluding startup."""

    def __init__(self):
        self.fastest = {}
        self.inventory = None

    def observe(self, operation, seconds):
        if not _valid(seconds) or seconds <= _RESOLUTION:
            return
        self.fastest[operation] = min(self.fastest.get(operation, seconds), seconds)
        if operation == "inventory":
            self.inventory = seconds

    def admit(self, end, now, *, release=False):
        room = ensure_time(end, now)
        # No extrapolation from polling cadence. An unknown operation
        # contributes no floor. Refuse only if even the fastest empirical
        # prices of the required RPCs do not fit the lease.
        operations = ("release", "inventory") if release else ("inventory",)
        best = sum(max(0., self.fastest.get(op, 0.) - _RESOLUTION) for op in operations)
        if best >= room:
            raise ProfileBudgetExpired("OBSERVED_CONTROL_COST_EXCEEDS_LEASE")


def launch_geometry(admission, resident, *, backend, preset, strategy, archive):
    """Further condition a request/arm history on the physical launch."""
    generation = None
    if resident is not None:
        pool, epoch, workers, _, _ = resident.selection
        generation = (id(pool), epoch, tuple(w.process.pid for w in workers), resident.communicator_warm)
    # Compare the admitted rank plans, not just the requested batch. Do
    # not include changing packet tokens, filenames or free-memory jitter.
    shape = {key: admission.get(key) for key in (
        "devices", "rank_plans", "plan", "owner_cuts", "segmented_owner_weights",
        "weighted_dense_owner_ends", "profile_hash_row_ceiling",
    )}
    return (backend, preset, strategy, archive, generation,
            json.dumps(shape, sort_keys=True, separators=(",", ":")))


class PilotWindow:
    """Price the next return path using verified, matching launch receipts.

    Under empirical resampling (including a Bayesian bootstrap), a mean
    first-response cost lies in the observed support. Only exclude a
    replay when even its lower endpoint exceeds the available time.
    Schedule the stop against the slowest observed return and one pending
    layer. This forecast can be wrong. The supervisor's hard stop is final.
    """

    def __init__(self, end, history, *, control=None, source=None):
        self.end = end
        self.history = history
        self.previous = {}
        self.sent_at = None
        self.first = self.earliest = None
        self.boundary = self.ack = 0.
        if history:
            self.first = min(row[0] for row in history)
            self.return_seconds = max(row[1] for row in history)
            self.boundary = max(row[2] for row in history)
            self.ack = max(row[3] for row in history)
            self.source = "matched_rank_receipts"
        elif _valid(control) and control > _RESOLUTION:
            self.return_seconds, self.source = control, source
        else:
            self.return_seconds, self.source = 0., "unobserved"

    @property
    def reserve(self):
        return max(self.ack, self.return_seconds + self.boundary)

    @property
    def cancel_at(self):
        at = self.end - self.reserve
        return at if self.earliest is None else max(at, self.earliest)

    def admit(self, now):
        room = ensure_time(self.end, now)
        if self.first is None:
            return
        feasible = [row for row in self.history if row[0] - _RESOLUTION < room]
        if not feasible:
            raise ProfileBudgetExpired("OBSERVED_FIRST_COMMIT_EXCEEDS_LEASE")
        # A slow receipt is not a reason to cancel every faster replay
        # before even its first opportunity to commit a useful expansion.
        self.earliest = now + min(row[0] - row[1] for row in feasible)
        self.return_seconds = max(row[1] for row in feasible)
        self.boundary = max(row[2] for row in feasible)
        self.ack = max(row[3] for row in feasible)

    def native_milliseconds(self, now):
        # Rust accepts a strictly positive u64 in milliseconds. A sub-tick
        # trial still has its hard parent watchdog. Never send zero or
        # lengthen the lease to obtain a soft stop.
        whole = int((self.end - now) * 1000)
        if whole <= 0:
            return None
        return min(whole, max(1, int((self.cancel_at - now) * 1000)))

    def observe_progress(self, phases, devices):
        # The native layer checkpoint updates the file after a commit.
        # Only use elapsed differences within the same rank and BFS phase.
        # Missing checkpoints may cover several layers. These are timing
        # hints only, never replacements for an agreed prefix.
        for rank, (phase, device) in enumerate(zip(phases, devices)):
            if (not isinstance(phase, dict) or phase.get("phase") != "bfs"
                    or phase.get("rank") != rank or phase.get("device") != device):
                continue
            depth, stamp = phase.get("last_completed_layer"), phase.get("updated_unix")
            if type(depth) is not int or depth < 0 or not _valid(stamp):
                continue
            old = self.previous.get(rank)
            if old is not None:
                if depth <= old[0] or stamp <= old[1]:
                    continue
                self.boundary = max(self.boundary, (stamp - old[1]) / (depth - old[0]))
            self.previous[rank] = depth, stamp

    def evidence(self):
        return dict(source=self.source, matching_receipts=len(self.history),
                    fastest_first_commit_wall_seconds=self.first,
                    return_seconds=self.return_seconds, layer_seconds=self.boundary,
                    cancellation_reply_seconds=self.ack,
                    stop_reserve_seconds=max(0., self.end - self.cancel_at))

    def record(self, parts, started, finished, *, archive):
        """Call only after all rank receipts and the launch contract agree."""
        elapsed = finished - started
        if not parts or not _valid(elapsed):
            return
        useful = core = gap = 0.
        for part in parts:
            stamps = part.get("archive_layer_committed_seconds" if archive else "layer_committed_seconds")
            setup, bfs = part.get("setup_seconds"), part.get("bfs_seconds")
            if (not _valid(setup) or not _valid(bfs) or not isinstance(stamps, (list, tuple))
                    or len(stamps) < 2 or len(stamps) != len(part.get("layer_sizes", ()))
                    or not all(map(_valid, stamps)) or stamps[-1] > bfs
                    or any(a > b for a, b in zip(stamps, stamps[1:]))):
                return
            useful = max(useful, setup + stamps[1])
            core = max(core, setup + bfs)
            gap = max(gap, max(b - a for a, b in zip(stamps, stamps[1:])))
        if core > elapsed or useful <= _RESOLUTION:
            return
        # Subtract a complete critical-rank interval, not the sum of rank
        # times. What remains includes start skew, teardown and publication.
        overhead = elapsed - core
        ack = 0. if self.sent_at is None else max(0., finished - self.sent_at)
        self.history.append((useful + overhead, overhead, gap, ack))
