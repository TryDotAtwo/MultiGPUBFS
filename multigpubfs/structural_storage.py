"""Host workspace for exact structural proofs. No speed or orbit estimates."""

from functools import wraps
from struct import calcsize
import time
from time import get_clock_info, perf_counter
from sys import getsizeof, maxsize

from .host_memory import inventory


class ProofUnavailable(Exception):
    """No complete evidence from this proposal within the current lease."""


class ProofStorageExceeded(ProofUnavailable):
    """Decline an optional proof before publishing any partial evidence."""


class ProofStorage:
    """Track compulsory objects added since the last live memory reading.

    A fresh phase can release scratch and reclaim memory. Count newly
    retained references and containers only, never the entire set of
    possible states. Physical allocations can still fail independently.
    """

    pointer = calcsize("P")
    tuple_header = getsizeof(())

    def __init__(self, check):
        self.check = check if check is not None else lambda: None
        self.refresh()

    def refresh(self):
        self.check()
        self.remaining = inventory()["available_bytes"]
        self.check()

    def fits(self, size):
        self.check()
        if size > maxsize or self.remaining is not None and size > self.remaining:
            raise ProofStorageExceeded

    def retain(self, size):
        self.fits(size)
        if self.remaining is not None:
            self.remaining -= size

    def tuple_bytes(self, width):
        return self.tuple_header + width * self.pointer


def optional_proof(compiler):
    """A failed local proposal does not spend a second caller's lease."""
    @wraps(compiler)
    def guarded(*args, **kwargs):
        try:
            return compiler(*args, **kwargs)
        except (ProofUnavailable, MemoryError):
            return None
    return guarded


def timed_check(check, deadline, *, selection_deadline=None, query_clock=None):
    """Read each deadline on the same clock that issued it."""
    if query_clock is None:
        query_clock = time.perf_counter
    if deadline is None and selection_deadline is None:
        return check

    def checked():
        check()

    def remaining():
        values = []
        if deadline is not None:
            values.append(deadline - query_clock())
        if selection_deadline is not None:
            values.append(selection_deadline - time.monotonic())
        return min(values)

    checked.continuation = getattr(check, "continuation", None)
    checked.progress_clock = query_clock
    checked.remaining_seconds = remaining
    return checked


class WarmContinuation:
    """One compatible stream of full post-analysis calls, local to a session.

    The Bayesian bootstrap puts Dirichlet(1,...,1) mass on observations
    only. Its exact posterior expectation under linear time loss is the
    sample mean. No synthetic successful runs, hardware priors or draws.
    """
    def __init__(self, key):
        self.key = key
        self.count = 0
        self.seconds = 0.0
        self.low = self.high = None

    def observe(self, seconds):
        if seconds > get_clock_info("perf_counter").resolution:
            self.count += 1
            self.seconds += seconds
            self.low = seconds if self.low is None else min(seconds, self.low)
            self.high = seconds if self.high is None else max(seconds, self.high)

    def estimate(self):
        if not self.count:
            return None
        return dict(samples=self.count, mean_seconds=self.seconds / self.count,
                    observed_range_seconds=[self.low, self.high], deferred=[])


class ProofProgress:
    """Price comparable operations within one proof on the current host.

    Count only pending work already forced by the algorithm. Compare its
    cost at the fastest resolved rate observed here with the whole lease
    still available. If even that price is unaffordable, so is every
    Bayesian-bootstrap mean of the observed unit prices. This is a
    forecast conditional on the measured work remaining comparable,
    never a proof of infeasibility. Do not transfer rates across stages.
    """

    resolution = get_clock_info("perf_counter").resolution

    def __init__(self, check):
        self.check = check
        self.remaining = getattr(check, "remaining_seconds", None)
        self.alternative = getattr(check, "continuation", None)
        if self.remaining is not None or self.alternative is not None:
            self.rate_sum = self.batches = 0
            self.clock = getattr(check, "progress_clock", perf_counter)
            self.start = self.clock()
            self.completed = 0
            self.best = None

    def advance(self, completed, pending):
        if self.check is not None:
            self.check()
        if not pending or (self.remaining is None and self.alternative is None):
            return
        self.completed += completed
        now = self.clock()
        elapsed = now - self.start
        if self.completed and elapsed > self.resolution:
            rate = (elapsed - self.resolution) / self.completed
            self.best = rate if self.best is None else min(self.best, rate)
            self.rate_sum += rate
            self.batches += 1
            self.start, self.completed = now, 0
        if self.alternative is not None and self.batches:
            # The proof already spent is sunk. Even granting certain
            # success and free finalization, this stage alone must beat
            # starting the measured continuation now. Compare bootstrap
            # expectations for exchangeable resolved batches in this stage.
            price = pending * (self.rate_sum / self.batches)
            if price >= self.alternative["mean_seconds"]:
                self.alternative["deferred"].append(dict(
                    pending=pending, batches=self.batches, expected_seconds=price,
                    fastest_seconds=pending*self.best))
                raise ProofUnavailable("EXPECTED_PROOF_COST_EXCEEDS_WARM_CONTINUATION")
        if self.remaining is not None and self.best is not None and pending > self.remaining() / self.best:
            raise ProofUnavailable("ESTIMATED_PROOF_TIME_EXCEEDS_REMAINING_LEASE")


class LocalTable:
    """Charge actual table growth, and price only discovered unfinished rows."""

    def __init__(self, check, *, total=0):
        self.storage = ProofStorage(check)
        self.progress = ProofProgress(check)
        self.done = 0
        self.total = total
        self.previous = None

    def advance(self, table, rows):
        used = getsizeof(table)
        if used != self.previous:
            if self.previous is not None:
                self.storage.refresh()
            self.previous = used
        self.done += rows
        self.progress.advance(rows, max(self.total, len(table))-self.done)

    def add(self, *new_objects):
        self.storage.retain(sum(map(getsizeof, new_objects)) + self.storage.pointer)
