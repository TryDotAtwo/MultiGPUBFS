"""Optional exact memo of already processed physical destinations.

Every member was submitted to the canonical detector. A hit can skip
canonization, but absence says nothing about semantic or orbit equality.
"""
from collections import Counter
from sys import getsizeof
from time import perf_counter

from .structural_storage import ProofStorageExceeded


class PhysicalWitnessCache:
    def __init__(self, storage, *, enabled=True):
        self.storage = storage
        self.allowed = enabled
        self.active = False
        self.known = {}
        self.stats = Counter()
        self.overhead = 0.0
        self.saved = 0.0

    def start_layer(self):
        # A new frontier is a different observed workload. The first
        # forced representative is the smallest whole expansion batch;
        # price it rather than assuming the preceding hit rate persists.
        self.active = self.allowed
        self.batch_cost = self.batch_saved = 0.0

    def seen(self, child):
        if not self.active:
            return False
        start = perf_counter()
        previous = self.known.get(child)
        elapsed = perf_counter()-start
        self.batch_cost += elapsed
        self.overhead += elapsed
        if previous is None:
            self.stats["miss"] += 1
            return False
        # The actual price of canonizing this exact physical input is
        # more directly applicable than a cross-input mean. One observed
        # price is a one-point Bayesian-bootstrap estimate, not a bound.
        self.batch_saved += previous
        self.saved += previous
        self.stats["hit"] += 1
        return True

    def record(self, child, canon_seconds):
        if not self.active:
            return
        started = perf_counter()
        try:
            self.storage.retain(getsizeof(child)+sum(map(getsizeof,child))
                                +getsizeof(canon_seconds)+2*self.storage.pointer)
            before = getsizeof(self.known)
            self.known[child] = canon_seconds
            self.stats["peak_items"] = max(self.stats["peak_items"],len(self.known))
            # Dict growth is a live resource event, not a fixed cache cap.
            if getsizeof(self.known) != before:
                self.storage.refresh()
        except (ProofStorageExceeded, MemoryError):
            self.release()
        finally:
            elapsed = perf_counter()-started
            self.batch_cost += elapsed
            self.overhead += elapsed

    def finish_row(self):
        if self.active and self.batch_saved <= self.batch_cost:
            # The estimated benefit across this layer's actually observed
            # whole expansions did not pay the incremental work. Do not
            # make additional probes until the next distinct frontier.
            self.active = False
            self.stats["price_deferred"] += 1

    def finish(self):
        started = perf_counter()
        self.known.clear()
        self.overhead += perf_counter()-started

    def release(self):
        if not self.allowed:
            return
        self.known.clear()
        self.allowed = self.active = False
        self.stats["resource_deferred"] += 1
        self.storage.refresh()
