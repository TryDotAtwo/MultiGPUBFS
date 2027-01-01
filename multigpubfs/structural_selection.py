"""Evidence-based ordering of optional, independent structural certificates.

No prior over unknown successes or made-up latencies: a Bayesian bootstrap
over comparable observed traces has an interval of posterior means when
outcomes are censored. Only a strictly positive lower mean changes order.
"""
from collections import Counter
from dataclasses import dataclass
from math import inf, isfinite
from time import perf_counter

from .host_memory import inventory


def structural_context(graph, archive, lease, preset, check=None):
    """Cost-relevant, label/name-independent measured input geometry.

    This is an empirical conditioning assumption, not equality of graph
    semantics or a universal performance guarantee.
    """
    action = graph._data["action"]
    start = graph._data["start"]
    if action["kind"] == "permutation":
        n, width = action["degree"], 1
        profiles = Counter()
        for move in action["generators"]:
            if check is not None:
                check()
            profiles[sum(i != j for i, j in enumerate(move))] += 1
    else:
        n, width = action["rows"], action["cols"]
        profiles = Counter()
        for generator in action["generators"]:
            if check is not None:
                check()
            matrix = generator["matrix"]
            profiles[(generator["modulo"], len(matrix)-matrix.count(0))] += 1
    root_classes = Counter(tuple(start[i*width:(i+1)*width]) for i in range(n))
    return (action["kind"], n, width, tuple(sorted(root_classes.values())),
            tuple(sorted(profiles.items())), bool(archive), lease, preset)


def _completed(row):
    return row.get("outcome") in (
        "NO_CERTIFICATE", "CERTIFIED", "ARCHIVE_OFFSET_LIMIT", "EVIDENCE_ONLY",
    )


def _prefix(rows, sequence):
    """Return actual complete cost and success if the prefix is observed."""
    total = 0.0
    for name in sequence:
        row = rows.get(name)
        if row is None or not _completed(row):
            return None
        total += row["seconds"]
        if row["outcome"] == "CERTIFIED":
            return total, True
    return total, False


def move_interval(order, candidate, rows, chosen):
    """Bound T_inherited - T_candidate_first for one comparable trace.

    The inherited prefix A is treated as one sequential action; candidate B
    is independent. Delta = S_B C_A - S_A C_B. When an earlier success
    hides the other action, bound it rather than guessing its outcome.
    """
    prefix_names = order[:order.index(candidate)]
    prefix = _prefix(rows, prefix_names)
    row = rows.get(candidate)
    # An explicitly deferred/interrupted candidate or altered prefix is
    # censored, not a completed negative observation.
    if row is not None and not _completed(row):
        return -inf, inf
    if chosen is None:
        if prefix is None:
            return -inf, inf
        cost_a, success_a = prefix
        if success_a:  # B was not observed
            return -inf, cost_a
        if row is None:
            return -inf, inf
        return (cost_a, cost_a) if row["outcome"] == "CERTIFIED" else (0.0, 0.0)
    if chosen != candidate or row is None:
        return -inf, inf
    cost_b = row["seconds"]
    if row["outcome"] == "CERTIFIED":  # A was not observed
        return -cost_b, inf
    if prefix is None:
        return -inf, inf
    return (-cost_b, -cost_b) if prefix[1] else (0.0, 0.0)


@dataclass
class IntervalEvidence:
    samples: int = 0
    lower: float = 0.0
    upper: float = 0.0
    unbounded_lower: bool = False
    unbounded_upper: bool = False

    def add(self, lo, hi):
        self.samples += 1
        if isfinite(lo):
            self.lower += lo
        else:
            self.unbounded_lower = True
        if isfinite(hi):
            self.upper += hi
        else:
            self.unbounded_upper = True

    def estimate(self):
        if not self.samples:
            return None
        # Under Bayesian bootstrap Dirichlet(1,...,1) weights each observed
        # joint outcome equally in posterior expectation. Interval endpoints
        # are averaged, not imputed. This is conditional on comparability.
        return {"samples": self.samples,
                "lower_mean_seconds": None if self.unbounded_lower else self.lower/self.samples,
                "upper_mean_seconds": None if self.unbounded_upper else self.upper/self.samples}


class ColdStructuralPortfolio:
    """One session-local geometry; bounded sufficient statistics per stage.

    Move only self-contained independent candidates. No cross-geometry
    transfer, and any chosen candidate is recompiled and re-admitted live.
    """

    def __init__(self):
        self.context = None
        self.evidence = {}
        self.minimum_available = None

    def prepare(self, graph, archive, lease, preset, order, eligible, check=None):
        started = perf_counter()
        context = structural_context(graph, archive, lease, preset, check), tuple(order)
        available = inventory()["available_bytes"]
        if check is not None:
            check()
        if (context != self.context or available is not None
                and self.minimum_available is not None and available < self.minimum_available):
            # Do not transfer timing evidence into a lower-memory regime.
            self.context = context
            self.evidence.clear()
            self.minimum_available = None
        estimates = {stage: evidence.estimate() for stage, evidence in self.evidence.items()
                     if stage in eligible and evidence.samples}
        feasible = (available is not None and self.minimum_available is not None
                    and available >= self.minimum_available)
        acquisition = perf_counter() - started
        positive = [(v["lower_mean_seconds"]-acquisition, stage) for stage, v in estimates.items()
                    if v["lower_mean_seconds"] is not None and v["lower_mean_seconds"] > acquisition]
        chosen = max(positive)[1] if feasible and positive else None
        return chosen, available, estimates

    def observe(self, order, eligible, chosen, available, attempts):
        # Keep only the current compatibility context, not raw graph data or
        # a growing collection of past graphs. A replay of the exact same
        # request is handled elsewhere, not used as cold-transfer evidence.
        if available is None:
            return
        self.minimum_available = (available if self.minimum_available is None
                                  else min(self.minimum_available, available))
        rows = {row["stage"]: row for row in attempts}
        candidates = eligible if chosen is None else (chosen,)
        for stage in candidates:
            if stage not in order or order[0] == stage:
                continue
            lo, hi = move_interval(order, stage, rows, chosen)
            self.evidence.setdefault(stage, IntervalEvidence()).add(lo, hi)
