"""Certified layer counts and bounded terminal samples for a binary central extension."""
from dataclasses import dataclass
from time import monotonic, perf_counter

from .affine_coordinates import (AffineBudgetExceeded, compile_matrix_coordinates,
                                 compile_permutation_coordinates)
from .central_extension import compile_central_extension
from .central_layers import central_layers, central_supports


@dataclass(frozen=True)
class CentralTraversal:
    coordinates: object
    plan: object
    counts: tuple
    samples: dict
    backend = "analytic_central_binary"

    @property
    def domain(self):
        return 1 << self.plan.dimension

    def layer_sizes(self):
        return self.counts

    def iter_layer_states(self, depth):
        for support, alternate in self.samples[depth]:
            yield self.coordinates.decode(self.plan.rank_for(support, alternate))


def compile_central_traversal(graph, check, selection_deadline, query_deadline):
    # Never expose a partial polynomial or start publishing before both
    # requested terminal sets have a bounded enumeration.
    check()
    remaining = 2.0
    if selection_deadline is not None:
        remaining = min(remaining, selection_deadline - monotonic())
    if query_deadline is not None:
        remaining = min(remaining, query_deadline - perf_counter())
    end = perf_counter() + remaining
    if graph.action["kind"] == "permutation":
        if len(set(graph.start)) > 2:
            return None
        compiler = compile_permutation_coordinates
    else:
        compiler = compile_matrix_coordinates
    try:
        coords = compiler(graph, check=check, maximum_work=8_000_000,
                          deadline=monotonic() + (end - perf_counter()))
    except AffineBudgetExceeded:
        return None
    if coords is None or coords.prime != 2:
        return None
    plan = compile_central_extension(coords, deadline=monotonic() + (end - perf_counter()))
    if plan is None or plan.conflicts is None:
        return None
    counts = central_layers(plan.conflicts, deadline=end)
    if not counts or sum(counts) >= 1 << 64:
        return None
    samples = {}
    for depth in (len(counts)-1, len(counts)-2):
        if depth <= 0 or (depth == len(counts)-2 and counts[depth] >= 1000):
            continue
        values = central_supports(plan.conflicts, depth, deadline=end)
        if values is None or len(values) != counts[depth]:
            return None
        samples[depth] = values[:1000]
    check()
    return CentralTraversal(coords, plan, counts, samples)
