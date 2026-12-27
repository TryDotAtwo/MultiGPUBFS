"""Certified layer counts and bounded terminal samples for a binary central extension."""
from dataclasses import dataclass
from time import monotonic, perf_counter

from .affine_coordinates import (AffineBudgetExceeded, compile_matrix_coordinates,
                                 compile_permutation_coordinates)
from .central_extension import compile_central_extension
from .central_layers import central_layers, central_sample


# states.json schema 2. The writer and terminal validation in api.py and
# traversal_receipt.py require current[:1000] and the previous layer if smaller.
_TERMINAL_SAMPLE_LIMIT = 1000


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
            # The analytical writer consumes digit vectors. It has no dense
            # u64 address or archive-offset requirement.
            packed = self.plan.rank_for(support, alternate)
            yield self.coordinates.decode_digits(tuple((packed >> i) & 1 for i in range(self.plan.dimension)))


def compile_central_traversal(graph, check, selection_deadline, query_deadline):
    # Never expose a partial polynomial or start publishing before both
    # requested terminal sets have a bounded enumeration.
    check()
    end = query_deadline
    if selection_deadline is not None:
        selection_end = perf_counter() + (selection_deadline - monotonic())
        end = selection_end if end is None else min(end, selection_end)
    if graph.action_kind == "permutation":
        if len(set(graph.start)) > 2:
            return None
        compiler = compile_permutation_coordinates
    else:
        # This proof is binary. Avoid compiling an odd-field chart merely
        # to discard it, especially before a host-only product decoder.
        if any(g["modulo"] != 2 for g in graph._data["action"]["generators"]):
            return None
        compiler = compile_matrix_coordinates
    try:
        coords = compiler(graph, check=check,
                          deadline=None if end is None else monotonic() + (end - perf_counter()))
    except AffineBudgetExceeded:
        return None
    except ValueError as exc:
        if str(exc) != "AFFINE_DIMENSION_LIMIT":
            raise
        return None
    if coords is None or coords.prime != 2:
        return None
    plan = compile_central_extension(coords, deadline=end)
    if plan is None or plan.conflicts is None:
        return None
    counts = central_layers(plan.conflicts, deadline=end)
    if not counts:
        return None
    samples = {}
    for depth in (len(counts)-1, len(counts)-2):
        if depth <= 0 or (depth == len(counts)-2 and counts[depth] >= _TERMINAL_SAMPLE_LIMIT):
            continue
        requested = min(counts[depth], _TERMINAL_SAMPLE_LIMIT)
        values = central_sample(plan.conflicts, depth, requested, deadline=end)
        if values is None:
            return None
        samples[depth] = values
    check()
    return CentralTraversal(coords, plan, counts, samples)
