"""Small semantic oracle for the owner's mathematical certificate, no timings."""
from collections import Counter
from itertools import permutations

import pytest

from multigpubfs.affine_coordinates import _Budget, compile_matrix_coordinates
from multigpubfs.affine_interval_plan import optimal_blocks, plan_intervals, split_costs
from multigpubfs.physical_coordinates import AffineLayoutHardware
from multigpubfs.graph_definition import GraphDefinition
from multigpubfs.owner_layout_evidence import _balanced_interval_owner


def graph_with_coupled_spans():
    # A shear and a translation span intersect. The other directions
    # have different multiplicities. Preserve identity and duplicate labels.
    unit = [[int(i == j) for j in range(5)] for i in range(5)]
    def move(*pairs):
        a = [row[:] for row in unit]
        for i, j in pairs:
            a[i][j] = 1
        return sum(a, []), 3
    ops = [*(move((i, 4)) for i in range(4)), move((0, 1), (2, 3)), move((0, 4)), move()]
    return GraphDefinition.matrix(5, 1, ops, [0]*4 + [1])


@pytest.mark.parametrize("objective", ("aggregate", "busiest"))
def test_block_bound_keeps_labels_and_does_not_assume_divisible_owner_lengths(objective):
    graph = graph_with_coupled_spans()
    source = compile_matrix_coordinates(graph, precompress=False, maximum_work=None)
    world = 5
    owner = lambda rank: _balanced_interval_owner(rank, source.domain, world)
    plan, proof = plan_intervals(source, AffineLayoutHardware(), world, objective=objective)
    assert sorted(proof["dimension_multiplicity"]) == [(1, 1), (1, 1), (2, 4)]
    q = plan.coordinates
    sent = Counter()
    for i in range(source.domain):
        original = source.decode(i)
        a = q.encode(original)
        assert q.decode(a) == original
        for label in range(graph.generator_count):
            b = q.step(a, label)
            assert q.decode(b) == tuple(graph.successor(list(original), label))
            sent[owner(a)] += owner(a) != owner(b)
    observed = sum(sent.values()) if objective == "aggregate" else max(sent.values())
    assert observed <= plan.selected_cost.total <= proof["block_bound"]
    assert plan.selected_cost.exact is False
    lengths = [d for d, _ in proof["dimension_multiplicity"]]
    assert sum(lengths) == len(source.basis)


def test_dp_minimizes_whole_block_bound_over_all_orders():
    groups = (((0, 1), 5), ((2,), 1), ((3, 4, 5), 7), ((6,), 6))
    costs = split_costs(3**7, 3, 7, 11)
    _, optimum, _ = optimal_blocks(groups, costs, _Budget(None, None, None))
    def price(order):
        end = total = 0
        for group, weight in order:
            end += len(group)
            total += weight*costs[end]
        return total
    assert optimum == min(map(price, permutations(groups)))
