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


@pytest.mark.parametrize("objective", ("aggregate", "busiest", "support"))
def test_block_bound_keeps_labels_and_does_not_assume_divisible_owner_lengths(objective):
    graph = graph_with_coupled_spans()
    source = compile_matrix_coordinates(graph, precompress=False, maximum_work=None)
    world = 5
    owner = lambda rank: _balanced_interval_owner(rank, source.domain, world)
    plan, proof = plan_intervals(source, AffineLayoutHardware(), world, objective=objective)
    if objective == "support":
        assert sum(proof["labels_by_highest_digit"]) == graph.generator_count - 1
        assert proof["support_bound"] == plan.selected_cost.total
    else:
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
    observed = sum(sent.values()) if objective != "busiest" else max(sent.values())
    assert observed <= plan.selected_cost.total
    assert plan.selected_cost.exact is False
    if objective != "support":
        assert plan.selected_cost.total <= proof["block_bound"]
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


def test_interval_receipt_binds_route_rank_world_and_every_action():
    import json
    from hashlib import sha256
    from multigpubfs.matrix_native_bridge import _certificate
    from multigpubfs.physical_coordinates import native_layout_certificate, verifies_layout_program

    graph = graph_with_coupled_spans()
    x = compile_matrix_coordinates(graph, precompress=False, maximum_work=None)
    world = 5
    plan, _ = plan_intervals(x, AffineLayoutHardware(), world)
    canonical = json.loads(json.dumps(_certificate(x)))
    request = plan.native_request(canonical, interval_owner_world=world)
    digest = sha256(request.encode("ascii")).hexdigest()
    req = json.loads(request)
    cert = native_layout_certificate(canonical, plan.coordinates, req, world)
    assert cert["layout"]["execution_status"] == "NATIVE_INTERVAL_LAYOUT_V3"
    assert verifies_layout_program(cert, digest, world, "matrix")
    assert not verifies_layout_program(cert, digest, world + 1, "matrix")
    with pytest.raises(ValueError, match="OWNER_PROOF"):
        plan.native_request(canonical, cyclic_owner_world=world, interval_owner_world=world)
    with pytest.raises(ValueError, match="BINDING"):
        native_layout_certificate(canonical, plan.coordinates, dict(req, owner_mode="cyclic_rank"), world)
    cert["move_deltas"][-1][0] = 1
    assert not verifies_layout_program(cert, digest, world, "matrix")
