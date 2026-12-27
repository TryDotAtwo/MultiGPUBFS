"""Independent tiny-box oracle plus symbolic cases too large to enumerate."""
from bisect import bisect_right
from itertools import accumulate, product
from types import SimpleNamespace

import pytest

from multigpubfs.affine_interval_measure import interval_measure


def _action(p, width, labels):
    return SimpleNamespace(prime=p, domain=p ** width, M=tuple(m for m, _ in labels),
                           c=tuple(v for _, v in labels))


def _oracle(action, world):
    p, n = action.prime, action.domain
    rows, extra = divmod(n, world)
    cuts = tuple(accumulate([rows + 1] * extra + [rows] * (world - extra)))[:-1]
    by_source, by_label = [0] * world, [0] * len(action.M)
    incoming = [0] * world
    for rank in range(n):
        source = bisect_right(cuts, rank)
        x = [(rank // p ** j) % p for j in range(len(action.c[0]))]
        for label, (matrix, bias) in enumerate(zip(action.M, action.c)):
            child = 0
            for row, value in reversed(tuple(zip(matrix, bias))):
                child = child * p + (value + sum(a * b for a, b in zip(row, x))) % p
            if bisect_right(cuts, child) != source:
                incoming[bisect_right(cuts, child)] += 1
                by_source[source] += 1
                by_label[label] += 1
    return dict(total=sum(by_source), by_source=tuple(by_source), by_destination=tuple(incoming),
                by_label=tuple(by_label),
                guaranteed_local_labels=by_label.count(0), scope="FULL_COORDINATE_DOMAIN", exact=True)


def test_all_two_digit_affine_maps_including_collapsed_outputs():
    # All row ranks, pivot orders, offsets and balanced partitions in a
    # small odd field. Repeat labels deliberately and keep the original order.
    p = 3
    labels = [((values[:2], values[2:4]), values[4:]) for values in product(range(p), repeat=6)]
    action = _action(p, 2, labels + labels[::-1])
    for world in range(2, action.domain + 1):
        assert interval_measure(action, world) == _oracle(action, world)


@pytest.mark.parametrize("p,width,world", [(2, 6, 5), (3, 4, 7), (5, 3, 25), (7, 3, 11), (31, 1, 6)])
def test_unequal_cuts_repeated_matrices_and_dependent_prefixes(p, width, world):
    labels = []
    for shift in range(width):
        # Reverse and rotate the input pivots, then introduce dependent rows.
        perm = tuple(tuple(int((i + j - shift) % width == 0) for j in range(width)) for i in range(width))
        dense = tuple(tuple((a + i * j + 1) % p for j, a in enumerate(row)) for i, row in enumerate(perm))
        singular = tuple(dense[0] for _ in range(width))
        for matrix in (perm, dense, singular):
            labels.extend((matrix, tuple((i + k * i + k) % p for i in range(width))) for k in (0, 1, p - 1))
    action = _action(p, width, labels)
    assert interval_measure(action, world) == _oracle(action, world)


def test_wide_non_aligned_binary_intervals_and_locally_free_digits():
    r = 63
    identity = tuple(tuple(int(i == j) for j in range(r)) for i in range(r))
    low = (identity, (1,) + (0,) * (r - 1))
    high = (identity, (0,) * (r - 1) + (1,))
    action = _action(2, r, [low, high, low])
    # The low-bit involution crosses just the odd first boundary in a
    # three-way split of 2**63. The high bit flips the owner on aligned cuts.
    odd = interval_measure(_action(2, r, [low]), 3)
    assert odd["by_source"] == (1, 1, 0) and odd["total"] == 2
    even = interval_measure(action, 128)
    assert even["by_label"] == (0, action.domain, 0)
    assert even["by_source"] == (action.domain // 128,) * 128
    assert even["guaranteed_local_labels"] == 2


def test_large_odd_field_reflection_and_check_propagation():
    p = (1 << 31) - 1
    # Complementing both base-p digits gives y=N-1-x. Only the middle
    # element of an odd box remains with its original owner at a half cut.
    action = _action(p, 2, [(((p - 1, 0), (0, p - 1)), (p - 1, p - 1))])
    result = interval_measure(action, 2)
    assert result["by_source"] == (action.domain // 2,) * 2
    assert result["total"] == action.domain - 1

    stopped = RuntimeError("CANCELLED")

    def cancel():
        raise stopped

    with pytest.raises(RuntimeError) as caught:
        interval_measure(action, 2, check=cancel)
    assert caught.value is stopped


def test_peak_load_can_move_to_the_same_owner_in_both_directions():
    from fractions import Fraction
    from multigpubfs.resident_route import _logical_exposure

    def load(incoming):
        return dict(total=12, by_source=(6, 3, 3), by_destination=incoming,
                    exact=True, scope="FULL_COORDINATE_DOMAIN")

    # Both one-way peaks and total volume agree. With equal prices
    # the busiest owner handles 12 records instead of 9.
    proof = dict(canonical_measure=load((3, 6, 3)), proposed_measure=load((6, 3, 3)))
    assert _logical_exposure(dict(basis_proof=proof)) == Fraction(4, 3)
    proof["proposed_measure"]["by_destination"] = (6, 3, 2)
    assert _logical_exposure(dict(basis_proof=proof)) is None


@pytest.mark.parametrize("nodes", [(0, 0, 1, 1, 2), (0, 1, 0, 2, 1), (0, 1, 2, 3, 4)])
def test_node_marginals_count_remote_preimages_only(nodes):
    # The last map is singular, and its duplicate is a distinct label.
    swap = (((0, 1), (1, 0)), (1, 2))
    collapse = (((1, 0), (0, 0)), (0, 1))
    graph = _action(3, 2, [swap, collapse, collapse])
    n = len(set(nodes))
    send, receive = [0]*n, [0]*n
    cuts = (2, 4, 6, 8)
    for x in range(graph.domain):
        a, b = x % 3, x // 3
        src = nodes[bisect_right(cuts, x)]
        for y in ((b+1) % 3 + 3*((a+2) % 3), a+3, a+3):
            dst = nodes[bisect_right(cuts, y)]
            if src != dst:
                send[src] += 1
                receive[dst] += 1
    result = interval_measure(graph, len(nodes), rank_nodes=nodes)
    remote = result.pop("inter_node")
    assert result == _oracle(graph, len(nodes))
    assert remote["by_source"] == tuple(send)
    assert remote["by_destination"] == tuple(receive)
    assert remote["total"] == sum(send)



def test_equal_value_layouts_do_not_introduce_avoidable_network_load(monkeypatch):
    from multigpubfs import memory_admission, resident_route

    def exposure(delta):
        action = _action(2, 2, [(((1, 0), (0, 1)), delta)])
        return interval_measure(action, 4, rank_nodes=("a", "a", "b", "b"))

    local, remote = exposure((1, 0)), exposure((0, 1))
    assert local["by_source"] == remote["by_source"]
    proposals = {}
    for key, measure in (("cross", remote), ("within", local)):
        proof = dict(canonical_measure=local, proposed_measure=measure)
        proposals[key] = dict(coordinate_proposal=dict(
            model_target="AFFINE_INTERVAL_CROSSINGS", basis_proof=proof))
    monkeypatch.setattr(memory_admission, "DENSE_LAYOUT_CONTROLS", dict.fromkeys(proposals, "base"))
    monkeypatch.setattr(resident_route, "layout_probe_value", lambda *a, **k: dict(
        probe=True, posteriors={"same": {"net_seconds": {"growth": 1.}}}))
    base = dict(candidate="base", layer_sizes=[1], fixed_domain=dict(domain=4),
                wall_seconds=1., native_seconds=1.)
    evidence = dict(dense_plan_recipes=proposals)
    selected, _ = resident_route.next_layout(evidence, proposals, {"base": base}, base, {}, 10.)
    assert selected == "within"
    assert evidence["resident_layout_offers"][0]["network_load_unbounded"]


def test_external_schedule_orders_optional_interval_probes_without_moving_controls(tmp_path):
    from time import monotonic
    from multigpubfs import GraphDefinition
    from multigpubfs._topspin import FrontierUnavailable
    from multigpubfs.execution_selection import _compare_execution
    from multigpubfs.memory_admission import DENSE_LAYOUT_CONTROLS

    cross = "ranked_dense_affine_matrix_layout_interval_aggregate"
    near = "ranked_dense_affine_matrix_layout_interval_support"
    control = DENSE_LAYOUT_CONTROLS[cross]
    assert DENSE_LAYOUT_CONTROLS[near] == control
    graph = GraphDefinition.matrix(2, 1, [([1, 0, 0, 1], 2)], [0, 1])

    def measure(delta):
        action = _action(2, 2, [(((1, 0), (0, 1)), delta)])
        return interval_measure(action, 4, rank_nodes=(0, 0, 1, 1))

    first = measure((1, 0))
    recipes = {}
    for key, after in ((cross, measure((0, 1))), (near, first)):
        recipes[key] = dict(coordinate_proposal=dict(model_target="AFFINE_INTERVAL_CROSSINGS",
                             basis_proof=dict(canonical_measure=first, proposed_measure=after)))
    calls = []

    def launch(key, *_a, **_kw):
        calls.append(key)
        if key == "current":
            return dict(status="INCOMPLETE", reason="PROFILE_LAYER_LIMIT", layer_sizes=[1, 1],
                        bfs_seconds=.001)
        raise FrontierUnavailable("no native rank in scheduling fixture")

    schedule = dict(evidence_key="external_launch_schedule", candidates=["current", control])
    _, evidence = _compare_execution(
        graph, ["current", control, cross, near], "balanced", monotonic()+30, launch,
        pull_cohort=schedule, dense_recipes=recipes, pilot_directory=tmp_path, pilot_depth=1,
        reference_prefix=dict(layer_sizes=[1], stop="WORK_LIMIT"))
    assert calls == ["current", control, near, cross]
    assert evidence["interval_probe_order"][0][1]["network_load_unbounded"]
