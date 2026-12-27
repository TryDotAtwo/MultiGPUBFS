"""A dense scalar address fits even when two historical work counters overflow."""

from struct import calcsize

import pytest

from multigpubfs import GraphDefinition, host_memory, memory_admission as policy
from multigpubfs.affine_coordinates import AFFINE_RESOURCE_ABI, LEGACY_AFFINE_WORK, AffineBudgetExceeded
from multigpubfs.launch import _check_affine_matrix_receipt
from multigpubfs.matrix_native_bridge import FLAG_V2
from multigpubfs.physical_coordinates import legacy_layout_work


def _graph(bits):
    # Translations reach the full cube. The remaining labels are genuine
    # state-dependent shears, so the native identity shortcut cannot mask
    # the old Q limit. One affine point and a basis determine every label.
    n = bits + 1
    moves = []
    translations = [(i, bits) for i in range(bits)]
    shears = [(i, j) for i in (0, 1) for j in range(bits) if i != j]
    for i, j in translations + shears:
        matrix = [int(a == b) for a in range(n) for b in range(n)]
        matrix[n * i + j] = 1
        moves.append((matrix, 2))
    return GraphDefinition.matrix(n, 1, moves, [0] * bits + [1])


def _catalogue(graph, *, current=True, deadline=None):
    capabilities = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "bitmap_dense_product_rank_v1",
        "permutation_bitmap_position_orbits_v1", "segmented_packet_transport_v1",
        "bitmap_dense_mixed_rank_v1", policy.BITMAP_MIXED_WIDE_ABI, policy.BITMAP_AFFINE_ABI,
        policy.BITMAP_AFFINE_BINARY_ABI, policy.BITMAP_AFFINE_LAYOUT_ABI,
        policy.BITMAP_AFFINE_CYCLIC_LAYOUT_ABI, FLAG_V2,
    ), True)
    if current:
        capabilities[AFFINE_RESOURCE_ABI] = True
    diagnostics, cache = {}, {}
    arm = policy.automatic_affine_coordinates(
        graph, "balanced", capabilities, {}, {}, lambda: [dict(free_bytes=16 << 30)] * 2,
        adapter="matrix", compact_allowed=True, diagnostics=diagnostics, deadline=deadline,
        semantic_cache=cache)
    return arm, diagnostics, cache, capabilities


def large_layout_proof():
    graph = _graph(32)
    legacy, status, cache, _ = _catalogue(graph, current=False)
    source, _ = cache["matrix"]
    assert legacy is not None and legacy.rank_domain == 2**32
    limit = status["layout_proposal"]
    assert limit["reason"] == "BITMAP_AFFINE_LAYOUT_WORK_LIMIT"
    assert limit["missing_capability"] == AFFINE_RESOURCE_ABI
    assert limit["required_work"] == legacy_layout_work(source) > LEGACY_AFFINE_WORK
    assert not any(plan.recipe.request for plan in (legacy, *legacy.alternatives))

    arm, status, _, caps = _catalogue(graph)
    assert status["layout_proposal"]["native_admission_required"]
    plans = {plan.recipe.candidate: plan for plan in (arm, *arm.alternatives)}
    key = "ranked_dense_affine_matrix_layout_owner_binary"
    plan = plans[key]
    control = plans[policy.DENSE_LAYOUT_CONTROLS[key]]
    certificate = plan.recipe.certificate
    assert control.recipe.certificate == certificate["layout"]["canonical"]
    assert plan.recipe.operator_certificate["mode"] == "binary-delta-rows-v1"
    # Count only Q M Q^-1 and L B'. These products alone exceeded the
    # independent receipt ceiling, even if all other checks were free.
    r, w = len(source.basis), len(source.origin)
    floor = graph.generator_count * (2 * r**3 + w**2 * r)
    assert floor > 8_000_000
    _, env = plan.memory.compile_launch({})
    ranks = [dict(bitmap_domain=source.domain, bitmap_coordinate_codec="affine-layout-v1",
                  bitmap_affine_coordinates=certificate) for _ in range(2)]
    _check_affine_matrix_receipt(graph, ranks, "matrix", env, caps)
    with pytest.raises(AffineBudgetExceeded, match="AFFINE_COMPILE_DEADLINE"):
        _check_affine_matrix_receipt(graph, ranks, "matrix", env, caps, deadline=0)
    print("owner domain", source.domain, "legacy work", limit["required_work"], "replay floor", floor)
    return dict(graph=graph.to_dict(), request=env[policy.DENSE_AFFINE_LAYOUT_ENV],
                certificate=certificate, program=plan.recipe.operator_certificate)


def test_negotiated_layout_and_replay():
    large_layout_proof()


def test_actual_memory_or_request_expiry_refuses_before_publishing(monkeypatch):
    graph = _graph(3)
    required = graph.generator_count * graph.state_elements**2 * calcsize("P")
    monkeypatch.setattr(host_memory, "inventory", lambda: {"available_bytes": required - 1})
    arm, status, _, _ = _catalogue(graph)
    assert arm is None and status["reason"] == "AFFINE_MAP_STORAGE_UNAVAILABLE"
    assert status["map_reference_bytes"] == required > status["available_host_bytes"]
    arm, status, _, _ = _catalogue(graph, deadline=0)
    assert arm is None and status["reason"] == "AFFINE_COMPILE_DEADLINE"
