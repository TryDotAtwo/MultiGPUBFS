"""End-to-end admission of jointly transformed balanced rank intervals."""
import json

from multigpubfs import memory_admission as memory
from multigpubfs.graph_definition import GraphDefinition
from multigpubfs.physical_coordinates import verifies_layout_program


def _action(prime):
    # Two interleaved direct summands of dimensions 2 and 3 with weights
    # 2 and 3. Over GF(3) on four owners, split counts for k=2,3,5 are
    # (27,81,243) in aggregate and (7,34,61) at the busiest source.
    # Thus their optimal whole-block orders differ.
    def move(axis, *shears):
        a = [[int(i == j) for j in range(6)] for i in range(6)]
        a[axis][5] = 1
        for i, j in shears:
            a[i][j] = 1
        return sum(a, []), prime
    labels = [move(0), move(3, (0, 3)), move(1), move(2), move(4, (1, 2), (2, 4))]
    return GraphDefinition.matrix(6, 1, labels, [0] * 5 + [1])


def _catalog(graph, world, *, joint=True, colors=True, preset="balanced"):
    features = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "bitmap_dense_product_rank_v1",
        "permutation_bitmap_position_orbits_v1", "segmented_packet_transport_v1",
        "bitmap_dense_mixed_rank_v1", memory.BITMAP_MIXED_WIDE_ABI, memory.BITMAP_AFFINE_ABI,
        memory.BITMAP_AFFINE_LAYOUT_ABI, memory.BITMAP_AFFINE_INTERVAL_ABI,
        memory.BITMAP_MIXED_INTERVAL_ABI, memory.DENSE_COLOR_ABI,
        memory.BITMAP_AFFINE_DELTA_ABI, memory.BITMAP_AFFINE_SPARSE_ABI,
        memory.BITMAP_AFFINE_BINARY_ABI,
    ), True)
    if joint:
        features[memory.BITMAP_AFFINE_INTERVAL_LAYOUT_ABI] = True
    if colors:
        features[memory.BITMAP_MIXED_INTERVAL_COLOR_ABI] = True
    status = {}
    arm = memory.automatic_affine_coordinates(
        graph, preset, features, {}, {}, lambda: [{"free_bytes": 1 << 20}] * world,
        adapter="matrix", compact_allowed=True, diagnostics=status)
    assert arm, status
    plans = {a.recipe.candidate: a for a in (arm, *arm.alternatives)}
    assert len(plans) == len(arm.alternatives) + 1
    assert plans.keys() == status["candidate_recipes"].keys()
    return plans


def _joint(plans):
    return [a for a in plans.values() if a.recipe.request and a.recipe.owner_layout == "mixed-rank-interval"]


def test_two_physical_objectives_and_all_matched_intervals():
    graph = _action(3)
    plans = _catalog(graph, 4, preset="maxmemory")
    joint = _joint(plans)
    assert {a.recipe.proposal["construction"] for a in joint} == {"interval_aggregate", "interval_busiest"}
    assert {a.recipe.route_geometry for a in joint} == {"requested", "balanced"}
    assert {a.recipe.frontier_bits for a in joint} == {2, 3}
    assert {a.recipe.operator for a in joint} == {None, memory.AFFINE_SPARSE_DELTA_GENERATION}
    transforms = set()
    for arm in joint:
        recipe = arm.recipe
        control = plans[memory.DENSE_LAYOUT_CONTROLS[recipe.candidate]].recipe
        assert control.owner_layout == "mixed-rank-interval" and control.request is None
        assert control.generation == recipe.generation == "direct"
        assert control.operator == recipe.operator
        assert control.frontier_bits == recipe.frontier_bits
        assert control.color_control == recipe.color_control
        assert control.route_geometry == recipe.route_geometry
        assert control.logical_owners == recipe.logical_owners
        assert recipe.certificate["layout"]["canonical"] == control.certificate
        options, env = arm.memory.compile_launch({})
        assert "bitmap_owner_layout" not in options
        assert env[memory.MIXED_INTERVAL_ENV] == "1"
        assert json.loads(env[memory.DENSE_AFFINE_LAYOUT_ENV])["schema"] == 3
        evidence = recipe.evidence()
        transforms.add(evidence["coordinate_request_digest"])
        assert verifies_layout_program(recipe.certificate, evidence["coordinate_request_digest"], 4, "matrix")
        proof = evidence["coordinate_proposal"]["basis_proof"]
        for key in ("canonical_measure", "proposed_measure"):
            count = proof[key]
            assert count["exact"] and count["scope"] == "FULL_COORDINATE_DOMAIN"
            assert sum(count["by_label"]) == count["total"] == sum(count["by_source"])
            assert len(count["by_label"]) == graph.generator_count
        assert recipe.proposal["proposed_model_cost"] <= proof["proposed_bound"] <= proof["block_bound"]
        if recipe.frontier_bits == 2:
            assert env[memory.DENSE_COLOR_BITS_ENV] == "2"
            assert plans[control.control].recipe.color_control
    assert len(transforms) == 2


def test_abi_and_decoder_eligibility_are_independent():
    graph = _action(2)
    legacy = _catalog(graph, 3, joint=False)
    assert not _joint(legacy)
    assert any(row.recipe.owner_layout == "mixed-rank-interval" for row in legacy.values())
    plans = _catalog(graph, 3, colors=False)
    joint = _joint(plans)
    assert any(a.recipe.operator == memory.AFFINE_BINARY_DELTA_GENERATION for a in joint)
    for arm in plans.values():
        recipe = arm.recipe
        if recipe.owner_layout != "mixed-rank-interval":
            continue
        assert recipe.frontier_bits == 3 and not recipe.color_control
        assert recipe.generation == "direct" and recipe.expansion == "push"
        assert recipe.operator_certificate is None or recipe.operator_certificate["mixed_rank_action"]
