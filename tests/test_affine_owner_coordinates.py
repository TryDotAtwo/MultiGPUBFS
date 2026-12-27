"""Reproduce transformed kind3 recipes against the original labelled graph."""

import json

import pytest

from multigpubfs import memory_admission as policy
from multigpubfs.graph_definition import GraphDefinition
from multigpubfs.launch import _check_affine_matrix_receipt
from multigpubfs.matrix_native_bridge import FLAG_V2, compile_matrix_structural_bridge


def _dependent_columns():
    # All affine digits are reachable by the last-column translations.
    # The duplicate shears have a common non-axis displacement direction.
    # The last nontrivial map has a two-dimensional displacement span.
    def move(entries):
        matrix = [int(i == j) for i in range(6) for j in range(6)]
        for i, j in entries:
            matrix[6 * i + j] = 1
        return matrix, 3

    translations = [move([(i, 5)]) for i in range(5)]
    shear = move((i, j) for i in range(3) for j in (3, 4))
    mixed = move([(i, 3) for i in range(3)] + [(4, 5)])
    return GraphDefinition.matrix(6, 2, [*translations, shear, shear, shear, mixed, move([])],
                                  [0] * 10 + [1, 2])


@pytest.mark.parametrize("world", [3, 5], ids=["low-digit", "opposite-residues"])
def test_structural_odd_field_owner_and_operator_controls(world):
    graph = _dependent_columns()
    features = _features()
    bridge = compile_matrix_structural_bridge(graph, features)
    source = bridge.coordinates
    assert source.domain == 3**5
    assert len(source.matrix_structure.independent_columns) == 1
    diagnostics = {}
    arm = policy.automatic_affine_coordinates(
        graph, "balanced", features, {}, {}, lambda: [dict(free_bytes=1 << 20)] * world,
        adapter="matrix-structural", compact_allowed=True, diagnostics=diagnostics)
    plans = {entry.recipe.candidate: entry for entry in (arm, *arm.alternatives)}
    assert len(plans) == len(arm.alternatives) + 1
    assert diagnostics["layout_proposal"]["native_admission_required"]
    for objective in ("image", "dual", "owner"):
        name = f"ranked_dense_matrix_structural_layout_{objective}_sparse"
        plan = plans[name]
        control = plans[policy.DENSE_LAYOUT_CONTROLS[name]]
        assert control.recipe.operator == plan.recipe.operator == policy.AFFINE_SPARSE_GENERATION
        assert control.recipe.certificate == bridge.certificate()
        _, env = plan.memory.compile_launch({})
        assert env[policy.DENSE_AFFINE_SPARSE_ENV] == "1"
        assert env[policy.DENSE_AFFINE_ENV] == "matrix-structural"
        request = json.loads(env[policy.DENSE_AFFINE_LAYOUT_ENV])
        changed, certificate = policy._structural_layout_certificate(bridge, request, world)
        assert certificate == plan.recipe.certificate
        assert certificate["device_metadata_words"] == len(bridge.device_metadata) + len(changed.M[0])**2
        assert policy.affine_sparse_program(certificate) == plan.recipe.operator_certificate
        ranks = [dict(bitmap_domain=source.domain, bitmap_coordinate_codec="affine-layout-v1",
                      bitmap_affine_coordinates=certificate) for _ in range(world)]
        _check_affine_matrix_receipt(graph, ranks, "matrix-structural", env, features)

        # Independent physical oracle. Include repeated labels and the self-loop.
        before = after = 0
        for rank in range(source.domain):
            state = source.decode(rank)
            address = changed.encode(state)
            assert changed.decode(address) == state
            for label in range(graph.generator_count):
                child = changed.step(address, label)
                assert changed.decode(child) == tuple(graph.successor(list(state), label))
                after += child % world != address % world
                before += source.step(rank, label) % world != rank % world
        if objective == "owner":
            assert request["schema"] == 2 and request["owner_world"] == world
            proposal = plan.recipe.proposal
            expected = proposal["baseline_model_cost"], proposal["proposed_model_cost"]
            assert proposal["labelled_arcs"] == source.domain * graph.generator_count
            if world == 3:
                assert proposal["crossing_count"] == "EXACT"
                assert (before, after) == expected
                assert after < before
            else:
                assert proposal["crossing_count"] == "UPPER_BOUND"
                assert before <= expected[0] and after <= expected[1]
            print(f"world={world} physical={before},{after} {proposal['crossing_count']}={expected}")


def _features():
    return dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "bitmap_dense_product_rank_v1",
        "permutation_bitmap_position_orbits_v1", "segmented_packet_transport_v1",
        "bitmap_dense_mixed_rank_v1", policy.BITMAP_MIXED_WIDE_ABI, policy.BITMAP_AFFINE_ABI,
        policy.MATRIX_STRUCTURAL_COORDINATES.capability, policy.BITMAP_AFFINE_SPARSE_ABI,
        policy.BITMAP_AFFINE_LAYOUT_ABI, policy.BITMAP_AFFINE_CYCLIC_LAYOUT_ABI, FLAG_V2,
    ), True)


def test_odd_structural_program_can_deliver_counts_without_a_speed_comparison(tmp_path):
    from contextlib import ExitStack
    from copy import deepcopy
    from hashlib import sha256
    from time import monotonic
    from multigpubfs.execution_selection import _coordinate_recipe_evidence, choose_execution
    from multigpubfs.production_selection import LocalPilotResult

    graph = _dependent_columns()
    features = {**_features(), policy.LOCAL_DIRECT_RANK_ABI: True}
    ordinary = policy.automatic_affine_coordinates(
        graph, "balanced", features, {}, {}, lambda: [dict(free_bytes=1 << 20)],
        adapter="matrix-structural", compact_allowed=True, diagnostics={})
    plans = {entry.recipe.candidate: entry for entry in (ordinary, *ordinary.alternatives)}
    plan = next(entry for entry in plans.values() if entry.recipe.request
                and entry.recipe.operator == policy.AFFINE_SPARSE_GENERATION
                and entry.recipe.frontier_bits == 3 and not entry.recipe.color_control)
    key, recipe = plan.recipe.candidate, plan.recipe.evidence()
    domain, cert = plan.rank_domain, plan.recipe.certificate
    rank = dict(bitmap_coordinate_codec=recipe["coordinate_codec"], bitmap_affine_coordinates=cert,
                bitmap_affine_sparse_generation=recipe["generation_operator"]["certificate"],
                bitmap_domain=domain, bitmap_owner_page=0, bitmap_logical_owner=0, bitmap_owner_rows=domain,
                bitmap_storage_bits_per_state=3, bitmap_storage_bytes=24*((domain + 63)//64),
                product_route_generators=graph.generator_count, dense_local_direct_rank=True,
                dense_local_direct_action="mixed", bitmap_frontier="dense",
                resident_codec="dense-ranked-v1", remote_records_sent=0)
    sizes = [len(layer) for layer in graph.exact_layers(domain)]
    report = dict(world=1, segment_memory_by_rank=[rank], graph_digest=graph.digest(),
                  status="COMPLETE", reason="FRONTIER_EXHAUSTED", layer_sizes=sizes,
                  states_sha256=sha256(b"[]").hexdigest(), bfs_seconds=0.2)
    assert _coordinate_recipe_evidence(report, domain, recipe, candidate=key)
    wrong = deepcopy(report)
    wrong["segment_memory_by_rank"][0]["bitmap_affine_sparse_generation"]["mode"] = "different"
    assert _coordinate_recipe_evidence(wrong, domain, recipe, candidate=key) is None
    with ExitStack() as stack:
        result = LocalPilotResult(stack, tmp_path / "out")

        def launch(name, target, depth, end):
            from multigpubfs.process_control import ProfileBudgetExpired
            if name != key:
                raise ProfileBudgetExpired("not measured")
            target.mkdir()
            (target / "states.json").write_bytes(b"[]")
            result.capture(name, target, report, layout_graph=graph)
            return report

        control = plan.recipe.coordinate_control
        chosen, decision = choose_execution(
            graph, (control, key), "balanced", monotonic()+60, launch,
            dense_domains={control: domain, key: domain},
            dense_recipes={k: plans[k].recipe.evidence() for k in (control, key)},
            capture_counts=result.confirm_direct_counts, retained_counts=result.can_publish_counts)
        assert chosen == key and decision["speed_status"] == "UNVERIFIED"
        assert not result.can_publish_counts(dict(decision, reused=True))
        assert result.publish(decision) is report
        assert decision["production_result_source"] == "COMPLETED_UNRATED_LOCAL_PILOT"
