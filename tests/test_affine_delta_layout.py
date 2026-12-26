"""Matched affine generation with either fixed owner digits or exact repartition."""

import json

import pytest

from multigpubfs import GraphDefinition, memory_admission as policy
from multigpubfs.affine_coordinates import AffineBudgetExceeded, compile_matrix_coordinates, compile_permutation_coordinates
from multigpubfs.execution_selection import _screening_cohort
from multigpubfs.physical_coordinates import AffineLayoutHardware, compile_delta_layout


def _actions(p, width, *, mixed=True, extra_labels=False):
    # S=diag(1,I+J), J all ones. Since p divides width-1, S^-1=diag(1,I-J).
    assert (width - 1) % p == 0
    n = width + 1
    shift = int(mixed)
    vectors = [[(int(i == j) + shift * int(0 < i < width and j > 0)) % p
                for i in range(n)] for j in range(width)]
    duals = [[(int(i == j) - shift * int(0 < i < width and j > 0)) % p
              for i in range(n)] for j in range(width)]
    seed = [0] * width + [1]
    moves = []
    for conditional in (False, True):
        for j, image in enumerate(vectors):
            probe = duals[(j + 1) % width] if conditional else seed
            moves.append(([(int(a == b) + image[a] * probe[b]) % p
                           for a in range(n) for b in range(n)], p))
    if extra_labels:
        moves += [moves[width + 1], ([int(a == b) for a in range(n) for b in range(n)], p)]
    return GraphDefinition.matrix(n, 1, moves, seed)


def _catalog(graph, world, *, features=None, env=None, adapter="matrix"):
    caps = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        policy.BITMAP_AFFINE_ABI, policy.BITMAP_AFFINE_BINARY_ABI, policy.BITMAP_MIXED_WIDE_ABI,
        policy.BITMAP_AFFINE_LAYOUT_ABI, policy.BITMAP_AFFINE_SPARSE_ABI, policy.LOCAL_DIRECT_RANK_ABI,
        "segmented_packet_transport_v1", "bitmap_dense_product_rank_v1", "bitmap_dense_mixed_rank_v1",
    ), True)
    diagnostics = {}
    first = policy.automatic_affine_coordinates(
        graph, "balanced", {**caps, **(features or {})}, env or {}, {}, lambda: [{"free_bytes": 3 << 30}] * world,
        adapter=adapter, compact_allowed=True, diagnostics=diagnostics,
    )
    assert first is not None, diagnostics.get("reason")
    return {arm.recipe.candidate: arm for arm in (first, *first.alternatives)}


@pytest.mark.parametrize("p,width,world", [(2, 5, 2), (3, 4, 3), (3, 4, 1)])
def test_delta_program_preserves_every_labeled_step_owner_and_inverse(p, width, world):
    graph = _actions(p, width, extra_labels=True)
    original = compile_matrix_coordinates(graph, precompress=False)
    program = policy.affine_binary_program if p == 2 else policy.affine_sparse_program
    layout = compile_delta_layout(original, AffineLayoutHardware(owner_axes=() if world == 1 else (0,)),
                                  program=program)
    coordinates = layout.coordinates
    assert layout.selected_cost.total < layout.baseline_cost.total
    assert coordinates.domain == original.domain == p ** width
    assert coordinates.labels == original.labels
    for rank in range(original.domain):
        state = original.decode(rank)
        transformed = coordinates.encode(state)
        assert coordinates.decode(transformed) == state
        assert transformed % world == rank % world
        for label in range(graph.generator_count):
            assert coordinates.decode(coordinates.step(transformed, label)) == tuple(
                graph.successor(list(state), label))
    arms = _catalog(graph, world)
    assert any(arm.recipe.coordinate_control in arms for arm in arms.values())


@pytest.mark.parametrize("prime,width,world", [(3, 4, 2), (5, 6, 2), (3, 4, 6)])
def test_cyclic_layout_binds_world_and_repartitions_the_exact_rank(prime, width, world):
    from multigpubfs.launch import _check_affine_matrix_receipt
    from multigpubfs.physical_coordinates import certify_affine_basis

    graph = _actions(prime, width, extra_labels=True)
    control = "ranked_dense_affine_matrix_sparse"
    layout = "ranked_dense_affine_matrix_layout_sparse"
    old = _catalog(graph, world)
    assert control in old and layout not in old
    caps = {policy.BITMAP_AFFINE_CYCLIC_LAYOUT_ABI: True}
    arms = _catalog(graph, world, features=caps)
    chosen = arms[layout]
    assert chosen.recipe.coordinate_control == control
    environment = chosen.memory.compile_launch({})[1]
    request = json.loads(environment[policy.DENSE_AFFINE_LAYOUT_ENV])
    assert request["schema"] == 2 and request["owner_axes"] == []
    assert request["owner_mode"] == "cyclic_rank" and request["owner_world"] == world
    certificate = chosen.recipe.certificate
    assert certificate["layout"]["execution_status"] == "NATIVE_CYCLIC_LAYOUT_V2"
    assert certificate["layout"]["canonical"] == arms[control].recipe.certificate
    report = dict(bitmap_coordinate_codec="affine-layout-v1", bitmap_affine_coordinates=certificate,
                  bitmap_domain=prime ** width)
    _check_affine_matrix_receipt(graph, [report] * world, "matrix", environment, caps)
    with pytest.raises(RuntimeError, match="LAYOUT_CANONICAL_BINDING"):
        _check_affine_matrix_receipt(graph, [report] * (world + 1), "matrix", environment, caps)
    source = compile_matrix_coordinates(graph, precompress=False)
    changed = certify_affine_basis(source, request["transform"])
    # GF(3) exercises all edges. For the larger GF(5) domain check unit
    # directions and the last local word across the rank boundary.
    rows = range(source.domain) if prime == 3 else [0, *(prime ** i for i in range(width)), source.domain - 1]
    reassigned = False
    for rank in rows:
        state = source.decode(rank)
        transformed = changed.encode(state)
        reassigned |= rank % world != transformed % world
        for label in range(graph.generator_count):
            local, owner = divmod(changed.step(transformed, label), world)
            assert changed.decode(local * world + owner) == tuple(graph.successor(list(state), label))
    assert reassigned


def test_physical_binary_case_has_a_matched_operator_and_unchanged_owner_digit():
    arms = _catalog(_actions(2, 21), 2)
    control, changed = "ranked_dense_affine_matrix_binary", "ranked_dense_affine_matrix_layout_binary"
    before, after = arms[control], arms[changed]
    assert before.recipe.operator_certificate["program_words"] == 892
    assert after.recipe.operator_certificate["program_words"] == 172
    assert after.recipe.coordinate_control == control
    assert after.recipe.certificate["layout"]["canonical"] == before.recipe.certificate
    assert after.rank_domain == before.rank_domain == 1 << 21
    assert all(arm.recipe.operator is not None for arm in arms.values() if arm.recipe.coordinate_control)
    launch = after.memory.compile_launch({})[1]
    request = json.loads(launch[policy.DENSE_AFFINE_LAYOUT_ENV])
    assert request["owner_axes"] == [0] and request["transform"][0] == [1] + [0] * 20
    assert launch[policy.DENSE_AFFINE_BINARY_ENV] == launch["MGBFS_DENSE_PRODUCT_RANK"] == "1"
    recipes = {key: arm.recipe.evidence() for key, arm in arms.items()}
    assert recipes[changed]["coordinate_proposal"]["model_target"] == "AFFINE_DELTA_PROGRAM_WORDS"
    assert _screening_cohort(("current", "other", control, changed), 3, "balanced",
                             dense_recipes=recipes) == ("current", control, changed)


def test_permutation_hull_is_not_a_full_orbit_certificate():
    moves = []
    for i, j in [(1, 2), (1, 3), (1, 4), (0, 5), (0, 1)]:
        move = list(range(6))
        move[i], move[j] = j, i
        moves.append(move)
    graph = GraphDefinition.permutation(moves, [1, 0, 0, 0, 0, 0])
    source = compile_permutation_coordinates(graph)
    layout = compile_delta_layout(source, AffineLayoutHardware(owner_axes=(0,)), program=policy.affine_binary_program)
    coordinates = layout.coordinates
    assert coordinates.domain == 32 and not coordinates.full_orbit
    assert len({coordinates.encode(tuple(int(i == bit) for i in range(6))) for bit in range(6)}) == 6
    assert any(arm.recipe.coordinate_control for arm in _catalog(graph, 2, adapter="permutation").values())


def test_delta_search_skips_no_gain_missing_abi_pins_and_unproved_geometry():
    graph = _actions(2, 5)
    source = compile_matrix_coordinates(graph, precompress=False)
    with pytest.raises(AffineBudgetExceeded):
        compile_delta_layout(source, AffineLayoutHardware(), program=policy.affine_binary_program, maximum_work=1)
    for arms in (
        _catalog(_actions(2, 5, mixed=False), 2),
        _catalog(graph, 3),
        _catalog(graph, 2, features={policy.BITMAP_AFFINE_LAYOUT_ABI: False}),
        _catalog(graph, 2, env={policy.DENSE_AFFINE_LAYOUT_ENV: "0"}),
        _catalog(graph, 2, env={policy.DENSE_AFFINE_BINARY_ENV: "0"}),
    ):
        assert not any(arm.recipe.coordinate_control for arm in arms.values())


def test_binary_owner_flag_changes_the_label_cut_on_the_actual_launch_path():
    from multigpubfs.launch import _check_affine_matrix_receipt
    from multigpubfs.physical_coordinates import certify_affine_basis

    masks = [1, 1, 1, 2, 4, 3]
    moves = [([int(i == j) ^ int(i < 3 and j == 3 and m >> i & 1)
               for i in range(4) for j in range(4)], 2) for m in masks]
    graph = GraphDefinition.matrix(4, 1, moves, [0, 0, 0, 1])
    features = {policy.BITMAP_AFFINE_CYCLIC_LAYOUT_ABI: True}
    plans = _catalog(graph, 2, features=features)
    original = compile_matrix_coordinates(graph, precompress=False)
    alternative = next(p for p in plans.values() if p.recipe.operator and
                       (p.recipe.proposal or {}).get("construction") == "owner")
    assert alternative.recipe.coordinate_control in plans
    env = alternative.memory.compile_launch({})[1]
    request = json.loads(env[policy.DENSE_AFFINE_LAYOUT_ENV])
    assert request["schema"] == 2 and request["owner_world"] == 2
    changed = certify_affine_basis(original, request["transform"])
    report = dict(bitmap_coordinate_codec="affine-layout-v1", bitmap_affine_coordinates=alternative.recipe.certificate,
                  bitmap_domain=original.domain)
    _check_affine_matrix_receipt(graph, [report] * 2, "matrix", env, features)
    proposal = alternative.recipe.proposal
    for rank in range(original.domain):
        mapped = changed.encode(original.decode(rank))
        before = after = 0
        for label in range(len(masks)):
            target = original.step(rank, label)
            encoded = changed.step(mapped, label)
            assert changed.decode(encoded) == original.decode(target)
            before += (rank ^ target) & 1
            after += (mapped ^ encoded) & 1
        assert before == proposal["before"]["remote_labels"]
        assert after == proposal["after"]["remote_labels"]
        # The masks span the whole space. A nonzero owner bit must change
        # on at least one label. This construction attains that bound here.
        assert after == 1 < before
