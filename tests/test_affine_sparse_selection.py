"""The public planner must retain a certified field codec when its dense program is too large."""

from copy import deepcopy

import pytest

from multigpubfs import GraphDefinition
from multigpubfs import memory_admission as policy


def _independent_rotations_and_reflections(count):
    width = 3 * count
    moves = []
    for axis in range(count):
        first = 3 * axis
        rotation = list(range(width))
        rotation[first:first + 3] = [first + 1, first + 2, first]
        reflection = list(range(width))
        reflection[first:first + 3] = [first, first + 2, first + 1]
        moves.extend((rotation, reflection))
    return GraphDefinition.permutation(moves, [value for _ in range(count) for value in (1, 0, 0)])


def _features():
    return dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        policy.BITMAP_AFFINE_ABI, policy.BITMAP_AFFINE_SPARSE_ABI, policy.BITMAP_MIXED_WIDE_ABI,
        "segmented_packet_transport_v1", "bitmap_dense_product_rank_v1", "bitmap_dense_mixed_rank_v1",
        policy.LOCAL_DIRECT_RANK_ABI, policy.DENSE_LOCAL_COLOR_ABI, policy.DENSE_COLOR_ABI,
    ), True)


def test_sparse_program_retains_seed_fixing_duplicate_and_identity_labels():
    identity = [[int(i == j) for j in range(3)] for i in range(3)]
    changed = deepcopy(identity)
    changed[0][1] = 2
    proof = dict(prime=3, basis=identity, move_linear=[identity, changed, identity],
                 move_deltas=[[0, 0, 0], [0, 0, 0], [1, 0, 0]])
    program = policy.affine_sparse_program(proof)
    assert program["mode"] == "prime-delta-rows-v1"
    assert program["program_words"] == 20
    assert program["changed_rows"] == [0, 1, 0]
    assert program["nonzero_coefficients"] == [0, 1, 0]
    assert program["nonzero_biases"] == [0, 0, 1]
    assert program["original_generators"] == 3
    assert policy.affine_sparse_program(proof, limit=19) is None
    small = dict(prime=3, basis=[[1]], move_linear=[[[2]]], move_deltas=[[1]])
    assert policy.affine_sparse_program(small)["mode"] == "tagged-affine-v1"
    assert policy.affine_sparse_program(small)["program_words"] == 6
    for bad in (dict(proof, prime=True), dict(proof, prime=1), dict(proof, prime=1 << 31),
                dict(proof, move_deltas=[[True, 0, 0]] * 3), dict(proof, move_linear=[[[1]]]),
                dict(proof, prime=(1 << 31) - 1)):
        assert policy.affine_sparse_program(bad) is None


@pytest.mark.parametrize("world", [1, 2])
def test_auto_retains_sparse_direct_when_tagged_program_exceeds_limit(world):
    graph = _independent_rotations_and_reflections(18)
    diagnostics = {}
    features = _features()

    def catalog(capabilities, *, archive=False):
        arm = policy.automatic_affine_coordinates(
            graph, "maxmemory", capabilities, {}, {}, lambda: [dict(free_bytes=2 << 30)] * world,
            adapter="cyclic", compact_allowed=world > 1, diagnostics=diagnostics,
            save_all_states=archive,
        )
        return [] if arm is None else [arm, *arm.alternatives]

    plans = catalog(features)
    sparse = [arm for arm in plans if arm.recipe.operator == policy.AFFINE_SPARSE_GENERATION]
    assert sparse
    assert all(arm.rank_domain == 3 ** 18 for arm in sparse)
    assert all(arm.recipe.operator_certificate["program_words"] == 221 for arm in sparse)
    assert all(arm.recipe.operator_certificate["original_generators"] == 36 for arm in sparse)
    assert all(arm.recipe.expansion == "push" for arm in sparse)
    assert {arm.recipe.frontier_bits for arm in sparse} == {2, 3}
    assert all("queue_capacity" not in arm.memory.launch_options for arm in plans)
    for arm in sparse:
        _, env = arm.memory.compile_launch({})
        assert env[policy.DENSE_AFFINE_SPARSE_ENV] == "1"
        assert env["MGBFS_DENSE_PRODUCT_RANK"] == "1"
    if world == 1:
        assert len(plans) == len(sparse)
    else:
        assert any(arm.recipe.operator is None and arm.recipe.generation == "materialized" for arm in plans)
    legacy = catalog({**features, policy.BITMAP_AFFINE_SPARSE_ABI: False})
    assert all(arm.recipe.operator is None for arm in legacy)
    assert bool(legacy) == (world > 1)
    # Archive support is its own ABI: no fast arm may lose the requested output.
    assert not catalog(features, archive=True)


@pytest.mark.parametrize("value,capability,error", [
    ("0", False, None), ("1", True, None),
    ("1", False, "BITMAP_AFFINE_SPARSE_NATIVE_ABI_MISSING"),
    ("unsupported", True, "BITMAP_AFFINE_SPARSE_OPTION"),
])
def test_explicit_sparse_request_never_silently_uses_old_abi(value, capability, error):
    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    env = {policy.DENSE_AFFINE_SPARSE_ENV: value}
    features = {policy.BITMAP_AFFINE_SPARSE_ABI: capability}
    if error is None:
        policy.resolve_traversal_memory(graph, "balanced", features, env, {}, lambda: [])
    else:
        with pytest.raises((ValueError, RuntimeError), match=error):
            policy.resolve_traversal_memory(graph, "balanced", features, env, {}, lambda: [])
    with pytest.raises(ValueError, match="BITMAP_AFFINE_GENERATION_CONFLICT"):
        policy.resolve_traversal_memory(
            graph, "balanced", {policy.BITMAP_AFFINE_BINARY_ABI: True, policy.BITMAP_AFFINE_SPARSE_ABI: True},
            {policy.DENSE_AFFINE_BINARY_ENV: "1", policy.DENSE_AFFINE_SPARSE_ENV: "1"}, {}, lambda: [],
        )


def test_maxmemory_coordinate_routes_share_proof_but_keep_distinct_collective_identity():
    from dataclasses import replace

    from multigpubfs.traversal_catalog import TraversalCatalog

    graph, features = _independent_rotations_and_reflections(4), _features()

    def catalog(preset, *, env=None, options=None):
        arm = policy.automatic_affine_coordinates(
            graph, preset, features, env or {}, options or {},
            lambda: [dict(free_bytes=2 << 30)] * 2, adapter="cyclic", compact_allowed=True,
        )
        return {} if arm is None else {item.recipe.candidate: item for item in (arm, *arm.alternatives)}

    plans = catalog("maxmemory")
    codec = next(codec for codec in policy.AFFINE_COORDINATES if codec.worker_value == "cyclic")
    key = f"{codec.candidate}_sparse_colors"
    normal = key + "_normal_geometry"
    capacity, ordinary = plans[key], plans[normal]
    assert capacity.preset == "maxmemory" and ordinary.preset == "balanced"
    # Uneven cyclic ownership gives 41 and 40 positions. All eight original
    # edges of every source parent may hit the same destination shard.
    assert ordinary.rank_domain == 81
    ceiling = 41 * graph.generator_count
    assert ordinary.memory == replace(capacity.memory, launch_options=dict(
        capacity.memory.launch_options, queue_capacity=ceiling,
    ))
    balanced = catalog("balanced")
    assert ordinary.memory == balanced[key].memory
    for arm in (*plans.values(), *balanced.values()):
        options, env = arm.memory.compile_launch({})
        assert "_batch" not in options and "MGBFS_SEGMENT_QUEUE_CAP" not in env
        if arm.preset == "balanced":
            assert options["queue_capacity"] == ceiling
        else:
            assert "queue_capacity" not in options
    assert capacity.recipe.certificate is ordinary.recipe.certificate
    assert capacity.recipe.operator_certificate is ordinary.recipe.operator_certificate
    assert capacity.recipe.logical_owners == ordinary.recipe.logical_owners
    assert ordinary.recipe.control == capacity.recipe.control + "_normal_geometry"
    assert policy.DENSE_COLOR_CONTROLS[normal] == ordinary.recipe.control
    assert plans[ordinary.recipe.control].preset == ordinary.preset
    assert policy.DENSE_COORDINATE_RECIPES[normal].route_geometry == "balanced"
    # Other required controls must also stay inside the routing cohort, even
    # for recipes not executable on this particular graph's prime field.
    for recipe in policy.DENSE_COORDINATE_RECIPES.values():
        if recipe.route_geometry != "balanced":
            continue
        for control in (recipe.control, recipe.execution_control, recipe.coordinate_control):
            if control is not None:
                assert policy.DENSE_COORDINATE_RECIPES[control].route_geometry == "balanced"

    assert not any(arm.recipe.route_geometry == "balanced" for arm in balanced.values())
    assert not catalog("maxmemory", options={"queue_capacity": 4096})
    assert not catalog("balanced", env={"MGBFS_SEGMENT_QUEUE_CAP": "32"})
    assert not catalog("maxmemory", env={policy.DENSE_AFFINE_SPARSE_ENV: "1"})

    # A valid certificate for one backend also bounds the number of parents
    # expanded by a different storage backend. A hash may put all 81 on one
    # rank. The implicit capacity route and explicit queues keep precedence.
    def portfolio(memory, *, env=None, include_proof=True):
        return policy.compile_traversal_arms(
            graph, "maxmemory", memory, lambda _: memory, features, env or {},
            balanced_key="balanced_default", automatic=True, compact_allowed=True,
            save_all_states=True, world=2,
            coordinate_arms=(plans[key], plans[normal]) if include_proof else (),
        )

    for backend in ("segmented24", "permutation_bitmap"):
        default = policy.TraversalMemory(backend, "atomic", "DEFAULT", {})
        auto = portfolio(default)
        assert auto["balanced_default"].memory.launch_options == {"queue_capacity": 81 * graph.generator_count}
        assert auto[normal].memory.launch_options["queue_capacity"] == ceiling
        assert auto["capacity_default"].memory == default
        assert portfolio(default, include_proof=False)["balanced_default"].memory == default
        assert portfolio(default, env={"MGBFS_SEGMENT_QUEUE_CAP": "96"})["balanced_default"].memory == default
        explicit = replace(default, launch_options={"queue_capacity": 128})
        assert portfolio(explicit)["balanced_default"].memory == explicit

    request = policy.TraversalRequest.build(
        graph, "maxmemory", "auto", policy.TraversalOutput.LAYER_COUNTS,
        features, {}, {}, world=2, compact_allowed=True,
    )

    def freeze(arms):
        return TraversalCatalog.freeze(request, None, None, arms, {},
                                       portfolio=True, resources={}, context={})

    snapshot = freeze(plans)
    restored = TraversalCatalog.receive(snapshot.wire(), request, context={}).plans({})[3]
    assert restored == plans
    assert restored[normal].recipe.certificate is restored[key].recipe.certificate
    changed = dict(plans, **{normal: replace(ordinary, preset="maxmemory")})
    assert freeze(changed).digest != snapshot.digest
    changed = dict(plans, **{normal: replace(ordinary, recipe=replace(
        ordinary.recipe, route_geometry="requested"))})
    assert freeze(changed).digest != snapshot.digest
