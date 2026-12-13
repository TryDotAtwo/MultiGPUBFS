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
