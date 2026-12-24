import json

import pytest

from multigpubfs.central_layout import compile_central_layout


def test_central_owner_and_phase_positions_match_original_labeled_action():
    # In canonical digits (a, b, c), the true generator action is
    # G12=(a+1,b,c+b), G23=(a,b+1,c). Keep the duplicate and loop.
    identity = (1, 2, 4)
    moves = ((1, 2, 6), identity, (1, 2, 6), identity)
    biases = (1, 2, 1, 0)
    layout = compile_central_layout(moves, biases, (4,), 2)
    assert layout.transform[0] == 2  # one remote label instead of two
    assert layout.encode(4) == 2
    assert [g.labels for g in layout.groups] == [(0, 2), (1,), (3,)]
    for x in range(8):
        rank = layout.encode(x)
        assert layout.decode(rank) == x
        owner, local = layout.address(rank)
        for group in layout.groups:
            for label in group.labels:
                child = layout.step(rank, label)
                expected = (x ^ 1 ^ ((x & 2) << 1), x ^ 2, x ^ 1 ^ ((x & 2) << 1), x)
                assert layout.decode(child) == expected[label]
                other, target = layout.address(child)
                assert other == owner ^ group.owner_xor
                assert target >> 1 == (local >> 1) ^ group.quotient_xor


def test_owner_cut_hidden_in_sum_of_two_quotient_forms():
    # Both input forms cross on three common labels. Their sum crosses
    # only on the independent translation. The two shears act in Z.
    moves = ((1, 2, 5), (1, 2, 6), (1, 2, 4), (1, 2, 5))
    biases = (3, 3, 1, 3)
    layout = compile_central_layout(moves, biases, (4,), 2)
    assert layout.transform[0] == 3
    for x in range(8):
        rank = layout.encode(x)
        for label, (matrix, bias) in enumerate(zip(moves, biases)):
            target = layout.step(rank, label)
            assert (target ^ rank) & 1 == int(label == 2)
            assert layout.decode(target) == bias ^ sum(
                ((row & x).bit_count() & 1) << i for i, row in enumerate(matrix))


def test_non_axis_center_and_explicit_logical_owners():
    # Toggle both low bits from the third bit; Z spans 0011.
    moves = ((5, 6, 4, 8),)
    layout = compile_central_layout(moves, (8,), (3,), 4, owner_forms=(3, 8))
    for x in range(16):
        rank = layout.encode(x)
        assert layout.address(rank)[0] == ((x ^ (x >> 1)) & 1) + 2 * (x >> 3)
        assert layout.encode(x ^ 3) == rank ^ 4
        assert layout.decode(layout.step(rank, 0)) == x ^ 8 ^ (3 if x & 4 else 0)
    with pytest.raises(ValueError, match="OWNER_FORM"):
        compile_central_layout(moves, (8,), (3,), 4, owner_forms=(1, 8))
    with pytest.raises(ValueError, match="NOT_CENTRAL"):
        compile_central_layout(moves, (8,), (1,), 2)
    with pytest.raises(ValueError, match="SHAPE"):
        compile_central_layout(moves, (8,), (3,), 3)


def test_native_request_binds_original_labels():
    from multigpubfs.graph_definition import GraphDefinition
    from multigpubfs.matrix_native_bridge import compile_matrix_structural_bridge, CAPABILITY

    graph = GraphDefinition.matrix(
        3, 3, [([1, 1, 0, 0, 1, 0, 0, 0, 1], 2), ([1, 0, 0, 0, 1, 1, 0, 0, 1], 2)],
        [1, 0, 0, 0, 1, 0, 0, 0, 1])
    c = compile_matrix_structural_bridge(graph, {CAPABILITY: True}).certificate()
    def pack(bits):
        return sum(bit << i for i, bit in enumerate(bits))
    moves = tuple(tuple(map(pack, m)) for m in c["move_linear"])
    biases = tuple(map(pack, c["move_deltas"]))
    center = (sum(1 << i for i, row in enumerate(moves[0]) if row != 1 << i),)
    layout = compile_central_layout(moves, biases, center, 2)
    request = json.loads(layout.native_request(c))
    assert request["schema"] == 2 and request["owner_world"] == 2
    assert request["owner_axes"] == [] and request["owner_mode"] == "cyclic_rank"
    c["move_deltas"].reverse()
    with pytest.raises(ValueError, match="CANONICAL_BINDING"):
        layout.native_request(c)


def test_structural_binary_central_arm_lowers_and_binds_installed_receipt():
    from multigpubfs import memory_admission as policy
    from multigpubfs.graph_definition import GraphDefinition
    from multigpubfs.launch import _check_affine_matrix_receipt

    n = 16
    identity = [int(i == j) for i in range(n) for j in range(n)]
    generators = []
    for k in range(1, n - 1):
        for row, col in ((0, k), (k, n - 1)):
            matrix = identity.copy()
            matrix[n * row + col] = 1
            generators.append((matrix, 2))
    graph = GraphDefinition.matrix(n, n, generators, identity)
    capabilities = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "bitmap_dense_product_rank_v1",
        "permutation_bitmap_position_orbits_v1", "segmented_packet_transport_v1",
        "bitmap_dense_mixed_rank_v1", policy.BITMAP_MIXED_WIDE_ABI, policy.BITMAP_AFFINE_ABI,
        policy.MATRIX_STRUCTURAL_COORDINATES.capability, policy.BITMAP_AFFINE_BINARY_ABI,
        policy.BITMAP_AFFINE_LAYOUT_ABI, policy.BITMAP_AFFINE_CYCLIC_LAYOUT_ABI,
    ), True)

    def catalog(env):
        arm = policy.automatic_affine_coordinates(
            graph, "balanced", capabilities, env, {}, lambda: [dict(free_bytes=11 << 30)] * 2,
            adapter="matrix-structural", compact_allowed=True)
        return {plan.recipe.candidate: plan for plan in (arm, *arm.alternatives)}

    plans = catalog({})
    key = "ranked_dense_matrix_structural_layout_binary"
    control = policy.DENSE_LAYOUT_CONTROLS[key]
    plan = plans[key]
    options, env = plan.memory.compile_launch({})
    assert options["shards"] == 1 and options["transport"] == "compact"
    assert env[policy.DENSE_AFFINE_BINARY_ENV] == "1"
    assert env[policy.DENSE_AFFINE_ENV] == "matrix-structural"
    request = json.loads(env[policy.DENSE_AFFINE_LAYOUT_ENV])
    assert request["owner_world"] == 2
    certificate = plan.recipe.certificate
    assert certificate["layout"]["canonical"] == plans[control].recipe.certificate
    assert certificate["device_metadata_words"] == plans[control].recipe.certificate["device_metadata_words"] + 29**2
    ranks = [dict(bitmap_domain=2**29, bitmap_coordinate_codec="affine-layout-v1",
                  bitmap_affine_coordinates=certificate) for _ in range(2)]
    _check_affine_matrix_receipt(graph, ranks, "matrix-structural", env, capabilities)
    ranks[1]["bitmap_affine_coordinates"] = plans[control].recipe.certificate
    with pytest.raises(RuntimeError, match="MATRIX_RECEIPT_MISMATCH"):
        _check_affine_matrix_receipt(graph, ranks, "matrix-structural", env, capabilities)
    disabled = catalog({policy.DENSE_AFFINE_LAYOUT_ENV: "0"})
    assert key not in disabled and control in disabled
    capabilities.pop(policy.BITMAP_AFFINE_CYCLIC_LAYOUT_ABI)
    legacy = catalog({})
    assert key not in legacy and control in legacy
