"""A hidden unipotent restriction with non-unipotent ambient generators."""

from multigpubfs import GraphDefinition
from multigpubfs import memory_admission as policy
from multigpubfs.matrix_native_bridge import FLAG_V2


def hidden_seed_flag():
    # b_j = e_j + sum_{i>=d} e_i, j<d. G b_j = b_j + b_(j-1)
    # (b_-1 = 0). On the complementary standard vectors G acts by -1.
    # There is no full unipotent flag over F_3.
    n, d, p = 30, 9, 3
    identity = [[int(i == j) for j in range(n)] for i in range(n)]
    action = [row.copy() for row in identity]
    for i in range(d - 1):
        action[i][i + 1] = 1
    for i in range(d, n):
        action[i][0] = action[i][i] = p - 1
    square = [[sum(a * b for a, b in zip(row, column)) % p for column in zip(*action)] for row in action]

    def b(i, j):
        return int(i == j or i >= d)

    start = []
    for i in range(n):
        independent = [(b(i, j) + b(i, d - 1)) % p for j in range(2, d - 1)] + [b(i, d - 1)]
        start.extend([*independent, sum(independent[:2]) % p])
    moves = [([x for row in matrix for x in row], p) for matrix in (action, square, identity, action)]
    return GraphDefinition.matrix(n, len(start) // n, moves, start)


def seed_catalogue(graph, *, v2=True):
    caps = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        policy.BITMAP_AFFINE_ABI, policy.MATRIX_STRUCTURAL_COORDINATES.capability, policy.BITMAP_MIXED_WIDE_ABI,
        policy.LOCAL_DIRECT_RANK_ABI,
        "segmented_packet_transport_v1", "bitmap_dense_product_rank_v1", "bitmap_dense_mixed_rank_v1",
    ), True)
    if v2:
        caps[FLAG_V2] = True
    cache, diagnostics = {}, {}
    arm = policy.automatic_affine_coordinates(
        graph, "balanced", caps, {}, {}, lambda: [dict(free_bytes=1 << 30)], adapter="matrix-structural",
        semantic_cache=cache, diagnostics=diagnostics,
    )
    return arm, cache, diagnostics


def check_seed_flag():
    graph = hidden_seed_flag()
    arm, cache, diagnostics = seed_catalogue(graph)
    assert arm is not None, diagnostics
    model, bridge = cache["matrix-structural"]
    proof = arm.recipe.evidence()["coordinate_certificate"]
    assert proof == bridge.certificate()
    assert proof["matrix_structure"]["basis_search"] == "CERTIFIED_SEED_FLAG"
    assert len(model.matrix_structure.independent_columns) == 7
    assert len(model.origin) == sum(range(2, 9))
    assert model.domain == bridge.canonical.domain == 3 ** 8

    # Enumerate only the small orbit. Compare every original labelled edge
    # through physical, canonical and structural coordinates independently.
    pending = [tuple(graph.start)]
    seen = set(pending)
    for state in pending:
        code = model.encode(state)
        assert model.decode(code) == state
        assert bridge.structural_rank(bridge.canonical_rank(code)) == code
        for move in range(graph.generator_count):
            child = tuple(graph.successor(list(state), move))
            assert model.decode(model.step(code, move)) == child
            if child not in seen:
                pending.append(child)
                seen.add(child)
    assert len(seen) == 9
    assert not model.full_orbit
    return graph, bridge


def test_structural_matrix_seed_flag():
    check_seed_flag()
