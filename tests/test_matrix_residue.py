"""Independent checks of a closed matrix box over a ring with zero divisors."""

import pytest

from multigpubfs import GraphDefinition
from multigpubfs.affine_coordinates import AffineBudgetExceeded
from multigpubfs.matrix_residue import MatrixResidueCoordinates, compile_matrix_residue


def test_radix_paths_preserve_nonunit_stride_aliases_wraps_and_length_commit(tmp_path):
    from itertools import product
    from multigpubfs import open_session

    graph = GraphDefinition.matrix(3, 1, [
        ([2,0,h, 4*h,4,h*h, 0,0,1], 14) for h in (2, 0, 2)
    ], [0, 0, 1])
    # First target has the right pivot but wrong square. The last has
    # a pivot outside the subgroup. Compare every word to original actions.
    goals = [[2, 5, 1], [4, 2, 1], [6, 8, 1], [1, 1, 1]]
    expected = set()
    for length in range(6):
        for word in product(range(3), repeat=length):
            state = graph.start
            for label in word:
                state = graph.successor(state, label)
            if state in goals:
                expected.add((goals.index(state), word))
    with open_session(gpus=2, output_root=tmp_path) as session:
        nearest = session.solve(graph, targets=goals, goal_mode="nearest")
        assert nearest.report["backend"] == "analytic_matrix_radix"
        assert list(nearest.iter_paths()) == [{"target_index": 1, "length": 2, "generator_ids": [0, 1]}]
        full = session.solve(graph, targets=goals, goal_mode="window", extra_steps=3)
        actual = [(r["target_index"], tuple(r["generator_ids"])) for r in full.iter_paths()]
        assert full.status == "COMPLETE" and full.report["completed_through_length"] == 5
        assert len(actual) == len(expected) and set(actual) == expected
        limit = sum(len(word) == 2 for _, word in expected) + 1
        partial = session.solve(graph, targets=goals, goal_mode="window", extra_steps=3, max_paths=limit)
        assert partial.status == "INCOMPLETE" and partial.report["completed_through_length"] == 2
        assert len(list(partial.iter_paths())) == limit
        unreachable = session.solve(graph, targets=goals[::3], goal_mode="nearest")
        assert unreachable.status == "UNREACHABLE"


def test_public_radix_archive_exact_across_blocks(tmp_path):
    from multigpubfs import open_session

    q = 131104
    graph = GraphDefinition.matrix(4, 1, [
        ([2,0,0,h, 4*h,4,0,h*h, 6*h*h,12*h,8,h**3, 0,0,0,1], q) for h in (5, 0)
    ], [0, 0, 0, 1])
    with open_session(gpus=2, output_root=tmp_path) as session:
        result = session.bfs(graph, preset="maxmemory", save_all_states=True)
        assert result.report["backend"] == "analytic_matrix_radix"
        assert result.bfs_completed and result.archived_through_depth == 18
        assert list(result.layer_sizes) == [1] + [1 << d for d in range(17)] + [32]
        for d, size in enumerate(result.layer_sizes):
            lo = 0 if d == 0 else 1 << (d-1)
            for j, row in zip(range(lo, lo+size), result.iter_states(d), strict=True):
                x = 5*j % q
                assert tuple(row) == (x, x*x % q, x**3 % q, 1)


def test_radix_joint_projection_recovers_period_and_labelled_targets(tmp_path):
    from multigpubfs import open_session

    # Periods 5 and 3 give 15 distinct rows. Neither column identifies a row.
    graph = GraphDefinition.matrix(3, 1, [
        ([2,0,6*h, 0,2,10*h, 0,0,1], 30) for h in (1, 0)
    ], [0, 0, 1])
    seen = set()
    layer = {tuple(graph.start)}
    with open_session(gpus=2, output_root=tmp_path) as session:
        result = session.bfs(graph, save_all_states=True)
        assert result.report["backend"] == "analytic_matrix_radix"
        for depth, size in enumerate(result.layer_sizes):
            assert size == len(layer)
            assert set(map(tuple, result.iter_states(depth))) == layer
            seen.update(layer)
            layer = {tuple(graph.successor(list(x), g)) for x in layer for g in range(2)} - seen
        assert not layer and len(seen) == 15
        paths = session.solve(graph, targets=[[24, 20, 0], [24, 20, 1]], goal_mode="nearest")
        assert paths.report["backend"] == "analytic_matrix_radix"
        assert list(paths.iter_paths()) == [
            {"target_index": 1, "length": 4, "generator_ids": [0, 0, 0, 1]}
        ]


def test_repeated_short_period_columns_do_not_starve_joint_projection():
    from multigpubfs.radix_layers import compile_radix_layers

    graph = GraphDefinition.matrix(3, 8, [
        ([2,0,6*h, 0,2,10*h, 0,0,1], 30) for h in (1, 0)
    ], [0]*16 + [1]*8)
    plan = compile_radix_layers(graph, lambda: None)
    assert plan.domain == 15 and plan.layer_sizes() == (1, 1, 2, 4, 7)


def test_radix_aliases_require_agreement_beyond_the_seed():
    from multigpubfs.radix_layers import compile_radix_layers

    moves = [([2,0,h, 0,2,h, 0,0,1], 17) for h in (0, 1)]
    # Both coordinates agree throughout the orbit. Copying the second
    # instead of the first changes the matrix but preserves the action.
    def compile_with(scale):
        alias = ([0,scale,1, 0,2,1, 0,0,1], 17)
        graph = GraphDefinition.matrix(3, 1, moves + [alias], [0, 0, 1])
        return compile_radix_layers(graph, lambda: None)

    plan = compile_with(2)
    assert plan.domain == 17
    assert set(plan.words(3, 2, lambda: None)) == {(1, 1), (1, 2), (2, 1), (2, 2)}
    assert compile_with(3) is None


def test_radix_reset_first_and_repeated_labels_preserve_every_word():
    from itertools import product
    from multigpubfs.radix_layers import compile_radix_layers

    reset = ([0]*8 + [1], 7)
    digits = [([2,0,h, 4*h,4,h, 0,0,1], 7) for h in (0, 1)]
    idle = ([1,0,0, 0,1,0, 0,0,1], 7)
    one = ([0,0,1, 0,0,1, 0,0,1], 7)
    moves = [reset, *digits, reset, digits[1], idle, one, idle]
    graph = GraphDefinition.matrix(3, 1, moves, [0, 0, 1])
    plan = compile_radix_layers(graph, lambda: None)
    assert plan.resets == ((0, 0), (3, 0), (6, 1)) and plan.idle == (5, 7)
    assert plan.layer_sizes() == (1, 1, 2, 3)
    for length in range(5):
        observed = []
        for value in range(7):
            for word in plan.words(value, length, lambda: None):
                state = list(graph.start)
                for label in word:
                    state = graph.successor(state, label)
                assert tuple(state) == plan.decode(value)
                observed.append(word)
        assert sorted(observed) == list(product(range(len(moves)), repeat=length))
    # x^2 - x vanishes at ranks zero and one but is not constant.
    moves[0] = ([-1,1,0, 0,0,0, 0,0,1], 7)
    graph = GraphDefinition.matrix(3, 1, moves, [0, 0, 1])
    assert compile_radix_layers(graph, lambda: None) is None


def test_radix_projection_must_recover_hidden_state_at_wrap():
    from multigpubfs.radix_layers import compile_radix_layers

    # The second digit remembers the last bit. The first wraps at 17,
    # so the same first coordinate can occur with either parity.
    graph = GraphDefinition.matrix(3, 1, [
        ([2,0,h, 0,0,h, 0,0,1], 17) for h in (0, 1)
    ], [0, 0, 1])
    assert compile_radix_layers(graph, lambda: None) is None


def fixture():
    # Only entry 2 changes at the seed. The shear fixes the seed and then
    # changes entry 0. Its dependency never propagates to the second column.
    shift = [1, 0, 0, 0, 1, 2, 0, 0, 1]
    shear = [1, -1, 0, 0, 1, 0, 0, 0, 1]
    loop = [1, 0, 0, 0, 1, 0, 0, 6, 1]
    return GraphDefinition.matrix(3, 2, [(g, 6) for g in (shift, shear, shear, loop)],
                                  [2, 1, 0, 0, 1, 0], generator_names=["add", "sub", "alias", "loop"])


@pytest.mark.parametrize("quadratic", [False, True])
def test_authorize_only_direct_resident_archive_with_matching_native_capability(monkeypatch, quadratic):
    from time import monotonic
    from multigpubfs import generic_session, memory_admission as ma
    from multigpubfs.launch import _check_affine_matrix_receipt
    from multigpubfs.production_selection import resident_coordinate_plan

    q = (1 << 25) + 32
    graph = GraphDefinition.matrix(2, 1, [([2, bit, 0, 1], q) for bit in (0, 1)], [0, 1])
    if quadratic:
        graph = GraphDefinition.matrix(
            3, 1, [([2, 0, b, 4*b, 4, b, 0, 0, 1], q) for b in (0, 1)], [0, 0, 1])
    ranks = [dict(device=i, free_bytes=640 << 20, additional_reserve_bytes=256 << 20,
                  cold_additional_reserve_bytes=2 << 30, nccl_warmed=True) for i in range(2)]
    codec = ma.MATRIX_QUADRATIC if quadratic else ma.MATRIX_RESIDUE_COORDINATES
    caps = {k: True for k in (
        ma.BITMAP_AFFINE_ABI, ma.BITMAP_MIXED_WIDE_ABI, "permutation_bitmap_v1", "bitmap_dense_frontier_v1",
        "permutation_bitmap_position_orbits_v1", "bitmap_dense_product_rank_v1", "bitmap_dense_mixed_rank_v1",
        "segmented_packet_transport_v1", "bitmap_dense_product_archive_v1")}

    def candidate(env):
        return ma.automatic_affine_coordinates(
            graph, "maxmemory", caps, env, {}, lambda: ranks, adapter=codec.worker_value,
            compact_allowed=True, save_all_states=True)

    assert candidate({}) is None
    caps[codec.capability] = True
    assert candidate({"MGBFS_DENSE_PRODUCT_RANK": "0"}) is None
    arm = candidate({})
    assert arm.rank_domain == q and arm.recipe.generation == "direct"
    assert arm.memory.workers.affine_coordinates == codec.worker_value
    if quadratic:
        assert arm.recipe.certificate["curvature"] == [0, 1, 0]
    assert arm.recipe.certificate["pivot_columns"] == [0]
    assert arm.recipe.certificate["move_deltas"] == [[0], [1]]
    assert arm.recipe.certificate["move_linear"] == [[[2]], [[2]]]
    catalog = ma.automatic_coordinate_arms(
        graph, "maxmemory", dict(caps, bitmap_dense_matrix_quadratic_v1=True,
                                 bitmap_dense_matrix_residue_v1=True),
        {}, {}, lambda: ranks, compact_allowed=True, save_all_states=True)
    assert [a.recipe.candidate for a in catalog] == [codec.candidate]
    key = arm.recipe.candidate
    opts = dict(native="native", devices=[0, 1], prepare={key: lambda: {}}, preset="maxmemory",
                deadline=monotonic() + 60, save_all_states=True)
    monkeypatch.setattr(generic_session, "owner_pilot_selection", lambda *args: ("resident",))
    assert resident_coordinate_plan({key: arm}, {key: False}, ranks, **opts) is None
    proof = resident_coordinate_plan({key: arm}, {key: True}, ranks, **opts)[1]
    assert proof["plane_bytes_by_rank"] == [24 * ((q // 2 + 63) // 64)] * 2
    assert proof["speed_status"] == "UNVERIFIED"
    opts["preset"] = "balanced"
    assert resident_coordinate_plan({key: arm}, {key: True}, ranks, **opts) is None
    direct = ma.automatic_affine_coordinates(
        graph, "balanced", caps, {}, {}, lambda: ranks, adapter=codec.worker_value,
        compact_allowed=True, save_all_states=True)
    selected = resident_coordinate_plan({key: direct}, {key: True}, ranks, **opts)
    assert selected[1]["preset"] == "balanced"
    enough = [dict(row, free_bytes=(2 << 30) + (64 << 20)) for row in ranks]
    assert resident_coordinate_plan({key: direct}, {key: True}, enough, **opts) is None
    receipts = [dict(bitmap_coordinate_codec=codec.receipt_codec, bitmap_domain=q,
                     bitmap_affine_coordinates=arm.recipe.certificate) for _ in ranks]
    _check_affine_matrix_receipt(graph, receipts, codec.worker_value, {}, caps)
    receipts[1]["bitmap_affine_coordinates"] = dict(arm.recipe.certificate, **({"curvature": [0, 0, 0]} if quadratic else {"modulus": 7}))
    with pytest.raises(RuntimeError, match="RECEIPT_MISMATCH"):
        _check_affine_matrix_receipt(graph, receipts, codec.worker_value, {}, caps)


def test_balanced_direct_probe_requires_the_live_certificate_and_respects_smaller_domains():
    from time import monotonic
    from multigpubfs import execution_selection as selection, memory_admission as ma

    q = (1 << 25) + 32
    graph = GraphDefinition.matrix(2, 1, [([2, bit, 0, 1], q) for bit in (0, 1)], [0, 1])
    key = ma.MATRIX_RESIDUE_COORDINATES.candidate
    recipe = ma.DENSE_COORDINATE_RECIPES[key].evidence()
    certificate = compile_matrix_residue(graph).certificate()

    class FirstProbe(Exception):
        pass

    def launch(name, *_):
        raise FirstProbe(name)

    def first(**kwargs):
        with pytest.raises(FirstProbe) as probe:
            selection._compare_execution(
                graph, ("current", key), "balanced", monotonic() + 60, launch,
                dense_domains={key: q}, dense_recipes={key: recipe}, capture_counts=object(),
                reference_prefix=dict(layer_sizes=(1, 1, 2), stop="LIMIT"), **kwargs)
        return probe.value.args[0]

    assert first() == "current"
    recipe["coordinate_certificate"] = certificate
    assert first() == key
    assert first(portfolio_domain_floor=q // 2) == "current"
    assert first(first_probe="current") == "current"


def test_closed_box_preserves_each_label_and_each_physical_column():
    graph = fixture()
    plan = compile_matrix_residue(graph)
    assert isinstance(plan, MatrixResidueCoordinates)
    assert plan.labels == tuple(graph.generator_names)
    identity = [[1, 0], [0, 1]]
    shear = [[1, 5], [0, 1]]
    assert plan.certificate() == {
        "adapter": "matrix-residue", "domain_kind": "closed-modular-box", "modulus": 6,
        "origin": graph.start, "pivot_columns": [0, 2],
        "basis": [[1, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0]],
        "move_linear": [identity, shear, shear, identity],
        "move_deltas": [[0, 2], [0, 0], [0, 0], [0, 0]],
        "domain": 36, "full_reachable_orbit_certified": False,
    }
    assert not hasattr(plan, "prime") and not plan.full_orbit
    assert plan.encode(graph.start) == 0 and plan.step(0, 0) == 12
    for code in range(plan.domain):
        state = plan.decode(code)
        assert state == ((2 + code % 6) % 6, 1, code // 6, 0, 1, 0)
        assert plan.encode(state) == code
        for g in range(graph.generator_count):
            assert list(plan.decode(plan.step(code, g))) == graph.successor(list(state), g)
    layers = graph.exact_layers(plan.domain)
    assert sum(map(len, layers)) == 9 < plan.domain
    frontier, seen = {0}, {0}
    for layer in layers:
        assert {plan.decode(i) for i in frontier} == set(map(tuple, layer))
        frontier = {plan.step(i, g) for i in frontier for g in range(graph.generator_count)} - seen
        seen.update(frontier)
    assert not frontier


def test_free_residue_span_uses_only_units_and_orders_pivots_with_their_rows():
    def translate(a, b, c):
        return ([1, 0, 0, a, 0, 1, 0, b, 0, 0, 1, c, 0, 0, 0, 1], 6)

    graph = GraphDefinition.matrix(4, 1, [translate(2, 5, 1), translate(1, 0, 0)], [0, 0, 0, 1])
    plan = compile_matrix_residue(graph, span=True)
    assert plan.pivot_columns == (0, 1)
    assert plan.basis == ((1, 0, 0, 0), (0, 1, 5, 0))
    assert plan.move_deltas == ((2, 5), (1, 0))
    assert plan.domain == 36 and not plan.full_orbit
    assert plan.certificate()["domain_kind"] == "closed-free-submodule"
    for rank in range(plan.domain):
        state = plan.decode(rank)
        assert plan.encode(state) == rank
        for g in range(graph.generator_count):
            assert list(plan.decode(plan.step(rank, g))) == graph.successor(list(state), g)
    with pytest.raises(ValueError, match="OUTSIDE_MATRIX_RESIDUE_BOX"):
        plan.encode([0, 0, 1, 1])
    # A nonzero nonunit remainder must never be dropped from the proof.
    blocked = GraphDefinition.matrix(4, 1, [translate(2, 4, 0)], [0, 0, 0, 1])
    assert compile_matrix_residue(blocked, span=True) is None
    assert compile_matrix_residue(blocked).domain == 36


def test_free_residue_closes_seed_fixing_actions_before_applying_the_domain_limit():
    q = 6
    rotate = ([0, 1, 0, 0, 1, 0, 0, 0, 2, 1, 0, 0, 0, 0, 0, 1], q)
    shift = ([1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1], q)
    graph = GraphDefinition.matrix(4, 1, [rotate, shift, shift], [0, 0, 0, 1])
    plan = compile_matrix_residue(graph, span=True)
    assert plan.basis == ((1, 0, 1, 0), (0, 1, 2, 0))
    assert plan.labels == tuple(graph.generator_names)
    assert plan.step(0, 0) == 0 and plan.step(1, 0) == 6
    for rank in range(plan.domain):
        for g in range(graph.generator_count):
            assert list(plan.decode(plan.step(rank, g))) == graph.successor(list(plan.decode(rank)), g)

    # The rectangular box exceeds u64. The actual submodule is one digit.
    q = 1 << 24
    graph = GraphDefinition.matrix(4, 1, [(shift[0][:7] + [3] + shift[0][8:], q)], [0, 0, 0, 1])
    assert compile_matrix_residue(graph) is None
    from multigpubfs.affine_packed import certificate
    box = compile_matrix_residue(graph, packed=True)
    proof = certificate(graph, box)
    assert box.domain == 1 << 72 and proof["key_bytes"] == 9
    assert proof["domain_kind"] == "closed-modular-box"
    assert not proof["full_reachable_orbit_certified"]
    compact = compile_matrix_residue(graph, span=True)
    assert compact.domain == q and compact.decode(q-1) == (q-1, q-3, q-1, 1)


def test_zero_dimensional_box_and_external_validation():
    plan = compile_matrix_residue(GraphDefinition.matrix(1, 1, [([4], 9)], [3]))
    assert plan.domain == 1 and plan.step(0, 0) == 0 and plan.decode(0) == (3,)
    assert not plan.full_orbit and plan.pivot_columns == ()
    with pytest.raises(ValueError, match="OUTSIDE_MATRIX_RESIDUE_BOX"):
        plan.encode([2])
    with pytest.raises(ValueError):
        plan.decode(1)
    with pytest.raises(ValueError):
        plan.step(0, True)
    with pytest.raises(ValueError):
        plan.step(0, 1)
    with pytest.raises(ValueError):
        compile_matrix_residue(fixture()).encode([8, 1, 0, 0, 1, 0])


@pytest.mark.parametrize("graph", [
    GraphDefinition.permutation([[1, 0]], [0, 1]),
    GraphDefinition.matrix(1, 1, [([2], 0)], [1]),
    GraphDefinition.matrix(1, 1, [([2], 2)], [1]),
    GraphDefinition.matrix(1, 1, [([2], 257)], [1]),
    GraphDefinition.matrix(1, 1, [([2], 1 << 31)], [1]),
    GraphDefinition.matrix(1, 1, [([2], 4), ([3], 6)], [1]),
    GraphDefinition.matrix(1, 1, [([2], 4)], [-1]),
    GraphDefinition.matrix(1, 1, [([2], 4)], [4]),
    GraphDefinition.matrix(1, 1, [([1 << 62], 4)], [0]),
    GraphDefinition.matrix(1, 65, [([2], 4)], [1] + [0]*64),
])
def test_unsupported_arithmetic_or_width(graph):
    assert compile_matrix_residue(graph) is None


def test_native_size_and_program_limits_keep_duplicate_labels():
    def compile_case(cols, labels):
        return compile_matrix_residue(GraphDefinition.matrix(1, cols, [([2], 4)] * labels, [1]*cols))

    ok = compile_case(31, 8)
    assert ok.domain == 1 << 62 and len(ok.move_linear) == 8
    assert compile_case(31, 9) is None  # 4 + 9 * (31 + 31**2) words
    assert compile_case(32, 1) is None  # size 2**64 overflows even though every ID fits


def test_budget_exception_never_returns_a_partial_box():
    with pytest.raises(AffineBudgetExceeded, match="DEADLINE"):
        compile_matrix_residue(fixture(), deadline=0)
    calls = 0

    def check():
        nonlocal calls
        calls += 1
        if calls == 4:
            raise AffineBudgetExceeded("interrupted")

    with pytest.raises(AffineBudgetExceeded, match="interrupted"):
        compile_matrix_residue(fixture(), check=check)


@pytest.mark.parametrize("q,stride", [(12, 1), (17, 1), ((1 << 25) + 32, 1), (1024, 5), (1009, 7)])
def test_quadratic_digit_preserves_each_original_label(q, stride):
    from multigpubfs.matrix_residue import compile_quadratic_projection

    actions = [([2, 0, b, 4*b, 4, b*b, 0, 0, 1], q) for b in (0, stride, stride)]
    graph = GraphDefinition.matrix(3, 1, actions, [0, 0, 1])
    if stride != 1:
        assert compile_quadratic_projection(graph, unit_steps=False) is None
    plan = compile_quadratic_projection(graph)
    assert plan.domain == q and not plan.full_orbit
    for x in (*range(min(q, 17)), q-1):
        state = (x, x*x % q, 1)
        assert plan.decode(x) == state and plan.encode(state) == x
        for g in range(len(actions)):
            assert list(plan.decode(plan.step(x, g))) == graph.successor(list(state), g)
    with pytest.raises(ValueError):
        plan.encode((0, 1, 1))
    # Fixes the seed but destroys the curve.
    bad = GraphDefinition.matrix(3, 1, actions + [([1,0,0, 1,1,0, 0,0,1], q)], [0,0,1])
    assert compile_quadratic_projection(bad) is None



def test_scaled_digits_public_archive_and_labelled_windows(tmp_path):
    from itertools import product
    from multigpubfs import open_session

    graph = GraphDefinition.matrix(2, 1, [([1, d, 0, 2], 8) for d in (1, 0, 1)], [0, 1])
    goals = [[3, 4], [5, 0], [7, 4]]
    expected = set()
    for length in range(6):
        for word in product(range(3), repeat=length):
            state = graph.start
            for label in word:
                state = graph.successor(state, label)
            if state in goals:
                expected.add((goals.index(state), word))
    with open_session(gpus=2, output_root=tmp_path) as session:
        bfs = session.bfs(graph, preset="maxmemory", save_all_states=True)
        assert bfs.report["backend"] == "analytic_matrix_scaled_digits"
        assert bfs.bfs_completed and list(bfs.layer_sizes) == [1, 2, 4, 8]
        for depth, layer in enumerate(graph.exact_layers(16)):
            assert sorted(bfs.iter_states(depth)) == list(map(tuple, layer))
        nearest = session.solve(graph, targets=goals, goal_mode="nearest")
        assert list(nearest.iter_paths()) == [
            {"target_index": 0, "length": 2, "generator_ids": [0, 0]}]
        window = session.solve(graph, targets=goals, goal_mode="window", extra_steps=3)
        got = [(r["target_index"], tuple(r["generator_ids"])) for r in window.iter_paths()]
        assert len(got) == len(expected) and set(got) == expected
        assert window.report["completed_through_length"] == 5
        limited = session.solve(graph, targets=goals, goal_mode="window", extra_steps=3, max_paths=5)
        assert limited.status == "INCOMPLETE" and limited.report["completed_through_length"] == 2


def test_scaled_digits_large_counts_and_false_seed_alias(tmp_path):
    from multigpubfs import open_session
    from multigpubfs.radix_layers import compile_radix_layers

    q = 1 << 31
    moves = [([1, d, 0, 2], q) for d in (0, 1)]
    graph = GraphDefinition.matrix(2, 1, moves, [0, 1])
    with open_session(gpus=2, output_root=tmp_path) as session:
        result = session.bfs(graph, preset="balanced")
        assert result.bfs_completed and list(result.layer_sizes) == [1 << i for i in range(32)]
    # Same first image as digit 1, but destroys the common direction.
    bad = GraphDefinition.matrix(2, 1, moves + [([0, 1, 0, 2], q)], [0, 1])
    assert compile_radix_layers(bad, lambda: None) is None



def test_scaled_intervals_wrap_merge_and_defer_first_arrival(tmp_path):
    from itertools import product
    from multigpubfs import open_session

    moves = [([1, d, 0, 2], 8) for d in (0, 1, 3, 1)] + [([1, 0, 0, 1], 8)]
    graph = GraphDefinition.matrix(2, 1, moves, [0, 1])
    goals = [[0, 1], [2, 2], [3, 2], [5, 0]]
    expected = set()
    for length in range(6):
        for word in product(range(len(moves)), repeat=length):
            state = graph.start
            for label in word:
                state = graph.successor(state, label)
            if state in goals:
                expected.add((goals.index(state), word))
    with open_session(gpus=2, output_root=tmp_path) as session:
        result = session.bfs(graph, preset="balanced", save_all_states=True)
        assert result.report["backend"] == "analytic_matrix_scaled_digits"
        layers = graph.exact_layers(32)
        assert list(result.layer_sizes) == list(map(len, layers))
        for depth, layer in enumerate(layers):
            assert sorted(result.iter_states(depth)) == list(map(tuple, layer))
        window = session.solve(graph, targets=goals, goal_mode="window", extra_steps=5)
        got = [(r["target_index"], tuple(r["generator_ids"])) for r in window.iter_paths()]
        assert len(got) == len(expected) and set(got) == expected
        assert window.report["completed_through_length"] == 5


def test_interval_decoder_with_redundant_digits_on_large_layers():
    from multigpubfs.radix_layers import compile_radix_layers

    q = 1 << 18
    graph = GraphDefinition.matrix(2, 2, [([1, d, 0, 2], q) for d in (0, 1, 3)], [0, 1, 1, 1])
    layers = compile_radix_layers(graph, lambda: None)
    assert layers.layer_sizes()[:3] == (1, 3, 8)
    assert len(layers.layer_sizes()) == 19 and layers.layer_sizes()[-1] == q
    assert layers.intervals[-1] == ((0, q),)


@pytest.mark.parametrize("q,scale,offset,mix", [
    (17,-1,1,(0,0)), (15,1,5,(0,0)), (12,2,1,(0,0)), (16,2,1,(0,0)),
    (17,-1,1,(1,0)), (15,1,5,(2,-1)), (12,2,1,(1,0)),
])
def test_phased_radix_archive_and_labelled_paths(tmp_path, q, scale, offset, mix):
    from itertools import product
    from multigpubfs import open_session
    from multigpubfs.radix_layers import compile_radix_layers

    moves = [([2,0,0,h, 4*h,4,0,h*h, 0,0,scale,offset, 0,0,0,1], q) for h in ((0,1,1) if scale == 2 else (0,2,2))]
    u,v = mix
    for matrix,_ in moves:
        h = matrix[3]
        matrix[8:12] = [(2-scale)*u+4*h*v, (4-scale)*v, scale, offset+u*h+v*h*h]
    graph = GraphDefinition.matrix(4, 1, moves, [0,0,0,1])
    layers = graph.exact_layers(64)
    goals = [[2,4,0,1], [2,3,0,1]]
    if scale == 2:
        # 0,1,3,7,3,... mod 12 and 0,1,3,7,15,15,... mod 16.
        # At phase 1 only 0 and 1 are reachable. Phase 3 may occur later.
        goals = [[1,1,1,1], [2,4,1,1], [1,1,3,1], [5,25%q,3,1], [1,1,15%q,1]]
        goals = [list(row) for row in dict.fromkeys(map(tuple, goals))]
        assert compile_radix_layers(graph, lambda: None).domain == sum(map(len, layers))
    goals = [[x,y,(phase+u*x+v*y)%q,one] for x,y,phase,one in goals]
    expected = set()
    for length in range(7):
        for word in product(range(3), repeat=length):
            state = graph.start
            for label in word:
                state = graph.successor(state, label)
            if state in goals:
                expected.add((goals.index(state), word))
    distance = min(len(word) for _, word in expected)
    with open_session(gpus=2, output_root=tmp_path) as session:
        result = session.bfs(graph, preset="maxmemory", save_all_states=True)
        assert result.report["backend"] == "analytic_matrix_phased_radix"
        assert result.bfs_completed and list(result.layer_sizes) == list(map(len, layers))
        for depth, layer in enumerate(layers):
            assert set(result.iter_states(depth)) == set(map(tuple, layer))
        nearest = session.solve(graph, targets=goals, goal_mode="nearest")
        witness, = nearest.iter_paths()
        assert witness["length"] == distance and (witness["target_index"], tuple(witness["generator_ids"])) in expected
        window = session.solve(graph, targets=goals, goal_mode="window", extra_steps=6-distance)
        words = [(r["target_index"], tuple(r["generator_ids"])) for r in window.iter_paths()]
        assert window.report["completed_through_length"] == 6
        assert len(words) == len(expected) and set(words) == expected

    moves[0][0][2] = 1  # The first step is unchanged, but the phase feeds back later.
    coupled = GraphDefinition.matrix(4, 1, moves, [0,0,0,1])
    assert compile_radix_layers(coupled, lambda: None) is None


def test_modular_clock_intersections_keep_nonunit_freedom():
    from multigpubfs.radix_layers import _modular_solution

    # 2x=2 gives x=1 or 7. The next constraint needs the second lift.
    equations = [([2], 2), ([3], 9)]
    assert _modular_solution(equations, 1, 12, lambda: None) == [7]
    assert _modular_solution(equations + [([6], 0)], 1, 12, lambda: None) is None
    # Neither coefficient is invertible. Compare with the original equations
    # for all possible right hand sides, including inconsistent intersections.
    reachable = {((4*x+6*y) % 12, (6*x+8*y) % 12) for x in range(12) for y in range(12)}
    for a in range(12):
        for b in range(12):
            result = _modular_solution([([4,6], a), ([6,8], b)], 2, 12, lambda: None)
            assert (result is not None) == ((a,b) in reachable)
            if result is not None:
                x,y = result
                assert ((4*x+6*y) % 12, (6*x+8*y) % 12) == (a,b)


def test_wide_nonunit_clock_archive_and_paths(tmp_path):
    from multigpubfs import open_session

    n, q = 17, 12
    moves = []
    for h in (0, 2, 2):
        m = [int(i == j) for i in range(n) for j in range(n)]
        m[:4] = [2,0,0,h]
        m[n:n+4] = [4*h,4,0,h*h]
        m[2*n:2*n+4] = [0,0,2,1+h]
        moves.append((m,q))
    seed = [0,0,0,1]+[i % q for i in range(4,n)]
    graph = GraphDefinition.matrix(n, 1, moves, seed)
    layers = graph.exact_layers(64)
    target = graph.successor(seed, 1)
    with open_session(gpus=2, output_root=tmp_path) as session:
        result = session.bfs(graph, save_all_states=True)
        assert result.report["backend"] == "analytic_matrix_phased_radix"
        assert result.bfs_completed and list(result.layer_sizes) == list(map(len, layers))
        for depth, layer in enumerate(layers):
            assert set(result.iter_states(depth)) == set(map(tuple, layer))
        routes = session.solve(graph, targets=[target], goal_mode="window", extra_steps=3)
        assert routes.report["completed_through_length"] == 4
        assert sorted(tuple(row["generator_ids"]) for row in routes.iter_paths()) == [(1,), (2,)]


@pytest.mark.parametrize("q,t,pauses", [(21, 1, False), (24, 6, False), (21, 1, True),
                                      (24, 6, "orbit"), (21, 1, "reset"), (24, 6, "mixed")])
def test_clock_in_coupled_rows_roundtrips_archive_and_all_words(tmp_path, q, t, pauses):
    from itertools import product
    from multigpubfs import open_session

    # x'=2x+b, y=x^2, z=x+(depth mod 2). Only w=x+t*z is stored.
    moves = [([2+3*t, 0, -3*t*(1+t), t+(1+t)*b,
               4*b, 4, -4*b*t, b*b, 3, 0, -1-3*t, 1+b, 0, 0, 0, 1], q)
             for b in (0, 5, 5)]
    if pauses:
        identity = [int(i % 5 == 0) for i in range(16)]
        if pauses == "orbit":
            # x=w-t*z and y=x^2, so (q/2)*(y-x) vanishes for even q.
            # The same matrix changes e.g. (0,1,0,1) outside this orbit.
            identity[:3] = [1-q//2, q//2, t*(q//2)]
        moves.insert(0, (identity, q))
        moves.insert(3, ([v + q for v in identity], q))
        if pauses in ("reset", "mixed"):
            moves[0] = ([0]*15 + [1], q)
            if pauses == "reset":
                moves[3] = moves[0]
    graph = GraphDefinition.matrix(4, 1, moves, [0, 0, 0, 1])
    layers = graph.exact_layers(64)
    target = graph.successor(graph.start, 2 if pauses else 1)
    expected = set()
    for length in range(1, 6):
        for word in product(range(len(moves)), repeat=length):
            state = graph.start
            for label in word:
                state = graph.successor(state, label)
            if state == target:
                expected.add(word)
    with open_session(gpus=2, output_root=tmp_path) as session:
        result = session.bfs(graph, save_all_states=True)
        assert result.report["backend"] == "analytic_matrix_phased_radix"
        assert result.bfs_completed and sum(result.layer_sizes) == 2*q
        assert list(result.layer_sizes) == list(map(len, layers))
        for depth, layer in enumerate(layers):
            assert set(result.iter_states(depth)) == set(map(tuple, layer))
        window = session.solve(graph, targets=[target], goal_mode="window", extra_steps=4)
        assert window.report["completed_through_length"] == 5
        assert sorted(tuple(r["generator_ids"]) for r in window.iter_paths()) == sorted(expected)


def test_clock_seed_stabilizer_that_changes_a_later_layer_is_not_idle():
    from multigpubfs.radix_layers import compile_radix_layers

    q = 24
    active = [([2,0,0,b, 4*b,4,0,b*b, 0,0,-1,1, 0,0,0,1], q) for b in (0,1)]
    # y-x vanishes for digit values 0 and 1, but not for 2.
    change = ([0,1,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1], q)
    graph = GraphDefinition.matrix(4, 1, active + [change], [0,0,0,1])
    assert compile_radix_layers(graph, lambda: None) is None


def test_coupled_clock_large_domain_counts_without_enumeration():
    from multigpubfs.radix_layers import compile_radix_layers

    q = 15_900_003
    graph = GraphDefinition.matrix(4, 1, [
        ([5, 0, -6, 1+2*b, 4*b, 4, -4*b, b*b, 3, 0, -4, 1+b, 0, 0, 0, 1], q)
        for b in (0, 5)], [0, 0, 0, 1])
    plan = compile_radix_layers(graph, lambda: None)
    assert plan.domain == 31_800_006
    assert tuple(plan.layer_sizes()) == (1, 2, 3, 6, 12, 24, 48, 96, 192, 384, 768,
        1536, 3072, 6144, 12288, 24576, 49152, 98304, 196608, 393216, 786432,
        1572864, 3145728, 6291456, 11705699, 7511395)


def test_session_radix_reuse_separates_seed_and_label_order(tmp_path, monkeypatch):
    from multigpubfs import open_session, radix_layers

    moves = [([5, 0, -6, 1+2*b, 4*b, 4, -4*b, b*b, 3, 0, -4, 1+b, 0, 0, 0, 1], 21)
             for b in (0, 5)]
    graph = GraphDefinition.matrix(4, 1, moves, [0, 0, 0, 1])
    target = graph.successor(graph.start, 1)
    with open_session(gpus=2, output_root=tmp_path) as session:
        result = session.solve(graph, targets=[target])
        assert next(iter(result.iter_paths()))["generator_ids"] == [1]
        with monkeypatch.context() as reuse:
            reuse.setattr(radix_layers, "compile_radix_layers",
                          lambda *a, **kw: pytest.fail("lost certified decoder"))
            archived = session.bfs(graph, save_all_states=True)
            assert set(archived.iter_states(1)) == {tuple(graph.successor(graph.start, i)) for i in (0, 1)}
        swapped = GraphDefinition.matrix(4, 1, moves[::-1], graph.start)
        result = session.solve(swapped, targets=[target])
        assert next(iter(result.iter_paths()))["generator_ids"] == [0]
        new_seed = [1, 0, 1, 1]
        shifted = session.bfs(swapped, start=new_seed, save_all_states=True)
        assert list(shifted.iter_states(0)) == [tuple(new_seed)]
    assert session._radix_certificate is None
