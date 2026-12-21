"""Native path coordinates must preserve endpoints for the original ordered labels."""

import json

import pytest

from multigpubfs.graph_definition import GraphDefinition, I64_MAX, I64_MIN
from multigpubfs.path_coordinates import compile_path_coordinates, restore_path_state


@pytest.mark.parametrize("preset", ["balanced", "maxmemory"])
def test_synchronized_path_roots_keep_public_ids_and_all_labeled_moves(preset):
    from multigpubfs.path_search import _native_path_inputs

    n = 27
    seed = list(range(900, 900 + n)) + [i % 3 for i in range(n)]
    cycle = [base + (i + 1) % n for base in (0, n) for i in range(n)]
    identity = list(range(2 * n))
    graph = GraphDefinition.permutation([cycle, identity, cycle], seed)
    roots = [seed, graph.successor(seed, 0)]
    active = [(1, roots[1]), (0, seed)]
    native, rows, proof = _native_path_inputs(graph, roots, active, preset=preset, bidirectional=True)
    proof = json.loads(json.dumps(proof))
    assert native.state_elements == n and native.generator_names == graph.generator_names
    assert ("storage_coordinates" in proof) == (preset == "maxmemory")
    assert proof["native_graph_sha256"] == native.digest()
    for row, (_, root) in zip(rows, active, strict=True):
        assert restore_path_state(row, proof) == root
        for label in range(3):
            assert restore_path_state(native.successor(list(row), label), proof) == graph.successor(root, label)
    incompatible = roots[1][:n] + seed[n:]
    original, unchanged, evidence = _native_path_inputs(
        graph, [seed, incompatible], [(1, incompatible)], bidirectional=True)
    assert original is graph and unchanged == [incompatible] and evidence is None


@pytest.mark.parametrize("alphabet", [256, 257])
def test_maxmemory_symbol_digits_preserve_labels_targets_and_inverse(alphabet):
    from multigpubfs.path_search import _native_path_inputs

    start = [I64_MIN, I64_MAX, *range(alphabet - 2), I64_MIN]
    n = len(start)
    identity = list(range(n))
    shift = identity[1:] + [0]
    graph = GraphDefinition.permutation([shift, identity, shift], start)
    targets = [tuple(start), tuple(graph.successor(start, 0))]
    active = list(enumerate(targets))
    assert _native_path_inputs(graph, targets, active)[0] is graph
    native, encoded, proof = _native_path_inputs(graph, targets, active, preset="maxmemory")
    assert proof["planes"] == (1 if alphabet == 256 else 2)
    assert native.state_elements == n * proof["planes"]
    assert native.generator_names == graph.generator_names
    for source, row in zip(targets, encoded):
        assert all(0 <= x <= 255 for x in row)
        assert restore_path_state(row, proof) == list(source)
        for label in range(graph.generator_count):
            child = native.successor(list(row), label)
            assert restore_path_state(child, proof) == graph.successor(list(source), label)
    with pytest.raises(ValueError, match="PATH_SYMBOL_LAYOUT"):
        restore_path_state([255] * native.state_elements if alphabet == 257 else [-1] * n, proof)
    assert compile_path_coordinates(graph, targets, byte_planes=True, maximum_work=n)[0] is graph


def test_wide_generator_table_has_input_sized_default_but_honors_explicit_limits():
    from multigpubfs.path_search import _native_path_inputs

    start = list(range(512))
    shift = start[1:] + [0]
    graph = GraphDefinition.permutation([start] * 255 + [shift], start)
    targets = [tuple(shift)]
    native, encoded, proof = _native_path_inputs(graph, targets, [(0, targets[0])], preset="maxmemory")
    assert native.state_elements == 1024 and native.generator_names == graph.generator_names
    assert native.successor(native.start, 254) == native.start
    assert tuple(native.successor(native.start, 255)) == encoded[0]
    assert restore_path_state(encoded[0], proof) == shift
    for limit in ({"maximum_work": 250_000}, {"deadline": 0.0}):
        original, roots, evidence = compile_path_coordinates(graph, targets, byte_planes=True, **limit)
        assert original is graph and roots is targets and evidence is None


@pytest.mark.parametrize("start,planes", [([I64_MAX] * 25, 1), ([0] * 25, 1), (list(range(256)), 2)])
def test_symbol_planes_include_unseen_reverse_roots_and_preserve_public_indices(start, planes):
    from multigpubfs.path_search import _native_path_inputs

    n = len(start)
    graph = GraphDefinition.permutation([list(range(n))], start)
    targets = [start, [-1] * n, [-2] * n]
    active = [(2, targets[2]), (1, targets[1])]
    if start[0] == 0:
        assert _native_path_inputs(graph, targets, active, preset="maxmemory")[0] is graph
    native, encoded, proof = _native_path_inputs(
        graph, targets, active, preset="maxmemory", bidirectional=True)
    assert proof["planes"] == planes and native.state_elements == n * planes
    assert restore_path_state(native.start, proof) == start
    assert all(0 <= x <= 255 for row in encoded for x in row)
    assert [restore_path_state(row, proof) for row in encoded] == targets[:0:-1]


def test_equal_columns_commute_with_each_labeled_step_in_actual_i64_arithmetic():
    # -1 and -2 have the same Python integer hash. The last row distinguishes
    # the two column classes and the first row overflows on the first move.
    move = ([2, 0, 1, 1], 0)
    graph = GraphDefinition.matrix(
        2, 4, [move, ([3, 1, -2, 1], 6), move, ([1, 0, 0, 1], 0)],
        [I64_MAX] * 4 + [-1, -2, -1, -2], name="labels",
        generator_names=["a", "reduce", "a-again", "loop"], expected_max_unique_states=1234,
    )
    original = graph.to_dict()
    first = graph.successor(graph.start, 0)
    assert first[:4] == [-2] * 4
    targets = [tuple(first), graph.start, first]
    native, projected, proof = compile_path_coordinates(graph, targets)
    assert graph.to_dict() == original
    assert native.generator_names == graph.generator_names
    assert native.action == dict(graph.action, cols=2)
    assert native.to_dict()["expected_max_unique_states"] == 1234
    assert proof["representative_columns"] == [0, 1]
    assert proof["column_map"] == [0, 1, 0, 1]
    assert proof["original_graph_sha256"] == graph.digest()
    assert proof["native_graph_sha256"] == native.digest() != graph.digest()
    proof = json.loads(json.dumps(proof))
    assert restore_path_state(native.start, proof) == graph.start
    assert [restore_path_state(s, proof) for s in projected] == [list(t) for t in targets]
    for x, y in zip(targets, projected, strict=True):
        for label in range(graph.generator_count):
            assert restore_path_state(native.successor(list(y), label), proof) == graph.successor(list(x), label)


def test_column_projection_keeps_the_entire_original_query_if_any_target_conflicts():
    graph = GraphDefinition.matrix(2, 3, [([1, 1, 0, 1], 7)], [0, 1, 0, 1, 1, 1])
    conflict = graph.successor(graph.start, 0)
    conflict[-1] += 7  # Congruence is insufficient for exact target equality.
    targets = [graph.start, conflict]
    native, selected, proof = compile_path_coordinates(graph, targets)
    assert native is graph and selected is targets and proof is None


def test_whole_matrix_projection_preserves_the_pressure_query_word():
    cols = 68
    graph = GraphDefinition.matrix(
        2, cols, [([a, b, 0, 1], (1 << 20) + 3) for a, b in ((2, 0), (2, 1), (2, 0), (1, 0))],
        [0] * cols + [1] * cols,
    )
    target = [(1 << 20) - 1] * cols + [1] * cols
    native, selected, proof = compile_path_coordinates(graph, [target])
    assert (proof["original_state_elements"], proof["native_state_elements"]) == (136, 2)
    x = native.start
    for _ in range(20):
        x = native.successor(x, 1)
    assert selected == [tuple(x)]
    assert restore_path_state(x, proof) == target
    with pytest.raises(ValueError, match="PATH_COLUMN_LAYOUT"):
        restore_path_state(x[:-1], proof)


@pytest.mark.parametrize("graph", [
    GraphDefinition.permutation([[1, 0]], [1, 1]),
    GraphDefinition.matrix(1, 2, [([1], 5)], [0, 5]),
    GraphDefinition.matrix(2, 1, [([0, 1, 1, 0], 0)], [2, 2]),
])
def test_no_applicable_matrix_projection_is_an_identity(graph):
    targets = [graph.start]
    native, selected, proof = compile_path_coordinates(graph, targets)
    assert native is graph and selected is targets and proof is None


def test_field_projection_nonadjacent_pivots_preserve_targets_and_original_words():
    # No two columns coincide. Column 1 = 3 col 0, column 3 = col 0 - col 2.
    shear = ([1, -1, 0, 1], 7)
    graph = GraphDefinition.matrix(
        2, 4, [shear, ([0, 1, 1, 0], 7), shear, ([1, 0, 0, 1], 7)],
        [1, 3, 0, 1, 0, 0, 1, 6], generator_names=["s", "swap", "s2", "loop"],
    )
    targets = [graph.successor(graph.start, label) for label in range(graph.generator_count)]
    native, compact, proof = compile_path_coordinates(graph, targets)
    proof = json.loads(json.dumps(proof))
    assert proof["kind"] == "matrix_dependent_columns" and proof["prime"] == 7
    assert proof["representative_columns"] == [0, 2]
    assert proof["coefficients"] == [[1, 3, 0, 1], [0, 0, 1, 6]]
    assert proof["original_graph_sha256"] == graph.digest()
    assert proof["native_graph_sha256"] == native.digest()
    assert native.generator_names == graph.generator_names
    assert native.action == dict(graph.action, cols=2)
    assert restore_path_state(native.start, proof) == graph.start
    assert [restore_path_state(t, proof) for t in compact] == targets
    for x, y in zip(targets, compact, strict=True):
        for label in range(graph.generator_count):
            assert restore_path_state(native.successor(list(y), label), proof) == graph.successor(x, label)


@pytest.mark.parametrize("moduli,coefficient,start", [
    ((5, 7), 1, [1, 2]), ((0, 8), 1, [1, 2]), ((7,), I64_MAX, [1, 2]),
    ((7,), 1, [1, 8]), ((9,), I64_MAX, [1, 2]), ((9,), 1, [1, 10]),
    ((9,), 1, [3, 6]), ((0,), 1, [2, 4]),
])
def test_projection_rejects_unsafe_noncanonical_or_nonunit_actions(moduli, coefficient, start):
    graph = GraphDefinition.matrix(1, 2, [([coefficient], p) for p in moduli], start)
    targets = [graph.start]
    native, compact, proof = compile_path_coordinates(graph, targets)
    assert native is graph and compact is targets and proof is None


@pytest.mark.parametrize("modulo,coefficient", [(9, 2), (8, I64_MAX), (0, I64_MAX)])
def test_ring_projection_preserves_actual_wrapping(modulo, coefficient):
    graph = GraphDefinition.matrix(1, 2, [([coefficient], modulo)], [1, 2])
    target = graph.successor(graph.start, 0)
    native, compact, proof = compile_path_coordinates(graph, [target])
    assert proof["kind"] == "matrix_ring_columns" and "prime" not in proof
    assert proof["modulo"] == modulo and proof["coefficients"] == [[1, 2]]
    assert restore_path_state(native.start, proof) == graph.start
    assert restore_path_state(compact[0], proof) == target
    assert restore_path_state(native.successor(native.start, 0), proof) == target


def test_signed_ring_recovers_negative_coefficients_and_minimum_value():
    graph = GraphDefinition.matrix(1, 3, [([I64_MIN], 0)], [-1, I64_MIN, 1])
    target = graph.successor(graph.start, 0)
    assert target == [I64_MIN, 0, I64_MIN]
    native, compact, proof = compile_path_coordinates(graph, [target])
    proof = json.loads(json.dumps(proof))
    assert proof["coefficients"] == [[1, I64_MIN, -1]]
    assert restore_path_state(native.start, proof) == graph.start
    assert restore_path_state(compact[0], proof) == target
    with pytest.raises(ValueError, match="PATH_COLUMN_LAYOUT"):
        restore_path_state([1 << 63], proof)


def test_unit_elimination_revisits_early_nonunit_columns():
    # The first column has no unit mod 6. Pivoting at column 1 changes
    # the residual of column 0 to 3 - 2 = 1.
    graph = GraphDefinition.matrix(2, 3, [([1, -1, 0, 1], 6)], [2, 1, 0, 3, 1, 1])
    target = graph.successor(graph.start, 0)
    native, compact, proof = compile_path_coordinates(graph, [target], affine_columns=False)
    assert proof["representative_columns"] == [1, 0]
    assert proof["coefficients"] == [[0, 1, 4], [1, 0, 1]]
    assert restore_path_state(native.start, proof) == graph.start
    assert restore_path_state(native.successor(list(compact[0]), 0), proof) == graph.successor(target, 0)
    conflict = target.copy()
    conflict[-1] = (conflict[-1] + 1) % 6
    assert compile_path_coordinates(graph, [target, conflict])[2] is None


def test_nonzero_residual_without_a_unit_never_returns_partial_pivots():
    graph = GraphDefinition.matrix(2, 3, [([1, 0, 0, 1], 9)], [1, 2, 0, 0, 3, 6])
    assert compile_path_coordinates(graph, [graph.start])[2] is None


def test_failed_unit_scan_charges_work_even_without_elimination():
    from multigpubfs.affine_coordinates import AffineBudgetExceeded, _Budget
    from multigpubfs.path_coordinates import _ring_factor

    graph = GraphDefinition.matrix(1, 4, [([1], 16)], [0, 2, 4, 6])
    with pytest.raises(AffineBudgetExceeded):
        _ring_factor(graph.action, graph.start, 4, _Budget(2, None, None))


def test_composite_modulus_pressure_query_with_all_distinct_columns():
    q, cols = (1 << 20) + 3, 68
    assert q % 7 == 0
    scales = list(range(1, cols + 1))
    graph = GraphDefinition.matrix(
        2, cols, [([a, b, 0, 1], q) for a, b in ((2, 0), (2, 1), (2, 0), (1, 0))],
        [0] * cols + scales,
    )
    target = [((1 << 20) - 1) * scale % q for scale in scales] + scales
    native, compact, proof = compile_path_coordinates(graph, [target])
    assert proof["kind"] == "matrix_ring_columns" and proof["modulo"] == q
    assert proof["coefficients"] == [scales] and native.state_elements == 2
    state = native.start
    for _ in range(20):
        state = native.successor(state, 1)
    assert compact == [tuple(state)] and restore_path_state(state, proof) == target


def test_binary_field_projection_allows_wrapping_that_preserves_parity():
    graph = GraphDefinition.matrix(2, 3, [([I64_MAX, I64_MAX, 1, 0], 2)], [1, 0, 1, 0, 1, 1])
    expected = graph.successor(graph.start, 0)
    native, compact, proof = compile_path_coordinates(graph, [expected])
    assert proof["prime"] == 2 and native.state_elements == 4
    assert restore_path_state(native.successor(native.start, 0), proof) == expected
    assert restore_path_state(compact[0], proof) == expected


@pytest.mark.parametrize("conflict", [[3, 4], [3, 11]])
def test_projection_rejects_incompatible_or_noncanonical_target(conflict):
    graph = GraphDefinition.matrix(1, 2, [([3], 5)], [1, 2])
    targets = [graph.start, conflict]
    native, compact, proof = compile_path_coordinates(graph, targets)
    assert native is graph and compact is targets and proof is None


@pytest.mark.parametrize("limit", [{"maximum_work": 1}, {"deadline": 0.0}])
def test_independent_copy_certificate_survives_incomplete_field_probe(limit):
    graph = GraphDefinition.matrix(1, 3, [([3], 5)], [1, 2, 1])
    targets = [graph.start, graph.successor(graph.start, 0)]
    native, compact, proof = compile_path_coordinates(graph, targets, **limit)
    assert proof["kind"] == "matrix_equal_columns" and native.state_elements == 2
    assert [restore_path_state(t, proof) for t in compact] == targets
    native, compact, proof = compile_path_coordinates(graph, targets)
    assert proof["kind"] == "matrix_dependent_columns" and native.state_elements == 1
    assert [restore_path_state(t, proof) for t in compact] == targets


def test_fixed_matrix_columns_keep_labelled_steps_and_reverse_targets():
    graph = GraphDefinition.matrix(2, 4, [([1, 1, 0, 1], 5), ([1, -1, 0, 1], 5)],
                                   [1, 0, 2, 0, 0, 1, 0, 1])
    target = graph.successor(graph.start, 1)
    native, roots, proof = compile_path_coordinates(graph, [target], bidirectional=True)
    assert proof["kind"] == "matrix_fixed_columns"
    assert proof["representative_columns"] == [1] and native.start == [0, 1]
    assert restore_path_state(roots[0], proof) == target
    for label in range(2):
        child = native.successor(list(roots[0]), label)
        assert restore_path_state(child, proof) == graph.successor(target, label)
    target[0] = 4
    _, other, alternative = compile_path_coordinates(graph, [target], bidirectional=True)
    assert alternative is None or alternative["kind"] != "matrix_fixed_columns"
    assert restore_path_state(other[0], alternative) == target



def test_constant_inside_linear_basis_keeps_reverse_roots_and_labels():
    for modulus in (5, 6):
        graph = GraphDefinition.matrix(2, 3, [([1, d, 0, 1], modulus) for d in (1, -1, 1)],
                                       [1, 0, 1, 0, 1, 1])
        targets = [graph.successor(graph.start, i) for i in range(3)]
        native, roots, proof = compile_path_coordinates(graph, targets, bidirectional=True)
        assert native.state_elements == 2 and proof["kind"] == "matrix_fixed_basis"
        assert compile_path_coordinates(graph, targets, combine_fixed=False)[0].state_elements == 4
        for i, root in enumerate(roots):
            assert restore_path_state(root, proof) == targets[i]
            for label in range(3):
                child = native.successor(list(root), label)
                assert restore_path_state(child, proof) == graph.successor(targets[i], label)
        targets[0][0] = 2
        targets[0][2] = 3
        _, _, other = compile_path_coordinates(graph, targets)
        assert other is None or other["kind"] != "matrix_fixed_basis"


@pytest.mark.parametrize("modulus", [0, 5, 6])
def test_affine_column_offset_with_no_fixed_input_column(modulus):
    graph = GraphDefinition.matrix(2, 2, [([1, d, 0, 1], modulus) for d in (1, -1, 1)],
                                   [0, 1, 1, 1])
    targets = [graph.successor(graph.start, i) for i in range(3)]
    native, roots, proof = compile_path_coordinates(graph, targets, bidirectional=True)
    assert proof["kind"] == "matrix_affine_columns" and native.state_elements == 2
    for root, target in zip(roots, targets):
        assert restore_path_state(root, proof) == target
        for label in range(3):
            child = native.successor(list(root), label)
            assert restore_path_state(child, proof) == graph.successor(target, label)
    targets[0][1] += 1
    assert compile_path_coordinates(graph, targets)[2] is None


def test_affine_column_relation_must_hold_for_all_labels():
    graph = GraphDefinition.matrix(2, 2, [([1, 1, 0, 1], 5), ([1, 0, 1, 1], 5)], [0, 1, 1, 1])
    assert compile_path_coordinates(graph, [])[2] is None



@pytest.mark.parametrize("modulus,step", [(6, 2), (12, 4), (0, -2)])
def test_nonunit_differences_reduce_only_the_coefficient_search(modulus, step):
    graph = GraphDefinition.matrix(2, 2, [([1, d, 0, 1], modulus) for d in (step, -step)],
                                   [0, 1, 1, 2])
    target = graph.successor(graph.start, 0)
    native, roots, proof = compile_path_coordinates(graph, [target], bidirectional=True)
    assert proof["kind"] == "matrix_affine_columns" and native.state_elements == 2
    assert proof["modulo"] == modulus and native.action["generators"] == graph.action["generators"]
    assert restore_path_state(roots[0], proof) == target
    for label in range(2):
        child = native.successor(list(roots[0]), label)
        assert restore_path_state(child, proof) == graph.successor(target, label)
    if modulus:
        target[1] = (target[1] + 3) % modulus
        assert compile_path_coordinates(graph, [target])[2] is None
