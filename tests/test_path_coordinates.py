"""Column projection must preserve endpoints for the original ordered labels."""

import json

import pytest

from multigpubfs.graph_definition import GraphDefinition, I64_MAX
from multigpubfs.path_coordinates import compile_path_coordinates, restore_path_state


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
def test_no_equal_matrix_columns_is_an_identity(graph):
    targets = [graph.start]
    native, selected, proof = compile_path_coordinates(graph, targets)
    assert native is graph and selected is targets and proof is None
