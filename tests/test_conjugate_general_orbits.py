"""Exact conjugate quotients outside the full distinct-symbol symmetric orbit."""

from itertools import permutations

from multigpubfs.api import open_session
from multigpubfs.conjugate_layers import ConjugateLayers
from multigpubfs.graph_definition import GraphDefinition
from multigpubfs.workload_geometry import IndependentPermutationLayers


def _layers(seed, moves):
    layer, seen = {seed}, {seed}
    result = []
    while layer:
        result.append(layer)
        layer = {tuple(row[i] for i in move) for row in layer for move in moves} - seen
        seen |= layer
    return result


def _grid(height, width):
    result = []
    for i in range(height * width):
        for j in (i - 1 if i % width else -1, i - width):
            if j >= 0:
                move = list(range(height * width))
                move[i], move[j] = move[j], move[i]
                result.append(tuple(move))
    return tuple(result)


def _check():
    pass


_check.remaining_seconds = lambda: float("inf")


def _compare(seed, moves, *, limit=10000):
    quotient = ConjugateLayers.compile(seed, moves, limit, _check)
    assert quotient is not None
    expected = _layers(seed, moves)
    assert tuple(map(len, expected)) == quotient.layer_sizes()
    for depth, layer in enumerate(expected):
        rows = list(quotient.iter_layer_states(depth))
        assert len(rows) == len(layer)
        assert set(rows) == layer
    assert sum(map(len, quotient.layers)) < sum(quotient.sizes)
    return quotient


def test_general_conjugate_quotient_reaches_ordinary_session(tmp_path):
    # No individual transpositions; the reached orbit is a proper subset of S4.
    # The root has distinct arbitrary (including negative) symbols.
    moves = ((1, 2, 3, 0), (3, 0, 1, 2), (1, 0, 3, 2), (3, 2, 1, 0))
    seed = (17, -4, 9, 8)
    q = _compare(seed, moves)
    assert sum(q.sizes) == 8
    assert sum(map(len, q.layers)) == 5
    assert ConjugateLayers.compile(seed, moves, 4, _check) is None
    # Reversing the candidate order does not alter the proved distance layers.
    assert _compare(seed, tuple(reversed(moves))).sizes == q.sizes
    graph = GraphDefinition.permutation([list(m) for m in moves], list(seed))
    plan = IndependentPermutationLayers.compile(graph, traversal=True, check=_check)
    assert isinstance(plan.components[0].plan, ConjugateLayers)
    with open_session(output_root=tmp_path) as session:
        result = session.traverse(graph, max_seconds=15)
    assert result.report["status"] == "COMPLETE"
    assert result.report["backend"] == "analytic_independent_permutation"
    assert tuple(result.report["layer_sizes"]) == q.sizes


def test_root_partition_preserved_up_to_symbol_renaming(tmp_path):
    moves = _grid(2, 3)
    seed = (11, -2, 8, 8, -2, 11)
    q = _compare(seed, moves)
    assert sum(q.sizes) == 90
    assert len(q.group) == 4
    assert sum(map(len, q.layers)) == 28

    graph = GraphDefinition.permutation([list(m) for m in moves], list(seed))
    plan = IndependentPermutationLayers.compile(graph, traversal=True, check=_check)
    assert isinstance(plan.components[0].plan, ConjugateLayers)
    with open_session(output_root=tmp_path) as session:
        result = session.traverse(graph, max_seconds=15)
    assert result.report["status"] == "COMPLETE"
    assert tuple(result.report["layer_sizes"]) == q.sizes


def test_all_directed_two_generator_actions_on_four_positions():
    # Exhaustive small semantic control, not a restriction on compiler inputs.
    # Include repeated symbols with unequal multiplicities and arbitrary labels.
    moves = tuple(permutations(range(4)))
    accepted = 0
    for i, first in enumerate(moves):
        for second in moves[i:]:
            action = (first, second)
            for seed in ((0, 1, 2, 3), (0, 0, 1, 2), (0, 1, 0, 1)):
                quotient = ConjugateLayers.compile(seed, action, 24, _check)
                if quotient is None:
                    continue
                accepted += 1
                expected = _layers(seed, action)
                assert tuple(map(len, expected)) == quotient.sizes
                for depth, layer in enumerate(expected):
                    rows = list(quotient.iter_layer_states(depth))
                    assert len(rows) == len(layer)
                    assert set(rows) == layer
    assert accepted
