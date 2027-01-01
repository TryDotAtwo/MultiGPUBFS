"""Reference controls for a compact symmetric normalizer quotient."""
from collections import defaultdict
from itertools import permutations, product
from math import factorial, prod

from multigpubfs.api import open_session
from multigpubfs.conjugate_layers import ConjugateLayers
from multigpubfs.graph_definition import GraphDefinition
from multigpubfs.symmetric_cycle_quotient import (
    SymmetricCycleLayers, _canonical, _lifts, _orbit_size,
)


def _check():
    pass


_check.remaining_seconds = lambda: 60


def _assert_exact(seed, moves, plan):
    assert isinstance(plan, SymmetricCycleLayers)
    frontier = {seed}
    seen = set(frontier)
    for depth, count in enumerate(plan.sizes):
        rows = list(plan.iter_layer_states(depth))
        assert len(rows) == count == len(frontier)
        assert set(rows) == frontier
        frontier = {tuple(row[i] for i in move) for row in frontier for move in moves} - seen
        seen |= frontier
    assert not frontier


def test_all_binary_position_partitions_through_six():
    # The controls vary states and partitions rather than recognizing a graph.
    for n in range(1, 7):
        for colors in product(range(2), repeat=n):
            blocks = tuple(tuple(i for i, c in enumerate(colors) if c == k)
                           for k in range(2))
            order = prod(factorial(len(row)) for row in blocks)
            groups = defaultdict(set)
            for state in permutations(range(n)):
                groups[_canonical(state, colors)].add(state)
            for signature, expected in groups.items():
                rows = list(_lifts(signature, blocks))
                assert len(rows) == len(expected) == _orbit_size(signature, order)
                assert set(rows) == expected


def test_compact_symmetric_normalizer_reaches_public_api(tmp_path):
    n, split = 8, 4
    seed = tuple(range(n))
    moves = []
    for i in range(split):
        for j in range(split, n):
            move = list(range(n))
            move[i], move[j] = move[j], move[i]
            moves.append(tuple(move))
    moves = tuple(moves)
    plan = ConjugateLayers.compile(seed, moves, 1000, _check)
    _assert_exact(seed, moves, plan)
    assert sum(map(len, plan.layers)) == 158
    assert sum(plan.sizes) == factorial(n)
    graph = GraphDefinition.permutation([list(m) for m in moves], list(seed))
    with open_session(output_root=tmp_path) as session:
        result = session.traverse(graph, max_seconds=15)
    assert result.report["status"] == "COMPLETE"
    assert tuple(result.report["layer_sizes"]) == plan.sizes


def test_directed_non_swap_action_and_unknown_orbit():
    # Conjugation by the two full position classes preserves the operator
    # support, even though none of the operators is a transposition.
    n = 6
    seed = tuple(range(n))
    moves = []
    for i in range(3):
        for j in range(3):
            if i == j:
                continue
            for k in range(3, n):
                move = list(range(n))
                move[i], move[j], move[k] = j,k,i
                moves.append(tuple(move))
    moves = tuple(moves)
    plan = SymmetricCycleLayers.compile(seed, moves, 1000, _check)
    _assert_exact(seed, moves, plan)
    assert sum(plan.sizes) == factorial(n)//2
    assert sum(map(len, plan.layers)) < sum(plan.sizes)
