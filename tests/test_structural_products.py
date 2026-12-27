"""Independent controls for actual resource and structural decisions."""

from collections import Counter
from math import comb, factorial

import pytest

from multigpubfs import GraphDefinition, open_session, structural_storage, workload_geometry as geometry
from multigpubfs.structural_storage import ProofProgress, ProofUnavailable


def check():
    pass


def test_dependent_columns_and_hidden_summands_before_physical_table(tmp_path, monkeypatch):
    # u=x+y, v=x+2y. A separate z remains visible, so a physical product
    # exists but would have to enumerate the joint (u,v) orbit.
    p, cols = 5, 1025
    moves = []
    for col, dual in (((1, 1), (2, -1)), ((1, 2), (-1, 1))):
        for offset, gain in ((1, 0), (0, -2)):
            matrix = [int(i == j) + (col[i] if i < 2 else 0) *
                      (gain*dual[j] if j < 2 else offset*int(j == 3))
                      for i in range(4) for j in range(4)]
            moves.append((matrix, p))
    moves.append(([int(i == j) + int(i == 2 and j == 3) for i in range(4) for j in range(4)], p))
    values = [1 + i % (p-1) for i in range(cols)]
    graph = GraphDefinition.matrix(4, cols, moves + moves[:1], [0]*(3*cols) + values)
    compact = GraphDefinition.matrix(4, 1, moves, [0, 0, 0, 1])
    expected = compact.exact_layers(p**3)
    original = geometry._EnumeratedMatrixBlock.compile

    def admitted(positions, *args):
        assert len(positions) == 1, "joint physical block was expanded before structural recognition"
        return original(positions, *args)

    monkeypatch.setattr(geometry._EnumeratedMatrixBlock, "compile", staticmethod(admitted))
    plan = geometry.MatrixBlockProductLayers.compile(graph)
    assert plan.coordinates.adapter_kind == "matrix-product-columns"
    assert plan.domain == p**3 and plan.layer_sizes() == tuple(map(len, expected))
    goal = graph.successor(graph.start, 0)
    off_chart = goal.copy()
    off_chart[-1] = (off_chart[-1]+1) % p
    assert [i for _, i, _, _ in plan.path_targets(enumerate([off_chart, goal]), check)] == [1]
    with open_session(gpus=1, output_root=tmp_path) as session:
        result = session.bfs(graph, save_all_states=True)
        assert result.execution_backend == "analytic_matrix_block_product"
        assert result.layer_sizes == list(map(len, expected))
        for d, layer in enumerate(expected):
            assert sorted(result.iter_states(d)) == sorted(
                tuple(x*v % p for x in row for v in values) for row in layer)


def test_quotient_distances_without_cartesian_delta_times_profile_table():
    # Groups of two equal-incidence coordinates. A simultaneous pair
    # toggle, each single toggle and a global complement are available.
    groups = 8
    masks = [1 << i for i in range(2*groups)] + [3 << (2*i) for i in range(groups)]
    masks += [(1 << (2*groups))-1]
    start = [0, 1]*(2*groups)
    moves = [[i ^ ((mask >> (i//2)) & 1) for i in range(len(start))] for mask in masks]
    graph = GraphDefinition.permutation(moves, start)
    orbit = graph.xor_orbit()
    counts = Counter()
    for empty in range(groups+1):
        for full in range(groups-empty+1):
            partial = groups-empty-full
            ways = comb(groups, empty) * comb(groups-empty, full) * (1 << partial)
            counts[min(groups-empty, 1+groups-full)] += ways
    plan = geometry.XorRelationLayers.compile(orbit, check)
    assert plan.layer_sizes() == tuple(counts[i] for i in range(len(counts)))
    assert set(plan.iter_layer_states(1)) == {tuple(graph.successor(start, i)) for i in range(len(moves))}
    relations = geometry.XorGeneratorRelations.compile(orbit, check)
    assert relations.shortest_word(masks[-1]) == (len(moves)-1,)


def test_star_recurrence_and_path_iterator_beyond_recursion(monkeypatch):
    width = 145
    start = list(range(width))
    swaps = []
    for j in range(1, width):
        row = start.copy()
        row[0], row[j] = row[j], row[0]
        swaps.append(row)
    star = geometry.StarTranspositionLayers.compile(GraphDefinition.permutation(swaps, start))
    assert sum(star.layer_sizes()) == factorial(width)
    assert set(star.iter_layer_states(1)) == set(map(tuple, swaps))
    # Compare the recurrence, including disjoint nontrivial outer cycles,
    # against an independently generated exact small histogram.
    sub = GraphDefinition.permutation([x[:6] for x in swaps[:5]], start[:6])
    assert tuple(geometry._star_layer_coefficients(5, check)[1][-1]) == tuple(map(len, sub.exact_layers(720)))

    n = 1031
    start = [1] + [0]*(n-1)
    edges = []
    for j in range(1, n):
        row = list(range(n))
        row[j-1], row[j] = row[j], row[j-1]
        edges.append(row)
    path = geometry.TranspositionPathLayers.compile(GraphDefinition.permutation(edges, start))
    assert path.layer_sizes() == (1,)*n
    assert next(path.iter_layer_states(n-1)) == tuple(reversed(start))


def test_price_and_memory_decline_only_the_current_proposal(monkeypatch):
    # A stage takes 0.25 s per operation on a clock with 0.5 s left.
    # It can finish one more operation, but not the next hundred.
    times = iter((10., 10.25, 10.5))
    monkeypatch.setattr(structural_storage, "perf_counter", lambda: next(times))

    def finite():
        pass

    finite.remaining_seconds = lambda: 0.5
    stage = ProofProgress(finite)
    stage.advance(1, 1)
    with pytest.raises(ProofUnavailable):
        stage.advance(1, 100)
    # No budget is inferred for an unrelated invocation.
    ProofProgress(check).advance(1, 100)
    monkeypatch.setattr(structural_storage, "inventory", lambda: {"available_bytes": 1 << 20})
    graph = GraphDefinition.matrix(2, 1, [([1, 1, 0, 1], 1 << 30)], [0, 1])
    assert geometry.CyclicTranslationLayers.compile(graph, check=check) is None


def test_shared_step_inside_a_product_never_needs_the_joined_state_table(tmp_path, monkeypatch):
    # Two private swaps, a common directed rotation and an independent
    # tail. The repeated rotation remains a separate original label.
    start = list(range(8))
    moves = [[1, 0, 2, 3, 4, 5, 6, 7],
             [0, 1, 2, 4, 3, 5, 6, 7],
             [1, 2, 0, 4, 5, 3, 6, 7],
             [0, 1, 2, 3, 4, 5, 7, 6]]
    graph = GraphDefinition.permutation(moves + [moves[2]], start)
    exact = graph.exact_layers(factorial(3)**2 * factorial(2))

    def refuse_joint(*args):
        pytest.fail("attempted to enumerate a factor with a shared-step proof")

    monkeypatch.setattr(geometry, "_local_permutation_layers", refuse_joint)
    with open_session(gpus=1, output_root=tmp_path) as session:
        result = session.bfs(graph, save_all_states=True)
    assert result.execution_backend == "analytic_independent_permutation"
    assert result.layer_sizes == list(map(len, exact))
    for depth, layer in enumerate(exact):
        assert sorted(result.iter_states(depth)) == sorted(map(tuple, layer))
