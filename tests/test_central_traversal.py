import pytest

from multigpubfs import GraphDefinition, open_session
from multigpubfs.central_traversal import compile_central_traversal


def action(rows, biases):
    # Homogeneous coordinates of an affine action on (u, z).
    m = len(rows)
    n = m + 2
    moves = []
    for i, row in enumerate(rows):
        matrix = [int(x == y) for x in range(n) for y in range(n)]
        matrix[i*n+n-1] = 1
        for j in range(m):
            matrix[m*n+j] = (row >> j) & 1
        matrix[m*n+n-1] = biases[i]
        moves.append((matrix, 2))
    return GraphDefinition.matrix(n, 1, moves, [0]*(n-1)+[1])


@pytest.mark.parametrize("rows", [(2, 0, 0), (6, 4, 0), (2, 4, 0)])
def test_central_decoding(rows, tmp_path):
    graph = action(rows, (1, 0, 1))
    expected = graph.exact_layers(16)
    proof = compile_central_traversal(graph, lambda: None, None, None)
    assert proof.layer_sizes() == tuple(map(len, expected))
    with open_session(gpus=2, output_root=tmp_path) as session:
        result = session.bfs(graph)
    assert result.report["backend"] == "analytic_central_binary"
    for d in range(len(expected)-2, len(expected)):
        assert set(map(tuple, result.get_layer(d))) == set(map(tuple, expected[d]))


def test_non_involution_does_not_get_involution_formula():
    graph = action((3, 0, 0), (1, 0, 1))
    assert compile_central_traversal(graph, lambda: None, None, None) is None


def test_matrix_terminal_cost_is_bounded():
    n = 16
    identity = [int(i == j) for i in range(n) for j in range(n)]
    moves = []
    for j in range(1, n-1):
        for position in (j, j*n+n-1):
            move = identity.copy()
            move[position] = 1
            moves.append((move, 2))
    proof = compile_central_traversal(GraphDefinition.matrix(n, n, moves, identity),
                                      lambda: None, None, None)
    assert len(proof.counts) == 29 and sum(proof.counts) == 2**29
    assert [len(proof.samples[d]) for d in (27, 28)] == [56, 2]


def test_nonscalar_analytic_counts_and_terminal_decoder(tmp_path):
    from time import perf_counter

    from multigpubfs.api import _analytic_traversal

    # One noncommuting pair supplies an eight-point factor with histogram
    # [1, 2, 2, 2, 1]. The other axes form an independent binary cube.
    # Repeated labels change the proof work but preserve the distances.
    axes = 64
    n = axes + 2  # central bit, quotient, homogeneous coordinate
    moves = []
    for i in range(axes):
        matrix = [int(a == b) for a in range(n) for b in range(n)]
        matrix[(i + 1) * n + n - 1] = 1
        if i == 0:
            matrix[2] = 1
        moves.append((matrix, 2))
    graph = GraphDefinition.matrix(n, 1, moves * 8, [0] * (n - 1) + [1])
    started = perf_counter()
    proof = compile_central_traversal(graph, lambda: None, None, None)
    assert proof is not None and proof.domain == 2 ** (axes + 1)
    assert len(proof.plan.labels) == graph.generator_count
    result = _analytic_traversal(graph, proof, tmp_path / "proof", "balanced",
                                 started, None, save_all_states=False, backend=proof.backend)
    from math import comb

    expected = [sum(c * comb(axes - 2, h - i)
                    for i, c in enumerate((1, 2, 2, 2, 1)) if h >= i)
                for h in range(axes + 3)]
    assert result.layer_sizes == expected
    assert result.last_layer() == [[1, 0, 0] + [1] * (axes - 1)]
    assert len(result.get_layer(axes + 1)) == axes
    print("central domain", proof.domain, "labels", graph.generator_count,
          "diameter", result.completed_depth, "retained", expected[-2:])


def test_central_query_and_selection_have_independent_clocks():
    graph = action((2, 0, 0), (1, 0, 1))
    assert compile_central_traversal(graph, lambda: None, 0, None) is None
    assert compile_central_traversal(graph, lambda: None, None, 0) is None
