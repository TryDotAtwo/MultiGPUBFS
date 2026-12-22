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
