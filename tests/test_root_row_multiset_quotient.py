"""Exact normalizer quotient for directed permutation and physical matrix states."""
from math import comb

from multigpubfs.api import open_session
from multigpubfs.conjugate_layers import ConjugateLayers
from multigpubfs.graph_definition import GraphDefinition
from multigpubfs.row_multiset_quotient import RowMultisetLayers


def _check():
    pass


_check.remaining_seconds = lambda: 30


def _exact(graph, proof, capacity):
    oracle = graph.exact_layers(capacity)
    assert tuple(map(len, oracle)) == proof.sizes
    for depth, layer in enumerate(oracle):
        rows = list(proof.iter_layer_states(depth))
        assert len(rows) == len(layer)
        assert set(rows) == set(map(tuple, layer))


def _additive_action(n, mod):
    moves = []
    for i in range(n):
        for j in range(n):
            if i != j:
                matrix = [int(a == b) for a in range(n) for b in range(n)]
                matrix[i*n+j] = 1
                moves.append((matrix, mod))
    return moves


def test_row_multiset_matrix_complete_small_and_default_api(tmp_path):
    n = 6
    graph = GraphDefinition.matrix(n, 1, _additive_action(n, 3), [0,0,0,1,1,1])
    proof = RowMultisetLayers.compile(graph, _check)
    _exact(graph, proof, 1000)
    assert proof.domain == 728
    assert sum(map(len, proof.layers)) == 99
    with open_session(output_root=tmp_path) as session:
        result = session.traverse(graph)
    assert result.report["backend"] == "analytic_root_row_multiset"
    assert result.report["status"] == "COMPLETE"
    assert tuple(result.report["layer_sizes"]) == proof.sizes
    assert result.report["row_multiset_representatives"] == 99


def test_row_multiset_mixed_moduli_wrapping_and_noninvertible_archive(tmp_path):
    n = 3
    moves = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            matrix = [int(a == b) for a in range(n) for b in range(n)]
            matrix[i*n+i] = 0
            matrix[i*n+j] = -(1 << 63)
            for mod in (0,3,2):
                moves.append((matrix,mod))
    seed = [-(1<<63),1]*2 + [(1<<63)-1,-1]
    graph = GraphDefinition.matrix(n, 2, moves, seed)
    proof = RowMultisetLayers.compile(graph, _check)
    _exact(graph, proof, 1000)
    assert proof.domain == 301
    with open_session(output_root=tmp_path) as session:
        result = session.traverse(graph, max_seconds=15, save_all_states=True)
    assert result.report["status"] == "COMPLETE"
    assert tuple(result.report["layer_sizes"]) == proof.sizes
    assert result.report["row_multiset_representatives"] == 169


def test_repeated_symbols_without_individual_transposition_generators():
    n = 6
    moves = []
    for i in range(3):
        for j in range(3):
            if i == j:
                continue
            for k in range(3,n):
                move = list(range(n))
                move[i],move[j],move[k] = j,k,i
                moves.append(tuple(move))
    seed = (0,0,0,1,1,1)
    graph = GraphDefinition.permutation([list(m) for m in moves], list(seed))
    proof = ConjugateLayers.compile(seed, tuple(moves), 1000, _check)
    assert isinstance(proof, RowMultisetLayers)
    _exact(graph, proof, 100)
    assert sum(map(len, proof.layers)) == 4


def test_large_row_multiset_against_independent_distance_formula(tmp_path):
    n = 20
    graph = GraphDefinition.matrix(n, 1, _additive_action(n, 2), [1]+[0]*(n-1))
    # Every step changes at most one bit. For every nonzero target,
    # add target bits first, then (if necessary) remove the seed bit.
    # Hence distance equals Hamming distance with zero excluded.
    expected = [comb(n,d)-(d==1) for d in range(n+1)]
    with open_session(output_root=tmp_path) as session:
        result = session.traverse(graph,max_seconds=30)
    assert result.report["backend"] == "analytic_root_row_multiset"
    assert result.report["status"] == "COMPLETE"
    assert result.report["layer_sizes"] == expected
    assert result.report["rank_domain"] == (1<<n)-1
    assert result.report["row_multiset_representatives"] == 39
