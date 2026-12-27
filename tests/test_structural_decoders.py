"""Exercise the proof boundaries without materializing the large orbits."""

from collections import Counter
from itertools import product
from math import comb
from struct import iter_unpack
from types import SimpleNamespace

import pytest

from multigpubfs.coupled_layers import compile_coupled_layers
from multigpubfs.graph_definition import GraphDefinition
from multigpubfs.radix_layers import compile_radix_layers, session_radix_layers


def check():
    pass


def parity_graph(q):
    # The second coordinate is a digit, not a low-degree polynomial.
    # The first coordinate uses a nonunit step over an even modulus.
    matrices = [[2, 0, 2*d, 0, 0, d, 0, 0, 1] for d in (0, 1, 1)]
    matrices += [[0, 0, 2, 0, 0, 1, 0, 0, 1], [1, 0, 0, 0, 1, 0, 0, 0, 1]]
    return GraphDefinition.matrix(3, 1, [(m, q) for m in matrices], [0, 0, 1])


def test_carry_proof_nonunit_aliases_and_nonperiodic_rejection():
    q = 1 << 30
    graph = parity_graph(q)
    plan = compile_radix_layers(graph, check)
    assert plan is not None and plan.digit_decoder is not None
    assert plan.domain == sum(plan.layer_sizes()) == q // 2
    for value in (0, 1, 2, q//2-1, q//2, q+1):
        assert plan.decode(value) == (2*value % q, value % 2, 1)
    sample = b"".join(plan.archive_blocks(3))
    assert list(iter_unpack("<qqq", sample)) == [plan.decode(i) for i in range(4, 8)]
    by_endpoint = {v: set() for v in range(4)}
    for word in product(range(graph.generator_count), repeat=2):
        state = graph.start
        for g in word:
            state = graph.successor(state, g)
        by_endpoint[state[0]//2].add(word)
    for value, words in by_endpoint.items():
        assert sorted(plan.words(value, 2, check)) == sorted(words)
    # An odd wrap changes parity. No periodic certificate is legal.
    assert compile_radix_layers(parity_graph(q-1), check) is None


def test_matrix_alphabet_and_columns_are_not_chosen_by_size():
    b, q, cols = 37, 997, 35
    graph = GraphDefinition.matrix(2, cols, [([b, d, 0, 1], q) for d in range(b)],
                                   [0]*cols + [1]*cols)
    plan = compile_radix_layers(graph, check)
    assert plan.layer_sizes() == (1, b-1, q-b)
    assert plan.decode(q-1) == (q-1,)*cols + (1,)*cols


def test_hidden_clock_scalar_from_common_action_not_a_diagonal():
    # x'=2x+d, y'=4y+4dx+d^2, c'=5c+1; store (x+c, x+2c, y, 1).
    # No observed diagonal entry supplies the hidden clock multiplier 5.
    q = 11
    moves = [([-1, 3, 0, d+1, -6, 8, 0, d+2, 8*d, -4*d, 4, d*d, 0, 0, 0, 1], q)
             for d in (0, 1)]
    graph = GraphDefinition.matrix(4, 1, moves, [0, 0, 0, 1])
    plan = compile_radix_layers(graph, check)
    expected = graph.exact_layers(5*q)
    assert plan.shear and plan.period == 5 and plan.domain == 5*q
    assert plan.layer_sizes() == tuple(map(len, expected))
    for depth, layer in enumerate(expected):
        assert sorted(plan.iter_layer_states(depth)) == sorted(map(tuple, layer))
        goal = layer[-1]
        d, _, _, word = plan.nearest([(0, goal)], check)
        state = graph.start
        for g in word:
            state = graph.successor(state, g)
        assert d == len(word) == depth and state == goal


def test_long_translation_clock_materializes_only_for_traversal(monkeypatch):
    def graph(q):
        return GraphDefinition.matrix(3, 1, [([2, 0, d, 0, 1, 1, 0, 0, 1], q)
                                             for d in (0, 1)], [0, 0, 1])

    small = session_radix_layers(graph(257), check, None, traversal=True)
    assert small.period == 257 and sum(small.layer_sizes()) == small.domain == 257**2
    q = 1 << 30
    session = SimpleNamespace(_radix_certificate=None)
    big = graph(q)
    plan = session_radix_layers(big, check, session)
    assert plan.domain == q*q and plan.period == q
    goal = (3, q-1, 1)
    assert next(plan.path_targets([(0, goal)], check))[:3] == (q-1, 0, goal)
    monkeypatch.setattr("multigpubfs.structural_storage.inventory", lambda: {"available_bytes": q})
    assert session_radix_layers(big, check, session, traversal=True) is None
    assert session_radix_layers(big, check, session) is plan


def test_public_output_limit_precedes_a_long_clock_word(tmp_path):
    from multigpubfs import open_session

    q = 1 << 30
    graph = GraphDefinition.matrix(3, 1, [([2, 0, d, 0, 1, 1, 0, 0, 1], q)
                                         for d in (0, 1)], [0, 0, 1])
    with open_session(gpus=1, output_root=tmp_path) as session:
        result = session.solve(graph, targets=[[3, q-1, 1]], goal_mode="nearest", max_output_bytes=q)
        assert result.report["backend"] == "analytic_matrix_phased_radix"
        assert result.report["d_min"] == q-1
        assert result.status == "INCOMPLETE" and result.report["stop_reason"] == "OUTPUT_LIMIT"


def test_long_scaled_chain_and_composite_line_without_a_unit_coordinate():
    q, length = 30, 66
    n = length + 2
    # Pulse moves one position per label. Every pulse adds a multiple
    # of (2, 3). None of the pairwise digit differences has full order.
    digits = (0, 6, 10, 15)
    moves = []
    for d in digits:
        m = [0] * (n*n)
        m[0] = m[n+1] = 1
        for j in range(2, n):
            m[j], m[n+j] = 2*d, 3*d
            if j+1 < n:
                m[(j+1)*n+j] = 1
        moves.append((m, q))
    graph = GraphDefinition.matrix(n, 1, moves, [0, 0, 1] + [0]*(length-1))
    plan = compile_radix_layers(graph, check)
    assert plan.period == q and len(plan.layer_sizes()) == length+1
    residues = {0}
    for depth in range(length+1):
        expected = {(2*z % q, 3*z % q) for z in residues}
        assert {v[:2] for v in plan.iter_layer_states(depth)} == expected
        residues = {(x+d) % q for x in residues for d in digits}
    state = (2, 3) + (0,)*length
    depth, _, _, word = plan.nearest([(0, state)], check)
    row = graph.start
    for g in word:
        row = graph.successor(row, g)
    assert depth == length and tuple(row) == state


def test_shared_word_without_private_moves_on_every_factor():
    sizes = (3, 5, 7)
    first, all_moves, start = [], [], []
    for n in sizes:
        pos = list(range(len(start), len(start)+n))
        rotation = pos[1:] + pos[:1]
        first.extend(pos if start else rotation)
        all_moves.extend(rotation)
        start.extend([1] + [0]*(n-1))
    graph = GraphDefinition.permutation([first, all_moves], start)
    plan = compile_coupled_layers(graph, check)
    expected = graph.exact_layers(3*5*7)
    assert plan.layer_sizes() == tuple(map(len, expected))
    for depth, layer in enumerate(expected):
        assert sorted(plan.iter_layer_states(depth)) == sorted(map(tuple, layer))


def test_private_offsets_keep_counts_and_terminal_rows_beyond_u64():
    k = 66
    moves = []
    for j in range(k):
        p = list(range(2*k))
        p[2*j], p[2*j+1] = p[2*j+1], p[2*j]
        moves.append(p)
    moves.append([j ^ 1 for j in range(2*k)])
    graph = GraphDefinition.permutation(moves, [0, 1]*k)
    plan = compile_coupled_layers(graph, check)
    counts = Counter()
    for h in range(k+1):
        counts[min(h, 1+k-h)] += comb(k, h)
    assert plan.domain == 1 << k
    assert plan.layer_sizes() == tuple(counts[i] for i in range(len(counts)))
    assert sorted(plan.iter_layer_states(1)) == sorted(tuple(graph.successor(graph.start, g))
                                                      for g in range(len(moves)))


def test_factor_storage_lower_bound_and_actual_cancellation(monkeypatch):
    # Adjacent swaps force every permutation of the first distinct block.
    n = 16
    moves = []
    for i in range(n-1):
        p = list(range(n+2))
        p[i], p[i+1] = p[i+1], p[i]
        moves.append(p)
    moves.append(moves[0][:n] + [n+1, n])
    graph = GraphDefinition.permutation(moves, list(range(n+2)))
    monkeypatch.setattr("multigpubfs.structural_storage.inventory", lambda: {"available_bytes": 1 << 30})

    def forbidden(*args):
        raise AssertionError("orbit must not be enumerated")

    monkeypatch.setattr("multigpubfs.coupled_layers._image", forbidden)
    assert compile_coupled_layers(graph, check) is None

    def expired():
        raise TimeoutError

    with pytest.raises(TimeoutError):
        compile_coupled_layers(graph, expired)
    with pytest.raises(TimeoutError):
        compile_radix_layers(parity_graph(30), expired)
