import json

from multigpubfs.graph_definition import GraphDefinition
from multigpubfs.synchronized_coordinates import compile_synchronized, restore_synchronized


def test_synchronized_repeated_labels_and_conjugate_actions():
    # The second block distinguishes all symbols. Its swap is shifted by
    # one position relative to the first block's swap.
    graph = GraphDefinition.permutation(
        [[1, 2, 0, 4, 5, 3, 6], [1, 0, 2, 3, 5, 4, 6], list(range(7))],
        [-1, -1, 9, 3, 4, 5, 7], generator_names=["cycle", "swap", "loop"])
    native, proof = compile_synchronized(graph)
    assert proof["representative_positions"] == [3, 4, 5]
    assert proof["constant_positions"] == [[6, 7]]
    assert native.generator_names == graph.generator_names
    assert json.loads(json.dumps(proof)) == compile_synchronized(graph)[1]
    pending = [native.start]
    seen = set()
    while pending:
        row = pending.pop()
        if tuple(row) in seen:
            continue
        seen.add(tuple(row))
        full = restore_synchronized(row, proof)
        if row == native.start:
            assert full == graph.start
        for label in range(graph.generator_count):
            child = native.successor(row, label)
            assert restore_synchronized(child, proof) == graph.successor(full, label)
            pending.append(child)
    assert len(seen) == 6
    assert compile_synchronized(graph, deadline=0) == (graph, None)


def test_synchronized_requires_every_label_and_seed_relation():
    cycle = [1, 2, 0, 4, 5, 3]
    swap = [1, 0, 2, 4, 3, 5]
    for moves, seed in [
        ([cycle, swap, [0, 1, 2, 4, 3, 5]], list(range(6))),
        ([cycle, swap], [0, 0, 1, 2, 3, 2]),
        ([list(range(6))], list(range(6))),
    ]:
        graph = GraphDefinition.permutation(moves, seed)
        assert compile_synchronized(graph) == (graph, None)


def test_common_projection_past_the_old_input_work_and_target_gates():
    from multigpubfs.path_coordinates import compile_native_path_coordinates, restore_path_state

    # One regression covers all former size gates, using distinct alphabets,
    # repeated labelled moves and ordered targets. No native benchmark.
    period, blocks = 6, 1024
    n = blocks * period
    moves = [[i - i % period + (i + step) % period for i in range(n)] for step in range(period)]
    graph = GraphDefinition.permutation((moves * 16), list(range(n)))
    targets = [graph.successor(graph.start, label) for label in range(graph.generator_count)]
    native, roots, proof = compile_native_path_coordinates(
        graph, targets, deadline=None, byte_planes=False, bidirectional=True)
    assert native.state_elements == period and native.generator_count == graph.generator_count
    assert len(roots) == len(targets)
    assert all(restore_path_state(root, proof) == goal for root, goal in zip(roots, targets))
