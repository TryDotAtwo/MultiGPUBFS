"""Public consumers of a hidden product with a non-translational phase action."""

from collections import Counter
from itertools import product

import pytest

from multigpubfs import GraphDefinition, open_session
from multigpubfs.affine_product import compile_affine_phase_product
from multigpubfs.api import BfsSession


def _fixture():
    # A has period three in a six-place physical cycle. C and D must
    # always have equal phases. The last signed coordinate never moves.
    start = [-7, 2, 2] * 2 + [3, 0, 0, 4, 0, 0, 5, 0, 0, -42]

    def move(blocks, *, reflect=False):
        action = list(range(len(start)))
        for offset, width in ((0, 6), (6, 3), (9, 3), (12, 3)):
            if offset in blocks:
                for i in range(width):
                    action[offset+i] = offset + ((-i if reflect else i+1) % width)
        return action

    # In hidden coordinates (a,b,c) the physical phases are
    # (a,a+b,b+c,b+c). Reflection fixes the seed but changes c to -2b-c.
    reflect = move((9, 12), reflect=True)
    return GraphDefinition.permutation(
        [move((0, 6)), move((6, 9, 12)), move((9, 12)), reflect, reflect, move(())], start,
    )


def test_projected_phases_preserve_original_states_and_priority(tmp_path, monkeypatch):
    graph = _fixture()
    plan = compile_affine_phase_product(graph)
    assert plan.domain == 27 and plan.packed_archive_reader() is None
    exact = graph.exact_layers(27)
    translations = GraphDefinition.permutation(graph.action["generators"][:3], graph.start)
    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *a, **kw: pytest.fail("unexpected GPU probe"))
    with open_session(gpus=2, output_root=tmp_path) as session:
        assert session.bfs(translations).report["backend"] == "analytic_prime_translation"
        counts = session.bfs(graph)
        archive = session.bfs(graph, save_all_states=True)
    assert counts.report["backend"] == archive.report["backend"] == "analytic_affine_phase_product"
    assert counts.layer_sizes == archive.layer_sizes == list(map(len, exact))
    for d, layer in enumerate(exact):
        assert set(archive.iter_states(d)) == set(map(tuple, layer))
        if d >= len(exact) - 2:
            assert set(map(tuple, counts.get_layer(d))) == set(map(tuple, layer))


def test_projected_phases_keep_labels_and_reject_invalid_targets(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    graph = _fixture()
    target = graph.successor(graph.start, 1)
    unequal = target.copy()
    unequal[12:15] = graph.start[12:15]
    outside_word = target.copy()
    outside_word[0], outside_word[1] = outside_word[1], outside_word[0]
    targets = [unequal, outside_word, target]
    plan = compile_affine_phase_product(graph)
    assert [index for _, index, _, _ in plan.path_targets(enumerate(targets), lambda: None)] == [2]
    expected = Counter()
    for length in range(1, 4):
        for word in product(range(graph.generator_count), repeat=length):
            state = graph.start
            for label in word:
                state = graph.successor(state, label)
            if state == target:
                expected[2, word] += 1
    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *a, **kw: pytest.fail("unexpected GPU probe"))
    with open_session(gpus=2, output_root=tmp_path) as session:
        nearest = session.solve(graph, targets=targets)
        window = session.solve(graph, targets=targets, goal_mode="window", extra_steps=2)
    assert nearest.report["backend"] == window.report["backend"] == "analytic_affine_phase_product"
    assert list(nearest.iter_paths()) == [dict(target_index=2, length=1, generator_ids=[1])]
    assert window.report["completed_through_length"] == 3
    assert Counter((r["target_index"], tuple(r["generator_ids"])) for r in window.iter_paths()) == expected


def test_seed_fixing_nonaffine_phase_table_is_ineligible():
    # Swapping just two of five phases fixes the seed yet fails the affine
    # identity on the complete table. A seed-delta check cannot catch it.
    joint = [1, 2, 3, 4, 0, 6, 7, 8, 9, 5]
    second = [0, 1, 2, 3, 4, 6, 7, 8, 9, 5]
    swap = [0, 2, 1, 3, 4, 5, 6, 7, 8, 9]
    graph = GraphDefinition.permutation([joint, second, swap], [1, 0, 0, 0, 0] * 2)
    assert compile_affine_phase_product(graph) is None


@pytest.mark.parametrize("p", (2, 3))
def test_only_complete_axis_moves_certify_affine_hamming_layers(tmp_path, p):
    from multigpubfs.affine_coordinates import compile_matrix_coordinates
    from multigpubfs.affine_hamming import certify_hamming
    from multigpubfs.workload_geometry import MatrixBlockProductLayers

    # The last move x += y fixes the seed. It is allowed to change a
    # coordinate conditional on another, but not two at once.
    moves = [([1, 0, x, 0, 1, y, 0, 0, 1], p)
             for a in range(1, p) for x, y in ((a, 0), (0, a))]
    shear = ([1, 1, 0, 0, 1, 0, 0, 0, 1], p)
    graph = GraphDefinition.matrix(3, 1, moves + [shear], [0, 0, 1])
    oracle = graph.exact_layers(p**2)
    with open_session(gpus=2, output_root=tmp_path) as session:
        result = session.bfs(graph, save_all_states=True)
    assert result.execution_backend == "analytic_affine_hamming"
    assert result.layer_sizes == [1, 2*(p-1), (p-1)**2]
    for d, rows in enumerate(oracle):
        assert set(result.iter_states(d)) == set(map(tuple, rows))
    # A traversal-only distance proof cannot discard a conditional label
    # for the path solver. The remaining action is not an independent product.
    assert MatrixBlockProductLayers.compile(graph) is None
    for invalid in (moves[:-1] + [shear], moves + [([1, 0, 1, 1, 1, 0, 0, 0, 1], p)]):
        code = compile_matrix_coordinates(GraphDefinition.matrix(3, 1, invalid, [0, 0, 1]), precompress=False)
        assert certify_hamming(code, None, 250_000) is None
