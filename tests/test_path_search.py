from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import errno
from hashlib import sha256
from itertools import combinations, product
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from threading import Barrier
from types import SimpleNamespace

import pytest

from multigpubfs import path_search
from multigpubfs.api import open_session
from multigpubfs import path_lineage
from multigpubfs.graph_definition import GraphDefinition, I64_MAX
from multigpubfs.path_network import PathNetwork, close_path_group, connect


torch = pytest.importorskip("torch")
pytest.importorskip("pyarrow")


@pytest.mark.parametrize("external", [False, True])
def test_auto_nearest_direction_public_receipt(tmp_path, monkeypatch, external):
    from multigpubfs.cluster import Cluster, Placement, _active
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST

    for key in (_PATH_COMPACT, _PATH_SEGMENTED_NEAREST, "MGBFS_NATIVE_DISTRIBUTED_NEAREST", "WORLD_SIZE"):
        monkeypatch.delenv(key, raising=False)
    start = list(range(6))
    moves = []
    for i in range(5):
        move = start.copy()
        move[i], move[i+1] = move[i+1], move[i]
        moves.append(move)
    graph = GraphDefinition.permutation(moves, start)
    target = [1, 2, 0, 3, 4, 5]
    cluster = (Cluster(Placement(0, 0, 2, "127.0.0.1", 33001, 33002, 33003, "direction"),
                       {}, tmp_path) if external else None)
    token = _active.set(cluster)
    try:
        with open_session(gpus=2, output_root=tmp_path) as session:
            for mode in ("auto", "forward", "bidirectional", "omitted", "balanced-default"):
                kwargs = {} if mode in ("omitted", "balanced-default") else {"direction": mode}
                preset = "balanced" if mode in ("auto", "balanced-default") else "maxmemory"
                result = session.solve(graph, targets=iter([target, target]), preset=preset,
                                       output=tmp_path / mode, **kwargs)
                assert result.report["d_min"] == 2
                if mode in ("auto", "omitted"):
                    plan = result.report["direction_selection"]
                    assert plan["requested"] == "auto" and plan["target_count"] == 1
                    assert (plan.get("source") == "MAXMEMORY_DEFAULT") == (mode == "omitted")
                    assert plan["selected"] == result.report["direction"] == "bidirectional"
                    assert plan["reason"] == "REVERSIBLE_BRANCHING_SINGLE_TARGET"
                else:
                    expected = "forward" if mode == "balanced-default" else mode
                    assert result.report["direction"] == expected and "direction_selection" not in result.report
    finally:
        _active.reset(token)


def test_implicit_direction_respects_path_controls_and_window():
    from multigpubfs.api import _default_path_direction
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST

    for tuning in ("off", "full"):
        assert _default_path_direction("maxmemory", "nearest", tuning, {}) == "forward"
    assert _default_path_direction("maxmemory", "window", "auto", {}) == "forward"
    for key in (_PATH_COMPACT, _PATH_SEGMENTED_NEAREST, "MGBFS_NATIVE_DISTRIBUTED_NEAREST",
                "MGBFS_SEGMENT_QUEUE_CAP", "MGBFS_PATH_PARENT_HOST_BYTES"):
        assert _default_path_direction("maxmemory", "nearest", "auto", {key: "0"}) == "forward"


def test_auto_nearest_requires_distinct_branching_and_certified_inverse():
    select = path_search._auto_nearest_direction
    graph = GraphDefinition.matrix(1, 1, [([k], 7) for k in (0, 2, 3, 4)], [1])
    assert select(graph, [(6,)], "nearest")["reason"] == "REVERSE_ACTION_UNCERTIFIED"
    assert select(graph, [(5,), (6,)], "nearest")["selected"] == "forward"
    assert select(graph, [(3,)], "nearest")["reason"] == "DIRECT_TARGET"
    loops = GraphDefinition.permutation([[0, 1, 2], [1, 0, 2]] * 6, [1, 1, 0])
    assert select(loops, [(0, 1, 1)], "nearest")["distinct_neighbors"] == 0
    with pytest.raises(ValueError, match="PATH_AUTO_DIRECTION_REQUIRES_NEAREST"):
        select(graph, [(6,)], "window")


@pytest.mark.parametrize("mode", ["nearest", "window"])
def test_joint_sign_exclusion_before_gpu_launch(tmp_path, mode):
    # Each block can realize either sign, but no word changes just one sign.
    start = list(range(16))
    cycle = [*range(1, 8), 0, *range(9, 16), 8]
    swap = [1, 0, *range(2, 8), 9, 8, *range(10, 16)]
    graph = GraphDefinition.permutation([cycle, swap, start], start)
    odd = [1, 0, *range(2, 16)]
    crossed = [8, *range(1, 8), 0, *range(9, 16)]
    with open_session(gpus=2) as session:
        result = session.solve(graph, targets=[odd, crossed], output=tmp_path / mode, goal_mode=mode)
    assert result.status == "UNREACHABLE" and not list(result.iter_paths())
    assert result.report["domain_exclusion"] == dict(
        kind="component_multisets_and_signs", blocks=2, signed_blocks=2,
        sign_rank=1, multiset_mismatches=1, excluded_targets=2)
    assert result.report["d_min"] is None
    from multigpubfs.path_invariants import outside_path_domain
    assert outside_path_domain(graph, [odd, swap], lambda: None) is None
    even = [1, 2, 0, *range(3, 16)]
    assert outside_path_domain(graph, [odd, even], lambda: None)["pair_mismatches"] == 1
    assert outside_path_domain(graph, [even, cycle], lambda: None) is None
    repeated = GraphDefinition.permutation([cycle, swap], start[:8]+[9]*8)
    assert outside_path_domain(repeated, [odd[:8]+[9]*8], lambda: None) is None


@pytest.mark.parametrize("q", [7, 8])
def test_matrix_invariant_excludes_only_outside_targets(q):
    from multigpubfs.path_invariants import outside_path_domain

    # A common translation and scaling preserve equality of the two entries.
    moves = [([1,0,1, 0,1,1, 0,0,1],q), ([2,0,0, 0,2,0, 0,0,1],q)]
    graph = GraphDefinition.matrix(3, 1, moves, [0,0,1])
    proof = outside_path_domain(graph, [(1,2,1), (q,q,1)], lambda: None)
    assert proof["dimension"] == 1 and proof["excluded_targets"] == 2
    assert outside_path_domain(graph, [(1,2,1), (2,2,1)], lambda: None) is None


def _fixture():
    return GraphDefinition.permutation([[1, 2, 0], [1, 0, 2], [1, 2, 0]], [0, -1, -1])


def _records(result):
    return Counter(
        (row["target_index"], tuple(row["generator_ids"])) for row in result.iter_paths()
    )


def _oracle(graph, targets, max_length):
    indices = {tuple(state): i for i, state in enumerate(dict.fromkeys(map(tuple, targets)))}
    records = Counter()
    for length in range(max_length + 1):
        for word in product(range(graph.generator_count), repeat=length):
            state = graph.start
            for generator in word:
                state = graph.successor(state, generator)
            if tuple(state) in indices:
                records[indices[tuple(state)], word] += 1
    return records


@pytest.fixture
def local_torch_ranks(monkeypatch):
    # Only the test replaces the NVIDIA admission gate. Both logical owners
    # execute the same deduplication, routing and path implementation.
    monkeypatch.setattr(path_search, "_cuda_devices", lambda torch, ids: (torch.device("cpu"),) * len(ids))


@pytest.mark.parametrize("direction", ["forward", "bidirectional"])
@pytest.mark.parametrize("start_is_target", [False, True])
def test_window_keeps_alias_generators_repeated_states_and_later_targets(
    local_torch_ranks, tmp_path, direction, start_is_target,
):
    graph = _fixture()
    targets = [[-1, -1, 0], [-1, 0, -1], [7, 7, 7], [-1, -1, 0]]
    if start_is_target:
        targets.insert(1, graph.start)
    distance = 0 if start_is_target else 1
    limit = distance + 3
    result = path_search.solve(
        graph, targets=targets, output=tmp_path, devices=(0, 1),
        direction=direction, goal_mode="window", extra_steps=3,
    )
    assert result.status == "COMPLETE"
    assert result.report["d_min"] == distance
    assert result.report["completed_through_length"] == limit
    assert _records(result) == _oracle(graph, targets, limit)
    assert result.report == json.loads((tmp_path / "report.json").read_text())
    assert result.report["path_bytes"] == (tmp_path / "paths.parquet").stat().st_size


@pytest.mark.parametrize("direction", ["forward", "bidirectional"])
@pytest.mark.parametrize("repeated", [False, True])
def test_session_analytic_swap_window_matches_labeled_oracle(tmp_path, monkeypatch, direction, repeated):
    from multigpubfs.api import BfsSession
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_WINDOW

    monkeypatch.setattr(BfsSession, "_native_nearest", lambda *a, **k: pytest.fail("unexpected GPU probe"))
    monkeypatch.delenv(_PATH_COMPACT, raising=False)
    monkeypatch.delenv(_PATH_SEGMENTED_WINDOW, raising=False)
    start = [0, 7, 0 if repeated else 2, 6, 1, 8]
    generators = []
    # The first position path runs 0 -> 4 -> 2 and has a duplicated edge label.
    for a, b in ((4, 2), (0, 4), (4, 2), (1, 3)):
        move = list(range(len(start)))
        move[a], move[b] = move[b], move[a]
        generators.append(move)
    if repeated:
        generators.insert(0, list(range(len(start))))
    graph = GraphDefinition.permutation(generators, start)
    target = graph.successor(start, int(repeated))
    unreachable = [0, 8, start[2], 6, 1, 7]
    targets = [unreachable, target, start, target]
    expected = _oracle(graph, targets, 3)

    with open_session(gpus=2, output_root=tmp_path, tune="auto") as session:
        result = session.solve(graph, targets=targets, direction=direction, goal_mode="window",
                               extra_steps=3, max_lineage_bytes=0)
        stopped = session.solve(graph, targets=targets, direction=direction, goal_mode="window",
                                extra_steps=3, max_paths=2)

    assert result.status == "COMPLETE"
    assert result.report["backend"] == "analytic_swap_path"
    assert result.report["lineage_storage"] == "none"
    assert result.report["d_min"] == 0 and result.report["completed_through_length"] == 3
    assert _records(result) == expected
    assert stopped.status == "INCOMPLETE" and stopped.report["stop_reason"] == "PATH_LIMIT"
    assert stopped.report["completed_through_length"] == 0 and stopped.report["path_count"] == 2
    assert _records(stopped) <= expected


def test_session_analytic_star_transpositions_nearest_and_labelled_window(tmp_path, monkeypatch):
    from multigpubfs.api import BfsSession
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW

    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *a, **k: pytest.fail("unexpected GPU probe"))
    for setting in (_PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW):
        monkeypatch.delenv(setting, raising=False)
    start = [101, -5, 11, -13, 23, 101]
    generators = [list(range(len(start)))]
    for a, b in ((2, 0), (2, 1), (2, 4), (3, 5), (2, 0)):
        move = list(range(len(start)))
        move[a], move[b] = move[b], move[a]
        generators.append(move)
    graph = GraphDefinition.permutation(generators, start)
    unreachable = start.copy()
    unreachable[0], unreachable[3] = unreachable[3], unreachable[0]
    target = start.copy()
    target[0], target[1] = target[1], target[0]
    targets = [unreachable, target, graph.successor(target, 4), target]
    expected_shortest = _oracle(graph, targets, 3)
    expected_window = _oracle(graph, targets, 4)

    with open_session(gpus=2, output_root=tmp_path, tune="auto") as session:
        nearest = session.solve(graph, targets=targets, direction="forward")
        window = session.solve(graph, targets=targets, direction="bidirectional", goal_mode="window",
                               extra_steps=1, max_lineage_bytes=0)
        partial = session.solve(graph, targets=targets, goal_mode="window", extra_steps=1,
                                max_paths=sum(expected_shortest.values()) + 1)

    assert nearest.status == window.status == "COMPLETE"
    assert nearest.report["backend"] == window.report["backend"] == "analytic_star_transpositions"
    assert nearest.report["d_min"] == nearest.report["completed_through_length"] == 3
    assert nearest.report["path_count"] == 1 and _records(nearest) <= expected_shortest
    assert window.report["d_min"] == 3 and window.report["completed_through_length"] == 4
    assert window.report["lineage_storage"] == "none"
    assert _records(window) == expected_window
    assert partial.status == "INCOMPLETE" and partial.report["stop_reason"] == "PATH_LIMIT"
    assert partial.report["completed_through_length"] == 3
    assert expected_shortest <= _records(partial) <= expected_window


@pytest.mark.parametrize("backend", ["analytic_swap_path", "analytic_xor"])
@pytest.mark.parametrize("options, reason, maximum", [
    ({"extra_steps": I64_MAX}, "LENGTH_RANGE", None),
    ({"max_paths": 0}, "PATH_LIMIT", 1),
    ({"max_output_bytes": 0}, "OUTPUT_LIMIT", 1),
])
def test_analytic_window_checks_length_and_first_row_before_enumeration(tmp_path, monkeypatch, backend,
                                                                     options, reason, maximum):
    from multigpubfs.api import BfsSession
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_WINDOW

    def unexpected(*args, **kwargs):
        pytest.fail("window should stop before enumerating words")

    monkeypatch.setattr(BfsSession, "_native_nearest", unexpected)
    monkeypatch.setattr(path_search, "_write_swap_window", unexpected)
    monkeypatch.setattr(path_search, "_write_xor_words", unexpected)
    monkeypatch.delenv(_PATH_COMPACT, raising=False)
    monkeypatch.delenv(_PATH_SEGMENTED_WINDOW, raising=False)
    target = [1, 0, 2]
    generators = [target, [0, 2, 1]] if backend == "analytic_swap_path" else [target]
    graph = GraphDefinition.permutation(generators, [0, 1, 2])
    with open_session(gpus=2, output_root=tmp_path, tune="auto") as session:
        result = session.solve(graph, targets=[target], goal_mode="window", **options)

    assert result.status == "INCOMPLETE"
    assert result.report["backend"] == backend
    assert result.report["stop_reason"] == reason
    assert result.report["d_min"] == 1 and result.report["max_length"] == maximum
    assert result.report["completed_through_length"] is None and result.report["path_count"] == 0
    assert not list(result.iter_paths())


def test_session_analytic_xor_relations_match_coupled_labels(tmp_path, monkeypatch):
    from multigpubfs.api import BfsSession
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW

    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *a, **k: pytest.fail("unexpected GPU probe"))
    for setting in (_PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW):
        monkeypatch.delenv(setting, raising=False)
    width = 6
    masks = [*(1 << bit for bit in range(width)), 0b000111, 0b111100, 0b111100, 0]
    moves = [[i ^ ((mask >> (i // 2)) & 1) for i in range(2 * width)] for mask in masks]
    start = [1, 0] + [0, 1] * (width - 1)
    graph = GraphDefinition.permutation(moves, start)
    assert not graph.xor_orbit().has_analytic_distance
    exact_layers = graph.exact_layers(1 << width)
    target = graph.successor(graph.successor(start, 6), 7)
    unreachable = [2, *start[1:]]
    targets = [unreachable, target]

    with open_session(gpus=2, output_root=tmp_path, tune="auto") as session:
        traversal = session.traverse(graph, save_all_states=True)
        nearest = session.solve(graph, targets=targets)
        window = session.solve(graph, targets=targets, direction="bidirectional", goal_mode="window",
                               extra_steps=1, max_lineage_bytes=0)

    assert nearest.status == window.status == "COMPLETE"
    assert traversal.bfs_completed
    assert traversal.report["backend"] == nearest.report["backend"] == window.report["backend"] == "analytic_xor_relations"
    assert traversal.layer_sizes == list(map(len, exact_layers))
    for depth, layer in enumerate(exact_layers):
        assert set(traversal.iter_states(depth)) == set(map(tuple, layer))
    assert nearest.report["d_min"] == window.report["d_min"] == 2
    assert nearest.report["completed_through_length"] == 2
    assert _records(nearest) == {(1, (6, 7)): 1}
    assert window.report["completed_through_length"] == 3
    records = _records(window)
    assert records == _oracle(graph, targets, 3)
    assert records[1, (6, 9, 8)] == 1


def test_session_analytic_xor_multipartite_pairs_archive_and_labelled_paths(tmp_path, monkeypatch):
    from multigpubfs.api import BfsSession
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW

    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *a, **k: pytest.fail("unexpected GPU probe"))
    for setting in (_PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW):
        monkeypatch.delenv(setting, raising=False)
    # The first component has K(2,2) through the virtual unit-move
    # vertex and a bridge at one of its axes. The second is even-only
    # K(2,2) and needs a relay for a same-part target.
    masks = [0, 5, 9, 6, 0, 1, 2, 80, 144, 96, 160, 5]
    start = [1, 0] + [0, 1] * 7
    moves = [[i ^ ((mask >> (i // 2)) & 1) for i in range(len(start))] for mask in masks]
    graph = GraphDefinition.permutation(moves, start)
    orbit = graph.xor_orbit()
    assert orbit.domain == 128 and len(orbit.pair_blocks) == 3
    exact = graph.exact_layers(128)
    assert graph.exact_layer_sizes(1) == tuple(map(len, exact))
    unreachable = start.copy()
    unreachable[8], unreachable[9] = unreachable[9], unreachable[8]
    same_part = graph.successor(graph.successor(start, 7), 9)
    odd = graph.successor(graph.successor(start, 1), 5)
    targets = [unreachable, same_part, odd]
    expected_shortest = _oracle(graph, targets, 2)
    expected_window = _oracle(graph, targets, 3)

    with open_session(gpus=2, output_root=tmp_path, tune="auto") as session:
        traversal = session.bfs(graph, save_all_states=True)
        nearest = session.solve(graph, targets=targets)
        window = session.solve(graph, targets=targets, direction="bidirectional", goal_mode="window",
                               extra_steps=1, max_lineage_bytes=0)

    assert traversal.bfs_completed and traversal.report["backend"] == "analytic_xor"
    assert traversal.layer_sizes == list(map(len, exact))
    for depth, layer in enumerate(exact):
        archived = list(traversal.iter_states(depth))
        assert len(archived) == len(layer) and set(archived) == set(map(tuple, layer))
        for state in layer:
            rank = orbit.encode(state)
            word = orbit.shortest_word(rank)
            actual = start
            for label in word:
                actual = graph.successor(actual, label)
            assert len(word) == depth and actual == state
    assert nearest.status == window.status == "COMPLETE"
    assert nearest.report["d_min"] == window.report["d_min"] == 2
    assert nearest.report["path_count"] == 1 and _records(nearest) <= expected_shortest
    assert window.report["completed_through_length"] == 3
    assert _records(window) == expected_window


def test_session_analytic_xor_complete_observed_weights(tmp_path, monkeypatch):
    from multigpubfs.api import BfsSession
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW

    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *a, **k: pytest.fail("unexpected GPU probe"))
    for setting in (_PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW):
        monkeypatch.delenv(setting, raising=False)
    width = 9
    start = [1, -3] + [-3, 1] * (width - 1)

    def masks_of_weight(*weights):
        return [sum(1 << bit for bit in indices)
                for weight in weights for indices in combinations(range(width), weight)]

    def graph_with_masks(masks):
        return GraphDefinition.permutation(
            [[i ^ ((mask >> (i // 2)) & 1) for i in range(len(start))] for mask in masks], start,
        )

    masks = masks_of_weight(4, 8)
    graph = graph_with_masks([*masks, masks[0], 0])
    orbit = graph.xor_orbit()
    assert len(orbit.hamming_layers) == 1 and orbit.domain == 256
    assert orbit.maximum_weight is None
    assert not graph_with_masks(masks[:1] + masks[2:]).xor_orbit().has_analytic_distance
    fast = graph_with_masks(masks_of_weight(1, 2)).xor_orbit()
    assert fast.maximum_weight == 2 and not fast.hamming_layers

    exact = graph.exact_layers(256)
    assert graph.exact_layer_sizes(1) == tuple(map(len, exact)) == (1, 135, 120)
    targets = [[start[1], start[0], *start[2:]], graph.successor(start, 0)]
    expected = _oracle(graph, targets, 2)

    with open_session(gpus=2, output_root=tmp_path, tune="auto") as session:
        traversal = session.traverse(graph, save_all_states=True)
        nearest = session.solve(graph, targets=targets)
        window = session.solve(graph, targets=targets, direction="bidirectional", goal_mode="window",
                               extra_steps=1, max_lineage_bytes=0)

    assert traversal.bfs_completed and nearest.status == window.status == "COMPLETE"
    assert traversal.report["backend"] == nearest.report["backend"] == window.report["backend"] == "analytic_xor"
    assert traversal.layer_sizes == list(map(len, exact))
    for depth, layer in enumerate(exact):
        archived = list(traversal.iter_states(depth))
        assert len(archived) == len(layer) and set(archived) == set(map(tuple, layer))
        for state in layer:
            rank = orbit.encode(state)
            word = orbit.shortest_word(rank)
            actual = start
            for label in word:
                actual = graph.successor(actual, label)
            assert orbit.distance(rank) == len(word) == depth and actual == state
    assert nearest.report["d_min"] == window.report["d_min"] == 1
    assert _records(nearest) == {(1, (0,)): 1}
    assert window.report["completed_through_length"] == 2
    assert _records(window) == expected
    assert (1, (len(masks),)) in expected and (1, (0, len(masks) + 1)) in expected


def test_session_analytic_xor_weight_product(tmp_path, monkeypatch):
    from multigpubfs.api import BfsSession
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW

    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *a, **k: pytest.fail("unexpected GPU probe"))
    for setting in (_PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW):
        monkeypatch.delenv(setting, raising=False)

    def graph_with_factors(width):
        # Noncontiguous axes, an even-only factor and a full-span factor.
        masks = [sum(1 << bit for bit in subset)
                 for parity, weight in ((0, 4), (1, 3))
                 for subset in combinations(range(parity, 2 * width, 2), weight)]
        start = [1, -3] + [-3, 1] * (2 * width - 1)
        moves = [[i ^ ((mask >> (i // 2)) & 1) for i in range(len(start))]
                 for mask in masks]
        return start, moves, GraphDefinition.permutation([*moves, moves[0], list(range(len(start)))], start)

    start, moves, graph = graph_with_factors(5)
    orbit = graph.xor_orbit()
    assert len(orbit.hamming_layers) == 2 and orbit.domain == 512
    incomplete = GraphDefinition.permutation(moves[:6] + moves[7:], start)
    assert not incomplete.xor_orbit().hamming_layers
    exact = graph.exact_layers(512)
    assert graph.exact_layer_sizes(1) == tuple(map(len, exact)) == (1, 15, 75, 181, 180, 60)
    target = graph.successor(graph.successor(start, 0), 5)
    unreachable = start.copy()
    unreachable[0], unreachable[1] = unreachable[1], unreachable[0]
    targets = [target, unreachable]

    with open_session(gpus=2, output_root=tmp_path) as session:
        traversal = session.traverse(graph, save_all_states=True)
        nearest = session.solve(graph, targets=targets)
        window = session.solve(graph, targets=targets, goal_mode="window", extra_steps=1)

    assert traversal.bfs_completed and nearest.status == window.status == "COMPLETE"
    assert traversal.report["backend"] == nearest.report["backend"] == window.report["backend"] == "analytic_xor"
    for depth, layer in enumerate(exact):
        archived = list(traversal.iter_states(depth))
        assert len(archived) == len(layer) and set(archived) == set(map(tuple, layer))
        for state in layer:
            word = orbit.shortest_word(orbit.encode(state))
            reached = start
            for label in word:
                reached = graph.successor(reached, label)
            assert tuple(reached) == tuple(state) and len(word) == depth
    assert nearest.report["d_min"] == window.report["d_min"] == 2
    assert window.report["completed_through_length"] == 3
    assert _records(window) == _oracle(graph, targets, 3)

    _, _, large = graph_with_factors(12)
    assert sum(large.exact_layer_sizes(1)) == 1 << 23


def test_session_analytic_xor_relations_count_distinct_deltas(tmp_path, monkeypatch):
    from multigpubfs.api import BfsSession
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW

    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *a, **k: pytest.fail("unexpected GPU probe"))
    for setting in (_PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW):
        monkeypatch.delenv(setting, raising=False)
    # Seven redundant masks yield only 16 deltas. Two of the redundant
    # directions must be combined to reach the target in two steps.
    masks = [*(1 << bit for bit in range(8)), 3, 12, 48, 192, 15, 51, 240, 0, 12]
    start = [1, 0] + [0, 1] * 7
    moves = [[i ^ ((mask >> (i // 2)) & 1) for i in range(len(start))] for mask in masks]
    graph = GraphDefinition.permutation(moves, start)
    assert not graph.xor_orbit().has_analytic_distance
    exact = graph.exact_layers(256)
    target = graph.successor(graph.successor(start, 9), 11)
    expected = _oracle(graph, [target], 3)

    with open_session(gpus=2, output_root=tmp_path, tune="auto") as session:
        traversal = session.bfs(graph, save_all_states=True)
        nearest = session.solve(graph, targets=[target])
        window = session.solve(graph, targets=[target], goal_mode="window", extra_steps=1)

    assert traversal.bfs_completed and nearest.status == window.status == "COMPLETE"
    assert traversal.report["backend"] == nearest.report["backend"] == window.report["backend"] == "analytic_xor_relations"
    assert traversal.layer_sizes == list(map(len, exact))
    for depth, layer in enumerate(exact):
        assert set(traversal.iter_states(depth)) == set(map(tuple, layer))
    assert nearest.report["d_min"] == window.report["d_min"] == 2
    assert nearest.report["path_count"] == 1 and _records(nearest) <= expected
    assert _records(window) == expected and (0, (16, 11, 15)) in expected


def test_session_analytic_xor_relations_budget_is_per_coupled_block(tmp_path, monkeypatch):
    from multigpubfs.api import BfsSession

    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *a, **k: pytest.fail("unexpected GPU probe"))

    def graph_for_masks(width, masks):
        start = [0, 1] * width
        moves = [[i ^ ((mask >> (i // 2)) & 1) for i in range(len(start))] for mask in masks]
        return GraphDefinition.permutation(moves, start)

    blocks = 70
    width = 3 * blocks
    masks = [*(1 << bit for bit in range(width)), *(7 << bit for bit in range(0, width, 3)), 7]
    graph = graph_for_masks(width, masks)
    assert not graph.xor_orbit().has_analytic_distance
    factor = graph_for_masks(3, (1, 2, 4, 7)).exact_layer_sizes(8)
    histogram = [1]
    for _ in range(blocks):
        previous, histogram = histogram, [0] * (len(histogram) + len(factor) - 1)
        for i, count in enumerate(previous):
            for j, coefficient in enumerate(factor):
                histogram[i + j] += count * coefficient

    far = list(graph.start)
    for bit in range(0, width, 3):
        far = graph.successor(graph.successor(far, bit), bit + 1)
    close = graph.successor(graph.start, width)
    with open_session(gpus=2, output_root=tmp_path, tune="auto") as session:
        traversal = session.traverse(graph)
        nearest = session.solve(graph, targets=[far])
        window = session.solve(graph, targets=[close], goal_mode="window", extra_steps=0)

    assert traversal.bfs_completed and traversal.layer_sizes == histogram
    assert sum(histogram) == 1 << width
    assert nearest.report["d_min"] == 2 * blocks and nearest.report["path_count"] == 1
    assert traversal.report["backend"] == nearest.report["backend"] == window.report["backend"] == "analytic_xor_relations"
    assert window.report["completed_through_length"] == 1
    assert _records(window) == {(0, (width,)): 1, (0, (len(masks) - 1,)): 1}


def test_session_analytic_product_archives_xor_graph_without_bounded_xor_distances(tmp_path, monkeypatch):
    from multigpubfs.api import BfsSession
    from multigpubfs.workload_geometry import XorRelationLayers

    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *a, **k: pytest.fail("unexpected GPU probe"))
    width = 9
    # Seven independent redundant directions require 128 XOR deltas. Only
    # the first eight pairs are coupled, so their 256 states form one factor.
    triples = [*(3 | (1 << bit) for bit in range(2, 8)), 0b1101]
    masks = [*(1 << bit for bit in range(width)), *triples]
    start = [0, 1] * width
    moves = [[i ^ ((mask >> (i // 2)) & 1) for i in range(len(start))] for mask in masks]
    graph = GraphDefinition.permutation(moves, start)
    orbit = graph.xor_orbit()
    assert orbit.domain == 512 and not orbit.has_analytic_distance
    assert XorRelationLayers.compile(orbit, lambda: None) is None
    exact = graph.exact_layers(512)
    assert sum(map(len, exact)) == 512

    with open_session(gpus=2, output_root=tmp_path, tune="auto") as session:
        traversal = session.traverse(graph, preset="maxmemory", save_all_states=True)

    assert traversal.bfs_completed and traversal.report["backend"] == "analytic_independent_permutation"
    assert traversal.archived_through_depth == len(exact) - 1
    assert traversal.layer_sizes == list(map(len, exact))
    for depth, layer in enumerate(exact):
        archived = list(traversal.iter_states(depth))
        assert len(archived) == len(layer) and set(archived) == set(map(tuple, layer))


def _directed_product_fixture():
    start = [0, 1, 2, 3, 4, 5, 7, 7]
    first = [1, 2, 0, 3, 4, 5, 7, 6]
    second = [0, 1, 2, 4, 5, 3, 6, 7]
    graph = GraphDefinition.permutation([list(range(len(start))), second, first, first], start)
    return graph, [[1, 0, 2, 4, 5, 3, 7, 7], [2, 0, 1, 4, 5, 3, 7, 7]]


def test_session_analytic_complete_binary_swaps_keep_exact_layers_and_words(tmp_path, monkeypatch):
    from multigpubfs.api import BfsSession
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW
    from multigpubfs.workload_geometry import IndependentPermutationLayers

    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *a, **k: pytest.fail("unexpected GPU probe"))
    for setting in ("MGBFS_NATIVE_DISTRIBUTED_NEAREST", _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW):
        monkeypatch.delenv(setting, raising=False)

    def complete_swaps(width):
        moves = []
        for left, right in combinations(range(width), 2):
            move = list(range(width))
            move[left], move[right] = right, left
            moves.append(move)
        return moves

    start = [7, -11, 7, -11]
    moves = complete_swaps(len(start))
    assert IndependentPermutationLayers.compile(GraphDefinition.permutation(moves[:-1], start)) is None
    graph = GraphDefinition.permutation([*moves, moves[-1]], start)
    targets = [[7, 7, 7, -11], [-11, 7, -11, 7]]
    exact_layers = graph.exact_layers(6)
    assert graph.exact_layer_sizes(1) == (1, 4, 1)

    with open_session(gpus=2, output_root=tmp_path, tune="auto") as session:
        traversal = session.bfs(graph, save_all_states=True)
        nearest = session.solve(graph, targets=targets)
        window = session.solve(graph, targets=targets, direction="bidirectional", goal_mode="window",
                               extra_steps=1, max_lineage_bytes=0)

    assert traversal.bfs_completed and nearest.status == window.status == "COMPLETE"
    assert all(result.report["backend"] == "analytic_independent_permutation"
               for result in (traversal, nearest, window))
    assert traversal.layer_sizes == list(map(len, exact_layers))
    for depth, layer in enumerate(exact_layers):
        assert sorted(traversal.iter_states(depth)) == sorted(map(tuple, layer))
    assert nearest.report["d_min"] == window.report["d_min"] == 2
    assert nearest.report["path_count"] == 1 and _records(nearest) <= _oracle(graph, targets, 2)
    assert window.report["completed_through_length"] == 3
    words = _records(window)
    assert words == _oracle(graph, targets, 3)
    assert words[1, (0, 6)] == words[1, (1, 0, 6)] == 1

    large = GraphDefinition.permutation(complete_swaps(64), [7, -11] * 32)
    sizes = large.exact_layer_sizes(1)
    assert sum(sizes) == 1_832_624_140_942_590_534
    assert (len(sizes), sizes[1], sizes[-1]) == (33, 1024, 1)


def test_session_analytic_binary_tree_keeps_exact_layers_and_words(tmp_path, monkeypatch):
    from multigpubfs import workload_geometry
    from multigpubfs.api import BfsSession
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW

    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *a, **k: pytest.fail("unexpected GPU probe"))
    for setting in ("MGBFS_NATIVE_DISTRIBUTED_NEAREST", _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW):
        monkeypatch.delenv(setting, raising=False)

    def graph_of(start, edges):
        moves = []
        for left, right in edges:
            move = list(range(len(start)))
            move[left], move[right] = right, left
            moves.append(move)
        return GraphDefinition.permutation(moves, start)

    start = [0, 1, 0, 0, 1, 1, 0]
    edges = [(0, 1), (1, 2), (1, 3), (3, 4), (3, 5), (5, 6), (1, 3)]
    graph = graph_of(start, edges)
    exact_layers = graph.exact_layers(35)
    terminal = exact_layers[-1][0]
    nearby = graph.successor(start, 2)
    targets = [[0] * len(start), nearby]

    compile_layers = workload_geometry.IndependentPermutationLayers.compile
    assert compile_layers(graph_of(start, [*edges, (2, 4)])) is None
    wide_edges = [(0, 1), (1, 2), *((0, p) for p in range(3, 32))]
    large = compile_layers(graph_of([7, -11] * 16, wide_edges))
    assert large.domain == 601_080_390 and large.layer_sizes()[1] == 17

    with open_session(gpus=2, output_root=tmp_path, tune="auto") as session:
        traversal = session.bfs(graph, save_all_states=True)
        monkeypatch.setattr(workload_geometry, "_INDEPENDENT_COEFFICIENT_WORK", 3)
        assert compile_layers(graph) is None
        nearest = session.solve(graph, targets=[terminal])
        window = session.solve(graph, targets=targets, direction="bidirectional", goal_mode="window",
                               extra_steps=1, max_lineage_bytes=0)

    assert traversal.bfs_completed and nearest.status == window.status == "COMPLETE"
    assert all(result.report["backend"] == "analytic_independent_permutation"
               for result in (traversal, nearest, window))
    assert sum(traversal.layer_sizes) == 35
    assert traversal.layer_sizes == list(map(len, exact_layers))
    for depth, layer in enumerate(exact_layers):
        assert sorted(traversal.iter_states(depth)) == sorted(map(tuple, layer))

    distance = len(exact_layers) - 1
    assert distance > 2 and nearest.report["d_min"] == distance
    assert nearest.report["path_count"] == 1
    word = next(nearest.iter_paths())["generator_ids"]
    state = start
    for label in word:
        state = graph.successor(state, label)
    assert len(word) == distance and state == terminal

    assert window.report["d_min"] == 1 and window.report["completed_through_length"] == 2
    words = _records(window)
    assert words == _oracle(graph, targets, 2)
    assert all(graph.successor(start, label) != start for label in range(graph.generator_count))
    assert words[1, (6,)] == words[1, (6, 0)] == 1


def test_session_analytic_binary_bipartite_swaps_keep_exact_layers_and_words(tmp_path, monkeypatch):
    from math import comb
    from multigpubfs import workload_geometry
    from multigpubfs.api import BfsSession
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW
    from multigpubfs.workload_geometry import IndependentPermutationLayers

    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *a, **k: pytest.fail("unexpected GPU probe"))
    for setting in ("MGBFS_NATIVE_DISTRIBUTED_NEAREST", _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW):
        monkeypatch.delenv(setting, raising=False)

    def cross_swaps(width, split):
        for left, right in product(range(split), range(split, width)):
            move = list(range(width))
            move[left], move[right] = right, left
            yield move

    token, gap = 17, -5
    start = [gap, token, gap, token, gap, token]
    moves = list(cross_swaps(len(start), 3))
    graph = GraphDefinition.permutation([moves[0], list(range(len(start))), *moves], start)
    assert IndependentPermutationLayers.compile(GraphDefinition.permutation(moves[1:], start)) is None
    exact_layers = graph.exact_layers(20)
    paths = IndependentPermutationLayers.compile_paths(graph)
    for depth, layer in enumerate(exact_layers):
        for target in layer:
            distance, index, state, labels = paths.nearest([(3, tuple(target))], lambda: None)
            word = tuple(labels)
            end = start
            for label in word:
                end = graph.successor(end, label)
            assert index == 3 and distance == depth == len(word) and tuple(end) == state == tuple(target)

    wide = GraphDefinition.permutation(list(cross_swaps(40, 20)), [token] * 20 + [gap] * 20)
    wide_plan = IndependentPermutationLayers.compile(wide)
    assert wide_plan.domain == comb(40, 20)
    assert wide_plan.layer_sizes() == tuple(comb(20, depth) ** 2 for depth in range(21))
    with monkeypatch.context() as limits:
        limits.setattr(workload_geometry, "_INDEPENDENT_COEFFICIENT_WORK", 10)
        assert IndependentPermutationLayers.compile(wide) is None
        assert IndependentPermutationLayers.compile_paths(wide) is not None

    nearby = graph.successor(start, 0)
    same_side = [token, gap, *start[2:]]
    targets = [[gap] * len(start), nearby, nearby, same_side]
    with open_session(gpus=2, output_root=tmp_path, tune="auto") as session:
        traversal = session.traverse(graph, save_all_states=True)
        nearest = session.solve(graph, targets=[same_side], direction="bidirectional")
        window = session.solve(graph, targets=targets, direction="bidirectional", goal_mode="window",
                               extra_steps=1, max_lineage_bytes=0)

    assert traversal.bfs_completed and nearest.status == window.status == "COMPLETE"
    assert all(result.report["backend"] == "analytic_independent_permutation"
               for result in (traversal, nearest, window))
    assert traversal.layer_sizes == list(map(len, exact_layers))
    for depth, layer in enumerate(exact_layers):
        assert sorted(traversal.iter_states(depth)) == sorted(map(tuple, layer))
    assert nearest.report["d_min"] == 2 and nearest.report["path_count"] == 1
    assert _records(nearest) <= _oracle(graph, [same_side], 2)
    words = _records(window)
    assert window.report["d_min"] == 1 and window.report["completed_through_length"] == 2
    assert words == _oracle(graph, targets, 2)
    assert words[1, (0,)] == words[1, (2,)] == words[1, (1, 0)] == words[1, (3, 0)] == 1


@pytest.mark.parametrize("direction", ["forward", "bidirectional"])
def test_session_analytic_product_nearest_preserves_directed_labels(tmp_path, monkeypatch, direction):
    from multigpubfs.api import BfsSession
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST

    monkeypatch.setattr(BfsSession, "_native_nearest", lambda *a, **k: pytest.fail("unexpected GPU probe"))
    monkeypatch.delenv(_PATH_COMPACT, raising=False)
    monkeypatch.delenv(_PATH_SEGMENTED_NEAREST, raising=False)
    graph, targets = _directed_product_fixture()

    with open_session(gpus=2, output_root=tmp_path, tune="auto") as session:
        result = session.solve(graph, targets=targets, direction=direction)

    assert result.status == "COMPLETE"
    assert result.report["backend"] == "analytic_independent_permutation"
    assert result.report["lineage_storage"] == "none"
    assert result.report["d_min"] == result.report["completed_through_length"] == 3
    assert _records(result) == {(1, (2, 2, 1)): 1}
    assert _records(result) <= _oracle(graph, targets, 3)
    assert not _oracle(graph, targets, 2)


@pytest.mark.parametrize("backend,direction", [
    ("analytic_independent_permutation", "forward"),
    ("analytic_prime_translation", "bidirectional"),
])
def test_session_analytic_product_window_matches_labeled_oracle(tmp_path, monkeypatch, backend, direction):
    from multigpubfs.api import BfsSession
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_WINDOW

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected GPU probe")

    monkeypatch.setattr(BfsSession, "_native_runtime", unexpected)
    monkeypatch.delenv(_PATH_COMPACT, raising=False)
    monkeypatch.delenv(_PATH_SEGMENTED_WINDOW, raising=False)
    if backend == "analytic_independent_permutation":
        graph, (unreachable, farthest) = _directed_product_fixture()
        # A nonidentity permutation of a constant block is also a loop label.
        equal_swap = [0, 1, 2, 3, 4, 5, 7, 6]
        graph = GraphDefinition.permutation([*graph.action["generators"], equal_swap], graph.start)
    else:
        start = list(range(6))
        coupled = [1, 2, 0, 4, 5, 3]
        directed = [1, 2, 0, 3, 4, 5]
        graph = GraphDefinition.permutation([coupled, directed, directed], start)
        unreachable = [1, 0, 2, 3, 4, 5]
        farthest = start
        for label in (0, 0, 1, 1):
            farthest = graph.successor(farthest, label)
    immediate = graph.successor(graph.start, 1)
    targets = [unreachable, farthest, graph.start, immediate, farthest]
    window = {"direction": direction, "goal_mode": "window", "extra_steps": 4, "max_lineage_bytes": 0}

    with open_session(gpus=2, output_root=tmp_path, tune="auto") as session:
        result = session.solve(graph, targets=targets, **window)
        stopped = session.solve(graph, targets=targets, max_paths=2, **window)

    expected = _oracle(graph, targets, 4)
    assert result.status == "COMPLETE" and result.report["backend"] == backend
    assert result.report["lineage_storage"] == "none"
    assert result.report["d_min"] == 0 and result.report["completed_through_length"] == 4
    assert _records(result) == expected
    if backend == "analytic_prime_translation":
        assert [row["length"] for row in result.report["counts"]] == [0, 1, 3, 4]
    assert stopped.status == "INCOMPLETE" and stopped.report["stop_reason"] == "PATH_LIMIT"
    assert stopped.report["completed_through_length"] == 0 and stopped.report["path_count"] == 2
    assert _records(stopped) <= expected


@pytest.mark.parametrize("shape", ["path", "star", "complete"])
def test_session_composes_formula_with_directed_factor(tmp_path, monkeypatch, shape):
    from multigpubfs import workload_geometry
    from multigpubfs.api import BfsSession
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected GPU probe")

    monkeypatch.setattr(BfsSession, "_native_nearest", unexpected)
    monkeypatch.setattr(BfsSession, "_native_runtime", unexpected)
    for setting in (_PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW):
        monkeypatch.delenv(setting, raising=False)
    # The directed cycle fits the budget, the transposition component
    # requires a formula. The product is small enough for an independent BFS.
    monkeypatch.setattr(workload_geometry, "_INDEPENDENT_LOCAL_STATES", 8)
    start = ([0, 1, 0, 2, 3] if shape == "path" else list(range(5))) + [5, 6, 7]
    moves = []
    for right in range(1, 5):
        lefts = range(right) if shape == "complete" else (right - 1 if shape == "path" else 0,)
        for left in lefts:
            move = list(range(len(start)))
            move[left], move[right] = move[right], move[left]
            moves.append(move)
    directed = [0, 1, 2, 3, 4, 6, 7, 5]
    cycle_label, alias_label = len(moves), len(moves) + 1
    graph = GraphDefinition.permutation([*moves, directed, moves[0]], start)
    target = graph.successor(graph.successor(start, 0), cycle_label)
    targets = [[*target[:-1], 9], target]
    exact_layers = graph.exact_layers(360)
    exact_words = _oracle(graph, targets, 4)

    with open_session(gpus=2, output_root=tmp_path, tune="auto") as session:
        traversal = session.bfs(graph, save_all_states=True)
        nearest = session.solve(graph, targets=targets, direction="bidirectional")
        window = session.solve(graph, targets=targets, goal_mode="window", extra_steps=2)

    assert traversal.bfs_completed and nearest.status == window.status == "COMPLETE"
    assert traversal.report["backend"] == nearest.report["backend"] == window.report["backend"] == (
        "analytic_independent_permutation"
    )
    assert traversal.layer_sizes == list(map(len, exact_layers))
    for depth, layer in enumerate(exact_layers):
        assert set(traversal.iter_states(depth)) == set(map(tuple, layer))
    assert nearest.report["d_min"] == window.report["d_min"] == 2
    assert _records(nearest) and _records(nearest) <= exact_words
    assert all(len(word) == 2 for _, word in _records(nearest))
    assert window.report["completed_through_length"] == 4
    assert (1, (0, cycle_label)) in exact_words and (1, (alias_label, cycle_label)) in exact_words
    assert _records(window) == exact_words


def test_session_composes_transpositions_with_coupled_directed_rotations(tmp_path, monkeypatch):
    from multigpubfs import workload_geometry
    from multigpubfs.api import BfsSession
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected GPU probe")

    monkeypatch.setattr(BfsSession, "_native_nearest", unexpected)
    monkeypatch.setattr(BfsSession, "_native_runtime", unexpected)
    for setting in (_PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW):
        monkeypatch.delenv(setting, raising=False)

    start = [0, 1, 2] + [3, 4, 5] * 2 + [6, 7, 8] + [9, 9]
    identity = list(range(len(start)))

    def move(left=0, right=0, swap_constants=False):
        return (identity[:3] + [3 + (offset + left) % 6 for offset in range(6)]
                + [9 + (offset + right) % 3 for offset in range(3)]
                + (identity[12:][::-1] if swap_constants else identity[12:]))

    swaps = []
    for left, right in ((0, 1), (0, 2), (1, 2)):
        swap = identity.copy()
        swap[left], swap[right] = swap[right], swap[left]
        swaps.append(swap)
    # Labels 3 and 5 agree on the orbit but differ as permutations. Labels 6
    # and 7 are loops because of the rotation period and constant symbols.
    moves = [*swaps, move(1, 1), move(1), move(4, 1, True), move(3), move(swap_constants=True)]
    graph = GraphDefinition.permutation(moves, start)
    monkeypatch.setattr(workload_geometry, "_INDEPENDENT_LOCAL_STATES", 8)
    compile_layers = workload_geometry.IndependentPermutationLayers.compile
    plan = compile_layers(graph)
    assert plan.domain == 54
    assert tuple(factor.positions for factor in plan.components) == ((0, 1, 2), tuple(range(3, 12)))
    assert plan.moves_by_label[6:] == (None, None)

    loop_free = compile_layers(GraphDefinition.permutation(moves[:-2], start))
    _, period = loop_free.window_reverse_distances(1, loop_free.components[1].seed, lambda: None)
    assert period == 3
    # Joining both active factors leaves a single unsupported block.
    bridged = GraphDefinition.permutation([*moves, swaps[0][:3] + move(1, 1)[3:]], start)
    assert compile_layers(bridged) is None

    target = start
    for label in (0, 3, 3):
        target = graph.successor(target, label)
    targets = [[*target[:-1], 10], target]
    exact_layers = graph.exact_layers(54)
    expected = _oracle(graph, targets, 4)
    with open_session(gpus=2, output_root=tmp_path, tune="auto") as session:
        traversal = session.traverse(graph, save_all_states=True)
        nearest = session.solve(graph, targets=targets, direction="bidirectional")
        window = session.solve(graph, targets=targets, goal_mode="window", extra_steps=1, max_lineage_bytes=0)

    assert traversal.bfs_completed and nearest.status == window.status == "COMPLETE"
    assert {traversal.report["backend"], nearest.report["backend"], window.report["backend"]} == {
        "analytic_independent_permutation"
    }
    assert traversal.layer_sizes == list(map(len, exact_layers))
    for depth, layer in enumerate(exact_layers):
        assert Counter(traversal.iter_states(depth)) == Counter(map(tuple, layer))
    assert nearest.report["d_min"] == window.report["d_min"] == 3
    assert nearest.report["path_count"] == 1 and _records(nearest) <= expected
    assert window.report["completed_through_length"] == 4 and _records(window) == expected
    assert (1, (0, 3, 5)) in expected
    assert (1, (0, 3, 6, 5)) in expected
    assert (1, (7, 0, 3, 5)) in expected


def test_independent_certificate_counts_a_factor_beyond_the_real_enumeration_budget(monkeypatch):
    from multigpubfs import workload_geometry

    width = 13
    start = list(range(width))
    moves = []
    for right in range(1, 10):
        move = start.copy()
        move[right - 1], move[right] = move[right], move[right - 1]
        moves.append(move)
    moves.append([*range(10), 11, 12, 10])
    graph = GraphDefinition.permutation(moves, start)
    enumerate_factor = workload_geometry._local_permutation_layers

    def enumerate_small_factor(seed, *args):
        assert len(seed) == 3
        return enumerate_factor(seed, *args)

    monkeypatch.setattr(workload_geometry, "_local_permutation_layers", enumerate_small_factor)
    plan = workload_geometry.IndependentPermutationLayers.compile(graph)

    assert plan.domain == 10_886_400
    assert plan.layer_sizes()[:2] == (1, 10)
    assert len(plan.layer_sizes()) == 48 and plan.layer_sizes()[-1] == 1
    assert list(plan.iter_layer_states(47)) == [(*range(9, -1, -1), 12, 10, 11)]


@pytest.mark.parametrize("disconnected", [False, True])
def test_binary_transposition_transport_matches_exact_layers_and_public_word(tmp_path, monkeypatch, disconnected):
    from multigpubfs import api
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST
    from multigpubfs.workload_geometry import IndependentPermutationLayers

    monkeypatch.setattr(api.BfsSession, "_native_nearest", lambda *a, **k: pytest.fail("unexpected GPU probe"))
    for name in (_PATH_COMPACT, _PATH_SEGMENTED_NEAREST, "MGBFS_NATIVE_DISTRIBUTED_NEAREST"):
        monkeypatch.delenv(name, raising=False)
    token, gap = 91, -15
    start = [token, token, gap, gap, gap, gap]
    if disconnected:
        start += [token, gap]
    identity = list(range(len(start)))

    def swap(left, right):
        move = identity.copy()
        move[left], move[right] = move[right], move[left]
        return move

    moves = [swap(i, (i + 1) % 6) for i in range(6)]
    # Put a duplicate label first and retain an explicit identity. A nearest
    # witness may use either alias, which the independent word oracle checks.
    moves = [moves[5], identity, *moves]
    if disconnected:
        moves.append(swap(6, 7))
    graph = GraphDefinition.permutation(moves, start)
    plan = IndependentPermutationLayers.compile_paths(graph, nearest_targets=4)
    assert plan.backend == "analytic_binary_transposition_transport"
    exact_layers = graph.exact_layers(30)
    assert sum(map(len, exact_layers)) == (30 if disconnected else 15)
    for distance, layer in enumerate(exact_layers):
        for state in layer:
            measured, index, target, labels = plan.nearest([(9, tuple(state))], lambda: None)
            current = start
            word = tuple(labels)
            for label in word:
                current = graph.successor(current, label)
            assert measured == len(word) == distance and index == 9 and tuple(current) == target

    first = [gap, gap, token, gap, gap, token] + start[6:]
    if disconnected:
        tie = [gap, token, gap, gap, gap, token, gap, token]
        # Preserve the global number of tokens while violating both local balances.
        unreachable = [gap, token, gap, gap, gap, gap, token, token]
    else:
        tie = [token, gap, gap, token, gap, gap]
        unreachable = [gap] * len(start)
        assert IndependentPermutationLayers.compile(graph) is None
        assert IndependentPermutationLayers.compile_paths(graph) is None
        # Nearest streams targets. A large count alone allocates no matching
        # tables; it cannot invalidate an otherwise usable certificate.
        assert IndependentPermutationLayers.compile_paths(graph, nearest_targets=10**9) == plan

        fixed = list(range(6, 256))
        wide = GraphDefinition.permutation([move + fixed for move in moves], start + fixed)
        small_quote = IndependentPermutationLayers.compile_paths(wide, nearest_targets=4)
        assert small_quote.backend == plan.backend
        assert IndependentPermutationLayers.compile_paths(wide, nearest_targets=100_000) == small_quote
        # The winning witness actually needs predecessor and matching rows.
        from multigpubfs.structural_storage import ProofStorage
        required = start.count(token) * (len(start)+start.count(token)) * ProofStorage.pointer
        with monkeypatch.context() as low:
            low.setattr("multigpubfs.structural_storage.inventory", lambda: {"available_bytes": required-1})
            assert IndependentPermutationLayers.compile_paths(wide, nearest_targets=4) is None

    targets = [unreachable, first, first, tie]
    expected = {record for record in _oracle(graph, targets, 2) if len(record[1]) == 2}
    assert {index for index, _ in expected} == {1, 2}
    with open_session(gpus=2, output_root=tmp_path, tune="auto") as session:
        result = session.solve(graph, targets=iter(targets), direction="bidirectional")
        missed = session.solve(graph, targets=[unreachable])
    assert result.status == "COMPLETE" and result.report["backend"] == plan.backend
    assert result.report["d_min"] == result.report["completed_through_length"] == 2
    assert result.report["targets"] == [unreachable, first, tie]
    assert len(_records(result)) == 1 and set(_records(result)) <= {record for record in expected if record[0] == 1}
    assert missed.status == "UNREACHABLE" and not list(missed.iter_paths())


@pytest.mark.parametrize("direction,disconnected", [("forward", False), ("bidirectional", True)])
def test_binary_transposition_window_preserves_labels_and_coverage(tmp_path, monkeypatch, direction, disconnected):
    from multigpubfs.api import BfsSession
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_WINDOW
    from multigpubfs.workload_geometry import IndependentPermutationLayers

    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *a, **k: pytest.fail("unexpected GPU probe"))
    monkeypatch.delenv(_PATH_COMPACT, raising=False)
    monkeypatch.delenv(_PATH_SEGMENTED_WINDOW, raising=False)
    token, gap = 91, -15
    extra_component = [token, gap] if disconnected else []
    start = [token, token, gap, gap, gap, gap] + extra_component
    identity = list(range(len(start)))

    def swap(left, right):
        move = identity.copy()
        move[left], move[right] = move[right], move[left]
        return move

    ring = [swap(i, (i + 1) % 6) for i in range(6)]
    moves = [ring[-1], identity, *ring]
    first = [gap, token, gap, gap, gap, token] + extra_component
    if disconnected:
        moves.append(swap(6, 7))
        later = first[:6] + [gap, token]
        unreachable = [gap, token, gap, gap, gap, gap, token, token]
    else:
        later = [gap, gap, token, gap, gap, token]
        unreachable = [gap] * len(start)
    graph = GraphDefinition.permutation(moves, start)
    if not disconnected:
        # At most one reverse table per distinct projected row.
        broad = IndependentPermutationLayers.compile_paths(graph, window_targets=10**6)
        assert broad.components[0].table_limit == broad.components[0].domain
        longer_ring = [list(range(14)) for _ in range(14)]
        for i, move in enumerate(longer_ring):
            neighbor = (i + 1) % len(move)
            move[i], move[neighbor] = move[neighbor], move[i]
        many_local_states = GraphDefinition.permutation(longer_ring, [token] * 7 + [gap] * 7)
        assert IndependentPermutationLayers.compile_paths(many_local_states, nearest_targets=1) is not None
        plan = IndependentPermutationLayers.compile_paths(many_local_states, window_targets=4)
        assert plan.components[0].table_limit == 5  # The seed and four possible targets.
        from multigpubfs.structural_storage import ProofStorage
        # Even the seed's table alone cannot hold all coordinate references.
        required = plan.components[0].domain * many_local_states.state_elements * ProofStorage.pointer
        with monkeypatch.context() as low:
            low.setattr("multigpubfs.structural_storage.inventory", lambda: {"available_bytes": required-1})
            assert IndependentPermutationLayers.compile_paths(many_local_states, window_targets=4) is None
        directed_action = [1, 2, 0, *identity[3:]]
        directed = GraphDefinition.permutation([*moves, directed_action], start)
        assert IndependentPermutationLayers.compile_paths(directed, window_targets=4) is None

    targets = [unreachable, first, first, later]
    expected = _oracle(graph, targets, 3)
    first_layer = Counter({record: count for record, count in expected.items() if len(record[1]) == 1})
    assert first_layer == {(1, (0,)): 1, (1, (7,)): 1}
    assert expected[1, (1, 0)] == expected[1, (2, 0)] == 1  # Identity and equal-symbol loops.
    assert any(index == 2 and len(word) == 2 for index, word in expected)
    window = {"direction": direction, "goal_mode": "window", "extra_steps": 2, "max_lineage_bytes": 0}

    with open_session(gpus=2, output_root=tmp_path, tune="auto") as session:
        full = session.solve(graph, targets=iter(targets), **window)
        partial = session.solve(graph, targets=iter(targets), preset="maxmemory", max_paths=3, **window)

    assert full.status == "COMPLETE" and full.report["backend"] == "analytic_binary_transposition_window"
    assert full.report["lineage_storage"] == "none"
    assert full.report["d_min"] == 1 and full.report["completed_through_length"] == 3
    assert _records(full) == expected
    assert partial.status == "INCOMPLETE" and partial.report["stop_reason"] == "PATH_LIMIT"
    assert partial.report["backend"] == full.report["backend"]
    assert partial.report["completed_through_length"] == 1 and partial.report["path_count"] == 3
    partial_records = _records(partial)
    assert first_layer <= partial_records <= expected
    assert sum(partial_records.values()) == 3
    assert all(len(word) == 2 for _, word in partial_records - first_layer)


@pytest.mark.parametrize("goal_mode", ["nearest", "window"])
def test_session_analytic_product_preflight_obeys_request_deadline(tmp_path, monkeypatch, goal_mode):
    from multigpubfs import api, workload_geometry
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW

    monkeypatch.setattr(api.BfsSession, "_native_nearest", lambda *a, **k: pytest.fail("unexpected GPU probe"))
    monkeypatch.delenv(_PATH_COMPACT, raising=False)
    monkeypatch.delenv(_PATH_SEGMENTED_NEAREST, raising=False)
    monkeypatch.delenv(_PATH_SEGMENTED_WINDOW, raising=False)
    now = 10.0
    monkeypatch.setattr(api.time, "perf_counter", lambda: now)
    monkeypatch.setattr(path_search, "perf_counter", lambda: now)
    project = workload_geometry._independent_permutation_components

    def advance_clock(*args):
        nonlocal now
        projection = project(*args)
        now += 2.0
        return projection

    monkeypatch.setattr(workload_geometry, "_independent_permutation_components", advance_clock)
    graph, targets = _directed_product_fixture()
    with open_session(gpus=2, output_root=tmp_path, tune="auto") as session:
        stopped = session.solve(graph, targets=targets, goal_mode=goal_mode, max_seconds=1.0)
        unlimited = session.solve(graph, targets=targets, goal_mode=goal_mode, max_seconds=0)

    assert stopped.status == "INCOMPLETE" and stopped.report["stop_reason"] == "TIME_LIMIT"
    assert stopped.report["max_seconds"] == 1.0
    assert stopped.report["completed_through_length"] is None
    assert not list(stopped.iter_paths())
    assert unlimited.status == "COMPLETE" and unlimited.report["max_seconds"] == 0
    expected = {(1, (2, 2, 1)): 1} if goal_mode == "nearest" else _oracle(graph, targets, 3)
    assert _records(unlimited) == expected


def test_session_analytic_prime_translation_ranks_coupled_directed_cycles(tmp_path, monkeypatch):
    from multigpubfs.api import BfsSession
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST
    from multigpubfs.workload_geometry import IndependentPermutationLayers, PrimeTranslationLayers

    monkeypatch.setattr(BfsSession, "_native_nearest", lambda *a, **k: pytest.fail("unexpected GPU probe"))
    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *a, **k: pytest.fail("unexpected GPU probe"))
    monkeypatch.delenv(_PATH_COMPACT, raising=False)
    monkeypatch.delenv(_PATH_SEGMENTED_NEAREST, raising=False)

    prime = 5
    start = [value for block in range(3) for value in ([10 + block] + [-block] * (prime - 1))]

    def move(a, b, c):
        return [block * prime + (position + shift) % prime
                for block, shift in enumerate((a, b, c)) for position in range(prime)]

    positive, negative, directed = move(1, 1, 0), move(-1, -1, 0), move(1, 0, 1)
    moves = [move(0, 0, 0), positive, negative, directed, directed]
    graph = GraphDefinition.permutation(moves, start)
    assert IndependentPermutationLayers.compile(graph) is None
    plan = PrimeTranslationLayers.compile(graph)
    assert plan.domain == prime ** 2
    exact_layers = graph.exact_layers(128)
    assert plan.layer_sizes() == tuple(map(len, exact_layers))
    for depth, layer in enumerate(exact_layers):
        assert set(plan.iter_layer_states(depth)) == set(map(tuple, layer))
    for rank in range(plan.domain):
        assert plan.encode(plan.decode(rank)) == rank
    assert PrimeTranslationLayers.compile(GraphDefinition.permutation(moves + [move(2, 1, 1)], start)) is None

    word = (2,) + (3,) * (prime - 1)
    target = start
    for label in word:
        target = graph.successor(target, label)
    unreachable = start[1:prime] + start[:1] + start[prime:]
    with open_session(gpus=2, output_root=tmp_path, tune="auto") as session:
        traversal = session.traverse(graph, save_all_states=True)
        result = session.solve(graph, targets=[unreachable, target], direction="bidirectional")

    assert traversal.bfs_completed and traversal.report["backend"] == "analytic_prime_translation"
    assert traversal.report["rank_domain"] == prime ** 2
    assert traversal.layer_sizes == list(map(len, exact_layers))
    for depth, layer in enumerate(exact_layers):
        assert set(traversal.iter_states(depth)) == set(map(tuple, layer))
    assert result.status == "COMPLETE" and result.report["backend"] == "analytic_prime_translation"
    assert result.report["d_min"] == result.report["completed_through_length"] == len(word)
    assert _records(result) == {(1, word): 1}


def test_session_analytic_cyclic_translation_matches_composite_period_oracle(tmp_path, monkeypatch):
    from multigpubfs.api import BfsSession
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW
    from multigpubfs.workload_geometry import CyclicTranslationLayers, PrimeTranslationLayers

    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *a, **k: pytest.fail("unexpected GPU probe"))
    for setting in (_PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW):
        monkeypatch.delenv(setting, raising=False)

    start = ([0, 1, 1, 1, 1, 1] * 2 + [2, 3, 3, 3, 3, 3] + [4, 5, 5, 5, 5, 5])

    def move(a, b, c):
        return [offset + (position + shift) % width
                for offset, width, shift in ((0, 12, a), (12, 6, b), (18, 6, c))
                for position in range(width)]

    # The (2, 3, 0) direction has full order six but no unit coordinate
    # modulo six. Its third multiple is a separate original label.
    moves = [move(6, 3, 0), move(2, 3, 0), move(1, 1, 1), move(1, 1, 1)]
    graph = GraphDefinition.permutation(moves, start)
    assert PrimeTranslationLayers.compile(graph) is None
    plan = CyclicTranslationLayers.compile(graph)
    assert plan.modulus == 6 and plan.domain == 36
    for rank in range(plan.domain):
        assert plan.encode(plan.decode(rank)) == rank
    coupled = GraphDefinition.permutation([*moves, move(3, 4, 1)], start)
    assert CyclicTranslationLayers.compile(coupled) is None

    target = graph.successor(graph.successor(start, 0), 2)
    unreachable = start[1:12] + start[:1] + start[12:]
    targets = [unreachable, target]
    exact_layers = graph.exact_layers(36)
    with open_session(gpus=2, output_root=tmp_path, tune="auto") as session:
        traversal = session.traverse(graph, save_all_states=True)
        nearest = session.solve(graph, targets=targets)
        window = session.solve(graph, targets=targets, goal_mode="window", direction="bidirectional",
                               extra_steps=1, max_lineage_bytes=0)

    assert traversal.bfs_completed and traversal.report["backend"] == "analytic_cyclic_translation"
    assert traversal.layer_sizes == list(map(len, exact_layers))
    for depth, layer in enumerate(exact_layers):
        assert set(traversal.iter_states(depth)) == set(map(tuple, layer))
    assert nearest.status == window.status == "COMPLETE"
    assert nearest.report["backend"] == window.report["backend"] == "analytic_cyclic_translation"
    assert nearest.report["d_min"] == window.report["d_min"] == 2
    assert _records(nearest) == {(1, (0, 2)): 1}
    assert _records(window) == _oracle(graph, targets, 3)
    assert window.report["counts"] == [{"length": 2, "count": 4}]
    assert window.report["completed_through_length"] == 3


def test_session_analytic_cyclic_translation_lifts_unequal_periods(tmp_path, monkeypatch):
    from multigpubfs.api import BfsSession
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW
    from multigpubfs.workload_geometry import CyclicTranslationLayers

    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *a, **k: pytest.fail("unexpected GPU probe"))
    for setting in (_PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW):
        monkeypatch.delenv(setting, raising=False)
    start = [-4, 8, -4, 8, -5, 15, 12, 31, 30, 44, -6, 3]

    def move(shifts):
        return [offset + (position + shift) % width
                for (offset, width), shift in zip(((0, 4), (4, 2), (6, 3), (9, 3)), shifts)
                for position in range(width)]

    # Two directions each have order six. Their second and third multiples
    # may mix zero phases with nonzero phases, and labels 1 and 4 agree only
    # on this orbit because the first physical cycle has effective period two.
    shifts = [(1, 0, 1, 1), (1, 1, 1, 2), (2, 0, 2, 2), (3, 1, 0, 0), (3, 1, 1, 2), (2, 0, 0, 0)]
    moves = [move(steps) for steps in shifts]
    graph = GraphDefinition.permutation(moves, start)
    plan = CyclicTranslationLayers.compile(graph)
    assert plan.modulus == 6 and plan.domain == 36
    assert [len(rotations) for _, rotations in plan.cycles] == [2, 2, 3, 3]
    assert all(plan.encode(plan.decode(rank)) == rank for rank in range(plan.domain))
    coupled = GraphDefinition.permutation([*moves, move((2, 1, 2, 0))], start)
    assert CyclicTranslationLayers.compile(coupled) is None
    exact = graph.exact_layers(36)
    target = graph.successor(graph.successor(start, 2), 1)
    expected = _oracle(graph, [target], 3)

    with open_session(gpus=2, output_root=tmp_path, tune="auto") as session:
        traversal = session.traverse(graph, save_all_states=True)
        nearest = session.solve(graph, targets=[target])
        window = session.solve(graph, targets=[target], goal_mode="window", direction="bidirectional", extra_steps=1)

    assert traversal.bfs_completed and nearest.status == window.status == "COMPLETE"
    assert traversal.report["backend"] == nearest.report["backend"] == window.report["backend"] == "analytic_cyclic_translation"
    assert traversal.layer_sizes == list(map(len, exact))
    for depth, layer in enumerate(exact):
        assert set(traversal.iter_states(depth)) == set(map(tuple, layer))
    assert nearest.report["d_min"] == window.report["d_min"] == 2
    assert nearest.report["path_count"] == 1 and _records(nearest) <= expected
    assert _records(window) == expected and (0, (5, 2, 4)) in expected


def test_session_analytic_cyclic_translation_recovers_order_from_partial_steps(tmp_path, monkeypatch):
    from multigpubfs.api import BfsSession
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW
    from multigpubfs.workload_geometry import CyclicTranslationLayers

    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *a, **k: pytest.fail("unexpected GPU probe"))
    for setting in (_PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW):
        monkeypatch.delenv(setting, raising=False)
    start = [-4, 2, 1, 7, -3, 8] + [11, 3, 5, 7, -1, 9] * 2

    def move(left, right):
        return ([(position + left) % 6 for position in range(6)]
                + [6 + (position + right) % 12 for position in range(12)])

    # The active steps 2 and 3 generate all six phases together. No
    # original label has order six on the first physical block or twelve
    # on the second. Label 2 aliases label 0 on the reachable states.
    moves = [move(2, 2), move(3, 3), move(2, 8), move(0, 6)]
    graph = GraphDefinition.permutation(moves, start)
    plan = CyclicTranslationLayers.compile(graph)
    assert plan.modulus == plan.domain == 6
    assert all(plan.encode(plan.decode(rank)) == rank for rank in range(plan.domain))
    coupled = GraphDefinition.permutation([*moves, move(2, 0)], start)
    assert CyclicTranslationLayers.compile(coupled) is None
    exact = graph.exact_layers(6)
    target = graph.successor(graph.successor(start, 0), 1)
    unreachable = start[1:6] + start[:1] + start[6:]
    targets = [unreachable, target]
    expected = _oracle(graph, targets, 3)

    with open_session(gpus=2, output_root=tmp_path, tune="auto") as session:
        traversal = session.traverse(graph, save_all_states=True)
        nearest = session.solve(graph, targets=targets)
        window = session.solve(graph, targets=targets, direction="bidirectional", goal_mode="window", extra_steps=1)

    assert traversal.bfs_completed and nearest.status == window.status == "COMPLETE"
    assert traversal.report["backend"] == nearest.report["backend"] == window.report["backend"] == "analytic_cyclic_translation"
    assert traversal.layer_sizes == list(map(len, exact))
    for depth, layer in enumerate(exact):
        assert set(traversal.iter_states(depth)) == set(map(tuple, layer))
    assert nearest.report["d_min"] == window.report["d_min"] == 2
    assert nearest.report["path_count"] == 1 and _records(nearest) <= expected
    assert _records(window) == expected and (1, (3, 2, 1)) in expected


def test_session_analytic_cyclic_translation_factors_disjoint_supports(tmp_path, monkeypatch):
    from multigpubfs.api import BfsSession
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW
    from multigpubfs.workload_geometry import CyclicTranslationLayers, IndependentPermutationLayers

    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *a, **k: pytest.fail("unexpected GPU probe"))
    for setting in (_PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW):
        monkeypatch.delenv(setting, raising=False)

    start = list(range(16))

    def move(*shifts):
        return [offset + (position + shift) % width
                for (offset, width), shift in zip(((0, 3), (3, 3), (6, 5), (11, 5)), shifts)
                for position in range(width)]

    left, right = move(1, 1, 0, 0), move(0, 0, 1, 1)
    generators = [move(0, 0, 0, 0), left, left, right]
    graph = GraphDefinition.permutation(generators, start)
    assert IndependentPermutationLayers.compile(graph) is None
    plan = CyclicTranslationLayers.compile(graph)
    assert plan.modulus == plan.domain == 15
    assert tuple(len(factor.distances) for factor in plan.factors) == (3, 5)
    assert all(plan.encode(plan.decode(rank)) == rank for rank in range(plan.domain))

    # A move touching both groups invalidates the independence proof. The
    # merged group also fails the cyclic direction certificate in this case.
    coupled = GraphDefinition.permutation([*generators, move(1, 0, 1, 0)], start)
    assert CyclicTranslationLayers.compile(coupled) is None

    target = graph.successor(graph.successor(start, 1), 3)
    unreachable = start[1:3] + start[:1] + start[3:]
    targets = [unreachable, target]
    exact = graph.exact_layers(15)
    expected = _oracle(graph, targets, 3)
    with open_session(gpus=2, output_root=tmp_path, tune="auto") as session:
        traversal = session.traverse(graph, save_all_states=True)
        nearest = session.solve(graph, targets=targets)
        window = session.solve(graph, targets=targets, direction="bidirectional", goal_mode="window", extra_steps=1)

    assert traversal.bfs_completed and nearest.status == window.status == "COMPLETE"
    assert traversal.report["backend"] == nearest.report["backend"] == window.report["backend"] == "analytic_cyclic_translation"
    assert traversal.layer_sizes == list(map(len, exact)) == [1, 2, 3, 3, 3, 2, 1]
    for depth, layer in enumerate(exact):
        assert set(traversal.iter_states(depth)) == set(map(tuple, layer))
    assert nearest.report["d_min"] == window.report["d_min"] == 2
    assert nearest.report["path_count"] == 1 and _records(nearest) <= expected
    assert _records(window) == expected and (1, (2, 0, 3)) in expected
    assert window.report["completed_through_length"] == 3


def test_session_certifies_modular_matrix_affine_span(tmp_path, monkeypatch):
    from multigpubfs.api import BfsSession
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW
    from multigpubfs.workload_geometry import CyclicTranslationLayers, MatrixTranslationProductLayers

    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *args, **kwargs: pytest.fail("unexpected GPU probe"))
    for setting in (_PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW):
        monkeypatch.delenv(setting, raising=False)

    start = [9, 1, 1]
    # These singular ambient actions copy the second row into the first.
    # They act as equal translations on the two variable rows on the orbit.
    matrices = [([0, 1, 8 + 2 * step, 0, 1, 2 * step, 0, 0, 1], 12) for step in (0, 1, 3, 3)]
    graph = GraphDefinition.matrix(3, 1, matrices, start)
    bad = GraphDefinition.matrix(3, 1, [*matrices[:3], ([0, 2, 13, 0, 1, 6, 0, 0, 1], 12)], start)
    assert [graph.successor(start, label) for label in range(4)] == [
        bad.successor(start, label) for label in range(4)
    ]
    assert graph.successor(graph.successor(start, 1), 3) != bad.successor(bad.successor(start, 1), 3)
    assert CyclicTranslationLayers.compile(bad) is None
    assert MatrixTranslationProductLayers.compile(bad) is None

    exact = graph.exact_layers(6)
    targets = [[5, 7, 1], [5, 9, 1]]
    expected = _oracle(graph, targets, 3)
    with open_session(gpus=2, output_root=tmp_path) as session:
        traversal = session.traverse(graph, save_all_states=True)
        nearest = session.solve(graph, targets=targets)
        window = session.solve(graph, targets=targets, direction="bidirectional", goal_mode="window", extra_steps=1)

    for result in (traversal, nearest, window):
        assert result.report["backend"] == "analytic_matrix_translation"
    assert traversal.bfs_completed and traversal.layer_sizes == list(map(len, exact))
    for depth, layer in enumerate(exact):
        assert set(traversal.iter_states(depth)) == set(map(tuple, layer))
    assert nearest.status == window.status == "COMPLETE"
    assert nearest.report["d_min"] == window.report["d_min"] == 2
    assert sum(_records(nearest).values()) == 1 and _records(nearest) <= expected
    assert window.report["completed_through_length"] == 3
    assert _records(window) == expected
    assert {(1, (1, 2)), (1, (1, 3)), (1, (0, 1, 3))} <= expected.keys()


def test_session_certifies_independent_directed_matrix_blocks(tmp_path, monkeypatch):
    from multigpubfs.api import BfsSession
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW
    from multigpubfs.workload_geometry import MatrixBlockProductLayers

    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *args, **kwargs: pytest.fail("unexpected GPU probe"))
    for setting in (_PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW):
        monkeypatch.delenv(setting, raising=False)

    start = [1, 2, 1, 2, 1, 1]
    scale = [I64_MAX, 0, 0, 0, 1, 0, 0, 0, 1]
    reset = [0, 0, 0, 0, 1, 0, 0, 0, 1]
    translate = [1, 0, 0, 0, 1, 3, 0, 0, 1]
    identity = [1, 0, 0, 0, 1, 0, 0, 0, 1]
    graph = GraphDefinition.matrix(3, 2, [(matrix, 9) for matrix in
                                        (scale, scale, reset, translate, identity)], start)
    exact = graph.exact_layers(512)
    targets = [[7, 7, 4, 5, 1, 1], [0, 0, 4, 5, 1, 1], [7, 7, 4, 5, 0, 1]]
    expected = _oracle(graph, targets, 4)
    assert {(0, (0, 3)), (0, (1, 3)), (0, (4, 0, 3)), (1, (2, 3))} <= expected.keys()
    assert (0, (2, 0, 3)) not in expected
    with open_session(gpus=2, output_root=tmp_path) as session:
        traversal = session.bfs(graph, save_all_states=True)
        nearest = session.solve(graph, targets=targets)
        window = session.solve(graph, targets=targets, direction="bidirectional", goal_mode="window", extra_steps=2)

    for result in (traversal, nearest, window):
        assert result.report["backend"] == "analytic_matrix_block_product"
    assert traversal.bfs_completed and traversal.layer_sizes == list(map(len, exact))
    for depth, layer in enumerate(exact):
        assert set(traversal.iter_states(depth)) == set(map(tuple, layer))
    assert nearest.report["d_min"] == window.report["d_min"] == 2
    assert nearest.status == window.status == "COMPLETE"
    assert sum(_records(nearest).values()) == 1 and _records(nearest) <= expected
    assert window.report["completed_through_length"] == 4 and _records(window) == expected

    cross = [1, 1, 0, 0, 1, 0, 0, 0, 1]
    coupled = GraphDefinition.matrix(3, 2, [(matrix, 9) for matrix in (scale, translate, cross)], start)
    assert MatrixBlockProductLayers.compile(coupled) is None


def test_coupled_matrix_projects_independent_directed_factors(tmp_path, monkeypatch):
    from multigpubfs import workload_geometry as geometry
    from multigpubfs.api import BfsSession

    # Physical coordinates (x+t, 1-t, t, 1) hide x -> 2x+b and t -> 1-t.
    # The first digit fixes the seed. Both flip labels must survive in words.
    def digit(bit):
        return [2, 0, -1, bit, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]

    flip = [1, 1, -1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1]
    actions = [(move, 5) for move in (digit(0), digit(1), flip, flip)]
    start = [0, 1, 0, 1]
    graph = GraphDefinition.matrix(4, 1, actions, start)
    exact = graph.exact_layers(10)
    targets = [[1, 0, 1, 1], [3, 1, 0, 1], [0, 0, 0, 1]]
    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *args, **kwargs: pytest.fail("unexpected GPU probe"))
    with open_session(gpus=2, output_root=tmp_path) as session:
        counts = session.bfs(graph)
        archive = session.bfs(graph, save_all_states=True)
        window = session.solve(graph, targets=targets, goal_mode="window", extra_steps=2)
    assert counts.report["backend"] == archive.report["backend"] == "analytic_matrix_block_product"
    assert counts.report["rank_domain"] == 10  # The invariant plane itself has 25 points.
    assert counts.layer_sizes == archive.layer_sizes == list(map(len, exact))
    for depth, layer in enumerate(exact):
        assert set(archive.iter_states(depth)) == set(map(tuple, layer))
        if depth >= len(exact)-2:
            assert set(map(tuple, counts.get_layer(depth))) == set(map(tuple, layer))
    assert window.report["d_min"] == 1 and _records(window) == _oracle(graph, targets, 3)

    # A third action x -> x+t makes the two projected factors dependent.
    coupled = [1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    assert geometry.MatrixBlockProductLayers.compile(
        GraphDefinition.matrix(4, 1, actions + [(coupled, 5)], start)) is None
    monkeypatch.setattr(geometry, "_INDEPENDENT_LOCAL_STATES", 6)
    assert geometry.MatrixBlockProductLayers.compile(graph) is None


def test_affine_product_with_an_independent_physical_tail(tmp_path, monkeypatch):
    from multigpubfs.api import BfsSession

    # Over GF(3), D = diag(I + J_9, 1, 1) has inverse diag(I - J_9, 1, 1).
    # Conjugate each translation and reflection by D. The last coordinate
    # is homogeneous. The physical blocks contain 3**9 and 3 states, but
    # the first alone exceeds the 8192-row local enumeration budget.
    actions = []
    for axis in range(10):
        column = [int(i == axis) + int(i < 9 and axis < 9) for i in range(11)]
        inverse_row = [int(j == axis) - int(j < 9 and axis < 9) for j in range(11)]
        shift = [(int(i == j) + column[i] * int(j == 10)) % 3
                 for i in range(11) for j in range(11)]
        reflect = [(int(i == j) - 2 * column[i] * inverse_row[j]) % 3
                   for i in range(11) for j in range(11)]
        actions.extend(((shift, 3), (reflect, 3)))
    graph = GraphDefinition.matrix(11, 1, actions, [0] * 10 + [1])

    # Each factor has distances 0, 1, 2 from zero. Verify the public archive
    # in physical coordinates, independently of the discovered basis.
    expected = [set() for _ in range(21)]
    for x in product(range(3), repeat=10):
        offset = sum(x[:9])
        expected[sum(x)].add(tuple((v + offset) % 3 for v in x[:9]) + (x[9], 1))
    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *args, **kwargs: pytest.fail("unexpected GPU probe"))
    with open_session(gpus=2, output_root=tmp_path) as session:
        result = session.bfs(graph, save_all_states=True)
    assert result.report["backend"] == "analytic_matrix_block_product"
    assert result.report["rank_domain"] == 3 ** 10
    assert result.layer_sizes == list(map(len, expected))
    for depth, rows in enumerate(expected):
        assert set(result.iter_states(depth)) == rows


def test_session_composes_modular_translation_with_directed_matrix_block(tmp_path, monkeypatch):
    from multigpubfs import workload_geometry
    from multigpubfs.api import BfsSession
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW
    from multigpubfs.workload_geometry import MatrixBlockProductLayers, MatrixTranslationProductLayers

    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *args, **kwargs: pytest.fail("unexpected GPU probe"))
    for setting in (_PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW):
        monkeypatch.delenv(setting, raising=False)

    def translate(increment):
        return [1, 0, increment, 0, 1, 0, 0, 0, 1], 9

    reset = ([1, 0, 0, 0, 0, 0, 0, 0, 1], 9)
    graph = GraphDefinition.matrix(3, 1, [translate(1), translate(10), translate(9), reset], [8, 2, 1])
    assert MatrixTranslationProductLayers.compile(graph) is None
    exact = graph.exact_layers(18)
    targets = [[0, 0, 1], [1, 0, 1], [0, 0, 0]]
    expected = _oracle(graph, targets, 4)
    assert {(0, (0, 3)), (0, (1, 3)), (0, (2, 1, 3)), (1, (0, 3, 1))} <= expected.keys()

    with monkeypatch.context() as limited:
        # Leave room for the singular reset's two states, but force the
        # nine-state translation to use its formula.
        limited.setattr(workload_geometry, "_INDEPENDENT_LOCAL_STATES", 2)
        with open_session(gpus=2, output_root=tmp_path) as session:
            traversal = session.traverse(graph, save_all_states=True)
            nearest = session.solve(graph, targets=targets)
            window = session.solve(graph, targets=targets, goal_mode="window", direction="bidirectional", extra_steps=2)

    assert traversal.bfs_completed and nearest.status == window.status == "COMPLETE"
    assert all(result.report["backend"] == "analytic_matrix_block_product"
               for result in (traversal, nearest, window))
    assert traversal.layer_sizes == list(map(len, exact))
    for depth, layer in enumerate(exact):
        assert set(traversal.iter_states(depth)) == set(map(tuple, layer))
    assert nearest.report["d_min"] == window.report["d_min"] == 2
    assert sum(_records(nearest).values()) == 1 and _records(nearest) <= expected
    assert window.report["completed_through_length"] == 4 and _records(window) == expected

    # The coefficient is +1 modulo 9, but the INT64 wrap changes the
    # second real transition. This block must keep the original action.
    wrapped = GraphDefinition.matrix(3, 1, [translate(I64_MAX - 6), reset], [6, 2, 1])
    assert wrapped.successor([6, 2, 1], 0) == [7, 2, 1]
    assert wrapped.successor([7, 2, 1], 0) == [1, 2, 1]
    with monkeypatch.context() as limited:
        # A false certificate would fit this budget without enumerating x.
        limited.setattr(workload_geometry, "_INDEPENDENT_LOCAL_STATES", 8)
        assert MatrixBlockProductLayers.compile(wrapped) is None
    fallback = MatrixBlockProductLayers.compile(wrapped)
    assert fallback is not None
    wrapped_layers = wrapped.exact_layers(18)
    assert fallback.layer_sizes() == tuple(map(len, wrapped_layers))
    for depth, layer in enumerate(wrapped_layers):
        assert set(fallback.iter_layer_states(depth)) == set(map(tuple, layer))


@pytest.mark.parametrize("independent_tail", [False, True])
def test_session_certifies_synchronous_directed_matrix_blocks(tmp_path, monkeypatch, independent_tail):
    from multigpubfs import workload_geometry
    from multigpubfs.api import BfsSession
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW

    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *args, **kwargs: pytest.fail("unexpected GPU probe"))
    local_budget = 12 if independent_tail else 10
    monkeypatch.setattr(workload_geometry, "_INDEPENDENT_LOCAL_STATES", local_budget)
    for setting in (_PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW):
        monkeypatch.delenv(setting, raising=False)

    def graph_for(moves):
        if independent_tail:
            matrices = []
            for x, y, tail in [*((x, y, 1) for x, y in moves), (1, 1, 0)]:
                # The first factor carries a copy at a nonadjacent coordinate.
                # Its flattened synchronous order is different from ambient row order.
                matrices.append([x, 0, 0, 0, 0,
                                 0, y, 0, 0, 0,
                                 0, 0, tail, 0, 0,
                                 x if x != 1 else 0, 0, 0, int(x == 1), 0,
                                 0, 0, 0, 0, 1])
            return GraphDefinition.matrix(5, 1, [(matrix, 5) for matrix in matrices], [1] * 5)
        return GraphDefinition.matrix(
            3, 1, [([x, 0, 0, 0, y, 0, 0, 0, 1], 5) for x, y in moves], [1, 1, 1],
        )

    moves = list(product((1, 2, 0), (1, 3, 0)))
    joint = moves.index((2, 3))
    alias = len(moves)
    graph = graph_for([*moves, moves[joint]])
    domain = 50 if independent_tail else 25
    exact = graph.exact_layers(domain)
    suffix = (alias + 1,) if independent_tail else ()
    distance = 1 + len(suffix)
    targets = ([[2, 3, 0, 2, 1], [0, 2, 0, 0, 1], [2, 3, 0, 2, 0]]
               if independent_tail else [[2, 3, 1], [0, 2, 1], [2, 3, 0]])
    expected = _oracle(graph, targets, distance + 2)
    assert {(0, (joint, *suffix)), (0, (alias, *suffix)), (0, (0, alias, *suffix))} <= expected.keys()
    if independent_tail:
        assert (0, (*suffix, joint)) in expected
        # A synchronized certificate cannot consume the tail's part of the budget.
        with monkeypatch.context() as limited:
            limited.setattr(workload_geometry, "_INDEPENDENT_LOCAL_STATES", local_budget - 1)
            assert workload_geometry.MatrixBlockProductLayers.compile(graph) is None
    with open_session(gpus=2, output_root=tmp_path) as session:
        traversal = session.traverse(graph, save_all_states=True)
        nearest = session.solve(graph, targets=targets)
        window = session.solve(graph, targets=targets, direction="bidirectional", goal_mode="window", extra_steps=2)

    assert all(result.report["backend"] == "analytic_matrix_block_product"
               for result in (traversal, nearest, window))
    assert traversal.bfs_completed and traversal.layer_sizes == list(map(len, exact))
    for depth, layer in enumerate(exact):
        assert set(traversal.iter_states(depth)) == set(map(tuple, layer))
    assert nearest.report["d_min"] == window.report["d_min"] == distance
    assert nearest.status == window.status == "COMPLETE"
    assert sum(_records(nearest).values()) == 1 and _records(nearest) <= expected
    assert window.report["completed_through_length"] == distance + 2 and _records(window) == expected

    # Both local catalogues remain complete while their joint catalogue has a hole.
    incomplete = graph_for([move for move in moves if move != (2, 3)])
    assert workload_geometry.MatrixBlockProductLayers.compile(incomplete) is None
    assert tuple(targets[0]) in set(map(tuple, incomplete.exact_layers(domain)[distance + 1]))


def test_session_counts_synchronous_matrix_product_without_global_expansion(tmp_path, monkeypatch):
    from multigpubfs.api import BfsSession

    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *args, **kwargs: pytest.fail("unexpected GPU probe"))
    factors = 4
    generators = [
        ([scale if row == col else 0 for row, scale in enumerate(scales) for col in range(factors)], 64)
        for scales in product((1, 5, 0), repeat=factors) if any(scale != 1 for scale in scales)
    ]
    graph = GraphDefinition.matrix(factors, 1, generators, [1] * factors)
    # Multiplication by 5 has order 16 modulo 64 on the initial 1.
    # Reset adds the extra element at depth 1. Each joint ball is the product.
    balls = [0, 1, *((depth + 2)**factors for depth in range(1, 16))]
    with open_session(gpus=2, output_root=tmp_path) as session:
        result = session.traverse(graph)
    assert result.report["backend"] == "analytic_matrix_block_product"
    assert result.bfs_completed and result.layer_sizes == [b - a for a, b in zip(balls, balls[1:])]
    assert sum(result.layer_sizes) == 17**factors


def test_session_counts_large_modular_box_with_directed_matrix_block(tmp_path, monkeypatch):
    from multigpubfs.api import BfsSession
    from multigpubfs.workload_geometry import MatrixTranslationProductLayers

    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *args, **kwargs: pytest.fail("unexpected GPU probe"))
    modulus = 1024
    wrapped_unit = I64_MAX - (modulus - 2)

    def move(x, y, z, *, reset=False):
        # This coefficient wraps at x=modulus-1 but still adds 1 modulo 1024.
        return [1, 0, 0, 0, x * wrapped_unit,
                0, 1, 0, 0, y,
                0, 0, 1, 0, z,
                0, 0, 0, int(not reset), 0,
                0, 0, 0, 0, 1], modulus

    generators = [move(*steps) for steps in product((0, 1), repeat=3) if any(steps)]
    generators.append(move(0, 0, 0, reset=True))
    graph = GraphDefinition.matrix(5, 1, generators, [0, 0, 0, 1, 1])
    assert MatrixTranslationProductLayers.compile(graph) is None
    # A box ball at depth d has (d + 1)^3 states. The reset adds one
    # independent layer shift, and the box orbit exceeds the local table cap.
    box = [(depth + 1)**3 - depth**3 for depth in range(modulus)]
    sizes = [current + previous for current, previous in zip([*box, 0], [0, *box])]
    with open_session(gpus=2, output_root=tmp_path) as session:
        result = session.bfs(graph)

    assert result.report["backend"] == "analytic_matrix_block_product"
    assert result.bfs_completed and result.layer_sizes == sizes
    assert sum(result.layer_sizes) == 2 * modulus**3


def test_session_counts_large_independent_matrix_product_without_global_expansion(tmp_path, monkeypatch):
    from multigpubfs.api import BfsSession

    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *args, **kwargs: pytest.fail("unexpected GPU probe"))
    width, period = 12, 16
    generators = [
        ([0 if row != col else 5 if row == active else 1 for row in range(width) for col in range(width)], 64)
        for active in range(width)
    ]
    graph = GraphDefinition.matrix(width, 1, generators, [1] * width)
    # [z^d] (1 + z + ... + z^15)^12 by inclusion-exclusion on capped compositions.
    from math import comb

    counts = [sum((-1) ** i * comb(width, i) * comb(depth - i * period + width - 1, width - 1)
                  for i in range(depth // period + 1)) for depth in range(width * (period - 1) + 1)]
    with open_session(gpus=2, output_root=tmp_path) as session:
        result = session.bfs(graph)
    assert result.report["backend"] == "analytic_matrix_block_product"
    assert result.bfs_completed and result.layer_sizes == counts
    assert sum(result.layer_sizes) == period**width


def test_session_certifies_dependent_modular_product_layers_and_words(tmp_path, monkeypatch):
    from multigpubfs.api import BfsSession
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW
    from multigpubfs import workload_geometry

    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *args, **kwargs: pytest.fail("unexpected GPU probe"))
    for setting in (_PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW):
        monkeypatch.delenv(setting, raising=False)

    def translate(x, y, z):
        return [1, 0, 0, x,
                0, 1, 0, y,
                0, 0, 1, z,
                0, 0, 0, 1], 6

    steps = [(0, 0, 0), (1, 0, 0), (0, 2, 0), (1, 2, 0), (0, 0, 3), (1, 2, 0), (3, 4, 0)]
    graph = GraphDefinition.matrix(4, 1, [translate(*step) for step in steps], [1, 1, 1, 1])
    assert workload_geometry.CyclicTranslationLayers.compile(graph) is None
    targets = [[2, 2, 4, 1], [2, 3, 4, 1], [2, 3, 4, 0]]
    exact = graph.exact_layers(36)
    expected = _oracle(graph, targets, 3)
    with open_session(gpus=2, output_root=tmp_path) as session:
        traversal = session.traverse(graph, save_all_states=True)
        nearest = session.solve(graph, targets=targets)
        window = session.solve(graph, targets=targets, direction="bidirectional", goal_mode="window", extra_steps=1)

    assert traversal.bfs_completed and traversal.layer_sizes == list(map(len, exact))
    assert sum(traversal.layer_sizes) == 36
    for depth, layer in enumerate(exact):
        assert set(traversal.iter_states(depth)) == set(map(tuple, layer))
    for result in (traversal, nearest, window):
        assert result.report["backend"] == "analytic_matrix_translation_product"
    assert nearest.status == window.status == "COMPLETE"
    assert nearest.report["d_min"] == window.report["d_min"] == 2
    assert sum(_records(nearest).values()) == 1 and _records(nearest) <= expected
    assert _records(window) == expected and (1, (4, 0, 5)) in expected
    assert window.report["completed_through_length"] == 3

    monkeypatch.setattr(workload_geometry, "_INDEPENDENT_LOCAL_STATES", 17)
    assert workload_geometry.MatrixTranslationProductLayers.compile(graph) is None


def test_session_certifies_one_forward_modular_box_without_state_tables(tmp_path, monkeypatch):
    from multigpubfs import workload_geometry
    from multigpubfs.api import BfsSession
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW

    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *args, **kwargs: pytest.fail("unexpected GPU probe"))
    monkeypatch.setattr(workload_geometry, "_INDEPENDENT_LOCAL_STATES", 1)
    for setting in (_PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW):
        monkeypatch.delenv(setting, raising=False)

    def box(modulus):
        shifts = [(0, 0), (1, 0), (0, 2), (1, 2), (1, 2)]
        matrices = [([1, 0, x, 0, 1, y, 0, 0, 1], modulus) for x, y in shifts]
        return GraphDefinition.matrix(3, 1, matrices, [5, 3, 1])

    graph = box(6)
    assert workload_geometry.CyclicTranslationLayers.compile(graph) is None
    exact = graph.exact_layers(18)
    targets = [[0, 0, 1], [0, 5, 1]]
    expected = _oracle(graph, targets, 2)
    with open_session(gpus=2, output_root=tmp_path) as session:
        traversal = session.traverse(graph, save_all_states=True)
        nearest = session.solve(graph, targets=targets)
        window = session.solve(graph, targets=targets, direction="bidirectional", goal_mode="window", extra_steps=1)

    for result in (traversal, nearest, window):
        assert result.report["backend"] == "analytic_matrix_translation_product"
    assert traversal.bfs_completed and traversal.layer_sizes == list(map(len, exact))
    for depth, layer in enumerate(exact):
        assert set(traversal.iter_states(depth)) == set(map(tuple, layer))
    assert nearest.status == window.status == "COMPLETE"
    assert nearest.report["d_min"] == window.report["d_min"] == 1
    assert sum(_records(nearest).values()) == 1 and _records(nearest) <= expected
    assert _records(window) == expected
    assert {(1, (0, 3)), (1, (0, 4)), (1, (1, 2))} <= expected.keys()
    assert window.report["completed_through_length"] == 2

    # The same certificate handles a connected orbit above the ordinary
    # local enumeration cap with linear-size layer counts.
    large = workload_geometry.MatrixTranslationProductLayers.compile(box(192))
    assert large.domain == 192 * 96 and len(large.layer_sizes()) == 192
    assert large.layer_sizes()[-1] == 96
    assert set(large.iter_layer_states(191)) == {(4, value, 1) for value in range(1, 192, 2)}


def test_session_certifies_complete_cyclic_step_catalogue(tmp_path, monkeypatch):
    from multigpubfs import workload_geometry
    from multigpubfs.api import BfsSession
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW

    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *args, **kwargs: pytest.fail("unexpected GPU probe"))
    for setting in (_PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW):
        monkeypatch.delenv(setting, raising=False)

    def box(modulus, *, complete=True):
        steps = list(product((0, 1, 4), (0, 2, 3)))
        if complete:
            steps.append((4, 3))
        else:
            steps.remove((4, 3))
        matrices = [([1, 0, x, 0, 1, y, 0, 0, 1], modulus) for x, y in steps]
        return GraphDefinition.matrix(3, 1, matrices, [8, 9, 1])

    graph = box(11)
    assert workload_geometry.CyclicTranslationLayers.compile(graph) is None
    exact = graph.exact_layers(121)
    targets = [[5, 1, 0], [5, 1, 1]]
    expected = _oracle(graph, targets, 3)
    with open_session(gpus=2, output_root=tmp_path) as session:
        traversal = session.traverse(graph, save_all_states=True)
        nearest = session.solve(graph, targets=targets)
        window = session.solve(graph, targets=targets, direction="bidirectional", goal_mode="window", extra_steps=1)

    for result in (traversal, nearest, window):
        assert result.report["backend"] == "analytic_matrix_translation_product"
    assert traversal.bfs_completed and traversal.layer_sizes == list(map(len, exact))
    for depth, layer in enumerate(exact):
        assert set(traversal.iter_states(depth)) == set(map(tuple, layer))
    assert nearest.status == window.status == "COMPLETE"
    assert nearest.report["d_min"] == window.report["d_min"] == 2
    assert sum(_records(nearest).values()) == 1 and _records(nearest) <= expected
    assert window.report["completed_through_length"] == 3
    assert _records(window) == expected
    assert {(1, (6, 8)), (1, (6, 9)), (1, (0, 6, 8))} <= expected.keys()

    # Removing the joint move preserves both projections, but not their product.
    missing = box(11, complete=False)
    assert workload_geometry.MatrixTranslationProductLayers.compile(missing) is None
    assert {len(word) for _, word in _oracle(missing, targets, 3)} == {3}

    # The complete 16,384-state orbit needs only two 128-state tables.
    monkeypatch.setattr(workload_geometry, "_INDEPENDENT_LOCAL_STATES", 256)
    large = workload_geometry.MatrixTranslationProductLayers.compile(box(128))
    assert large.domain == sum(large.layer_sizes()) == 128**2
    monkeypatch.setattr(workload_geometry, "_INDEPENDENT_LOCAL_STATES", 255)
    assert workload_geometry.MatrixTranslationProductLayers.compile(box(128)) is None


@pytest.mark.parametrize(
    "periods,modulus,shared_step,inconsistent,large_periods",
    [
        ((4,) * 3, 4, 2, (1, 1, 0), (3,) * 18),
        ((4, 6) * 2, 12, 10, (1, 4, 1, 4), (2, 4) * 10 + (2,) * 6),
    ],
)
def test_session_certifies_synchronized_modular_shifts(
    tmp_path, monkeypatch, periods, modulus, shared_step, inconsistent, large_periods,
):
    from math import lcm, prod

    from multigpubfs import workload_geometry
    from multigpubfs.api import BfsSession
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW

    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *args, **kwargs: pytest.fail("unexpected GPU probe"))
    for setting in (_PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW):
        monkeypatch.delenv(setting, raising=False)

    def translations(periods, modulus, shared_step, extra=None):
        axes = len(periods)
        width = axes + 1
        units = [tuple(int(row == axis) for row in range(axes)) for axis in range(axes)]
        diagonal = tuple(shared_step % period for period in periods)
        shifts = [(0,) * axes, *units, diagonal, diagonal]
        if extra is not None:
            shifts.append(extra)
        matrices = [
            ([
                int(row == col) + (shift[row] * (modulus // periods[row]) if row < axes and col == axes else 0)
                for row in range(width) for col in range(width)
            ], modulus)
            for shift in shifts
        ]
        start = [(i - 1) % modulus for i in range(axes)] + [1]
        return GraphDefinition.matrix(width, 1, matrices, start)

    # The shared quotient has a proper reachable subgroup. With unequal
    # periods the label projects to 2 mod 4 and 4 mod 6.
    graph = translations(periods, modulus, shared_step)
    assert workload_geometry.CyclicTranslationLayers.compile(graph) is None
    exact = graph.exact_layers(prod(periods))
    end = [
        (graph.start[axis] + (shared_step + int(axis == 0)) * (modulus // period)) % modulus
        for axis, period in enumerate(periods)
    ]
    targets = [end + [0], end + [1]]
    expected = _oracle(graph, targets, 3)
    with open_session(gpus=2, output_root=tmp_path) as session:
        traversal = session.traverse(graph, save_all_states=True)
        nearest = session.solve(graph, targets=targets)
        window = session.solve(graph, targets=targets, direction="bidirectional", goal_mode="window", extra_steps=1)

    for result in (traversal, nearest, window):
        assert result.report["backend"] == "analytic_matrix_translation_product"
    assert traversal.bfs_completed and traversal.layer_sizes == list(map(len, exact))
    for depth, layer in enumerate(exact):
        assert set(traversal.iter_states(depth)) == set(map(tuple, layer))
    assert nearest.status == window.status == "COMPLETE"
    assert nearest.report["d_min"] == window.report["d_min"] == 2
    assert sum(_records(nearest).values()) == 1 and _records(nearest) <= expected
    assert window.report["completed_through_length"] == 3
    assert _records(window) == expected
    shared_label = len(periods) + 1
    assert {
        (1, (1, shared_label)), (1, (1, shared_label + 1)), (1, (0, 1, shared_label + 1)),
    } <= expected.keys()

    # The extra move is consistent within individual period classes in the
    # mixed case, but fails the common residue condition modulo gcd(4, 6).
    different = translations(periods, modulus, shared_step, extra=inconsistent)
    assert workload_geometry.MatrixTranslationProductLayers.compile(different) is None
    extra_label = shared_label + 2
    bad_target = different.successor(different.start, extra_label)
    assert (0, (extra_label,)) in _oracle(different, [bad_target], 1)
    assert not _oracle(graph, [bad_target], 1)

    large_modulus = lcm(*large_periods)
    large = translations(large_periods, large_modulus, shared_step=large_modulus - 1)
    plan = workload_geometry.MatrixTranslationProductLayers.compile(large)
    assert plan.domain == sum(plan.layer_sizes()) == prod(large_periods)
    assert plan.layer_sizes()[1] == len(large_periods) + 1
    with monkeypatch.context() as budget:
        # The common cycle table needs the lcm even if each period fits.
        budget.setattr(workload_geometry, "_INDEPENDENT_LOCAL_STATES", lcm(*periods) - 1)
        assert workload_geometry.MatrixTranslationProductLayers.compile(graph) is None
    monkeypatch.setattr(workload_geometry, "_INDEPENDENT_COEFFICIENT_WORK", 100)
    assert workload_geometry.MatrixTranslationProductLayers.compile(large) is None


@pytest.mark.parametrize("columns", [1, 17])
def test_session_certifies_coupled_binary_matrix_layers_and_words(tmp_path, monkeypatch, columns):
    from multigpubfs.api import BfsSession
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW
    from multigpubfs.permutation_coordinates import XorOrbit, binary_matrix_rank_domain

    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *args, **kwargs: pytest.fail("unexpected GPU probe"))
    for setting in (_PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW):
        monkeypatch.delenv(setting, raising=False)

    def translate(mask, shear=0):
        # The last coordinate is a constant anchor. The three independent
        # shifts each toggle the parity coordinate and one ordinary bit.
        matrix = [int(row == col or (col == 4 and bool(mask & (1 << row))))
                  for row in range(5) for col in range(5)]
        for col in range(4):
            matrix[col] ^= (shear >> col) & 1
        return matrix, 2

    def layout(rows):
        return [value for value in rows for _ in range(columns)]

    start = layout([1, 0, 1, 0, 1])
    # Adding four coordinates to row 0 changes the ambient action. Their
    # parity is zero on this orbit, so labels 1 and 5 still agree there.
    generators = [translate(mask, shear=15 if label == 1 else 0)
                  for label, mask in enumerate((0, 9, 10, 12, 15, 9))]
    graph = GraphDefinition.matrix(5, columns, generators, start)
    assert XorOrbit.compile_binary_matrix(graph).domain == 8
    assert binary_matrix_rank_domain(graph) == 8

    # Seed deltas alone cannot certify the proof. Reading only row 1 adds
    # zero at the seed and changes an already reachable direction.
    bad = GraphDefinition.matrix(5, columns, [*generators, translate(0, shear=2)], start)
    reached = graph.successor(start, 2)
    assert bad.successor(start, 6) == start and bad.successor(reached, 6) != reached
    assert XorOrbit.compile_binary_matrix(bad) is None
    assert binary_matrix_rank_domain(bad) is None

    targets = [layout(rows) for rows in ([0, 1, 1, 1, 1], [0, 1, 1, 0, 1], [0, 1, 1, 0, 0])]
    exact = graph.exact_layers(8)
    expected = _oracle(graph, targets, 3)
    with open_session(gpus=2, output_root=tmp_path) as session:
        traversal = session.traverse(graph, save_all_states=True)
        nearest = session.solve(graph, targets=targets)
        window = session.solve(graph, targets=targets, direction="bidirectional", goal_mode="window", extra_steps=1)

    assert traversal.bfs_completed and traversal.layer_sizes == list(map(len, exact)) == [1, 4, 3]
    for depth, layer in enumerate(exact):
        assert set(traversal.iter_states(depth)) == set(map(tuple, layer))
    assert traversal.report["backend"] == nearest.report["backend"] == window.report["backend"] == "analytic_xor_relations"
    assert nearest.status == window.status == "COMPLETE"
    assert nearest.report["d_min"] == window.report["d_min"] == 2
    assert sum(_records(nearest).values()) == 1 and _records(nearest) <= expected
    assert _records(window) == expected and {(1, (2, 0, 1)), (1, (2, 0, 5))} <= expected.keys()
    assert window.report["completed_through_length"] == 3


def test_session_analytic_matrix_translation_matches_labeled_oracle(tmp_path, monkeypatch):
    from multigpubfs.api import BfsSession
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW
    from multigpubfs.workload_geometry import CyclicTranslationLayers

    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *a, **k: pytest.fail("unexpected GPU probe"))
    for setting in (_PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW):
        monkeypatch.delenv(setting, raising=False)

    start = [0, 0, 2, 3, 4, 5, 1, 2, 1, 2]

    def move(left=0, right=0, dependent=0):
        # The last two rows take the same seed value. The action is singular
        # on the full residue space, but bijective on the certified orbit.
        return [1, 0, 0, left, 0,
                0, 1, 0, left, 0,
                0, 0, 1, right, 0,
                dependent, 0, 0, 0, 1,
                0, 0, 0, 0, 1], 6

    generators = [move(), move(left=2), move(left=2), move(right=3)]
    graph = GraphDefinition.matrix(5, 2, generators, start)
    plan = CyclicTranslationLayers.compile(graph)
    assert plan.domain == 6
    assert tuple(len(factor.distances) for factor in plan.factors) == (3, 2)
    assert all(plan.encode(plan.decode(rank)) == rank for rank in range(plan.domain))

    # A seed-fixed row that reads a changing row cannot be treated as frozen.
    changed = GraphDefinition.matrix(5, 2, [*generators, move(dependent=1)], start)
    assert changed.successor(start, len(generators)) == start
    assert CyclicTranslationLayers.compile(changed) is None

    # Signed wrapping can change residues for modulus 3, while modulus 4
    # divides 2**64 and permits coefficient reduction even with wrapping.
    overflowing = GraphDefinition.matrix(1, 1, [([I64_MAX], 3)], [2])
    assert overflowing.successor([2], 0) == [1]
    assert CyclicTranslationLayers.compile(overflowing) is None
    power_of_two = GraphDefinition.matrix(2, 1, [([I64_MAX - 2, I64_MAX, 0, I64_MAX - 2], 4)], [3, 3])
    power_plan = CyclicTranslationLayers.compile(power_of_two)
    assert [set(map(tuple, layer)) for layer in power_of_two.exact_layers(4)] == [
        set(power_plan.iter_layer_states(depth)) for depth in range(4)
    ]

    target = graph.successor(graph.successor(start, 1), 3)
    unreachable = [2, *start[1:]]
    with pytest.raises(ValueError, match="STATE_OUTSIDE_CYCLIC_TRANSLATION_ORBIT"):
        plan.encode(unreachable)
    targets = [unreachable, target]
    exact = graph.exact_layers(6)
    expected = _oracle(graph, targets, 3)
    with open_session(gpus=2, output_root=tmp_path, tune="auto") as session:
        traversal = session.traverse(graph, save_all_states=True)
        nearest = session.solve(graph, targets=targets)
        window = session.solve(graph, targets=targets, direction="bidirectional", goal_mode="window", extra_steps=1)

    assert traversal.bfs_completed and nearest.status == window.status == "COMPLETE"
    assert traversal.report["backend"] == nearest.report["backend"] == window.report["backend"] == "analytic_matrix_translation"
    assert traversal.layer_sizes == list(map(len, exact)) == [1, 2, 2, 1]
    for depth, layer in enumerate(exact):
        assert set(traversal.iter_states(depth)) == set(map(tuple, layer))
    assert nearest.report["d_min"] == window.report["d_min"] == 2
    assert sum(_records(nearest).values()) == 1 and _records(nearest) <= expected
    assert _records(window) == expected and (1, (2, 0, 3)) in expected
    assert window.report["completed_through_length"] == 3


@pytest.mark.parametrize("goal_mode", ["nearest", "window"])
def test_bidirectional_analytic_matrix_preflight_timeout_saves_report(tmp_path, monkeypatch, goal_mode):
    from multigpubfs import api
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW
    from multigpubfs.workload_geometry import CyclicTranslationLayers

    monkeypatch.setattr(api.BfsSession, "_native_nearest", lambda *a, **k: pytest.fail("unexpected GPU probe"))
    for name in (_PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW, "MGBFS_NATIVE_DISTRIBUTED_NEAREST"):
        monkeypatch.delenv(name, raising=False)
    now = 10.0
    monkeypatch.setattr(api.time, "perf_counter", lambda: now)
    monkeypatch.setattr(path_search, "perf_counter", lambda: now)
    compile_plan = CyclicTranslationLayers.compile

    def advance_clock(*args, **kwargs):
        nonlocal now
        plan = compile_plan(*args, **kwargs)
        now += 2.0
        return plan

    monkeypatch.setattr(CyclicTranslationLayers, "compile", staticmethod(advance_clock))
    # On the start orbit this is (x, 1, 1) -> (x + 1, 1, 1) modulo five.
    # The equal final rows make the matrix singular on the full domain.
    graph = GraphDefinition.matrix(3, 1, [([1, 1, 0, 0, 0, 1, 0, 0, 1], 5)], [0, 1, 1])
    targets = [[9, 1, 1], [1, 1, 1], [1, 1, 1]]
    options = dict(direction="bidirectional", goal_mode=goal_mode)

    with open_session(gpus=2, output_root=tmp_path, tune="auto") as session:
        stopped = session.solve(graph, targets=targets, max_seconds=1.0, **options)
        unlimited = session.solve(graph, targets=targets, max_seconds=0, **options)
        limited = session.solve(graph, targets=targets, max_seconds=0, max_paths=0, **options)
        with pytest.raises(ValueError, match="PATH_TARGET_SHAPE"):
            session.solve(graph, targets=[[1]], max_seconds=1.0, **options)
        with pytest.raises(ValueError, match="PATH_MAX_PATHS"):
            session.solve(graph, targets=iter([[1]]), max_seconds=1.0, max_paths=-1, **options)

    assert stopped.status == "INCOMPLETE" and stopped.report["stop_reason"] == "TIME_LIMIT"
    assert stopped.report["targets"] == targets[:2] and stopped.report["max_seconds"] == 1.0
    assert stopped.report["completed_through_length"] is None and not _records(stopped)
    assert json.loads((stopped.output / "report.json").read_text(encoding="utf-8")) == stopped.report
    assert unlimited.status == "COMPLETE" and unlimited.report["backend"] == "analytic_matrix_translation"
    assert unlimited.report["completed_through_length"] == 1 and _records(unlimited) == {(1, (0,)): 1}
    assert limited.status == "INCOMPLETE" and limited.report["stop_reason"] == "PATH_LIMIT"
    assert limited.report["d_min"] == 1 and limited.report["completed_through_length"] is None
    assert not _records(limited)


@pytest.mark.parametrize("direction", ["forward", "bidirectional"])
def test_nearest_uses_original_directed_generator_and_actual_start(local_torch_ranks, tmp_path, direction):
    graph = GraphDefinition.permutation([[1, 2, 3, 0]], [0, 1, 2, 3])
    start = [1, 2, 3, 0]
    targets = [[0, 1, 2, 3], [3, 0, 1, 2], [9, 9, 9, 9]]
    result = path_search.solve(
        graph, start=start, targets=targets, output=tmp_path,
        direction=direction, devices=(0, 1),
    )
    assert result.status == "COMPLETE"
    assert result.report["d_min"] == 2
    assert list(result.iter_paths()) == [{"target_index": 1, "length": 2, "generator_ids": [0, 0]}]
    assert result.graph.start == start


def test_saved_word_can_be_replayed_with_cayleypy(local_torch_ranks, tmp_path):
    cayleypy = pytest.importorskip("cayleypy")
    definition = cayleypy.CayleyGraphDef.create([[1, 2, 0]])
    cayley_graph = cayleypy.CayleyGraph(definition, device="cpu")
    result = path_search.solve(cayley_graph, start=[1, 2, 0], targets=[[0, 1, 2]],
                               output=tmp_path, devices=(0,), direction="bidirectional")
    assert result.verify_paths(cayley_graph) == 1


@pytest.mark.parametrize("direction", ["forward", "bidirectional"])
def test_unreachable_window_has_an_empty_artifact(local_torch_ranks, tmp_path, direction):
    result = path_search.solve(
        _fixture(), targets=[[9, 9, 9]], output=tmp_path,
        direction=direction, goal_mode="window", extra_steps=3, devices=(0, 1),
    )
    assert result.status == "UNREACHABLE"
    assert result.report["d_min"] is None
    assert list(result.iter_paths()) == []


def test_matrix_window_exact_abi_and_original_reverse_generators(local_torch_ranks, tmp_path):
    graph = GraphDefinition.matrix(2, 1, [
        ([1, 1, 0, 1], 5),
        ([1, -1, 0, 1], 5),
        ([-1, 0, 0, -1], 5),
    ], [0, 1])
    targets = [[2, 1], [-1, 1], [4, 1]]
    result = path_search.solve(
        graph, targets=targets, output=tmp_path, devices=(0, 1),
        direction="bidirectional", goal_mode="window", extra_steps=3, preset="max_capacity",
    )
    assert result.report["preset"] == "maxmemory"
    assert result.report["d_min"] == 1
    assert _records(result) == _oracle(graph, targets, 4)


def test_forward_matrix_preserves_i64_wrap_before_non_power_of_two_modulus(local_torch_ranks, tmp_path):
    graph = GraphDefinition.matrix(1, 1, [([1 << 62], 5)], [3])
    target = graph.successor(graph.start, 0)
    result = path_search.solve(graph, targets=[target], output=tmp_path, devices=(0,))
    assert result.report["d_min"] == 1
    assert _records(result) == {(0, (0,)): 1}
    with pytest.raises(ValueError, match="PATH_MATRIX_REVERSE_UNSUPPORTED"):
        path_search.solve(
            graph, targets=[target], output=tmp_path / "other", devices=(0,), direction="bidirectional",
        )


def test_path_and_output_limits_expose_only_committed_rows(local_torch_ranks, tmp_path):
    graph = _fixture()
    args = dict(devices=(0, 1), targets=[graph.start], goal_mode="window", extra_steps=4)
    limited = path_search.solve(graph, **args, output=tmp_path / "paths", max_paths=2)
    assert limited.status == "INCOMPLETE"
    assert limited.report["stop_reason"] == "PATH_LIMIT"
    assert limited.report["completed_through_length"] < 4
    assert len(list(limited.iter_paths())) == limited.report["path_count"] == 2
    tiny = path_search.solve(graph, **args, output=tmp_path / "bytes", max_output_bytes=1)
    assert tiny.status == "INCOMPLETE"
    assert tiny.report["stop_reason"] == "OUTPUT_LIMIT"
    assert tiny.report["path_count"] == 0
    assert not (tiny.output / "paths.parquet").exists()


@pytest.mark.parametrize("direction", ["forward", "bidirectional"])
def test_lineage_limit_preserves_completed_lengths_and_cleans_owned_scratch(
    local_torch_ranks, tmp_path, direction,
):
    graph = _fixture()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    marker = scratch / "keep"
    marker.write_text("unrelated")
    args = dict(devices=(0, 1), targets=[graph.start], goal_mode="window", extra_steps=4,
                direction=direction, lineage_dir=scratch, lineage_cache_bytes=128)
    complete = path_search.solve(graph, **args, output=tmp_path / "complete")
    assert complete.report["lineage_storage"] == "disk_csr"
    assert complete.report["lineage_committed_csr_bytes"] > 2 * complete.report["lineage_cache_bytes"]
    assert complete.report["lineage_peak_bytes"] >= complete.report["lineage_committed_csr_bytes"]
    assert complete.report["lineage_cache_peak_bytes"] <= complete.report["lineage_cache_bytes"]
    assert _records(complete) == _oracle(graph, [graph.start], 4)

    limited = path_search.solve(graph, **args, output=tmp_path / "limited", max_lineage_bytes=0)
    assert limited.status == "INCOMPLETE"
    assert limited.report["stop_reason"] == "LINEAGE_LIMIT"
    assert limited.report["d_min"] == 0
    assert limited.report["completed_through_length"] == 0
    assert limited.report["lineage_peak_bytes"] == 0
    assert _records(limited) == {(0, ()): 1}
    assert list(scratch.iterdir()) == [marker]


def test_lineage_disk_full_receipt_preserves_committed_output(local_torch_ranks, tmp_path, monkeypatch):
    disk_call = path_lineage._disk_call

    def out_of_space():
        raise OSError(errno.ENOSPC, "test disk full")

    def fail_write(call, *args, **kwargs):
        if call.__name__ == "write":
            return disk_call(out_of_space)
        return disk_call(call, *args, **kwargs)

    monkeypatch.setattr(path_lineage, "_disk_call", fail_write)
    graph = _fixture()
    limited = path_search.solve(
        graph, devices=(0, 1), targets=[graph.start], goal_mode="window",
        extra_steps=4, output=tmp_path / "limited", lineage_dir=tmp_path / "scratch",
    )
    assert limited.status == "INCOMPLETE"
    assert limited.report["stop_reason"] == "LINEAGE_DISK_FULL"
    assert limited.report["completed_through_length"] == 0
    assert _records(limited) == {(0, ()): 1}
    assert not list((tmp_path / "scratch").iterdir())


@pytest.mark.parametrize(("phase", "error_code", "last_length"), [
    ("row_group", errno.ENOSPC, 1),
    ("footer", getattr(errno, "EDQUOT", errno.ENOSPC), 3),
])
def test_window_parquet_disk_full_preserves_closed_parts(tmp_path, monkeypatch, phase, error_code, last_length):
    from multigpubfs.api import BfsSession
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_WINDOW
    import pyarrow.parquet as pq

    for name in (_PATH_COMPACT, _PATH_SEGMENTED_WINDOW, "MGBFS_NATIVE_DISTRIBUTED_NEAREST"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(BfsSession, "_native_nearest", lambda *a, **k: pytest.fail("unexpected GPU probe"))
    monkeypatch.setattr(path_search, "_PATH_ROW_GROUPS_PER_PART", 2)
    opened = []
    faults = []

    class FaultingWriter(pq.ParquetWriter):
        def __init__(self, *args, **kwargs):
            self.part = len(opened)
            opened.append(self.part)
            super().__init__(*args, **kwargs)

        def write_table(self, table, *args, **kwargs):
            if phase == "row_group" and table["length"][0].as_py() == 3:
                faults.append(self.part)
                raise OSError(error_code, "path output row group")
            super().write_table(table, *args, **kwargs)

        def close(self):
            if phase == "footer" and self.part == 2 and not faults:
                faults.append(self.part)
                raise OSError(error_code, "path output footer")
            super().close()

    monkeypatch.setattr(pq, "ParquetWriter", FaultingWriter)
    graph = GraphDefinition.permutation([[1, 0], [1, 0], [0, 1]], [3, 7])
    targets = [graph.start]
    with open_session(gpus=2, output_root=tmp_path, tune="auto") as session:
        result = session.solve(graph, targets=targets, goal_mode="window", extra_steps=4)

    assert faults == [1 if phase == "row_group" else 2]
    assert result.status == "INCOMPLETE" and result.report["stop_reason"] == "OUTPUT_LIMIT"
    assert result.report["d_min"] == 0 and result.report["max_length"] == 4
    assert result.report["completed_through_length"] == last_length
    expected = _oracle(graph, targets, last_length)
    assert _records(result) == expected
    assert result.report["path_count"] == expected.total()
    assert json.loads((result.output / "report.json").read_text(encoding="utf-8")) == result.report
    assert not list(result.output.glob(".*.tmp"))


def test_disk_csr_multigeneration_merge_keeps_every_labeled_edge(tmp_path, monkeypatch):
    monkeypatch.setattr(path_lineage, "_FAN_IN", 2)
    monkeypatch.setattr(path_lineage, "_BLOCK", 64)
    storage = path_lineage.DiskLineage(tmp_path, None, 64)
    try:
        layer = storage.layer("forward", 1, 2)
        expected = [[] for _ in range(7)]
        for i in range(55):
            records = [[i % 7, i % 2, (1 << 34) + i, i], [(i + 3) % 7, 0, 2 * i, i + 60]]
            for child, rank, row, label in records:
                expected[child].append((rank, row, label))
            layer.add(0, torch.tensor(records, dtype=torch.int64))
        for _ in layer.seal((7, 0)):
            pass
        links, empty = layer.links
        assert empty is None
        for child, records in enumerate(expected):
            begin, end = links.bounds(child)
            assert [links.parent(index) for index in range(begin, end)] == records
        assert storage.cache.used <= storage.cache.maximum
        assert storage.peak_bytes > storage.bytes > storage.cache.maximum
        assert {path.name for path in layer.directory.iterdir()} == {"0.offsets", "0.edges", "seal"}
    finally:
        storage.close()
    assert not list(tmp_path.iterdir())


def test_disk_csr_budget_counts_unsealed_runs_and_merge_output(tmp_path):
    storage = path_lineage.DiskLineage(tmp_path, 100, 0)
    try:
        layer = storage.layer("forward", 1, 1)
        layer.add(0, torch.tensor([[0, 0, 9, 1]], dtype=torch.int64))
        layer.add(0, torch.tensor([[0, 0, 9, 2]], dtype=torch.int64))
        assert storage.bytes == 64
        with pytest.raises(path_lineage.SearchStopped, match="LINEAGE_LIMIT"):
            for _ in layer.seal((1,)):
                pass
        assert storage.peak_bytes == 64
        assert layer.links is None and not (layer.directory / "seal").exists()
    finally:
        storage.close()


def test_window_pressure_graph_has_exact_csr_size_and_reads_deep_witness(local_torch_ranks, tmp_path):
    from scripts.benchmark_path_lineage_pressure import clean_target, expected_csr, increasing_counter_graph

    graph = increasing_counter_graph(4)
    result = path_search.solve(graph, targets=[graph.start, clean_target(graph, 4, 8)],
                               devices=(0, 1), goal_mode="window", extra_steps=8,
                               lineage_cache_bytes=64 << 10, output=tmp_path)
    low, high = expected_csr(4, 8, 2)
    assert result.status == "COMPLETE" and result.report["completed_through_length"] == 8
    assert low <= result.report["lineage_committed_csr_bytes"] <= high
    assert 0 < result.report["lineage_cache_peak_bytes"] <= 64 << 10
    assert _records(result) == {(0, ()): 1, (1, (0,) * 8): 1}


def test_time_limit_does_not_claim_unreachable(local_torch_ranks, tmp_path):
    graph = _fixture()
    result = path_search.solve(
        graph, targets=[[9, 9, 9]], output=tmp_path, devices=(0, 1), max_seconds=1e-9,
    )
    assert result.status == "INCOMPLETE"
    assert result.report["stop_reason"] == "TIME_LIMIT"
    assert result.report["d_min"] is None
    assert list(result.iter_paths()) == []


def test_cpu_fallback_is_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    graph = _fixture()
    with pytest.raises(RuntimeError, match="PATH_SEARCH_REQUIRES_NVIDIA_CUDA"):
        path_search.solve(graph, targets=[graph.start], output=tmp_path)
    assert not (tmp_path / "report.json").exists()


def test_native_path_local_and_external_peak_require_all_physical_ranks():
    from multigpubfs.distributed_launch import _physical_peak_fields, _rank_peak, _with_local_path_peak

    sample = dict(scope="NVML", samples=3, pci_bus_ids_by_rank=["gpu1", "gpu0"],
                  baseline_bytes_by_rank=[101, 202], peak_bytes_by_rank=[901, 802])
    peaks = [_rank_peak(sample, i) for i in range(2)]
    external = _physical_peak_fields(peaks)
    assert external["physical_peak_bytes_by_rank"] == [901, 802]
    assert _with_local_path_peak({}, sample, 2) == {"production_gpu_memory": external}
    assert not _physical_peak_fields([peaks[0], None])
    assert not _physical_peak_fields([peaks[0], peaks[0]])
    assert not _with_local_path_peak({}, dict(sample, samples=2), 2)
    assert not _with_local_path_peak({}, dict(sample, error="NVML unavailable"), 2)


def test_native_protocol_handoff_uses_the_public_parquet_contract(tmp_path, monkeypatch):
    from multigpubfs import gpu_memory

    graph = GraphDefinition.permutation([[1, 2, 3, 0]], [0, 1, 2, 3])
    targets = [[3, 0, 1, 2], [2, 3, 0, 1], [3, 0, 1, 2]]
    events = []

    @contextmanager
    def sample(devices, env):
        assert devices == (1,)
        events.append("start")
        data = {}
        yield data
        events.append("stop")
        data.update(scope="NVML", samples=3, pci_bus_ids_by_rank=["gpu1"],
                    baseline_bytes_by_rank=[100], peak_bytes_by_rank=[900])

    def call(command, **_):
        events.append("nearest")
        native, operation, query = command
        assert native == "mgbfs" and operation == "graph-path-nearest"
        request = json.loads(Path(query).read_text())
        assert request["graph"] == graph.to_dict()
        assert request["targets"] == targets[:2]
        assert request["device"] == 1
        receipt = dict(status="COMPLETE", stop_reason=None, d_min=2, target_index=1, generator_ids=[0, 0])
        return SimpleNamespace(returncode=0, stdout=json.dumps(receipt), stderr="")

    monkeypatch.setattr(gpu_memory, "sample_local_peak", sample)
    monkeypatch.setattr(path_search.subprocess, "run", call)
    result = path_search.solve(
        graph, targets=targets, output=tmp_path, native=("mgbfs", {}, 1),
        max_lineage_bytes=0,
    )
    assert result.report["backend"] == "native_cuda"
    assert events == ["start", "nearest", "stop"]
    assert result.report["production_gpu_memory"] == dict(
        physical_peak_scope="NVML", physical_devices_by_rank=[f"{socket.gethostname()}:gpu1"],
        physical_baseline_bytes_by_rank=[100], physical_peak_bytes_by_rank=[900])
    assert result.report["lineage_storage"] == "native_predecessor_scan"
    assert result.report["lineage_peak_bytes"] == 0
    assert result.report["completed_through_length"] == 2
    assert _records(result) == {(1, (0, 0)): 1}
    assert not list(tmp_path.glob(".pq-*"))


@pytest.mark.parametrize("mixed_matrix_targets", [False, True])
def test_distributed_native_nearest_publishes_the_verified_witness(tmp_path, monkeypatch, mixed_matrix_targets):
    from multigpubfs import launch

    if mixed_matrix_targets:
        graph = GraphDefinition.matrix(1, 1, [([2], 5)], [1])
        targets, direction = [(6,), (4,), (-1,)], "bidirectional"
        target_index = 1
    else:
        graph = GraphDefinition.permutation([[1, 2, 3, 0]], [0, 1, 2, 3])
        targets, direction = [(2, 3, 0, 1)], "forward"
        target_index = 0

    def run_graph(definition, output, **options):
        assert definition == graph and options['devices'] == (0, 1)
        assert options['_path_targets'] == [targets[target_index]] and options['autotune'] is False
        return dict(status='COMPLETE', d_min=2, stop_reason=None, target_index=0, generator_ids=[0, 0])

    monkeypatch.setattr(launch, 'run_graph', run_graph)
    native = ('mgbfs', {}, (0, 1), True)
    result = path_search.solve(graph, targets=targets, direction=direction, output=tmp_path / "found", native=native)
    assert result.report['backend'] == 'native_cuda_nccl'
    assert result.report['devices'] == ['cuda:0', 'cuda:1']
    assert _records(result) == {(target_index, (0, 0)): 1}
    assert result.report["targets"] == [list(target) for target in targets]
    if mixed_matrix_targets:
        unreachable = path_search.solve(graph, targets=[(6,), (-1,)], direction=direction,
                                        output=tmp_path / "unreachable", native=native)
        assert unreachable.status == "UNREACHABLE"
        assert not list(unreachable.iter_paths())


@pytest.mark.skipif(not os.environ.get('MGBFS_TEST_NATIVE_DISTRIBUTED_PATH_BINARY'), reason='requires two CUDA GPUs')
def test_real_native_forward_nearest_on_two_gpus(tmp_path, monkeypatch):
    monkeypatch.setenv('MGBFS_NATIVE_DISTRIBUTED_NEAREST', '1')
    graph = GraphDefinition.permutation([[1, 2, 3, 0]], [0, 1, 2, 3])
    inverse_closed = GraphDefinition.permutation([[1, 0, 2], [0, 2, 1]], [0, 1, 2])
    binary = os.environ['MGBFS_TEST_NATIVE_DISTRIBUTED_PATH_BINARY']
    with open_session(gpus=2, executable=binary, output_root=tmp_path, tune='off') as session:
        found = session.solve(graph, targets=[[3, 0, 1, 2], [2, 3, 0, 1]])
        missing = session.solve(graph, targets=[[7, 7, 7, 7]])
        zero = session.solve(graph, targets=[graph.start])
        changed = session.solve(inverse_closed, targets=[[2, 1, 0]])
    assert all(result.report['backend'] == 'native_cuda_nccl' for result in (found, missing, zero, changed))
    assert _records(found) == {(1, (0, 0)): 1}
    assert missing.status == 'UNREACHABLE' and not _records(missing)
    assert _records(zero) == {(0, ()): 1}
    assert changed.report['d_min'] == 3


@pytest.mark.parametrize("moves", [[], [0]])
def test_native_witness_with_valid_shape_and_wrong_endpoint_is_rejected(tmp_path, monkeypatch, moves):
    graph = GraphDefinition.permutation([[1, 2, 3, 0]], [0, 1, 2, 3])
    native_result = dict(status="COMPLETE", stop_reason=None, d_min=len(moves),
                         target_index=1, generator_ids=moves)
    monkeypatch.setattr(path_search.subprocess, "run", lambda *args, **kwargs:
                        SimpleNamespace(returncode=0, stdout=json.dumps(native_result), stderr=""))

    with pytest.raises(RuntimeError, match="NATIVE_PATH_WITNESS_MISMATCH"):
        path_search.solve(graph, targets=[[1, 2, 3, 0], [2, 3, 0, 1]], output=tmp_path,
                          native=("mgbfs", {}, 0))

    assert not (tmp_path / "report.json").exists()
    assert not (tmp_path / "paths.parquet").exists()


def test_native_resident_worker_keeps_traversal_generation_across_handoffs(tmp_path, monkeypatch):
    from multigpubfs import autotune, generic_session

    graph = GraphDefinition.permutation([[1, 2, 3, 0]], [0, 1, 2, 3])
    calls = []
    replays = []
    successor = GraphDefinition.successor

    def replay(definition, state, label):
        replays.append(label)
        return successor(definition, state, label)

    class Worker:
        def __init__(self, native, env, rank, device, root, kind):
            self.root = root
            self.root.mkdir()
            self.kind = kind
            self.job = None
            self.process = SimpleNamespace(poll=lambda: None)
            calls.append((kind, "start"))

        def submit(self, command, args, env):
            calls.append((self.kind, command))
            result = {}
            if command == "graph-path-nearest":
                request = json.loads(Path(args[0]).read_text())
                assert request["graph"] == graph.to_dict()
                result = dict(status="COMPLETE", stop_reason=None, d_min=1, target_index=0, generator_ids=[0],
                              workspace=dict(worker_pid=5, arena_capacity=4, layout_reused=False,
                                             buffer_hits=0, cached_buffers=12))
            return SimpleNamespace(wait=lambda timeout=None: 0, response={"result": result})

        def close(self):
            calls.append((self.kind, "close"))

    monkeypatch.setattr(generic_session, "Worker", Worker)
    monkeypatch.setattr(autotune, "_dependency_identity", lambda *args: None)
    monkeypatch.setattr(GraphDefinition, "successor", replay)
    native = ("mgbfs", {}, 0, True)
    with generic_session.persistent_graph_workers() as pool:
        pool.select("mgbfs", (0,), {})
        traversal_worker = pool.workers[0]
        target = [[1, 2, 3, 0]]
        result = path_search.solve(graph, targets=target, output=tmp_path / "found", native=native)
        assert _records(result) == {(0, (0,)): 1}
        assert result.report["native_workspace"]["arena_capacity"] == 4
        assert replays == [0]
        nearest_worker = pool.nearest
        limited = path_search.solve(graph, targets=target, output=tmp_path / "limit", native=native, max_paths=0)
        assert limited.status == "INCOMPLETE" and limited.report["stop_reason"] == "PATH_LIMIT"
        assert pool.nearest is nearest_worker
        assert replays == [0, 0]
        pool.select("mgbfs", (0,), {})
        assert pool.workers[0] is traversal_worker
        assert pool.select_nearest("mgbfs", {}, 0) is nearest_worker
        with pytest.raises(RuntimeError, match="NATIVE_PATH_WITNESS_MISMATCH"):
            path_search.solve(graph, targets=[[2, 3, 0, 1], *target], output=tmp_path / "bad", native=native)
        assert pool.nearest is None and pool.workers[0] is traversal_worker and not pool.poisoned
        assert replays == [0, 0, 0]
    assert calls == [
        ("generic", "start"),
        ("generic", "release-memory"),
        ("path-nearest", "start"),
        ("path-nearest", "graph-path-nearest"),
        ("path-nearest", "graph-path-nearest"),
        ("path-nearest", "release-memory"),
        ("generic", "release-memory"),
        ("path-nearest", "graph-path-nearest"),
        ("path-nearest", "close"),
        ("generic", "close"),
    ]


@pytest.mark.parametrize("native_status,native_reason,expected", [
    ("INCOMPLETE", "CANCELLED", "TIME_LIMIT"),
    ("COMPLETE", None, None),
])
def test_resident_deadline_only_relabels_actual_cancellation(
    monkeypatch, tmp_path, native_status, native_reason, expected,
):
    from multigpubfs import generic_session

    calls = []
    reply = dict(status=native_status, stop_reason=native_reason)

    def wait(timeout=None):
        calls.append(timeout)
        if len(calls) == 1:
            raise subprocess.TimeoutExpired("job", timeout)
        return 0

    job = SimpleNamespace(wait=wait, request_cancel=lambda: calls.append("cancel"), response={"result": reply})
    worker = SimpleNamespace(submit=lambda *args: job)
    monkeypatch.setattr(generic_session, "_active", SimpleNamespace(select_nearest=lambda *args: worker))
    deadline = generic_session.time.perf_counter() + 60
    result = generic_session.resident_nearest("mgbfs", {}, 0, tmp_path / "query", deadline)
    assert result == dict(reply, stop_reason=expected)
    assert 0 < calls[0] <= 60 and calls[1:] == ["cancel", 5]


def test_resident_cancel_deadline_retires_unresponsive_worker(monkeypatch, tmp_path):
    from multigpubfs import generic_session

    calls = []

    def wait(timeout=None):
        calls.append(timeout)
        raise subprocess.TimeoutExpired("job", timeout)

    job = SimpleNamespace(
        wait=wait, kill=lambda: calls.append("kill"), request_cancel=lambda: calls.append("cancel"),
    )
    worker = SimpleNamespace(submit=lambda *args: job)
    monkeypatch.setattr(generic_session, "_active", SimpleNamespace(
        select_nearest=lambda *args: worker, close_nearest=lambda: calls.append("close"),
    ))
    deadline = generic_session.time.perf_counter() + 60
    result = generic_session.resident_nearest("mgbfs", {}, 0, tmp_path / "query", deadline)
    assert result == dict(status="INCOMPLETE", stop_reason="TIME_LIMIT",
                          d_min=None, target_index=None, generator_ids=[])
    assert 0 < calls[0] <= 60 and calls[1:] == ["cancel", 5, "kill", "close"]


def test_resident_submit_failure_retires_failed_worker(monkeypatch, tmp_path):
    from multigpubfs import generic_session

    closed = []

    def broken(*args):
        raise RuntimeError("GENERIC_SESSION_FAILED_NO_RESTART")

    monkeypatch.setattr(generic_session, "_active", SimpleNamespace(
        select_nearest=lambda *args: SimpleNamespace(submit=broken),
        close_nearest=lambda: closed.append(True),
    ))
    with pytest.raises(RuntimeError, match="GENERIC_SESSION_FAILED_NO_RESTART"):
        generic_session.resident_nearest("mgbfs", {}, 0, tmp_path / "query", None)
    assert closed == [True]


@pytest.mark.skipif(not os.environ.get("MGBFS_TEST_NATIVE_PATH_BINARY"), reason="requires rebuilt native CUDA executable")
def test_real_native_single_gpu_forward_nearest_session(tmp_path):
    executable = os.environ["MGBFS_TEST_NATIVE_PATH_BINARY"]
    directed = GraphDefinition.permutation([[1, 2, 3, 0]], [0, 1, 2, 3])
    modular = GraphDefinition.matrix(1, 1, [([1 << 62], 5)], [3])
    args = dict(gpus=1, devices=None, executable=executable, output_root=tmp_path)
    with open_session(**args) as session:
        nearest = session.solve(directed, targets=[[3, 0, 1, 2], [2, 3, 0, 1]])
        zero = session.solve(directed, targets=[directed.start])
        missing = session.solve(directed, targets=[[7, 7, 7, 7]])
        matrix = session.solve(modular, targets=[modular.successor(modular.start, 0)])
        across_tiles = session.solve(directed, targets=[[1000 + k] * 4 for k in range(8192)] + [directed.start])
    results = nearest, zero, missing, matrix, across_tiles
    assert all(result.report["backend"] == "native_cuda" for result in results)
    assert _records(nearest) == {(1, (0, 0)): 1}
    assert _records(zero) == {(0, ()): 1}
    assert missing.status == "UNREACHABLE" and not _records(missing)
    assert _records(matrix) == {(0, (0,)): 1}
    assert _records(across_tiles) == {(8192, ()): 1}

    cold, warm, again, changed, returned = [result.report["native_workspace"] for result in results]
    assert len({item["worker_pid"] for item in (cold, warm, again, changed, returned)}) == 1
    assert cold["arena_capacity"] == warm["arena_capacity"] == again["arena_capacity"] == returned["arena_capacity"]
    assert cold["cached_buffers"] == warm["cached_buffers"] == again["cached_buffers"]
    assert cold["layout_reused"] is False and cold["buffer_hits"] == 0
    assert warm["layout_reused"] and warm["buffer_hits"] > 0
    assert again["layout_reused"] and again["buffer_hits"] > 0
    assert changed["layout_reused"] is False and changed["buffer_hits"] == 0
    assert returned["layout_reused"] is False and returned["buffer_hits"] == 0


@pytest.mark.skipif(not os.environ.get("MGBFS_TEST_NATIVE_PATH_BINARY"), reason="requires rebuilt native CUDA executable")
def test_native_forward_nearest_recovers_exact_edge_when_destination_layer_exceeds_capacity(tmp_path):
    executable = os.environ["MGBFS_TEST_NATIVE_PATH_BINARY"]
    directed = GraphDefinition.permutation(
        [[1, 2, 3, 0]], [0, 1, 2, 3], expected_max_unique_states=2,
    )
    modular = GraphDefinition.matrix(1, 1, [([1 << 62], 5)], [3], expected_max_unique_states=1)
    near, far = [2, 3, 0, 1], [3, 0, 1, 2]
    with open_session(gpus=1, executable=executable, output_root=tmp_path) as session:
        recovered = session.solve(directed, targets=[far, near])
        beyond = session.solve(directed, targets=[far])
        repeated = session.solve(directed, targets=[near])
        matrix = session.solve(modular, targets=[[1]])

    assert recovered.report["native_workspace"]["arena_capacity"] == 2
    assert recovered.status == "COMPLETE" and recovered.report["d_min"] == 2
    assert _records(recovered) == {(1, (0, 0)): 1}
    assert beyond.status == "INCOMPLETE" and beyond.report["stop_reason"] == "CUDA_MEMORY"
    assert beyond.report["d_min"] is None and not _records(beyond)
    assert repeated.report["native_workspace"]["layout_reused"]
    assert repeated.report["native_workspace"]["buffer_hits"] > 0
    assert _records(repeated) == {(0, (0, 0)): 1}
    assert matrix.report["native_workspace"]["arena_capacity"] == 1
    assert matrix.status == "COMPLETE" and matrix.report["d_min"] == 1
    assert _records(matrix) == {(0, (0,)): 1}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
def test_real_cuda_directed_bidirectional_window(tmp_path):
    graph = _fixture()
    targets = [graph.start, [-1, -1, 0]]
    devices = tuple(range(min(torch.cuda.device_count(), 2)))
    result = path_search.solve(
        graph, targets=targets, output=tmp_path, devices=devices,
        direction="bidirectional", goal_mode="window", extra_steps=4,
    )
    assert result.report["d_min"] == 0
    assert _records(result) == _oracle(graph, targets, 4)


def _run_rank_searches(rank, rendezvous, output, wait, *, persistent=False):
    option = {"rank": rank, "world_size": 2, "init_method": rendezvous, "timeout_seconds": 20}
    graph = _fixture()
    targets = [[-1, -1, 0], [-1, 0, -1]]
    base = dict(graph=graph, targets=targets, devices=(rank,), distributed=option)
    nearest = path_search.solve(
        **base, direction="bidirectional", output=output / "nearest",
    )
    wait()
    option["persistent"] = persistent
    for direction in ("forward", "bidirectional"):
        window = path_search.solve(
            **base, direction=direction, goal_mode="window", extra_steps=3, output=output / direction,
        )
        if rank == 0:
            assert window.status == "COMPLETE"
            assert window.report["world_size"] == 2
            assert window.report["process_group"] == ("persistent" if persistent else "per_query")
            assert window.report["d_min"] == 1
            assert _records(window) == _oracle(graph, targets, 4)
        else:
            assert window is None
        wait()
    stopped = path_search.solve(
        **base, direction="bidirectional", goal_mode="window", extra_steps=3,
        max_paths=1, output=output / "limited",
    )
    if rank == 0:
        assert nearest.status == "COMPLETE"
        assert nearest.report["d_min"] == 1
        assert sum(_records(nearest).values()) == 1
        assert _records(nearest) <= _oracle(graph, targets, 1)
        assert stopped.status == "INCOMPLETE"
        assert stopped.report["stop_reason"] == "PATH_LIMIT"
        assert stopped.report["path_count"] == 1
    else:
        assert nearest is None and stopped is None
    wait()
    limited = path_search.solve(
        graph, devices=(rank,), distributed=option, targets=[graph.start],
        direction="bidirectional", goal_mode="window", extra_steps=2,
        max_lineage_bytes=0, output=output / "lineage-limited",
        lineage_dir=output / f"scratch-is-local-to-{rank}",
    )
    if rank == 0:
        assert limited.report["stop_reason"] == "LINEAGE_LIMIT"
        assert limited.report["completed_through_length"] == 0
        assert _records(limited) == {(0, ()): 1}
        assert not list((output / "scratch-is-local-to-0").iterdir())
    else:
        assert limited is None
        assert not (output / "scratch-is-local-to-1").exists()


def _distributed_worker(rank, host, port, output, backend, coordinator):
    if backend == "gloo":
        # This backend is used by tests only; production requires NCCL.
        path_search._cuda_devices = lambda torch, ids: (torch.device("cpu"),)
        path_search.connect = lambda *args: connect(*args, backend="gloo")
    try:
        _run_rank_searches(rank, f"tcp://{host}:{port}?use_libuv=0", output, coordinator.wait, persistent=True)
    finally:
        close_path_group()


def _run_distributed(output, backend):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        host, port = listener.getsockname()
    coordinator = torch.multiprocessing.get_context("spawn").Barrier(2, timeout=30)
    torch.multiprocessing.spawn(_distributed_worker, args=(host, port, output, backend, coordinator), nprocs=2)


class _Collectives:
    """Test two rank programs simultaneously and check every collective edge."""

    def __init__(self):
        self.calls = [None, None]
        self.barrier = Barrier(2, timeout=15, action=self.execute)

    def execute(self):
        (kind, first), (other_kind, second) = self.calls
        assert kind == other_kind
        if kind == "all_to_all_single":
            for destination, (output, _, output_splits, _) in enumerate((first, second)):
                chunks = []
                for source, (_, send, _, input_splits) in enumerate((first, second)):
                    splits = input_splits if input_splits is not None else [len(send) // 2] * 2
                    chunk = send.split(splits)[destination]
                    if output_splits is not None:
                        assert len(chunk) == output_splits[source]
                    chunks.append(chunk)
                output.copy_(torch.cat(chunks))
        else:
            output, mode = first
            other, other_mode = second
            assert mode == other_mode
            if kind == "broadcast":
                value = (output if mode == 0 else other).clone()
            elif mode == torch.distributed.ReduceOp.MAX:
                value = torch.maximum(output, other)
            elif mode == torch.distributed.ReduceOp.MIN:
                value = torch.minimum(output, other)
            else:
                assert mode == torch.distributed.ReduceOp.SUM
                value = output + other
            output.copy_(value)
            other.copy_(value)

    def for_rank(self, rank):
        parent = self

        class Rank:
            ReduceOp = torch.distributed.ReduceOp

            def all_to_all_single(self, output, value, output_splits=None, input_splits=None):
                self.call("all_to_all_single", output, value, output_splits, input_splits)

            def broadcast(self, output, source):
                self.call("broadcast", output, source)

            def all_reduce(self, output, operation):
                self.call("all_reduce", output, operation)

            def call(self, name, *arguments):
                parent.calls[rank] = (name, arguments)
                parent.barrier.wait()

        return Rank()


def test_paired_ranks_follow_identical_collective_stages(monkeypatch, tmp_path):
    collectives = _Collectives()

    @contextmanager
    def connect_contract(torch, devices, options, check):
        rank = options["rank"]
        net = PathNetwork(torch, devices[0], rank, 2, check)
        net.dist = collectives.for_rank(rank)
        yield net

    monkeypatch.setattr(path_search, "_cuda_devices", lambda torch, ids: (torch.device("cpu"),))
    monkeypatch.setattr(path_search, "connect", connect_contract)
    coordinator = Barrier(2, timeout=15)
    with ThreadPoolExecutor(2) as pool:
        futures = [
            pool.submit(_run_rank_searches, rank, "ignored", tmp_path, coordinator.wait)
            for rank in range(2)
        ]
        for future in futures:
            future.result(timeout=40)


def test_path_group_keeps_only_matching_workspace_until_handoff():
    class Dist:
        def __init__(self):
            self.started = self.closed = 0

        def is_available(self):
            return True

        def is_initialized(self):
            return self.started > self.closed

        def init_process_group(self, *_args, **_kwargs):
            self.started += 1

        def destroy_process_group(self):
            self.closed += 1

    dist = Dist()
    driver = SimpleNamespace(distributed=dist, empty=torch.empty, int64=torch.int64)
    devices = (torch.device("cpu"),)
    options = dict(rank=0, world_size=2, init_method="tcp://example:3456", persistent=True)
    try:
        with connect(driver, devices, options, lambda: None, backend="gloo"):
            assert dist.started == 1
        with connect(driver, devices, options, lambda: None, backend="gloo"):
            assert dist.started == 1
        with pytest.raises(RuntimeError, match="PATH_DISTRIBUTED_PERSISTENT_GROUP_MISMATCH"):
            with connect(driver, devices, dict(options, rank=1), lambda: None, backend="gloo"):
                pass
        close_path_group()
        close_path_group()
        assert dist.closed == 1
        with pytest.raises(RuntimeError, match="transport error"):
            with connect(driver, devices, options, lambda: None, backend="gloo"):
                raise RuntimeError("transport error")
        assert dist.started == dist.closed == 2
    finally:
        close_path_group()


@pytest.mark.skipif(
    sys.platform == "win32" or not torch.distributed.is_gloo_available(),
    reason="requires a working non-Windows Gloo transport",
)
def test_two_process_exact_collectives_and_reopen(tmp_path):
    _run_distributed(tmp_path, "gloo")


@pytest.mark.skipif(
    torch.cuda.device_count() < 2 or not torch.distributed.is_nccl_available(),
    reason="requires two NVIDIA GPUs and Torch NCCL",
)
def test_two_process_real_nccl(tmp_path):
    _run_distributed(tmp_path, "nccl")

def test_native_forward_window_streams_csr_and_tracks_partial_length(tmp_path, monkeypatch):
    from struct import pack
    from multigpubfs import launch

    graph = GraphDefinition.permutation([[1, 0], [1, 0]], [0, 1])
    targets = [(1, 0)]
    calls = []
    nearest_peak = dict(physical_peak_scope="NVML", physical_devices_by_rank=["node:gpu0"],
                        physical_baseline_bytes_by_rank=[100], physical_peak_bytes_by_rank=[900])
    window_peak = dict(nearest_peak, physical_baseline_bytes_by_rank=[200], physical_peak_bytes_by_rank=[700])

    def fake_launch(graph, output, **config):
        calls.append(config["_path_window"])
        assert config["_path_targets"] == targets
        if config["_path_window"] is None:
            return dict(status="COMPLETE", stop_reason=None, d_min=1,
                        target_index=0, generator_ids=[0], production_gpu_memory=nearest_peak)
        assert config["_path_window"] == {"max_length": 1, "disk_budget": 4096}
        rank = output / "rank-0"
        csr = rank / "1.csr"
        csr.mkdir(parents=True)
        (csr / "offsets").write_bytes(pack("<QQ", 0, 2))
        (csr / "edges").write_bytes(pack("<QIIQII", 0, 0, 0, 0, 0, 1))
        (rank / "1.targets").write_bytes(pack("<QQ", 0, 0))
        receipt = path_search._agree_window_receipts([
            dict(status="COMPLETE", stop_reason=None, graph_completed_through_depth=1,
                 layer_rows=[1, 1], lineage_peak_bytes=64, lineage_bytes=64, lineage_csr_bytes=48)
        ])
        if len(calls) == 2:
            receipt["production_gpu_memory"] = window_peak
        return receipt

    monkeypatch.setattr(launch, "run_graph", fake_launch)
    options = dict(targets=targets, goal_mode="window", native=("mgbfs", {}, (0,), True),
                   max_lineage_bytes=4096, lineage_cache_bytes=0)
    full = path_search.solve(graph, output=tmp_path / "full", **options)
    assert full.report["completed_through_length"] == 1
    assert full.report["production_gpu_memory_by_phase"] == {"nearest": nearest_peak, "window": window_peak}
    assert "production_gpu_memory" not in full.report
    assert _records(full) == {(0, (0,)): 1, (0, (1,)): 1}
    partial = path_search.solve(graph, output=tmp_path / "partial", max_paths=1, **options)
    assert partial.report["completed_through_length"] is None
    assert partial.report["production_gpu_memory_by_phase"] == {"nearest": nearest_peak}
    assert partial.report["stop_reason"] == "PATH_LIMIT"
    assert _records(partial) == {(0, (0,)): 1}
    assert len(calls) == 4
    from multigpubfs.marker_path import marker_path

    proof = marker_path(graph, targets, None).window_distance(graph, targets)
    projected = path_search.solve(graph, output=tmp_path / "projected", _marker_distance=proof, **options)
    assert calls[4:] == [{"max_length": 1, "disk_budget": 4096}]
    assert projected.report["distance_backend"] == "analytic_marker_path"
    assert projected.report["completed_through_length"] == 1
    assert _records(projected) == _records(full)

def test_native_window_consensus_rejects_missing_cut_layers():
    rank = dict(status="COMPLETE", stop_reason=None, graph_completed_through_depth=4,
                first_cut_length=1, last_cut_length=4, side_layer_rows=[[1, 2, 3], [1, 2, 3]],
                lineage_peak_bytes=64, lineage_csr_bytes=48)
    assert path_search._agree_window_receipts([rank])["last_cut_length"] == 4
    missing = dict(rank, side_layer_rows=[[1, 2], [1, 2, 3]])
    with pytest.raises(RuntimeError, match="NATIVE_WINDOW_CONSENSUS_MISMATCH"):
        path_search._agree_window_receipts([missing])
    with pytest.raises(RuntimeError, match="NATIVE_WINDOW_CONSENSUS_MISMATCH"):
        path_search._agree_window_receipts([rank, missing])


@pytest.mark.parametrize("layers", [
    dict(layer_rows=[1, 2]),
    dict(first_cut_length=1, last_cut_length=1, side_layer_rows=[[1, 2], [1, 2]]),
])
def test_stopped_window_requires_committed_files_through_claimed_length(layers):
    rank = dict(status="INCOMPLETE", stop_reason="CUDA_MEMORY", graph_completed_through_depth=2,
                lineage_peak_bytes=64, lineage_csr_bytes=48, **layers)
    with pytest.raises(RuntimeError, match="NATIVE_WINDOW_CONSENSUS_MISMATCH"):
        path_search._agree_window_receipts([rank], max_length=2)
    exhausted = dict(rank, status="COMPLETE", stop_reason=None)
    assert path_search._agree_window_receipts([exhausted], max_length=2)["graph_completed_through_depth"] == 2


def test_native_window_cannot_report_complete_for_a_short_prefix(tmp_path, monkeypatch):
    from multigpubfs import launch

    graph = GraphDefinition.permutation([[1, 0]], [0, 1])

    def fake_launch(graph, output, *, _path_window, **options):
        if _path_window is None:
            return dict(status="COMPLETE", stop_reason=None, d_min=1,
                        target_index=0, generator_ids=[0])
        assert _path_window["max_length"] == 3
        rank = dict(status="COMPLETE", stop_reason=None, graph_completed_through_depth=0,
                    layer_rows=[1], lineage_peak_bytes=0, lineage_csr_bytes=0)
        return path_search._agree_window_receipts([rank], max_length=_path_window["max_length"])

    monkeypatch.setattr(launch, "run_graph", fake_launch)
    with pytest.raises(RuntimeError, match="NATIVE_WINDOW_CONSENSUS_MISMATCH"):
        path_search.solve(graph, targets=[[1, 0]], output=tmp_path, goal_mode="window",
                          extra_steps=2, native=("mgbfs", {}, (0,), True))
    assert not (tmp_path / "report.json").exists()


@pytest.mark.parametrize("mode", ["nearest", "window"])
def test_native_maxmemory_preflight_stop_preserves_proof_only(tmp_path, monkeypatch, mode):
    from multigpubfs import launch
    from multigpubfs.process_control import NativeGraphAdmissionError

    graph = GraphDefinition.permutation([[1, 0], [1, 0]], [0, 1])
    calls = []

    def run_graph(graph, output, **options):
        assert options["memory_preset"] == "maxmemory"
        calls.append("window" if options.get("_path_window") else "nearest")
        if calls[-1] == mode:
            raise NativeGraphAdmissionError("insufficient headroom", "NATIVE_PATH_WORKSPACE_HEADROOM")
        return dict(status="COMPLETE", stop_reason=None, d_min=1, target_index=0,
                    generator_ids=[1], search_confirmed_through_depth=1)

    monkeypatch.setattr(launch, "run_graph", run_graph)
    result = path_search.solve(
        graph, targets=[[1, 0]], output=tmp_path, preset="maxmemory", goal_mode=mode,
        extra_steps=2 if mode == "window" else 0, native=("mgbfs", {}, (0, 1), True),
    )
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert calls == (["nearest", "window"] if mode == "window" else ["nearest"])
    assert report["status"] == "INCOMPLETE" and report["stop_reason"] == "CUDA_MEMORY"
    assert report["native_path_admission"] == dict(
        phase=mode, launched=False, native_code="NATIVE_PATH_WORKSPACE_HEADROOM")
    assert report["completed_through_length"] is None
    assert report["path_count"] == 0 and list(result.iter_paths()) == []
    if mode == "window":
        assert report["search_confirmed_through_depth"] == report["d_min"] == 1
        assert report["max_length"] == 3
        assert report["nearest_witness"] == {"target_index": 0, "generator_ids": [1]}
        assert report["window_graph_completed_through_length"] is None
        assert report["window_lineage_available_through_length"] is None
    else:
        assert report["search_confirmed_through_depth"] is report["d_min"] is None
        assert "nearest_witness" not in report


def test_native_maxmemory_preflight_does_not_guess_from_error_text(tmp_path, monkeypatch):
    from multigpubfs import launch
    from multigpubfs.process_control import NativeGraphAdmissionError

    def run_graph(*args, **options):
        raise NativeGraphAdmissionError("GENERIC_DISTRIBUTED_NO_CAPACITY")

    monkeypatch.setattr(launch, "run_graph", run_graph)
    with pytest.raises(NativeGraphAdmissionError):
        path_search.solve(_fixture(), targets=[[-1, -1, 0]], output=tmp_path,
                          preset="maxmemory", native=("mgbfs", {}, (0, 1), True))
    assert not (tmp_path / "report.json").exists()


@pytest.mark.parametrize("preset,peer_disk_refusal", [
    ("maxmemory", False), ("maxmemory", True), ("balanced", True),
])
def test_external_window_preflight_broadcasts_empty_coverage(tmp_path, monkeypatch, preset, peer_disk_refusal):
    from multigpubfs import cluster, distributed_launch, host_memory
    from multigpubfs.path_window_files import _committed_files

    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    records, plans = {}, []

    def get(key):
        # The second rank has the same identity and hardware.
        if key == "identity/1" and peer_disk_refusal:
            return dict(records["identity/0"], window_host_refusal=host_memory.HostDiskAdmissionError.code)
        return records.get(key, records.get(key.removesuffix("/1") + "/0"))

    def admit(*args):
        if peer_disk_refusal and rank == 1:
            raise host_memory.HostDiskAdmissionError("window reservation")
        return {}

    def query(command, **options):
        plans.append(command[1])
        return subprocess.CompletedProcess(command, 1, "", json.dumps(
            {"status": "ERROR", "error": "GENERIC_DISTRIBUTED_NO_CAPACITY"}))

    store = SimpleNamespace(put=records.__setitem__, get=get, close=lambda: None)
    resident = SimpleNamespace(inventory=lambda *args: {"device": 0, "additional_reserve_bytes": 0})
    monkeypatch.setattr(cluster, "current_cluster", lambda: resident)
    monkeypatch.setattr(distributed_launch, "ControlStore", lambda *args: store)
    monkeypatch.setattr(distributed_launch, "_native_artifact_hashes", lambda *args: {"cuda": "stub"})
    monkeypatch.setattr(distributed_launch, "native_query", query)
    monkeypatch.setattr(host_memory, "admit", admit)
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", "9000")
    monkeypatch.setenv("WORLD_SIZE", "2")
    replies = []
    for rank in range(2):
        monkeypatch.setenv("RANK", str(rank))
        replies.append(distributed_launch.run_external(
            graph, tmp_path / f"rank-{rank}", devices=(0,), native="mgbfs", autotune=False,
            native_env={"MGBFS_GENERIC_PATH_MAXMEMORY": "1"} if preset == "maxmemory" else {},
            shards=1, capacity=None, max_seconds=None,
            path_targets=[(1, 0)], path_bidirectional=True,
            path_window={"min_length": 1, "max_length": 3, "disk_budget": 1000},
            path_window_d_min=1,
        ))
    assert plans == ([] if peer_disk_refusal else ["graph-plan"]) and replies[0] == replies[1]
    assert not any(list(_committed_files(item)) for item in replies[0]["ranks"])
    nearest = dict(status="COMPLETE", stop_reason=None, d_min=1, target_index=0, generator_ids=[0])
    result = path_search.solve(
        graph, targets=[[1, 0]], output=tmp_path / "result", preset=preset,
        goal_mode="window", direction="bidirectional", extra_steps=2, devices=("rank:0", "rank:1"),
        _native_window_data=(nearest, replies[0], tmp_path, None),
    )
    admission = result.report["native_path_admission"]
    assert result.status == "INCOMPLETE"
    if peer_disk_refusal:
        assert result.report["stop_reason"] == admission["native_code"] == "HOST_DISK_ADMISSION_FAILED"
        assert admission["host_refusals_by_rank"] == [None, "HOST_DISK_ADMISSION_FAILED"]
        assert records["finished/0"] and records["finished/1"]
        assert not admission["launched"]
    else:
        assert result.report["stop_reason"] == "CUDA_MEMORY"
        assert admission["native_code"] == "GENERIC_DISTRIBUTED_NO_CAPACITY"
    assert result.report["nearest_witness"] == dict(target_index=0, generator_ids=[0])
    assert result.report["d_min"] == 1 and result.report["completed_through_length"] is None
    assert list(result.iter_paths()) == []


def test_native_window_length_overflow_preserves_nearest(tmp_path, monkeypatch):
    from multigpubfs import launch

    graph = GraphDefinition.permutation([[1, 0]], [0, 1])

    def fake_launch(graph, output, *, _path_window, **options):
        assert _path_window is None
        return dict(status="COMPLETE", stop_reason=None, d_min=1,
                    target_index=0, generator_ids=[0])

    monkeypatch.setattr(launch, "run_graph", fake_launch)
    result = path_search.solve(graph, targets=[[1, 0]], output=tmp_path, goal_mode="window",
                               extra_steps=0xffff_ffff, native=("mgbfs", {}, (0,), True))
    assert result.status == "INCOMPLETE"
    assert result.report["stop_reason"] == "LENGTH_RANGE"
    assert result.report["d_min"] == 1 and result.report["max_length"] == 1 << 32
    assert result.report["nearest_witness"] == {"target_index": 0, "generator_ids": [0]}
    assert result.report["completed_through_length"] is None
    assert result.report["path_count"] == 0
    assert list(result.iter_paths()) == []


def test_native_bidirectional_window_streams_unique_cuts_with_cycles(tmp_path, monkeypatch):
    from struct import pack
    from multigpubfs import launch

    graph = GraphDefinition.matrix(1, 1, [([1], 5), ([1], 5)], [2])
    targets = [(7,), (2,)]

    def fake_launch(graph, output, **config):
        assert config["_path_bidirectional"] is True
        assert config["_path_targets"] == [(2,)]
        if config["_path_window"] is None:
            return dict(status="COMPLETE", stop_reason=None, d_min=0, target_index=0, generator_ids=[])
        assert config["_path_window"] == {"min_length": 0, "max_length": 2, "disk_budget": 4096}
        rank = output / "rank-0"
        for side in ("forward", "reverse"):
            csr = rank / side / "1.csr"
            csr.mkdir(parents=True)
            (csr / "offsets").write_bytes(pack("<QQ", 0, 2))
            (csr / "edges").write_bytes(pack("<QIIQII", 0, 0, 0, 0, 0, 1))
        (rank / "reverse" / "0.targets").write_bytes(pack("<QQ", 0, 0))
        for length in range(3):
            (rank / f"{length}.matches").write_bytes(pack("<QQ", 0, 0))
        return path_search._agree_window_receipts([
            dict(status="COMPLETE", stop_reason=None, graph_completed_through_depth=2,
                 first_cut_length=0, last_cut_length=2, side_layer_rows=[[1, 1], [1, 1]],
                 lineage_peak_bytes=160, lineage_csr_bytes=96)
        ])

    monkeypatch.setattr(launch, "run_graph", fake_launch)
    options = dict(targets=targets, direction="bidirectional", goal_mode="window", extra_steps=2,
                   native=("mgbfs", {}, (0,), True), max_lineage_bytes=4096, lineage_cache_bytes=0)
    full = path_search.solve(graph, output=tmp_path / "full", **options)
    assert full.report["completed_through_length"] == 2
    assert full.report["nearest_witness"] == {"target_index": 1, "generator_ids": []}
    assert _records(full) == _oracle(graph, targets, 2)
    partial = path_search.solve(graph, output=tmp_path / "partial", max_paths=4, **options)
    assert partial.report["completed_through_length"] == 1
    assert partial.report["stop_reason"] == "PATH_LIMIT"
    assert len(_records(partial)) == 4

@pytest.mark.skipif(not os.environ.get("MGBFS_TEST_NATIVE_DISTRIBUTED_PATH_BINARY"),
                    reason="requires rebuilt native CUDA executable")
@pytest.mark.parametrize("bidirectional", [False, True])
def test_native_window_reuses_a_one_row_arena_across_cycle_depths(tmp_path, bidirectional):
    from multigpubfs.launch import run_graph

    graph = GraphDefinition.permutation([[0], [0]], [7])
    result_root = tmp_path / "window"
    receipt = run_graph(
        graph, result_root, devices=(0,), capacity=1, shards=1,
        executable=os.environ["MGBFS_TEST_NATIVE_DISTRIBUTED_PATH_BINARY"],
        backend="generic", autotune=False, _path_targets=[(7,)],
        _path_bidirectional=bidirectional,
        _path_window={"min_length": 0, "max_length": 8, "disk_budget": 4096},
    )
    assert receipt["status"] == "COMPLETE" and receipt["graph_completed_through_depth"] == 8
    report = {"direction": "bidirectional" if bidirectional else "forward", "lineage_cache_bytes": 128}
    found = Counter()
    path_search._read_native_window(
        result_root, receipt, 0, 8, [0], lambda: None,
        lambda target, labels: found.update([(target, labels)]), report,
    )
    assert report["completed_through_length"] == 8
    assert found == _oracle(graph, [(7,)], 8)


@pytest.mark.parametrize("modulus,state", [(8, [1, 6]), (0, [-(1 << 63), (1 << 63) - 1])])
def test_reverse_binary_ring_matrix_without_inverse_generator(modulus, state):
    from multigpubfs.path_gpu import inverse_action

    matrix = [2, 3, 1, 4]
    graph = GraphDefinition.matrix(2, 1, [(matrix, modulus)], [1, 6])
    assert not graph.inverse_closed()
    inverse = inverse_action(graph)["generators"][0]["matrix"]
    successor = graph._multiply(matrix, state, 2, 1, modulus)
    assert graph._multiply(inverse, successor, 2, 1, modulus) == state


def test_reverse_composite_modulus_without_a_unit_in_first_column():
    from multigpubfs.path_gpu import inverse_action

    matrix = [2, 3, 3, 4]
    graph = GraphDefinition.matrix(2, 1, [(matrix, 12)], [1, 6])
    assert not graph.inverse_closed()
    inverse = inverse_action(graph)["generators"][0]["matrix"]
    for x in range(12):
        for y in range(12):
            successor = graph._multiply(matrix, [x, y], 2, 1, 12)
            assert graph._multiply(inverse, successor, 2, 1, 12) == [x, y]


@pytest.mark.skipif(not os.environ.get("MGBFS_TEST_NATIVE_DISTRIBUTED_PATH_BINARY"),
                    reason="requires rebuilt native CUDA executable")
@pytest.mark.parametrize("bidirectional", [False, True])
def test_native_nearest_follows_stored_links_across_two_ranks(tmp_path, bidirectional):
    from multigpubfs.launch import run_graph

    graph = GraphDefinition.permutation([[1, 2, 3, 4, 5, 6, 0]], list(range(7)))
    near = tuple(range(4, 7)) + tuple(range(4))
    far = tuple(range(6, 7)) + tuple(range(6))
    receipt = run_graph(
        graph, tmp_path / "native", devices=(0, 1), capacity=16, shards=1,
        executable=os.environ["MGBFS_TEST_NATIVE_DISTRIBUTED_PATH_BINARY"],
        backend="generic", autotune=False, _path_targets=[far, near],
        _path_bidirectional=bidirectional,
    )
    assert receipt["status"] == "COMPLETE"
    assert receipt["target_index"] == 1
    assert receipt["d_min"] == 4
    assert receipt["generator_ids"] == [0] * 4


@pytest.mark.skipif(not os.environ.get("MGBFS_TEST_NATIVE_DISTRIBUTED_PATH_BINARY"),
                    reason="requires rebuilt native CUDA executable")
@pytest.mark.parametrize("bidirectional,include_unreachable,state_bytes", [
    (False, True, 1), (True, False, 1), (True, True, 8),
])
def test_native_nearest_keeps_full_parent_metadata(tmp_path, bidirectional, include_unreachable, state_bytes):
    from multigpubfs.launch import run_graph

    degree = 25
    graph = GraphDefinition.permutation([list(range(1, degree)) + [0]], list(range(degree)))
    goal = tuple(range(3, degree)) + (0, 1, 2)
    unreachable = (-1,) + goal[1:]
    targets = [unreachable, goal] if include_unreachable else [goal]
    receipt = run_graph(
        graph, tmp_path / "native", devices=(0, 1), capacity=32, shards=1,
        executable=os.environ["MGBFS_TEST_NATIVE_DISTRIBUTED_PATH_BINARY"],
        backend="generic", autotune=False, _path_targets=targets,
        _path_bidirectional=bidirectional,
    )
    assert receipt["status"] == "COMPLETE"
    assert receipt["native_state_bytes"] == state_bytes
    assert receipt["target_index"] == int(include_unreachable)
    assert receipt["d_min"] == 3
    assert receipt["generator_ids"] == [0, 0, 0]


@pytest.mark.skipif(not os.environ.get("MGBFS_TEST_NATIVE_DISTRIBUTED_PATH_BINARY"),
                    reason="requires rebuilt native CUDA executable and two GPUs")
@pytest.mark.parametrize("priority", [0, 1])
def test_native_forward_nearest_resolves_ties_in_request_order(tmp_path, priority):
    from multigpubfs.launch import run_graph

    moves = [[1, 0, 2], [0, 2, 1]]
    graph = GraphDefinition.permutation(moves, [0, 1, 2])
    targets = [tuple(moves[priority]), tuple(moves[1 - priority])]
    receipt = run_graph(
        graph, tmp_path / "native", devices=(0, 1), capacity=8, shards=1,
        executable=os.environ["MGBFS_TEST_NATIVE_DISTRIBUTED_PATH_BINARY"],
        backend="generic", autotune=False, _path_targets=targets,
        _path_bidirectional=False,
    )
    assert receipt["status"] == "COMPLETE"
    assert receipt["d_min"] == 1
    assert receipt["target_index"] == 0
    assert receipt["generator_ids"] == [priority]


@pytest.mark.skipif(not os.environ.get("MGBFS_TEST_NATIVE_DISTRIBUTED_PATH_BINARY"),
                    reason="requires rebuilt native CUDA executable")
@pytest.mark.parametrize("bidirectional", [False, True])
def test_native_window_byte_arena_preserves_parallel_labels(tmp_path, bidirectional):
    from multigpubfs.launch import run_graph

    degree = 25
    rotate = list(range(1, degree)) + [0]
    swap = [1, 0, *range(2, degree)]
    graph = GraphDefinition.permutation([rotate, rotate, swap], list(range(degree)))
    target = tuple(range(3, degree)) + (0, 1, 2)
    receipt = run_graph(
        graph, tmp_path / "native", devices=(0, 1), capacity=32, shards=1,
        executable=os.environ["MGBFS_TEST_NATIVE_DISTRIBUTED_PATH_BINARY"],
        backend="generic", autotune=False, _path_targets=[target],
        _path_bidirectional=bidirectional,
        _path_window={"min_length": 3, "max_length": 3, "disk_budget": 16384},
    )
    assert receipt["status"] == "COMPLETE"
    assert all(rank["native_state_bytes"] == 1 for rank in receipt["ranks"])
    report = {"direction": "bidirectional" if bidirectional else "forward", "lineage_cache_bytes": 128}
    found = Counter()
    path_search._read_native_window(
        tmp_path / "native", receipt, 3, 3, [0], lambda: None,
        lambda index, labels: found.update([(index, labels)]), report,
    )
    assert report["completed_through_length"] == 3
    assert found == _oracle(graph, [target], 3)


@pytest.mark.skipif(
    sys.platform != "linux" or os.environ.get("MGBFS_TEST_LARGE_NATIVE_WINDOW") != "1"
    or not os.environ.get("MGBFS_TEST_NATIVE_DISTRIBUTED_PATH_BINARY"),
    reason="requires two CUDA GPUs and disk space for the native CSR acceptance workload",
)
def test_native_forward_window_disk_graph_exceeds_rank_zero_ram_budget(tmp_path, record_property):
    from math import comb
    from resource import RUSAGE_SELF, getrusage
    import pyarrow as arrow
    import pyarrow.parquet as pq
    from multigpubfs.launch import run_graph

    # The cycle can only advance by generator zero. Independent involutions
    # generate a large exact-depth graph without more words reaching the goal.
    switches, length = 17, 25
    cycle = length + 1
    start = list(range(cycle + 2 * switches))
    turn = start.copy()
    turn[:cycle] = list(range(1, cycle)) + [0]
    generators = [turn]
    for index in range(cycle, len(start), 2):
        move = start.copy()
        move[index], move[index + 1] = move[index + 1], move[index]
        generators.append(move)
    target = tuple([length] + list(range(length)) + start[cycle:])
    graph = GraphDefinition.permutation(generators, start)
    receipt = run_graph(
        graph, tmp_path / "native", devices=(0, 1), capacity=1 << 21, shards=1,
        executable=os.environ["MGBFS_TEST_NATIVE_DISTRIBUTED_PATH_BINARY"],
        backend="generic", autotune=False, _path_targets=[target],
        _path_window={"min_length": 0, "max_length": length, "disk_budget": 8 << 30},
    )
    assert receipt["status"] == "COMPLETE"
    expected_rows = [
        sum(comb(switches, bits) * (1 + (depth - bits) // 2)
            for bits in range(min(depth, switches) + 1))
        for depth in range(length + 1)
    ]
    actual_rows = [sum(counts) for counts in zip(
        *(rank["layer_rows"] for rank in receipt["ranks"]), strict=True)]
    assert actual_rows == expected_rows

    report = {"direction": "forward", "lineage_cache_bytes": 8 << 20}
    writer = path_search._ParquetPaths(tmp_path, None, None, lambda: None, arrow, pq)
    try:
        path_search._read_native_window(
            tmp_path / "native", receipt, length, length, [0], lambda: None,
            writer.add, report, flush=writer.flush,
        )
    except BaseException:
        writer.abort()
        raise
    artifact = writer.finish()
    assert report["completed_through_length"] == length
    found = pq.read_table(tmp_path / artifact["path_file"]).to_pylist()
    assert found == [{"target_index": 0, "length": length, "generator_ids": [0] * length}]
    ram_budget = 1280 << 20
    assert report["lineage_committed_csr_bytes"] > 2 * ram_budget
    assert report["lineage_cache_peak_bytes"] <= report["lineage_cache_bytes"]
    assert 0 < report["native_process_peak_rss_bytes_by_rank"][0] < ram_budget
    reader_peak = getrusage(RUSAGE_SELF).ru_maxrss * 1024
    assert 0 < reader_peak < ram_budget
    for name, value in (
        ("rank_zero_ram_budget_bytes", ram_budget),
        ("rank_zero_peak_rss_bytes", report["native_process_peak_rss_bytes_by_rank"][0]),
        ("reader_peak_rss_bytes", reader_peak),
        ("committed_csr_bytes", report["lineage_committed_csr_bytes"]),
        ("lineage_peak_bytes", report["lineage_peak_bytes"]),
        ("cache_peak_bytes", report["lineage_cache_peak_bytes"]),
        ("completed_through_length", report["completed_through_length"]),
        ("verified_route_count", len(found)),
        ("parquet_bytes", artifact["path_bytes"]),
    ):
        record_property(name, value)


def test_native_lineage_rejects_offsets_outside_committed_edges(tmp_path):
    from struct import pack

    (tmp_path / "offsets").write_bytes(pack("<QQQ", 0, 3, 2))
    (tmp_path / "edges").write_bytes(pack("<QIIQII", 0, 0, 0, 0, 0, 1))
    links = path_lineage.DiskLinks.from_native_owner(tmp_path, path_lineage._Blocks(32), 2)
    for row in (0, 1):
        with pytest.raises(ValueError, match="PATH_LINEAGE_EDGE_BOUNDS"):
            links.bounds(row)


def test_native_walk_rejects_parent_outside_committed_roots(tmp_path):
    from struct import pack

    (tmp_path / "offsets").write_bytes(pack("<QQ", 0, 1))
    (tmp_path / "edges").write_bytes(pack("<QII", 0, 1, 0))
    links = path_lineage.DiskLinks.from_native_owner(tmp_path, path_lineage._Blocks(32), 1)
    history = [path_search.Layer([], []), path_search.Layer([], [links])]
    with pytest.raises(RuntimeError, match="NATIVE_WINDOW_ROOT_BOUNDS"):
        list(path_search._walks(history, 0, 0, lambda: None, root_counts=[1, 0]))


def test_native_lineage_rejects_missing_predecessors(tmp_path):
    from struct import pack

    (tmp_path / "offsets").write_bytes(pack("<QQQ", 0, 0, 2))
    (tmp_path / "edges").write_bytes(pack("<QIIQII", 0, 0, 0, 0, 0, 1))
    links = path_lineage.DiskLinks.from_native_owner(tmp_path, path_lineage._Blocks(32), 2)
    with pytest.raises(ValueError, match="PATH_LINEAGE_EDGE_BOUNDS"):
        links.bounds(0)


def test_native_lineage_rejects_unreferenced_leading_edge(tmp_path):
    from struct import pack

    (tmp_path / "offsets").write_bytes(pack("<QQ", 1, 2))
    (tmp_path / "edges").write_bytes(pack("<QIIQII", 0, 0, 0, 0, 0, 1))
    with pytest.raises(ValueError, match="PATH_LINEAGE_NATIVE_SIZE"):
        path_lineage.DiskLinks.from_native_owner(tmp_path, path_lineage._Blocks(32), 1)


def test_native_terminal_reads_share_small_lineage_cache(tmp_path):
    from multigpubfs.path_lineage import _Blocks

    left, right = tmp_path / "left.targets", tmp_path / "right.matches"
    left.write_bytes(b"".join(path_search._TERMINAL.pack(i, i + 1) for i in range(9)))
    right.write_bytes(path_search._TERMINAL.pack(5, 7))
    cache = _Blocks(63)
    rows = path_search._native_terminal_rows(left, cache)
    for i in range(9):
        assert next(rows) == (i, i + 1)
        assert list(path_search._native_terminal_rows(right, cache)) == [(5, 7)]
    assert 0 < cache.peak <= 63
    assert cache.used == sum(map(len, cache.cached.values()))
    right.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="NATIVE_WINDOW_TERMINAL_SIZE"):
        list(path_search._native_terminal_rows(right, cache))


def test_native_lineage_cache_bounds_short_file_entries(tmp_path):
    from multigpubfs.path_lineage import _Blocks

    cache = _Blocks(64 << 10, open_files=2)
    for i in range(12):
        path = tmp_path / f"{i}.targets"
        path.write_bytes(path_search._TERMINAL.pack(i, i + 1))
        assert cache.unpack(path, 0, path_search._TERMINAL) == (i, i + 1)
        assert len(cache.cached) == 1
    cache.close()
    assert cache.used == 0
    assert not cache.cached


def test_native_csr_file_handle_cache_evicts_and_closes(tmp_path):
    from multigpubfs.path_lineage import _Blocks

    cache = _Blocks(0, open_files=2)
    files = [tmp_path / f"{index}.targets" for index in range(3)]
    try:
        for index, path in enumerate(files):
            path.write_bytes(path_search._TERMINAL.pack(index, index + 1))
            assert cache.unpack(path, 0, path_search._TERMINAL) == (index, index + 1)
            if not index:
                first_stream = cache.streams[path]
            assert len(cache.streams) <= 2
        assert first_stream.closed
        live_streams = list(cache.streams.values())
        assert cache.peak == 0
    finally:
        cache.close()
    assert all(stream.closed for stream in live_streams)


def test_maxmemory_window_reclaims_pending_word_budget(tmp_path):
    arrow = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    limit = 40 << 10
    writer = path_search._ParquetPaths(tmp_path, None, limit, lambda: None,
                                      arrow, pq, separate_lengths=True)
    # 136 KiB by logical admission. Distinct labelled words share a long prefix.
    words = [[0] * 56 + [(k >> i) & 1 for i in range(8)] for k in range(256)]
    for word in words:
        writer.add(0, word)
    artifact = writer.finish()
    assert artifact["path_bytes"] <= limit
    assert pq.read_table(tmp_path / artifact["path_file"])["generator_ids"].to_pylist() == words


def test_output_limit_is_reported_when_empty_parquet_cannot_fit(tmp_path):
    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    result = path_search.solve(
        graph, targets=[(2, 3)], devices=(0,), output=tmp_path, max_output_bytes=1,
        _native_receipt={"status": "UNREACHABLE", "stop_reason": None,
                         "d_min": None, "target_index": None, "generator_ids": []},
    )
    assert result.status == "INCOMPLETE"
    assert result.report["stop_reason"] == "OUTPUT_LIMIT"
    assert result.report["completed_through_length"] is None
    assert result.report["path_count"] == 0
    assert not (tmp_path / "paths.parquet").exists()


def test_native_window_parquet_parts_preserve_prefix_on_footer_limit(tmp_path, monkeypatch):
    from struct import pack
    from multigpubfs import launch
    import pyarrow.parquet as pq

    graph = GraphDefinition.permutation([[0]], [7])

    def native(graph, output, **options):
        if options["_path_window"] is None:
            return dict(status="COMPLETE", stop_reason=None, d_min=0, target_index=0, generator_ids=[])
        rank = output / "rank-0"
        rank.mkdir(parents=True)
        for depth in range(5):
            (rank / f"{depth}.targets").write_bytes(pack("<QQ", 0, 0))
            if depth:
                csr = rank / f"{depth}.csr"
                csr.mkdir()
                (csr / "offsets").write_bytes(pack("<QQ", 0, 1))
                (csr / "edges").write_bytes(pack("<QII", 0, 0, 0))
        return path_search._agree_window_receipts([
            dict(status="COMPLETE", stop_reason=None, graph_completed_through_depth=4,
                 layer_rows=[1] * 5, lineage_peak_bytes=208, lineage_csr_bytes=128),
        ], max_length=4)

    monkeypatch.setattr(launch, "run_graph", native)
    monkeypatch.setattr(path_search, "_PATH_ROW_GROUPS_PER_PART", 2)
    rejected_lengths = []
    commit_part = path_search._ParquetPaths._commit_part

    def note_rejection(writer):
        committed = commit_part(writer)
        if not committed:
            rejected_lengths.append(writer.dropped_from_length)
        return committed

    monkeypatch.setattr(path_search._ParquetPaths, "_commit_part", note_rejection)
    options = dict(targets=[(7,)], goal_mode="window", extra_steps=4, native=("mgbfs", {}, (0,), True))

    def verify(result, parts, last_length):
        words = [row["generator_ids"] for row in result.iter_paths()]
        assert words == [[0] * depth for depth in range(last_length + 1)]
        assert result.report["path_parts"] == parts and "path_file" not in result.report
        assert result.report["completed_through_length"] == last_length
        assert result.report["path_count"] == len(words)
        assert result.report["counts"] == [{"length": i, "count": 1} for i in range(len(words))]
        files = [result.output / f"path-parts/part-{index:012d}.parquet" for index in range(parts)]
        for file in files:
            with pq.ParquetFile(file) as reader:
                assert 1 <= reader.metadata.num_row_groups <= 2
        assert result.report["path_bytes"] == sum(file.stat().st_size for file in files)
        digest = sha256(b"".join(sha256(file.read_bytes()).digest() for file in files))
        assert result.report["path_sha256"] == digest.hexdigest()
        assert sorted(file.name for file in files[0].parent.iterdir()) == [file.name for file in files]
        assert not (result.output / ".path-parts.tmp").exists()

    full = path_search.solve(graph, output=tmp_path / "full", **options)
    assert full.status == "COMPLETE"
    verify(full, 3, 4)
    byte_limit = full.report["path_bytes"] - 1
    limited = path_search.solve(graph, output=tmp_path / "limited", max_output_bytes=byte_limit, **options)
    assert limited.status == "INCOMPLETE" and limited.report["stop_reason"] == "OUTPUT_LIMIT"
    assert rejected_lengths == [4]
    verify(limited, 2, 3)


@pytest.mark.parametrize("relay_started", [False, True])
def test_native_window_timeout_keeps_nearest_proof_and_separates_coverage(tmp_path, relay_started):
    pytest.importorskip("pyarrow")
    from time import perf_counter

    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    nearest = dict(status="COMPLETE", stop_reason=None, d_min=1, target_index=0,
                   generator_ids=[0], search_confirmed_through_depth=1)
    receipt = None
    if relay_started:
        receipt = dict(status="INCOMPLETE", stop_reason="TIME_LIMIT",
                       graph_completed_through_depth=0, native_graph_completed_through_depth=3,
                       ranks=[dict(layer_rows=[1, 1, 1, 1], lineage_peak_bytes=256,
                                   lineage_csr_bytes=128)])
    result = path_search.solve(
        graph, targets=[[1, 0]], goal_mode="window", extra_steps=2, output=tmp_path,
        devices=("rank:0", "rank:1"), max_seconds=1, _started=perf_counter() - 2,
        _native_window_data=(nearest, receipt, tmp_path, "TIME_LIMIT"),
    )
    report = result.report
    assert report["status"] == "INCOMPLETE" and report["stop_reason"] == "TIME_LIMIT"
    assert report["d_min"] == 1 and report["max_length"] == 3
    assert report["nearest_witness"] == {"target_index": 0, "generator_ids": [0]}
    assert report["completed_through_length"] is None
    assert list(result.iter_paths()) == []
    if relay_started:
        assert report["window_graph_completed_through_length"] == 3
        assert report["window_lineage_available_through_length"] == 0
