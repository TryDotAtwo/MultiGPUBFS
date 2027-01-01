"""Physical acceptance of rank reuse after compact-transport resource limits."""

from itertools import combinations, permutations
import json
from math import comb
import os
import socket
import time

import pytest

from multigpubfs import GraphDefinition, open_session
from multigpubfs.generic_session import persistent_graph_workers
from multigpubfs.gpu_memory import sample_local_peak
from multigpubfs.launch import run_graph
from multigpubfs.native_distribution import native_runtime
from multigpubfs.traversal_receipt import iter_archived_states


@pytest.mark.skipif(
    not os.environ.get("MGBFS_TEST_NATIVE_COMPACT_BINARY"),
    reason="requires a rebuilt native CUDA executable and one GPU",
)
def test_singleton_direct_xor_archive_decodes_the_exact_compressed_domain(tmp_path):
    from multigpubfs.host_memory import STATE_ARCHIVE_DISK_ENV, archive_finalization_reserve

    start = list(range(32, 44))
    moves = []
    for left in range(2, len(start), 2):
        move = list(range(len(start)))
        move[0], move[1] = 1, 0
        move[left], move[left + 1] = left + 1, left
        moves.append(move)
    graph = GraphDefinition.permutation(moves, start)
    expected = list(graph.exact_layers(32))
    executable, env = native_runtime(os.environ["MGBFS_TEST_NATIVE_COMPACT_BINARY"])
    env.update(MGBFS_DENSE_LOCAL_DIRECT_RANK="1", MGBFS_DENSE_PRODUCT_RANK="1",
               MGBFS_DENSE_ADJACENT_RANK="0", MGBFS_DENSE_XOR_SPAN="1")
    options = dict(devices=(0,), shards=1, executable=executable, autotune=False,
                   memory_backend="permutation_bitmap", segment_strategy="atomic",
                   bitmap_frontier="dense", bitmap_owner_layout="cyclic",
                   bitmap_pack4=False, save_all_states=True)
    with persistent_graph_workers():
        for name, quota, complete in (
            ("limited", archive_finalization_reserve(len(start)) + 400, False),
            ("full", archive_finalization_reserve(len(start)) + (1 << 20), True),
        ):
            output = tmp_path / name
            report = run_graph(graph, output, _native_env={**env, STATE_ARCHIVE_DISK_ENV: str(quota)}, **options)
            rank, = report["segment_memory_by_rank"]
            assert rank["bitmap_domain"] == 32 and rank["dense_local_direct_action"] == "product"
            assert rank["dense_rank_domain_exhausted"] is complete
            assert rank["packet_transport"] is None and rank["remote_records_sent"] == 0
            archive = report["state_archive"]
            assert archive["completed_through_depth"] == (len(expected) - 1 if complete else 0)
            assert report["status"] == ("COMPLETE" if complete else "INCOMPLETE")
            if not complete:
                assert report["reason"] == "STATE_ARCHIVE_DISK_BUDGET"
            for depth, layer in enumerate(expected[:archive["completed_through_depth"] + 1]):
                assert sorted(map(tuple, iter_archived_states(output, archive, depth))) == sorted(map(tuple, layer))


@pytest.mark.skipif(
    not os.environ.get("MGBFS_TEST_NATIVE_COMPACT_BINARY"),
    reason="requires rebuilt native CUDA executable and two GPUs",
)
def test_exact_cold_history_keeps_directed_layers_and_stops_at_disk_limit(tmp_path, monkeypatch):
    from multigpubfs.host_memory import STATE_ARCHIVE_DISK_ENV, archive_finalization_reserve

    executable = os.environ["MGBFS_TEST_NATIVE_COMPACT_BINARY"]
    graph = GraphDefinition.matrix(2, 1, [([1, 1, 0, 1], 257), ([1, 7, 0, 1], 257)], [0, 1])
    expected = list(graph.exact_layers(257))
    disk = tmp_path / "visited"
    disk.mkdir()
    options = dict(shards=2, batch=16, queue_capacity=32, segment_rows=32)
    monkeypatch.setenv("MGBFS_SEGMENT_HISTORY_DIRECTORY", str(disk))
    monkeypatch.setenv("MGBFS_SEGMENT_HISTORY_RAM_BYTES", str(1 << 20))
    with open_session(devices=(0, 1), executable=executable) as session:
        pids = None
        archive_reserve = archive_finalization_reserve(graph.state_elements)
        for case, limit, archive_budget in (
            ("history-stop", 1, None),
            ("archive-stop", 1 << 20, archive_reserve + 512),
            ("complete", 1 << 20, archive_reserve + (1 << 20)),
        ):
            monkeypatch.setenv("MGBFS_SEGMENT_HISTORY_DISK_BYTES", str(limit))
            if archive_budget is None:
                monkeypatch.delenv(STATE_ARCHIVE_DISK_ENV, raising=False)
            else:
                monkeypatch.setenv(STATE_ARCHIVE_DISK_ENV, str(archive_budget))
            output = tmp_path / case
            result = session.bfs(graph, output=output, preset="maxmemory", native_options=options,
                                 save_all_states=True)
            report = result.report
            actual = report["layer_sizes"]
            assert actual == list(map(len, expected[:len(actual)]))
            archived = report["state_archive"]["completed_through_depth"] + 1
            for depth in range(archived):
                states = list(iter_archived_states(output, report["state_archive"], depth))
                assert sorted(map(tuple, states)) == sorted(map(tuple, expected[depth]))
            ranks = report["segment_memory_by_rank"]
            assert len(ranks) == 2 and all(rank["banks"] == 3 for rank in ranks)
            assert all(plan["history_layers"] == 3 for plan in report["rank_plans"])
            assert all(rank.get("state_archive_disk_budget_bytes") == archive_budget for rank in ranks)
            if case == "history-stop":
                assert archived == len(actual)
                assert report["status"] == "INCOMPLETE" and actual == list(map(len, expected[:3]))
                assert any(
                    (rank["resource_detail"] or {}).get("detail") == "EXACT_HISTORY_DISK_LIMIT"
                    for rank in ranks
                )
                pids = report["rank_worker_pids"]
            elif case == "archive-stop":
                assert report["status"] == "INCOMPLETE" and report["reason"] == "STATE_ARCHIVE_DISK_BUDGET"
                assert archived == len(actual) - 1 == report["state_archive_failed_depth"]
                assert report["rank_worker_pids"] == pids
            else:
                assert report["status"] == "COMPLETE" and len(actual) == len(expected)
                assert archived == len(actual)
                assert report["rank_worker_pids"] == pids
                assert sum(rank["exact_cold_history"]["rows"] for rank in ranks) > 0
            assert not list(disk.iterdir())


@pytest.mark.skipif(
    not os.environ.get("MGBFS_TEST_NATIVE_COMPACT_BINARY"),
    reason="requires rebuilt native CUDA executable and two GPUs",
)
@pytest.mark.parametrize("world",[2,3,5])
def test_adaptive_rank_prefilter_preserves_exact_layers_and_removes_only_remote_rows(tmp_path, record_property,world):
    if world>int(os.environ.get("MGBFS_TEST_NATIVE_COMPACT_MAX_WORLD","2")):
        pytest.skip("requested physical rank count is not provisioned")
    devices=tuple(range(world))
    executable, env = native_runtime(os.environ["MGBFS_TEST_NATIVE_COMPACT_BINARY"])
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        env["MGBFS_SEGMENT_PACKET_CONTROL_ADDR"] = f"127.0.0.1:{reserve.getsockname()[1]}"
    env.update(MGBFS_DENSE_PRODUCT_RANK="1", MGBFS_DENSE_ADJACENT_RANK="0", MGBFS_DENSE_XOR_PULL="0")
    components, width = 4, 4
    start = list(range(components * width))
    generators = []
    for base in range(0, len(start), width):
        for left, right in combinations(range(base, base + width), 2):
            move = start.copy()
            move[left], move[right] = move[right], move[left]
            generators.append(move)
    graph = GraphDefinition.permutation(generators, start)
    warm_graph = GraphDefinition.permutation(generators[:12], start)
    options = dict(devices=devices, shards=1, _batch=512, queue_capacity=16384,
                   executable=executable, autotune=False, memory_backend="permutation_bitmap",
                   segment_strategy="atomic", bitmap_frontier="dense", bitmap_owner_layout="cyclic",
                   bitmap_pack4=True, save_all_states=True)

    def distance(order):
        unseen = set(range(width))
        cycles = 0
        while unseen:
            cycles += 1
            index = min(unseen)
            while index in unseen:
                unseen.remove(index)
                index = order[index]
        return width - cycles

    digits = {order: (digit, distance(order)) for digit, order in enumerate(permutations(range(width)))}
    total = len(digits) ** components
    receipts = []
    with persistent_graph_workers():
        for policy in ("off", "auto"):
            output = tmp_path / policy
            arm_env = dict(env, MGBFS_SEGMENT_DENSE_RANK_PREFILTER="0" if policy == "off" else policy)
            warm = run_graph(warm_graph, tmp_path / (output.name + "-warm"), _native_env=arm_env, **options)
            assert warm["status"] == "COMPLETE"
            started = time.monotonic()
            with sample_local_peak(devices, arm_env) as peak:
                report = run_graph(graph, output, _native_env=arm_env, **options)
            elapsed = time.monotonic() - started
            assert report["status"] == "COMPLETE"
            assert len(report["rank_worker_pids"]) == world and report["rank_worker_pids"] == warm["rank_worker_pids"]
            assert len(report["layer_sizes"]) == components * (width - 1) + 1
            ranks = report["segment_memory_by_rank"]
            packets = [rank["packet_transport"] for rank in ranks]
            assert len(packets) == world
            assert all(packet["mixed_rank_action"] for packet in packets)
            assert all(rank["dense_rank_domain_exhausted"] for rank in ranks)
            assert all(packet["rank_prefilter_policy"] == policy for packet in packets)
            adaptive = [packet["rank_prefilter_auto"] for packet in packets]
            if policy == "auto":
                assert any(rank["trial_attempts"] > 0 for rank in adaptive)
                if world>=3 and all(packet.get("rank_prefilter_evidence_model")=="sampled-peer-v2" for packet in packets):
                    assert sum(packet["rank_prefilter_peer_sampled_waves"] for packet in packets)>0
                    assert sum(packet["rank_prefilter_peer_sampled_removed"] for packet in packets)>0
            attempted = sum(packet["rank_route_candidates"] for packet in packets)
            removed = sum(packet["rank_prefilter_removed_remote_rows"] for packet in packets)
            sent = sum(rank["remote_records_sent"] for rank in ranks)
            receipts.append((attempted, removed, sent))
            native_seconds = report["bfs_seconds"]
            record_property(output.name, json.dumps(dict(
                native_seconds=native_seconds, wall_seconds=elapsed, states_per_second=total / native_seconds,
                attempted=attempted, removed=removed, sent=sent, gpu_memory=peak, adaptive=adaptive,
            ), sort_keys=True))

            visited = bytearray(total)
            for depth, count in enumerate(report["layer_sizes"]):
                states = 0
                for state in iter_archived_states(output, report["state_archive"], depth):
                    state_id, state_distance = 0, 0
                    for base in range(0, len(start), width):
                        digit, steps = digits[tuple(value - base for value in state[base:base + width])]
                        state_id = state_id * len(digits) + digit
                        state_distance += steps
                    assert state_distance == depth
                    assert not visited[state_id]
                    visited[state_id] = 1
                    states += 1
                assert states == count
            assert sum(visited) == total

    control, filtered = receipts
    final_component_states = sum(steps == width - 1 for _, steps in digits.values())
    expanded = total - final_component_states ** components
    assert control[0] == filtered[0] == expanded * len(generators)
    assert control[1] == 0
    assert control[2] == filtered[2] + filtered[1]


@pytest.mark.skipif(
    not os.environ.get("MGBFS_TEST_NATIVE_COMPACT_BINARY"),
    reason="requires rebuilt native CUDA executable and two GPUs",
)
def test_dense_pull_reuses_workspace_across_exact_layer_switches(tmp_path):
    executable, env = native_runtime(os.environ["MGBFS_TEST_NATIVE_COMPACT_BINARY"])
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        env["MGBFS_SEGMENT_PACKET_CONTROL_ADDR"] = f"127.0.0.1:{reserve.getsockname()[1]}"
    env.update(MGBFS_DENSE_PRODUCT_RANK="1", MGBFS_DENSE_ADJACENT_RANK="0",
               MGBFS_DENSE_XOR_PULL="auto", MGBFS_DENSE_XOR_PULL_SPARSE_EXCHANGE="1",
               MGBFS_SEGMENT_DENSE_RANK_PREFILTER="0", MGBFS_BITMAP_DENSE_ACTIVE_INDEX="0")
    bits = 16
    start = list(range(2 * bits))
    generators = []
    for left in range(0, len(start), 2):
        move = start.copy()
        move[left:left + 2] = [left + 1, left]
        generators.append(move)
    graph = GraphDefinition.permutation(generators, start)
    expected = [comb(bits, depth) for depth in range(bits + 1)]
    options = dict(devices=(0, 1), shards=1, _batch=512, queue_capacity=16384,
                   executable=executable, autotune=False, memory_backend="permutation_bitmap",
                   segment_strategy="atomic", bitmap_frontier="dense", bitmap_owner_layout="cyclic",
                   bitmap_pack4=False, _native_env=env)
    with persistent_graph_workers():
        prefix = run_graph(graph, tmp_path / "stopped", _profile_layers=8, **options)
        complete = run_graph(graph, tmp_path / "complete", **options)
    assert prefix["status"] == "INCOMPLETE" and prefix["reason"] == "PROFILE_LAYER_LIMIT"
    assert prefix["layer_sizes"] == expected[:9]
    assert complete["status"] == "COMPLETE" and complete["layer_sizes"] == expected
    assert complete["rank_worker_pids"] == prefix["rank_worker_pids"]
    terminal = [value ^ 1 for value in start]
    previous = []
    for left in range(0, len(start), 2):
        state = terminal.copy()
        state[left:left + 2] = start[left:left + 2]
        previous.append(state)
    committed = json.loads((tmp_path / "complete" / "states.json").read_text())
    assert committed["current"] == [terminal]
    assert sorted(committed["previous_small"]) == sorted(previous)
    for report, layers in ((prefix, 1), (complete, 3)):
        ranks = report["segment_memory_by_rank"]
        assert len(ranks) == 2
        for rank in ranks:
            assert rank["dense_pull_action"] == "xor"
            assert rank["dense_first_pull_depth"] == 7
            assert rank["dense_pull_layers"] == layers
            assert rank["dense_pull_workspace_reused_layers"] == layers - 1
            assert rank["frontier_tile_index"]["capacity_tiles"] == 0
            assert rank["dense_pull_frontier_clear_bytes_avoided"] == layers * rank["bitmap_bytes"]


@pytest.mark.skipif(
    not os.environ.get("MGBFS_TEST_NATIVE_COMPACT_BINARY"),
    reason="requires rebuilt native CUDA executable and two GPUs",
)
def test_dense_grouped_prefix_preserves_exact_layers_and_shrinks_index(tmp_path, record_property):
    executable, env = native_runtime(os.environ["MGBFS_TEST_NATIVE_COMPACT_BINARY"])
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        env["MGBFS_SEGMENT_PACKET_CONTROL_ADDR"] = f"127.0.0.1:{reserve.getsockname()[1]}"
    env.update(MGBFS_DENSE_ADJACENT_RANK="1", MGBFS_DENSE_PRODUCT_RANK="0",
               MGBFS_SEGMENT_DENSE_RANK_PREFILTER="0", MGBFS_BITMAP_DENSE_ACTIVE_INDEX="1")
    width = 9
    start = list(range(width))
    generators = []
    expected = [1]
    for right in range(1, width):
        move = start.copy()
        move[right - 1], move[right] = move[right], move[right - 1]
        generators.append(move)
        # Inserting the new largest symbol gives every possible number of
        # added inversions exactly once.
        next_counts = [0] * (len(expected) + right)
        for depth, count in enumerate(expected):
            for added in range(right + 1):
                next_counts[depth + added] += count
        expected = next_counts
    graph = GraphDefinition.permutation(generators, start)
    options = dict(devices=(0, 1), shards=1, _batch=512, queue_capacity=16384,
                   executable=executable, autotune=False, memory_backend="permutation_bitmap",
                   segment_strategy="atomic", bitmap_frontier="dense", bitmap_owner_layout="cyclic",
                   bitmap_pack4=True, save_all_states=True)
    allocated = []
    with persistent_graph_workers():
        for layout in ("flat", "grouped"):
            output = tmp_path / layout
            arm_env = dict(env, MGBFS_BITMAP_DENSE_PREFIX=layout)
            warm = run_graph(graph, tmp_path / (layout + "-warm"), _profile_layers=2,
                             _native_env=arm_env, **options)
            assert warm["layer_sizes"] == expected[:3]
            started = time.monotonic()
            with sample_local_peak((0, 1), arm_env) as peak:
                report = run_graph(graph, output, _native_env=arm_env, **options)
            elapsed = time.monotonic() - started
            assert report["status"] == "COMPLETE"
            assert report["rank_worker_pids"] == warm["rank_worker_pids"]
            assert report["layer_sizes"] == expected
            ranks = report["segment_memory_by_rank"]
            assert len(ranks) == 2 and all(rank["packet_transport"]["adjacent_rank_action"] for rank in ranks)
            indexes = [rank["frontier_tile_index"] for rank in ranks]
            assert all(index["prefix_layout"] == layout for index in indexes)
            assert all(index["sparse_layers"] > 0 and index["sequential_layers"] > 0 for index in indexes)
            allocated.append([index["prefix_bytes"] for index in indexes])
            seconds = report["bfs_seconds"]
            record_property(layout, json.dumps(dict(
                native_seconds=seconds, wall_seconds=elapsed, states_per_second=sum(expected) / seconds,
                indexes=indexes, gpu_memory=peak,
            ), sort_keys=True))

            seen = set()
            for depth, count in enumerate(expected):
                size_before = len(seen)
                for state in iter_archived_states(output, report["state_archive"], depth):
                    state = tuple(state)
                    assert sorted(state) == start
                    assert sum(state[i] > state[j] for i in range(width) for j in range(i + 1, width)) == depth
                    assert state not in seen
                    seen.add(state)
                assert len(seen) - size_before == count
            assert len(seen) == sum(expected)

    assert all(0 < grouped < flat for flat, grouped in zip(*allocated))


@pytest.mark.skipif(
    not os.environ.get("MGBFS_TEST_NATIVE_COMPACT_BINARY"),
    reason="requires rebuilt native CUDA executable and two GPUs",
)
def test_dense_multiset_suffix_matches_cyclic_exact_layers(tmp_path, record_property):
    executable, env = native_runtime(os.environ["MGBFS_TEST_NATIVE_COMPACT_BINARY"])
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        env["MGBFS_SEGMENT_PACKET_CONTROL_ADDR"] = f"127.0.0.1:{reserve.getsockname()[1]}"
    env.update(MGBFS_DENSE_ADJACENT_RANK="0", MGBFS_DENSE_PRODUCT_RANK="0")
    start = [4, 0, 1, 2, 3, 4, 0, 1, 2, 3]
    generators = []
    for left in range(len(start) - 1):
        move = list(range(len(start)))
        move[left], move[left + 1] = move[left + 1], move[left]
        generators.append(move)
    graph = GraphDefinition.permutation(generators, start)
    domain = 113_400  # 10! / (2!)^5
    expected = [set(map(tuple, layer)) for layer in graph.exact_layers(domain)]
    counts = list(map(len, expected))
    assert sum(counts) == domain
    options = dict(devices=(0, 1), shards=1, _batch=512, queue_capacity=8192,
                   executable=executable, autotune=False, memory_backend="permutation_bitmap",
                   transport="compact", segment_strategy="atomic", bitmap_frontier="dense",
                   bitmap_pack4=True, save_all_states=True)
    with persistent_graph_workers():
        for name, layout in (("cyclic", "cyclic"), ("suffix", {"suffix_length": 2})):
            exposed = dict(options, bitmap_owner_layout=layout, _native_env=env)
            warm = run_graph(graph, tmp_path / (name + "-warm"), _profile_layers=2, **exposed)
            assert warm["layer_sizes"] == counts[:3]
            output = tmp_path / name
            started = time.monotonic()
            with sample_local_peak((0, 1), env) as peak:
                report = run_graph(graph, output, **exposed)
            elapsed = time.monotonic() - started
            assert report["status"] == "COMPLETE"
            assert report["rank_worker_pids"] == warm["rank_worker_pids"]
            assert report["layer_sizes"] == counts
            ranks = report["segment_memory_by_rank"]
            assert len(ranks) == 2 and all(rank["bitmap_domain"] == domain for rank in ranks)
            if name == "suffix":
                assert all(rank["bitmap_owner_layout"] == "suffix-interval"
                           and rank["bitmap_owner_suffix"] == 2 for rank in ranks)
            for depth, reference in enumerate(expected):
                archived = list(map(tuple, iter_archived_states(output, report["state_archive"], depth)))
                assert len(archived) == len(reference) and set(archived) == reference
            record_property(name, json.dumps(dict(
                native_seconds=report["bfs_seconds"], wall_seconds=elapsed,
                remote_rows=sum(rank["remote_records_sent"] for rank in ranks), gpu_memory=peak,
            ), sort_keys=True))


@pytest.mark.skipif(
    not os.environ.get("MGBFS_TEST_NATIVE_COMPACT_BINARY"),
    reason="requires rebuilt native CUDA executable and two GPUs",
)
def test_compact_resource_limit_preserves_prefix_and_allows_next_request(tmp_path):
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        address = f"127.0.0.1:{reserve.getsockname()[1]}"
    executable, env = native_runtime(os.environ["MGBFS_TEST_NATIVE_COMPACT_BINARY"])
    env["MGBFS_SEGMENT_PACKET_CONTROL_ADDR"] = address
    options = dict(
        devices=(0, 1), shards=2, autotune=False,
        executable=executable,
        memory_backend="segmented24", segment_rows=16, queue_capacity=128,
        _native_env=env,
    )
    graph = GraphDefinition.permutation(
        [[1, 0, 2, 3], [0, 2, 1, 3], [0, 1, 3, 2]], [0, 1, 2, 3],
    )
    expected = graph.exact_layers(24)
    with persistent_graph_workers() as pool:
        partial_dir = tmp_path / "partial"
        partial = run_graph(graph, partial_dir, capacity=1, **options)
        assert partial["status"] == "INCOMPLETE" and partial["reason"] == "RESOURCE_10"
        depth = len(partial["layer_sizes"]) - 1
        assert partial["layer_sizes"] == [len(layer) for layer in expected[:depth + 1]]
        committed = json.loads((partial_dir / "states.json").read_text())
        assert sorted(committed["current"]) == expected[depth]
        assert all(rank["packet_transport"] for rank in partial["segment_memory_by_rank"])
        workers = [worker.process.pid for worker in pool.workers]
        assert len(workers) == 2

        full_dir = tmp_path / "full"
        complete = run_graph(graph, full_dir, capacity=32, **options)
        assert complete["status"] == "COMPLETE"
        assert complete["layer_sizes"] == [len(layer) for layer in expected]
        for rank in complete["segment_memory_by_rank"]:
            sync = rank["global_sync"]
            assert sync["nccl_reduce_votes"] == 1
            assert sync["nccl_round_gathers"] == 0
            # Includes the last attempted layer, which has no new states.
            assert sync["nccl_layer_count_gathers"] == len(expected)
            assert sync["packet_hub_layer_commits"] == len(expected)
            assert sync["legacy_chunk_votes"] == 0
            assert sync["legacy_chunk_count_exchanges"] == 0
        committed = json.loads((full_dir / "states.json").read_text())
        assert sorted(committed["current"]) == expected[-1]
        assert sorted(committed["previous_small"]) == expected[-2]
        assert workers == [worker.process.pid for worker in pool.workers]

        limited_dir = tmp_path / "limited"
        limited = run_graph(graph, limited_dir, capacity=32, _profile_layers=2, **options)
        assert limited["status"] == "INCOMPLETE"
        assert limited["reason"] == "PROFILE_LAYER_LIMIT"
        assert limited["layer_sizes"] == [len(layer) for layer in expected[:3]]
        committed = json.loads((limited_dir / "states.json").read_text())
        assert sorted(committed["current"]) == expected[2]
        assert sorted(committed["previous_small"]) == expected[1]
        for rank in limited["segment_memory_by_rank"]:
            sync = rank["global_sync"]
            assert sync["nccl_reduce_votes"] == 1
            assert sync["nccl_layer_count_gathers"] == 2
            assert sync["packet_hub_layer_commits"] == 2
        assert workers == [worker.process.pid for worker in pool.workers]


@pytest.mark.skipif(
    not os.environ.get("MGBFS_TEST_NATIVE_COMPACT_BINARY"),
    reason="requires rebuilt native CUDA executable and two GPUs",
)
def test_compact_midlayer_deadline_preserves_prefix_and_reuses_workers(tmp_path):
    from scripts.segmented_acceptance_oracle import mahonian

    executable, env = native_runtime(os.environ["MGBFS_TEST_NATIVE_COMPACT_BINARY"])
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        env["MGBFS_SEGMENT_PACKET_CONTROL_ADDR"] = f"127.0.0.1:{reserve.getsockname()[1]}"
    options = dict(
        devices=(0, 1), shards=1, autotune=False, executable=executable,
        memory_backend="permutation_bitmap", bitmap_pack4=True, queue_capacity=256,
        _native_env=env,
    )

    def adjacent_graph(degree):
        return GraphDefinition.permutation(
            [list(range(i)) + [i + 1, i] + list(range(i + 2, degree))
             for i in range(degree - 1)],
            list(range(degree)),
        )

    with persistent_graph_workers() as pool:
        partial_dir = tmp_path / "deadline"
        partial = run_graph(adjacent_graph(11), partial_dir, max_seconds=1, **options)
        assert partial["status"] == "INCOMPLETE" and partial["reason"] == "DEADLINE"
        depth = len(partial["layer_sizes"]) - 1
        assert partial["layer_sizes"] == mahonian(11)[:depth + 1]
        frontier = json.loads((partial_dir / "states.json").read_text())["current"]
        assert len(set(map(tuple, frontier))) == len(frontier) == min(1000, partial["layer_sizes"][-1])
        assert all(sorted(row) == list(range(11)) for row in frontier)
        assert all(sum(a > b for i, a in enumerate(row) for b in row[i+1:]) == depth for row in frontier)
        workers = [worker.process.pid for worker in pool.workers]
        assert len(workers) == 2
        assert all("stage=nccl_abort_end code=0" in (worker.root / "worker.log").read_text()
                   for worker in pool.workers)

        complete_dir = tmp_path / "recovered"
        small = adjacent_graph(4)
        complete = run_graph(small, complete_dir, max_seconds=10, **options)
        assert complete["status"] == "COMPLETE"
        assert complete["layer_sizes"] == mahonian(4)
        committed = json.loads((complete_dir / "states.json").read_text())
        layers = small.exact_layers(24)
        assert sorted(committed["current"]) == layers[-1]
        assert sorted(committed["previous_small"]) == layers[-2]
        assert [worker.process.pid for worker in pool.workers] == workers

@pytest.mark.skipif(
    not os.environ.get("MGBFS_TEST_NATIVE_COMPACT_BINARY"),
    reason="requires rebuilt native CUDA executable and two GPUs",
)
@pytest.mark.parametrize("compact", [False, True], ids=["exact", "compact"])
@pytest.mark.parametrize("banks", [1, 3], ids=["append", "rolling"])
def test_hash_series_snapshot_preserves_exact_layers(tmp_path, compact, banks):
    executable, env = native_runtime(os.environ["MGBFS_TEST_NATIVE_COMPACT_BINARY"])
    env.update(
        MGBFS_SEGMENT_HASH_SERIES="1",
        MGBFS_SEGMENT_TEST_BATCH="1",
        MGBFS_SEGMENT_BATCH_TILE="2",
        MGBFS_SEGMENT_TEST_HASH_BITS="0",
        MGBFS_SEGMENT_EXACT_EXCHANGE="1",
    )
    env.pop("MGBFS_SEGMENT_PACKET_CONTROL_ADDR", None)
    if compact:
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            env["MGBFS_SEGMENT_PACKET_CONTROL_ADDR"] = f"127.0.0.1:{reserve.getsockname()[1]}"
    # The non-inverse-closed action forces one-bank exact history.
    env.pop("MGBFS_SEGMENT_FULL_HISTORY", None)
    generators = [[1, 2, 3, 4, 5, 0]] if banks == 1 else []
    for position in range(5):
        swap = list(range(6))
        swap[position], swap[position + 1] = swap[position + 1], swap[position]
        generators.append(swap)
    graph = GraphDefinition.permutation(generators, list(range(6)))
    expected = graph.exact_layers(720)
    options = dict(
        devices=(0, 1), shards=1, autotune=False, executable=executable,
        memory_backend="segmented24", segment_strategy="batch", segment_rows=32,
        queue_capacity=128, _batch=4, _native_env=env,
    )
    observed_snapshot = False
    observed_retirement = False
    with persistent_graph_workers() as pool:
        for depth, layer in enumerate(expected[1:], start=1):
            out = tmp_path / str(depth)
            result = run_graph(graph, out, _profile_layers=depth, **options)
            assert result["layer_sizes"] == [len(rows) for rows in expected[:depth + 1]]
            assert sorted(json.loads((out / "states.json").read_text())["current"]) == layer
            for rank in result["segment_memory_by_rank"]:
                assert rank["banks"] == banks
                assert bool(rank["packet_transport"]) is compact
                if rank["hash_snapshot_bytes"] > 0:
                    observed_snapshot = True
                for shard in rank["batch_hash_runs_by_shard"]:
                    if shard:
                        observed_retirement |= shard["snapshot_retirements"] > 0
                        assert shard["lookup_series_live"] <= shard["live"]
                        if shard["lookup_series_live"] < shard["live"]:
                            assert shard["lookup_series_max_observed"] >= 1
        out = tmp_path / "complete"
        complete = run_graph(graph, out, **options)
        assert complete["status"] == "COMPLETE"
        assert complete["layer_sizes"] == [len(rows) for rows in expected]
        assert observed_snapshot
        assert observed_retirement is (banks == 3)
        assert len(pool.workers) == 2

@pytest.mark.skipif(
    not os.environ.get("MGBFS_TEST_NATIVE_COMPACT_BINARY"),
    reason="requires rebuilt native CUDA executable and two GPUs",
)
@pytest.mark.parametrize("compact", [False, True], ids=["exact", "compact"])
def test_hash_snapshot_failure_closes_generation(tmp_path, compact):
    executable, env = native_runtime(os.environ["MGBFS_TEST_NATIVE_COMPACT_BINARY"])
    env.update(
        MGBFS_SEGMENT_HASH_SERIES="1",
        MGBFS_SEGMENT_TEST_BATCH="1",
        MGBFS_SEGMENT_BATCH_TILE="2",
        # S6 reaches 16 active runs, below the production merge threshold.
        MGBFS_SEGMENT_TEST_MAX_LOOKUP_SERIES="8",
        MGBFS_SEGMENT_EXACT_EXCHANGE="1",
    )
    env.pop("MGBFS_SEGMENT_PACKET_CONTROL_ADDR", None)
    if compact:
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            env["MGBFS_SEGMENT_PACKET_CONTROL_ADDR"] = f"127.0.0.1:{reserve.getsockname()[1]}"
    generators = []
    for position in range(5):
        swap = list(range(6))
        swap[position], swap[position + 1] = swap[position + 1], swap[position]
        generators.append(swap)
    graph = GraphDefinition.permutation(generators, list(range(6)))
    expected = [len(layer) for layer in graph.exact_layers(720)]
    options = dict(
        devices=(0, 1), shards=1, autotune=False, executable=executable,
        memory_backend="segmented24", segment_strategy="batch", segment_rows=32,
        queue_capacity=128, _batch=4,
    )
    failure_dir = tmp_path / "failure"
    bad_env = dict(env, MGBFS_SEGMENT_TEST_HASH_SNAPSHOT_FAIL_RANK="0")
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="NATIVE_DISTRIBUTED_RANK_FAILED"):
        with persistent_graph_workers():
            run_graph(graph, failure_dir, _native_env=bad_env, **options)
    assert time.monotonic() - started < 60
    assert "SEGMENTED_TEST_HASH_SNAPSHOT_FAILURE" in (failure_dir / "rank-0.log").read_text()
    with persistent_graph_workers():
        result = run_graph(graph, tmp_path / "fresh", _native_env=env, **options)
    assert result["status"] == "COMPLETE"
    assert result["layer_sizes"] == expected


@pytest.mark.skipif(
    not os.environ.get("MGBFS_TEST_NATIVE_COMPACT_BINARY"),
    reason="requires rebuilt native CUDA executable and two GPUs",
)
@pytest.mark.parametrize("compact", [False, True], ids=["exact", "compact"])
@pytest.mark.parametrize("banks", [1, 3], ids=["append", "rolling"])
def test_hash_series_bound_under_vram_pressure(tmp_path, record_property, banks, compact):
    executable, env = native_runtime(os.environ["MGBFS_TEST_NATIVE_COMPACT_BINARY"])
    env.update(
        MGBFS_SEGMENT_HASH_SERIES="1",
        MGBFS_SEGMENT_TEST_BATCH="1",
        MGBFS_SEGMENT_BATCH_TILE="2",
        MGBFS_SEGMENT_TEST_HASH_BITS="0",
        MGBFS_SEGMENT_TEST_MAX_LOOKUP_SERIES="8",
        MGBFS_SEGMENT_TEST_MERGE_ROWS="0",
        MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES="0",
        MGBFS_SEGMENT_HASH_HOST_BYTES=str(32 << 20),
        MGBFS_SEGMENT_TEST_BYTES=str(256 << 10),
        MGBFS_SEGMENT_EXACT_EXCHANGE="1",
    )
    env.pop("MGBFS_SEGMENT_PACKET_CONTROL_ADDR", None)
    if compact:
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            env["MGBFS_SEGMENT_PACKET_CONTROL_ADDR"] = f"127.0.0.1:{reserve.getsockname()[1]}"
    env.pop("MGBFS_SEGMENT_FULL_HISTORY", None)
    generators = [[1, 2, 3, 4, 5, 0]] if banks == 1 else []
    for position in range(5):
        swap = list(range(6))
        swap[position], swap[position + 1] = swap[position + 1], swap[position]
        generators.append(swap)
    graph = GraphDefinition.permutation(generators, list(range(6)))
    expected = graph.exact_layers(720)
    options = dict(
        devices=(0, 1), shards=1, autotune=False, executable=executable,
        memory_backend="segmented24", segment_strategy="batch",
        segment_rows=32, queue_capacity=128, _batch=4,
    )
    with persistent_graph_workers() as pool:
        stopped_dir = tmp_path / "no-index-budget"
        device_only = dict(env)
        device_only.pop("MGBFS_SEGMENT_HASH_HOST_BYTES")
        stopped = run_graph(
            graph, stopped_dir, _native_env=device_only, **options,
        )
        assert stopped["status"] == "INCOMPLETE" and stopped["reason"] == "RESOURCE_10"
        depth = len(stopped["layer_sizes"]) - 1
        assert 0 <= depth < len(expected) - 1
        assert stopped["layer_sizes"] == [len(layer) for layer in expected[:depth + 1]]
        assert sorted(json.loads((stopped_dir / "states.json").read_text())["current"]) == expected[depth]
        details = [rank["resource_detail"] for rank in stopped["segment_memory_by_rank"]]
        assert any(detail and detail["reason"] == "hash_lookup_series_limit" for detail in details)
        for rank in stopped["segment_memory_by_rank"]:
            assert rank["hash_index_vram_limit_bytes"] == 0
            assert rank["hash_index_mapped_host_limit_bytes"] == 0
            assert rank["hash_snapshot_mapped_peak_bytes"] == 0
            for shard in filter(None, rank["batch_hash_runs_by_shard"]):
                assert shard["lookup_series_max_observed"] <= 8
        workers = [worker.process.pid for worker in pool.workers]
        assert len(workers) == 2
        full_dir = tmp_path / "host-index-budget"
        result = run_graph(graph, full_dir, _native_env=env, **options)
        assert [worker.process.pid for worker in pool.workers] == workers
    assert result["status"] == "COMPLETE"
    assert result["layer_sizes"] == [len(layer) for layer in expected]
    state = json.loads((full_dir / "states.json").read_text())
    assert sorted(state["current"]) == expected[-1]
    assert sorted(state["previous_small"]) == expected[-2]
    ranks = result["segment_memory_by_rank"]
    assert any(rank["hash_snapshot_mapped_host_installations"] > 0 for rank in ranks)
    assert all(rank["banks"] == banks and rank["hash_snapshot_bytes"] == 0 for rank in ranks)
    assert all(bool(rank["packet_transport"]) is compact for rank in ranks)
    for rank in ranks:
        for shard in filter(None, rank["batch_hash_runs_by_shard"]):
            assert shard["lookup_series_max_observed"] <= 8

    record_property("mapped_host_installations", sum(rank["hash_snapshot_mapped_host_installations"] for rank in ranks))
    record_property("max_lookup_series", max(
        shard["lookup_series_max_observed"]
        for rank in ranks for shard in filter(None, rank["batch_hash_runs_by_shard"])
    ))
