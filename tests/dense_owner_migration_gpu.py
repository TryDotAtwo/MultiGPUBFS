"""Run once on a CUDA/NCCL host with exactly two selected devices."""

import argparse
import json
import os
from pathlib import Path
import time

from multigpubfs import GraphDefinition, open_session


def dihedral_graph(width):
    start = list(range(width))
    return GraphDefinition.permutation([start[1:] + start[:1], start[::-1]], start)


def binary_matrix_graph(axes):
    width = axes + 1
    identity = [int(row == col) for row in range(width) for col in range(width)]
    moves = []
    for axis in range(axes):
        matrix = identity.copy()
        matrix[axis * width + axes] = 1
        moves.append((matrix, 2))
    return GraphDefinition.matrix(width, 1, moves, [0] * axes + [1])


def full_traversal(session, graph, output, options, oracle):
    started = time.monotonic()
    result = session.bfs(graph, output=output, native_options=options, max_seconds=180)
    wall_seconds = time.monotonic() - started
    assert result.bfs_completed, result.report
    assert result.layer_sizes == list(map(len, oracle)), result.layer_sizes
    assert sorted(result.layers[result.completed_depth - 1]) == oracle[-2]
    assert sorted(result.layers[result.completed_depth]) == oracle[-1]
    return result.report, wall_seconds


def arena_bytes(rank):
    return sum(rank[key] for key in ("bitmap_bytes", "frontier_bitmap_bytes", "frontier_workspace_bytes"))


def run_capacity_refusal(output, executable):
    # Run the script with the checkout's scripts/ on PYTHONPATH to reuse the CUDA holder.
    from segmented_benchmark_gpu import BenchmarkGpus

    devices = (0, 1)
    pressured_rank, depth = 0, 4
    graph = dihedral_graph(13)
    oracle = graph.exact_layers(26)
    assert sum(map(len, oracle)) == 26 and depth < len(oracle) - 1
    runtime_options = dict(
        memory_backend="permutation_bitmap", segment_strategy="atomic",
        bitmap_frontier="dense", bitmap_owner_layout="cyclic", bitmap_pack4=False,
        transport="compact", queue_capacity=512, batch=64, shards=1,
    )
    os.environ.update(
        MGBFS_DENSE_ADJACENT_RANK="0",
        MGBFS_DENSE_PRODUCT_RANK="0",
        MGBFS_SEGMENT_DENSE_OWNER_ADAPT="0",
        MGBFS_BITMAP_DENSE_ACTIVE_INDEX="1",
        MGBFS_SEGMENT_TEST_DENSE_OWNER_SWAP_DEPTH="0",
    )
    hardware = BenchmarkGpus(devices).snapshot()
    with open_session(devices=devices, tune="off", executable=executable) as session:
        warm, _ = full_traversal(session, graph, output / "warm", runtime_options, oracle)
        pids = warm["rank_worker_pids"]
        assert len(pids) == len(set(pids)) == 2, pids
        warm_ranks = warm["segment_memory_by_rank"]
        assert all(rank["bitmap_domain"] == 6_227_020_800 for rank in warm_ranks), warm_ranks
        assert arena_bytes(warm_ranks[0]) == arena_bytes(warm_ranks[1])
        rank = warm_ranks[pressured_rank]
        # Warm free bytes were observed with the original arena still allocated.
        # Leave 60% of a second arena after reserve, giving the control enough
        # headroom for context and setup differences while refusing migration.
        target_available = arena_bytes(rank) * 3 // 5
        held = rank["device_free_bytes"] - rank["reserve_bytes"] - target_available
        assert held > 0, (held, rank)
        pair = {}
        reports = {}
        with BenchmarkGpus((devices[pressured_rank],)).pressure(held):
            for name, swap in (("control", 0), ("capacity_refusal", depth)):
                os.environ["MGBFS_SEGMENT_TEST_DENSE_OWNER_SWAP_DEPTH"] = str(swap)
                report, wall_seconds = full_traversal(session, graph, output / name, runtime_options, oracle)
                assert report["rank_worker_pids"] == pids
                memory = report["production_gpu_memory"]
                assert memory["samples"] >= 3 and not memory.get("error"), memory
                assert memory["pci_bus_ids_by_rank"] == [gpu["pci_bus_id"] for gpu in hardware["devices"]], memory
                pair[name] = dict(
                    native_seconds=report["bfs_seconds"], wall_seconds=wall_seconds,
                    layer_sizes=report["layer_sizes"], nvml=memory,
                )
                reports[name] = report

            original = reports["control"]["segment_memory_by_rank"]
            candidate = reports["capacity_refusal"]["segment_memory_by_rank"]
            owners = [rank["bitmap_logical_owner"] for rank in original]
            owner_map = [owners.index(owner) for owner in range(len(devices))]
            arena_fields = ("bitmap_logical_owner", "bitmap_owner_rows", "bitmap_bytes", "frontier_bitmap_bytes",
                            "frontier_workspace_bytes", "live_rows_by_bank")
            preparations = []
            for index, (before, after) in enumerate(zip(original, candidate, strict=True)):
                assert "dense_owner_migration_forced_preparations" not in before
                assert "dense_owner_migrated_at" not in after
                assert after["dense_owner_map"] == owner_map
                assert after["dense_owner_migration_sent_bytes"] == 0
                assert after["dense_owner_migration_memory_rejections"] == 1
                assert after["frontier_tile_index"]["migration_rebuilt_banks"] == 0
                assert all(after[key] == before[key] for key in arena_fields), (index, arena_fields)
                preparation, = after["dense_owner_migration_forced_preparations"]
                assert (preparation["depth"], preparation["collective_outcome"]) == (depth, "NO_VRAM"), preparation
                required, available = preparation["required_bytes"], preparation["available_bytes"]
                assert required > 0
                refused = index == pressured_rank
                assert (available < required) == refused, preparation
                assert preparation["local_outcome"] == ("NO_VRAM" if refused else "PREPARED"), preparation
                preparations.append(preparation)

            os.environ["MGBFS_SEGMENT_TEST_DENSE_OWNER_SWAP_DEPTH"] = "0"
            followup_graph = dihedral_graph(6)
            followup, _ = full_traversal(session, followup_graph, output / "next", runtime_options,
                                         followup_graph.exact_layers(12))
            assert followup["rank_worker_pids"] == pids

    summary = dict(
        hardware=hardware, graph_digest=graph.digest(), forced_depth=depth,
        pressure_bytes_by_rank=[held, 0], held_rank=pressured_rank, worker_pids=pids,
        owner_map=owner_map, preparation_by_rank=preparations, attempts=pair,
        next_graph_digest=followup_graph.digest(), next_layer_sizes=followup["layer_sizes"],
        exact_layer_counts_and_terminal_sets=True,
    )
    (output / "capacity-refusal.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))


def run_cancel_commit(output, executable, graph, oracle, depth, options):
    os.environ.update(
        MGBFS_SEGMENT_DENSE_OWNER_ADAPT="0",
        MGBFS_SEGMENT_TEST_DENSE_OWNER_SWAP_DEPTH=str(depth),
        MGBFS_SEGMENT_TEST_DENSE_OWNER_COPY_CANCEL_RANK="0",
    )
    with open_session(devices=(0, 1), tune="off", executable=executable) as session:
        report = session.bfs(graph, output=output, native_options=options, max_seconds=90).report

    assert (report["status"], report["reason"]) == ("INCOMPLETE", "CANCELLED"), report
    sizes = list(map(len, oracle[: depth + 1]))
    assert report["layer_sizes"] == sizes, report["layer_sizes"]
    snapshots = json.loads((output / "states.json").read_text())
    assert sorted(snapshots["current"]) == oracle[depth]
    assert sorted(snapshots["previous_small"]) == oracle[depth - 1]

    # The ordinal start has rank zero. Both physical ranks keep their original owner.
    owner_map = [0, 1]
    ranks = report["segment_memory_by_rank"]
    assert len(ranks) == len(report["rank_receipts"]) == 2
    assert [rank["bitmap_logical_owner"] for rank in ranks] == owner_map, ranks
    for rank, receipt in zip(ranks, report["rank_receipts"], strict=True):
        native = json.loads((output / receipt).read_text())
        assert (native["status"], native["reason"]) == ("INCOMPLETE", "CANCELLED"), native
        assert native["layer_sizes"] == sizes, native["layer_sizes"]
        preparation, = rank["dense_owner_migration_forced_preparations"]
        assert preparation["depth"] == depth, preparation
        assert preparation["local_outcome"] == "PREPARED", preparation
        assert preparation["collective_outcome"] == "ACCEPTED", preparation
        assert "dense_owner_migrated_at" not in rank, rank
        assert rank["dense_owner_map"] == owner_map, rank
        assert rank["dense_owner_migration_sent_bytes"] == 0, rank
        index = rank["frontier_tile_index"]
        assert index["capacity_tiles"] > 0 and index["migration_rebuilt_banks"] == 0, index

    print(json.dumps(dict(status="INCOMPLETE", reason="CANCELLED", depth=depth,
                          layer_sizes=sizes, owner_map=owner_map, exact_terminal_sets=True)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    workload = parser.add_mutually_exclusive_group()
    workload.add_argument("--uneven", action="store_true")
    workload.add_argument("--active-index", action="store_true")
    workload.add_argument("--capacity-refusal", action="store_true")
    workload.add_argument("--cancel-commit", action="store_true")
    workload.add_argument("--direct", action="store_true")
    workload.add_argument("--binary-matrix", action="store_true")
    parser.add_argument("--executable", type=Path)
    parser.add_argument("--repeat", action="store_true", help="exercise a second change of the owner map")
    args = parser.parse_args()
    if args.cancel_commit and args.repeat:
        parser.error("--cancel-commit exercises a single cancelled migration")
    if args.capacity_refusal:
        if args.repeat:
            parser.error("--capacity-refusal exercises a single rejected migration")
        run_capacity_refusal(args.output, args.executable)
        return
    direct = args.direct or args.binary_matrix
    if args.binary_matrix:
        graph = binary_matrix_graph(6)
        expected_states, depth = 64, 2
    elif args.direct:
        root = [0, 1, 0, 0, 0, 1]
        moves = [[1, 2, 0, 3, 4, 5], [0, 1, 2, 4, 5, 3]]
        expected_states, depth = 9, 2
    elif args.active_index or args.cancel_commit:
        # A transitive action on positions declares the full 9! rank domain,
        # even though rotation and reflection reach only 18 states from here.
        root = list(range(9))
        other = root[::-1]
        expected_states, depth = 18, 2
        os.environ["MGBFS_BITMAP_DENSE_ACTIVE_INDEX"] = "1"
    else:
        root = [0, 0, 0, 1, 1, 1, 1] if args.uneven else list(range(6))
        other = [1, 0, *range(2, len(root))]
        expected_states, depth = (35 if args.uneven else 720), 6
    if not args.binary_matrix:
        width = len(root)
        if not args.direct:
            moves = [list(range(1, width)) + [0], other]
        graph = GraphDefinition.permutation(moves, root)
    oracle = graph.exact_layers(expected_states)
    assert sum(map(len, oracle)) == expected_states
    swap_depths = [depth]
    if args.repeat:
        second = min(depth + 2, len(oracle) - 2)
        assert second > depth, "fixture needs two migration boundaries before exhaustion"
        swap_depths.append(second)
    options = dict(
        memory_backend="permutation_bitmap", segment_strategy="atomic",
        bitmap_frontier="dense", bitmap_owner_layout="cyclic", bitmap_pack4=False,
        transport="compact", queue_capacity=512, batch=8 if args.uneven else 64, shards=1,
    )
    os.environ.update(MGBFS_DENSE_ADJACENT_RANK="0", MGBFS_DENSE_PRODUCT_RANK=str(int(direct)),
                      MGBFS_DENSE_XOR_PULL="0", MGBFS_SEGMENT_DENSE_RANK_PREFILTER="0",
                      MGBFS_SEGMENT_GENERATION_TRANSFER_ROWS="0")
    if args.cancel_commit:
        assert depth < len(oracle) - 1
        run_cancel_commit(args.output, args.executable, graph, oracle, depth, options)
        return

    owners = []
    for name, swaps in (("control", []), ("migration", swap_depths)):
        os.environ["MGBFS_SEGMENT_TEST_DENSE_OWNER_SWAP_DEPTH"] = ",".join(map(str, swaps)) or "0"
        output = args.output / name
        with open_session(devices=(0, 1), tune="off", executable=args.executable) as session:
            report = session.bfs(graph, output=output, native_options=options, max_seconds=90).report
        assert report["status"] == "COMPLETE", report
        assert report["layer_sizes"] == list(map(len, oracle)), report["layer_sizes"]
        snapshots = json.loads((output / "states.json").read_text())
        assert sorted(snapshots["current"]) == oracle[-1]
        assert sorted(snapshots["previous_small"]) == oracle[-2]
        ranks = report["segment_memory_by_rank"]
        assert len(ranks) == 2
        bitmap_domain = ranks[0]["bitmap_domain"]
        owners.append([rank["bitmap_logical_owner"] for rank in ranks])
        if direct:
            assert all(rank["packet_transport"]["product_rank_action"] for rank in ranks)
            assert [rank["packet_transport"]["destination_rank_logical_owner"] for rank in ranks] == owners[-1]
        if args.direct:
            assert bitmap_domain == 9 and report["layer_sizes"] == [1, 2, 3, 2, 1]
            assert all(rank["packet_transport"]["mixed_rank_action"] for rank in ranks)
        if args.binary_matrix:
            assert bitmap_domain == 64 and report["layer_sizes"] == [1, 6, 15, 20, 15, 6, 1]
            assert all(rank["bitmap_coordinate_codec"] == "binary-matrix-affine-v1" for rank in ranks)
        if args.active_index:
            assert bitmap_domain == 362880
            indices = [rank["frontier_tile_index"] for rank in ranks]
            assert all(index["capacity_tiles"] > 0 for index in indices), indices
            assert sum(index["sparse_layers"] for index in indices) > 0, indices
            assert all(index["sequential_layers"] == 0 for index in indices), indices
            rebuilt = sum(index["migration_rebuilt_banks"] for index in indices)
            assert 2 * len(swaps) <= rebuilt <= 4 * len(swaps), indices
        if swaps:
            assert all(rank["dense_owner_migrated_at"] == depth for rank in ranks)
            assert all(rank["dense_owner_migration_depths"] == swaps for rank in ranks)
            assert all(rank["dense_owner_migration_pairs"] == [[0, 1]] * len(swaps) for rank in ranks)
            critical = [rank["dense_owner_migration_observed_critical_ns"] for rank in ranks]
            assert min(critical) > 0 and len(set(critical)) == 1, critical
            inverse_map = [owners[-1].index(owner) for owner in (0, 1)]
            assert all(rank["dense_owner_map"] == inverse_map for rank in ranks)
            for rank, logical_owner in zip(ranks, owners[0]):
                sent = 0
                for _ in swaps:
                    rows = (bitmap_domain + 1 - logical_owner) // 2
                    sent += 24 * ((rows + 63) // 64)
                    logical_owner = 1 - logical_owner
                assert rank["dense_owner_migration_sent_bytes"] == sent
                assert rank["dense_owner_migration_staged_allocation_bytes"] >= 3 * 8 + 2 * 4
                assert rank["dense_owner_migration_seconds"] > 0
        else:
            assert all("dense_owner_migrated_at" not in rank for rank in ranks)
    assert owners[0] == (owners[1][::-1] if len(swap_depths) % 2 else owners[1]), owners
    print(json.dumps(dict(states=sum(map(len, oracle)), swap_depths=swap_depths, owners=owners)))


if __name__ == "__main__":
    main()
