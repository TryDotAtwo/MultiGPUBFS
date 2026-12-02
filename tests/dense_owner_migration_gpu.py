"""Run once on a CUDA/NCCL host with exactly two selected devices."""

import argparse
import json
import os
from pathlib import Path

from multigpubfs import GraphDefinition, open_session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    workload = parser.add_mutually_exclusive_group()
    workload.add_argument("--uneven", action="store_true")
    workload.add_argument("--active-index", action="store_true")
    parser.add_argument("--repeat", action="store_true", help="exercise a second change of the owner map")
    args = parser.parse_args()
    if args.active_index:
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
    width = len(root)
    graph = GraphDefinition.permutation([list(range(1, width)) + [0], other], root)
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
    for setting in ("MGBFS_DENSE_ADJACENT_RANK", "MGBFS_DENSE_PRODUCT_RANK"):
        os.environ[setting] = "0"

    owners = []
    for name, swaps in (("control", []), ("migration", swap_depths)):
        os.environ["MGBFS_SEGMENT_TEST_DENSE_OWNER_SWAP_DEPTH"] = ",".join(map(str, swaps)) or "0"
        output = args.output / name
        with open_session(devices=(0, 1), tune="off") as session:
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
