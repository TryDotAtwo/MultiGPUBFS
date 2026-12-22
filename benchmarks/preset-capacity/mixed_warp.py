"""Two-device kernel comparison. Pins the mixed policy, not its pull layers."""
from itertools import permutations
import json
import os
from pathlib import Path
from time import perf_counter

from multigpubfs import GraphDefinition, open_session
from multigpubfs.gpu_memory import sample_local_peak


def workload(n):
    start = list(range(4)) * n
    ids = list(range(len(start)))
    moves, penultimate = [], set()
    sizes = [1]
    for i in range(0, len(start), 4):
        # Each S4 factor has every nonidentity move except reversal.
        # The missing element is a product of any allowed move and
        # another allowed move. The Cartesian product adds distances.
        for p in permutations(range(4)):
            if p in ((0, 1, 2, 3), (3, 2, 1, 0)):
                continue
            move = ids.copy()
            move[i:i+4] = [i+j for j in p]
            moves.append(move)
            row = start[::-1]
            row[i:i+4] = p
            penultimate.add(tuple(row))
        out = [0] * (len(sizes)+2)
        for j, count in enumerate(sizes):
            out[j] += count
            out[j+1] += 22 * count
            out[j+2] += count
        sizes = out
    return GraphDefinition.permutation(moves, start), sizes, penultimate, start[::-1]


if __name__ == "__main__":
    os.environ.update(MGBFS_DENSE_PRODUCT_RANK="1", MGBFS_DENSE_XOR_PULL="mixed-auto",
                      MGBFS_DENSE_ADJACENT_RANK="0", MGBFS_SEGMENT_DENSE_RANK_PREFILTER="0")
    options = dict(memory_backend="permutation_bitmap", segment_strategy="atomic",
                   bitmap_frontier="dense", bitmap_owner_layout="cyclic", bitmap_pack4=False,
                   transport="compact", shards=1, packet_slots=3, batch=65536, queue_capacity=524288)
    graph, expected, previous, last = workload(6)
    with open_session(devices=(0, 1), tune="off", output_root=Path("session").resolve()) as session:
        warm, counts, _, _ = workload(3)
        assert session.bfs(warm, native_options=options).layer_sizes == counts
        with sample_local_peak((0, 1), os.environ, interval=.005) as peak:
            start = perf_counter()
            result = session.bfs(graph, native_options=options, max_seconds=480)
            elapsed = perf_counter() - start
        report = result.report
        ranks = report["segment_memory_by_rank"]
        exact = (result.bfs_completed and result.layer_sizes == expected
                 and result.get_layer(12) == [last]
                 and set(map(tuple, result.get_layer(11))) == previous)
        details = [{k: v for k, v in rank.items() if k.startswith(("dense_", "bitmap_"))}
                   for rank in ranks]
        mixed = len(ranks) == 2 and all(rank.get("dense_pull_layers", 0) and
            rank["packet_transport"]["mixed_rank_action"] for rank in ranks)
        data = dict(graph=graph.digest(), layers=result.layer_sizes, exact=exact, mixed=mixed,
                    api_s=elapsed, bfs_s=report["bfs_seconds"], peak=peak, ranks=details,
                    status=report["status"], options=options)
        Path("mixed.json").write_text(json.dumps(data))
        print(json.dumps({k: data[k] for k in ("exact", "mixed", "api_s", "bfs_s", "status")}))
        assert exact and mixed and not peak.get("error")
