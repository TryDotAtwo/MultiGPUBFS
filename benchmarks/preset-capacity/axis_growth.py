"""Balanced matrix BFS with a rotation and toggle in the same action."""
import json
import argparse
from math import comb
from pathlib import Path
from time import perf_counter
import os
from multigpubfs import GraphDefinition, open_session
from multigpubfs.gpu_memory import sample_local_peak


def graph(n, coupled=False):
    def move(shift, digit):
        rows = [[int(j == (i + shift) % n) for j in range(n)] + [int(i == digit)] for i in range(n)]
        return [v for row in rows for v in row] + [0] * n + [1], 2
    moves = [move(int(coupled), i) for i in reversed(range(n))]
    if not coupled:
        moves.append(move(1, 0))
    return GraphDefinition.matrix(n + 1, 1, moves,
                                  [0] * n + [1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--coupled", action="store_true")
    args = parser.parse_args()
    n = 28 if args.coupled else 27
    g = graph(n, args.coupled)
    with open_session(gpus=2, output_root=Path("session").resolve()) as session:
        assert session.bfs(graph(6, args.coupled)).bfs_completed
        with sample_local_peak((0, 1), os.environ, interval=.005) as peak:
            start = perf_counter()
            r = session.bfs(g, preset="balanced", max_seconds=180)
            wall = perf_counter() - start
        exact = (r.bfs_completed and r.layer_sizes == [comb(n, k) for k in range(n+1)]
                 and r.get_layer(n) == [[1] * (n+1)]
                 and set(map(tuple, r.get_layer(n-1))) == {
                     tuple(int(j != i) for j in range(n+1)) for i in range(n)})
        selection = r.report.get("execution_selection") or {}
        record = dict(graph=g.digest(), api_s=wall, bfs_s=r.report.get("bfs_seconds"), peak=peak,
                      pilot_s=selection.get("pilot_selection_seconds_this_call"),
                      attempts=[{k: a.get(k) for k in ("candidate", "scope", "seconds", "reason", "commit_seconds")}
                                for a in selection.get("attempts", [])],
                      layers=r.layer_sizes, backend=r.execution_backend, status=r.report["status"], exact=exact)
        Path("axis.json").write_text(json.dumps(record))
        print(record, flush=True)
        assert exact and not peak.get("error")
