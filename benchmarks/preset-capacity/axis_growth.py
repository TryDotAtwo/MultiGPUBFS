"""Balanced matrix BFS with a rotation and toggle in the same action."""
import json
from math import comb
from pathlib import Path
from time import perf_counter
import os
from multigpubfs import GraphDefinition, open_session
from multigpubfs.gpu_memory import sample_local_peak


def graph(n):
    def move(shift, digit):
        rows = [[int(j == (i + shift) % n) for j in range(n)] + [int(i == digit)] for i in range(n)]
        return [v for row in rows for v in row] + [0] * n + [1], 2
    return GraphDefinition.matrix(n + 1, 1, [move(0, i) for i in reversed(range(n))] + [move(1, 0)],
                                  [0] * n + [1])


if __name__ == "__main__":
    n = 27
    g = graph(n)
    with open_session(gpus=2, output_root=Path("session").resolve()) as session:
        assert session.bfs(graph(6)).bfs_completed
        with sample_local_peak((0, 1), os.environ, interval=.005) as peak:
            start = perf_counter()
            r = session.bfs(g, preset="balanced", max_seconds=180)
            wall = perf_counter() - start
        exact = (r.bfs_completed and r.layer_sizes == [comb(n, k) for k in range(n+1)]
                 and r.get_layer(n) == [[1] * (n+1)]
                 and set(map(tuple, r.get_layer(n-1))) == {
                     tuple(int(j != i) for j in range(n+1)) for i in range(n)})
        record = dict(graph=g.digest(), api_s=wall, bfs_s=r.report.get("bfs_seconds"), peak=peak,
                      layers=r.layer_sizes, backend=r.execution_backend, status=r.report["status"], exact=exact)
        Path("axis.json").write_text(json.dumps(record))
        print(record, flush=True)
        assert exact and not peak.get("error")
