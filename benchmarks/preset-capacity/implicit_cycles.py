"""Public counts and terminal layers. The last triple has no rotation label."""
from collections import Counter, deque
from itertools import product
import json
import os
from pathlib import Path
from time import perf_counter

from multigpubfs import GraphDefinition, open_session
from multigpubfs.gpu_memory import sample_local_peak


def graph(n):
    actions = []
    for label in range(n + 1):
        move = []
        for block in range(n):
            shift = int(label < n and label != block)
            move.extend(3 * block + (j - shift) % 3 for j in range(3))
        move.extend(3 * n + ((int(label == n) - j) % 3 if label in (0, n) else j)
                    for j in range(3))
        actions.append(move)
    return GraphDefinition.permutation(actions, [1, 0, 0] * (n + 1))


def oracle(n):
    # J-I is invertible over F3 when n-1 != 0 mod 3. In move-count
    # coordinates only label 0 and the last reflection share a factor.
    assert (n - 1) % 3
    dist = {(0, 0): 0}
    queue = deque(dist)
    while queue:
        x, y = queue.popleft()
        for child in (((x + 1) % 3, -y % 3), (x, (1 - y) % 3)):
            if child not in dist:
                dist[child] = dist[x, y] + 1
                queue.append(child)
    assert len(dist) == 9
    counts = Counter(dist.values())
    for _ in range(n - 1):
        counts = Counter({d: sum(counts[d - i] for i in range(3)) for d in range(max(counts) + 3)})
    last = {d: set() for d in (max(counts) - 1, max(counts))}
    for other in product(range(3), repeat=n - 1):
        s = sum(other)
        if s + max(dist.values()) < min(last):
            continue
        for (x, y), depth in dist.items():
            if s + depth in last:
                positions = [(x + s - t) % 3 for t in (x, *other)] + [y]
                last[s + depth].add(tuple(int(j == i) for i in positions for j in range(3)))
    return [counts[d] for d in range(len(counts))], last


if __name__ == "__main__":
    assert not any(k.startswith(("MGBFS_", "_MGBFS_")) for k in os.environ)
    job = graph(12)
    with open_session(gpus=2, output_root=Path("session").resolve()) as session:
        assert session.bfs(graph(3), preset="balanced").bfs_completed
        with sample_local_peak((0, 1), os.environ, interval=.005) as peak:
            start = perf_counter()
            result = session.bfs(job, preset="balanced", max_seconds=180)
            seconds = perf_counter() - start
        counts, last = oracle(12)
        checked = result.bfs_completed and list(result.layer_sizes) == counts and all(
            set(map(tuple, result.get_layer(d))) == states for d, states in last.items())
        record = dict(graph=job.digest(), status=result.report["status"], backend=result.report["backend"],
                      api_s=seconds, peak=peak, sizes=list(result.layer_sizes), exact=checked,
                      terminal_sizes=list(map(len, last.values())), bfs_s=result.report.get("bfs_seconds"))
        Path("phase.json").write_text(json.dumps(record, indent=2))
        print(record, flush=True)
        assert checked and not peak.get("error")
