"""One public, forward S12 nearest query. Compare installed builds on the same GPU pair."""
import json
import os
from pathlib import Path
from time import perf_counter

from multigpubfs import GraphDefinition, open_session
from multigpubfs.gpu_memory import sample_local_peak


def main():
    if any(k.startswith(("MGBFS_", "_MGBFS_")) for k in os.environ):
        raise RuntimeError("manual native overrides")
    start = list(range(12))
    generators = []
    for i in range(11):
        move = start.copy()
        move[i], move[i+1] = move[i+1], move[i]
        generators.append(move)
    graph = GraphDefinition.permutation(generators, start)
    target = [11, 10, 9, 2, 0, 1, 3, 4, 5, 6, 7, 8]
    distance = sum(x > y for i, x in enumerate(target) for y in target[i+1:])
    with open_session(gpus=2, output_root=Path("session").resolve()) as session:
        def query(goal, name):
            return session.solve(graph, targets=[goal], direction="forward", goal_mode="nearest",
                                 preset="maxmemory", max_seconds=420, output=Path(name).resolve())

        assert query(generators[0], "warm").report["d_min"] == 1
        with sample_local_peak((0, 1), os.environ, interval=.005) as peak:
            t = perf_counter()
            result = query(target, "measured")
            elapsed = perf_counter() - t
        report = result.report
        words = [list(row["generator_ids"]) for row in result.iter_paths()]
        assert report["graph_sha256"] == graph.digest() and report["preset"] == "maxmemory"
        if result.status == "COMPLETE":
            assert len(words) == 1 and len(words[0]) == report["d_min"] == distance
            state = start.copy()
            for i in words[0]:
                assert 0 <= i < len(generators)
                state[i], state[i+1] = state[i+1], state[i]
            assert state == target
        else:
            assert result.status == "INCOMPLETE" and not words
        data = {k: report.get(k) for k in ("graph_sha256", "backend", "preset", "d_min",
                "stop_reason", "search_confirmed_through_depth", "elapsed_seconds",
                "path_capacity_recovery", "native_storage", "native_exchange")}
        data.update(status=result.status, target=target, expected_distance=distance,
                    words=words, api_seconds=elapsed, peak=peak)
        Path("receipt.json").write_text(json.dumps(data, indent=2))
        assert peak.get("samples", 0) and not peak.get("error")
        assert query(generators[-1], "reuse").report["d_min"] == 1
        print(result.status, elapsed, peak["peak_bytes_by_rank"], flush=True)


if __name__ == "__main__":
    main()
