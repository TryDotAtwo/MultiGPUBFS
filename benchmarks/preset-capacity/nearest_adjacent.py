"""S12 nearest. Compare --direction forward and auto on the same --pancake target."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

from multigpubfs import GraphDefinition, open_session
from multigpubfs.gpu_memory import sample_local_peak


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pancake", action="store_true")
    parser.add_argument("--direction", choices=("forward", "auto", "omit"), default="forward")
    parser.add_argument("--preset", choices=("balanced", "maxmemory"), default="maxmemory")
    args = parser.parse_args()
    if any(k.startswith(("MGBFS_", "_MGBFS_")) for k in os.environ):
        raise RuntimeError("manual native overrides")
    start = list(range(12))
    generators = []
    for i in range(11):
        move = start.copy()
        if args.pancake:
            move[:i+2] = reversed(move[:i+2])
        else:
            move[i], move[i+1] = move[i+1], move[i]
        generators.append(move)
    graph = GraphDefinition.permutation(generators, start)
    target = [11, 10, 9, 2, 0, 1, 3, 4, 5, 6, 7, 8]
    distance = sum(x > y for i, x in enumerate(target) for y in target[i+1:])
    if args.pancake:
        # A prefix reversal changes at most one unordered adjacency, counting
        # the plate below the stack. The witness meets this lower bound.
        target = start.copy()
        for move in reversed(generators):
            target = [target[j] for j in move]
        distance = sum(abs(x-y) != 1 for x, y in zip(target, target[1:] + [len(start)]))
        assert distance == len(generators)
    with open_session(gpus=2, output_root=Path("session").resolve()) as session:
        def query(goal, name):
            options = {} if args.direction == "omit" else {"direction": args.direction}
            return session.solve(graph, targets=[goal], **options, goal_mode="nearest",
                                 preset=args.preset, max_seconds=420, output=Path(name).resolve())

        assert query(generators[0], "warm").report["d_min"] == 1
        with sample_local_peak((0, 1), os.environ, interval=.005) as peak:
            t = perf_counter()
            result = query(target, "measured")
            elapsed = perf_counter() - t
        report = result.report
        words = [list(row["generator_ids"]) for row in result.iter_paths()]
        assert report["graph_sha256"] == graph.digest() and report["preset"] == args.preset
        assert report["goal_mode"] == "nearest"
        implicit_auto = args.direction == "omit" and args.preset == "maxmemory"
        if args.direction == "auto" or implicit_auto:
            decision = report["direction_selection"]
            assert decision["requested"] == "auto" and decision["selected"] == report["direction"]
            if implicit_auto:
                assert decision["source"] == "MAXMEMORY_DEFAULT"
        else:
            assert report["direction"] == "forward"
        assert report["path_count"] == len(words)
        if result.status == "COMPLETE":
            assert len(words) == 1 and len(words[0]) == report["d_min"] == distance
            state = start.copy()
            for i in words[0]:
                assert 0 <= i < len(generators)
                state = [state[j] for j in generators[i]]
            assert state == target
        else:
            assert result.status == "INCOMPLETE" and not words
        data = {k: report.get(k) for k in ("graph_sha256", "backend", "preset", "d_min",
                "stop_reason", "search_confirmed_through_depth", "elapsed_seconds",
                "path_capacity_recovery", "native_storage", "native_exchange", "native_workspace",
                "lineage_storage", "production_gpu_memory", "native_path_admission", "native_search_depths")}
        analytic = result.status == "COMPLETE" and report["backend"].startswith("analytic_")
        data.update(requested_direction=None if args.direction == "omit" else args.direction,
                    direction=report["direction"], direction_selection=report.get("direction_selection"),
                    family="pancake" if args.pancake else "adjacent",
                    gpu_measurement="INAPPLICABLE_ANALYTIC" if analytic else "NATIVE_REQUESTED")
        data.update(status=result.status, target=target, expected_distance=distance,
                    words=words, api_seconds=elapsed, peak=peak)
        Path("receipt.json").write_text(json.dumps(data, indent=2))
        if not analytic:
            assert report["backend"] == "native_cuda_nccl"
            assert peak.get("samples", 0) >= 3 and not peak.get("error")
            assert len(peak["peak_bytes_by_rank"]) == 2
        assert query(generators[-1], "reuse").report["d_min"] == 1
        print(result.status, report["backend"], elapsed,
              None if analytic else peak["peak_bytes_by_rank"], flush=True)


if __name__ == "__main__":
    main()
