"""Warmed public path presets. Run each arm in a fresh process on the same GPU pair."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from multigpubfs import GraphDefinition, open_session
from multigpubfs.gpu_memory import sample_local_peak


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def run(mode, preset):
    depth = 22 if mode == "window" else 24
    root = Path(f"{mode}-{preset}").resolve()
    root.mkdir()
    graph = GraphDefinition.matrix(2, 1, [([2, 0, 0, 1], 2**depth + 3),
        ([2, 1, 0, 1], 2**depth + 3), ([1, 1, 0, 1], 2**depth + 3),
        ([0, 0, 0, 0], 2**depth + 3)], [0, 1])
    with open_session(gpus=2, output_root=root / "session") as session:
        for label, d in (("warmup", 12), ("target", depth)):
            target = [2**d - 1, 1]
            held = nullcontext((None, None))
            if label == "target" and "BFS_BENCH_FREE_MIB" in os.environ:
                from paired import pressure
                earlier = []
                if preset == "maxmemory":
                    control = json.loads(Path(f"{mode}-balanced/receipt.json").read_text())
                    require(control["graph_sha256"] == graph.digest(), "control mismatch")
                    earlier = control["pressure"]["devices"]
                held = pressure([device["allocated_bytes"] for device in earlier])
            with held as (holder, info), sample_local_peak((0, 1), os.environ, interval=.005) as peak:
                if holder and earlier:
                    for old, new in zip(earlier, info["devices"], strict=True):
                        require(old["device_sha256"] == new["device_sha256"]
                                and old["allocated_bytes"] == new["allocated_bytes"], "different device or load")
                t = perf_counter()
                result = session.solve(graph, targets=[target], direction="forward",
                    goal_mode=mode, extra_steps=0, preset=preset, max_seconds=300, output=root / label)
                elapsed = perf_counter() - t
                require(holder is None or holder.poll() is None, "pressure lost")
            report = result.report
            (root / (label + ".json")).write_text(json.dumps(report))
            words = sorted(list(row["generator_ids"]) for row in result.iter_paths())
            # x <= 2**d-1, equality requires increment or 2x+1 on the
            # first step, then only 2x+1. Reset loses the homogeneous 1.
            expected = [[first] + [1] * (d-1) for first in (1, 2)]
            require(report["graph_sha256"] == graph.digest() and report["preset"] == preset
                    and report["goal_mode"] == mode and report["backend"] == "native_cuda_nccl"
                    and list(report["start_state"]) == [0, 1] and list(map(list, report["targets"])) == [target],
                    "execution scope")
            require(report["path_count"] == len(words) and all(word in expected for word in words)
                    and len(set(map(tuple, words))) == len(words), "wrong labeled paths")
            if result.status == "COMPLETE":
                require(report["d_min"] == d and (words == expected if mode == "window"
                        else len(words) == 1), "incomplete answer")
                if mode == "window":
                    require(report["completed_through_length"] == d, "window coverage")
            else:
                require(label == "target" and result.status == "INCOMPLETE", "warmup or job failure")
            if label == "target":
                keys = ("status", "preset", "goal_mode", "graph_sha256", "backend", "native_storage",
                        "native_exchange", "d_min", "completed_through_length", "stop_reason",
                        "search_confirmed_through_depth", "native_window_layer_rows_by_rank",
                        "path_capacity_recovery", "elapsed_seconds")
                receipt = {k: report.get(k) for k in keys}
                receipt.update(pressure=info, api_seconds=elapsed, words=words, peak=peak, status=result.status)
                (root / "receipt.json").write_text(json.dumps(receipt))
                print(mode, preset, result.status, elapsed, peak.get("peak_bytes_by_rank"), flush=True)
                require(not peak.get("error") and peak.get("samples", 0) >= 3
                        and len(peak.get("peak_bytes_by_rank", [])) == 2, "NVML")


if __name__ == "__main__":
    require(not any(k.startswith(("MGBFS_", "_MGBFS_")) for k in os.environ), "public defaults only")
    if len(sys.argv) == 1:
        codes = [subprocess.call([sys.executable, __file__, mode, preset])
                 for mode in (("window",) if "BFS_BENCH_FREE_MIB" in os.environ else ("nearest", "window")) for preset in ("balanced", "maxmemory")]
        require(not any(codes), "failed arms")
    else:
        run(*sys.argv[1:])
