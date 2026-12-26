"""Unforced UT(d,m) admission, timing and recovery comparison on installed wheels."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

from multigpubfs import GraphDefinition, open_session
from multigpubfs.gpu_memory import sample_local_peak
from pilot_transfer import traversal_traffic


def graph(d, m):
    identity = [int(i == j) for i in range(d) for j in range(d)]
    moves = []
    for i in range(d - 1):
        for sign in (1, -1):
            matrix = identity.copy()
            matrix[i*d+i+1] = sign % m
            moves.append((matrix, m))
    return GraphDefinition.matrix(d, d, moves, identity)


def oracle(d, m, depth):
    # Left multiplication adds or subtracts the next row. Independent of
    # the native rank layout, coordinate reduction and frontier encoding.
    frontier = {tuple(graph(d, m).start)}
    seen = set(frontier)
    sizes = [1]
    for _ in range(depth):
        following = set()
        for row in frontier:
            for i in range(0, d*(d-1), d):
                for sign in (1, -1):
                    changed = tuple((row[j] + sign*row[j+d]) % m for j in range(i, i+d))
                    following.add(row[:i] + changed + row[i+d:])
        frontier = following - seen
        if not frontier:
            break
        seen.update(frontier)
        sizes.append(len(frontier))
    return sizes


def measure(args):
    d, m = args.dimension, args.modulus
    target = graph(d, m)
    key = f"ut-{d}-{m}-{args.preset}"
    devices = tuple(range(args.gpus))
    with open_session(gpus=args.gpus, output_root=Path(key).resolve(), tune="auto") as session:
        def run(g):
            return session.traverse(g, preset=args.preset, save_all_states=False, max_seconds=args.seconds)

        warm = run(graph(4, 3))
        assert warm.bfs_completed and list(warm.layer_sizes) == oracle(4, 3, 3**6)
        with sample_local_peak(devices, os.environ, interval=.005) as peak:
            start = perf_counter()
            result = run(target)
            wall = perf_counter() - start
        report = result.report
        sizes = list(result.layer_sizes)
        terminal = result.layer_samples.get(result.completed_depth, [])
        digest = None
        if terminal and len(terminal) == sizes[-1]:
            assert len(set(map(tuple, terminal))) == len(terminal)
            digest = sha256(json.dumps(sorted(terminal), separators=(",", ":")).encode()).hexdigest()
        peak.pop("pci_bus_ids_by_rank", None)
        selection = report.get("execution_selection") or {}
        runtime = report.get("runtime_identity") or {}
        row = dict(graph=target.digest(), preset=args.preset, seconds=args.seconds, gpus=args.gpus,
                   api_s=wall, peak=peak, layer_sizes=sizes, terminal_set_sha256=digest,
                   terminal_sample_count=len(terminal), traversal_traffic=traversal_traffic(report),
                   pilot_s=selection.get("pilot_selection_seconds_this_call", selection.get("seconds")),
                   native_sha256=runtime.get("native_sha256"),
                   cuda_library_sha256=report.get("cuda_library_sha256") or runtime.get("cuda_library_sha256"),
                   **{name: report.get(name) for name in (
                       "status", "reason", "bfs_seconds", "execution_selection", "capacity_recovery",
                       "segment_memory_by_rank", "rank_plans", "layer_committed_seconds", "terminal_states_sha256")})
        path = Path(key + ".json")
        path.write_text(json.dumps(row))
        print(key, row["status"], selection.get("selected"), wall, row["pilot_s"], row["bfs_seconds"],
              len(sizes)-1, sum(sizes), flush=True)
        assert not peak.get("error")
        assert sizes[:6] == oracle(d, m, min(5, len(sizes)-1))
        if result.bfs_completed:
            # Adjacent transvections generate all higher entries by commutation.
            assert sum(sizes) == m**(d*(d-1)//2)
        if args.reference:
            old = json.loads((args.reference / path).read_text())
            for name in ("graph", "preset", "gpus", "seconds"):
                assert old[name] == row[name], name
            common = min(len(old["layer_sizes"]), len(sizes))
            assert old["layer_sizes"][:common] == sizes[:common]
            if old["status"] == row["status"] == "COMPLETE":
                assert old["layer_sizes"] == sizes
            if len(old["layer_sizes"]) == len(sizes):
                for name in ("terminal_set_sha256", "terminal_states_sha256"):
                    if old[name] and row[name]:
                        assert old[name] == row[name], name
                    else:
                        print(name, "UNVERIFIED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("modulus", type=int)
    parser.add_argument("--dimension", type=int, default=4)
    parser.add_argument("--preset", choices=["balanced", "maxmemory"], default="maxmemory")
    parser.add_argument("--seconds", type=int, default=600)
    parser.add_argument("--gpus", type=int, required=True)
    parser.add_argument("--reference", type=Path)
    measure(parser.parse_args())
