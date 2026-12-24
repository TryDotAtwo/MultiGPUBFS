"""Cross-family, unforced API comparison. Run in separate baseline and candidate directories."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
from time import perf_counter

from multigpubfs import GraphDefinition, open_session
from multigpubfs.gpu_memory import sample_local_peak
from rapaport_auto import graph


def make(family, n, k):
    if family == "matching":
        return graph(n, k)
    base = list(range(n))
    # The cycle and the swap generate every permutation. The reflection
    # and direction of the cycle change the search layers.
    moves = [base[1:] + base[:1], base[::-1], [1, 0, *base[2:]]]
    if family == "chord":
        # Reflections i -> -i and i -> 1-i generate all translations.
        # The chord spans two positions. Its translates may split the orbit.
        moves = [[(axis - i) % n for i in base] for axis in (0, 1)]
        moves.append([2, 1, 0, *base[3:]])
    elif family == "two_swaps":
        moves.extend([base[-1:] + base[:-1], [0, 2, 1, *base[3:]]])
    return GraphDefinition.permutation(moves, base[:n-k] + [n-k] * k)


def orbit_size(graph):
    """Count the benchmark orbit independently via conjugates of transpositions."""
    moves = graph.action["generators"]
    edges = {tuple(i for i, j in enumerate(move) if i != j) for move in moves}
    edges = {e for e in edges if len(e) == 2}
    if not edges:
        raise ValueError("benchmark requires a transposition")
    pending = list(edges)
    while pending:
        i, j = pending.pop()
        for move in moves:
            edge = tuple(sorted((move[i], move[j])))
            if edge not in edges:
                edges.add(edge)
                pending.append(edge)
    # Each connected component generates its full symmetric group.
    blocks = list(range(len(graph.start)))
    for i, j in edges:
        blocks = [blocks[i] if b == blocks[j] else b for b in blocks]
    representatives = sorted(set(blocks))
    initial = tuple(tuple(sorted(x for x, b in zip(graph.start, blocks) if b == label))
                    for label in representatives)
    permutations = [tuple(representatives.index(blocks[move[blocks.index(label)]])
                          for label in representatives) for move in moves]
    seen, pending = {initial}, [initial]
    while pending:
        state = pending.pop()
        for permutation in permutations:
            child = tuple(state[i] for i in permutation)
            if child not in seen:
                seen.add(child)
                pending.append(child)
    return len(seen) * math.prod(math.factorial(len(block)) //
                                 math.prod(math.factorial(c) for c in Counter(block).values())
                                 for block in initial)


def measure(family, n, k, preset, reference):
    g = make(family, n, k)
    key = f"{family}-{n}-{k}-{preset}"
    with open_session(gpus=2, output_root=Path(key).resolve()) as session:
        def run(case):
            return session.traverse(case, preset=preset, save_all_states=False, max_seconds=240)

        assert sum(run(make(family, 7, 2)).report["layer_sizes"]) == 2520
        with sample_local_peak((0, 1), os.environ, interval=.005) as peak:
            start = perf_counter()
            result = run(g)
            wall = perf_counter() - start
        report = result.report
        selection = report.get("execution_selection") or {}
        runtime = report.get("runtime_identity") or {}
        peak.pop("pci_bus_ids_by_rank", None)
        row = dict(graph=g.digest(), preset=preset, api_s=wall, peak=peak,
                   native_sha256=runtime.get("native_sha256"),
                   cuda_library_sha256=report.get("cuda_library_sha256") or runtime.get("cuda_library_sha256"),
                   live_screen=selection.get("live_screen") or (selection.get("screening") or {}).get("live_screen"),
                   pilot_s=selection.get("pilot_selection_seconds_this_call"),
                   selected=selection.get("selected"), skipped=selection.get("final_round_skipped"),
                   attempts=[{k: a.get(k) for k in ("candidate", "reason", "wall_seconds", "bayesian_completion",
                                                     "bayesian_retry", "bayesian_window", "live_decision")}
                             for a in selection.get("attempts", [])],
                   **{k: report.get(k) for k in ("status", "layer_sizes", "bfs_seconds", "sent_bytes",
                                                 "sent_messages", "terminal_states_sha256")})
        path = Path(key + ".json")
        path.write_text(json.dumps(row))
        print(key, wall, row["pilot_s"], row["skipped"],
              [a["bayesian_completion"]["decision"] for a in row["attempts"] if a["bayesian_completion"]],
              flush=True)
        assert result.bfs_completed and sum(row["layer_sizes"]) == orbit_size(g)
        assert not peak.get("error")
        if reference:
            earlier = json.loads((reference / path).read_text())
            assert earlier["status"] == "COMPLETE"
            for field in ("graph", "preset", "layer_sizes"):
                assert row[field] == earlier[field], field
            for field in ("native_sha256", "cuda_library_sha256"):
                if not (row[field] and earlier.get(field)):
                    print(key, field, "UNVERIFIED", flush=True)
                elif row[field] != earlier[field]:
                    print(key, field, "RUNTIME_CHANGED", flush=True)
            hashes = (row["terminal_states_sha256"], earlier["terminal_states_sha256"])
            if all(hashes):
                assert hashes[0] == hashes[1], "terminal states"
            else:
                print(key, "TERMINAL_HASH_UNAVAILABLE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("family", choices=["matching", "reflection", "chord", "two_swaps"])
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--cases", nargs="+", metavar="N,K")
    parser.add_argument("--preset", choices=["balanced", "maxmemory"], default="balanced")
    args = parser.parse_args()
    if any(k.startswith(("MGBFS_", "_MGBFS_")) for k in os.environ):
        raise RuntimeError("Clear native overrides")
    cases = (((13, 2), (15, 6), (15, 5)) if args.family in ("chord", "two_swaps")
             else ((12, 1), (13, 3), (13, 1), (15, 5)))
    if args.cases:
        cases = [tuple(map(int, item.split(","))) for item in args.cases]
    for n, k in cases:
        measure(args.family, n, k, args.preset, args.reference)
