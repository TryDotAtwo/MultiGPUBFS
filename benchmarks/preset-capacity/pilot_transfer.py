"""Cross-family, unforced API comparison. Run in separate baseline and candidate directories."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from time import perf_counter

from multigpubfs import GraphDefinition, open_session
from multigpubfs.gpu_memory import sample_local_peak
from rapaport_auto import graph


def make(family, n, k, separation=None):
    if separation is not None and (family != "chord" or not 0 < separation < n):
        raise ValueError("--separation requires chord and 0 < separation < n")
    if family == "matching":
        return graph(n, k)
    base = list(range(n))
    # The cycle and the swap generate every permutation. The reflection
    # and direction of the cycle change the search layers.
    moves = [base[1:] + base[:1], base[::-1], [1, 0, *base[2:]]]
    if family == "chord":
        # Reflections i -> -i and i -> 1-i generate all translations.
        # Vary the connected components of the translated transpositions.
        moves = [[(axis - i) % n for i in base] for axis in (0, 1)]
        distance = 2 if separation is None else separation
        swap = base.copy()
        swap[0], swap[distance] = swap[distance], swap[0]
        moves.append(swap)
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


def traversal_traffic(report):
    """Count logical candidate sends once. NCCL submissions include metadata."""
    fields = ("remote_candidate_payload_bytes", "remote_submitted_nccl_bytes",
              "remote_submitted_nccl_metadata_bytes", "remote_nccl_send_calls")
    ranks = report.get("segment_memory_by_rank") or ()
    if ranks and len(ranks) == report.get("world"):
        rows = [{k: rank.get(k) for k in fields} for rank in ranks]
        totals = {k: sum(r[k] for r in rows) for k in fields
                  if all(type(r[k]) is int and r[k] >= 0 for r in rows)}
        return dict(source="segment_memory_by_rank", by_rank=rows, totals=totals,
                    candidate_bytes=totals.get("remote_candidate_payload_bytes"))
    return dict(source="native" if report.get("sent_bytes") is not None else "UNVERIFIED",
                candidate_bytes=report.get("sent_bytes"), messages=report.get("sent_messages"))


def measure(family, n, k, preset, reference, separation=None):
    g = make(family, n, k, separation)
    key = f"{family}-{n}-{k}-{preset}"
    if separation is not None:
        key += f"-d{separation}"
    with open_session(gpus=2, output_root=Path(key).resolve()) as session:
        def run(case):
            return session.traverse(case, preset=preset, save_all_states=False, max_seconds=240)

        assert sum(run(make(family, 7, 2)).report["layer_sizes"]) == 2520
        with sample_local_peak((0, 1), os.environ, interval=.005) as peak:
            start = perf_counter()
            result = run(g)
            wall = perf_counter() - start
        report = result.report
        terminal = result.layer_samples.get(result.completed_depth, [])
        terminal_digest = None
        if terminal and len(terminal) == result.layer_sizes[-1]:
            assert len(set(map(tuple, terminal))) == len(terminal)
            terminal_digest = sha256(json.dumps(sorted(terminal), separators=(",", ":")).encode()).hexdigest()
        selection = report.get("execution_selection") or {}
        runtime = report.get("runtime_identity") or {}
        peak.pop("pci_bus_ids_by_rank", None)
        row = dict(graph=g.digest(), preset=preset, api_s=wall, peak=peak,
                   traversal_traffic=traversal_traffic(report),
                   terminal_set_sha256=terminal_digest, terminal_sample_count=len(terminal),
                   native_sha256=runtime.get("native_sha256"),
                   cuda_library_sha256=report.get("cuda_library_sha256") or runtime.get("cuda_library_sha256"),
                   live_screen=selection.get("live_screen") or (selection.get("screening") or {}).get("live_screen"),
                   pilot_s=selection.get("pilot_selection_seconds_this_call"),
                   selected=selection.get("selected"), skipped=selection.get("final_round_skipped"),
                   attempts=[{k: a.get(k) for k in ("candidate", "reason", "wall_seconds", "bayesian_completion",
                                                     "bayesian_retry", "bayesian_window", "live_decision")}
                             for a in selection.get("attempts", [])],
                   **{k: report.get(k) for k in ("status", "layer_sizes", "bfs_seconds", "sent_bytes",
                                                 "sent_messages", "terminal_states_sha256", "rank_layout",
                                                 "ambient_rank_domain", "topspin_rank_domain",
                                                 "orbit_block_stride", "orbit_reachable_states")})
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
            verified = False
            for field in ("terminal_states_sha256", "terminal_set_sha256"):
                if row[field] and earlier.get(field):
                    assert row[field] == earlier[field], field
                    verified = True
            if not verified:
                print(key, "TERMINAL_HASH_UNAVAILABLE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("family", choices=["matching", "reflection", "chord", "two_swaps"])
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--separation", type=int)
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
        measure(args.family, n, k, args.preset, args.reference, args.separation)
