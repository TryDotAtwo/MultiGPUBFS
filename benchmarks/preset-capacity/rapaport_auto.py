"""Public Rapaport M2(15,4) pair. Run once per preset in separate processes on one host."""
import argparse
import json
import math
import os
from pathlib import Path
from time import perf_counter

from multigpubfs import GraphDefinition, open_session
from multigpubfs.gpu_memory import sample_local_peak
from multigpubfs.production_selection import NativeSelectionError


# Archived rapaport-m2-layers.csv, case rapaport_m2:n15:r4, depths 0..109.
REFERENCE = [
    1, 3, 5, 8, 13, 21, 33, 51,
    78, 118, 180, 273, 409, 607, 889, 1294,
    1871, 2667, 3748, 5214, 7226, 9973, 13663, 18639,
    25383, 34547, 47014, 63848, 86488, 117083, 158575, 214754,
    290372, 391829, 527874, 709838, 951761, 1270741, 1688134, 2231927,
    2937056, 3845252, 5006066, 6476877, 8329380, 10649381, 13534872, 17099003,
    21471733, 26803969, 33269320, 41064081, 50403005, 61527175, 74705575, 90232432,
    108423055, 129634505, 154231833, 182596398, 215146301, 252324881, 294527841, 342229713,
    395887587, 455883270, 522662042, 596593550, 677904855, 766741043, 863014685, 966331064,
    1076017970, 1191037179, 1310539494, 1433486727, 1558043679, 1681753286, 1801643720, 1914247415,
    2016150876, 2104133584, 2175177646, 2227463390, 2260328064, 2272299914, 2261279344, 2225625520,
    2164423089, 2077618503, 1966827293, 1834925755, 1685234989, 1521221047, 1346924515, 1167219258,
    987301602, 811807952, 644918581, 491335171, 355826156, 241292665, 149238712, 80766440,
    35791152, 11624845, 2315965, 218673, 6848, 29,
]


def graph(n, k):
    actions = []
    for swaps in ((0,), range(0, n - 1, 2), range(1, n - 1, 2)):
        move = list(range(n))
        for j in swaps:
            move[j], move[j + 1] = move[j + 1], move[j]
        actions.append(move)
    return GraphDefinition.permutation(
        actions, list(range(n - k)) + [n - k] * k, name=f"rapaport_m2:n{n}:r{k}",
        generator_names=["S", "I", "K"], expected_max_unique_states=math.factorial(n) // math.factorial(k),
    )


def run(preset, seconds, cayleypy=False):
    if any(k.startswith(("MGBFS_", "_MGBFS_")) for k in os.environ):
        raise RuntimeError("Clear native tuning overrides before acceptance")
    case = graph(15, 4)
    small = graph(7, 2)
    if cayleypy:
        from cayleypy import CayleyGraph, CayleyGraphDef
        from multigpubfs.cayleypy_backend import NativeOptions, enable_native

        enable_native(NativeOptions(max_seconds=seconds))

        def convert(g):
            definition = CayleyGraphDef.create(g.action["generators"], central_state=g.start)
            return CayleyGraph(definition, device="cpu", bit_encoding_width=None)

        small, case = convert(small), convert(case)
    with open_session(gpus=2, output_root=Path("session-" + preset).resolve()) as session:
        def traverse(g):
            if cayleypy:
                return g.bfs(session=session, gpus=2, preset=preset, save_all_states=False)
            return session.traverse(g, preset=preset, save_all_states=False, max_seconds=seconds)

        warm = traverse(small)
        assert warm.bfs_completed and warm.num_vertices() == 2520
        with sample_local_peak((0, 1), os.environ, interval=.005) as peak:
            start = perf_counter()
            try:
                result = traverse(case)
            except NativeSelectionError as exc:
                Path(f"refused-{preset}.json").write_text(json.dumps(dict(
                    graph=case.digest(), preset=preset, reason=str(exc),
                    attempts=[{k: a.get(k) for k in ("candidate", "reason", "last_depth",
                                                      "scope", "fixed_domain", "comparison_excluded")}
                              for a in exc.selection.get("attempts", [])])))
                raise
            wall = perf_counter() - start
        report = result.report
        selection = report.get("execution_selection") or {}
        sizes = list(result.layer_sizes)
        terminal = result.layers.get(109, result.layer_samples.get(109, []))
        if hasattr(terminal, "tolist"):
            terminal = terminal.tolist()
        definition = result.graph_definition if cayleypy else case
        record = dict(
            graph=definition.digest(), preset=preset, max_seconds=seconds, api_s=wall, peak=peak,
            entry_point="CayleyGraph.bfs" if cayleypy else "session.traverse",
            plan=selection.get("selected"), selection_status=selection.get("status"),
            capacity_reason=selection.get("capacity_reason"), prefix_choice=selection.get("prefix_choice"),
            allocation=report.get("orbit_full_domain_allocation"),
            pilot_s=selection.get("pilot_selection_seconds_this_call"),
            candidates=selection.get("candidates"),
            screening_stop=selection.get("screening_stop"),
            screening_deferred_candidates=selection.get("screening_deferred_candidates"),
            orbit_pressure_screen=selection.get("orbit_pressure_screen"),
            final_round_skipped=selection.get("final_round_skipped"),
            speed_status=selection.get("speed_status"),
            early_completion={k: (selection.get("early_completion") or {}).get(k)
                              for k in ("candidate", "budget_seconds", "reason", "wall_seconds")},
            attempts=[{k: a.get(k) for k in ("candidate", "reason", "scope", "last_depth", "commit_seconds",
                                             "admission", "wall_seconds")}
                      for a in selection.get("attempts", [])],
            terminal_109=sorted(terminal), exact_prefix=bool(sizes) and sizes == REFERENCE[:len(sizes)],
            **{k: report.get(k) for k in (
                "backend", "status", "reason", "layer_sizes", "bfs_seconds", "layer_committed_seconds",
                "orbit_storage_bits_per_state", "orbit_guarded_minimum_bytes_by_rank", "allocated_bytes_by_device",
                "sent_bytes", "sent_messages", "terminal_states_sha256",
            )},
        )
        Path(f"rapaport-{preset}.json").write_text(json.dumps(record))
        print(preset, report["status"], len(sizes), sum(sizes), result.execution_backend, wall, flush=True)
        assert record["exact_prefix"] and not peak.get("error")
        if result.bfs_completed:
            assert sizes == REFERENCE and result.num_vertices() == 54_486_432_000
            if terminal:
                assert len(set(map(tuple, terminal))) == len(terminal) <= 29
                assert all(sorted(row) == list(range(11)) + [11] * 4 for row in terminal)
        other = Path("rapaport-" + ("balanced" if preset == "maxmemory" else "maxmemory") + ".json")
        if other.exists():
            control = json.loads(other.read_text())
            assert control["graph"] == definition.digest() and control["max_seconds"] == seconds
            if len(terminal) == len(control["terminal_109"]) == 29:
                assert sorted(terminal) == control["terminal_109"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("preset", choices=("balanced", "maxmemory"))
    parser.add_argument("--seconds", type=int, default=2400)
    parser.add_argument("--cayleypy", action="store_true")
    args = parser.parse_args()
    run(args.preset, args.seconds, args.cayleypy)
