"""Installed public API acceptance. Reference counts are used after traversal only."""
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

from multigpubfs import open_session
from multigpubfs.gpu_memory import sample_local_peak
from multigpubfs.graph_definition import from_cayleypy
from pilot_transfer import traversal_traffic
from rapaport_auto import graph

# TryDotAtwo/rapaport-m2-bfs-20261011, layers.csv, n=13, r=1, ordered by depth.
ARCHIVE = "6e5cb12028186d1fe205475bc4f8fa4b7608b36b"
REFERENCE = [
    1, 3, 5, 8, 13, 21, 33, 51,
    78, 118, 180, 273, 409, 607, 893, 1318,
    1947, 2856, 4161, 6039, 8765, 12705, 18332, 26342,
    37760, 54037, 77166, 109788, 155566, 219445, 307879, 429281,
    594206, 815100, 1107691, 1493639, 1998371, 2650196, 3482470, 4538797,
    5868493, 7524309, 9570942, 12080870, 15132063, 18809063, 23207538, 28433360,
    34590804, 41789189, 50138907, 59753281, 70742508, 83211213, 97248671, 112919996,
    130251762, 149123082, 169337001, 190572429, 212246502, 233715964, 254132206, 272567758,
    288487600, 301573694, 311205487, 316940008, 318189430, 314140781, 304420788, 289425864,
    270119145, 246882122, 219581469, 189363336, 158470130, 127822710, 98176599, 71112899,
    47990781, 29224723, 15030828, 5962008, 1569237, 199505, 7155, 40,
]


def convert(g):
    from cayleypy import CayleyGraph, CayleyGraphDef

    definition = CayleyGraphDef.create(g.action["generators"], central_state=g.start)
    case = CayleyGraph(definition, device="cpu", bit_encoding_width=None)
    if from_cayleypy(case).digest() != g.digest():
        raise ValueError("CayleyPy changed the permutation actions or the start")
    return case


def binary_basis(bits):
    """Dependent-looking involutions with an invertible change of GF(2) basis."""
    from multigpubfs import GraphDefinition
    start = list(range(2 * bits))
    moves = []
    for i in range(bits):
        move = start.copy()
        for b in ((0, i) if i else (0,)):
            j = 2 * b
            move[j], move[j + 1] = move[j + 1], move[j]
        moves.append(move)
    return GraphDefinition.permutation(moves, start)


def basis_distance(row):
    # x_j = z_j for j > 0, x_0 = sum z_j mod 2. A generator
    # toggles exactly one z, so the inverse word weight is exact.
    bits = []
    for j in range(0, len(row), 2):
        if sorted(row[j:j + 2]) != [j, j + 1]:
            raise ValueError("sample outside the pair orbit")
        bits.append(int(row[j] != j))
    return sum(bits[1:]) + (sum(bits) % 2)


def measure(preset, seconds, workload="permutation"):
    from multigpubfs.cayleypy_backend import NativeOptions, enable_native
    if any(k.startswith(("MGBFS_", "_MGBFS_")) for k in os.environ):
        raise RuntimeError("clear native overrides for the installed API pair")
    enable_native(NativeOptions(max_seconds=seconds))
    binary = workload == "binary"
    target = binary_basis(32) if binary else graph(13, 1)
    warm_graph = binary_basis(4) if binary else graph(7, 2)
    case, small = convert(target), convert(warm_graph)
    key = "permutation-" + preset
    with open_session(gpus=2, output_root=Path(key).resolve(), tune="auto") as session:
        def run(g):
            return g.bfs(session=session, gpus=2, preset=preset, save_all_states=False)
        warm = run(small)
        assert warm.bfs_completed and warm.num_vertices() == (1 << 4 if binary else 2520)
        with sample_local_peak((0, 1), os.environ, interval=.005) as peak:
            t = perf_counter()
            result = run(case)
            wall = perf_counter() - t
        sizes = list(result.layer_sizes)
        report = result.report
        from math import comb
        dimension = len(target.start) // 2
        reference = [comb(dimension, i) for i in range(dimension + 1)] if binary else REFERENCE
        if not sizes or sizes != reference[:len(sizes)] or result.graph_definition.digest() != target.digest():
            raise ValueError("the committed prefix disagrees with the independent oracle")
        if result.bfs_completed and (sizes != reference or sum(sizes) != (1 << dimension if binary else 6227020800)):
            raise ValueError("wrong full cardinality")
        rows = result.layer_samples.get(result.completed_depth, [])
        if hasattr(rows, "tolist"):
            rows = rows.reshape(-1, len(target.start)).tolist()
        if (len(rows) > sizes[-1] or len(set(map(tuple, rows))) != len(rows)
                or any(sorted(r) != sorted(target.start) for r in rows)):
            raise ValueError("invalid returned permutation set")
        if binary and (any(basis_distance(r) != len(sizes)-1 for r in rows)
                       or (result.bfs_completed and len(rows) != sizes[-1])):
            raise ValueError("wrong inverse weight or incomplete singleton terminal set")
        proof = dict(depth=len(sizes)-1, status=report.get("status"),
                     reference="independent GF(2) word weights" if binary else ARCHIVE,
                     all_recorded_layers_equal=True, sampled_rows=len(rows), all_rows_sampled=len(rows)==sizes[-1],
                     sample_sha256=sha256(json.dumps(sorted(rows), separators=(",", ":")).encode()).hexdigest())
        if peak.get("error"):
            raise ValueError("missing peak observation")
        peak.pop("pci_bus_ids_by_rank", None)
        selection = report.get("execution_selection") or {}
        runtime = report.get("runtime_identity") or {}
        # A completed pilot supplies production. In this case the native
        # traversal is nested in selection and must not be counted twice.
        complete_pilot = (selection.get("final_round_skipped") == "COMPLETE_FIXED_DOMAIN"
                          and result.bfs_completed and len(selection.get("attempts") or ()) == 1)
        accounting = dict(completed_in_pilot=complete_pilot)
        if complete_pilot:
            trial = selection["attempts"][0]
            native = report.get("bfs_seconds")
            pilot = selection.get("pilot_selection_seconds_this_call")
            arm = trial.get("wall_seconds")
            if all(isinstance(v, (float, int)) for v in (native, pilot, arm)) and 0 <= native <= arm <= pilot <= wall:
                accounting.update(native_s=native, pilot_launch_and_return_s=arm-native,
                                  selection_outside_arm_s=pilot-arm, api_outside_selection_s=wall-pilot)
        row = dict(api_accounting=accounting, graph=target.digest(), preset=preset, seconds=seconds, gpus=2, entry_point="CayleyGraph.bfs",
                   api_s=wall, peak=peak, layer_sizes=sizes, audit=proof, terminal_sample=rows,
                   terminal_sample_count=len(rows), traversal_traffic=traversal_traffic(report),
                   pilot_s=selection.get("pilot_selection_seconds_this_call", selection.get("seconds")),
                   native_sha256=runtime.get("native_sha256"),
                   cuda_library_sha256=report.get("cuda_library_sha256") or runtime.get("cuda_library_sha256"),
                   **{name: report.get(name) for name in (
                       "status", "reason", "backend", "bfs_seconds", "devices", "analytic_count_seconds",
                       "execution_selection", "capacity_recovery",
                       "segment_memory_by_rank", "rank_plans", "layer_committed_seconds", "terminal_states_sha256")})
        Path(key + ".json").write_text(json.dumps(row))


if __name__ == "__main__":
    import sys
    measure(sys.argv[1], int(sys.argv[2]), *sys.argv[3:])
