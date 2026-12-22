"""Scale CayleyPy's heisenberg_growth family beyond the bundled CSV."""
import json
from math import comb
import os
from pathlib import Path
from time import perf_counter

from cayleypy import CayleyGraph
from cayleypy.graphs_lib import MatrixGroups
from multigpubfs import open_session
from multigpubfs.cayleypy_backend import NativeOptions, enable_native
from multigpubfs.gpu_memory import sample_local_peak


def oracle(n):
    # Each elementary move toggles one bit of x or y. The corner z is
    # the parity of ordered matching x_i,y_i pairs. Overlap allows both
    # parities by changing order. With disjoint nonempty support one
    # extra pair of equal moves encloses a matching singleton, costing
    # exactly two. Empty support needs a four-move commutator for z=1.
    m = n - 2
    assert m >= 5
    sizes = [0] * (2*m + 1)
    for h in range(2*m + 1):
        disjoint = comb(m, h) * 2**h
        sizes[h] += 2 * comb(2*m, h) - disjoint
        if disjoint:
            sizes[h + 2 if h else 4] += disjoint
    assert sum(sizes) == 2**(2*m+1)
    return sizes


def verify_terminal(result, n):
    checks = {}
    for depth in (2*n-4, 2*n-5):
        sample = result.layer_samples.get(depth)
        if sample is None:
            checks[depth] = "unavailable"
            continue
        rows = set()
        for matrix in sample.tolist():
            row = tuple(v for line in matrix for v in line)
            assert set(row) <= {0, 1}
            assert all(matrix[i][j] == int(i == j) for i in range(n) for j in range(n)
                       if not (i == 0 and j > 0 or i < n-1 and j == n-1))
            assert sum(matrix[0][1:-1]) + sum(line[-1] for line in matrix[1:-1]) == depth
            rows.add(row)
        assert len(rows) == len(sample)
        checks[depth] = "full" if len(rows) == result.layer_sizes[depth] else "sample"
    return checks


def graph(n):
    return CayleyGraph(MatrixGroups.heisenberg(n=n, modulo=2), device="cpu")


if __name__ == "__main__":
    assert not any(k.startswith(("MGBFS_", "_MGBFS_")) for k in os.environ)
    n = 16
    target, expected = graph(n), oracle(n)
    enable_native(NativeOptions(max_seconds=480))
    with open_session(gpus=2, output_root=Path("session").resolve()) as session:
        opts = dict(session=session, gpus=2, preset="balanced", save_all_states=False)
        assert graph(7).bfs(**opts).layer_sizes == oracle(7)
        with sample_local_peak((0, 1), os.environ, interval=.005) as peak:
            start = perf_counter()
            result = target.bfs(**opts)
            wall = perf_counter() - start
        r = result.report
        selection = r.get("execution_selection") or {}
        analytic = r["backend"].startswith("analytic_")
        exact = result.bfs_completed and result.layer_sizes == expected
        data = dict(n=n, modulo=2, graph=result.graph_definition.digest(),
                    labels=result.graph_definition.generator_count, status=r["status"],
                    reason=r.get("reason"), layers=result.layer_sizes, expected=expected,
                    exact_counts=exact, terminal=verify_terminal(result, n) if exact else {},
                    peak=peak, backend=r["backend"], api_s=wall, bfs_s=r.get("bfs_seconds"),
                    layer_committed_seconds=r.get("layer_committed_seconds"),
                    reached=sum(result.layer_sizes),
                    analytic_count_seconds=r.get("analytic_count_seconds"),
                    center_dimension=r.get("center_dimension"),
                    quotient_dimension=r.get("quotient_dimension"),
                    noncommuting_pairs=r.get("noncommuting_pairs"),
                    states_per_second=((sum(result.layer_sizes)-1) / r["bfs_seconds"]
                                       if not analytic and exact and r.get("bfs_seconds") else None),
                    plan=selection.get("selected"), selection_status=selection.get("status"),
                    pilot_s=selection.get("pilot_selection_seconds_this_call"),
                    attempts=[{k: a.get(k) for k in ("candidate", "reason", "scope", "last_depth",
                                                     "commit_seconds", "wall_seconds", "comparison_excluded")}
                              for a in selection.get("attempts", [])],
                    ranks=[{k: rank.get(k) for k in ("bitmap_coordinate_codec", "bitmap_domain",
                           "bitmap_owner_rows", "bitmap_storage_bits_per_state", "bitmap_storage_bytes",
                           "dense_pull_layers", "bitmap_logical_owner")} |
                           {"direct_binary": bool(rank.get("bitmap_affine_binary_generation")),
                            "direct_sparse": bool(rank.get("bitmap_affine_sparse_generation")),
                            "packets": (rank.get("packet_transport") or {}).get("submitted_packets"),
                            "tx_bytes": (rank.get("packet_transport") or {}).get("submitted_payload_bytes")}
                           for rank in r.get("segment_memory_by_rank", [])])
        Path("heisenberg.json").write_text(json.dumps(data))
        print(data, flush=True)
        assert exact and not peak.get("error")
        assert list(data["terminal"].values()) == ["full", "full"]
