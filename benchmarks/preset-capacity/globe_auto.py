"""Public CayleyPy Globe(11,1) with the original 26 labels and no plan overrides."""
import json
import os
from pathlib import Path
from time import perf_counter

from cayleypy import CayleyGraph
from cayleypy.puzzles.globe import globe_puzzle
from multigpubfs import open_session
from multigpubfs.cayleypy_backend import enable_native, NativeOptions
from multigpubfs.gpu_memory import sample_local_peak
from globe_oracle import oracle


if __name__ == "__main__":
    assert not any(k.startswith(("MGBFS_", "_MGBFS_")) for k in os.environ)
    expected, last, previous = oracle(11)
    print("Oracle", expected, flush=True)
    graph = CayleyGraph(globe_puzzle(11, 1), device="cpu")
    warm = CayleyGraph(globe_puzzle(3, 1), device="cpu")
    enable_native(NativeOptions(max_seconds=480))
    with open_session(gpus=2, output_root=Path("session").resolve()) as session:
        opts = dict(session=session, gpus=2, preset="balanced", save_all_states=False)
        assert warm.bfs(**opts).layer_sizes == oracle(3)[0]
        with sample_local_peak((0, 1), os.environ, interval=.005) as peak:
            start = perf_counter()
            result = graph.bfs(**opts)
            wall = perf_counter() - start
        r = result.report
        selection = r.get("execution_selection") or {}
        checks = {}
        for d, ref in [(len(expected)-1, last), (len(expected)-2, previous)]:
            sample = result.layer_samples.get(d)
            if sample is not None and ref is not None:
                rows = set(map(tuple, sample.tolist()))
                assert rows <= ref and len(rows) == len(sample)
                checks[d] = "full" if rows == ref else "sample"
            else:
                checks[d] = "unavailable"
        exact = result.bfs_completed and result.layer_sizes == expected
        ranks = r.get("segment_memory_by_rank", [])
        data = dict(graph=result.graph_definition.digest(), labels=result.graph_definition.generator_count,
                    status=r["status"], reason=r.get("reason"), layers=result.layer_sizes,
                    expected=expected, exact_counts=exact, terminal=checks, peak=peak,
                    backend=r["backend"], api_s=wall, bfs_s=r.get("bfs_seconds"),
                    plan=selection.get("selected"), selection_status=selection.get("status"),
                    pilot_s=selection.get("pilot_selection_seconds_this_call"),
                    screening_stop=selection.get("screening_stop"),
                    schedule=selection.get("mixed_pull_schedule"),
                    attempts=[{k: a.get(k) for k in ("candidate","reason","scope","last_depth","commit_seconds",
                                                      "budget_seconds","wall_seconds","comparison_excluded")}
                              for a in selection.get("attempts", [])],
                    ranks=[{k: rank.get(k) for k in ("dense_pull_action","dense_pull_layers","admitted_batch",
                            "dense_pull_peer_payload_received_bytes")} |
                           {"tx_bytes": (rank.get("packet_transport") or {}).get("submitted_payload_bytes")}
                           for rank in ranks])
        Path("globe.json").write_text(json.dumps(data))
        print(data, flush=True)
        assert exact and not peak.get("error")
