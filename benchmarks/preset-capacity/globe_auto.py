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
from multigpubfs.permutation_coordinates import PermutationCoordinates
from globe_oracle import oracle


def word_model(definition, world):
    """Static eligibility only. Neither launch evidence nor a traffic counter."""
    coords = PermutationCoordinates.compile(definition)
    actions = [tuple(g) for g in definition.action["generators"]]
    eligible = [i for i, move in enumerate(coords.inverse_moves)
                if all(c.weight % (64 * world) == 0 for c, _ in move if c.radix > 1)]
    distinct = set(actions)
    aligned = {actions[i] for i in eligible}
    return dict(scope="ordinary mixed predecessor descriptors on SM80+",
                strides=[c.weight for c in coords.components], domain=coords.domain,
                partitions=world, aligned_label_indices=eligible,
                labels=len(actions), aligned_labels=len(eligible),
                distinct_actions=len(distinct), aligned_distinct=len(aligned),
                full_words_per_owner=[((coords.domain + world - 1 - i) // world) // 64
                                      for i in range(world)])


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
                    word_model=word_model(result.graph_definition, 2),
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
                            "dense_pull_peer_payload_received_bytes","product_route_generators",
                            "bitmap_domain","bitmap_owner_layout","bitmap_owner_rows")} |
                           {"tx_bytes": (rank.get("packet_transport") or {}).get("submitted_payload_bytes")}
                           for rank in ranks])
        Path("globe.json").write_text(json.dumps(data))
        print(data, flush=True)
        assert exact and not peak.get("error")
