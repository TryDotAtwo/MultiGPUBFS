"""Exercise the real graph-plan ABI on declared rank inventories, without a GPU."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from multigpubfs.graph_definition import GraphDefinition


def main(native):
    capabilities = json.loads(subprocess.check_output([native, "key-info"]))
    assert capabilities["path_queue_envelope_v1"]
    options = dict(os.environ, MGBFS_GENERIC_PATH_MAXMEMORY="1", MGBFS_GENERIC_PATH_APPEND_ONLY="1",
                   MGBFS_EXPERIMENTAL_SEGMENTED24="1", MGBFS_SEGMENT_STRATEGY="batch",
                   MGBFS_SEGMENT_HASH_SERIES="1", MGBFS_SEGMENT_PACKET_RING_SLOTS="3",
                   MGBFS_SEGMENT_PACKET_RX_SLOTS="3", MGBFS_SEGMENT_PACKET_CONTROL_ADDR="127.0.0.1:8501",
                   MGBFS_GENERIC_GENERATOR="cuda", MGBFS_GENERIC_HISTORY="hash",
                   MGBFS_GENERIC_TRANSPORT="full", MGBFS_GENERIC_SORT="none")
    with tempfile.TemporaryDirectory() as root:
        path = Path(root) / "graph.json"
        ranks = Path(root) / "inventory.json"

        def graph(n):
            start = list(range(n))
            path.write_text(GraphDefinition.permutation(
                [start[1:] + start[:1], start[1::-1] + start[2:], start[-1:] + start[:-1]], start).to_json())
        def plan(counts, window=False, dual=False, cap=None, requested=None):
            env = dict(options, MGBFS_GENERIC_PATH_WINDOW=str(int(window)),
                       MGBFS_GENERIC_PATH_BIDIRECTIONAL=str(int(dual)),
                       MGBFS_GENERIC_PATH_BYTE_TARGETS=str(int(dual)))
            env["MGBFS_SEGMENT_WINDOW_V1" if window else "MGBFS_SEGMENT_NEAREST_V1"] = "1"
            inventory = [dict(device=i, free_bytes=(4 + i) << 30, total_bytes=8 << 30,
                              sm_count=c, threads_per_sm=1024) for i, c in enumerate(counts)]
            ranks.write_text(json.dumps(inventory))
            if cap is not None:
                env["MGBFS_SEGMENT_QUEUE_CAP"] = str(cap)
            cmd = [native, "graph-plan", str(path), str(ranks), "2", "auto"]
            if requested is not None:
                cmd.append(str(requested))
            result = json.loads(subprocess.check_output(cmd, env=env))
            note = result.get("path_queue_admission")
            if requested is not None:
                assert note is None and all(p["batch"] == requested for p in result["rank_plans"])
                return
            assert note and note["method"] == "SEGMENTED_PATH_RESOURCE_ENVELOPE_V1"
            assert note["resident_thread_limits"] == [x * 1024 for x in counts]
            for i, (p, inv) in enumerate(zip(result["rank_plans"], inventory, strict=True)):
                assert p["batch"] == note["batch"] and p["capacity"] <= note["max_history_rows_by_rank"][i]
                assert p["queue_capacity"] == note["queue_rows"] == max(3, (p["batch"] * 3 + len(counts)-1)//len(counts))
                if cap is not None:
                    assert p["queue_capacity"] <= cap
                if note["domain_fits_each_minimum_queue_plan"]:
                    assert p["capacity"] == note["max_history_rows_by_rank"][i]
                used = (1 + dual) * p["device_bytes"] - (result.get("shared_path_queue_bytes") or 0)
                assert used + result["path_workspace_bytes"] + result["additional_reserve_bytes"] <= inv["free_bytes"]
            print("PATH_QUEUE", window, dual, cap, json.dumps(note, separators=(",", ":")))
            return note
        graph(33)
        light = plan([4, 5])
        heavy = plan([4, 40])
        assert light["batch"] < heavy["batch"]
        plan([4, 40], requested=977)
        constrained = plan([2, 4, 5, 6, 8], window=True, dual=True, cap=103)
        assert constrained["producer_rows"] <= 4 * 103
        graph(6)
        small = plan([7, 3])
        assert small["domain_fits_each_minimum_queue_plan"]
        print("PATH_QUEUE_CONSUMER_OK")


if __name__ == "__main__":
    main(sys.argv[1])
