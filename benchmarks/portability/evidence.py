"""Read published results only. Physical utilization is device-wide, not process attribution."""
import io
import json
import re
import tarfile
import sys
from urllib.request import urlopen


def rank_traffic(row):
    # Segmented reports count submissions at the NCCL boundary. Metadata
    # is already included. Never impute missing ranks or add payload again.
    ranks = row.get("segment_memory_by_rank")
    if not isinstance(ranks, list) or not ranks or not all(isinstance(r, dict) for r in ranks):
        return {}
    devices = row.get("devices")
    widths = [row[k] for k in ("world", "selected_gpus") if row.get(k) is not None]
    if isinstance(devices, list):
        widths.append(len(devices))
    if not widths or any(type(w) is not int or w != len(ranks) for w in widths):
        return {}
    if any("rank" in r for r in ranks):
        if (any(type(r.get("rank")) is not int for r in ranks)
                or sorted(r["rank"] for r in ranks) != list(range(len(ranks)))):
            return {}
        ranks = sorted(ranks, key=lambda r: r["rank"])
    out = {"executed_ranks": len(ranks)}
    out["transfer_scope"] = [rank.get("remote_payload_transfers_scope") for rank in ranks]
    for field in ("remote_submitted_nccl_bytes", "remote_submitted_nccl_metadata_bytes",
                  "remote_candidate_payload_bytes", "remote_records_sent", "remote_nccl_send_calls", "peak_live_rows"):
        values = [rank.get(field) for rank in ranks]
        if all(type(n) is int and n >= 0 for n in values):
            out[field + "_by_rank"] = values
    if "remote_submitted_nccl_bytes_by_rank" in out:
        out["nccl_submitted_bytes"] = sum(out["remote_submitted_nccl_bytes_by_rank"])
    return out


def summarize(row):
    keys = ("case", "gpus", "status", "stage", "failure", "backend", "devices", "vertices",
            "completed_depth", "total_s", "api_s", "pilot_s", "bfs_seconds", "sent_bytes",
            "sent_messages", "allocation_evidence", "device_execution")
    out = {k: row[k] for k in keys if k in row}
    out["cardinality_verified"] = (row.get("verification") or {}).get("cardinality_verified")
    out["peak_bytes"] = (row.get("peak") or {}).get("peak_bytes_by_rank")
    out.update(rank_traffic(row))
    if all(row.get(k) is not None for k in ("observe_started_unix_ns", "bfs_start_s", "bfs_end_s")):
        counters = {}
        for stamp, device, utilization, *_ in row.get("monitor", []):
            offset = (stamp - row["observe_started_unix_ns"]) / 1e9
            if row["bfs_start_s"] <= offset <= row["bfs_end_s"] and utilization is not None:
                counters.setdefault(int(device), []).append(utilization)
        out["physical_api_window"] = {i: dict(samples=len(v), mean_util_percent=sum(v)/len(v),
                                                 peak_util_percent=max(v)) for i, v in counters.items()}
    selection = row.get("execution_selection") or {}
    out["selected"] = selection.get("selected")
    # Separate shortlisting from final trials. Nested records can include
    # the same attempt more than once, so never total their clocks here.
    def stages(node, path):
        if not isinstance(node, dict):
            return
        if isinstance(node.get("attempts"), list):
            attempts = node["attempts"]
            yield dict(path=path, status=node.get("status"), scope=node.get("scope"),
                       seconds=node.get("seconds"), count=len(attempts),
                       trials=[{k: a[k] for k in ("key", "arm", "candidate", "reason", "status",
                               "commit_seconds", "wall_seconds", "seconds", "depth", "completed_depth")
                               if k in a and isinstance(a[k], (str, int, float))}
                               for a in attempts if isinstance(a, dict)])
        for name, child in node.items():
            if isinstance(child, dict):
                yield from stages(child, path + "." + name)
    out["stages"] = list(stages(selection, "selection"))
    out["policy_fields"] = sorted(selection)
    return out


def main():
    dataset = "TryDotAtwo/MultiGPUBFS-results"
    if sys.argv[1:]:
        # Revisit selected immutable observations without downloading the dataset.
        for item in sys.argv[1:]:
            if not re.fullmatch(r"[0-9a-f]{40}/[0-9]+", item):
                raise ValueError("expected revision/run")
            revision, run = item.split("/")
            path = f"runs/portability-{run}/observation.tar.gz"
            read_archive(dataset, revision, path, run)
        return
    with urlopen(f"https://huggingface.co/api/datasets/{dataset}") as response:
        index = json.load(response)
    revision = index["sha"]
    print("HF_REVISION", revision)
    for item in index["siblings"]:
        path = item["rfilename"]
        match = re.fullmatch(r"runs/portability-([0-9]+)/observation.tar.gz", path)
        if not match:
            continue
        read_archive(dataset, revision, path, match[1])


def read_archive(dataset, revision, path, run):
    url = f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/{path}"
    with urlopen(url) as response, tarfile.open(fileobj=io.BytesIO(response.read()), mode="r:gz") as tf:
        source = json.load(tf.extractfile("source.json"))
        results = json.load(tf.extractfile("comparison.json"))
        for key, row in results.items():
            print("OBS", run, key, row.get("source") or source["source"], json.dumps(summarize(row)), flush=True)


if __name__ == "__main__":
    main()
