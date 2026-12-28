"""Read published results only. Physical utilization is device-wide, not process attribution."""
import io
import json
import re
import tarfile
from urllib.request import urlopen


def summarize(row):
    keys = ("case", "gpus", "status", "stage", "failure", "backend", "devices", "vertices",
            "completed_depth", "total_s", "api_s", "pilot_s", "bfs_seconds", "sent_bytes",
            "sent_messages", "allocation_evidence", "device_execution")
    out = {k: row[k] for k in keys if k in row}
    out["cardinality_verified"] = (row.get("verification") or {}).get("cardinality_verified")
    out["peak_bytes"] = (row.get("peak") or {}).get("peak_bytes_by_rank")
    if all(row.get(k) is not None for k in ("observe_started_unix_ns", "bfs_start_s", "bfs_end_s")):
        counters = {}
        for stamp, device, utilization, *_ in row.get("monitor", []):
            offset = (stamp - row["observe_started_unix_ns"]) / 1e9
            if row["bfs_start_s"] <= offset <= row["bfs_end_s"] and utilization is not None:
                counters.setdefault(int(device), []).append(utilization)
        out["physical_api_window"] = {i: dict(samples=len(v), mean_util_percent=sum(v)/len(v),
                                                 peak_util_percent=max(v)) for i, v in counters.items()}
    return out


def main():
    dataset = "TryDotAtwo/MultiGPUBFS-results"
    with urlopen(f"https://huggingface.co/api/datasets/{dataset}") as response:
        index = json.load(response)
    revision = index["sha"]
    print("HF_REVISION", revision)
    for item in index["siblings"]:
        path = item["rfilename"]
        match = re.fullmatch(r"runs/portability-([0-9]+)/observation.tar.gz", path)
        if not match:
            continue
        url = f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/{path}"
        with urlopen(url) as response, tarfile.open(fileobj=io.BytesIO(response.read()), mode="r:gz") as tf:
            source = json.load(tf.extractfile("source.json"))
            results = json.load(tf.extractfile("comparison.json"))
            for row in results.values():
                print("OBS", match[1], source["source"], json.dumps(summarize(row)), flush=True)


if __name__ == "__main__":
    main()
