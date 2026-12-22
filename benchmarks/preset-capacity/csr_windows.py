"""Compare installed revisions in order using the same output parent and pressure."""
from array import array
import json
import os
from pathlib import Path
import sys
from time import perf_counter

from multigpubfs import CsrDataset, open_session
from multigpubfs.gpu_memory import sample_local_peak
import paired

CLAIM_PAIR = os.getenv("BFS_BENCH_CSR_CLAIMS") == "1"
WIDTH = 16384 if CLAIM_PAIR else 4096
LEVELS = 16
HALF = WIDTH * LEVELS


def layer(d):
    if d == 0:
        return {0}
    left = range(1 + (d - 1) * WIDTH, 1 + d * WIDTH)
    return set(left) | {i + HALF for i in left}


def build():
    offsets = array("Q", [0])
    edges = array("Q", sorted(layer(1)))
    offsets.append(len(edges))
    for side in (0, 1):
        for i in range(HALF):
            # A matching edge covers every next-layer vertex. All other
            # endpoints stay in that layer, including duplicates and peers.
            base = 1 + min(i // WIDTH + 1, LEVELS - 1) * WIDTH
            if CLAIM_PAIR:
                # Rank 0 mixes owners, rank 1 is reached from the root and
                # claims locally. Vary the row boundary and include singletons,
                # repeated bits, word crossings and an unaligned hub tail.
                degree = 65539 if i % WIDTH == 0 else (1, 62, 128, 193)[i % 4]
                for j in range(degree):
                    peer = side == 0 and j % 8 == 7
                    offset = j % 64 if i % 5 else (j * 137) % WIDTH
                    edges.append(base + (side ^ peer) * HALF + (i + offset) % WIDTH)
            else:
                edges.extend(base + (side ^ (j % 4 == 3)) * HALF + (i + j % 64) % WIDTH for j in range(96))
            offsets.append(len(edges))
    return CsrDataset.from_csr(offsets, edges, Path("dataset"), shards=2)


def main(arm):
    paired.require(arm in ("before", "after") and not any(
        k.startswith(("MGBFS_", "_MGBFS_")) for k in os.environ), "automatic plans only")
    previous = json.loads(Path("before.json").read_text()) if arm == "after" else None
    dataset = CsrDataset.from_files([Path(p) for p in previous["files"]]) if previous else build()
    root = Path(arm).absolute()
    root.mkdir()
    with open_session(devices=(0, 1), output_root=root / "session") as session:
        def call(name):
            return session.traverse_csr(dataset, root=0, save_all_states=True, max_seconds=120, output=root / name)

        paired.require(call("warm").status == "COMPLETE", "warmup")
        # Read the resident reserve to size the external CUDA allocation only.
        # The measured public call obtains its own live inventory.
        native, env = session._native_runtime()
        rows = session._live_inventory(native, (0, 1), env)
        target = max(r["additional_reserve_bytes"] + shard._byte_length
                            for r, shard in zip(rows, dataset.shards, strict=True)) + (1 << 30) + (23 << 20)
        os.environ["BFS_BENCH_FREE_MIB"] = str(target >> 20)
        allocations = [r["allocated_bytes"] for r in previous["pressure"]] if previous else []
        with paired.pressure(allocations) as (holder, info):
            if not previous:
                paired.require(info["target_free_bytes"] == (target >> 20) << 20, "pressure target")
            print("pressure", target, [v["observed_free_bytes"] for v in info["devices"]], flush=True)
            if previous:
                for a, b in zip(previous["pressure"], info["devices"], strict=True):
                    paired.require(a["device_sha256"] == b["device_sha256"] and
                                   a["allocated_bytes"] == b["allocated_bytes"], "pressure mismatch")
            with sample_local_peak((0, 1), os.environ, interval=.005) as peak:
                t = perf_counter()
                result = call("timed")
                wall = perf_counter() - t
            paired.require(holder.poll() is None, "pressure lost")
        paired.require(result.status == "COMPLETE" and len(result.layer_sizes) == LEVELS + 1, "coverage")
        for d, n in enumerate(result.layer_sizes):
            ids = list(result.iter_ids(d))
            paired.require(n == len(ids) == len(layer(d)) and set(ids) == layer(d), "incorrect layer")
        batch = json.loads((root / "timed/launch.json").read_text())["batch"]
        record = dict(files=[str(s.path) for s in dataset.shards], pressure=info["devices"],
                      shards=[s.sha256 for s in dataset.shards], api_s=wall, bfs_s=result.bfs_seconds,
                      batch=batch, peak=peak, counts=list(result.layer_sizes), exact_sets=True,
                      route=result.report.get("csr_packet_batching_selection"))
        if CLAIM_PAIR:
            endpoint = result.report["csr_endpoint_selection"]
            record.update(endpoint=endpoint, edges=sum(s.edge_count for s in dataset.shards),
                          states_per_second=(sum(result.layer_sizes) - 1) / result.bfs_seconds)
            record["transport"] = [
                {k: rank["segment_memory"][k] for k in ("remote_candidate_payload_bytes",
                    "remote_nccl_send_calls", "remote_submitted_nccl_bytes", "remote_submitted_nccl_metadata_bytes")}
                for rank in result.rank_reports]
            paired.write(Path(arm + ".json"), record)
            paired.require(endpoint["ranks"][0]["auto_remote_only_exercised"]
                           and endpoint["ranks"][1]["auto_local_shard_exercised"], "claim routes not exercised")
        else:
            paired.write(Path(arm + ".json"), record)
        print(arm, batch, wall, result.bfs_seconds, peak.get("peak_bytes_by_rank"), flush=True)
        paired.require(peak.get("samples", 0) >= 3 and not peak.get("error"), "NVML")


if __name__ == "__main__":
    main(sys.argv[1])
