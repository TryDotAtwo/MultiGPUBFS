"""Run on the Vast host: python real_csr.py prepare, then before and after.

Source and citation: https://snap.stanford.edu/data/soc-LiveJournal1.html
J. Leskovec and A. Krevl, SNAP Datasets, Stanford, 2014.
Keep the prepared files on the same host. Publish only the summary JSONs.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

URL = "https://snap.stanford.edu/data/soc-LiveJournal1.txt.gz"
N, E = 4847571, 68993773


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def prepare():
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import shortest_path
    from multigpubfs import CsrDataset

    source = Path("soc-LiveJournal1.txt.gz")
    if not source.exists():
        subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", "live.part", URL], check=True)
        Path("live.part").rename(source)
    with source.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    edges = np.loadtxt(source, dtype=np.int32)
    require(edges.shape == (E, 2) and edges.min() == 0, "unexpected SNAP input")
    # Preserve each arc, including loops, in input order within each row.
    if edges.max() >= N:
        labels = np.unique(edges)
        require(len(labels) == N, "unexpected vertex count")
        edges = np.searchsorted(labels, edges).astype(np.int32)
    require(edges.max() == N - 1, "unexpected vertex range")
    src, dst = edges.T
    if np.any(src[:-1] > src[1:]):
        dst = dst[np.argsort(src, kind="stable")]
    offsets = np.empty(N + 1, dtype=np.int32)
    offsets[0] = 0
    np.cumsum(np.bincount(src, minlength=N), out=offsets[1:])
    adj = csr_matrix((np.ones(E, dtype=np.uint8), dst, offsets), shape=(N, N))
    distance = shortest_path(adj, directed=True, indices=0, method="D", unweighted=True)
    reached = np.isfinite(distance)
    visits = int(np.diff(offsets)[reached].sum())
    distance[~reached] = -1
    np.save("distance.npy", distance.astype(np.int32))
    print("oracle", reached.sum(), visits, flush=True)
    dataset = CsrDataset.from_csr(memoryview(offsets), memoryview(np.ascontiguousarray(dst)),
                                  Path("dataset"), shards=2)
    metadata = dict(url=URL, sha256=digest, vertices=N, directed_edges=E, root=0,
                    reachable_edges=visits, shards=[s.sha256 for s in dataset.shards])
    Path("input.json").write_text(json.dumps(metadata))


def measure(arm, *, external=False):
    from multigpubfs import CsrDataset, open_session
    from multigpubfs.gpu_memory import sample_local_peak

    require(not any(k.startswith(("MGBFS_", "_MGBFS_")) for k in os.environ), "expected automatic settings")
    data = json.loads(Path("input.json").read_text())
    dataset = CsrDataset.from_files([Path(f"dataset/rank-{i}.mgcsr") for i in range(2)])
    require(data["shards"] == [s.sha256 for s in dataset.shards], "input changed")
    if arm == "snapshot":
        dataset = dataset.session_snapshot(max_bytes=17 << 30)
    distance = np.load("distance.npy")
    expected = np.bincount(distance[distance >= 0]).tolist()
    output = Path(arm).resolve()
    output.mkdir()
    with open_session(gpus=2, output_root=output / "session") as session:
        def run(name):
            return session.traverse_csr(dataset, root=data["root"], save_all_states=True, max_seconds=300,
                                        output=output / name)

        warm = run("warm")
        require(warm.status == "COMPLETE", "warmup failed")
        with sample_local_peak((0, 1), os.environ, interval=.005) as peak:
            t = perf_counter()
            result = run("timed")
            wall = perf_counter() - t
        require(result.status == "COMPLETE" and list(result.layer_sizes) == expected, "incorrect coverage")
        # iter_ids validates owner bounds. Membership plus uniqueness and the
        # exact layer count prove equality without scanning all N IDs per layer.
        for depth, count in enumerate(expected):
            actual = np.fromiter(result.iter_ids(depth), dtype=np.int64)
            actual.sort()
            require(actual.size == count and np.all(actual[1:] > actual[:-1])
                    and np.all(distance[actual] == depth),
                    f"incorrect set at depth {depth}")
        traffic = []
        for rank in result.rank_reports:
            if arm == "snapshot":
                require(rank["csr_setup"]["sealed_snapshot_reused"], "snapshot not reused")
            packet = rank["segment_memory"].get("packet_transport") or {}
            counters = {k: packet[k] for k in ("submitted_packets", "submitted_payload_bytes",
                                                "submitted_bytes", "submitted_descriptor_bytes")}
            require(counters["submitted_bytes"] == counters["submitted_payload_bytes"]
                    + counters["submitted_descriptor_bytes"], "inconsistent peer traffic")
            traffic.append(counters)
        stats = dict(source=data, backend=result.backend, layers=expected, exact_sets=True,
                     output_contract=result.report["result_contract"], bfs_s=result.bfs_seconds,
                     setup_s=result.setup_seconds, api_s=wall, peak=peak, sent_by_rank=traffic,
                     setup_by_rank=[r.get("csr_setup") for r in result.rank_reports],
                     resident_by_rank=[r.get("csr_resident") for r in result.rank_reports],
                     native_teps=data["reachable_edges"] / result.bfs_seconds,
                     api_teps=data["reachable_edges"] / wall,
                     states_per_second=(sum(expected)-1) / result.bfs_seconds,
                     endpoints=result.report.get("csr_endpoint_selection"),
                     route=result.report.get("csr_packet_batching_selection"))
        if external:
            require(result.report["csr_resident_workers"] and
                    result.report["rank_worker_pids"] == warm.report["rank_worker_pids"],
                    "resident worker changed")
            stats.update(external=True, same_workers=True,
                         warm_route=warm.report.get("csr_packet_batching_selection"),
                         warm_resident=[r["csr_resident"] for r in warm.rank_reports])
        Path(arm + ".json").write_text(json.dumps(stats, indent=2))
        print(arm, stats["native_teps"], wall, peak.get("peak_bytes_by_rank"), traffic, flush=True)
        require(peak.get("samples", 0) >= 3 and not peak.get("error"), "NVML")


if __name__ == "__main__":
    mode, = sys.argv[1:]
    require(mode in ("prepare", "before", "after", "snapshot"), "unknown CSR benchmark mode")
    if mode == "prepare":
        prepare()
    else:
        measure(mode)
