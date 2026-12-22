"""Warmed two-rank CSR acceptance, run before then after in a shared directory."""
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
from time import perf_counter

from csr_windows import CsrDataset, LEVELS, build, layer, open_session, sample_local_peak
from paired import require, write


def main():
    arm = sys.argv[-1]
    require(arm in ("before", "after"), "arm")
    if "--real" in sys.argv:
        from real_csr import measure
        return measure(arm, external=True)
    dataset = build() if arm == "before" else CsrDataset.from_files(
        [Path(p) for p in json.loads(Path("before.json").read_text())["files"]])
    root = Path(arm).absolute()
    root.mkdir()
    with open_session(gpus=2, output_root=root / "session") as session:
        def call(name):
            return session.traverse_csr(dataset, root=0, output=root / name, save_all_states=True, max_seconds=120)

        warm = call("warm")
        require(warm.status == "COMPLETE", "warmup")
        with sample_local_peak((0, 1), os.environ, interval=.005) as peak:
            t = perf_counter()
            result = call("timed")
            wall = perf_counter() - t
        r = result.report
        require(result.status == "COMPLETE" and len(result.layer_sizes) == LEVELS+1, "coverage")
        for d, n in enumerate(result.layer_sizes):
            ids = list(result.iter_ids(d))
            require(n == len(ids) == len(layer(d)) and set(ids) == layer(d), "incorrect layer")
        require(r["csr_resident_workers"] and r["rank_worker_pids"] == warm.report["rank_worker_pids"], "reuse")
        if arm == "after":
            require(r["csr_wire_plan"] == dict(headerless=False, tx_slots=3, rx_slots=3), "wire")
        require(peak.get("samples", 0) >= 3 and not peak.get("error"), "NVML")
        counters = ("remote_candidate_payload_bytes", "remote_nccl_send_calls")
        def collect(obj):
            if isinstance(obj, dict):
                for key, value in obj.items():
                    if key in counters:
                        yield key, value
                    else:
                        yield from collect(value)
            elif isinstance(obj, list):
                for child in obj:
                    yield from collect(child)
        record = dict(files=[str(s.path) for s in dataset.shards], api_s=wall, bfs_s=result.bfs_seconds,
                      counts=list(result.layer_sizes), exact_sets=True, peak=peak, reused=True,
                      wire=r.get("csr_wire_plan"), traffic=[dict(collect(row)) for row in result.rank_reports])
        write(Path(arm + ".json"), record)
        print("VERIFIED", record, flush=True)


if __name__ == "__main__":
    repeat = (["--real"] if "--real" in sys.argv else []) + [sys.argv[-1]]
    if "--external" in sys.argv:
        require(not any(k.startswith(("MGBFS_", "_MGBFS_")) for k in os.environ), "automatic settings only")
        env = dict(os.environ, WORLD_SIZE="2", LOCAL_WORLD_SIZE="2", MASTER_ADDR="127.0.0.1",
                   MASTER_PORT=str(20000 + secrets.randbelow(9000)), TORCHELASTIC_RUN_ID=secrets.token_hex(10))
        jobs = []
        try:
            for i in range(2):
                jobs.append(subprocess.Popen([sys.executable, __file__, "--rank", *repeat],
                                             env=dict(env, RANK=str(i), LOCAL_RANK=str(i))))
            for job in jobs:
                require(job.wait(timeout=1500) == 0, "external rank failure")
        finally:
            for job in jobs:
                if job.poll() is None:
                    job.kill()
                    job.wait()
    elif "--rank" in sys.argv:
        from multigpubfs.cluster import main as launch
        launch(["--idle-timeout", "900", str(Path(__file__).resolve()), "--driver", *repeat])
    else:
        main()
