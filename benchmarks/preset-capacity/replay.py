"""Run with the installed package. Compare a capacity recovery with its next request."""
import os
import secrets
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from paired import Q, ROOT, WARM, details, fixture, pressure, require, subset, write
from multigpubfs import open_session
from multigpubfs.gpu_memory import sample_local_peak


def main():
    graph = fixture(Q, 1)
    archive = os.environ.get("BFS_BENCH_ARCHIVE") == "1"
    ROOT.mkdir()
    with open_session(gpus=2, output_root=ROOT / "session") as session:
        warm = session.bfs(fixture(WARM, 1), preset="maxmemory", save_all_states=False)
        require(warm.bfs_completed and not warm.report["backend"].lower().startswith("analytic"), "native warmup")
        with pressure() as (holder, info):
            free = [r["observed_free_bytes"] for r in info["devices"]]
            for name in ("first", "repeat"):
                print("BEGIN", name, free, flush=True)
                with sample_local_peak((0, 1), os.environ, interval=.005) as peak:
                    start = perf_counter()
                    result = session.bfs(graph, preset="maxmemory", save_all_states=archive, output=ROOT / name)
                    elapsed = perf_counter() - start
                require(holder.poll() is None and not peak.get("error"), "pressure or sampling failure")
                print("VERIFYING", name, result.bfs_completed, elapsed, flush=True)
                data = details(result, graph, "maxmemory", Q, 1, elapsed)
                selection = result.report.get("execution_selection") or {}
                data["placement"] = result.report["session_policy"].get("placement")
                if "--driver" in sys.argv:
                    require(data["placement"] == "external_ranks", "external placement")
                data["selected_attempt_index"] = (result.report.get("capacity_recovery") or {}).get(
                    "selected_attempt_index")
                data["cache"] = subset(selection, ("cache_store", "cache_decision", "reused",
                                                   "production_recovery_confirmed", "speed_status"))
                data["peak"] = subset(peak, ("samples", "baseline_bytes_by_rank", "peak_bytes_by_rank",
                                             "peak_sum_bytes_in_one_poll", "sample_interval_seconds"))
                data["free_at_start"] = free
                data["index_limits"] = [r.get("hash_index_mapped_host_limit_bytes")
                                        for r in result.report.get("segment_memory_by_rank", [])]
                write(ROOT / (name + ".json"), data)
                print("COVERAGE", data["verified_states"], data["recovery_mode"], data["index_limits"], flush=True)
                print(name, result.bfs_completed, elapsed, data["cache"], flush=True)
                direct = selection.get("warm_archive_placement")
                if name == "first" and not (result.bfs_completed and (direct or any(
                        a.get("snapshot_retry_limit_bytes_per_rank") for a in data["attempts"]))):
                    print("INAPPLICABLE: no successful snapshot expansion", flush=True)
                    break


if __name__ == "__main__":
    if "--driver" not in sys.argv:
        # Check user settings before the launcher injects its own rank environment.
        require(not any(k.startswith(("MGBFS_", "_MGBFS_")) for k in os.environ), "automatic settings only")
    if "--external" in sys.argv:
        env = dict(os.environ, WORLD_SIZE="2", LOCAL_WORLD_SIZE="2", MASTER_ADDR="127.0.0.1",
                   MASTER_PORT=str(20000 + secrets.randbelow(9000)), TORCHELASTIC_RUN_ID=secrets.token_hex(10))
        jobs = []
        try:
            for i in range(2):
                jobs.append(subprocess.Popen([sys.executable, __file__, "--rank"],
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
        launch(["--idle-timeout", "900", str(Path(__file__).resolve()), "--driver"])
    else:
        main()
