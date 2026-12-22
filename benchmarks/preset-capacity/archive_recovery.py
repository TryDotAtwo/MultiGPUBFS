"""One warmed full archive per wheel. Run with --external in separate empty directories.

Use BFS_BENCH_FREE_MIB=2048 for both arms. Only the installed wheel changes.
Add --repeat for a separate same-session cache experiment under constant pressure.
With --counts, verify every layer size and each available terminal sample only.
"""
import os
import secrets
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from paired import ROOT, WARM, fixture, pressure, require, subset, write, counters
from multigpubfs import open_session
from multigpubfs.gpu_memory import sample_local_peak



Q = 786432


def target():
    from multigpubfs import GraphDefinition
    n = 17
    moves = []
    for h in (0, 2, 2):
        m = [int(i == j) for i in range(n) for j in range(n)]
        m[:4] = [2, 0, 0, 1 + 2*h]
        m[n:n+4] = [4*h, 4, -4*h, h*h]
        m[2*n:2*n+4] = [0, 0, 2, 1+h]
        moves.append((m, Q))
    # Reset x to zero at unchanged clock z-x. That vertex is already
    # reached by the all-zero word on the first occurrence of the clock.
    reset = [int(i == j and i >= 3) for i in range(n) for j in range(n)]
    reset[:3] = reset[2*n:2*n+3] = [-1, 0, 2]
    moves.append((reset, Q))
    return GraphDefinition.matrix(n, 1, moves, [0, 0, 0, 1] + list(range(4, n)))


def verify(result, *, archive):
    # At length d the binary word covers [0, 2**d) modulo Q/2.
    # Track the earlier words for each value of the independent clock.
    previous = {}
    sizes = []
    for d in range(64):
        clock = (pow(2, d, Q) - 1) % Q
        lo, hi = previous.get(clock, 0), min(1 << d, Q // 2)
        if lo == hi:
            break
        previous[clock] = hi
        sizes.append(hi - lo)
        if d >= len(result.layer_sizes):
            continue
        seen = bytearray(hi - lo)
        if archive:
            rows = result.iter_states(d)
            expected = hi - lo
        else:
            if d < len(result.layer_sizes) - 2:
                continue
            rows = result.layer_samples.get(d, [])
            expected = min(1000, hi - lo) if d == len(result.layer_sizes)-1 else (
                hi - lo if hi - lo < 1000 else 0)
        for w, y, z, one, *tail in rows:
            x = (w - z) % Q
            index = x // 2 - lo
            require(0 <= w < Q and not x % 2 and y == x*x % Q and z == (x + clock) % Q
                    and one == 1 and tail == list(range(4, 17))
                    and 0 <= index < len(seen) and not seen[index], "invalid or duplicate row")
            seen[index] = 1
        require(seen.count(1) == expected, "missing rows")
    counts = list(result.layer_sizes)
    require(sum(sizes) == 1048575 and counts and counts == sizes[:len(counts)]
            and (result.archived_through_depth == len(counts)-1 if archive else result.state_archive is None)
            and (not result.bfs_completed or counts == sizes), "archive coverage")
    return sum(counts)


def main():
    graph = target()
    archive = "--counts" not in sys.argv
    ROOT.mkdir()
    with open_session(gpus=2, output_root=ROOT / "session") as session:
        warm = session.bfs(fixture(WARM, 1), preset="maxmemory", save_all_states=False)
        require(warm.bfs_completed, "warmup")
        with pressure() as (holder, info):
            free = [r["observed_free_bytes"] for r in info["devices"]]
            names = ("target", "repeat") if "--repeat" in sys.argv else ("target",)
            if "--verify-replay" in sys.argv:
                names = ("target", "repeat", "retained")
            for name in names:
                print("BEGIN", name, free, flush=True)
                with sample_local_peak((0, 1), os.environ, interval=.005) as peak:
                    start = perf_counter()
                    result = session.bfs(graph, preset="maxmemory", save_all_states=archive, output=ROOT / name)
                    elapsed = perf_counter() - start
                require(holder.poll() is None and not peak.get("error"), "pressure or sampling failure")
                report = result.report
                sel = report.get("execution_selection") or {}
                require(report["graph_digest"] == graph.digest() and report["world"] == 2 and
                        report["session_policy"]["placement"] == "external_ranks", "execution identity")
                data = dict(api_s=elapsed, free=free, counts=list(result.layer_sizes),
                            ranks=counters(report), selection=subset(sel, (
                                "status", "selected", "selected_external_trial", "production_result_source",
                                "speed_status", "final_round_skipped", "seconds",
                                "cache_decision", "reused", "production_prefix_confirmed",
                                "production_archive_prefix_confirmed", "production_geometry_confirmed",
                                "production_affine_packed_confirmed")),
                            pilots=[subset(a, ("candidate", "external_trial", "reason", "capacity_stop",
                                               "last_depth", "native_seconds", "wall_seconds"))
                                    for a in sel.get("attempts", ())],
                            peak=subset(peak, ("samples", "baseline_bytes_by_rank", "peak_bytes_by_rank",
                                               "peak_sum_bytes_in_one_poll", "sample_interval_seconds")),
                            **subset(report, ("graph_digest", "status", "reason", "backend", "bfs_seconds")))
                filename = "arm.json" if name == "target" else name + ".json"
                write(ROOT / filename, data)
                coverage = "verified_states" if archive else "states_from_verified_counts"
                data[coverage] = verify(result, archive=archive)
                write(ROOT / filename, data)
                print("VERIFIED", coverage, data[coverage], data["selection"], flush=True)


if __name__ == "__main__":
    if "--driver" not in sys.argv:
        # Check user settings before the launcher injects its own rank environment.
        require(not any(k.startswith(("MGBFS_", "_MGBFS_")) for k in os.environ), "automatic settings only")
    repeat = ["--repeat"] if "--repeat" in sys.argv else []
    if "--verify-replay" in sys.argv:
        repeat = ["--verify-replay"]
    if "--counts" in sys.argv:
        repeat.append("--counts")
    if "--external" in sys.argv:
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
