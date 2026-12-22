"""Launch once per node from separate empty directories, with the same installed wheel.

Set MASTER_ADDR, MASTER_PORT, TORCHELASTIC_RUN_ID, NNODES, NODE_RANK (zero
based), BFS_PHASE_Q and BFS_PRESET. Use a trusted cluster network. Expose two
GPUs per node. Set BFS_BENCH_FREE_MIB only to apply pressure BEFORE startup.
Use identical settings except BFS_PRESET for the second arm. Peaks cover the
whole launch including warmup and pressure, never a truncated common prefix.
"""
from hashlib import sha256
import os
import signal
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from time import monotonic, perf_counter, sleep

from paired import Q, WARM, details, fixture, pressure, require, write
from multigpubfs import open_session
from multigpubfs.gpu_memory import sample_local_peak

NODES = int(os.environ["NNODES"])
NODE = int(os.environ["NODE_RANK"])
WORLD = 2 * NODES
PRESET = os.environ["BFS_PRESET"]
HERE = Path(__file__).resolve()


def driver():
    require(int(os.environ["WORLD_SIZE"]) == WORLD and NODE == 0, "wrong coordinator")
    graph = fixture(Q, 1)
    with open_session(gpus=WORLD, output_root=Path.cwd() / "session") as session:
        warm = session.bfs(fixture(WARM, 1), preset=PRESET, save_all_states=False)
        require(warm.bfs_completed and warm.report.get("world") == WORLD, "native warmup")
        start = perf_counter()
        result = session.bfs(graph, preset=PRESET, save_all_states=False, output=Path.cwd() / "target")
        elapsed = perf_counter() - start
        r = result.report
        require(r["session_policy"]["placement"] == "external_ranks", "expected external ranks")
        hosts = r["rank_hostnames"]
        require(len(hosts) == WORLD and len(set(hosts)) == NODES
                and hosts[::2] == hosts[1::2], "expected distinct paired hosts")
        data = details(result, graph, PRESET, Q, 1, elapsed, devices=(0, 1) * NODES)
        require(not data["analytic"], "no native execution")
        # This is the retained execution only. Recovery attempts and pilot
        # allocations are covered separately by the node launch samplers.
        production = r.get("production_gpu_memory") or {}
        identities = production.get("physical_devices_by_rank") or []
        if production:
            require(len(set(identities)) == len(identities) == WORLD and all(
                    device.startswith(host + ":") for host, device in zip(hosts, identities)),
                    "inconsistent production device order")
            data["retained_memory"] = dict(
                device_hashes=[sha256(device.encode()).hexdigest() for device in identities],
                scope=production["physical_peak_scope"],
                baseline=production["physical_baseline_bytes_by_rank"],
                peak=production["physical_peak_bytes_by_rank"])
        data.update(world=WORLD, node_by_rank=[i // 2 for i in range(WORLD)],
                    index_limits=[row.get("hash_index_mapped_host_limit_bytes")
                                  for row in r.get("segment_memory_by_rank", [])])
        write(Path("result.json"), data)


def launch():
    require(NODES >= 2 and 0 <= NODE < NODES and PRESET in ("balanced", "maxmemory"), "configuration")
    require(all(os.environ.get(k) for k in ("MASTER_ADDR", "MASTER_PORT", "TORCHELASTIC_RUN_ID",
                                           "BFS_PHASE_Q")), "missing shared settings")
    require(not any(k.startswith(("MGBFS_", "_MGBFS_")) for k in os.environ), "auto only")
    receipt = Path(f"node-{NODE}.json")
    require(not receipt.exists() and not Path("target").exists(), "use fresh directories")
    jobs = []
    limit = monotonic() + 2400
    held = pressure() if "BFS_BENCH_FREE_MIB" in os.environ else nullcontext((None, None))
    with held as (holder, info):
        with sample_local_peak((0, 1), os.environ, interval=.005) as peak:
            try:
                for local in range(2):
                    env = dict(os.environ, WORLD_SIZE=str(WORLD), LOCAL_WORLD_SIZE="2",
                               LOCAL_RANK=str(local), RANK=str(2 * NODE + local))
                    jobs.append(subprocess.Popen([sys.executable, str(HERE), "--rank"],
                                                 env=env, start_new_session=True))
                while True:
                    codes = [job.poll() for job in jobs]
                    require(holder is None or holder.poll() is None, "pressure lost")
                    require(all(code in (0, None) for code in codes), f"rank failure {codes}")
                    if None not in codes:
                        break
                    require(monotonic() < limit, "launch deadline")
                    sleep(.25)
            finally:
                for job in jobs:
                    if job.poll() is None:
                        try:
                            os.killpg(job.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    job.wait()
        write(receipt, dict(node=NODE, world=WORLD, preset=PRESET, q=Q, pressure=info,
                            scope="launch_including_warmup", peak=peak))
        require(not peak.get("error") and peak.get("samples", 0) >= 3
                and len(peak.get("peak_bytes_by_rank", [])) == 2
                and all(value > 0 for value in peak["peak_bytes_by_rank"]), "missing node peak")


if __name__ == "__main__":
    if sys.argv[1:] == ["--rank"]:
        from multigpubfs.cluster import main
        main(["--idle-timeout", "2400", str(HERE), "--driver"])
    elif sys.argv[1:] == ["--driver"]:
        driver()
    else:
        launch()
