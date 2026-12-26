"""Only the public benchmark runs on the host. A separate process owns the lease."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "evidence"
BOTH = ("before", "after")
PRESETS = ("maxmemory", "balanced")


def run(args, end, **kwargs):
    return subprocess.run(args, check=True, timeout=max(.1, end - time.time()), **kwargs)


def record(name, data):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(data, separators=(",", ":")))
    temp.replace(path)


def install(end):
    for name in BOTH:
        (wheel,) = (ROOT / name).glob("multigpubfs-*.whl")
        run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-index",
             "--no-deps", "--no-cache-dir", "--target", str(ROOT / name / "site"), str(wheel)], end)
    sys.path[:0] = [str(ROOT / "after/site"), str(ROOT / "bench")]
    from multigpubfs.native_assets import AssetManager, index_path

    index = json.loads(index_path().read_text())
    if json.loads((ROOT / "before/site/multigpubfs/native_assets.json").read_text()) != index:
        raise RuntimeError("nonmatching component indexes")
    manager = AssetManager(index, ROOT / "assets")
    cuda, common = index["production"]["86"], index["common"]
    cli = manager._executable(cuda)
    paths = manager._components([common, cuda, cli], time.monotonic() + max(.1, end - time.time()))
    binaries = {"before": paths[cli] / "bin/mgbfs", "after": ROOT / "mgbfs"}
    cuda_sha = index["components"][cuda]["files"]["libmgbfs_cuda.so"]["sha256"]
    libs = [paths[cuda], paths[common] / "lib", Path("/usr/lib/x86_64-linux-gnu")]
    envs = {}
    for name in BOTH:
        env = dict(os.environ, MGBFS_EXECUTABLE=str(binaries[name]),
                   PYTHONPATH=str(ROOT / name / "site"), PYTHONNOUSERSITE="1",
                   LD_LIBRARY_PATH=":".join([*map(str, libs), os.getenv("LD_LIBRARY_PATH", "")]))
        info = json.loads(run([str(binaries[name]), "key-info"], end, env=env, capture_output=True).stdout)
        if (info.get("graph_profile_hash_footprint_v1") is True) != (name == "after"):
            raise RuntimeError("unexpected profile boundary ABI")
        envs[name] = env
    return envs, cuda_sha


def describe(end, minimum_driver):
    import ctypes

    version = ctypes.c_int()
    driver = ctypes.CDLL("libcuda.so.1")
    if (driver.cuInit(0) != 0 or driver.cuDriverGetVersion(ctypes.byref(version)) != 0
            or version.value < minimum_driver):
        raise RuntimeError("installed CUDA driver cannot run this pair")

    def query(*args):
        return run(["nvidia-smi", *args], end, text=True, capture_output=True).stdout.strip()
    fields = ("name", "memory.total", "compute_cap", "driver_version", "power.limit")
    devices = [dict(zip(fields, (s.strip() for s in line.split(",")), strict=True))
               for line in query("--query-gpu=" + ",".join(fields), "--format=csv,noheader").splitlines()]
    if len(devices) != 2 or any(x["name"].removeprefix("NVIDIA GeForce ") != "RTX 3060" for x in devices):
        raise RuntimeError("provider GPU mismatch")
    return dict(gpus=devices, cuda_driver_api=version.value, topology=query("topo", "-m"), python=sys.version.split()[0],
                disk_free_bytes=shutil.disk_usage(ROOT).free,
                mem_available=next(line for line in Path("/proc/meminfo").read_text().splitlines()
                                   if line.startswith("MemAvailable:")))


def cpu_admission(envs, end):
    # Exercise the actual installed package + native planner on the same
    # transport as the paid worker. Never fabricate a GPU traversal.
    cmd = """
import os,time
from multigpubfs.distributed_launch import preflight_execution_candidates
from multigpubfs.launch import run_graph
from unitriangular import graph,oracle
from verify_unitriangular import terminal_bound
g=graph(4,53)
native=os.environ["MGBFS_EXECUTABLE"]
prepared=run_graph(g,None,devices=[0,1],executable=native,backend="generic",autotune=False,
                   memory_backend="segmented24",segment_strategy="batch",_prepare_execution_env=True)
inventory=[dict(device=i,free_bytes=11<<30,total_bytes=12<<30,additional_reserve_bytes=2<<30) for i in range(2)]
admitted,excluded=preflight_execution_candidates(g,native,{"current":lambda:prepared},inventory,time.monotonic()+20)
if admitted.get("current") is not True or sum(oracle(4,3,729))!=729:
    raise RuntimeError(str(excluded))
"""
    for env in envs.values():
        run([sys.executable, "-c", cmd], end, env=env, cwd=ROOT / "bench")


def paired(envs, end, cuda_sha):
    from verify_unitriangular import verify
    summary = {}
    for preset in PRESETS:
        rows = []
        audits = []
        key = f"ut-4-53-{preset}"
        for name in BOTH:
            cwd = OUT / name
            cwd.mkdir(exist_ok=True)
            args = [sys.executable, str(ROOT / "bench/unitriangular.py"), "53", "--preset", preset,
                    "--seconds", "600", "--gpus", "2"]
            if name == "after":
                args.extend(["--reference", str(OUT / "before")])
            run(args, end, env=envs[name], cwd=cwd)
            path = cwd / (key + ".json")
            row = json.loads(path.read_text())
            if row.get("cuda_library_sha256") and row["cuda_library_sha256"] != cuda_sha:
                raise RuntimeError("loaded another CUDA library")
            loaded = sha256(Path(envs[name]["MGBFS_EXECUTABLE"]).read_bytes()).hexdigest()
            if row.get("native_sha256") and row["native_sha256"] != loaded:
                raise RuntimeError("loaded another executable")
            audit = verify(path, 4, 53)
            rows.append(row)
            audits.append(audit)
            choice = row["execution_selection"] or {}
            summary[f"{name}-{preset}"] = dict(
                audit=audit, states=sum(row["layer_sizes"]), native_sha256=loaded, api_s=row["api_s"],
                pilot_s=row["pilot_s"], native_s=row["bfs_seconds"], selected=choice.get("selected"),
                first_stop=(choice.get("attempts") or [{}])[0].get("reason"),
                selection_reason=choice.get("final_round_skipped"), physical_peak=row["peak"])
            record("comparison.json", summary)
        if all(row["status"] == "COMPLETE" for row in rows):
            if audits[0]["sample_sha256"] != audits[1]["sample_sha256"]:
                raise ValueError("terminal samples disagree")
            summary[preset] = dict(scope="COMPLETE", api_speedup=rows[0]["api_s"] / rows[1]["api_s"])
        else:
            summary[preset] = dict(scope="PREFIX_ONLY", layers=min(len(x["layer_sizes"]) for x in rows))
        record("comparison.json", summary)


def main(mode, end):
    OUT.mkdir()
    record("status.json", {"phase": "start", "mode": mode})
    if mode == "fail":
        raise RuntimeError("intentional fixture interruption")
    config = json.loads((ROOT / "inputs.json").read_text())
    if mode == "gpu":
        record("hardware.json", describe(end, config["driver_minimum"]))
    elif mode != "cpu":
        raise ValueError("unsupported worker mode")
    envs, cuda_sha = install(end)
    record("source.json", dict(config, cuda_library_sha256=cuda_sha))
    if mode == "gpu":
        paired(envs, end, cuda_sha)
    else:
        cpu_admission(envs, end)
    record("status.json", {"phase": "finished", "mode": mode})


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
