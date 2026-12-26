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
PRESETS = ("balanced",)
# Public benchmark input only, never exported to the selector as a rule.
DIMENSION, MODULUS = 5, 11
TRAVERSAL_LIMIT = 600


def run(args, end, **kwargs):
    return subprocess.run(args, check=True, timeout=max(.1, end - time.time()), **kwargs)


def record(name, data):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(data, separators=(",", ":")))
    temp.replace(path)


def dependencies(destination, end):
    # Use the public CPU CayleyPy frontend on a CUDA-native worker.
    run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
         "--no-cache-dir", "--target", str(destination),
         "--extra-index-url", "https://download.pytorch.org/whl/cpu",
         "torch==2.8.0+cpu", "cayleypy==0.2.0"], end)


def install(end, config, gpu):
    for name in BOTH:
        (wheel,) = (ROOT / name).glob("multigpubfs-*.whl")
        run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-index",
             "--no-deps", "--no-cache-dir", "--target", str(ROOT / name / "site"), str(wheel)], end)
    sys.path[:0] = [str(ROOT / "after/site"), str(ROOT / "bench")]
    from multigpubfs.native_assets import AssetManager, index_path, cache_path

    candidate = json.loads(index_path().read_text())
    public = config.get("installation") == "public-components"
    if public and gpu:
        dependencies(ROOT / "frontend", end)
    if config.get("workload") == "paths" and gpu:
        run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-cache-dir",
             "--target", str(ROOT / "frontend"), "--no-deps", "pyarrow>=14"], end)
    envs, libraries = {}, {}
    for name in BOTH:
        index = json.loads((ROOT / name / "site/multigpubfs/native_assets.json").read_text())
        if config.get("axis") not in ("cuda", "paths", "cli") and index != candidate:
            raise RuntimeError("nonmatching component indexes")
        manager = AssetManager(index, cache_path() if public and gpu else ROOT / "assets")
        cuda, common = index["production"]["86"], index["common"]
        cli = index["runtime_profiles"][cuda]["executable"]
        paths = manager._components([common, cuda] + ([cli] if public else []),
                                    time.monotonic() + max(.1, end - time.time()))
        binary = paths[cli] / "bin/mgbfs" if public else ROOT / "mgbfs"
        if sha256(binary.read_bytes()).hexdigest() != config.get("cli_by_side", {}).get(name, config["new_cli_sha256"]):
            raise RuntimeError("resolved executable mismatch")
        libraries[name] = index["components"][cuda]["files"]["libmgbfs_cuda.so"]["sha256"]
        if config.get("axis") == "cuda" and libraries[name] != config["cuda_by_side"][name]:
            raise RuntimeError("installed CUDA component differs from the prepared pair")
        libs = [paths[cuda], paths[common] / "lib", Path("/usr/lib/x86_64-linux-gnu")]
        env = dict(os.environ, PYTHONPATH=str(ROOT / name / "site"), PYTHONNOUSERSITE="1")
        planner = dict(env, MGBFS_EXECUTABLE=str(binary),
                       LD_LIBRARY_PATH=":".join([*map(str, libs), os.getenv("LD_LIBRARY_PATH", "")]))
        info = json.loads(run([str(binary), "key-info"], end, env=planner, capture_output=True).stdout)
        if not all(info.get(key) is True for key in ("graph_profile_hash_footprint_v1",
                "bitmap_dense_affine_interval_v1", "bitmap_dense_mixed_rank_interval_v1")):
            raise RuntimeError("missing common profile or owner ABI")
        if name == "after" and config.get("axis") == "paths" and not info.get("path_queue_envelope_v1"):
            raise RuntimeError("path candidate lacks the native queue planner")
        if name == "after" and config.get("product_queue_consumer"):
            # Separate process. No test options or contexts survive into BFS.
            args = [sys.executable, str(ROOT / "product_queue_consumer.py"),
                    str(paths[cuda] / "libmgbfs_cuda.so"), "gpu" if gpu else "cpu"]
            observation = json.loads(run(args, end, env=planner, stdout=subprocess.PIPE).stdout)
            if observation["status"] != ("GPU_MULTISET_OK" if gpu else "ABI_SYMBOLS_ONLY"):
                raise RuntimeError("compact queue consumer did not run")
            config["queue_observation"] = observation
            print("QUEUE_ABI", observation["status"], len(observation["cases"]), flush=True)
        if public and gpu:
            env["PYTHONPATH"] += ":" + str(ROOT / "frontend")
            envs[name] = env
        else:
            envs[name] = planner
    return envs, libraries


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


def cpu_admission(envs, end, case):
    # Exercise the actual installed package + native planner on the same
    # transport as the paid worker. Never fabricate a GPU traversal.
    cmd = """
import os,time,sys
from multigpubfs.api import _traversal_exchange_env
from multigpubfs.launch import _native_key_info
from multigpubfs.memory_admission import automatic_affine_coordinates
from multigpubfs.distributed_launch import preflight_execution_candidates
from multigpubfs.launch import run_graph
from unitriangular import graph,oracle
from verify_unitriangular import terminal_bound
g=graph(int(sys.argv[2]), int(sys.argv[3]))
native=os.environ["MGBFS_EXECUTABLE"]
prepared=run_graph(g,None,devices=[0,1],executable=native,backend="generic",autotune=False,
                   memory_backend="segmented24",segment_strategy="batch",_prepare_execution_env=True)
inventory=[dict(device=i,free_bytes=11<<30,total_bytes=12<<30,additional_reserve_bytes=2<<30) for i in range(2)]
admitted,excluded=preflight_execution_candidates(g,native,{"current":lambda:prepared},inventory,time.monotonic()+20)
if admitted.get("current") is not True or sum(oracle(4,3,729))!=729:
    raise RuntimeError(str(excluded))
cap = _native_key_info(native, os.environ)
diag = {}
arm = automatic_affine_coordinates(g, "balanced", cap, {}, {}, lambda: inventory,
                                   adapter="matrix", compact_allowed=True, topology=(True, [0,0]),
                                   diagnostics=diag)
if not arm:
    raise RuntimeError(str(diag))
def plan(item):
    opts, settings = item.memory.compile_launch(os.environ.copy())
    settings = _traversal_exchange_env(settings, cap, 2, opts.pop("transport"), item.preset,
                                      False, lambda: "127.0.0.1:30000")
    return run_graph(g,None,devices=[0,1],executable=native,backend="generic",autotune=False,
                     memory_backend=item.memory.backend,segment_strategy=item.memory.strategy,
                     memory_preset=item.preset, _native_env=settings, _prepare_execution_env=True, **opts)
all_plans = {item.recipe.candidate:item for item in (arm, *arm.alternatives)}
pairs = [k for k, a in all_plans.items() if a.recipe.owner_layout == "mixed-rank-interval"]
if not pairs:
    raise RuntimeError(str(("unexpected owner catalogue", list(all_plans), diag.get("affine_owner_bounds"))))
if pairs:
    keys = pairs + [all_plans[k].recipe.coordinate_control for k in pairs]
    admissions, exclusions = preflight_execution_candidates(
        g,native,{key:(lambda a=all_plans[key]:plan(a)) for key in keys},inventory,time.monotonic()+30)
    if not all(admissions.get(key) is True for key in keys):
        raise RuntimeError(str(("owner admission failed",exclusions)))
    # A queue cap can only reduce a plan. Check the separate, fixed-batch
    # planner entry point on the installed binary before paying for a host.
    import tempfile
    from pathlib import Path
    from multigpubfs.distributed_launch import _execution_graph_plan
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        definition = root/"input.json"
        definition.write_text(g.to_json())
        # Keep rank budgets distinct. A wider implicit arena must still
        # fit each device after the already declared reserve.
        inventory[-1]["free_bytes"] -= 1 << 30
        for key in keys:
            settings = plan(all_plans[key])
            def geometry(rows=None):
                admitted = _execution_graph_plan(native,settings,definition,root,inventory,1,rows,raise_refusal=True)
                for p, inv in zip(admitted["rank_plans"], inventory, strict=True):
                    if p["device_bytes"] > inv["free_bytes"] - inv["additional_reserve_bytes"]:
                        raise RuntimeError("plan over rank budget")
                return [(row["batch"],row["queue_capacity"]) for row in admitted["rank_plans"]]
            initial = geometry()
            target = 2 * min(b for b,_ in initial)
            expanded = geometry(target)
            if len(expanded)!=len(inventory) or any(b!=target or q<=old[1] for (b,q),old in zip(expanded,initial)):
                raise RuntimeError(str(("fixed batch not installed",key,initial,expanded)))
"""
    for name, env in envs.items():
        # Keep the native refusal visible in the bounded SSH tail.
        try:
            run([sys.executable, "-c", cmd, name, str(case[0]), str(case[1])], end,
                env=env, cwd=ROOT / "bench",
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        except subprocess.CalledProcessError as error:
            tail = (error.stdout or "no planner output").strip().splitlines()[-1]
            raise RuntimeError(f"installed graph plan {name}: {tail[:320]}") from None


def path_queries(envs, end, libraries, config):
    proof = json.loads((ROOT / "bench/path_proof.json").read_text())
    summary = {"reference": proof}
    for side in BOTH:
        cwd = OUT / side
        cwd.mkdir(exist_ok=True)
        run([sys.executable, str(ROOT / "bench/path_pair.py"), str(TRAVERSAL_LIMIT),
             str(ROOT / "bench/path_proof.json")], end, env=envs[side], cwd=cwd)
        rows = json.loads((cwd / "path-maxmemory.json").read_text())
        summary[side + "-maxmemory"] = dict(rows=rows, cuda=libraries[side],
                                          resolved_cli=config["cli_by_side"][side])
        record("comparison.json", summary)
    deltas = {}
    for mode in proof:
        a, b = (summary[side + "-maxmemory"]["rows"][mode] for side in BOTH)
        if a["graph"] != b["graph"] or a["target"] != b["target"]:
            raise ValueError("different path requests")
        complete = a["status"] == b["status"] == "COMPLETE"
        deltas[mode] = dict(complete=complete, api_speedup=a["api_s"] / b["api_s"] if complete else None)
    summary["maxmemory"] = deltas
    record("comparison.json", summary)


def analytic(row):
    """A committed CPU formula does no native traversal. Require all its markers."""
    return (str(row.get("backend", "")).startswith("analytic_")
            and row.get("devices") == [] and row.get("bfs_seconds") == 0
            and isinstance(row.get("analytic_count_seconds"), (int, float))
            and row["analytic_count_seconds"] >= 0
            and not row.get("native_sha256") and not row.get("cuda_library_sha256"))


def result_key(config, preset):
    workload = config["workload"]
    if workload == "paths":
        return f"path-{preset}"
    if workload in ("permutation", "binary"):
        return f"permutation-{preset}"
    if workload != "unitriangular":
        raise ValueError("unsupported result workload")
    dimension, modulus = config["case"]
    return f"ut-{dimension}-{modulus}-{preset}"


def paired(envs, end, libraries, config):
    if config.get("workload") == "paths":
        return path_queries(envs, end, libraries, config)
    from verify_unitriangular import verify
    dimension, modulus = config.get("case", (DIMENSION, MODULUS))
    permutation = config.get("workload") in ("permutation", "binary")
    summary = {}
    for preset in PRESETS:
        rows = []
        audits = []
        key = result_key(config, preset)
        for name in BOTH:
            cwd = OUT / name
            cwd.mkdir(exist_ok=True)
            args = [sys.executable, str(ROOT / "bench/unitriangular.py"), str(modulus), "--preset", preset,
                    "--dimension", str(dimension), "--seconds", str(TRAVERSAL_LIMIT), "--gpus", "2"]
            if config.get("installation") == "public-components":
                args.append("--cayleypy")
            if name == "after":
                args.extend(["--reference", str(OUT / "before")])
            if permutation:
                args = [sys.executable, str(ROOT / "bench/permutation_pair.py"), preset, str(TRAVERSAL_LIMIT), config["workload"]]
            env = envs[name]
            external = config.get("launcher") == "torchrun"
            if external:
                env = dict(env, PYTHONPATH=env["PYTHONPATH"] + os.pathsep + str(ROOT / "bench"))
                args = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                        "--nproc-per-node", "2", "--module", "multigpubfs", "cluster", *args[1:]]
            run(args, end, env=env, cwd=cwd)
            path = cwd / (key + ".json")
            row = json.loads(path.read_text())
            loaded = config.get("cli_by_side", {}).get(name, config["new_cli_sha256"])
            if external:
                agreed = row.get("cluster_artifacts") or {}
                if (agreed.get("world") != row.get("gpus") or agreed.get("scope") != "rank_agreement"
                        or agreed.get("cuda_library_sha256") != libraries[name]
                        or agreed.get("native_sha256") != loaded):
                    raise RuntimeError("mismatched external native identities")
            # Direct ctypes frontier calls report the shared object alone.
            # Other installed native launches report the binary as well.
            if not analytic(row) and (permutation or config.get("axis") in ("cuda", "cli")):
                if not row.get("cuda_library_sha256"):
                    raise RuntimeError("no resolved kernel in GPU report")
                if not row.get("native_sha256") and not (permutation and
                        str(row.get("backend", "")).endswith("_frontier")):
                    raise RuntimeError("no binary identity for executable route")
            if row.get("cuda_library_sha256") and row["cuda_library_sha256"] != libraries[name]:
                raise RuntimeError("loaded another CUDA library")
            if row.get("native_sha256") and row["native_sha256"] != loaded:
                raise RuntimeError("loaded another executable")
            audit = row["audit"] if permutation else verify(path, dimension, modulus)
            if permutation and rows and (rows[0]["graph"] != row["graph"] or
                    rows[0]["layer_sizes"][:len(row["layer_sizes"])] != row["layer_sizes"][:len(rows[0]["layer_sizes"])]):
                raise ValueError("mismatched permutation pair")
            rows.append(row)
            audits.append(audit)
            choice = row["execution_selection"] or {}
            summary[f"{name}-{preset}"] = dict(
                audit=audit, states=sum(row["layer_sizes"]), native_sha256=row.get("native_sha256"), api_s=row["api_s"],
                resolved_cli=None if analytic(row) else loaded, backend=row.get("backend"),
                pilot_s=row["pilot_s"], native_s=row["bfs_seconds"], selected=choice.get("selected"),
                first_stop=(choice.get("attempts") or [{}])[0].get("reason"),
                selection_reason=choice.get("final_round_skipped"), physical_peak=row["peak"],
                payload_bytes=(row.get("traversal_traffic") or {}).get("candidate_bytes"),
                actual_layout=[r.get("bitmap_owner_layout", "cyclic") for r in row.get("segment_memory_by_rank") or ()],
                layout_offer=choice.get("resident_layout_offer"), layout_comparison=choice.get("coordinate_layout_comparisons"),
                entry_point=row["entry_point"], program_experiment=(choice.get("program_experiment") or {}).get("reason"),
                batch_experiment=(choice.get("route_batch_experiment") or {}).get("reason"),
                executed_batches=choice.get("production_admitted_batches"),
                pilots=[{k: t.get(k) for k in ("candidate", "last_depth", "reason", "wall_seconds",
                                               "native_seconds", "comparison_excluded", "admission")}
                        for t in choice.get("attempts", [])])
            record("comparison.json", summary)
        if all(row["status"] == "COMPLETE" for row in rows):
            # Owner-local sampling need not select the same partial subset.
            # Both full cardinalities, projection bounds and all individual
            # sampled states have already been checked by verify().
            matching = audits[0]["sample_sha256"] == audits[1]["sample_sha256"]
            same_layout = summary["before-" + preset]["actual_layout"] == summary["after-" + preset]["actual_layout"]
            if permutation and not matching and all(a["all_rows_sampled"] for a in audits):
                raise ValueError("distinct complete terminal sets")
            if not permutation and not matching and (same_layout or any(a["all_rows_sampled"] for a in audits)
                                 or audits[0]["sampled_rows"] != audits[1]["sampled_rows"]
                                 or not all(a["terminal_equals_projection_boundary_by_count"] for a in audits)):
                raise ValueError("terminal sets or samples disagree without a proof")
            native = all(not analytic(r) and (r.get("bfs_seconds") or 0) > 0 for r in rows)
            summary[preset] = dict(scope="COMPLETE", api_speedup=rows[0]["api_s"] / rows[1]["api_s"],
                                   native_speedup=rows[0]["bfs_seconds"] / rows[1]["bfs_seconds"] if native else None,
                                   native_pair=native, identical_samples=matching)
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
    envs, libraries = install(end, config, mode == "gpu")
    if len(set(libraries.values())) == 1:
        record("source.json", dict(config, cuda_library_sha256=libraries["after"]))
    else:
        record("source.json", dict(config, cuda_by_side=libraries))
    if mode == "gpu":
        paired(envs, end, libraries, config)
    else:
        cpu_admission(envs, end, config.get("case", (DIMENSION, MODULUS)))
    record("status.json", {"phase": "finished", "mode": mode})


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
