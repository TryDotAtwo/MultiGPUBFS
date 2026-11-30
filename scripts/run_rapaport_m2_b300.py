"""Run the pinned Rapaport M2(17,5) acceptance on eight NVLink B300s."""

import argparse
import csv
import ctypes as ct
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
from time import monotonic, time


GIB = 1 << 30
CASE = "rapaport_m2:n17:r5"
N, K = 17, 5
STATE_COUNT = 2_964_061_900_800
GRAPH_DIGEST = "e1cb0157a82ba13211c297b5a87fbd473d67bfcec4461f48134383acdd4f2cad"
ATLAS_REVISION = "37e33cd46a33fdb7060abbd203cc25bf00ba0933"
ATLAS_SHA256 = "ffe0411922bcd4a8ec05e21fd0de353d80b833e2332b90fce43b1ed97daa9d74"
ATLAS_LAYERS = 81
ATLAS_STATES = 80_261_021_270
TERMINAL_ID_CAPACITY = 262_144
TERMINAL_JSON_LIMIT = 64 << 20
# Python-only changes enlarge extraction bounds and read the already committed
# native counters at the existing cancellation boundary. The native binary is unchanged.
PROGRESS_ENV = "MGBFS_RAPAPORT_PROGRESS_PATH"
PROGRESS_SETUP = b'''    pilot_end = request.get("pilot_soft_deadline")
    progress_path = None
    start_tokens = request.get("start_tokens") or ()
    if (pilot_end is None and "pilot_layers" not in request and committed is not None
            and len(devices) == 8 and request["n"] == 17 and request["mode"] == "dense"
            and request["rank_layout"] == "dihedral_multiset" and request["rank_domain"] == 2964061900800
            and len(start_tokens) == 17 and len(set(start_tokens)) == 13
            and max(start_tokens.count(token) for token in set(start_tokens)) == 5):
        progress_path = os.environ.get("MGBFS_RAPAPORT_PROGRESS_PATH")
    reported_depth = -1

    def publish_progress():
        nonlocal progress_path, reported_depth
        depth = result.layer_count - 1
        if not progress_path or not reported_depth < depth < len(layers):
            return
        reported_depth = depth
        try:
            with open(progress_path, "a", encoding="utf-8") as stream:
                stream.write(json.dumps({"depth": depth, "size": layers[depth], "reached_states": result.states,
                                         "native_seconds": committed[depth] / 1e9}, separators=(",", ":")) + "\\n")
        except (OSError, ValueError):
            progress_path = None

    @_Cancel
    def cancel(_):
        nonlocal deadline
        if progress_path:
            publish_progress()
        now = time.monotonic()
'''
OVERLAY = {
    "_topspin.py": (
        "4ee1c610022df23c0beb1ec972e86ff054ba0f6f989422194408444f156f8e0c",
        ((b"_TERMINAL_CAPACITY = 4096", b"_TERMINAL_CAPACITY = 262144"),
         (b'if len(evidence.encode("utf-8")) <= 1 << 20:',
          b'if len(evidence.encode("utf-8")) <= 64 << 20:'),
         (b'''    pilot_end = request.get("pilot_soft_deadline")

    @_Cancel
    def cancel(_):
        nonlocal deadline
        now = time.monotonic()
''', PROGRESS_SETUP),
         (b'    if result.layer_count > len(layers):\n',
          b'    if progress_path:\n        publish_progress()\n    if result.layer_count > len(layers):\n')),
    ),
    "traversal_receipt.py": (
        "edaa982c6c62ed693700eaf82cc8c5eed7fc892a3b6e816e15d989577707130c",
        ((b"raw = stream.read((1 << 20) + 1)", b"raw = stream.read((64 << 20) + 1)"),
         (b"if len(raw) > 1 << 20 or hashlib.sha256(raw).hexdigest() != digest:",
          b"if len(raw) > 64 << 20 or hashlib.sha256(raw).hexdigest() != digest:")),
    ),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def apply_overlay(package):
    files = {}
    for filename, (expected, edits) in OVERLAY.items():
        path = package / filename
        raw = path.read_bytes()
        if digest(raw) != expected:
            raise RuntimeError(f"Installed Python source differs from the pinned BFS commit: {filename}")
        for old, new in edits:
            if raw.count(old) != 1:
                raise RuntimeError(f"Expected one match for terminal bound in {filename}")
            raw = raw.replace(old, new)
        files[path] = (expected, raw)
    receipt = {}
    for path, (before, raw) in files.items():
        # The wheel has just been installed into this job's private venv.
        # Invalidate its install-time bytecode even if timestamp resolution is coarse.
        for cached in path.parent.glob(f"__pycache__/{path.stem}.*.pyc"):
            cached.unlink()
        path.write_bytes(raw)
        receipt[path.name] = {"before_sha256": before, "after_sha256": digest(raw)}
    return {"terminal_ids_per_layer": TERMINAL_ID_CAPACITY, "terminal_json_max_bytes": TERMINAL_JSON_LIMIT,
            "files": receipt}


def smi(*args):
    return subprocess.check_output(["nvidia-smi", *args], text=True, timeout=15)


def verified_matrix(raw, expected, matches):
    raw = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", raw)
    header, *rows = [line.split() for line in raw.splitlines() if line.strip()]
    labels = [entry for entry in header if re.fullmatch(r"GPU[0-9]+", entry)]
    if len(labels) != len(expected) or set(labels) != expected:
        raise RuntimeError("NVLink topology does not list the eight requested B300s")
    gpu_rows = [row for row in rows if row[0] in labels]
    if len(gpu_rows) != len(labels) or {row[0] for row in gpu_rows} != expected:
        raise RuntimeError("NVLink topology did not supply one row per GPU")
    for sender, *paths in gpu_rows:
        if len(paths) < len(labels):
            raise RuntimeError(f"Incomplete topology row for {sender}")
        for receiver, path in zip(labels, paths):
            if sender != receiver and not matches(path):
                raise RuntimeError(f"No verified NVLink P2P path for {sender} -> {receiver}: {path}")


def live_topology(directory):
    capability_query = "index,name,compute_cap,driver_version,memory.total,memory.free,pci.bus_id,uuid"
    raw = smi(f"--query-gpu={capability_query}", "--format=csv,noheader,nounits")
    rows = [tuple(value.strip() for value in row) for row in csv.reader(io.StringIO(raw))]
    if len(rows) != 8 or any("B300" not in row[1] or row[2] != "10.3" for row in rows):
        raise RuntimeError("Expected eight NVIDIA B300 compute capability 10.3 devices")
    if len({row[-1] for row in rows}) != 8:
        raise RuntimeError("Expected eight distinct physical GPU UUIDs")
    expected = {f"GPU{row[0]}" for row in rows}
    topology = smi("topo", "-m")
    peer = smi("topo", "-p2p", "n")
    (directory / "gpu-topology.txt").write_text(topology, encoding="utf-8")
    (directory / "gpu-nvlink-p2p.txt").write_text(peer, encoding="utf-8")
    (directory / "gpu-inventory.csv").write_text(raw, encoding="utf-8")
    verified_matrix(topology, expected, lambda path: re.fullmatch(r"NV[1-9][0-9]*", path))
    verified_matrix(peer, expected, lambda path: path == "OK")
    return rows


def live_inventory(rows):
    from multigpubfs.gpu_memory import _call, _cuda_device_pci, _pci_id

    by_pci = {_pci_id(row[6]): row for row in rows}
    cuda = ct.CDLL("libcuda.so.1")
    _call(cuda, "cuInit", 0)
    visible = ct.c_int()
    _call(cuda, "cuDeviceGetCount", ct.byref(visible))
    if visible.value != 8:
        raise RuntimeError(f"Expected eight CUDA-visible B300s, found {visible.value}")
    inventory = []
    cuda_devices = []
    for ordinal in range(visible.value):
        device, pci = _cuda_device_pci(cuda, ordinal)
        _, name, capability, driver, total_mib, free_mib, _, uuid = by_pci[pci]
        total, free = int(total_mib) << 20, int(free_mib) << 20
        cuda_devices.append(device.value)
        inventory.append(dict(device=ordinal, name=name, compute_capability=capability, uuid=uuid, driver=driver,
                              pci_bus_id=pci, total_bytes=total, free_bytes=free, additional_reserve_bytes=2 * GIB))
    for source in cuda_devices:
        for destination in cuda_devices:
            if source != destination:
                enabled = ct.c_int()
                _call(cuda, "cuDeviceCanAccessPeer", ct.byref(enabled), source, destination)
                if not enabled.value:
                    raise RuntimeError(f"CUDA peer access unavailable for {source} -> {destination}")
    return inventory


def terminal_evidence(output, sizes, start, report):
    from multigpubfs.traversal_receipt import read_terminal_evidence

    if max(sizes[-2:]) > TERMINAL_ID_CAPACITY:
        raise RuntimeError(f"Full BFS exceeds exact terminal extraction capacity: {sizes[-2:]}")
    terminal = read_terminal_evidence(output, report)
    if terminal is None:
        raise RuntimeError("Full BFS did not produce the exact terminal evidence")
    identity = sorted(start)
    seen = set()
    for field, size in zip(("previous_small", "current"), sizes[-2:]):
        rows = terminal[field]
        if len(rows) != size:
            raise RuntimeError(f"{field} has {len(rows)} rows, expected all {size}")
        for row in rows:
            vector = tuple(row)
            if sorted(vector) != identity or vector in seen:
                raise RuntimeError(f"Invalid or duplicate state in {field}")
            seen.add(vector)
    snapshot_file = output / "states.json"
    snapshot_bytes = snapshot_file.read_bytes()
    if digest(snapshot_bytes) != report.get("states_sha256"):
        raise RuntimeError("Sample state snapshot failed its report checksum")
    snapshot = json.loads(snapshot_bytes)
    for field in ("previous_small", "current"):
        exact = set(map(tuple, terminal[field]))
        if not all(tuple(state) in exact for state in snapshot[field]):
            raise RuntimeError(f"Sample state absent from its exact {field} layer")
    return {"terminal_states_sha256": report["terminal_states_sha256"], "terminal_layer_states": sizes[-1],
            "penultimate_layer_states": sizes[-2], "retained_unique_states": len(seen)}


def run(args):
    import run_auto_v100 as base
    from multigpubfs import GraphDefinition, enable_native, from_cayleypy
    from multigpubfs._topspin import _TERMINAL_CAPACITY, _dihedral_owner_plan, admit_frontier, dihedral_request

    base.ATLAS_REVISION = ATLAS_REVISION
    base.ATLAS_SHA256 = ATLAS_SHA256
    base.ATLAS_URL = (f"https://huggingface.co/datasets/TryDotAtwo/graph-bfs-atlas/resolve/{ATLAS_REVISION}/"
                      "rapaport-m2-layers.csv")
    atlas = base.atlas_layers(args.atlas_csv, CASE, "INCOMPLETE", ATLAS_LAYERS, ATLAS_STATES)
    generators, start = base.graph_inputs(N, K)
    names = ["S", "I", "K"]
    fixture = GraphDefinition.permutation(generators, start, name=CASE, generator_names=names)
    request = dihedral_request(fixture, None)
    expected = (fixture.digest() == GRAPH_DIGEST and request is not None and
                request["rank_layout"] == "dihedral_multiset" and request["rank_domain"] == STATE_COUNT and
                request["rotation_full_domain"] and request["orbit_local_generators"] == 2)
    if not expected:
        raise RuntimeError("Runtime did not certify the exact M2(17,5) dihedral graph")
    plan = dict(case_id=CASE, graph_digest=GRAPH_DIGEST, expected_states=STATE_COUNT, preset="balanced",
                save_all_states=False, requested_gpus=8, generators=generators, start=start,
                atlas_revision=ATLAS_REVISION, atlas_sha256=ATLAS_SHA256, atlas_status="INCOMPLETE",
                atlas_known_layers=ATLAS_LAYERS, atlas_known_states=ATLAS_STATES)
    if args.plan_only:
        inventory = [dict(free_bytes=260 * GIB, additional_reserve_bytes=2 * GIB) for _ in range(8)]
        ends, guard = _dihedral_owner_plan(request, inventory, weighted=True)
        print(json.dumps(dict(plan, admission_scope="OFFLINE_ESTIMATE", owner_ends=ends,
                              guarded_minimum_by_rank=guard), indent=2))
        return 0

    from cayleypy import CayleyGraph, CayleyGraphDef
    from multigpubfs.cayleypy_backend import NativeOptions
    from multigpubfs.gpu_memory import sample_local_peak
    from multigpubfs.memory_admission import explicit_frontier_environment
    from multigpubfs.native_distribution import native_runtime, runtime_identity

    if _TERMINAL_CAPACITY != TERMINAL_ID_CAPACITY:
        raise RuntimeError("Exact terminal overlay is not active")
    inventory = live_inventory(live_topology(Path.cwd()))
    devices = tuple(row["device"] for row in inventory)
    native, env = native_runtime(devices=devices)
    if explicit_frontier_environment(env) or env.get("WORLD_SIZE", "1") != "1":
        raise RuntimeError("Expected the ordinary local automatic policy environment")
    caps = json.loads(subprocess.check_output([native, "key-info"], env=env, text=True, timeout=15))
    if caps.get("dihedral_frontier_v2") is not True:
        raise RuntimeError("Installed Linux runtime lacks the V2 dihedral ABI")
    admission = admit_frontier(fixture, native, env, devices, request, inventory,
                               deadline=monotonic() + 30, v2_available=True)
    build = runtime_identity(native, env)
    plan.update(admission_scope="LIVE_INVENTORY_ABI_AND_NVLINK", gpu_inventory=inventory,
                verified_nvlink_directional_pairs=56, owner_ends=admission["owner_ends"],
                guarded_minimum_by_rank=admission["guarded_minimum_bytes_by_rank"],
                dihedral_abi=admission["dihedral_abi"], preflight_runtime_identity=build,
                terminal_overlay=json.loads(Path("terminal-overlay.json").read_bytes()))

    definition = CayleyGraphDef.create(generators, generator_names=names, central_state=start, name=CASE)
    graph = CayleyGraph(definition, device="cpu")
    if from_cayleypy(graph).digest() != GRAPH_DIGEST:
        raise RuntimeError("CayleyPy changed the canonical graph")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    base.atomic_json(output / "preflight.json", plan)
    measured = {}
    result_record = None
    finish = False
    try:
        with sample_local_peak(devices, env, interval=0.05) as measured:
            if measured.get("pci_bus_ids_by_rank") != [row["pci_bus_id"] for row in inventory]:
                raise RuntimeError("NVML measurement does not cover all eight admitted GPUs")
            enable_native(recovery=False)
            seconds = math.floor(args.deadline - time() - 90)
            if seconds < 60:
                raise RuntimeError("The lease has too little time remaining to start a full BFS")
            started = monotonic()
            print(f"BFS_START max_seconds={seconds}", flush=True)
            os.environ[PROGRESS_ENV] = str(Path("progress.jsonl").resolve())
            try:
                result = graph.bfs(gpus=8, preset="balanced", save_all_states=False, output=output / "bfs",
                                   native_options=NativeOptions(max_seconds=seconds))
            finally:
                os.environ.pop(PROGRESS_ENV, None)
            wall_seconds = monotonic() - started
        result_record = base.result_evidence(result, atlas, "INCOMPLETE", STATE_COUNT, GRAPH_DIGEST)
        if measured.get("samples", 0) < 3 or measured.get("error"):
            raise RuntimeError("No valid physical peak memory measurement")
        used_library = result_record["cuda_library_sha256"] or (result_record["runtime_identity"] or {}).get(
            "cuda_library_sha256")
        if not used_library or used_library != build["cuda_library_sha256"]:
            raise RuntimeError("Executed CUDA library differs from the admitted artifact")
        finish = result.bfs_completed
        if finish:
            result_record.update(terminal_evidence(output / "bfs", result.layer_sizes, start, result.report))
    except BaseException as error:
        base.atomic_json(output / "acceptance.json", dict(plan, status="ERROR", bfs_completed=finish,
                         error_type=type(error).__name__, error=str(error), physical_vram=measured,
                         bfs_result=result_record))
        raise
    record = dict(plan, wall_seconds=wall_seconds, physical_vram=measured, **result_record)
    base.atomic_json(output / "acceptance.json", record)
    print(json.dumps(record, indent=2))
    if not finish:
        return 2
    return 3 if record["auto_dispatch_acceptance"] == "AUTO_DISPATCH_UNVERIFIED" else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--topology-only", action="store_true")
    modes.add_argument("--overlay-package", type=Path)
    modes.add_argument("--plan-only", action="store_true")
    parser.add_argument("--atlas-csv", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--deadline", type=int)
    args = parser.parse_args()
    if args.topology_only:
        live_topology(Path.cwd())
        return 0
    if args.overlay_package:
        print(json.dumps(apply_overlay(args.overlay_package), indent=2))
        return 0
    if not args.plan_only and (args.output is None or args.deadline is None):
        parser.error("Hardware run requires --output and --deadline")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
