"""Run one public auto-selected Rapaport M2 BFS on a single 8×V100 host."""

import argparse
import csv
import ctypes as ct
import hashlib
import io
import json
from pathlib import Path
import subprocess
from time import monotonic
from urllib.request import urlopen


GIB = 1 << 30
ATLAS_REVISION = "cf41b4b17f42910b42a5f46c6378df6f59b3782e"
ATLAS_SHA256 = "45ab322f4b878e8cfeb23f8e2a7a6f6caaa6574722842f10890cf837fe410efe"
ATLAS_URL = (
    f"https://huggingface.co/datasets/TryDotAtwo/graph-bfs-atlas/resolve/{ATLAS_REVISION}/"
    "rapaport-m2-layers.csv"
)
CASES = {
    "17,6": (17, 6, 32, 494_010_316_800, "INCOMPLETE", 92, 112_293_137_318,
             "4416b5cf43a1227104e928fc40ea1b6e264d428deb78d9572fe4d71d030f8d25"),
    "15,3": (15, 3, 16, 217_945_728_000, "COMPLETE", 114, 217_945_728_000,
             "545c07577b358d7a5cb849a49d42890053f848aef34b1dc6fb105c35892b99d3"),
}


def graph_inputs(n, k):
    generators = []
    for positions in ((0,), range(0, n - 1, 2), range(1, n - 1, 2)):
        generator = list(range(n))
        for left in positions:
            generator[left], generator[left + 1] = generator[left + 1], generator[left]
        generators.append(generator)
    start = list(range(n - k)) + [n - k] * k
    return generators, start


def atlas_layers(path, case_id, expected_status, expected_count, expected_states):
    if path is None:
        with urlopen(ATLAS_URL, timeout=30) as source:
            data = source.read()
    else:
        data = path.read_bytes()
    normalized = data.replace(b"\r\n", b"\n")
    if hashlib.sha256(normalized).hexdigest() != ATLAS_SHA256:
        raise ValueError("Pinned Atlas CSV checksum mismatch")
    layers, total = [], 0
    for row in csv.DictReader(io.StringIO(normalized.decode("utf-8"))):
        if row["case_id"] != case_id or row["start_state"]:
            continue
        count = int(row["new_unique_states"])
        total += count
        if (row["status"] != expected_status or int(row["depth"]) != len(layers)
                or count <= 0 or int(row["cumulative_states"]) != total):
            raise ValueError(f"Atlas layer mismatch while reading {case_id}")
        layers.append(count)
    if len(layers) != expected_count or total != expected_states or layers[0] != 1:
        raise ValueError(f"Pinned Atlas coverage mismatch for {case_id}")
    return layers


def live_v100_inventory(memory_class):
    from multigpubfs.gpu_memory import _call, _cuda_device_pci, _pci_id

    query = ["nvidia-smi", "--query-gpu=name,compute_cap,driver_version,memory.total,memory.free,pci.bus_id,uuid",
             "--format=csv,noheader,nounits"]
    rows = list(csv.reader(io.StringIO(subprocess.check_output(query, text=True))))
    by_pci = {_pci_id(row[5]): [value.strip() for value in row] for row in rows}
    cuda = ct.CDLL("libcuda.so.1")
    _call(cuda, "cuInit", 0)
    visible = ct.c_int()
    _call(cuda, "cuDeviceGetCount", ct.byref(visible))
    if visible.value != 8:
        raise RuntimeError(f"Expected exactly 8 CUDA-visible devices, found {visible.value}")
    inventory = []
    for ordinal in range(visible.value):
        _, pci = _cuda_device_pci(cuda, ordinal)
        name, capability, driver, total_mib, free_mib, _, uuid = by_pci[pci]
        total, free = int(total_mib) << 20, int(free_mib) << 20
        if ("V100" not in name or capability != "7.0" or
                not (memory_class - 1) * GIB <= total <= memory_class * GIB):
            raise RuntimeError(f"GPU {ordinal}: expected V100 SM70 {memory_class} GiB, found {name} ({total} bytes)")
        inventory.append(dict(device=ordinal, name=name, compute_capability=capability, uuid=uuid,
                              driver=driver, pci_bus_id=pci, total_bytes=total, free_bytes=free,
                              additional_reserve_bytes=2 * GIB))
    if len({entry["pci_bus_id"] for entry in inventory}) != 8:
        raise RuntimeError("Visible CUDA ranks do not map to 8 distinct physical GPUs")
    return inventory


def atomic_json(path, payload):
    pending = path.with_suffix(".json.tmp")
    with pending.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")
    pending.replace(path)


def result_evidence(result, atlas, status, expected_states, graph_digest):
    layers = list(result.layer_sizes)
    reached = sum(layers)
    complete = result.bfs_completed
    report = result.report
    if report["graph_digest"] != graph_digest or report["session_policy"]["preset"] != "balanced":
        raise RuntimeError("Executed graph or preset differs from the request")
    if (not layers or layers[0] != 1 or any(type(count) is not int or count <= 0 for count in layers)
            or reached > expected_states or (complete and reached != expected_states)):
        raise RuntimeError("Invalid exact orbit cardinality or layer sizes")
    overlap = min(len(layers), len(atlas))
    if (layers[:overlap] != atlas[:overlap] or (complete and len(layers) < len(atlas))
            or (status == "COMPLETE" and len(layers) > len(atlas))):
        raise RuntimeError("Completed layers disagree with the pinned Atlas")
    selection = report.get("execution_selection") or {}
    selected = selection.get("selected")
    if selected == "dihedral_dense" and report["backend"] == "dihedral_dense_frontier":
        dispatch = "DIHEDRAL_AUTO_SELECTED"
    elif (selected is not None and selected != "dihedral_dense" and selection.get("status") == "MEASURED"
          and selection.get("scope") in {"FULL_BFS", "MATCHED_PREFIX"}
          and {selected, "dihedral_dense"} <= set(selection.get("compared_candidates", ()))):
        dispatch = "ALTERNATE_EXACT_BACKEND_MEASURED"
    else:
        dispatch = "AUTO_DISPATCH_UNVERIFIED"
    return dict(
        status=report["status"], reason=report.get("reason"), selected=selected, auto_dispatch_acceptance=dispatch,
        executed_backend=report["backend"], execution_selection=selection,
        frontier_selection=report.get("frontier_selection"), session_policy=report["session_policy"],
        runtime_identity=report.get("runtime_identity"), cuda_library_sha256=report.get("cuda_library_sha256"),
        native_seconds=report["bfs_seconds"], layer_sizes=layers, reached_states=reached,
        completed_depth=len(layers) - 1, layer_committed_seconds=report.get("layer_committed_seconds"),
        atlas_compared_layers=overlap, atlas_full_histogram_match=complete and status == "COMPLETE",
        allocated_bytes_by_device=report.get("allocated_bytes_by_device"),
        sampled_used_bytes_by_device=report.get("sampled_used_bytes_by_device"),
        orbit_owner_ends=report.get("orbit_owner_ends"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=tuple(CASES), default="17,6")
    parser.add_argument("--atlas-csv", type=Path, help="local copy of the pinned Atlas CSV")
    parser.add_argument("--output", type=Path, help="new result directory required for a hardware run")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--plan-only", action="store_true", help="use prior/synthetic inventory and launch no GPU work")
    modes.add_argument("--preflight-only", action="store_true", help="check installed ABI and live inventory, without BFS")
    args = parser.parse_args()
    if not (args.plan_only or args.preflight_only) and args.output is None:
        parser.error("--output is required for a hardware run")
    n, k, memory_class, expected, atlas_status, atlas_count, atlas_total, digest = CASES[args.case]
    case_id = f"rapaport_m2:n{n}:r{k}"
    atlas = atlas_layers(args.atlas_csv, case_id, atlas_status, atlas_count, atlas_total)

    from multigpubfs import GraphDefinition, enable_native, from_cayleypy
    from multigpubfs._topspin import _dihedral_owner_plan, admit_frontier, dihedral_request

    generators, start = graph_inputs(n, k)
    names = ["S", "I", "K"]
    fixture = GraphDefinition.permutation(generators, start, name=case_id, generator_names=names)
    request = dihedral_request(fixture, None)
    if (fixture.digest() != digest or request is None or request["rank_layout"] != "dihedral_multiset"
            or request["rank_domain"] != expected or not request["rotation_full_domain"]
            or request["orbit_local_generators"] != 2):
        raise RuntimeError("The current runtime did not certify the exact dihedral graph")

    plan = dict(case_id=case_id, graph_digest=digest, expected_states=expected, preset="balanced",
                save_all_states=False, requested_gpus=8, gpu_memory_class_gib=memory_class, generators=generators,
                start=start, atlas_revision=ATLAS_REVISION, atlas_sha256=ATLAS_SHA256, atlas_status=atlas_status,
                atlas_known_layers=atlas_count, atlas_known_states=atlas_total)
    if args.plan_only:
        free = 34_070_331_392 if memory_class == 32 else 15 * GIB
        inventory = [dict(free_bytes=free, additional_reserve_bytes=2 * GIB) for _ in range(8)]
        ends, guard = _dihedral_owner_plan(request, inventory, weighted=True)
        print(json.dumps(dict(plan, admission_scope="OFFLINE_ESTIMATE", owner_ends=ends,
                              guarded_minimum_by_rank=guard, assumed_free_bytes_per_rank=free), indent=2))
        return 0

    from multigpubfs.gpu_memory import sample_local_peak
    from multigpubfs.memory_admission import explicit_frontier_environment
    from multigpubfs.native_distribution import native_runtime, runtime_identity

    inventory = live_v100_inventory(memory_class)
    devices = tuple(row["device"] for row in inventory)
    native, env = native_runtime(devices=devices)
    if explicit_frontier_environment(env) or env.get("WORLD_SIZE", "1") != "1":
        raise ValueError("Expected the ordinary local automatic policy environment")
    capabilities = json.loads(subprocess.check_output([native, "key-info"], env=env, text=True))
    if capabilities.get("dihedral_frontier_v2") is not True:
        raise RuntimeError("Installed Linux runtime lacks the new dihedral ABI")
    admission = admit_frontier(fixture, native, env, devices, request, inventory,
                               deadline=monotonic() + 30, v2_available=True)
    build = runtime_identity(native, env)
    plan.update(admission_scope="LIVE_INVENTORY_AND_ABI", gpu_inventory=inventory, owner_ends=admission["owner_ends"],
                guarded_minimum_by_rank=admission["guarded_minimum_bytes_by_rank"], dihedral_abi=admission["dihedral_abi"],
                preflight_runtime_identity=build)
    if args.preflight_only:
        print(json.dumps(plan, indent=2))
        return 0

    from cayleypy import CayleyGraph, CayleyGraphDef

    definition = CayleyGraphDef.create(generators, generator_names=names, central_state=start, name=case_id)
    graph = CayleyGraph(definition, device="cpu")
    if from_cayleypy(graph).digest() != digest:
        raise RuntimeError("CayleyPy changed the canonical graph")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "preflight.json", plan)
    measured = {}
    result_record = None
    try:
        with sample_local_peak(devices, env, interval=0.05) as measured:
            if measured.get("pci_bus_ids_by_rank") != [row["pci_bus_id"] for row in inventory]:
                raise RuntimeError("NVML memory sampler does not cover the eight admitted GPUs")
            started = monotonic()
            enable_native(recovery=False)
            result = graph.bfs(gpus=8, preset="balanced", save_all_states=False, output=output / "bfs")
            wall_seconds = monotonic() - started
        result_record = result_evidence(result, atlas, atlas_status, expected, digest)
        if measured.get("samples", 0) < 3 or measured.get("error"):
            raise RuntimeError("No valid physical peak memory measurement")
        used_library = result_record["cuda_library_sha256"] or (result_record["runtime_identity"] or {}).get(
            "cuda_library_sha256")
        if not used_library or used_library != build["cuda_library_sha256"]:
            raise RuntimeError("Executed CUDA library differs from the admitted artifact")
    except BaseException as error:
        atomic_json(output / "acceptance.json", dict(plan, status="ERROR", error_type=type(error).__name__,
                                                      error=str(error), physical_vram=measured, bfs_result=result_record))
        raise
    record = dict(plan, wall_seconds=wall_seconds, physical_vram=measured, **result_record)
    atomic_json(output / "acceptance.json", record)
    print(json.dumps(record, indent=2))
    if not result.bfs_completed:
        return 2
    return 3 if record["auto_dispatch_acceptance"] == "AUTO_DISPATCH_UNVERIFIED" else 0


if __name__ == "__main__":
    raise SystemExit(main())
