from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import socket
from subprocess import CompletedProcess, TimeoutExpired
from types import SimpleNamespace
import time

import pytest

from multigpubfs import GraphDefinition, open_session, process_control
from multigpubfs import api, autotune, distributed_launch, generic_session, launch, native_assets, native_distribution, profile_selection
from multigpubfs.cli import main as cli
from multigpubfs.cluster import Cluster, Placement
from multigpubfs.profile_registry import _path, hardware_key, local_profile_topology


@pytest.fixture
def registry_case(tmp_path):
    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    devices = (4, 2)
    topology = "GPU2 GPU4\nGPU2 X PHB\nGPU4 PHB X\n"
    layout = local_profile_topology(topology, list(devices), {})
    driver = "535.14"
    reserve = 256 << 20
    inventory = [
        {"device": device, "compute_major": major, "compute_minor": minor, "sm_count": sms,
         "total_bytes": total << 30, "free_bytes": free << 30, "additional_reserve_bytes": reserve}
        for device, major, minor, sms, total, free in ((4, 9, 0, 132, 80, 79), (2, 8, 6, 28, 12, 11))
    ]
    runtime = {"native_sha256": "a" * 64, "cuda_library_sha256": "b" * 64}
    benchmark_plan = {
        "shards": 3, "batch": 2, "history_layers": 3, "state_bytes": 1, "queue_capacity": 2,
        "compact_transport": False, "compact_route_lookahead": False,
        "compact_packet_slots": 1, "compact_receive_slots": 1,
    }
    cuts = [0, 1 << 31, 1 << 32]
    profile = {
        **benchmark_plan, "memory_backend": "segmented24", "strategy": "batch",
        "owner_lanes": 2, "exact_exchange": True, "banks": 3, "bfs_seconds": 2.0,
        "peak_resident_rows_by_rank": [1, 1], "resident_codec": "unpacked-soa",
        "segment_rows": 2048, "bitmap_owner_page": None, "compact_positions": False,
        "hash_lookup_series_limit": 64, "batch_owner_tile": None, "batch_hash_merge_rows": None,
        "batch_hash_prefix_probe": True, "packet_wire": None, "owner_cuts": cuts,
        "peak_vram_bytes_by_rank": None, "pressure_namespace": None,
        "rank_geometry": [
            {"capacity": 2, "admitted_batch": 2, "rows_per_bank": 2048,
             "capacity_limit_per_rank": None, "reserve_bytes": 0, "free_bytes_at_admission": 10 << 30,
             "additional_reserve_bytes": reserve}
            for _ in devices
        ],
    }
    evidence_digest = "c" * 64
    catalog = tmp_path / "catalog.json"
    data = json.dumps({"schema": 2, "entries": [{
        "graph_digest": graph.digest(),
        "hardware": hardware_key(inventory, devices, layout, driver_versions=driver),
        "runtime": runtime,
        "profiles": {"balanced": profile, "max_capacity": dict(profile, bfs_seconds=3.0)},
        "evidence_sha256": evidence_digest,
        "verification": "INDEPENDENT_LAYER_COUNTS_AND_EXACT_TERMINAL_SETS",
        "capacity_verification": "UNVERIFIED",
    }]}).encode("utf-8")
    catalog.write_bytes(data)
    return {
        "graph": graph, "devices": devices, "topology": topology, "layout": layout,
        "driver": driver, "inventory": inventory,
        "runtime": runtime, "plan": benchmark_plan, "cuts": cuts, "evidence": evidence_digest, "reserve": reserve,
        "catalog": catalog, "pin": hashlib.sha256(data).hexdigest(), "profile": profile,
        "capabilities": {
            "segmented24_v1": True, "segmented_strategies_v1": {"batch": True},
            "segmented_hash_series_v1": True, "segmented_exact_exchange_v1": True,
        },
    }


def _native_receipt(case):
    from multigpubfs.profile_registry import _COMMON

    profile = case["profile"]
    names = {"strategy": "segment_strategy", "queue_capacity": "actual_queue_capacity",
             "segment_rows": "configured_segment_rows", "packet_wire": "packet_transport"}
    common = {names.get(field, field): profile[field] for field in _COMMON}
    rank_plans, ranks = [], []
    for rank, (device, geometry) in enumerate(zip(case["devices"], profile["rank_geometry"])):
        rank_plans.append(dict(case["plan"], capacity=geometry["capacity"]))
        ranks.append(dict(common, **geometry, rank=rank, device=device, peak_live_rows=1))
    return {"status": "COMPLETE", "backend": "EXPERIMENTAL_SEGMENTED24", "bfs_seconds": 2.0,
            "devices": case["devices"], "segment_memory_by_rank": ranks,
            "size_profile_count": 0, "plan": rank_plans[0], "rank_plans": rank_plans,
            "owner_cuts": case["cuts"], "layer_sizes": [1, 1], "graph_digest": case["graph"].digest()}


def _activate_catalog(tmp_path, monkeypatch, case):
    cache = tmp_path / "registry-cache"
    url = "https://github.com/test/profiles/releases/download/v1/catalog.json"
    monkeypatch.delenv("MGBFS_PROFILE_REGISTRY", raising=False)
    monkeypatch.delenv("MGBFS_PROFILE_REGISTRY_SHA256", raising=False)
    monkeypatch.setenv("MGBFS_PROFILE_REGISTRY_CACHE", str(cache))
    monkeypatch.setattr("multigpubfs.profile_registry._public_catalog_bytes",
                        lambda source, deadline: case["catalog"].read_bytes())
    cli(["profiles", "import", url, "--sha256", case["pin"], "--activate"])
    monkeypatch.setenv("MGBFS_PROFILE_REGISTRY_OFFLINE", "1")
    activation = _path(cache / "active.json")
    assert json.loads(activation.read_bytes()) == {"source": url, "sha256": case["pin"]}
    return activation, _path(cache / (case["pin"] + ".json"))


def test_local_profile_resolves_physical_slots_before_registry_lookup(monkeypatch):
    topology = "GPU2 GPU4\nGPU2 X PHB\nGPU4 PHB X"
    driver = "535.14"
    env = {"CUDA_VISIBLE_DEVICES": "GPU-reordered", "NCCL_P2P_DISABLE": "1", "MGBFS_NATIVE_QUERY_SECONDS": "17"}
    monkeypatch.setattr(profile_selection, "local_hardware", lambda: (topology, driver))

    def probe(*, timeout, env):
        assert timeout == 17 and env["CUDA_VISIBLE_DEVICES"] == "GPU-reordered"
        return {"devices": [{"logical_id": 0, "pci_bus_id": "0000:03:00.0"},
                            {"logical_id": 1, "pci_bus_id": "0000:04:00.0"}]}

    monkeypatch.setattr(native_assets, "run_hardware_probe", probe)
    physical = "2, 00000000:04:00.0, [N/A]\n4, 00000000:03:00.0, Disabled"
    monkeypatch.setattr(autotune, "_system_info", lambda cmd: CompletedProcess(cmd, 0, stdout=physical))
    with monkeypatch.context() as context:
        context.setattr(profile_selection.sys, "platform", "linux")
        layout, found_driver = profile_selection.local_profile_hardware([0, 1], env)
    assert found_driver == driver and layout["topology_devices"] == [4, 2]
    assert layout["network"] == {"NCCL_P2P_DISABLE": hashlib.sha256(b"1").hexdigest()}


def test_local_registry_never_replays_a_raw_topology_on_another_pair(monkeypatch, registry_case):
    case = registry_case
    devices = [0, 1]
    inventory = [dict(case["inventory"][0], device=device) for device in devices]
    topology = "GPU0 GPU1 GPU2\nGPU0 X NV2 PHB\nGPU1 NV2 X PHB\nGPU2 PHB PHB X"
    nvlink = local_profile_topology(topology, [0, 1], {})
    pcie = local_profile_topology(topology, [0, 2], {})
    catalog = json.loads(case["catalog"].read_bytes())
    entry = catalog["entries"][0]
    entry["hardware"] = hardware_key(inventory, devices, topology, driver_versions=case["driver"])
    catalog["entries"].append(dict(
        entry, hardware=hardware_key(inventory, devices, nvlink, driver_versions=case["driver"]),
        evidence_sha256="e" * 64,
    ))
    probes = []

    def graph_plan(command, **_):
        probes.append(command[1])
        admission = {"plan": case["plan"], "owner_cuts": case["cuts"]}
        return CompletedProcess(command, 0, stdout=json.dumps(admission))

    monkeypatch.setattr(native_distribution, "runtime_identity", lambda *_: case["runtime"])
    monkeypatch.setattr(profile_selection, "query", graph_plan)

    def select(layout):
        return profile_selection.select_registry_recipe(
            {"source": str(case["catalog"]), "sha256": None}, case["graph"], "balanced", "fake-native",
            {}, case["capabilities"], time.monotonic() + 5, catalog=catalog,
            hardware=lambda: (inventory, devices, layout, case["driver"]), inventory=lambda: inventory,
            packet_address=None,
        )

    for layout in (topology, pcie):
        assert select(layout) == (None, {"status": "NO_COMPATIBLE_PROFILE"})
    assert not probes
    recipe, status = select(nvlink)
    assert recipe is not None and status["evidence_sha256"] == "e" * 64
    assert probes == ["graph-plan"]


def test_cluster_registry_resolves_numeric_slurm_masks(monkeypatch, registry_case):
    case = registry_case
    inventory = [dict(row, device=0) for row in case["inventory"]]
    topology, driver = case["topology"], case["driver"]
    masks = ({"SLURM_LOCALID": "0", "CUDA_VISIBLE_DEVICES": "4"},
             {"SLURM_LOCALID": "1", "CUDA_VISIBLE_DEVICES": "2"})
    # Both rank-local CUDA ordinals are 0, with different physical PCI buses.
    pci_by_mask = {"4": "0000:03:00.0", "2": "0000:04:00.0", "9": "0000:05:00.0"}
    physical = "2, 00000000:04:00.0, [N/A]\n4, 00000000:03:00.0, Disabled"
    monkeypatch.setattr(profile_selection, "local_hardware", lambda: (topology, driver))
    monkeypatch.setattr(autotune, "_system_info", lambda cmd: CompletedProcess(cmd, 0, stdout=physical))

    def probe(*, timeout, env):
        assert timeout == process_control.startup_timeout(env)
        return {"devices": [{"logical_id": 0, "pci_bus_id": pci_by_mask[env["CUDA_VISIBLE_DEVICES"]]}]}

    monkeypatch.setattr(native_assets, "run_hardware_probe", probe)
    with monkeypatch.context() as context:
        context.setattr(profile_selection.sys, "platform", "linux")
        metadata = [profile_selection.cluster_rank_hardware(mask, "host", device=0) for mask in masks]
        assert profile_selection.cluster_rank_hardware(masks[1], "host") == metadata[1]
        assert profile_selection.cluster_rank_hardware({"CUDA_VISIBLE_DEVICES": "9"}, "host", device=0) is None
    expected_metadata = [
        {"host": "host", "topology": topology, "driver": driver, "network": {}, "topology_device": slot}
        for slot in (4, 2)
    ]
    assert metadata == expected_metadata
    catalog = json.loads(case["catalog"].read_bytes())
    catalog["entries"][0]["hardware"] = hardware_key(inventory, [0, 0], {"rank_metadata": expected_metadata},
                                                       require_rank_slots=True)
    case["catalog"].write_text(json.dumps(catalog), encoding="utf-8")
    monkeypatch.setattr(native_distribution, "runtime_identity", lambda *_: case["runtime"])
    admission = {"plan": case["plan"], "owner_cuts": case["cuts"]}
    monkeypatch.setattr(profile_selection, "query",
                        lambda cmd, **_: CompletedProcess(cmd, 0, stdout=json.dumps(admission)))
    recipe, status = profile_selection.select_registry_recipe(
        {"source": str(case["catalog"]), "sha256": None}, case["graph"], "balanced", "test-native",
        {}, case["capabilities"], time.monotonic() + 5,
        hardware=lambda: profile_selection.cluster_hardware(metadata, inventory),
        inventory=lambda: inventory, packet_address=None,
    )
    assert recipe.admission == admission
    assert status["status"] == "LIVE_ADMITTED_REGISTRY_PROFILE"


@pytest.mark.parametrize("catalog_schema", [2, 3])
def test_public_session_registry_preserves_manual_options_and_refuses_unverified_replacements(
        tmp_path, monkeypatch, registry_case, catalog_schema):
    graph = GraphDefinition.permutation([[1, 2, 0, 3], [0, 1, 3, 2]], [0, 1, 2, 3])
    layers = graph.exact_layers(24)
    case = dict(registry_case, graph=graph)
    catalog = json.loads(case["catalog"].read_bytes())
    catalog["schema"] = catalog_schema
    catalog["entries"][0]["graph_digest"] = graph.digest()
    data = json.dumps(catalog).encode("utf-8")
    case["catalog"].write_bytes(data)
    case["pin"] = hashlib.sha256(data).hexdigest()
    devices, inventory = case["devices"], case["inventory"]
    topology_calls, inventory_calls, plans, native_runs, preflights = [], [], [], [], []

    def smi(command):
        topology_calls.append(command)
        if command == ["nvidia-smi", "topo", "-m"]:
            return CompletedProcess(command, 0, stdout=case["topology"])
        assert command == ["nvidia-smi", "--query-gpu=uuid,driver_version,name", "--format=csv,noheader"]
        driver = case["driver"]
        return CompletedProcess(command, 0, stdout=f"GPU-test-2, {driver}, Test GPU\nGPU-test-4, {driver}, Test GPU\n")

    def live_inventory(pool, native, selected, env, timeout):
        assert native == "test-native" and selected == devices
        assert env["MGBFS_GENERIC_HISTORY"] == "hash" and timeout > 0
        inventory_calls.append(selected)
        return inventory

    def graph_plan(command, *, env, capture_output, text, resident):
        executable, mode, definition, ranks, *geometry = command
        assert (executable, mode) == ("test-native", "graph-plan")
        assert geometry == ["3", "auto", "2"] and capture_output and text and not resident
        assert env["MGBFS_GENERIC_VRAM_RESERVE_BYTES"] == str(case["reserve"])
        assert json.loads(Path(definition).read_text(encoding="utf-8")) == graph.to_dict()
        assert json.loads(Path(ranks).read_text(encoding="utf-8")) == inventory
        plans.append(env)
        return CompletedProcess(command, 0, stdout=json.dumps({"plan": case["plan"], "owner_cuts": case["cuts"]}))

    def native_launch(definition, output, **options):
        assert definition.digest() == graph.digest()
        native_runs.append(options)
        output.mkdir()
        (output / "states.json").write_text(
            json.dumps({"current": layers[-1], "previous_small": layers[-2]}), encoding="utf-8",
        )
        return dict(_native_receipt(case), layer_sizes=list(map(len, layers)))

    def native_runtime(executable=None, *, devices=None):
        assert devices == case["devices"]
        # The synthetic topology was exported with no NCCL overrides. Only
        # registry activation belongs to the host running this fixture.
        return "test-native", {key: os.environ[key] for key in (
            "MGBFS_PROFILE_REGISTRY_CACHE", "MGBFS_PROFILE_REGISTRY_OFFLINE",
        )}

    def unavailable_preflight(definition, native, candidates, rows, deadline):
        assert definition.digest() == graph.digest() and native == "test-native"
        assert rows == inventory and {"current", "capacity_default"} <= candidates.keys()
        assert deadline > time.monotonic()
        preflights.append(tuple(candidates))
        return {key: None for key in candidates}, {
            key: {"status": "ADMISSION_UNVERIFIED", "reason": "MISSING_GRAPH_PLAN"} for key in candidates
        }

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setenv("NCCL_VERSION", "host-image-version")
    monkeypatch.setattr(api, "native_runtime", native_runtime)
    monkeypatch.setattr(api, "_require_memory_backend", lambda native, env, backend: case["capabilities"])
    monkeypatch.setattr(autotune, "_system_info", smi)
    monkeypatch.setattr(generic_session.Pool, "inventory", live_inventory)
    monkeypatch.setattr(profile_selection, "_physical_gpu_slots", lambda devices, env: list(devices))
    monkeypatch.setattr(profile_selection, "query", graph_plan)
    monkeypatch.setattr(distributed_launch, "preflight_execution_candidates", unavailable_preflight)
    live_runtime = case["runtime"].copy()
    monkeypatch.setattr(native_distribution, "runtime_identity", lambda native, env: live_runtime)
    monkeypatch.setattr(api, "run_graph", native_launch)

    activation, cached = _activate_catalog(tmp_path, monkeypatch, case)
    activation_bytes = activation.read_bytes()
    with open_session(devices=devices, output_root=tmp_path) as session:
        selected = session.bfs(graph)
        manual = session.bfs(graph, native_options={
            "memory_backend": "segmented24", "segment_strategy": "atomic", "shards": 1, "batch": 1,
        })
        assert (len(topology_calls), len(inventory_calls), len(plans)) == (2, 1, 1)
        live_runtime["native_sha256"] = "d" * 64
        from multigpubfs.production_selection import NativeSelectionError

        for invalidate in (False, True):
            if invalidate:
                cached.write_bytes(b"{}")
            with pytest.raises(NativeSelectionError) as failed:
                session.bfs(graph)
            assert failed.value.selection["excluded"]["current"]["status"] == "ADMISSION_UNVERIFIED"

    admitted, explicit = native_runs
    assert selected.bfs_completed and selected.layer_sizes == list(map(len, layers))
    receipt = selected.report["session_policy"]["profile_registry"]
    assert (receipt["status"], receipt["evidence_sha256"]) == ("LIVE_ADMITTED_REGISTRY_PROFILE", case["evidence"])
    assert receipt["runtime_geometry"] == "MATCHED"
    assert (admitted["devices"], admitted["memory_backend"], admitted["segment_strategy"],
            admitted["shards"], admitted["_batch"], admitted["owner_lanes"],
            admitted["queue_capacity"], admitted["segment_rows"], admitted["autotune"]) == (
        devices, "segmented24", "batch", 3, 2, 2, 2, 2048, False,
    )
    for key, value in {
        "MGBFS_SEGMENT_EXACT_EXCHANGE": "1", "MGBFS_SEGMENT_OWNER_LANES": "2",
        "MGBFS_SEGMENT_QUEUE_CAP": "2", "MGBFS_SEGMENT_HASH_SERIES": "1",
    }.items():
        assert plans[0][key] == admitted["_native_env"][key] == value
    assert "profile_registry" not in manual.report["session_policy"]
    assert (explicit["segment_strategy"], explicit["shards"], explicit["_batch"], explicit["autotune"]) == (
        "atomic", 1, 1, False,
    )
    assert len(preflights) == 2
    assert activation.read_bytes() == activation_bytes
    assert (len(topology_calls), len(inventory_calls), len(plans)) == (4, 3, 1)


@pytest.mark.parametrize("capacity_seconds, drift", [
    (1.0, None), (3.0, None), (3.0, "geometry"), (3.0, "preflight"), (3.0, "legacy-runtime"),
    (3.0, "legacy-peaks"),
])
def test_public_presets_report_historical_bounds_for_the_replayed_recipe(
    tmp_path, monkeypatch, registry_case, capacity_seconds, drift,
):
    case = registry_case
    catalog = json.loads(case["catalog"].read_bytes())
    entry = catalog["entries"][0]
    balanced = dict(case["profile"], pressure_namespace="ambient", peak_vram_bytes_by_rank=[200, 200])
    if drift != "legacy-peaks":
        balanced["baseline_vram_bytes_by_rank"] = [12, 10]
    wire = {"protocol": "nccl_compact_credit_v2", "wire_record_bytes_per_row": 16,
            "wire_state_bytes_per_row": 0, "pack4_direct_owner": True, "byte_direct_owner": False,
            "route_receive_progress": True, "pinned_route_metadata": True}
    plan = dict(case["plan"], compact_transport=True, compact_route_lookahead=True,
                compact_packet_slots=3, compact_receive_slots=3)
    capacity = dict(balanced, **plan)
    capacity.update(memory_backend="permutation_bitmap", strategy="atomic", resident_codec="pack4-v1",
                    banks=2, owner_cuts=None, hash_lookup_series_limit=None, batch_hash_prefix_probe=False,
                    packet_wire=wire, bfs_seconds=capacity_seconds, peak_vram_bytes_by_rank=[100, 100])
    slots = list(case["devices"])

    def hardware(layout):
        return hardware_key(case["inventory"], slots, layout, driver_versions=case["driver"])

    topology = local_profile_topology(case["topology"], slots, {})
    assert hardware(topology) != hardware(local_profile_topology(case["topology"], slots[::-1], {}))
    assert hardware(topology) != hardware(local_profile_topology(case["topology"], slots,
                                profile_selection.nccl_profile_network({"NCCL_P2P_DISABLE": "1"})))
    nccl_digest = "d" * 64
    if drift != "legacy-runtime":
        entry["runtime"] = dict(case["runtime"], nccl_library_sha256=nccl_digest)
    entry.update(profiles={"balanced": balanced, "max_capacity": capacity},
                 capacity_verification="LOWER_PHYSICAL_PEAK")
    case["catalog"].write_text(json.dumps(catalog), encoding="utf-8")
    capabilities = dict(case["capabilities"], permutation_bitmap_v1=True, bitmap_pack4_experimental_v1=True,
                        segmented_packet_transport_v1=True)
    packet_key, address = "MGBFS_SEGMENT_PACKET_CONTROL_ADDR", "127.0.0.1:12000"
    reject_capacity = False
    admitted, launched = [], []

    def graph_plan(command, *, env, **_):
        preset = env["MGBFS_MEMORY_PRESET"]
        admitted.append(preset)
        if preset == "max_capacity":
            assert env[packet_key] == address and env["MGBFS_BITMAP_BANKS"] == "2"
            assert env["MGBFS_SEGMENT_PACKET_RX_SLOTS"] == env["MGBFS_SEGMENT_PACKET_RING_SLOTS"] == "3"
            actual = dict(plan, compact_receive_slots=1) if reject_capacity else plan
            receipt = {"plan": actual}
        else:
            assert preset == "balanced" and packet_key not in env
            receipt = {"plan": case["plan"], "owner_cuts": case["cuts"]}
        return CompletedProcess(command, 0, stdout=json.dumps(receipt))

    def native_launch(graph, output, **options):
        launched.append(options["memory_preset"])
        assert not options["autotune"]
        output.mkdir()
        (output / "states.json").write_text(
            json.dumps({"current": [[1, 0]], "previous_small": [[0, 1]]}), encoding="utf-8",
        )
        if options["memory_preset"] == "balanced":
            assert options["memory_backend"] == "segmented24" and packet_key not in options["_native_env"]
            return _native_receipt(case)
        assert options["memory_preset"] == "maxmemory" and options["memory_backend"] == "permutation_bitmap"
        assert options["_native_env"][packet_key] == address and options["bitmap_pack4"]
        report = _native_receipt(dict(case, profile=capacity, plan=plan, cuts=None))
        report.update(backend="EXPERIMENTAL_PERMUTATION_BITMAP", bfs_seconds=capacity["bfs_seconds"])
        for rank in report["segment_memory_by_rank"]:
            rank["packet_transport"] = dict(wire, tx_exchange_slots=3, rx_exchange_slots=3)
        if drift == "geometry" and len(launched) == 2:
            report["segment_memory_by_rank"][0]["rows_per_bank"] += 1
        if drift == "preflight" and len(launched) == 2:
            report["communication_preflight"] = {"status": "VERIFIED", "policy": {"NCCL_P2P_DISABLE": "1"}}
        return report

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(api, "native_runtime", lambda executable=None, *, devices=None: ("test-native", {}))
    monkeypatch.setattr(api, "_require_memory_backend", lambda *_: capabilities)
    monkeypatch.setattr(api.BfsSession, "_live_inventory", lambda *_: case["inventory"])
    monkeypatch.setattr(api.BfsSession, "_local_packet_address", lambda _: address)
    monkeypatch.setattr(api, "run_graph", native_launch)
    def identity(*_, profile_nccl=False):
        if not profile_nccl:
            return case["runtime"]
        return dict(case["runtime"], nccl_library_sha256=nccl_digest)

    monkeypatch.setattr(native_distribution, "runtime_identity", identity)
    monkeypatch.setattr(profile_selection, "local_profile_hardware", lambda *_: (topology, case["driver"]))
    monkeypatch.setattr(profile_selection, "query", graph_plan)
    # The Registry winner is launched once, with unmeasured recovery plans
    # kept separate until it actually reports a committed capacity stop.
    monkeypatch.setattr(distributed_launch, "preflight_execution_candidates",
                        lambda graph, native, arms, *_args, **_kwargs: (dict.fromkeys(arms, True), {}))
    with open_session(devices=case["devices"], output_root=tmp_path, profile_registry=case["catalog"]) as session:
        fastest = session.bfs(case["graph"], preset="balanced")
        lowest = session.bfs(case["graph"], preset="maxmemory")
        reject_capacity = True
        fallback = session.bfs(case["graph"], preset="balanced")

    capacity_faster = capacity_seconds < balanced["bfs_seconds"]
    assert admitted == (["max_capacity", "max_capacity", "max_capacity", "balanced"] if capacity_faster
                        else ["balanced", "balanced", "max_capacity", "balanced"])
    assert launched == ["maxmemory" if capacity_faster else "balanced", "maxmemory", "balanced"]
    fastest_recipe = fastest.report["session_policy"]["profile_registry"]
    fallback_recipe = fallback.report["session_policy"]["profile_registry"]
    assert fastest_recipe["recipe_preset"] == launched[0] and fastest_recipe["runtime_geometry"] == "MATCHED"
    assert fallback_recipe["recipe_preset"] == "balanced" and fallback_recipe["runtime_geometry"] == "MATCHED"

    policy = lowest.report["session_policy"]
    receipt = policy["profile_registry"]
    assert policy["preset"] == receipt["requested_preset"] == receipt["recipe_preset"] == "maxmemory"
    assert receipt["runtime_geometry"] == ("CHANGED" if drift == "geometry" else "MATCHED")
    assert receipt["capacity_comparison"]["baseline_evidence_sha256"] == case["evidence"]
    if drift in ("legacy-peaks", "legacy-runtime"):
        assert receipt["capacity_comparison"]["slowdown_limit"] == 4
    assert receipt["capacity_comparison"]["baseline_arm"] == ("max_capacity" if capacity_faster else "balanced")
    assert receipt["historical_ratio"] == capacity_seconds / min(capacity_seconds, balanced["bfs_seconds"])
    bound = "MEASURED_FULL_BFS_HISTORICAL_BOUND"
    assert policy["capacity_slowdown_status"] == ("UNVERIFIED" if drift else bound)
    assert policy["cross_backend_slowdown_status"] == ("UNVERIFIED" if drift or capacity_faster else bound)


@pytest.mark.parametrize("mode", ["rolling", "metadata-timeout", "full-history", "legacy-placement", "bad-pin"])
def test_cluster_coordinator_admits_one_recipe_for_all_ranks(tmp_path, monkeypatch, registry_case, mode):
    case = registry_case
    metadata_timeout = mode == "metadata-timeout"
    retained_history = mode == "full-history"
    legacy_placement = mode == "legacy-placement"
    if retained_history:
        case["profile"] = dict(case["profile"], banks=1, history_layers=1)
        case["plan"] = dict(case["plan"], history_layers=1)
    catalog = json.loads(case["catalog"].read_bytes())
    metadata = [dict(host=socket.gethostname(), topology=case["topology"], driver=case["driver"], network={})
                for _ in case["devices"]]
    if not legacy_placement:
        for info, slot in zip(metadata, case["devices"], strict=True):
            info["topology_device"] = slot
    catalog["entries"][0]["hardware"] = hardware_key(
        case["inventory"], case["devices"], {"rank_metadata": metadata}, require_rank_slots=not legacy_placement,
    )
    catalog["entries"][0]["profiles"] = {
        "balanced": case["profile"], "max_capacity": dict(case["profile"], bfs_seconds=3.0),
    }
    data = json.dumps(catalog).encode("utf-8")
    case["catalog"].write_bytes(data)
    case["pin"] = hashlib.sha256(data).hexdigest()
    messages = defaultdict(Future)
    metadata_end = {}

    class Store:
        def put(self, key, value, **options):
            if "profile-hardware/" in key:
                metadata_end[key.rsplit("/", 1)[1]] = options["deadline"]
                if mode == "rolling":
                    assert process_control.profile_remaining() > 5
            messages[key].set_result(json.loads(json.dumps(value)))

        def await_value(self, key, *, stop_key):
            assert stop_key == "error"
            return self.get(key)

        def get(self, key, timeout=None, *, deadline=None):
            if "profile-hardware/" in key:
                assert deadline is not None and deadline == metadata_end["0"]
                if metadata_timeout:
                    raise TimeoutError("RANK_METADATA_NOT_READY")
            wait = 3 if timeout is None else min(3, timeout)
            if deadline is not None:
                wait = min(wait, max(0, deadline - time.perf_counter()))
            return messages[key].result(timeout=wait)

    peers = [
        Cluster(Placement(rank, device, 2, "127.0.0.1", 1, 2, 3, "profile-test"), Store(), tmp_path)
        for rank, device in enumerate(case["devices"])
    ]
    capabilities = dict(case["capabilities"], segmented_network_agreement_v1=True,
                        segmented_hash_history_retention_v1=retained_history)
    by_device = {row["device"]: row for row in case["inventory"]}
    cluster_inventory = [dict(row, hostname=socket.gethostname()) for row in case["inventory"]]
    plans, runs, fallback_admissions = [], {}, []
    native_admission = {
        "graph_digest": case["graph"].digest(), "inventory": cluster_inventory,
        "devices": list(case["devices"]), "plan": dict(case["plan"], world=2),
        "rank_plans": [dict(case["plan"], world=2, rank=rank, capacity=measured["capacity"])
                       for rank, measured in enumerate(case["profile"]["rank_geometry"])],
        "owner_cuts": case["cuts"], "additional_reserve_bytes": case["reserve"],
    }

    def graph_plan(command, *, env, resident, **_):
        assert json.loads(Path(command[3]).read_text(encoding="utf-8")) == cluster_inventory
        assert not resident and env["MGBFS_GENERIC_VRAM_RESERVE_BYTES"] == str(case["reserve"])
        plans.append(env)
        return CompletedProcess(command, 0, stdout=json.dumps(native_admission))

    def dispatch(self, job, output):
        assert self is peers[0]
        with ThreadPoolExecutor(max_workers=2) as executor:
            tasks = [executor.submit(peer._run, job, output) for peer in peers]
            results = [task.result(timeout=6) for task in tasks]
            if mode == "bad-pin":
                assert results[0] == results[1]
                return results[0]
            return results

    def native_launch(graph, output, **options):
        if output is None:
            return dict(options["_native_env"])
        runs[options["device"]] = options
        report = _native_receipt(case)
        for rank in report["segment_memory_by_rank"]:
            rank["owner_lanes"] = 1
        return report

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(native_distribution, "native_runtime",
                        lambda executable=None, *, devices=None: ("test-native", {}))
    monkeypatch.setattr(native_distribution, "runtime_identity", lambda *_: case["runtime"])
    monkeypatch.setattr(distributed_launch, "_native_artifact_hashes", lambda *_: {"native": "bin", "cuda": "so"})
    monkeypatch.setattr(profile_selection, "local_hardware", lambda: (case["topology"], case["driver"]))
    monkeypatch.setattr(profile_selection, "_physical_gpu_slots", lambda devices, env: list(devices))
    monkeypatch.setattr(profile_selection, "query", graph_plan)
    monkeypatch.setattr(launch, "_require_memory_backend", lambda *_: capabilities)
    monkeypatch.setattr(launch, "run_graph", native_launch)
    def fallback_preflight(_graph, _native, arms, *_args, **_kwargs):
        fallback_admissions.append(tuple(arms))
        assert all(isinstance(prepare(), dict) for prepare in arms.values())
        return dict.fromkeys(arms, True), {}

    monkeypatch.setattr(distributed_launch, "preflight_execution_candidates", fallback_preflight)
    monkeypatch.setattr(Cluster, "inventory", lambda self, native, env, device: by_device[device])
    monkeypatch.setattr(Cluster, "_dispatch", dispatch)

    if mode == "bad-pin":
        session = open_session(gpus=2, profile_registry=case["catalog"], profile_registry_sha256="0" * 64)
        with pytest.raises(profile_selection.RegistryCatalogError, match="REGISTRY_CATALOG_UNVERIFIED"):
            peers[0].traverse(session, case["graph"], tmp_path / "cluster", "balanced", None)
        assert not plans and not fallback_admissions and not runs
        return
    if metadata_timeout:
        session = open_session(gpus=2, profile_registry=case["catalog"], profile_registry_sha256=case["pin"])
    else:
        _activate_catalog(tmp_path, monkeypatch, case)
        session = open_session(gpus=2)
    reports = peers[0].traverse(session, case["graph"], tmp_path / "cluster", "balanced",
                                29 if mode == "rolling" else None)
    assert set(runs) == set(case["devices"])
    assert all(run["_external_inventory"] == cluster_inventory for run in runs.values())
    if metadata_timeout or legacy_placement:
        assert not plans and len(fallback_admissions) == 1
        expected = "REGISTRY_STARTUP_DEADLINE" if metadata_timeout else "NO_COMPATIBLE_PROFILE"
        assert all(report["cluster_profile_registry"]["status"] == expected for report in reports)
        assert all(not run["autotune"] and "queue_capacity" not in run for run in runs.values())
        assert all(report["execution_selection"]["pilot_skip_reason"] == "COLD_INVENTORY_UNAVAILABLE"
                   for report in reports)
        return
    assert len(plans) == 1
    for report, run in zip(reports, (runs[device] for device in case["devices"])):
        assert report["cluster_profile_registry"]["evidence_sha256"] == case["evidence"]
        assert report["cluster_profile_registry"]["runtime_geometry"] == "CHANGED"
        assert (run["autotune"], run["shards"], run["_batch"], run["segment_strategy"]) == (False, 3, 2, "batch")
        assert run["_native_env"]["MGBFS_SEGMENT_OWNER_LANES"] == plans[0]["MGBFS_SEGMENT_OWNER_LANES"] == "2"
        assert run["_external_admission"] == {"plan": native_admission, "artifacts": {"native": "bin", "cuda": "so"}}
        if retained_history:
            assert report["cluster_profile_registry"]["hash_history_retention"] == "full"
            assert run["_native_env"]["MGBFS_SEGMENT_FULL_HISTORY"] == plans[0]["MGBFS_SEGMENT_FULL_HISTORY"] == "1"


def test_external_rank_uses_prepared_admission_for_the_native_command(tmp_path, monkeypatch, registry_case):
    from multigpubfs.cluster import _active
    from multigpubfs import host_memory

    case = registry_case
    inventory = case["inventory"]
    device = case["devices"][0]
    plan = dict(case["plan"], world=2)
    admission = {
        "graph_digest": case["graph"].digest(), "inventory": inventory,
        "devices": list(case["devices"]), "plan": plan, "rank_plans": [plan, plan],
        "owner_cuts": case["cuts"], "additional_reserve_bytes": case["reserve"],
    }

    class NativeCommandObserved(Exception):
        pass

    class Store:
        def __init__(self, *args):
            self.values = {}

        def put(self, key, value):
            self.values[key] = value

        def get(self, key):
            return self.values["identity/0" if key == "identity/1" else key]

        def report_error(self, error, world):
            assert isinstance(error, NativeCommandObserved)

        def close(self):
            pass

    def launch_rank(command, env, log):
        assert command[1] == "graph-rank" and command[4] == "0"
        config = json.loads(Path(command[3]).read_text(encoding="utf-8"))
        assert config == dict(admission, max_seconds=None)
        assert env["MGBFS_GENERIC_VRAM_RESERVE_BYTES"] == str(case["reserve"])
        raise NativeCommandObserved()

    def redundant_admission(*args, **kwargs):
        pytest.fail("Production queried inventory or recalculated the admitted plan")

    worker = Cluster(Placement(0, device, 2, "127.0.0.1", 1, 2, 3, "native-plan"), None, tmp_path)
    monkeypatch.setattr(worker, "inventory", redundant_admission)
    monkeypatch.setattr(worker, "launch_rank", launch_rank)
    monkeypatch.setattr(distributed_launch, "native_query", redundant_admission)
    monkeypatch.setattr(distributed_launch, "ControlStore", Store)
    monkeypatch.setattr(distributed_launch, "_native_artifact_hashes", lambda *_: {"native": "bin", "cuda": "so"})
    monkeypatch.setattr(host_memory, "admit", lambda *args: {})
    monkeypatch.setattr(launch, "native_runtime",
                        lambda executable=None, *, devices=None: ("test-native", {}))
    monkeypatch.setattr(launch, "_require_memory_backend",
                        lambda *args: dict(case["capabilities"], segmented_network_agreement_v1=True))
    for key, value in {"RANK": "0", "LOCAL_RANK": str(device), "WORLD_SIZE": "2",
                       "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "43123"}.items():
        monkeypatch.setenv(key, value)
    context = _active.set(worker)
    try:
        with pytest.raises(NativeCommandObserved):
            launch.run_graph(case["graph"], tmp_path / "traversal", device=device, shards=3, _batch=2,
                             executable="test-native", memory_backend="segmented24", segment_strategy="batch",
                             autotune=False, _native_env={}, _external_inventory=inventory,
                             _external_admission={"plan": admission, "artifacts": {"native": "bin", "cuda": "so"}})
    finally:
        _active.reset(context)


def test_registry_skips_incompatible_profiles_without_spending_live_probes(monkeypatch, registry_case):
    case = registry_case
    catalog = json.loads(case["catalog"].read_bytes())
    compatible = catalog["entries"][0]
    for digest, balanced_seconds, capacity_seconds in (("d", 0.5, 0.6), ("e", 0.7, 2.5)):
        profile = dict(case["profile"], segment_rows=4096)
        profile["rank_geometry"] = [dict(rank, rows_per_bank=4096) for rank in profile["rank_geometry"]]
        catalog["entries"].append(dict(
            compatible, evidence_sha256=digest * 64,
            profiles={"balanced": dict(profile, bfs_seconds=balanced_seconds),
                      "max_capacity": dict(profile, bfs_seconds=capacity_seconds)},
        ))
    case["catalog"].write_text(json.dumps(catalog), encoding="utf-8")
    queried_segment_rows = []

    def graph_plan(command, *, env, **_):
        assert command[1] == "graph-plan"
        queried_segment_rows.append(env["MGBFS_SEGMENT_MAX_ROWS"])
        return CompletedProcess(command, 0, stdout=json.dumps({"plan": case["plan"], "owner_cuts": case["cuts"]}))

    monkeypatch.setattr(native_distribution, "runtime_identity", lambda *_: case["runtime"])
    monkeypatch.setattr(profile_selection, "query", graph_plan)
    recipe, status = profile_selection.select_registry_recipe(
        {"source": str(case["catalog"]), "sha256": None}, case["graph"], "balanced", "fake-native",
        {"MGBFS_SEGMENT_MAX_ROWS": "2048"}, case["capabilities"], time.monotonic() + 5,
        hardware=lambda: (case["inventory"], case["devices"], case["layout"], case["driver"]),
        inventory=lambda: case["inventory"], packet_address=None,
    )
    assert queried_segment_rows == ["2048"]
    assert recipe is not None and recipe.evidence["bfs_seconds"] == 2.0
    assert status["status"] == "LIVE_ADMITTED_REGISTRY_PROFILE"
    assert status["evidence_sha256"] == case["evidence"]


@pytest.mark.parametrize("window", [None, 2])
def test_live_refusals_only_exclude_the_tested_geometry(monkeypatch, registry_case, window):
    case = registry_case
    catalog = json.loads(case["catalog"].read_bytes())
    matched = catalog["entries"][0]
    for index, digest in enumerate(("d", "e")):
        faster = {
            arm: dict(case["profile"], shards=4 + 2 * index + i, bfs_seconds=1 + (2 * index + i) / 10)
            for i, arm in enumerate(("balanced", "max_capacity"))
        }
        catalog["entries"].append(dict(matched, profiles=faster, evidence_sha256=digest * 64))
    clock = [100.0]
    attempts = []

    def graph_plan(command, **_):
        shards = int(command[4])
        attempts.append(shards)
        clock[0] += 1
        if shards != case["plan"]["shards"]:
            return CompletedProcess(command, 1)
        return CompletedProcess(command, 0, stdout=json.dumps({"plan": case["plan"], "owner_cuts": case["cuts"]}))

    monkeypatch.setattr(process_control, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(native_distribution, "runtime_identity", lambda *_: case["runtime"])
    monkeypatch.setattr(profile_selection, "query", graph_plan)
    recipe, status = profile_selection.select_registry_recipe(
        {"source": None}, case["graph"], "balanced", "native", {}, case["capabilities"],
        None if window is None else clock[0] + window, catalog=catalog, packet_address=None,
        hardware=lambda: (case["inventory"], case["devices"], case["layout"], case["driver"]),
        inventory=lambda: case["inventory"],
    )
    if window is None:
        assert attempts == [4, 5, 6, 7, 3]
        assert recipe is not None and status["evidence_sha256"] == case["evidence"]
    else:
        assert attempts == [4, 5]
        assert recipe is None and status == {"status": "REGISTRY_STARTUP_DEADLINE"}


@pytest.mark.parametrize("live_digest", [None, "f" * 64])
def test_nccl_mismatch_does_not_fall_through_to_legacy_timing(monkeypatch, registry_case, live_digest):
    case = registry_case
    catalog = json.loads(case["catalog"].read_bytes())
    legacy = catalog["entries"][0]
    catalog["entries"].append(dict(legacy, evidence_sha256="d" * 64,
                                   runtime=dict(case["runtime"], nccl_library_sha256="e" * 64)))

    def identity(*_, profile_nccl=False):
        assert profile_nccl
        return case["runtime"] if live_digest is None else dict(case["runtime"], nccl_library_sha256=live_digest)

    monkeypatch.setattr(native_distribution, "runtime_identity", identity)
    recipe, status = profile_selection.select_registry_recipe(
        {"source": None}, case["graph"], "balanced", "fake-native", {}, case["capabilities"],
        time.monotonic() + 5, catalog=catalog,
        hardware=lambda: (case["inventory"], case["devices"], case["layout"], case["driver"]),
        inventory=lambda: pytest.fail("incompatible runtime reached admission"), packet_address=None,
    )
    assert recipe is None and status["status"] == "NO_COMPATIBLE_PROFILE"


@pytest.mark.parametrize("idle_shift, free_shift, selected, charged", [
    ([10, 20], 0, 7, 500),  # take the maximum after charging each device
    ([20, 0], 0, 3, 900),   # 490 + 20 > 1000 / 2
    ([0, 0], 21, 3, 900),   # post-teardown drift on the second rank
    (None, 0, 3, 900),      # legacy peaks cannot justify a cross-pair bound
])
def test_merged_profile_compares_drift_to_actual_fastest_admitted_arm(
    monkeypatch, registry_case, idle_shift, free_shift, selected, charged,
):
    case = registry_case
    catalog = json.loads(case["catalog"].read_bytes())
    first = catalog["entries"][0]
    runtime = dict(case["runtime"], nccl_library_sha256="e" * 64)

    def arm(seconds, peaks, shift, after=0):
        row = dict(case["profile"], pressure_namespace="ambient", bfs_seconds=seconds,
                   peak_vram_bytes_by_rank=peaks)
        if shift is not None:
            row.update(baseline_vram_bytes_by_rank=[100 + delta for delta in shift],
                       before_free_bytes_by_rank=[2000, 2000], after_free_bytes_by_rank=[2000, 2000 - after])
        return row

    first.update(runtime=runtime, capacity_verification="LOWER_PHYSICAL_PEAK",
                 profiles={"balanced": arm(1, [1000, 800], [0, 0]),
                           "max_capacity": arm(3, [900, 700], [0, 0])})
    catalog["entries"].append(dict(first, evidence_sha256="d" * 64, profiles={
        "balanced": arm(2, [800, 700], idle_shift),
        "max_capacity": arm(7, [490, 480], idle_shift, free_shift),
    }))
    case["catalog"].write_text(json.dumps(catalog), encoding="utf-8")
    monkeypatch.setattr(native_distribution, "runtime_identity", lambda *_, **__: runtime)
    monkeypatch.setattr(profile_selection, "query", lambda command, **_: CompletedProcess(
        command, 0, stdout=json.dumps({"plan": case["plan"], "owner_cuts": case["cuts"]})))
    recipe, status = profile_selection.select_registry_recipe(
        {"source": str(case["catalog"]), "sha256": None}, case["graph"], "maxmemory", "fake-native",
        {}, case["capabilities"], time.monotonic() + 5,
        hardware=lambda: (case["inventory"], case["devices"], case["layout"], case["driver"]),
        inventory=lambda: case["inventory"], packet_address=None,
    )
    assert recipe.evidence["bfs_seconds"] == selected
    comparison = status["capacity_comparison"]
    assert comparison["baseline_evidence_sha256"] == case["evidence"]
    assert comparison["guarded_selected_peak_vram_bytes"] == charged
    assert comparison["slowdown_limit"] == (10 if selected == 7 else 4)


@pytest.mark.parametrize("reject_fastest, unknown_pressure", [(False, False), (True, False), (False, True)])
def test_registry_capacity_compares_against_fastest_live_recipe(
    monkeypatch, registry_case, reject_fastest, unknown_pressure,
):
    case = registry_case
    catalog = json.loads(case["catalog"].read_bytes())
    first = catalog["entries"][0]
    profile = dict(case["profile"], pressure_namespace="ambient")

    def arm(seconds, peak):
        return dict(profile, bfs_seconds=seconds, peak_vram_bytes_by_rank=[peak] * 2)

    fastest = arm(1, 100)
    if reject_fastest:
        fastest["rank_geometry"] = [dict(rank, free_bytes_at_admission=12 << 30)
                                     for rank in fastest["rank_geometry"]]
    first["profiles"] = {"balanced": fastest, "max_capacity": arm(4, 105)}
    if unknown_pressure:
        for old_arm in first["profiles"].values():
            old_arm["pressure_namespace"] = None
    capacity = arm(6 if reject_fastest else 3, 120)
    catalog["entries"].append(dict(first, evidence_sha256="d" * 64,
                                   profiles={"balanced": arm(2, 200), "max_capacity": capacity},
                                   capacity_verification="LOWER_PHYSICAL_PEAK"))
    case["catalog"].write_text(json.dumps(catalog), encoding="utf-8")
    admitted = []

    def graph_plan(command, *, env, **_):
        admitted.append(env["MGBFS_MEMORY_PRESET"])
        return CompletedProcess(command, 0, stdout=json.dumps({"plan": case["plan"], "owner_cuts": case["cuts"]}))

    monkeypatch.setattr(native_distribution, "runtime_identity", lambda *_: case["runtime"])
    monkeypatch.setattr(profile_selection, "query", graph_plan)
    recipe, status = profile_selection.select_registry_recipe(
        {"source": str(case["catalog"]), "sha256": None}, case["graph"], "maxmemory", "fake-native",
        {}, case["capabilities"], time.monotonic() + 5,
        hardware=lambda: (case["inventory"], case["devices"], case["layout"], case["driver"]),
        inventory=lambda: case["inventory"], packet_address=None,
    )
    if reject_fastest:
        assert admitted == ["balanced", "max_capacity"]
        assert recipe.evidence["bfs_seconds"] == 6
        assert status["historical_ratio"] == 3
        assert status["evidence_sha256"] == "d" * 64
    else:
        assert admitted == ["balanced"]
        assert recipe is None and status["status"] == "NO_COMPATIBLE_PROFILE"


@pytest.mark.parametrize("mode", ["full", "directed", "old-abi", "pressure", "shrunk",
                                  "scoped", "archive", "explicit-rolling"])
def test_registry_replays_one_bank_hash_only_on_comparable_full_history(
    monkeypatch, registry_case, mode,
):
    case = registry_case
    graph = (GraphDefinition.permutation([[1, 2, 0]], [0, 1, 2])
             if mode == "directed" else case["graph"])
    catalog = json.loads(case["catalog"].read_text(encoding="utf-8"))
    entry = catalog["entries"][0]
    entry["graph_digest"] = graph.digest()
    old = case["profile"]
    full = dict(old, bfs_seconds=1.0, banks=1, history_layers=1, peak_resident_rows_by_rank=[2, 1])
    if mode == "pressure":
        full["rank_geometry"] = [dict(rank, free_bytes_at_admission=12 << 30)
                                 for rank in full["rank_geometry"]]
    if mode == "scoped":
        full["rank_geometry"] = [dict(rank, capacity_limit_per_rank=2) for rank in full["rank_geometry"]]
    entry["profiles"] = {"balanced": full, "max_capacity": old}
    capabilities = dict(case["capabilities"], segmented_hash_history_retention_v1=mode != "old-abi")
    calls = []

    def graph_plan(command, *, env, **_):
        explicit = env.get("MGBFS_SEGMENT_FULL_HISTORY")
        calls.append(explicit)
        plan = dict(case["plan"], history_layers=1 if explicit == "1" or mode == "directed" else 3)
        capacities = [1, 2] if mode == "shrunk" and explicit == "1" else [2, 2]
        admitted = {"plan": plan, "rank_plans": [dict(plan, capacity=rows) for rows in capacities],
                    "inventory": case["inventory"], "owner_cuts": case["cuts"]}
        return CompletedProcess(command, 0, stdout=json.dumps(admitted))

    monkeypatch.setattr(native_distribution, "runtime_identity", lambda *_: case["runtime"])
    monkeypatch.setattr(profile_selection, "query", graph_plan)
    recipe, status = profile_selection.select_registry_recipe(
        {"source": str(case["catalog"]), "sha256": None}, graph, "balanced", "fake-native",
        {"MGBFS_SEGMENT_FULL_HISTORY": "0"} if mode == "explicit-rolling" else {},
        capabilities, time.monotonic() + 5, catalog=catalog, save_all_states=mode == "archive",
        hardware=lambda: (case["inventory"], case["devices"], case["layout"], case["driver"]),
        inventory=lambda: case["inventory"], packet_address=None,
    )
    if mode == "archive":
        assert recipe is None and not calls
        assert status == {"status": "RECIPE_UNAVAILABLE", "reason": "STATE_ARCHIVE_NOT_IN_PROFILE_SCHEMA"}
        return
    assert recipe.evidence == (full if mode in ("full", "directed") else old)
    expected_calls = {"full": ["1"], "shrunk": ["1", None], "explicit-rolling": ["0"]}
    assert calls == expected_calls.get(mode, [None])
    if mode != "full":
        assert "hash_history_retention" not in status
        return
    assert recipe.settings["MGBFS_SEGMENT_FULL_HISTORY"] == "1"
    assert status["hash_history_retention"] == "full"
    assert profile_selection.registry_launch_admission(recipe.admission, recipe) == recipe.admission
    live = dict(recipe.admission)
    live["rank_plans"] = [dict(live["rank_plans"][0], capacity=1), live["rank_plans"][1]]
    with pytest.raises(profile_selection.RegistryAdmissionRefused, match="RETAINED_HISTORY_CAPACITY"):
        profile_selection.registry_launch_admission(live, recipe)
    measured = _native_receipt(dict(case, profile=full, plan=recipe.admission["plan"]))
    assert profile_selection.registry_run_receipt(status, full, measured)["runtime_geometry"] == "MATCHED"
    measured["segment_memory_by_rank"][-1]["banks"] = 3
    assert profile_selection.registry_run_receipt(status, full, measured)["runtime_geometry"] == "UNVERIFIED"


@pytest.mark.parametrize("catalog_source", ["local", "offline-cache", "remote"])
def test_stalled_explicit_catalog_stops_before_live_selection(tmp_path, monkeypatch, registry_case, catalog_source):
    remote = "https://github.com/test/profiles/releases/download/v1/catalog.json"
    source = str(registry_case["catalog"]) if catalog_source == "local" else remote
    digest = registry_case["pin"]
    env = {"MGBFS_PROFILE_REGISTRY_CACHE": str(tmp_path)}
    if catalog_source == "offline-cache":
        _path(tmp_path / f"{digest}.json").write_bytes(registry_case["catalog"].read_bytes())
        env["MGBFS_PROFILE_REGISTRY_OFFLINE"] = "1"

    def stopped_import(command, *, timeout, capture_output):
        assert command[1:4] == ["-m", "multigpubfs.profile_registry", "import"]
        assert "--stdout" in command and ("--offline" in command) == (catalog_source == "offline-cache")
        assert 0 < timeout <= 0.5 and capture_output
        raise TimeoutExpired(command, timeout)

    monkeypatch.setattr(profile_selection.subprocess, "run", stopped_import)
    with pytest.raises(profile_selection.RegistryCatalogError, match="REGISTRY_CATALOG_DEADLINE"):
        profile_selection.select_registry_recipe(
            {"source": source, "sha256": digest}, registry_case["graph"], "balanced", "fake-native", env,
            registry_case["capabilities"], time.monotonic() + 0.5, hardware=lambda: pytest.fail("no catalog"),
            inventory=lambda: pytest.fail("no catalog"), packet_address=None,
        )


@pytest.mark.parametrize("preset", ["balanced", "maxmemory"])
@pytest.mark.parametrize("disable_bound", [False, True])
def test_registry_hash_replay_respects_live_lookup_bound(monkeypatch, registry_case, preset, disable_bound):
    case = registry_case
    catalog = json.loads(case["catalog"].read_bytes())
    bounded = dict(case["profile"], pressure_namespace="ambient", peak_vram_bytes_by_rank=[200, 200])
    unbounded = dict(bounded, strategy="warp", bfs_seconds=1.0, hash_lookup_series_limit=None,
                     batch_hash_prefix_probe=False, peak_vram_bytes_by_rank=[100, 100])
    catalog["entries"][0].update(profiles={"balanced": bounded, "max_capacity": unbounded},
                                 capacity_verification="LOWER_PHYSICAL_PEAK")
    case["catalog"].write_text(json.dumps(catalog), encoding="utf-8")
    capabilities = dict(case["capabilities"], segmented_strategies_v1={"batch": True, "warp": True})
    env = {"MGBFS_SEGMENT_HASH_SERIES": "0"} if disable_bound else {}
    admitted = []

    def graph_plan(command, *, env, **_):
        admitted.append(env["MGBFS_SEGMENT_STRATEGY"])
        return CompletedProcess(command, 0, stdout=json.dumps({"plan": case["plan"], "owner_cuts": case["cuts"]}))

    monkeypatch.setattr(native_distribution, "runtime_identity", lambda *_: case["runtime"])
    monkeypatch.setattr(profile_selection, "query", graph_plan)
    recipe, status = profile_selection.select_registry_recipe(
        {"source": str(case["catalog"]), "sha256": None}, case["graph"], preset, "fake-native", env,
        capabilities, time.monotonic() + 5,
        hardware=lambda: (case["inventory"], case["devices"], case["layout"], case["driver"]),
        inventory=lambda: case["inventory"], packet_address=None,
    )
    if disable_bound:
        assert admitted == ["warp"] and recipe.memory.strategy == "warp"
    else:
        assert admitted == ["batch"]
        if preset == "maxmemory":
            assert recipe is None
        else:
            assert recipe.memory.strategy == "batch"
            assert recipe.settings["MGBFS_SEGMENT_HASH_SERIES"] == "1"


@pytest.mark.parametrize("env, admitted", [
    ({}, True),
    ({key: "0" for key in (
        "MGBFS_DENSE_CYCLIC_PHASE", "MGBFS_DENSE_PRIME_PHASE_SPAN",
        "MGBFS_DENSE_AFFINE_COORDINATES", "MGBFS_DENSE_AFFINE_LAYOUT", "MGBFS_DENSE_AFFINE_BINARY",
        "MGBFS_DENSE_XOR_PULL", "MGBFS_DENSE_XOR_PULL_GROUPED",
    )}, True),
    ({"MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES": "0", "MGBFS_SEGMENT_HASH_HOST_BYTES": str(128 << 20)}, False),
    ({"MGBFS_BITMAP_FRONTIER": "dense"}, False),
    ({"MGBFS_DENSE_PRODUCT_RANK": "1"}, False),
    ({"MGBFS_DENSE_ADJACENT_RANK": "1"}, False),
    ({"MGBFS_DENSE_CYCLIC_PHASE": "1"}, False),
    ({"MGBFS_DENSE_CYCLIC_PHASE": "auto"}, False),
    ({"MGBFS_DENSE_PRIME_PHASE_SPAN": "1"}, False),
    ({"MGBFS_DENSE_AFFINE_COORDINATES": "matrix"}, False),
    ({"MGBFS_DENSE_AFFINE_COORDINATES": "unsupported"}, False),
    ({"MGBFS_DENSE_AFFINE_LAYOUT": "{}"}, False),
    ({"MGBFS_DENSE_AFFINE_LAYOUT": "unsupported"}, False),
    ({"MGBFS_DENSE_AFFINE_BINARY": "1"}, False),
    ({"MGBFS_DENSE_AFFINE_BINARY": "unsupported"}, False),
    ({"MGBFS_DENSE_XOR_PULL": "auto"}, False),
    ({"MGBFS_DENSE_XOR_PULL_GROUPED": "1"}, False),
    ({"MGBFS_DENSE_XOR_PULL_GROUPED": "unsupported"}, False),
])
def test_registry_replay_respects_unrecorded_worker_overrides(monkeypatch, registry_case, env, admitted):
    case = registry_case
    probes = []

    def graph_plan(command, **_):
        assert admitted, "must refuse before admission"
        probes.append(command[1])
        return CompletedProcess(command, 0, stdout=json.dumps({"plan": case["plan"], "owner_cuts": case["cuts"]}))

    monkeypatch.setattr(native_distribution, "runtime_identity", lambda *_: case["runtime"])
    monkeypatch.setattr(profile_selection, "query", graph_plan)
    recipe, status = profile_selection.select_registry_recipe(
        {"source": str(case["catalog"]), "sha256": None}, case["graph"], "balanced", "fake-native",
        env, case["capabilities"], time.monotonic() + 5,
        hardware=lambda: (case["inventory"], case["devices"], case["layout"], case["driver"]),
        inventory=lambda: case["inventory"], packet_address=None,
        catalog=json.loads(case["catalog"].read_bytes()),
    )
    if admitted:
        assert recipe is not None and probes == ["graph-plan"]
        assert status["status"] == "LIVE_ADMITTED_REGISTRY_PROFILE"
        assert status["evidence_sha256"] == case["evidence"]
    else:
        assert recipe is None and not probes


@pytest.mark.parametrize("startup_deadline,env,expected", [
    (99.0, {}, []), (102.0, {}, [2]), (177.0, {}, [77]),
    (177.0, {"MGBFS_NATIVE_QUERY_SECONDS": "11"}, [11]),
    (None, {"MGBFS_NATIVE_QUERY_SECONDS": "11"}, [11]),
])
def test_activated_registry_discovery_shares_initial_deadline(monkeypatch, startup_deadline, env, expected):
    calls = []
    monkeypatch.setattr(process_control, "time", SimpleNamespace(monotonic=lambda: 100.0))

    def load(command, *, timeout, capture_output):
        assert capture_output and "--timeout" not in command  # Public download timeout is independent.
        calls.append(timeout)
        return CompletedProcess(command, 0, stdout="null")

    monkeypatch.setattr(profile_selection.subprocess, "run", load)
    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    assert profile_selection.load_activated_catalog(
        {"source": None, "sha256": None}, env, graph, startup_deadline=startup_deadline,
    ) is None
    assert calls == expected


def test_registry_without_autotune_charges_discovery_and_inventory(tmp_path, monkeypatch, registry_case):
    case = registry_case
    clock = [100.0]
    leases = []

    def read(*_):
        leases.append(process_control.profile_remaining())
        clock[0] += 3
        return json.loads(case["catalog"].read_bytes())

    def inventory(*_):
        clock[0] += 4
        return case["inventory"]

    def plan(command, **_):
        assert command[1] == "graph-plan"
        leases.append(process_control.profile_remaining())
        raise RuntimeError("STOP_AT_LIVE_ADMISSION")

    monkeypatch.setattr(process_control, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(api, "native_runtime", lambda *_a, **_k: ("test-native", {}))
    monkeypatch.setattr(api, "_require_memory_backend", lambda *_: case["capabilities"])
    monkeypatch.setattr(generic_session.Pool, "inventory", inventory)
    monkeypatch.setattr(native_distribution, "runtime_identity", lambda *_: case["runtime"])
    monkeypatch.setattr(profile_selection, "_load_catalog", read)
    monkeypatch.setattr(profile_selection, "local_profile_hardware", lambda *_: (case["layout"], case["driver"]))
    monkeypatch.setattr(profile_selection, "query", plan)
    with open_session(devices=case["devices"], tune="off", output_root=tmp_path) as session:
        with pytest.raises(RuntimeError, match="STOP_AT_LIVE_ADMISSION"):
            session.bfs(case["graph"], max_seconds=23)
    assert leases == [23, 16]
