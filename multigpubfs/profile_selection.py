"""Use compatible Registry recipes only after native admission of the live ranks."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from .memory_admission import (BITMAP_MIXED_INTERVAL_ABI, BITMAP_MIXED_WIDE_ABI, DENSE_COLOR_BITS_ENV,
                               coordinate_environment_keys,
                               LOCAL_DIRECT_RANK_ENV, MIXED_INTERVAL_ENV, TraversalMemory, bounded_hash_available,
                               mixed_rank_requires_wide_abi)
from .process_control import ProfileBudgetExpired, profile_budget, profile_remaining, profile_response_timeout, query
from .profile_registry import _MIXED_INTERVAL_LAYOUT


@dataclass(frozen=True)
class RegistryRecipe:
    memory: TraversalMemory
    settings: dict
    evidence: dict
    preset: str
    admission: dict
    archive: bool = False


class RegistryAdmissionRefused(RuntimeError):
    pass


class RegistryCatalogError(RuntimeError):
    """The caller's explicit catalog could not be loaded and verified."""


def registry_recovery_selection(recipe, configs, execution, *, save_all_states=True):
    """Identify the stopped production plan without inheriting another plan's pilot or timing."""
    from .memory_admission import TraversalArm

    key = "registry_archive" if save_all_states else "registry_counts"
    configs[key] = TraversalArm(recipe.memory, recipe.preset)
    return dict(status="REGISTRY_CAPACITY_STOP", selected=key, speed_status="UNVERIFIED",
                candidates=[key, *execution.get("candidates", ())], attempts=[],
                excluded=execution.get("excluded", {}), launch_memory_preset=recipe.preset,
                launch_memory_backend=recipe.memory.backend, launch_segment_strategy=recipe.memory.strategy)


def registry_source(source, sha256, env):
    if source is None:
        source = env.get("MGBFS_PROFILE_REGISTRY")
        if sha256 is None:
            sha256 = env.get("MGBFS_PROFILE_REGISTRY_SHA256")
    if source is not None:
        return {"source": os.fspath(source), "sha256": sha256}
    return {"source": None, "sha256": None} if sha256 is None else None


def local_hardware():
    from .autotune import _system_info

    topology = _system_info(["nvidia-smi", "topo", "-m"])
    hardware = _system_info(["nvidia-smi", "--query-gpu=uuid,driver_version,name", "--format=csv,noheader"])
    if topology.returncode or hardware.returncode:
        return None
    versions = {line.split(",")[1].strip() for line in hardware.stdout.splitlines() if line.count(",") >= 2}
    return (topology.stdout, next(iter(versions))) if len(versions) == 1 else None


def nccl_profile_network(env):
    return {key: hashlib.sha256(value.encode()).hexdigest()
            for key, value in env.items() if key.startswith("NCCL_")}


def _physical_gpu_slots(devices, env, *, visible=None):
    from .autotune import _system_info
    from .native_assets import AssetError, run_hardware_probe

    if sys.platform != "linux":
        return None
    try:
        hardware = run_hardware_probe(timeout=profile_response_timeout(env), env=env)
        by_device = {row["logical_id"]: row["pci_bus_id"] for row in hardware["devices"]}
        physical = _system_info(["nvidia-smi", "--query-gpu=index,pci.bus_id,mig.mode.current", "--format=csv,noheader"])
        if physical.returncode:
            return None

        def bus_key(pci):
            domain, address = pci.strip().lower().split(":", 1)
            return int(domain, 16), address

        by_bus = {}
        for line in physical.stdout.splitlines():
            index, bus, mig = (field.strip() for field in line.split(","))
            if mig != "Enabled":
                key = bus_key(bus)
                if key in by_bus:
                    return None
                by_bus[key] = int(index)
        selected = [by_bus[bus_key(by_device[device])] for device in devices]
        if visible is not None:
            mapping = {by_bus[bus_key(pci)]: ordinal for ordinal, pci in by_device.items()
                       if bus_key(pci) in by_bus}
            if len(mapping) == len(by_device):
                visible.update(mapping)
        return selected
    except (AssetError, AttributeError, OSError, ValueError, KeyError, TypeError):
        return None


def local_profile_hardware(devices, env, *, visible=None):
    from .profile_registry import local_profile_topology

    result = local_hardware()
    if result is None:
        return None
    topology, driver = result
    slots = (_physical_gpu_slots(devices, env) if visible is None else
             _physical_gpu_slots(devices, env, visible=visible))
    layout = local_profile_topology(topology, slots, nccl_profile_network(env))
    if layout is not None:
        return layout, driver
    return result if len(devices) == 1 else None


def cluster_hardware(rank_metadata, inventory):
    if any(item is None for item in rank_metadata) or len(rank_metadata) != len(inventory):
        return None
    devices = [item["device"] for item in inventory]
    return inventory, devices, {"rank_metadata": rank_metadata}, None


def cluster_rank_hardware(env, host, *, device=None):
    from .cluster import _local_cuda_device
    from .profile_registry import local_profile_topology

    result = local_hardware()
    if result is None:
        return None
    topology, driver = result
    metadata = {"host": host, "topology": topology, "driver": driver,
                "network": nccl_profile_network(env)}
    if device is None:
        local_rank = env.get("LOCAL_RANK", env.get("SLURM_LOCALID"))
        try:
            device = _local_cuda_device(None if local_rank is None else int(local_rank), env)
        except (TypeError, ValueError):
            return None
        if device is None:
            return metadata
    slots = _physical_gpu_slots([device], env)
    if slots is None or local_profile_topology(topology, slots, metadata["network"]) is None:
        return None
    metadata["topology_device"] = slots[0]
    return metadata


def _compatible_recipe(profile, env, capabilities, packet_address, *, graph=None, full_history=False):
    # A legacy recipe cannot establish historical performance with worker
    # settings its schema did not record. Let normal launch selection honor them.
    retention = "1" if full_history else "0"
    interval = profile.get("dense_interval")
    product = profile.get("dense_product")
    mixed_interval = product is not None and product.get("owner_layout") == _MIXED_INTERVAL_LAYOUT
    interval_setting = "1" if mixed_interval else "0"
    dense = product if product is not None else interval
    frontier = "dense" if dense is not None else "queue"
    if (env.get("MGBFS_BITMAP_FRONTIER", frontier) != frontier or env.get(DENSE_COLOR_BITS_ENV) not in (None, "3")
        or env.get(MIXED_INTERVAL_ENV, interval_setting) != interval_setting
        or any(env.get(key, "0") != "0" for key in coordinate_environment_keys())
        or dense is None and (env.get("MGBFS_DENSE_ADJACENT_RANK") == "1" or any(key in env for key in (
            "MGBFS_SEGMENT_BITMAP_OWNER_SUFFIX", "MGBFS_BITMAP_DENSE_PREFIX",
        )))
        or product is None and env.get("MGBFS_DENSE_PRODUCT_RANK") == "1"
        or product is not None and "MGBFS_SEGMENT_BITMAP_OWNER_SUFFIX" in env
        or any(key in env for key in (
            "MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES", "MGBFS_SEGMENT_HASH_HOST_BYTES",
            "MGBFS_SEGMENT_HISTORY_DIRECTORY", "MGBFS_SEGMENT_HISTORY_RAM_BYTES",
            "MGBFS_SEGMENT_HISTORY_DISK_BYTES",
        )) or any(env.get(key, "0") != "0" for key in (
            "MGBFS_SEGMENT_GENERATION_TRANSFER_ROWS", "MGBFS_SEGMENT_GENERATION_OVERLAP",
            "MGBFS_SEGMENT_GENERATION_SERIALIZED",
            "MGBFS_SEGMENT_REDUCE_GENERATORS",
            "MGBFS_SEGMENT_WIDE_SENDER_FILTER",
            "MGBFS_SEGMENT_BITMAP_OWNER_ORDER", "MGBFS_SEGMENT_DENSE_RANK_PREFILTER",
            "MGBFS_SEGMENT_DENSE_OWNER_ADAPT", LOCAL_DIRECT_RANK_ENV,
            "MGBFS_DENSE_XOR_PULL", "MGBFS_DENSE_XOR_PULL_GROUPED",
        )) or env.get("MGBFS_SEGMENT_FULL_HISTORY", retention) != retention):
        return None
    backend = profile["memory_backend"]
    strategy = profile["strategy"]
    codec = profile["resident_codec"]
    wire = profile["packet_wire"]
    packed = codec == "pack4-v1" or interval is not None
    required = {
        "segmented24": "segmented24_v1",
        "permutation_bitmap": "permutation_bitmap_v1",
    }[backend]
    if (capabilities.get(required) is not True
            or strategy != "atomic" and capabilities.get("segmented_strategies_v1", {}).get(strategy) is not True
            or packed and capabilities.get("bitmap_pack4_experimental_v1") is not True
            or codec == "alphabet8-v1" and capabilities.get("segmented_resident_alphabet8_v1") is not True
            or profile["compact_transport"] and capabilities.get("segmented_packet_transport_v1") is not True
            or profile["exact_exchange"] and capabilities.get("segmented_exact_exchange_v1") is not True
            or full_history and capabilities.get("segmented_hash_history_retention_v1") is not True):
        return None
    if dense is not None and dense["prefix"] == "grouped" and capabilities.get(
            "bitmap_dense_grouped_prefix_v1") is not True:
        return None
    if interval is not None:
        from .memory_admission import BITMAP_MULTISET_INTERVAL_ABI
        from .profile_registry import _dense_interval_kind

        kind = _dense_interval_kind(graph, interval) if graph is not None else None
        if (kind is None
                or capabilities.get("bitmap_dense_rank_interval_v1") is not True
                or kind == "multiset" and capabilities.get(BITMAP_MULTISET_INTERVAL_ABI) is not True):
            return None
    if product is not None:
        from .profile_registry import _dense_product_graph

        if (graph is None or any(capabilities.get(key) is not True for key in (
                "bitmap_dense_product_rank_v1", "bitmap_dense_mixed_rank_v1",
                "permutation_bitmap_position_orbits_v1"))
                or mixed_interval and capabilities.get(BITMAP_MIXED_INTERVAL_ABI) is not True
                or mixed_rank_requires_wide_abi(graph) and capabilities.get(BITMAP_MIXED_WIDE_ABI) is not True
                or not _dense_product_graph(graph, product, profile["state_bytes"])):
            return None
    if backend == "segmented24":
        bounded = bounded_hash_available(capabilities, env)
        if strategy == "batch":
            if not bounded or profile["hash_lookup_series_limit"] != 64:
                return None
        elif bounded:
            return None

    settings = {
        "MGBFS_SEGMENT_EXACT_EXCHANGE": profile["exact_exchange"],
        "MGBFS_SEGMENT_OWNER_LANES": profile["owner_lanes"],
        "MGBFS_SEGMENT_QUEUE_CAP": profile["queue_capacity"],
        "MGBFS_SEGMENT_MAX_ROWS": profile["segment_rows"],
        "MGBFS_SEGMENT_COMPACT_POS": profile["compact_positions"],
        "MGBFS_SEGMENT_STRATEGY": strategy,
        "MGBFS_SEGMENT_PACK4": packed,
        "MGBFS_SEGMENT_RESIDENT_ALPHABET8": codec == "alphabet8-v1",
    }
    if backend == "permutation_bitmap":
        if dense is None:
            settings["MGBFS_BITMAP_BANKS"] = profile["banks"]
        settings["MGBFS_SEGMENT_BITMAP_OWNER_PAGE"] = profile["bitmap_owner_page"] or 0
    if dense is not None:
        settings.update(
            MGBFS_BITMAP_FRONTIER="dense",
            MGBFS_BITMAP_DENSE_PREFIX=dense["prefix"],
            MGBFS_BITMAP_DENSE_ACTIVE_INDEX=any(dense["active_tiles_by_rank"]),
            MGBFS_DENSE_ADJACENT_RANK=interval is not None and interval["adjacent_rank"],
            MGBFS_DENSE_PRODUCT_RANK=product is not None,
        )
    if interval is not None:
        settings["MGBFS_SEGMENT_BITMAP_OWNER_SUFFIX"] = interval["suffix"]
    if product is not None:
        settings.update({"MGBFS_DENSE_XOR_PULL": "0", MIXED_INTERVAL_ENV: interval_setting})
    if full_history:
        settings["MGBFS_SEGMENT_FULL_HISTORY"] = "1"
    if backend == "segmented24" and strategy == "batch":
        settings["MGBFS_SEGMENT_HASH_SERIES"] = profile["hash_lookup_series_limit"] == 64
        settings["MGBFS_SEGMENT_HASH_PREFIX_PROBE"] = profile["batch_hash_prefix_probe"]
        if profile["batch_owner_tile"] is not None:
            settings["MGBFS_SEGMENT_BATCH_TILE"] = profile["batch_owner_tile"]
    if wire is not None:
        settings.update(
            MGBFS_SEGMENT_PACKET_RING_SLOTS=profile["compact_packet_slots"],
            MGBFS_SEGMENT_PACKET_RX_SLOTS=profile["compact_receive_slots"],
            MGBFS_SEGMENT_PACKET_ROUTE_LOOKAHEAD=profile["compact_route_lookahead"],
            MGBFS_SEGMENT_PACKET_PACK4_DIRECT=wire["pack4_direct_owner"],
            MGBFS_SEGMENT_PACKET_BYTE_DIRECT=wire["byte_direct_owner"],
            MGBFS_SEGMENT_PACKET_ROUTE_PROGRESS=wire["route_receive_progress"],
        )
        if packed and (interval is None or not interval["adjacent_rank"]):
            settings["MGBFS_SEGMENT_PACKET_PACK4"] = wire["wire_state_bytes_per_row"] == 0
        elif wire["wire_record_bytes_per_row"] == 16:
            width = wire["wire_state_bytes_per_row"]
            settings["MGBFS_SEGMENT_PACKET_BINARY"] = width == 8 and profile["state_bytes"] == 1
            settings["MGBFS_SEGMENT_PACKET_RANGE16"] = width != 0 and profile["state_bytes"] == 8
    settings = {key: str(int(value)) if isinstance(value, bool) else str(value)
                for key, value in settings.items()}
    packet_key = "MGBFS_SEGMENT_PACKET_CONTROL_ADDR"
    if (any(key in env and env[key] != value for key, value in settings.items())
            or any(key.startswith("MGBFS_SEGMENT_TEST_") for key in env)
            or "MGBFS_SEGMENT_MAX_RANK_STATES" in env or "MGBFS_SEGMENT_ROWS" in env
            or wire is None and packet_key in env):
        return None
    if wire is not None and packet_key not in env:
        if packet_address is None:
            return None
        settings[packet_key] = packet_address()
    options = {
        "shards": profile["shards"], "_batch": profile["batch"],
        "owner_lanes": profile["owner_lanes"], "queue_capacity": profile["queue_capacity"],
        "segment_rows": profile["segment_rows"],
        "bitmap_pack4": packed,
        "resident_alphabet8": codec == "alphabet8-v1",
    }
    if dense is not None:
        layout = "cyclic"
        if interval is not None:
            suffix = interval["suffix"]
            layout = {"suffix_length": suffix} if suffix else "lex-rank-interval"
        options["bitmap_frontier"] = "dense"
        if mixed_interval:
            options["bitmap_owner_page"] = 0
        else:
            options["bitmap_owner_layout"] = layout
    return TraversalMemory(backend, strategy, "LIVE_ADMITTED_REGISTRY_PROFILE", options), settings


def _registry_pressure(inventory, profile):
    ranks = profile["rank_geometry"]
    return len(inventory) != len(ranks) or any(
        rank["free_bytes_at_admission"] is not None
        and current["free_bytes"] < rank["free_bytes_at_admission"]
        for current, rank in zip(inventory, ranks)
    )


def _validate_live_recipe(admission, profile, *, freeze_owner_cuts, full_history=False, archive=False):
    plan = admission["plan"]
    defaults = {"compact_transport": False, "compact_route_lookahead": False,
                "compact_packet_slots": 1, "compact_receive_slots": 1}
    geometry = ("shards", "batch", "history_layers", "state_bytes", *defaults)
    if (any(plan.get(key, defaults.get(key)) != profile[key] for key in geometry)
            or plan["queue_capacity"] < profile["queue_capacity"]):
        return None, "RECIPE_LIVE_GEOMETRY_CHANGED"
    ranks = profile["rank_geometry"]
    live = admission.get("rank_plans", [])
    if full_history or archive:
        if (not isinstance(live, list) or len(live) != len(ranks)
                or any(not isinstance(current, dict)
                       or archive and (type(current.get("capacity")) is not int or current["capacity"] <= 0)
                       or any(current.get(key, defaults.get(key)) != profile[key] for key in geometry)
                       or current.get("queue_capacity", 0) < profile["queue_capacity"]
                       for current in live)):
            return None, "RECIPE_LIVE_GEOMETRY_CHANGED"
    if full_history:
        if any(rank["capacity_limit_per_rank"] is not None for rank in ranks):
            return None, "EXPLICIT_CAPACITY_RECIPE"
        if any(current.get("capacity", 0) < peak or rank["capacity"] < peak
               for rank, current, peak in zip(ranks, live, profile["peak_resident_rows_by_rank"])):
            return None, "RECIPE_LIVE_RETAINED_HISTORY_CAPACITY"
    cuts = profile["owner_cuts"]
    if cuts is None or admission.get("owner_cuts") == cuts:
        return admission, None
    if (not freeze_owner_cuts or len(live) != len(ranks)
            or any(rank["free_bytes_at_admission"] is None or rank["additional_reserve_bytes"] is None
                   or rank["capacity"] < peak or current.get("capacity", 0) < rank["capacity"]
                   for rank, current, peak in zip(ranks, live, profile["peak_resident_rows_by_rank"]))):
        return None, "RECIPE_LIVE_GEOMETRY_CHANGED"
    # The native planner weights hash owners by admitted rank capacity.
    # Accept the historical weights only within every rank's live capacity.
    total = sum(rank["capacity"] for rank in ranks)
    cumulative, qualified_cuts = 0, [0]
    for rank in ranks:
        cumulative += rank["capacity"]
        qualified_cuts.append(((cumulative << 32) + total - 1) // total)
    if cuts != qualified_cuts:
        return None, "RECIPE_LIVE_GEOMETRY_CHANGED"
    return dict(admission, owner_cuts=cuts), None


def registry_launch_admission(admission, recipe):
    if _registry_pressure(admission["inventory"], recipe.evidence):
        raise RegistryAdmissionRefused("RECIPE_VRAM_PRESSURE")
    accepted, refusal = _validate_live_recipe(
        admission, recipe.evidence, freeze_owner_cuts=True,
        full_history=recipe.settings.get("MGBFS_SEGMENT_FULL_HISTORY") == "1",
        archive=recipe.archive,
    )
    if refusal is not None:
        raise RegistryAdmissionRefused(refusal)
    return accepted


def _live_admission_environment(preset, env, capabilities, inventory, memory, settings, profile):
    from .distributed_launch import _match_resident_reserve
    from .launch import _apply_memory_preset

    if any(rank.get("capacity_limit_per_rank") is not None for rank in profile["rank_geometry"]):
        return None, "EXPLICIT_CAPACITY_RECIPE"
    if _registry_pressure(inventory, profile):
        return None, "RECIPE_VRAM_PRESSURE"
    planning = _apply_memory_preset(dict(env, **settings), memory.backend,
                                    "max_capacity" if preset == "maxmemory" else "balanced")
    planning.update(MGBFS_EXPERIMENTAL_SEGMENTED24="1", MGBFS_GENERIC_HISTORY="hash",
                    MGBFS_GENERIC_TRANSPORT="full", MGBFS_GENERIC_SORT="none",
                    MGBFS_GENERIC_GENERATOR="cuda")
    try:
        planning = _match_resident_reserve(planning, inventory)
    except RuntimeError:
        return None, "RECIPE_RESERVE_CONSENSUS"
    if memory.backend == "permutation_bitmap":
        planning["MGBFS_EXPERIMENTAL_BITMAP"] = "1"
        orbital = capabilities.get("permutation_bitmap_position_orbits_v1") is True
        planning["_MGBFS_BITMAP_POSITION_ORBITS_CAPABLE"] = "1" if orbital else "0"
    else:
        planning.pop("MGBFS_EXPERIMENTAL_BITMAP", None)
    return planning, None


def _live_admit(graph, native, planning, inventory, profile, *, freeze_owner_cuts=True,
                full_history=False, archive=False):
    with tempfile.TemporaryDirectory(prefix="mgbfs-registry-admission-") as folder:
        graph_path, inventory_path = Path(folder) / "graph.json", Path(folder) / "inventory.json"
        graph_path.write_text(graph.to_json(), encoding="utf-8")
        inventory_path.write_text(json.dumps(inventory), encoding="utf-8")
        result = query([native, "graph-plan", str(graph_path), str(inventory_path),
                        str(profile["shards"]), "auto", str(profile["batch"])],
                       env=planning, resident=False, capture_output=True, text=True)
    if result.returncode:
        return None, "RECIPE_REJECTED_BY_LIVE_ADMISSION"
    return _validate_live_recipe(
        json.loads(result.stdout), profile, freeze_owner_cuts=freeze_owner_cuts,
        full_history=full_history, archive=archive,
    )


def registry_run_receipt(status, expected, report, *, graph=None, output=None):
    from .profile_registry import (SCHEMA, _ARCHIVE_SCHEMA, _COMMON, _PLAN, _case_profile,
                                   _confirmed_hash_full_history, _canonical, _sha256)

    if expected is None:
        return status
    receipt = dict(status)
    historical_network = receipt.pop("historical_network_by_rank", None)
    if report.get("capacity_recovery") is not None:
        # A later attempt may have used a different map or queue, even when
        # output sizes match the Registry profile. Do not inherit its timing.
        return dict(receipt, runtime_geometry="UNVERIFIED")
    archive = receipt.get("result_contract") == "STATE_ARCHIVE"
    if archive:
        from .traversal_receipt import completed_archive_rank_bytes

        if (graph is None or output is None or report.get("reason") != "FRONTIER_EXHAUSTED"
                or report.get("graph_digest") != graph.digest()
                or not receipt.get("archive_rank_bytes")
                or completed_archive_rank_bytes(graph, output, report) != receipt["archive_rank_bytes"]
                or _sha256(_canonical(report.get("layer_sizes"))) != receipt.get("archive_layers_sha256")):
            return dict(receipt, runtime_geometry="UNVERIFIED")
    if status.get("hash_history_retention") == "full" and (
            report.get("state_archive") is not None
            or not _confirmed_hash_full_history(report, report.get("segment_memory_by_rank", []))):
        return dict(receipt, runtime_geometry="UNVERIFIED")
    try:
        actual = _case_profile(report, report["devices"], _ARCHIVE_SCHEMA if archive else SCHEMA)
    except (ValueError, TypeError, KeyError, IndexError):
        return dict(receipt, runtime_geometry="UNVERIFIED")
    fields = (*_COMMON, *_PLAN, "memory_backend", "owner_cuts")
    rank_fields = ("admitted_batch", "rows_per_bank", "capacity_limit_per_rank", "reserve_bytes")
    matches = (len(actual["rank_geometry"]) == len(expected["rank_geometry"])
               and all(actual[field] == expected[field] for field in fields)
               and actual.get("dense_interval") == expected.get("dense_interval")
               and actual.get("dense_product") == expected.get("dense_product")
               and all(left[field] == right[field] for left, right in
                       zip(actual["rank_geometry"], expected["rank_geometry"]) for field in rank_fields))
    receipt["runtime_geometry"] = "MATCHED" if matches else "CHANGED"
    policy = report.get("communication_preflight", {}).get("policy") or {}
    network_matches = (historical_network is not None and all(
        network.get(key) == value for key, value in nccl_profile_network(policy).items()
        for network in historical_network
    ))
    if (matches and network_matches and report.get("status") == "COMPLETE"
            and status.get("capacity_comparison", {}).get("guarded_selected_peak_vram_bytes") is not None):
        receipt["capacity_slowdown_status"] = "MEASURED_FULL_BFS_HISTORICAL_RATIO"
    return receipt


def _load_catalog(spec, env):
    from .profile_registry import registry_cache_dir

    source, digest = spec["source"], spec["sha256"]
    command = [sys.executable, "-m", "multigpubfs.profile_registry", "import",
               "--cache-dir", str(registry_cache_dir(env)), "--stdout"]
    if digest is not None:
        command.extend(("--sha256", digest))
    if env.get("MGBFS_NATIVE_OFFLINE") == "1" or env.get("MGBFS_PROFILE_REGISTRY_OFFLINE") == "1":
        command.append("--offline")
    if source is not None:
        command.extend(("--", source))
    # Local files and the pinned cache may also be on a stalled filesystem.
    try:
        result = subprocess.run(command, timeout=profile_response_timeout(env), capture_output=True)
    except subprocess.TimeoutExpired as error:
        raise ProfileBudgetExpired("REGISTRY_CATALOG_DEADLINE") from error
    if result.returncode:
        raise ValueError("PROFILE_REGISTRY_IMPORT_FAILED")
    return json.loads(result.stdout)


def _explicit_catalog(spec, env):
    # Keep import failures separate from a later timeout while matching the
    # verified catalog against the live ranks. The latter is an ordinary miss.
    try:
        catalog = _load_catalog(spec, env)
    except ProfileBudgetExpired as error:
        raise RegistryCatalogError("REGISTRY_CATALOG_DEADLINE") from error
    except (OSError, ValueError, TypeError) as error:
        raise RegistryCatalogError(f"REGISTRY_CATALOG_UNVERIFIED: {type(error).__name__}") from error
    if not isinstance(catalog, dict):
        raise RegistryCatalogError("REGISTRY_CATALOG_UNVERIFIED: missing catalog")
    if "error" in catalog:
        raise RegistryCatalogError(f"REGISTRY_CATALOG_UNVERIFIED: {catalog['error']}")
    return catalog


def load_activated_catalog(spec, env, graph, *, startup_deadline=None, save_all_states=False):
    """Read the saved default once, charging discovery to the optional phase."""
    from .profile_registry import _GEOMETRY_SCHEMA

    catalog = None
    try:
        with profile_budget(startup_deadline):
            profile_remaining()
            candidate = _load_catalog(spec, env)
            if candidate is not None and candidate.get("schema", 0) >= _GEOMETRY_SCHEMA:
                digest = graph.digest()
                if any(entry["graph_digest"] == digest and ("archive" in entry) == save_all_states
                       for entry in candidate["entries"]):
                    profile_remaining()
                    catalog = candidate
    except (ProfileBudgetExpired, OSError, ValueError):
        pass
    return catalog


def registry_output_refusal(save_all_states, catalog=None):
    from .profile_registry import _ARCHIVE_SCHEMA

    if save_all_states and (not catalog or catalog.get("schema") != _ARCHIVE_SCHEMA
                            or not any("archive" in entry for entry in catalog.get("entries", ()))):
        return {"status": "RECIPE_UNAVAILABLE", "reason": "STATE_ARCHIVE_NOT_IN_PROFILE_SCHEMA"}
    return None


def _profile_predictions(rows, clock="api_seconds"):
    """Conditional Bayesian bootstrap of the selected clock for the same plan.

    A complete recorded profile reused in several pairs is one observation.
    With no independent run ID, identical records cannot establish repeats.
    Keep allocation geometry, reserve policy, pressure and output fixed.
    Dirichlet(1,...,1) on observed records gives the sample mean and
    population variance divided by n+1 for the uncertain mean. One point
    does not identify run-to-run noise.
    """
    from math import fsum, hypot, sqrt
    from .profile_registry import _VRAM_BASELINE, _VRAM_BOUNDARIES, _canonical

    outcomes = {"api_seconds", "bfs_seconds", "peak_resident_rows_by_rank",
                "peak_vram_bytes_by_rank", _VRAM_BASELINE, *_VRAM_BOUNDARIES}
    groups = {}
    for entry, arm, profile in rows:
        plan = {k: v for k, v in profile.items() if k not in outcomes}
        plan["rank_geometry"] = [{k: v for k, v in rank.items() if k != "free_bytes_at_admission"}
                                 for rank in profile.get("rank_geometry", ())]
        key = _canonical([entry["graph_digest"], entry["hardware"], entry["runtime"],
                          entry.get("archive"), arm, plan])
        observations, members = groups.setdefault(key, ({}, []))
        # A legacy export can omit the outer clock of the same traversal.
        record = profile if clock == "api_seconds" else {k: v for k, v in profile.items() if k != "api_seconds"}
        observations[_canonical(record)] = profile[clock]
        members.append((entry["evidence_sha256"], arm))
    results = {}
    for observations, members in groups.values():
        values = list(observations.values())
        n = len(values)
        mean = fsum(x/n for x in values)
        spread = hypot(*((x-mean)/sqrt(n*(n+1)) for x in values)) if n > 1 else None
        model = "exchangeable_api_bootstrap" if clock == "api_seconds" else "exchangeable_bfs_bootstrap"
        prediction = dict(model=model, observations=n, expected_seconds=mean,
                          mean_sd_seconds=spread, observed_range_seconds=[min(values), max(values)])
        for member in members:
            results[member] = prediction
    return results


def _ordered_profiles(matches, preset, *, predictions=None):
    """Use one clock across the comparison. The physical memory contract
    still uses the historical native slowdown reference.
    """
    rows = [(entry, arm, profile) for entry in matches for arm, profile in entry["profiles"].items()]
    clock = ("api_seconds" if preset == "balanced" and rows and all("api_seconds" in p for _, _, p in rows)
             else "bfs_seconds")
    if preset == "balanced":
        estimates = _profile_predictions(rows, clock)
        if predictions is not None:
            predictions.update(estimates)
        return sorted(rows, key=lambda item: estimates[item[0]["evidence_sha256"], item[1]]["expected_seconds"]), clock
    return sorted(rows, key=lambda item: item[2][clock]), clock


def _pressure_matches(entry, namespace):
    acceptable = {None, "ambient"} if namespace == "ambient" else {namespace}
    recorded = entry["profiles"]["balanced"]["pressure_namespace"]
    return recorded in acceptable and all(arm["pressure_namespace"] == recorded
                                          for arm in entry["profiles"].values())


def _local_profile_groups(catalog, digest, devices, topology, inventory, drivers, incumbent, *,
                          required_count=None, runtime_for=None, namespace=None):
    """Map historical physical slots onto current ordinals. Admission still
    checks runtime, pressure, graph, network, shape and actual memory.
    """
    from .profile_registry import _NCCL_RUNTIME, _runtime_projection, hardware_key

    slots = topology.get("topology_devices", ()) if isinstance(topology, dict) else ()
    if len(slots) != len(devices) or len(set(slots)) != len(slots) or not isinstance(drivers, str):
        return []
    mapping = dict(zip(slots, devices))
    by_device = {row["device"]: row for row in inventory}
    grouped = {}
    for entry in catalog["entries"]:
        layout = entry.get("local_slots")
        if (not layout or layout == list(slots) or entry["graph_digest"] != digest
                or "archive" in entry or not set(layout) <= mapping.keys()
                or (required_count is not None and len(layout) != required_count)):
            continue
        group = tuple(mapping[i] for i in layout)
        if set(group) <= by_device.keys():
            grouped.setdefault(group, []).append(entry)

    choices = []
    for group, entries in grouped.items():
        rows = [by_device[i] for i in group]
        shape = dict(topology, topology_devices=entries[0]["local_slots"])
        key = hardware_key(rows, group, shape, driver_versions=drivers, require_rank_slots=True)
        entries = [e for e in entries if e["hardware"] == key]
        if not entries:
            continue
        # Mirror live admission before ordering checks. An incompatible
        # record must not consume another group's remaining startup time.
        if runtime_for is not None:
            verify = len(group) > 1 and any(_NCCL_RUNTIME in e["runtime"] for e in entries)
            identity = runtime_for(verify)
            if verify and not identity.get(_NCCL_RUNTIME):
                continue
            projection = _runtime_projection(identity)
            entries = [e for e in entries if e["runtime"] == projection]
        if namespace is not None:
            entries = [e for e in entries if _pressure_matches(e, namespace)]
        candidates = [(e, arm, profile) for e in entries for arm, profile in e["profiles"].items()]
        if not candidates or any("api_seconds" not in profile for _, _, profile in candidates):
            continue
        cost = min(value["expected_seconds"] for value in _profile_predictions(candidates).values())
        if cost < incumbent:
            choices.append((cost, group, shape, rows))
    return sorted(choices)


def _other_local_groups(catalog, digest, topology, visible, count, incumbent, namespace, *, runtime_for=None):
    """Order potential checks only. Never transfer a speed before hardware admission."""
    from .profile_registry import _NCCL_RUNTIME, _runtime_projection

    current = set(topology.get("topology_devices", ()))
    grouped = {}
    for entry in catalog["entries"]:
        layout = entry.get("local_slots")
        if (not layout or (count is not None and len(layout) != count) or set(layout) <= current
                or len(set(layout)) != len(layout) or not set(layout) <= visible.keys()
                or entry["graph_digest"] != digest or "archive" in entry
                or not _pressure_matches(entry, namespace)):
            continue
        if runtime_for is not None:
            verify = len(layout) > 1 and _NCCL_RUNTIME in entry["runtime"]
            identity = runtime_for(verify)
            if (verify and not identity.get(_NCCL_RUNTIME)) or _runtime_projection(identity) != entry["runtime"]:
                continue
        grouped.setdefault(tuple(layout), []).extend(
            (entry, arm, profile) for arm, profile in entry["profiles"].items() if "api_seconds" in profile)
    costs = {}
    for slots, records in grouped.items():
        # The hardware is not admitted yet. Use the most optimistic plan
        # mean, never the fastest individual observation. Keep unlike
        # machines, runtimes and geometries in separate bootstrap groups.
        predictions = _profile_predictions(records)
        cost = min((v["expected_seconds"] for v in predictions.values()), default=float("inf"))
        if cost < incumbent:
            costs[slots] = cost
    return [(price, tuple(visible[i] for i in slots), dict(topology, topology_devices=list(slots)), None)
            for slots, price in costs.items()]


def select_registry_recipe(spec, graph, preset, native, env, capabilities, deadline, *,
                           hardware, inventory, packet_address, catalog=None, save_all_states=False,
                           archive_volumes=None, free_placement=False, required_count=None,
                           visible_slots=None, group_inventory=None):
    from .native_distribution import runtime_identity
    from .profile_registry import (_GEOMETRY_SCHEMA, _NCCL_RUNTIME, _canonical, _guarded_profile_peak, _hash_full_history_graph,
                                   _hash_full_history_shape, _sha256, hardware_key, matching_profiles)

    status = {"status": "NO_COMPATIBLE_PROFILE"}
    if spec is None:
        return None, None
    try:
        with profile_budget(deadline):
            if catalog is None:
                catalog = (_explicit_catalog(spec, env) if spec["source"] is not None
                           else _load_catalog(spec, env))
            profile_remaining()
            if catalog is None:
                return None, None
            if "error" in catalog:
                return None, {"status": "REGISTRY_UNAVAILABLE", "reason": catalog["error"]}
            refusal = registry_output_refusal(save_all_states, catalog)
            if refusal is not None:
                return None, refusal
            if not catalog["entries"] or catalog["schema"] < _GEOMETRY_SCHEMA:
                return None, status
            supported = hardware()
            profile_remaining()
            if supported is None:
                return None, status
            rank_inventory, devices, topology, drivers = supported
            rank_metadata = topology.get("rank_metadata") if isinstance(topology, dict) else None
            local_layout = isinstance(topology, dict) and "local_topology" in topology
            multigpu = len(devices) > 1
            local_multigpu = local_layout and multigpu
            key = hardware_key(rank_inventory, devices, topology, driver_versions=drivers,
                               require_rank_slots=True)
            if key is None:
                return None, status
            graph_digest = graph.digest()

            namespace = env.get("MGBFS_PROFILE_PRESSURE_NAMESPACE", "ambient")
            identities = {}

            def runtime_for(verify):
                if verify not in identities:
                    identities[verify] = (runtime_identity(native, env, profile_nccl=True) if verify
                                          else runtime_identity(native, env))
                return identities[verify]

            def compare_groups(recipe, status, admission_cost=0.):
                # A missing or rejected full-group profile gives no timing
                # reference. Still allow a verified subset to compete with
                # other admitted subsets. Never infer a full-group speed.
                if (not free_placement or not local_layout or save_all_states or preset != "balanced"
                        or recipe is not None and status.get("historical_selection_clock") != "api_seconds"):
                    profile_remaining()
                    return recipe, status
                started = time.monotonic()
                # Cold estimate from the admission just made. Replace it
                # with comparable subgroup checks once available.
                checks = []
                original = status.get("historical_selection_seconds") if recipe is not None else None
                baseline_seconds = original if original is not None else float("inf")
                groups = _local_profile_groups(catalog, graph_digest, devices, topology,
                                               rank_inventory, drivers, baseline_seconds, required_count=required_count,
                                               runtime_for=runtime_for, namespace=namespace)
                if visible_slots and group_inventory is not None:
                    groups.extend(_other_local_groups(catalog, graph_digest, topology, visible_slots,
                                                      required_count, baseline_seconds, namespace, runtime_for=runtime_for))
                    groups.sort(key=lambda item: item[0])
                for lower, group, shape, rows in groups:
                    # Past admission time is sunk for both alternatives.
                    # Charge the next check before ordering it. The best
                    # matching mean is optimistic until live validation.
                    expected_cost = sum(checks)/len(checks) if checks else admission_cost
                    if lower + expected_cost >= baseline_seconds:
                        break
                    admission_started = time.monotonic()
                    if rows is None:
                        rows = group_inventory(group)
                        profile_remaining()
                        if not rows:
                            checks.append(time.monotonic() - admission_started)
                            continue
                    # Alternative placements require an actual slot witness, even
                    # for a single device. Exclude slotless legacy profiles.
                    placed = dict(catalog, entries=[entry for entry in catalog["entries"]
                                                   if entry.get("local_slots") == shape["topology_devices"]])
                    candidate, decision = select_registry_recipe(
                        spec, graph, preset, native, env, capabilities, deadline,
                        hardware=lambda: (rows, group, shape, drivers), inventory=lambda: rows,
                        packet_address=packet_address, catalog=placed)
                    checks.append(time.monotonic() - admission_started)
                    if candidate is None or decision.get("historical_selection_clock") != "api_seconds":
                        continue
                    elapsed = time.monotonic() - started
                    if decision["historical_selection_seconds"] < baseline_seconds:
                        decision.update(selected_local_devices=list(group), placement_seconds=elapsed,
                                        admission_seconds=checks[-1],
                                        original_group_api_seconds=original)
                        recipe, status = candidate, decision
                        baseline_seconds = decision["historical_selection_seconds"]
                if groups:
                    status.update(placement_seconds=time.monotonic() - started, subgroup_check_seconds=checks,
                                  placement_reference=("ADMITTED_FULL_GROUP" if original is not None
                                                       else "NO_ADMITTED_FULL_GROUP_PROFILE"))
                profile_remaining()
                return recipe, status

            verify_nccl = local_multigpu and any(
                entry["graph_digest"] == graph_digest and ("archive" in entry) == save_all_states
                and entry["hardware"] == key and _NCCL_RUNTIME in entry["runtime"]
                for entry in catalog["entries"]
            )
            identity = runtime_for(verify_nccl)
            profile_remaining()
            if verify_nccl and not identity.get(_NCCL_RUNTIME):
                return compare_groups(None, status)
            matches = matching_profiles(catalog, graph_digest, key, identity, save_all_states=save_all_states)
            historical_network = None
            if matches and local_layout:
                historical_network = [topology["network"]] * len(devices)
            elif matches and rank_metadata and all("topology_device" in rank for rank in rank_metadata):
                historical_network = [rank["network"] for rank in rank_metadata]
            elif matches and rank_metadata is None and nccl_profile_network(env):
                return None, status
            if not matches and not save_all_states and not multigpu and local_layout and not topology["network"]:
                matches = matching_profiles(catalog, graph_digest, hardware_key(
                    rank_inventory, devices, topology["local_topology"], driver_versions=drivers), identity)
            if not matches and not save_all_states and not multigpu and rank_metadata is not None:
                # A singleton's legacy key has no peer topology to misidentify.
                legacy_key = hardware_key(rank_inventory, devices, topology, driver_versions=drivers,
                                          legacy_cluster=True)
                matches = matching_profiles(catalog, graph_digest, legacy_key, identity)
            matches = [entry for entry in matches if _pressure_matches(entry, namespace)]
            if not matches:
                return compare_groups(None, status)
            predictions = {}
            candidates, selection_clock = _ordered_profiles(matches, preset, predictions=predictions)
            if preset == "maxmemory" and not any(
                entry["capacity_verification"] == "LOWER_PHYSICAL_PEAK" for entry in matches
            ):
                return None, status

            certified_full_history = None

            def admit(item):
                nonlocal status, certified_full_history
                entry, arm, profile = item
                profile_remaining()
                if save_all_states:
                    from .cluster import _archive_replay_fits

                    contract = entry["archive"]
                    volumes = archive_volumes() if callable(archive_volumes) else archive_volumes
                    if (capabilities.get("graph_save_all_states_v1") is not True
                            or contract["state_width"] != graph.state_elements
                            or (len(devices) > 1 and profile["memory_backend"] == "segmented24"
                                and profile["owner_cuts"] is None)):
                        status = {"status": "RECIPE_UNAVAILABLE", "reason": "ARCHIVE_GEOMETRY_UNSUPPORTED"}
                        return None
                    if (not volumes or not _archive_replay_fits(contract["rank_bytes"][arm], volumes)
                            or (any(volume["limit"] is not None for volume in volumes)
                                and capabilities.get("graph_state_archive_rank_budget_v1") is not True)):
                        status = {"status": "RECIPE_UNAVAILABLE", "reason": "ARCHIVE_DISK_ADMISSION"}
                        return None
                recipe_preset = "maxmemory" if arm == "max_capacity" else "balanced"
                full_history = False
                if _hash_full_history_shape(profile):
                    if certified_full_history is None:
                        certified_full_history = _hash_full_history_graph(graph)
                    full_history = certified_full_history
                    if save_all_states and full_history:
                        status = {"status": "RECIPE_UNAVAILABLE", "reason": "ARCHIVE_RETENTION_UNSUPPORTED"}
                        return None
                candidate = _compatible_recipe(profile, env, capabilities, packet_address,
                                               graph=graph, full_history=full_history)
                if candidate is None:
                    status = {"status": "RECIPE_UNAVAILABLE"}
                    return None
                memory, settings = candidate
                live_inventory = inventory()
                planning, refusal = _live_admission_environment(
                    recipe_preset, env, capabilities, live_inventory, memory, settings, profile,
                )
                if refusal is not None:
                    status = {"status": refusal}
                    return None
                profile_remaining()
                admission, refusal = _live_admit(
                    graph, native, planning, live_inventory, profile,
                    freeze_owner_cuts=rank_metadata is None, full_history=full_history, archive=save_all_states,
                )
                profile_remaining()
                if refusal is not None:
                    status = {"status": refusal}
                    return None
                return RegistryRecipe(memory, settings, profile, recipe_preset, admission, archive=save_all_states)

            # A live refusal applies to one geometry. The finite catalog and
            # the request deadline bound this search, not a count of refusals.
            # This is also the recipe a balanced request would launch for the
            # same matching context. Rejected arms cannot supply the reference time.
            for index, item in enumerate(candidates):
                admission_start = time.monotonic()
                recipe = admit(item)
                admission_cost = time.monotonic() - admission_start
                if recipe is not None:
                    break
            else:
                return compare_groups(None, status, admission_cost)

            fastest = recipe.evidence["bfs_seconds"]
            if preset == "maxmemory":
                baseline = item
                baseline_peaks = recipe.evidence["peak_vram_bytes_by_rank"]
                baseline_pressure = recipe.evidence["pressure_namespace"]
                if not baseline_peaks or baseline_pressure is None:
                    return None, {"status": "NO_COMPATIBLE_PROFILE"}
                peak = max(baseline_peaks)
                # A coordinator's NCCL identity does not identify the libraries
                # loaded on remote ranks. Legacy recipes can still be admitted
                # within a pair, without inferring cross-pair comparability.
                if multigpu and not (local_multigpu and identity.get(_NCCL_RUNTIME)):
                    historical_network = None
                memory_candidates = []
                for candidate in candidates[index:]:
                    profile_remaining()
                    source, arm, profile = candidate
                    if (arm != "max_capacity" or source["capacity_verification"] != "LOWER_PHYSICAL_PEAK"
                            or profile["pressure_namespace"] != baseline_pressure):
                        continue
                    guard = _guarded_profile_peak(baseline[2], profile)
                    comparable = guard is not None and historical_network is not None
                    if (source["evidence_sha256"] != baseline[0]["evidence_sha256"]
                            and not comparable):
                        continue
                    charged = guard[0] if guard is not None else max(profile["peak_vram_bytes_by_rank"])
                    if candidate is baseline or charged < peak:
                        memory_candidates.append((charged, profile["bfs_seconds"], candidate, guard))
                memory_candidates.sort(key=lambda row: row[:2])
                status = {"status": "NO_COMPATIBLE_PROFILE"}
                baseline_recipe = recipe
                for _, _, item, guard in memory_candidates:
                    if item is baseline:
                        recipe = baseline_recipe
                        break
                    recipe = admit(item)
                    if recipe is not None:
                        break
                else:
                    return None, status

            entry = item[0]
            status = {
                "status": "LIVE_ADMITTED_REGISTRY_PROFILE",
                "evidence_sha256": entry["evidence_sha256"],
                "requested_preset": preset,
                "recipe_preset": recipe.preset,
                "historical_verification": entry["capacity_verification"],
                "historical_selection_clock": selection_clock,
                "historical_selection_seconds": recipe.evidence[selection_clock],
                "historical_ratio": entry["profiles"]["max_capacity"]["bfs_seconds"] / fastest,
                "scope": "FULL_BFS_HISTORICAL_PROFILE",
            }
            if save_all_states:
                status.update(result_contract="STATE_ARCHIVE", archive_rank_bytes=entry["archive"]["rank_bytes"][item[1]],
                              archive_layers_sha256=_sha256(_canonical(entry["archive"]["layer_sizes"])))
            if recipe.settings.get("MGBFS_SEGMENT_FULL_HISTORY") == "1":
                status["hash_history_retention"] = "full"
            if preset == "maxmemory":
                selected_peak = max(recipe.evidence["peak_vram_bytes_by_rank"])
                status["capacity_comparison"] = {
                    "baseline_evidence_sha256": baseline[0]["evidence_sha256"],
                    "baseline_arm": baseline[1],
                    "baseline_memory_backend": baseline_recipe.evidence["memory_backend"],
                    "baseline_bfs_seconds": fastest,
                    "selected_memory_backend": recipe.evidence["memory_backend"],
                    "selected_bfs_seconds": recipe.evidence["bfs_seconds"],
                    "pressure_namespace": baseline_pressure,
                    "baseline_peak_vram_bytes": peak,
                    "selected_peak_vram_bytes": selected_peak,
                    "guarded_selected_peak_vram_bytes": guard[0] if guard is not None else None,
                    "baseline_drift_bytes_by_rank": guard[1] if guard is not None else None,
                    "slowdown_limit": None,
                }
                status["historical_network_by_rank"] = historical_network
            if predictions:
                prediction = predictions[entry["evidence_sha256"], item[1]]
                status.update(timing_prediction=prediction, historical_selection_seconds=prediction["expected_seconds"])
            return compare_groups(recipe, status, admission_cost)
    except ProfileBudgetExpired:
        return None, {"status": "REGISTRY_STARTUP_DEADLINE"}
    except (OSError, ValueError, TypeError) as error:
        return None, {"status": "REGISTRY_UNAVAILABLE", "reason": type(error).__name__}
