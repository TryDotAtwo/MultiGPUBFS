"""SHA-pinned profile catalogs and independently verified export evidence."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError
from urllib.parse import quote, unquote, urlsplit
from urllib.request import urlopen

from .artifact_paths import artifact_path
from .graph_definition import GraphDefinition
from .memory_admission import HASH_DEDUP_REDUCED
from .preset_policy import guarded_candidate_peak
from .workload_geometry import (CyclicTranslationLayers, IndependentPermutationLayers, XorRelationLayers,
                                _INDEPENDENT_MAX_WIDTH, _INDEPENDENT_SCAN_WORK, coxeter_frontier_bound)

SCHEMA = 3
_ARCHIVE_SCHEMA = 4
_GEOMETRY_SCHEMA = 2
_RANK_SLOTS_VERSION = 1
MAX_BYTES = 4 << 20
_ACTIVATION_FILE = "active.json"
_BACKENDS = {
    "EXPERIMENTAL_SEGMENTED24": "segmented24",
    "EXPERIMENTAL_PERMUTATION_BITMAP": "permutation_bitmap",
}
_PRESETS = ("balanced", "max_capacity")
_RUNTIME = ("native_sha256", "cuda_library_sha256")
_NCCL_RUNTIME = "nccl_library_sha256"
_PYTHON_RUNTIME = "python_runtime_sha256"
_VRAM_BASELINE = "baseline_vram_bytes_by_rank"
_VRAM_BOUNDARIES = ("before_free_bytes_by_rank", "after_free_bytes_by_rank")
_INVENTORY = ("device", "compute_major", "compute_minor", "sm_count", "total_bytes")
_VERIFICATION = "INDEPENDENT_LAYER_COUNTS_AND_EXACT_TERMINAL_SETS"
_COMMON = ("strategy", "owner_lanes", "queue_capacity", "banks", "exact_exchange",
           "resident_codec", "segment_rows", "bitmap_owner_page", "compact_positions",
           "hash_lookup_series_limit", "batch_owner_tile", "batch_hash_merge_rows",
           "batch_hash_prefix_probe", "packet_wire")
_PLAN = ("shards", "batch", "history_layers", "state_bytes", "compact_transport",
         "compact_route_lookahead", "compact_packet_slots", "compact_receive_slots")
_PLAN_DEFAULTS = {"history_layers": 1, "compact_transport": False,
                  "compact_route_lookahead": False, "compact_packet_slots": 1,
                  "compact_receive_slots": 1}
_WIRE = ("protocol", "wire_record_bytes_per_row", "wire_state_bytes_per_row",
         "pack4_direct_owner", "byte_direct_owner", "route_receive_progress",
         "pinned_route_metadata")
_DENSE_WORKSPACE = "prefix active_tiles_by_rank workspace_bytes_by_rank"
_MIXED_INTERVAL_LAYOUT = "mixed-rank-interval"
_UNREPLAYABLE_WORKER_SELECTIONS = frozenset({
    "hash_index_mapped", "hash_index_hybrid", "hash_generation_adaptive", "hash_generator_reduced",
    "hash_generator_reduced_exact", "hash_generator_reduced_compact",
    HASH_DEDUP_REDUCED,
    "ranked_dense_adaptive", "ranked_dense_xor_pull", "ranked_dense_mixed_pull", "ranked_dense_product_prefilter",
    "ranked_dense_adjacent_prefilter", "ranked_dense_generation_adaptive", "ranked_dense_local_rank",
    "ranked_dense_direct_owner_adaptive", "ranked_dense_direct_owner_control",
    "ranked_dense_product_interval_generation",
})
_MAPPED_HASH_COUNTERS = (
    "hash_snapshot_mapped_peak_bytes", "hash_snapshot_mapped_host_installations",
    "hash_snapshot_device_to_host_migrations", "hash_snapshot_device_to_host_bytes",
    "hash_snapshot_mapped_host_bytes",
)


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _int(value, low=1, high=(1 << 64) - 1):
    return type(value) is int and low <= value <= high


def _seconds(value):
    return type(value) in (int, float) and 0 < value < float("inf")


def _mapping(value, fields):
    return isinstance(value, dict) and set(value) == set(fields.split())


def _canonical(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _path(value):
    path = Path(value)
    if os.name != "nt":
        return path
    # The digest filename can push an ordinary evidence/cache path over MAX_PATH.
    value = os.path.abspath(path)
    if value.startswith("\\\\?\\"):
        return Path(value)
    return Path("\\\\?\\UNC\\" + value[2:] if value.startswith("\\\\") else "\\\\?\\" + value)


def _read(path):
    with _path(path).open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("PROFILE_REGISTRY_OBJECT_TOO_LARGE")
    return data


def _rank_drivers(versions, nranks):
    if isinstance(versions, str):
        versions = [versions] * nranks
    if (not isinstance(versions, (list, tuple)) or len(versions) != nranks
            or any(not isinstance(v, str) or re.fullmatch(r"\d+(?:\.\d+){1,3}", v) is None
                   for v in versions)):
        return None
    return list(versions)


def _topology_text(value):
    if not isinstance(value, str):
        return ""
    plain = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", value)
    return "\n".join(" ".join(line.split()) for line in plain.splitlines() if line.strip())


# CUDA device ordinals and multiprocessor counts come through signed
# C int fields. Physical slots additionally require a topology witness.
_CUDA_INT_MAX = (1 << 31) - 1


def local_profile_topology(topology, slots, network):
    text = _topology_text(topology)
    labels = set(text.split("\n", 1)[0].split())
    if (not labels or not isinstance(slots, list) or not slots
            or any(not _int(slot, 0, _CUDA_INT_MAX) or f"GPU{slot}" not in labels for slot in slots)
            or len(set(slots)) != len(slots) or not isinstance(network, dict)
            or any(not isinstance(key, str) or not key.startswith("NCCL_") or not _digest(value)
                   for key, value in network.items())):
        return None
    return {"local_topology": text, "topology_devices": slots, "network": network}


def _cluster_topology(topology, devices, *, require_rank_slots=False):
    metadata = topology["rank_metadata"]
    if set(topology) != {"rank_metadata"} or not isinstance(metadata, list) or len(metadata) != len(devices):
        return None
    hosts, nodes, placements, network, drivers = {}, [], [], [], []
    resolved_devices = {}
    for rank, device in zip(metadata, devices):
        if not isinstance(rank, dict) or set(rank) - {"host", "topology", "network", "driver", "topology_device"}:
            return None
        if require_rank_slots and "topology_device" not in rank:
            return None
        host, text, settings = rank.get("host"), _topology_text(rank.get("topology")), rank.get("network")
        slot = rank.get("topology_device", device)
        if (not isinstance(host, str) or not host.strip() or not text
                or not _int(slot, 0, _CUDA_INT_MAX) or f"GPU{slot}" not in text.splitlines()[0].split()
                or not isinstance(settings, dict)
                or any(not isinstance(key, str) or not isinstance(value, str) for key, value in settings.items())):
            return None
        if require_rank_slots and any(not key.startswith("NCCL_") or not _digest(value)
                                      for key, value in settings.items()):
            return None
        if host not in hosts:
            hosts[host] = len(nodes)
            nodes.append(text)
        node = hosts[host]
        if nodes[node] != text or [node, slot] in placements:
            return None
        explicit = "topology_device" in rank
        previous = resolved_devices.get((node, device))
        if previous is not None and not (previous and explicit):
            return None
        resolved_devices[node, device] = explicit
        placements.append([node, slot])
        network.append(settings)
        drivers.append(rank.get("driver"))
    if _rank_drivers(drivers, len(devices)) is None:
        return None
    return nodes, placements, network, drivers


def hardware_key(inventory, devices, topology, *, driver_versions=None, legacy_cluster=False, require_rank_slots=False):
    """Fingerprint ordered ranks, the whole selected topology and driver versions."""
    if (not isinstance(devices, (list, tuple)) or not 1 <= len(devices) <= 128
            or any(not _int(device, 0, _CUDA_INT_MAX) for device in devices)
            or not isinstance(inventory, (list, tuple))):
        return None
    require_rank_slots = require_rank_slots and len(devices) > 1
    if isinstance(topology, dict) and "rank_metadata" in topology:
        projected = _cluster_topology(topology, devices, require_rank_slots=require_rank_slots)
        if (projected is None or len(inventory) != len(devices)
                or any(not isinstance(row, dict) or row.get("device") != device
                       for row, device in zip(inventory, devices))):
            return None
        nodes, placements, network, drivers = projected
        if legacy_cluster:
            if (require_rank_slots or len(nodes) != 1 or any(network)
                    or [slot for _, slot in placements] != list(devices)):
                return None
            topology_bytes = nodes[0].encode("utf-8")
        else:
            layout = {"nodes": nodes, "ranks": placements, "network": network}
            if require_rank_slots:
                # Legacy keys used the CUDA ordinal when the physical slot was absent.
                layout["rank_slots_version"] = _RANK_SLOTS_VERSION
                layout["scope"] = "same-host" if len(nodes) == 1 else "multi-node"
            topology_bytes = _canonical(layout)
        if driver_versions is not None and _rank_drivers(driver_versions, len(devices)) != drivers:
            return None
        driver_versions = drivers
        selected = inventory
    else:
        if len(set(devices)) != len(devices):
            return None
        if isinstance(topology, dict) and "local_topology" in topology:
            if set(topology) != {"local_topology", "topology_devices", "network"}:
                return None
            layout = local_profile_topology(topology["local_topology"], topology["topology_devices"], topology["network"])
            if layout is None or len(layout["topology_devices"]) != len(devices):
                return None
            topology_bytes = _canonical(layout)
        elif require_rank_slots:
            return None
        elif isinstance(topology, str):
            topology_bytes = _topology_text(topology).encode("utf-8")
        elif isinstance(topology, dict) and topology and driver_versions is not None:
            topology_bytes = _canonical(topology)
        else:
            return None
        if not topology_bytes:
            return None
        by_device = {row.get("device"): row for row in inventory if isinstance(row, dict)}
        selected = [by_device.get(device, {}) for device in devices]
    ranks = []
    for item in selected:
        major, minor = item.get("compute_major"), item.get("compute_minor")
        sm_count, total = item.get("sm_count"), item.get("total_bytes")
        if not (_int(major, 1, 99) and _int(minor, 0, 9) and _int(sm_count, 1, _CUDA_INT_MAX) and _int(total)):
            return None
        ranks.append({"sm": 10 * major + minor, "sm_count": sm_count, "vram_bytes": total})
    result = {"ranks": ranks, "topology_sha256": _sha256(topology_bytes)}
    if driver_versions is not None:
        drivers = _rank_drivers(driver_versions, len(ranks))
        if drivers is None:
            return None
        result["driver_versions"] = drivers
    return result


def _rank_values(values, nranks, *, low=0):
    return isinstance(values, list) and len(values) == nranks and all(_int(x, low) for x in values)


def _hash_full_history_shape(profile):
    return (profile["memory_backend"] == "segmented24" and profile["strategy"] == "batch"
            and profile["history_layers"] == profile["banks"] == 1)


def _hash_full_history_graph(graph):
    return (graph.state_elements * graph.generator_count <= 262_144
            and graph.action["kind"] == "permutation" and graph.inverse_closed())


def _valid_dense_interval(profile, nranks):
    dense = profile.get("dense_interval")
    wire = profile.get("packet_wire")
    if (not _mapping(dense, _DENSE_WORKSPACE + " suffix adjacent_rank")
            or not _valid_dense_workspace(profile, dense, nranks)
            or not _int(dense["suffix"], 0, 16) or type(dense["adjacent_rank"]) is not bool):
        return False
    if dense["adjacent_rank"]:
        return (dense["suffix"] == 0 and wire.get("wire_record_bytes_per_row") in (4, 8)
                and wire.get("pack4_direct_owner") is False)
    return wire.get("wire_record_bytes_per_row") == 16


def _valid_dense_workspace(profile, dense, nranks):
    wire = profile.get("packet_wire")
    return (nranks >= 2 and profile["memory_backend"] == "permutation_bitmap"
            and profile["strategy"] == "atomic" and profile["bitmap_owner_page"] == 0
            and profile["compact_transport"] is True and isinstance(wire, dict)
            and dense["prefix"] in ("flat", "grouped")
            and _rank_values(dense["active_tiles_by_rank"], nranks)
            and _rank_values(dense["workspace_bytes_by_rank"], nranks, low=1)
            and wire.get("wire_state_bytes_per_row") == 0 and wire.get("byte_direct_owner") is False)


def _valid_dense_product(profile, nranks):
    dense = profile.get("dense_product")
    wire = profile.get("packet_wire")
    fields = _DENSE_WORKSPACE + " domain generators logical_owners"
    if isinstance(dense, dict) and dense.get("owner_layout") == _MIXED_INTERVAL_LAYOUT:
        fields += " owner_layout"
    if (not _mapping(dense, fields)
            or not _valid_dense_workspace(profile, dense, nranks)
            or profile["state_bytes"] not in (1, 8)
            or not _int(dense["domain"], nranks) or not _int(dense["generators"], 1, 8191)
            or not _rank_values(dense["logical_owners"], nranks)
            or sorted(dense["logical_owners"]) != list(range(nranks))):
        return False
    id_bytes = 4 if (dense["domain"] - 1) // nranks < 1 << 32 else 8
    return wire.get("wire_record_bytes_per_row") == id_bytes and wire.get("pack4_direct_owner") is False


def _dense_product_graph(graph, dense, state_bytes):
    from .memory_admission import permutation_state_bytes
    from .owner_layout_evidence import _balanced_interval_owner
    from .permutation_coordinates import PermutationCoordinates

    # A short byte-state recipe can also use Pack4. Keep the existing
    # replay restriction there. Nonbyte states use unpacked signed rows.
    if (not 2 <= graph.state_elements <= 64 or graph.action["kind"] != "permutation"
            or graph.generator_count != dense["generators"]
            or state_bytes != permutation_state_bytes(graph)
            or state_bytes == 1 and graph.state_elements < 17):
        return False
    coordinates = PermutationCoordinates.compile(graph)
    if (coordinates.domain != dense["domain"] or coordinates.rank_transition_words() is None
            or all(len(c.positions) == 1 or len(c.positions) == 2 and c.radix == 2
                   for c in coordinates.components)):
        return False
    owners = list(range(len(dense["logical_owners"])))
    rank = coordinates.encode(graph.start)
    if dense.get("owner_layout") == _MIXED_INTERVAL_LAYOUT:
        root = _balanced_interval_owner(rank, coordinates.domain, len(owners))
    else:
        root = rank % len(owners)
    owners[0], owners[root] = owners[root], owners[0]
    return owners == dense["logical_owners"]


def _dense_interval_kind(graph, dense):
    from .memory_admission import bitmap_owner_interval_kind

    kind = bitmap_owner_interval_kind(graph)
    if kind is None or dense["suffix"] > graph.state_elements:
        return None
    if dense["adjacent_rank"] and (kind != "ordinal" or graph.generator_count != graph.state_elements - 1
                                  or coxeter_frontier_bound(graph) is None):
        return None
    return kind


def _validate_profile(value, nranks, schema):
    fields = "memory_backend strategy shards owner_lanes queue_capacity exact_exchange banks bfs_seconds peak_resident_rows_by_rank"
    if schema >= _GEOMETRY_SCHEMA:
        fields += (" " + " ".join(sorted(set(_COMMON + _PLAN) - set(fields.split()))) +
                   " rank_geometry owner_cuts peak_vram_bytes_by_rank pressure_namespace")
        if isinstance(value, dict) and _VRAM_BASELINE in value:
            fields += " " + _VRAM_BASELINE
            if any(key in value for key in _VRAM_BOUNDARIES):
                fields += " " + " ".join(_VRAM_BOUNDARIES)
    dense = None
    if schema >= SCHEMA and isinstance(value, dict) and value.get("resident_codec") == "dense-ranked-v1":
        dense = "dense_product" if "dense_product" in value else "dense_interval"
        fields += " " + dense
    if isinstance(value, dict) and "api_seconds" in value:
        if not _seconds(value["api_seconds"]) or not _seconds(value.get("bfs_seconds")) or value["api_seconds"] < value["bfs_seconds"]:
            raise ValueError("PROFILE_REGISTRY_API_TIME")
        fields += " api_seconds"
    if not _mapping(value, fields):
        raise ValueError("PROFILE_REGISTRY_GEOMETRY")
    backend = value["memory_backend"]
    if (backend not in _BACKENDS.values() or value["strategy"] not in ("atomic", "warp", "batch")
            or not _int(value["shards"], 1, 4096)
            or not _int(value["owner_lanes"], 1, min(64, value["shards"]))
            or not _int(value["queue_capacity"], 1, (1 << 32) - 1)
            or type(value["exact_exchange"]) is not bool or type(value["banks"]) is not int
            or value["banks"] not in ((2, 3) if backend == "permutation_bitmap" else (1, 3))
            or not _seconds(value["bfs_seconds"])
            or not _rank_values(value["peak_resident_rows_by_rank"], nranks)):
        raise ValueError("PROFILE_REGISTRY_GEOMETRY")
    if schema == 1:
        return
    codec, wire = value["resident_codec"], value["packet_wire"]
    tx, rx = value["compact_packet_slots"], value["compact_receive_slots"]
    bitmap_page = value["bitmap_owner_page"]
    if (not _int(value["batch"], 1, (1 << 32) - 1)
            or not _int(value["state_bytes"], 1, (1 << 32) - 1)
            or not _int(value["history_layers"], 1, 3)
            or not _int(value["segment_rows"], 1, 1 << 32)
            or codec not in ("unpacked-soa", "pack4-v1", "alphabet8-v1", "dense-ranked-v1")
            or (codec == "dense-ranked-v1" and (dense is None
                or not (_valid_dense_product(value, nranks) if dense == "dense_product"
                        else _valid_dense_interval(value, nranks))))
            or (codec == "pack4-v1" and (backend != "permutation_bitmap" or value["strategy"] != "atomic"))
            or (codec == "alphabet8-v1" and backend != "segmented24")
            or any(type(value[key]) is not bool for key in ("compact_transport", "compact_route_lookahead",
                                                           "compact_positions", "batch_hash_prefix_probe"))
            or not _int(tx, 1, 3) or tx not in (1, 3) or not _int(rx, 1, tx) or rx not in (1, 3)
            or (not value["compact_transport"] and (tx != 1 or rx != 1 or value["compact_route_lookahead"]))
            or (bitmap_page is not None and (not _int(bitmap_page, 0, 1 << 20)
                or bitmap_page & (bitmap_page - 1)))
            or any(value[key] is not None and not _int(value[key])
                   for key in ("hash_lookup_series_limit", "batch_owner_tile", "batch_hash_merge_rows"))
            or (value["compact_transport"] != (wire is not None))
            or (wire is not None and (nranks == 1 or not _mapping(wire, " ".join(_WIRE))
                or wire["protocol"] != ("nccl_compact_credit_v2" if rx == 3 else "nccl_compact_credit_v1")
                or not _int(wire["wire_record_bytes_per_row"], high=32)
                or not _int(wire["wire_state_bytes_per_row"], 0, (1 << 32) - 1)
                or any(type(wire[key]) is not bool for key in _WIRE[3:])))):
        raise ValueError("PROFILE_REGISTRY_GEOMETRY")
    ranks, cuts, peaks = value["rank_geometry"], value["owner_cuts"], value["peak_vram_bytes_by_rank"]
    pressure = value["pressure_namespace"]
    if (pressure is not None and (not isinstance(pressure, str) or len(pressure) > 128 or not pressure.strip())
            or not isinstance(ranks, list) or len(ranks) != nranks
            or any(not _mapping(rank, "capacity admitted_batch rows_per_bank capacity_limit_per_rank reserve_bytes free_bytes_at_admission additional_reserve_bytes")
                   or not all(_int(rank[k]) for k in ("capacity", "admitted_batch", "rows_per_bank"))
                   or rank["admitted_batch"] > value["batch"]
                   or (rank["capacity_limit_per_rank"] is not None and not _int(rank["capacity_limit_per_rank"]))
                   or any(rank[key] is not None and not _int(rank[key], 0)
                          for key in ("reserve_bytes", "free_bytes_at_admission", "additional_reserve_bytes"))
                   for rank in ranks)
            or (cuts is not None and (not isinstance(cuts, list) or len(cuts) != nranks + 1
                or any(not _int(x, 0, 1 << 32) for x in cuts)
                or cuts[0] != 0 or cuts[-1] != 1 << 32
                or any(a >= b for a, b in zip(cuts, cuts[1:]))))
            or (peaks is not None and not _rank_values(peaks, nranks, low=1))):
        raise ValueError("PROFILE_REGISTRY_RANK_GEOMETRY")
    if _VRAM_BASELINE in value and (
            not peaks or not _rank_values(value[_VRAM_BASELINE], nranks)
            or any(idle >= peak for idle, peak in zip(value[_VRAM_BASELINE], peaks))
            or any(key in value and not _rank_values(value[key], nranks) for key in _VRAM_BOUNDARIES)):
        raise ValueError("PROFILE_REGISTRY_VRAM_BASELINE")


def _guarded_profile_peak(reference, candidate):
    """Rebuild drift for these two arms, including arms from different pairs."""
    if (_VRAM_BASELINE not in reference or _VRAM_BASELINE not in candidate
            or any((key in reference) != (key in candidate) for key in _VRAM_BOUNDARIES)):
        return None
    snapshots = [arm[key] for arm in (reference, candidate) for key in _VRAM_BOUNDARIES if key in arm]
    return guarded_candidate_peak(candidate["peak_vram_bytes_by_rank"], candidate[_VRAM_BASELINE],
                                  reference[_VRAM_BASELINE], free_snapshots=snapshots)


def _comparable_capacity_peaks(profiles):
    pressure = profiles["balanced"]["pressure_namespace"]
    if pressure is None or pressure != profiles["max_capacity"]["pressure_namespace"]:
        return None, None
    balanced, capacity = (profiles[preset]["peak_vram_bytes_by_rank"] for preset in _PRESETS)
    # Old catalogs must remain independently auditable against their original
    # raw-peak contract. Replay and new exports apply the stricter policy.
    if any(_VRAM_BASELINE in arm for arm in profiles.values()):
        guarded = _guarded_profile_peak(profiles["balanced"], profiles["max_capacity"])
        return (max(balanced), guarded[0]) if guarded is not None else (None, None)
    return (max(balanced), max(capacity)) if balanced and capacity else (None, None)


def _capacity_verification(profiles):
    balanced, capacity = _comparable_capacity_peaks(profiles)
    return "LOWER_PHYSICAL_PEAK" if balanced is not None and capacity < balanced else "UNVERIFIED"


def _runtime_projection(runtime, *, archive=False):
    if not isinstance(runtime, dict):
        return None
    keys = (*_RUNTIME, _NCCL_RUNTIME) if _NCCL_RUNTIME in runtime else _RUNTIME
    if archive:
        keys += (_PYTHON_RUNTIME,)
    return {key: runtime.get(key) for key in keys}


def _validate_archive_contract(contract, nranks):
    from .host_memory import archive_finalization_reserve

    if (not _mapping(contract, "result_contract state_encoding state_width layer_sizes rank_bytes")
            or contract["result_contract"] != "STATE_ARCHIVE"
            or contract["state_encoding"] != "signed_int64_le_vectors"
            or not _int(contract["state_width"], 1, (1 << 32) - 1)
            or not _mapping(contract["rank_bytes"], " ".join(_PRESETS))):
        raise ValueError("PROFILE_REGISTRY_ARCHIVE")
    sizes, width = contract["layer_sizes"], contract["state_width"]
    if (not isinstance(sizes, list) or not sizes or sizes[0] != 1
            or not all(_int(x) for x in sizes)):
        raise ValueError("PROFILE_REGISTRY_ARCHIVE")
    minimum = sum(sizes) * width * 8 + nranks * archive_finalization_reserve(width)
    for required in contract["rank_bytes"].values():
        if (not _rank_values(required, nranks, low=archive_finalization_reserve(width) + len(sizes))
                or not minimum < sum(required) <= minimum + nranks * len(sizes) * 1024):
            raise ValueError("PROFILE_REGISTRY_ARCHIVE")


def validate_registry(value):
    if (not _mapping(value, "schema entries") or type(value["schema"]) is not int
            or value["schema"] not in (1, _GEOMETRY_SCHEMA, SCHEMA, _ARCHIVE_SCHEMA)):
        raise ValueError("PROFILE_REGISTRY_SCHEMA")
    schema = value["schema"]
    if not isinstance(value["entries"], list) or len(value["entries"]) > 2048:
        raise ValueError("PROFILE_REGISTRY_ENTRIES")
    fields = "graph_digest hardware runtime profiles evidence_sha256 verification"
    if schema >= _GEOMETRY_SCHEMA:
        fields += " capacity_verification"
    seen = set()
    for entry in value["entries"]:
        archive = schema == _ARCHIVE_SCHEMA and isinstance(entry, dict) and "archive" in entry
        slots = isinstance(entry, dict) and "local_slots" in entry
        if not _mapping(entry, fields + (" archive" if archive else "") + (" local_slots" if slots else "")):
            raise ValueError("PROFILE_REGISTRY_ENTRY")
        if (not _digest(entry["graph_digest"]) or not _digest(entry["evidence_sha256"])
                or entry["evidence_sha256"] in seen or entry["verification"] != _VERIFICATION):
            raise ValueError("PROFILE_REGISTRY_IDENTITY")
        seen.add(entry["evidence_sha256"])
        hardware = entry["hardware"]
        if slots and (not isinstance(entry["local_slots"], list) or not isinstance(hardware, dict)
                      or not isinstance(hardware.get("ranks"), list)
                      or len(entry["local_slots"]) != len(hardware["ranks"])
                      or any(not _int(i, 0, _CUDA_INT_MAX) for i in entry["local_slots"])
                      or len(set(entry["local_slots"])) != len(entry["local_slots"])):
            raise ValueError("PROFILE_REGISTRY_LOCAL_SLOTS")
        hardware_fields = "ranks topology_sha256" + (" driver_versions" if schema >= _GEOMETRY_SCHEMA else "")
        if (not _mapping(hardware, hardware_fields) or not _digest(hardware["topology_sha256"])
                or not isinstance(hardware["ranks"], list) or not 1 <= len(hardware["ranks"]) <= 128
                or (schema >= _GEOMETRY_SCHEMA and (not isinstance(hardware["driver_versions"], list)
                    or _rank_drivers(hardware["driver_versions"], len(hardware["ranks"])) is None))):
            raise ValueError("PROFILE_REGISTRY_HARDWARE")
        for rank in hardware["ranks"]:
            if (not _mapping(rank, "sm sm_count vram_bytes") or not _int(rank["sm"], 10, 999)
                    or not _int(rank["sm_count"], 1, _CUDA_INT_MAX) or not _int(rank["vram_bytes"])):
                raise ValueError("PROFILE_REGISTRY_HARDWARE")
        runtime = entry["runtime"]
        keys = " ".join(_RUNTIME)
        if archive:
            _validate_archive_contract(entry["archive"], len(hardware["ranks"]))
            keys += " " + _PYTHON_RUNTIME
        if (not (_mapping(runtime, keys) or schema >= _GEOMETRY_SCHEMA and _mapping(runtime, keys + " " + _NCCL_RUNTIME))
                or not all(_digest(x) for x in runtime.values())):
            raise ValueError("PROFILE_REGISTRY_RUNTIME")
        profiles = entry["profiles"]
        if not _mapping(profiles, " ".join(_PRESETS)):
            raise ValueError("PROFILE_REGISTRY_PRESETS")
        for preset in _PRESETS:
            _validate_profile(profiles[preset], len(hardware["ranks"]), schema)
        if schema >= _GEOMETRY_SCHEMA and entry["capacity_verification"] != _capacity_verification(profiles):
            raise ValueError("PROFILE_REGISTRY_CAPACITY_VERIFICATION")
    return value


def _write_bytes(path, data):
    path = _path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".pr-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        if os.name != "nt":
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        Path(temporary).unlink(missing_ok=True)


@contextmanager
def _catalog_lock(path):
    # The lock file stays in place so all publishers lock the same inode.
    lock = path.with_name(path.name + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def _decode(data, digest=None):
    if len(data) > MAX_BYTES:
        raise ValueError("PROFILE_REGISTRY_OBJECT_TOO_LARGE")
    if digest is not None and _sha256(data) != digest:
        raise ValueError("PROFILE_REGISTRY_DIGEST")
    return validate_registry(json.loads(data))


def _github_source(url, pin):
    parts = urlsplit(url)
    fields = parts.path.strip("/").split("/")
    commit_file = (parts.netloc == "raw.githubusercontent.com" and len(fields) >= 4
                   and re.fullmatch(r"[0-9a-f]{40}", fields[2]))
    release_file = (parts.netloc == "github.com" and len(fields) == 6
                    and fields[2:4] == ["releases", "download"])
    if (not (commit_file or release_file) or any(not field for field in fields)
            or parts.query or parts.fragment or not _digest(pin)):
        raise ValueError("PROFILE_REGISTRY_GITHUB_PIN_REQUIRED")
    return fields if release_file else None


def registry_cache_dir(env=None):
    return artifact_path("profile-registry", env=env, override="MGBFS_PROFILE_REGISTRY_CACHE")


def _read_active_registry(cache_dir):
    try:
        saved = json.loads(_read(cache_dir / _ACTIVATION_FILE))
        if not _mapping(saved, "source sha256") or not isinstance(saved["source"], str):
            return None
        if urlsplit(saved["source"]).scheme != "https":
            return None
        return read_profile_registry(saved["source"], sha256=saved["sha256"], cache_dir=cache_dir, offline=True)
    except (OSError, ValueError):
        return None


def _download_timeout(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("PROFILE_REGISTRY_DEADLINE")
    return remaining


def _public_catalog_bytes(url, deadline):
    with urlopen(url, timeout=_download_timeout(deadline)) as stream:
        read = getattr(stream, "read1", stream.read)
        data = bytearray()
        while len(data) <= MAX_BYTES:
            _download_timeout(deadline)
            chunk = read(min(65536, MAX_BYTES + 1 - len(data)))
            if not chunk:
                break
            data.extend(chunk)
        _download_timeout(deadline)
    return data


def _authenticated_release_bytes(release, sha256, deadline):
    owner, repo, _, _, tag, filename = release
    tag = unquote(tag)
    if (any(part in (".", "..") or re.fullmatch(r"[A-Za-z0-9_.-]+", part) is None
            for part in (owner, repo)) or tag in (".", "..")):
        raise ValueError("PROFILE_REGISTRY_SOURCE")
    endpoint = f"repos/{owner}/{repo}/releases"
    env = dict(os.environ, GH_PROMPT_DISABLED="1", GH_NO_UPDATE_NOTIFIER="1")

    def github(path, *options):
        try:
            return subprocess.run(
                ["gh", "api", "--hostname", "github.com", "--method", "GET", path, *options],
                stdin=subprocess.DEVNULL, capture_output=True, env=env,
                timeout=_download_timeout(deadline), check=True,
            ).stdout
        except subprocess.TimeoutExpired as error:
            raise TimeoutError("PROFILE_REGISTRY_DEADLINE") from error
        except (FileNotFoundError, subprocess.CalledProcessError) as error:
            raise FileNotFoundError("PROFILE_REGISTRY_PRIVATE_RELEASE_UNAVAILABLE") from error

    exact_name = json.dumps(unquote(filename))
    selector = f".assets[] | select(.name == {exact_name}) | {{id,size,digest}}"
    metadata = github(f"{endpoint}/tags/{quote(tag, safe='')}", "--jq", selector)
    if not metadata:
        raise FileNotFoundError("PROFILE_REGISTRY_GITHUB_ASSET_NOT_FOUND")
    asset = json.loads(metadata)
    if not _int(asset.get("id")) or not _int(asset.get("size"), high=MAX_BYTES):
        raise ValueError("PROFILE_REGISTRY_GITHUB_ASSET_SIZE")
    if asset.get("digest") not in (None, f"sha256:{sha256}"):
        raise ValueError("PROFILE_REGISTRY_DIGEST")
    data = github(f"{endpoint}/assets/{asset['id']}", "-H", "Accept: application/octet-stream")
    if len(data) != asset["size"]:
        raise ValueError("PROFILE_REGISTRY_GITHUB_ASSET_SIZE")
    return data


def read_profile_registry(source, *, sha256=None, timeout=5, cache_dir=None, offline=False, _require_cache=False):
    """Read a local catalog or a GitHub object pinned to its SHA-256."""
    name = str(source)
    if "://" not in name:
        return _decode(_read(source), sha256)
    if urlsplit(name).scheme != "https":
        raise ValueError("PROFILE_REGISTRY_SOURCE")
    release = _github_source(name, sha256)
    if cache_dir is None:
        cache_dir = registry_cache_dir()
    cache = Path(cache_dir) / (sha256 + ".json")
    try:
        return _decode(_read(cache), sha256)
    except FileNotFoundError as error:
        if offline:
            raise FileNotFoundError("PROFILE_REGISTRY_OFFLINE_CACHE_MISS") from error
    except (OSError, ValueError):
        if offline:
            raise
    if not _seconds(timeout):
        raise TimeoutError("PROFILE_REGISTRY_DEADLINE")
    deadline = time.monotonic() + timeout
    try:
        data = _public_catalog_bytes(name, deadline)
    except HTTPError as error:
        if release is None or error.code not in (401, 403, 404):
            raise
        error.close()
        data = _authenticated_release_bytes(release, sha256, deadline)
    result = _decode(data, sha256)
    try:
        _write_bytes(cache, data)
    except OSError:
        if _require_cache:
            raise
        pass  # Online reads can still succeed when the optional cache is unwritable.
    return result


def matching_profiles(registry, graph_digest, hardware_key, runtime, *, save_all_states=False):
    """Return paired recipes for the same runtime and ordered hardware."""
    if registry["schema"] < _GEOMETRY_SCHEMA or hardware_key is None:
        return []
    if save_all_states and registry["schema"] != _ARCHIVE_SCHEMA:
        return []
    identity = _runtime_projection(runtime, archive=save_all_states)
    if identity is None:
        return []
    return sorted((entry for entry in registry["entries"]
                   if ("archive" in entry) == save_all_states
                   and entry["graph_digest"] == graph_digest and entry["hardware"] == hardware_key
                   and entry["runtime"] == identity),
                  key=lambda entry: (entry["profiles"]["balanced"]["bfs_seconds"],
                                     entry["profiles"]["max_capacity"]["bfs_seconds"],
                                     entry["evidence_sha256"]))


def matching_profile(registry, graph_digest, hardware_key, runtime, *, save_all_states=False):
    return next(iter(matching_profiles(registry, graph_digest, hardware_key, runtime,
                                       save_all_states=save_all_states)), None)


def _oracle(graph):
    coxeter = coxeter_frontier_bound(graph)
    if coxeter is not None:
        sizes = [1]
        for n in range(2, graph.state_elements + 1):
            result = [0] * (len(sizes) + n - 1)
            for k, count in enumerate(sizes):
                for shift in range(n):
                    result[k + shift] += count
            sizes = result
        final = list(reversed(graph.start))
        previous = []
        for i in range(len(final) - 1):
            state = final.copy()
            state[i], state[i + 1] = state[i + 1], state[i]
            previous.append(state)
        return sizes, {len(sizes) - 1: [final], len(sizes) - 2: previous}.__getitem__

    plan = IndependentPermutationLayers.compile(graph)
    if (plan is None and graph.state_elements <= _INDEPENDENT_MAX_WIDTH
            and graph.state_elements * graph.generator_count <= _INDEPENDENT_SCAN_WORK):
        orbit = graph.xor_orbit()
        if orbit is not None:
            plan = orbit if orbit.has_analytic_distance else XorRelationLayers.compile(orbit, lambda: None)
    if plan is None:
        plan = CyclicTranslationLayers.compile(graph)
    if plan is not None:
        # The certificate gives exact counts without building global layers.
        return list(plan.layer_sizes()), plan.iter_layer_states
    layers = graph.exact_layers(32768)
    return list(map(len, layers)), layers.__getitem__


def _states_match(actual, count, width, states_at, depth):
    if (not isinstance(actual, list) or len(actual) != count
            or any(not isinstance(row, list) or len(row) != width
                   or any(not _int(v, -(1 << 63), (1 << 63) - 1) for v in row) for row in actual)):
        return False
    remaining = set(map(tuple, actual))
    if len(remaining) != count:
        return False
    if count:
        try:
            for row in states_at(depth):
                remaining.remove(tuple(row))
        except KeyError:
            return False
    return not remaining


def _verify_terminal(case, report, graph, sizes, states_at):
    if not isinstance(case["states"], str):
        raise ValueError("PROFILE_EVIDENCE_CASE")
    states = case["states"].encode("utf-8")
    if _sha256(states) != report.get("states_sha256"):
        raise ValueError("PROFILE_EVIDENCE_STATE_DIGEST")
    terminal = case.get("terminal_states")
    if terminal is not None:
        if not isinstance(terminal, str):
            raise ValueError("PROFILE_EVIDENCE_CASE")
        witness = terminal.encode("utf-8")
        if _sha256(witness) != report.get("terminal_states_sha256"):
            raise ValueError("PROFILE_EVIDENCE_TERMINAL_DIGEST")
        data = json.loads(witness)
        if (not _mapping(data, "schema graph_digest depth current previous_small")
                or not _int(data["schema"], 1, 1) or data["graph_digest"] != graph.digest()
                or not _int(data["depth"], len(sizes) - 1, len(sizes) - 1)):
            raise ValueError("PROFILE_EVIDENCE_TERMINAL_SCOPE")
    else:
        data = json.loads(states)
    depth = len(sizes) - 1
    previous_count = sizes[depth - 1] if depth else 0
    if (not isinstance(data, dict)
            or not _states_match(data.get("current"), sizes[depth], graph.state_elements, states_at, depth)
            or not _states_match(data.get("previous_small"), previous_count, graph.state_elements, states_at, depth - 1)):
        raise ValueError("PROFILE_EVIDENCE_TERMINAL_SETS")


def _packet_wire(packet):
    if packet is None:
        return None
    if not isinstance(packet, dict):
        raise ValueError("PROFILE_EVIDENCE_RANK_GEOMETRY")
    return {key: packet.get(key) for key in _WIRE}


def _rank_free_floor(plan, rank, admission):
    explicit = admission.get("free_bytes_at_admission")
    if "observed_free_bytes_at_admission" not in admission:
        return explicit
    observed = admission["observed_free_bytes_at_admission"]
    planned = plan.get("device_bytes")
    storage = rank.get("storage_peak_requested_bytes")
    reserve = admission.get("additional_reserve_bytes")
    runtime_reserve = rank.get("reserve_bytes")
    peak = admission.get("observed_peak_increment_bytes")
    if ((explicit is not None and not _int(explicit, 0))
            or not _int(observed) or not _int(planned) or not _int(storage)
            or not _int(reserve, 0) or not _int(runtime_reserve, 0) or not _int(peak)):
        raise ValueError("PROFILE_EVIDENCE_REQUIRED_FREE_BYTES")
    # A sampled peak may miss an allocation. Keep the full admitted native
    # plan as a floor and retain the greater of launch and worker reserves.
    required = max(planned, storage, peak) + max(reserve, runtime_reserve)
    if required > observed:
        raise ValueError("PROFILE_EVIDENCE_REQUIRED_FREE_BYTES")
    return required if explicit is None else max(required, explicit)


def _selected_hash_full_history(report):
    selection = report.get("execution_selection")
    return isinstance(selection, dict) and selection.get("selected") == "hash_full_history"


def _confirmed_hash_full_history(report, ranks):
    plan = report.get("plan")
    rank_plans = report.get("rank_plans")
    return (report.get("backend") == "EXPERIMENTAL_SEGMENTED24"
            and isinstance(ranks, list) and bool(ranks)
            and isinstance(plan, dict) and plan.get("history_layers") == 1
            and isinstance(rank_plans, list) and len(rank_plans) == len(ranks)
            and all(isinstance(plan, dict) and plan.get("history_layers") == 1 for plan in rank_plans)
            and all(isinstance(rank, dict)
                    and rank.get("segment_strategy") == "batch" and rank.get("banks") == 1
                    and not rank.get("bitmap_bytes") and rank.get("exact_cold_history") is None
                    for rank in ranks))


def _dense_plan(ranks):
    if (len(ranks) < 2
            or any(rank.get("resident_codec") != "dense-ranked-v1"
                   or rank.get("bitmap_frontier") != "dense"
                   or rank.get("bitmap_xor_route") is not False
                   or not _int(rank.get("bitmap_bytes"))
                   or not _int(rank.get("frontier_bitmap_bytes"))
                   or not _int(rank.get("transport_device_peak_bytes"))
                   or not isinstance(rank.get("frontier_tile_index"), dict)
                   or not isinstance(rank.get("packet_transport"), dict) for rank in ranks)):
        return None, None
    indexes = [rank["frontier_tile_index"] for rank in ranks]
    packets = [rank["packet_transport"] for rank in ranks]
    prefix = indexes[0].get("prefix_layout")
    if (prefix not in ("flat", "grouped")
            or any(index.get("prefix_layout") != prefix for index in indexes)
            or any(packet.get("rank_prefilter_enabled") is not False for packet in packets)):
        return None, None
    workspace = {"prefix": prefix, "active_tiles_by_rank": [index.get("capacity_tiles") for index in indexes],
                 "workspace_bytes_by_rank": [rank.get("frontier_workspace_bytes") for rank in ranks]}
    if all(packet.get("product_rank_action") is True
           and packet.get("mixed_rank_action") is True
           and packet.get("adjacent_rank_action") is False for packet in packets):
        domain, generators = ranks[0].get("bitmap_domain"), ranks[0].get("product_route_generators")
        owners = [rank.get("bitmap_logical_owner") for rank in ranks]
        interval = ranks[0].get("bitmap_owner_layout") == _MIXED_INTERVAL_LAYOUT
        layouts = (_MIXED_INTERVAL_LAYOUT,) if interval else (None, "cyclic")
        nranks = len(ranks)
        if (not _int(domain, nranks) or not _int(generators, 1, 8191)
                or not _rank_values(owners, nranks) or sorted(owners) != list(range(nranks))):
            return None, None
        whole, extra = divmod(domain, nranks)
        id_bytes = 4 if (domain - 1) // nranks < 1 << 32 else 8
        if any(rank.get("bitmap_owner_suffix") is not None
               or rank.get("bitmap_owner_layout") not in layouts
               or rank.get("bitmap_owner_page") != 0
               or rank.get("bitmap_domain") != domain
               or rank.get("product_route_generators") != generators
               or rank.get("bitmap_owner_rows") != whole + int(owner < extra)
               or packet.get("destination_local_rank_bytes") != id_bytes
               or interval and packet.get("destination_rank_logical_owner") != owner
               for rank, owner, packet in zip(ranks, owners, packets)):
            return None, None
        product = dict(workspace, domain=domain, generators=generators, logical_owners=owners)
        if interval:
            product["owner_layout"] = _MIXED_INTERVAL_LAYOUT
        return "dense_product", product
    suffix = ranks[0].get("bitmap_owner_suffix")
    layout = "lex-rank-interval" if suffix == 0 else "suffix-interval"
    adjacent = packets[0].get("adjacent_rank_action")
    if (not _int(suffix, 0, 16) or type(adjacent) is not bool
            or any(rank.get("bitmap_owner_suffix") != suffix
                   or rank.get("bitmap_owner_layout") != layout for rank in ranks)
            or any(packet.get("adjacent_rank_action") is not adjacent
                   or packet.get("product_rank_action") is not False
                   or packet.get("mixed_rank_action") is not False for packet in packets)):
        return None, None
    return "dense_interval", dict(workspace, suffix=suffix, adjacent_rank=adjacent)


def _require_replayable_worker_plan(report, ranks, *, graph=None, archive=False):
    if not archive and (report.get("state_archive") is not None or report.get("save_all_states")
                        or (report.get("plan") or {}).get("save_all_states")
                        or any(isinstance(p, dict) and p.get("save_all_states")
                               for p in report.get("rank_plans") or ())):
        raise ValueError("PROFILE_EVIDENCE_STATE_ARCHIVE_UNSUPPORTED")
    if archive and (report.get("capacity_recovery") is not None or _selected_hash_full_history(report)
                    or any(row.get("resident_state") is not None for row in report.get("rank_plans", ()))):
        # Neither a sequence of attempts nor a packed decoder is a static recipe.
        raise ValueError("PROFILE_EVIDENCE_UNREPLAYABLE_WORKER_PLAN")
    # The registry cannot pin these worker switches. Keeping their timings or
    # VRAM measurements while projecting out the mode would certify another run.
    selection = report.get("execution_selection")
    selected = selection.get("selected") if isinstance(selection, dict) else None
    if ((isinstance(selected, str) and selected in _UNREPLAYABLE_WORKER_SELECTIONS)
            or any(rank.get("bitmap_storage_bits_per_state") == 2 for rank in ranks)
            or any(rank.get("dense_pull_action") == "mixed-radix" and rank.get("dense_pull_layers")
                   for rank in ranks)):
        raise ValueError("PROFILE_EVIDENCE_UNREPLAYABLE_WORKER_PLAN")
    full = _selected_hash_full_history(report)
    if full and (not _confirmed_hash_full_history(report, ranks)
                 or graph is not None and not _hash_full_history_graph(graph)):
        raise ValueError("PROFILE_EVIDENCE_UNREPLAYABLE_WORKER_PLAN")
    dense_kind, dense = None, None
    if any(rank.get("resident_codec") == "dense-ranked-v1" for rank in ranks):
        dense_kind, dense = _dense_plan(ranks)
        if dense is None:
            raise ValueError("PROFILE_EVIDENCE_UNREPLAYABLE_WORKER_PLAN")
        if graph is not None:
            if dense_kind == "dense_product":
                plan = report.get("plan")
                eligible = isinstance(plan, dict) and _dense_product_graph(graph, dense, plan.get("state_bytes"))
            else:
                eligible = _dense_interval_kind(graph, dense) is not None
            if not eligible:
                raise ValueError("PROFILE_EVIDENCE_UNREPLAYABLE_WORKER_PLAN")
    for rank in ranks:
        packet = rank.get("packet_transport")
        if (any(field in rank and (type(rank[field]) is not int or rank[field] != 0)
                for field in _MAPPED_HASH_COUNTERS)
                or rank.get("hash_index_vram_limit_bytes") is not None
                or rank.get("hash_index_mapped_host_limit_bytes", 0) != 0
                or rank.get("hash_index_mapped_host_opt_in") is True
                or rank.get("exact_cold_history") is not None
                or rank.get("candidate_route") == "permutation-self-loop"
                or (isinstance(packet, dict) and packet.get("rank_prefilter_enabled") is True)
                or (isinstance(packet, dict) and packet.get("wide_sender_filter_enabled") is True)
                or "generation_delegated_parents_received" in rank
                or rank.get("traversal_input_generators") != rank.get("traversal_active_generators")
                or dense is None and (rank.get("bitmap_owner_layout") not in (None, "cyclic")
                                      or rank.get("bitmap_owner_suffix") is not None)
                or rank.get("dense_owner_adaptation_enabled") is True):
            raise ValueError("PROFILE_EVIDENCE_UNREPLAYABLE_WORKER_PLAN")
    return dense_kind, dense


def _case_profile(report, devices, schema, *, graph=None):
    ranks = report.get("segment_memory_by_rank", [])
    if (not isinstance(ranks, list) or len(ranks) != len(devices)
            or any(not isinstance(r, dict) or r.get("rank") != i or r.get("device") != devices[i]
                   for i, r in enumerate(ranks))):
        raise ValueError("PROFILE_EVIDENCE_RANKS")
    dense_kind, dense = _require_replayable_worker_plan(report, ranks, graph=graph,
                                                        archive=schema == _ARCHIVE_SCHEMA)
    if (schema < _GEOMETRY_SCHEMA and _selected_hash_full_history(report)
            or schema < SCHEMA and dense is not None):
        raise ValueError("PROFILE_EVIDENCE_UNREPLAYABLE_WORKER_PLAN")
    profile = {"memory_backend": _BACKENDS[report["backend"]], "bfs_seconds": report["bfs_seconds"],
               "peak_resident_rows_by_rank": [rank.get("peak_live_rows") for rank in ranks]}
    if "api_seconds" in report:
        profile["api_seconds"] = report["api_seconds"]
    names = {"strategy": "segment_strategy", "queue_capacity": "actual_queue_capacity",
             "segment_rows": "configured_segment_rows", "packet_wire": "packet_transport"}
    common = _COMMON if schema >= _GEOMETRY_SCHEMA else ("strategy", "owner_lanes", "queue_capacity", "exact_exchange", "banks")
    for key in common:
        values = [rank.get(names.get(key, key)) for rank in ranks]
        if key == "packet_wire":
            values = [_packet_wire(packet) for packet in values]
        if any(value != values[0] for value in values[1:]):
            raise ValueError("PROFILE_EVIDENCE_RANK_GEOMETRY")
        profile[key] = values[0]
    plan = report.get("plan", {})
    if schema == 1:
        profile["shards"] = plan.get("shards")
    else:
        plans = report.get("rank_plans", [])
        if (not _int(report.get("size_profile_count"), 0, 0) or not isinstance(plans, list)
                or len(plans) != len(devices) or not all(isinstance(rank, dict) for rank in plans)):
            raise ValueError("PROFILE_EVIDENCE_STATIC_GEOMETRY")
        for key in _PLAN:
            profile[key] = plan.get(key, _PLAN_DEFAULTS.get(key))
            if any(rank.get(key, _PLAN_DEFAULTS.get(key)) != profile[key] for rank in plans):
                raise ValueError("PROFILE_EVIDENCE_RANK_PLAN")
        admitted = report.get("profile_admission_by_rank", [{} for _ in ranks])
        if (not isinstance(admitted, list) or len(admitted) != len(ranks)
                or not all(isinstance(item, dict) for item in admitted)):
            raise ValueError("PROFILE_EVIDENCE_RANKS")
        profile["rank_geometry"] = [
            {"capacity": p.get("capacity"),
             **{key: rank.get(key) for key in ("admitted_batch", "rows_per_bank",
                                              "capacity_limit_per_rank", "reserve_bytes")},
             "free_bytes_at_admission": _rank_free_floor(p, rank, admission),
             "additional_reserve_bytes": admission.get("additional_reserve_bytes")}
            for p, rank, admission in zip(plans, ranks, admitted)
        ]
        profile["owner_cuts"] = report.get("owner_cuts") if profile["memory_backend"] == "segmented24" else None
        profile["peak_vram_bytes_by_rank"] = report.get("profile_peak_vram_bytes_by_rank")
        for key in (_VRAM_BASELINE, *_VRAM_BOUNDARIES):
            if "profile_" + key in report:
                profile[key] = report["profile_" + key]
        profile["pressure_namespace"] = report.get("profile_pressure_namespace")
        if dense is not None:
            profile[dense_kind] = dense
            for rank, geometry, admission, workspace in zip(ranks, profile["rank_geometry"], admitted,
                                                            dense["workspace_bytes_by_rank"]):
                if not _int(workspace):
                    raise ValueError("PROFILE_EVIDENCE_UNREPLAYABLE_WORKER_PLAN")
                reserve = max(geometry["reserve_bytes"] or 0, geometry["additional_reserve_bytes"] or 0)
                minimum = (rank["bitmap_bytes"] + rank["frontier_bitmap_bytes"] + workspace
                           + rank["transport_device_peak_bytes"] + reserve)
                if admission.get("observed_free_bytes_at_admission", minimum) < minimum:
                    raise ValueError("PROFILE_EVIDENCE_REQUIRED_FREE_BYTES")
                geometry["free_bytes_at_admission"] = max(geometry["free_bytes_at_admission"] or 0, minimum)
        for rank, p in zip(ranks, plans):
            packet = rank.get("packet_transport")
            # The owner may lower an admitted producer window before allocating it.
            if (not _int(p.get("queue_capacity"), profile["queue_capacity"])
                    or (packet is not None and (packet.get("tx_exchange_slots") != profile["compact_packet_slots"]
                        or packet.get("rx_exchange_slots") != profile["compact_receive_slots"]))):
                raise ValueError("PROFILE_EVIDENCE_RANK_PLAN")
    _validate_profile(profile, len(devices), schema)
    return profile


def _archive_layer_digest(graph, rows, count):
    # Match across owner order and rank count. Keep only one layer of original
    # fixed-width records, including multiplicities, not Python lists or JSON.
    record = struct.Struct(f"<{graph.state_elements}q")
    packed = sorted(record.pack(*row) for row in rows)
    if len(packed) != count:
        raise ValueError("PROFILE_EVIDENCE_ARCHIVE_LAYER")
    digest = hashlib.sha256()
    for row in packed:
        digest.update(row)
    return digest.hexdigest()


def _archive_witness(directory, graph, report):
    """Read the complete original output while it is still available, never publish host paths."""
    from .traversal_receipt import _summarize_archive, completed_archive_rank_bytes

    archive = report.get("state_archive")
    required = completed_archive_rank_bytes(graph, directory, report)
    if (not required or archive.get("graph_digest") != graph.digest()
            or archive.get("state_encoding") != "signed_int64_le_vectors"
            or archive.get("world") != len(required) or len(required) != len(report["devices"])
            or archive.get("rows") != sum(report["layer_sizes"])
            or archive.get("completed_through_depth") != len(report["layer_sizes"]) - 1):
        raise ValueError("PROFILE_EVIDENCE_ARCHIVE_INCOMPLETE")
    try:
        digests = _summarize_archive(
            directory, archive, lambda depth, rows: _archive_layer_digest(graph, rows, report["layer_sizes"][depth])
        )
    except (OSError, RuntimeError, KeyError, TypeError, IndexError) as error:
        raise ValueError("PROFILE_EVIDENCE_ARCHIVE_READ") from error
    return dict(layer_sha256=digests, rank_bytes=required)


def _verified_archive_contract(graph, sizes, states_at, cases):
    # The Coxeter shortcut only enumerates the last two layers. Use the same
    # bounded exact fallback as _oracle when its full state proof is unavailable.
    if coxeter_frontier_bound(graph) is not None:
        states_at = graph.exact_layers(32768).__getitem__
    expected = [_archive_layer_digest(graph, states_at(d), size) for d, size in enumerate(sizes)]
    required = {}
    for preset, case in cases.items():
        witness = case["archive"]
        if (not _mapping(witness, "layer_sha256 rank_bytes")
                or witness["layer_sha256"] != expected):
            raise ValueError("PROFILE_EVIDENCE_ARCHIVE_LAYER")
        required[preset] = witness["rank_bytes"]
    return dict(result_contract="STATE_ARCHIVE", state_encoding="signed_int64_le_vectors",
                state_width=graph.state_elements, layer_sizes=sizes, rank_bytes=required)


def verify_evidence(data):
    if len(data) > MAX_BYTES:
        raise ValueError("PROFILE_REGISTRY_OBJECT_TOO_LARGE")
    evidence = json.loads(data)
    schema = evidence.get("schema") if isinstance(evidence, dict) else None
    fields = "schema graph inventory devices topology cases"
    if type(schema) is not int or schema not in (1, _GEOMETRY_SCHEMA, SCHEMA, _ARCHIVE_SCHEMA):
        raise ValueError("PROFILE_EVIDENCE_SCHEMA")
    if schema >= _GEOMETRY_SCHEMA:
        fields += " driver_versions"
    rank_slots = isinstance(evidence, dict) and "rank_slots_version" in evidence
    if rank_slots:
        fields += " rank_slots_version"
        if (schema < _GEOMETRY_SCHEMA or type(evidence["rank_slots_version"]) is not int
                or evidence["rank_slots_version"] != _RANK_SLOTS_VERSION):
            raise ValueError("PROFILE_EVIDENCE_SCHEMA")
    if not _mapping(evidence, fields):
        raise ValueError("PROFILE_EVIDENCE_SCHEMA")
    graph = GraphDefinition.from_dict(evidence["graph"])
    devices = evidence["devices"]
    topology = evidence["topology"]
    cluster = isinstance(topology, dict) and "rank_metadata" in topology
    if (not isinstance(devices, list) or not 1 <= len(devices) <= 128
            or any(not _int(x, 0, _CUDA_INT_MAX) for x in devices)
            or (len(set(devices)) != len(devices) and not cluster)):
        raise ValueError("PROFILE_EVIDENCE_DEVICE_SET")
    if rank_slots and (not cluster or len(devices) == 1):
        raise ValueError("PROFILE_EVIDENCE_RANK_PLACEMENT")
    key = hardware_key(evidence["inventory"], devices, topology,
                       driver_versions=evidence.get("driver_versions"), require_rank_slots=rank_slots)
    if key is None or not _mapping(evidence["cases"], " ".join(_PRESETS)):
        raise ValueError("PROFILE_EVIDENCE_HARDWARE_OR_CASES")
    hosts = [rank["host"] for rank in topology["rank_metadata"]] if cluster else None
    sizes, states_at = _oracle(graph)
    profiles = {}
    runtime = None
    for preset in _PRESETS:
        case = evidence["cases"][preset]
        expected = "report states terminal_states" if isinstance(case, dict) and "terminal_states" in case else "report states"
        if cluster:
            expected += " inventory"
        if schema == _ARCHIVE_SCHEMA:
            expected += " archive"
        if not _mapping(case, expected) or not isinstance(case["report"], dict):
            raise ValueError("PROFILE_EVIDENCE_CASE")
        report = case["report"]
        if cluster and (report.get("rank_hostnames") != hosts or case["inventory"] != evidence["inventory"]):
            raise ValueError("PROFILE_EVIDENCE_RANK_PLACEMENT")
        measured = report.get("layer_sizes")
        if (report.get("status") != "COMPLETE" or report.get("reason") != "FRONTIER_EXHAUSTED"
                or not _rank_values(measured, len(sizes), low=1) or measured != sizes
                or report.get("devices") != devices
                or report.get("graph_digest") != graph.digest() or report.get("backend") not in tuple(_BACKENDS)):
            raise ValueError("PROFILE_EVIDENCE_GRAPH_OR_COMPLETION")
        _verify_terminal(case, report, graph, sizes, states_at)
        identity = _runtime_projection(report.get("runtime_identity"), archive=schema == _ARCHIVE_SCHEMA)
        if identity is None or not all(_digest(x) for x in identity.values()):
            raise ValueError("PROFILE_EVIDENCE_RUNTIME")
        if runtime is not None and identity != runtime:
            raise ValueError("PROFILE_EVIDENCE_RUNTIME_MISMATCH")
        runtime = identity
        profiles[preset] = _case_profile(report, devices, schema, graph=graph)
    entry = {"graph_digest": graph.digest(), "hardware": key, "runtime": runtime,
             "profiles": profiles, "evidence_sha256": _sha256(data), "verification": _VERIFICATION}
    topology = evidence["topology"]
    if (isinstance(topology, dict) and "local_topology" in topology
            and all("api_seconds" in profile for profile in profiles.values())):
        entry["local_slots"] = topology["topology_devices"]
    if schema >= _GEOMETRY_SCHEMA:
        entry["capacity_verification"] = _capacity_verification(profiles)
    if schema == _ARCHIVE_SCHEMA:
        entry["archive"] = _verified_archive_contract(graph, sizes, states_at, evidence["cases"])
    validate_registry({"schema": schema, "entries": [entry]})
    return entry


def _project_inventory(inventory):
    return [{key: rank[key] for key in _INVENTORY} for rank in inventory]


def _case(directory, *, cluster=False, graph=None, archive=False):
    from .api import TraversalResult

    result = directory if isinstance(directory, TraversalResult) else None
    directory = Path(result.output if result is not None else directory)
    report = json.loads(_read(directory / "report.json"))
    if result is not None:
        if (cluster or graph is None or result.graph.digest() != graph.digest()
                or json.loads(json.dumps(result.report)) != report
                or not _seconds(result.api_seconds) or not _seconds(report.get("bfs_seconds"))
                or result.api_seconds < report["bfs_seconds"]):
            raise ValueError("PROFILE_EVIDENCE_API_TIMING_MISMATCH")
    ranks = report.get("segment_memory_by_rank")
    if not isinstance(ranks, list) or not all(isinstance(rank, dict) for rank in ranks):
        raise ValueError("PROFILE_EVIDENCE_RANKS")
    dense_kind, dense = _require_replayable_worker_plan(report, ranks, graph=graph, archive=archive)
    fields = ("status", "reason", "graph_digest", "layer_sizes", "backend", "devices", "bfs_seconds",
              "states_sha256", "terminal_states_sha256", "owner_cuts", "size_profile_count",
              "profile_peak_vram_bytes_by_rank", "profile_pressure_namespace",
              *("profile_" + key for key in (_VRAM_BASELINE, *_VRAM_BOUNDARIES)))
    projected = {key: report[key] for key in fields if key in report}
    if result is not None:
        projected["api_seconds"] = result.api_seconds
    if _selected_hash_full_history(report):
        projected["execution_selection"] = {"selected": "hash_full_history"}
    projected["runtime_identity"] = _runtime_projection(report.get("runtime_identity"), archive=archive)
    plan_fields = _PLAN + ("capacity", "queue_capacity")
    admission_fields = ("free_bytes_at_admission", "additional_reserve_bytes",
                        "observed_free_bytes_at_admission", "observed_peak_increment_bytes")
    has_byte_evidence = any("observed_free_bytes_at_admission" in rank
                            for rank in report.get("profile_admission_by_rank", ()))
    if has_byte_evidence:
        plan_fields += ("device_bytes",)
    projected["plan"] = {key: report["plan"][key] for key in plan_fields if key in report["plan"]}
    projected["rank_plans"] = [
        {key: plan[key] for key in plan_fields if key in plan} for plan in report["rank_plans"]
    ]
    if "profile_admission_by_rank" in report:
        projected["profile_admission_by_rank"] = [
            {key: rank[key] for key in admission_fields if key in rank}
            for rank in report["profile_admission_by_rank"]
        ]
    rank_fields = ("rank", "device", "segment_strategy", "owner_lanes", "actual_queue_capacity",
                   "banks", "exact_exchange", "resident_codec", "configured_segment_rows",
                   "bitmap_owner_page", "compact_positions", "hash_lookup_series_limit", "batch_owner_tile",
                   "batch_hash_merge_rows", "batch_hash_prefix_probe", "admitted_batch", "rows_per_bank",
                   "capacity_limit_per_rank", "reserve_bytes", "peak_live_rows")
    if has_byte_evidence:
        rank_fields += ("storage_peak_requested_bytes",)
    packet_fields = _WIRE + ("tx_exchange_slots", "rx_exchange_slots")
    if dense is not None:
        rank_fields += ("bitmap_frontier", "bitmap_owner_layout", "bitmap_owner_suffix", "bitmap_xor_route",
                        "bitmap_bytes", "frontier_bitmap_bytes", "frontier_workspace_bytes",
                        "transport_device_peak_bytes")
        packet_fields += ("adjacent_rank_action", "product_rank_action", "mixed_rank_action", "rank_prefilter_enabled")
        if dense_kind == "dense_product":
            rank_fields += ("bitmap_domain", "bitmap_owner_rows", "bitmap_logical_owner", "product_route_generators")
            packet_fields += ("destination_local_rank_bytes",)
            if dense.get("owner_layout") == _MIXED_INTERVAL_LAYOUT:
                packet_fields += ("destination_rank_logical_owner",)
    projected["segment_memory_by_rank"] = [
        {**{key: rank[key] for key in rank_fields if key in rank},
         "packet_transport": None if rank.get("packet_transport") is None else
         {key: rank["packet_transport"].get(key) for key in packet_fields}}
        for rank in ranks
    ]
    if dense is not None:
        for row, rank in zip(projected["segment_memory_by_rank"], ranks):
            row["frontier_tile_index"] = {key: rank["frontier_tile_index"][key]
                                          for key in ("prefix_layout", "capacity_tiles")
                                          if key in rank["frontier_tile_index"]}
    value = {"report": projected, "states": _read(directory / "states.json").decode("utf-8")}
    if archive:
        value["archive"] = _archive_witness(directory, graph, report)
    if cluster:
        launch = json.loads(_read(directory / "launch.json"))
        if launch.get("graph_digest") != report.get("graph_digest") or launch.get("devices") != report.get("devices"):
            raise ValueError("PROFILE_EVIDENCE_RANK_PLACEMENT")
        projected["rank_hostnames"] = report.get("rank_hostnames")
        value["inventory"] = _project_inventory(launch["inventory"])
    if "terminal_states_sha256" in report:
        value["terminal_states"] = _read(directory / "terminal_states.json").decode("utf-8")
    return value


def _registry_bytes(payload):
    data = _canonical(payload)
    if len(data) > MAX_BYTES:
        raise ValueError("PROFILE_REGISTRY_OBJECT_TOO_LARGE")
    return data


def _write_registry(path, payload):
    _write_bytes(path, _registry_bytes(validate_registry(payload)))


def _write_evidence(path, data):
    if path.exists():
        if _read(path) != data:
            raise ValueError("PROFILE_EVIDENCE_DIGEST")
    else:
        _write_bytes(path, data)


def export_profiles(graph, inventory, topology, baseline, capacity, registry, evidence_dir, *, save_all_states=False):
    """Add a checked pair of full traversals. Local TraversalResult inputs
    retain time through JSON publication. Paths retain native timing only.
    """
    cluster = isinstance(topology, dict) and "rank_metadata" in topology
    devices = inventory["devices"]
    rank_inventory = _project_inventory(inventory["inventory"])
    drivers = inventory.get("driver_versions")
    if len(devices) > 1 and hardware_key(rank_inventory, devices, topology, driver_versions=drivers,
                                         require_rank_slots=True) is None:
        raise ValueError("PROFILE_EVIDENCE_RANK_PLACEMENT")
    definition = GraphDefinition.from_dict(graph)
    cases = {"balanced": _case(baseline, cluster=cluster, graph=definition, archive=save_all_states),
             "max_capacity": _case(capacity, cluster=cluster, graph=definition, archive=save_all_states)}
    schema = SCHEMA if any(row.get("resident_codec") == "dense-ranked-v1" for case in cases.values()
                           for row in case["report"]["segment_memory_by_rank"]) else _GEOMETRY_SCHEMA
    if save_all_states:
        schema = _ARCHIVE_SCHEMA
    evidence_payload = {"schema": schema, "graph": graph, "devices": devices, "inventory": rank_inventory,
                        "driver_versions": drivers, "topology": topology, "cases": cases}
    if cluster and len(devices) > 1:
        evidence_payload["rank_slots_version"] = _RANK_SLOTS_VERSION
    data = _canonical(evidence_payload)
    entry = verify_evidence(data)
    registry = _path(Path(registry).resolve())
    evidence = _path(evidence_dir) / (entry["evidence_sha256"] + ".json")
    with _catalog_lock(registry):
        payload = read_profile_registry(registry) if registry.exists() else {"schema": schema, "entries": []}
        if payload["schema"] < _GEOMETRY_SCHEMA:
            raise ValueError("PROFILE_REGISTRY_EXPORT_SCHEMA")
        payload["schema"] = max(payload["schema"], schema)
        _write_evidence(evidence, data)
        if entry not in payload["entries"]:
            payload["entries"].append(entry)
            payload["entries"].sort(key=lambda item: item["evidence_sha256"])
            _write_registry(registry, payload)
    return entry


def _verified_evidence(path, entry):
    data = _read(path)
    if verify_evidence(data) != entry:
        raise ValueError("PROFILE_PUBLICATION_ENTRY_MISMATCH")
    return data


def merge_profiles(registry, evidence_dir, sources):
    """Add independently exported bundles to a single verified catalog."""
    registry = _path(Path(registry).resolve())
    evidence_dir = _path(evidence_dir)
    with _catalog_lock(registry):
        previous = _read(registry) if registry.exists() else None
        bundles = [(_decode(previous), evidence_dir)] if previous is not None else []
        bundles.extend((read_profile_registry(source), _path(witnesses)) for source, witnesses in sources)
        entries = {}
        schema = _GEOMETRY_SCHEMA
        for catalog, witnesses in bundles:
            if catalog["schema"] < _GEOMETRY_SCHEMA:
                raise ValueError("PROFILE_REGISTRY_MERGE_SCHEMA")
            schema = max(schema, catalog["schema"])
            for entry in catalog["entries"]:
                digest = entry["evidence_sha256"]
                known = entries.get(digest)
                if known is not None and known[0] != entry:
                    raise ValueError("PROFILE_PUBLICATION_ENTRY_MISMATCH")
                entries[digest] = (entry, witnesses / (digest + ".json"))
        ordered = [entries[digest] for digest in sorted(entries)]
        raw = _registry_bytes(validate_registry({"schema": schema, "entries": [entry for entry, _ in ordered]}))
        for entry, source in ordered:
            data = _verified_evidence(source, entry)
            destination = evidence_dir / source.name
            if source != destination:
                _write_evidence(destination, data)
        if raw != previous:
            _write_bytes(registry, raw)


def verify_publication(registry, evidence_dir):
    raw = _read(registry)
    payload = _decode(raw)
    for entry in payload["entries"]:
        _verified_evidence(Path(evidence_dir) / (entry["evidence_sha256"] + ".json"), entry)
    return raw


def publish_github_registry(registry, evidence_dir, *, repo, release):
    """Attach one verified, content-addressed catalog to an existing GitHub release."""
    if (not isinstance(repo, str) or re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo) is None
            or not isinstance(release, str) or not release or release.startswith("-")):
        raise ValueError("PROFILE_GITHUB_RELEASE")
    raw = verify_publication(registry, evidence_dir)
    digest = _sha256(raw)
    asset_name = f"profiles-{digest}.json"

    def existing():
        result = subprocess.run(
            ["gh", "api", f"repos/{repo}/releases/tags/{quote(release, safe='')}"],
            capture_output=True, text=True, timeout=30, check=True,
        )
        return next((asset for asset in json.loads(result.stdout)["assets"] if asset["name"] == asset_name), None)

    asset = existing()
    if asset is None:
        with tempfile.TemporaryDirectory(prefix="mgbfs-profile-publish-") as folder:
            base = Path(folder) / asset_name
            base.write_bytes(raw)
            upload = subprocess.run(["gh", "release", "upload", release, os.fspath(base), "--repo", repo],
                                    capture_output=True, text=True, timeout=60)
        asset = existing()
        if asset is None:
            upload.check_returncode()
            raise RuntimeError("PROFILE_GITHUB_ASSET_NOT_FOUND")
    url = asset.get("browser_download_url")
    if asset.get("digest") != f"sha256:{digest}" or not isinstance(url, str):
        raise RuntimeError("PROFILE_GITHUB_ASSET_DIGEST_MISMATCH")
    _github_source(url, digest)
    return {"url": url, "sha256": digest}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    export.add_argument("--save-all-states", action="store_true",
                        help="verify every original archive layer and export archive-only recipes")
    for field in ("graph", "inventory", "baseline", "capacity", "registry", "evidence-dir"):
        export.add_argument("--" + field, required=True)
    export.add_argument("--topology", required=True,
                        help="JSON with physical GPU slots in rank order (raw nvidia-smi topo -m for one GPU)")
    load = commands.add_parser("import")
    load.add_argument("source", nargs="?")
    load.add_argument("--sha256")
    load.add_argument("--cache-dir")
    load.add_argument("--timeout", type=float, default=5,
                      help="maximum download time in seconds (default: 5)")
    load.add_argument("--offline", action="store_true")
    destination = load.add_mutually_exclusive_group(required=True)
    destination.add_argument("--output")
    destination.add_argument("--activate", action="store_true", help="Use this pinned GitHub catalog in future sessions")
    destination.add_argument("--stdout", action="store_true", help=argparse.SUPPRESS)
    verify = commands.add_parser("verify-publication")
    verify.add_argument("--registry", required=True)
    verify.add_argument("--evidence-dir", required=True)
    merge = commands.add_parser("merge", help="Combine independently exported profile bundles")
    merge.add_argument("--registry", required=True)
    merge.add_argument("--evidence-dir", required=True)
    merge.add_argument("--from", dest="sources", nargs=2, action="append", required=True,
                       metavar=("CATALOG", "EVIDENCE_DIR"))
    publish = commands.add_parser("publish-github")
    for field in ("registry", "evidence-dir", "repo", "release"):
        publish.add_argument("--" + field, required=True)
    args = parser.parse_args(argv)
    if args.command == "export":
        topology = _read(args.topology).decode("utf-8")
        if topology.lstrip().startswith("{"):
            topology = json.loads(topology)
        export_profiles(json.loads(_read(args.graph)), json.loads(_read(args.inventory)),
                        topology, args.baseline, args.capacity,
                        args.registry, args.evidence_dir, save_all_states=args.save_all_states)
    elif args.command == "import":
        cache_dir = Path(args.cache_dir) if args.cache_dir is not None else registry_cache_dir()
        if args.source is None and not args.stdout:
            load.error("a catalog source is required")

        def load_catalog():
            if args.source is None:
                return _read_active_registry(cache_dir)
            return read_profile_registry(args.source, sha256=args.sha256, timeout=args.timeout,
                                         cache_dir=cache_dir, offline=args.offline, _require_cache=args.activate)

        if args.stdout:
            try:
                catalog = load_catalog()
                data = _registry_bytes(catalog) if catalog is not None else b"null"
            except (OSError, ValueError, TypeError) as error:
                data = _canonical({"error": type(error).__name__})
            sys.stdout.buffer.write(data)
        elif args.activate:
            if urlsplit(args.source).scheme != "https":
                load.error("--activate requires a pinned GitHub URL")
            _github_source(args.source, args.sha256)
            load_catalog()
            _write_bytes(cache_dir / _ACTIVATION_FILE, _canonical({"source": args.source, "sha256": args.sha256}))
        else:
            _write_registry(args.output, load_catalog())
    elif args.command == "publish-github":
        print(json.dumps(publish_github_registry(args.registry, args.evidence_dir,
                                                repo=args.repo, release=args.release), sort_keys=True))
    elif args.command == "merge":
        merge_profiles(args.registry, args.evidence_dir, args.sources)
    else:
        verify_publication(args.registry, args.evidence_dir)


if __name__ == "__main__":
    main()
