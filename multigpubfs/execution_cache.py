"""Admission rules shared by local and external execution profiles."""

from copy import deepcopy
from hashlib import sha256


def local_request_identity(request, runtime, configuration, budget):
    """The part of a local cache key available *before* building candidate plans."""
    # GraphDefinition.digest deliberately omits expected_max_unique_states.
    # That hint affects native capacity, so key on the complete input here.
    return (sha256(request.graph_json.encode()).digest(), request.preset, request.tune,
            request.output, request.options_json, request.max_seconds, budget,
            request.world, request.compact_allowed, request.same_host, request.rank_nodes,
            sha256(request.capabilities_json.encode()).digest(), runtime, configuration)


def selected_only_eligible(selection, arm, geometry):
    """Only verified full in-device traversals can skip the rest of the catalog."""
    workers = arm.memory.workers
    if (selection.get("status") not in {"SMALL_NATIVE_COMPLETE", "MEASURED"}
            or selection.get("scope") != "FULL_BFS"
            or selection.get("production_prefix_confirmed") is not True
            or selection.get("production_geometry_confirmed") is not True
            or selection.get("requested_result_contract") != "LAYER_COUNTS"
            or arm.preset != "balanced"
            or not any(attempt.get("candidate") == selection["selected"]
                       and attempt.get("scope") == "FULL_BFS" and not attempt.get("comparison_excluded")
                       and not attempt.get("capacity_stop") for attempt in selection.get("attempts", ()))
            or workers.cold_history is not None or workers.hash_index_host_bytes not in (None, "0")
            or workers.dense_weighted_interval or workers.dense_weighted_rotation
            or workers.dense_weighted_ordinal or workers.dense_weighted_rotation_multiset):
        return False
    # Cold storage, weighted partitions and owner pins have additional live
    # resources or admission rules. Keep them on the complete selection path.
    return (geometry["bitmap"] or bool(geometry.get("live_hash_owner_map")
                                       and geometry.get("hash_storage_recipe")))


def replay_local_selection(saved, plan, live, pressure_change, *, excluded, restored=False):
    """Restore the original evidence and bind it to the newly admitted launch."""
    from .distributed_launch import bind_hash_recipe_replay

    evidence = deepcopy({k: v for k, v in saved.items()
                         if not k.startswith("_execution_cache_") and k != "_archive_required_disk_bytes"})
    evidence.update(reused=True, excluded=excluded)
    stored = saved["_execution_cache_geometry"]
    evidence["selected_rank_geometry"] = deepcopy(stored.get("dense_xor_pilot_geometry", stored["rank_geometry"]))
    if evidence["selected"] == evidence.get("completed_candidate"):
        evidence["completed_candidate_geometry"] = evidence["selected_rank_geometry"]
    previous = evidence.get("live_admission", {})
    current = evidence["live_admission"] = {
        "status": "EXACT_SELECTED_PLAN_READMITTED",
        "pressure_changed": pressure_change != "SAME_PRESSURE_CLASS",
        "comparison_scope": "ORIGINAL_PILOT_ONLY",
    }
    if previous.get("status") == "HASH_RECIPE_READMITTED":
        for field in ("pilot_rank_geometry", "pilot_owner_cuts"):
            if field in previous:
                current[field] = previous[field]
    replay = stored if bind_hash_recipe_replay(evidence, stored, plan) else None
    archive_budget = None
    if replay and "hash_archive_readmission" in plan:
        archive_budget = plan["hash_archive_readmission"]["quota_bytes_per_rank"][0]
    if restored:
        current.update(geometry_source="CACHED_EXACT_GEOMETRY",
                       admitted_shards=stored["shards"], admitted_batch=stored["batch"],
                       admitted_owner=deepcopy(stored["admission"][0]))
    record_pressure_replay(evidence, pressure_change)
    if stored.get("dense_xor_pilot_geometry"):
        bind_dense_xor_reserve(evidence, live)
    return evidence, replay, archive_budget


def execution_pressure(inventory):
    # free_bytes includes reclaimable session storage. A change in the raw
    # physical baseline still matters for the scope of a timing comparison.
    return tuple((row.get("free_bytes"), row.get("additional_reserve_bytes", 0),
                  row.get("nccl_warmed") is True, row.get("physical_free_bytes"))
                 for row in inventory)


def cache_pressure_policy(previous, current, preset):
    """Decide whether to try live admission. This never admits a plan itself."""
    if not previous or not current or len(previous) != len(current):
        return "REFUSE"
    warmed = False
    changed = False
    lost_headroom = False
    for old, live in zip(previous, current):
        before, reserve, was_warm = old[:3]
        now, floor, is_warm = live[:3]
        if (type(before) is not int or type(now) is not int or min(before, now) <= 0
                or type(reserve) is not int or type(floor) is not int or min(reserve, floor) < 0):
            return "REFUSE"
        # A peer receives lists over JSON, even on a one-node launch.
        changed |= tuple(old) != tuple(live)
        lost_headroom |= now - floor < before - reserve
        if was_warm == is_warm and reserve == floor:
            continue
        if preset != "balanced" or was_warm or not is_warm or floor >= reserve:
            return "REFUSE"
        warmed = True
    if warmed:
        # A warm communicator must not mask lost headroom on another rank.
        return "REFUSE" if lost_headroom else "COMMUNICATOR_WARMED"
    return "READMIT_ONLY" if changed else "SAME_PRESSURE_CLASS"


def record_pressure_replay(evidence, change):
    """Retain the original comparison scope across consecutive cache hits."""
    if change != "SAME_PRESSURE_CLASS":
        evidence["cache_pressure_change"] = change
    if evidence.get("cache_pressure_change"):
        evidence.update(speed_status="UNVERIFIED", public_balanced_slowdown_status="UNVERIFIED")
        evidence.setdefault("production_performance_status", "UNVERIFIED_PRESSURE")


def bind_dense_xor_reserve(evidence, inventory):
    """Bind the admission allowance of a warm NCCL session to this launch only."""
    pilot = evidence.get("selected_dense_xor_allocation")
    if (not pilot or not inventory or len(inventory) != len(pilot)
            or evidence.get("reused") is not True
            or (evidence.get("live_admission") or {}).get("status") != "EXACT_SELECTED_PLAN_READMITTED"):
        return
    reserves = []
    for row, measured in zip(inventory, pilot):
        cold = row.get("cold_additional_reserve_bytes")
        warm = row.get("additional_reserve_bytes")
        if (row.get("nccl_warmed") is not True or type(cold) is not int or type(warm) is not int
                or not 0 < warm < cold or measured.get("reserve_bytes") != cold):
            return
        reserves.append(warm)
    evidence["production_warm_reserve_bytes_by_rank"] = reserves


def archive_pilot_failed(evidence):
    # Some candidates return before the selector classifies a capacity stop.
    # Their missing output can also change the ranking once disk space returns.
    return any(
        attempt.get("capacity_stop") in {"STATE_ARCHIVE_WRITE_FAILED", "STATE_ARCHIVE_DISK_BUDGET"}
        or attempt.get("reason") in {"STATE_ARCHIVE_LAYER", "STATE_ARCHIVE_DISK_BUDGET"}
        or attempt.get("comparison_excluded") == "STATE_ARCHIVE_PILOT_OUTPUT_NOT_VERIFIED"
        for attempt in evidence.get("attempts", ())
    )
