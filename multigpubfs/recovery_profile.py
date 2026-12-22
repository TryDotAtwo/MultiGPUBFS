"""Reuse a completed maxmemory recovery as capacity evidence only.

The caller supplies the request/hardware cache key, checks current pressure,
then admits the returned arm with the ordinary native planner. A profile is
never a substitute for admission or a reason to retry an execution failure.
"""

from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
import json

from .affine_packed import PACKED_AFFINE_MAPPED_ARMS
from .capacity_recovery import _WORKSPACE_FIELDS, pilot_capacity_stop, recovery_selection
from .distributed_launch import hash_archive_recipe, hash_recipe_storage
from .execution_cache import _cached_launch_geometry
from .execution_selection import (
    EXECUTION_MEMORY_REFUSALS, _admitted_batches, _admitted_hash_owner_cuts,
    _admitted_queue_capacities, _check_prefix, _confirm_hash_storage, _rank_geometry,
    admission_only_execution_eligible,
)
from .preset_policy import _FULL_REASONS


_DYNAMIC = {
    "hash_capacity_geometry": "SMALLER_HASH_WORKSPACE",
    "hash_index_mapped_geometry": "SMALLER_MAPPED_HASH_WORKSPACE",
}
_BACKENDS = {"segmented24": "EXPERIMENTAL_SEGMENTED24", "permutation_bitmap": "EXPERIMENTAL_PERMUTATION_BITMAP"}


def _identity(arm):
    from .api import _execution_arm_identity

    encoded = json.dumps(_execution_arm_identity(arm), default=asdict, sort_keys=True)
    return sha256(encoded.encode()).hexdigest()


def _template(arm, configs):
    """Record only three queue limits, never serialized worker options."""
    limits = {k: arm.memory.launch_options.get(k) for k in _WORKSPACE_FIELDS}
    if any(type(n) is not int or n < 1 for n in limits.values()):
        return None
    identity = _identity(arm)
    for name, base in configs.items():
        if name in _DYNAMIC or base.memory.backend != "segmented24":
            continue
        if arm.memory.reason == _DYNAMIC["hash_index_mapped_geometry"] and name != "hash_index_mapped":
            continue
        if _identity(_resize(base, limits, arm.memory.reason)) == identity:
            return dict(source=name, source_identity=_identity(base), limits=limits)
    return None


def _resize(base, limits, reason):
    memory = replace(base.memory, reason=reason, launch_options=dict(base.memory.launch_options, **limits))
    return replace(base, memory=memory, alternatives=())


def recovery_arm(profile, configs, admitted, *, world=None, env=None, cluster_budget=None, save_all_states=False):
    """Resolve against *this* catalog. The returned arm still needs live admission."""
    if not isinstance(profile, dict) or profile.get("recovery_version") != 1:
        return None
    key = profile.get("selected")
    evidence = profile.get("evidence")
    if (not isinstance(key, str) or not isinstance(evidence, dict)
            or evidence.get("selected") != key or evidence.get("status") != "CAPACITY_REPLANNED"
            or evidence.get("requested_result_contract") != ("STATE_ARCHIVE" if save_all_states else "LAYER_COUNTS")
            or save_all_states and not (profile.get("geometry") or {}).get("hash_archive_recipe")
            or evidence.get("completed_candidate") != key or not evidence.get("completed_candidate_layer_sizes")
            or not admission_only_execution_eligible(key)):
        return None
    arm = configs.get(key)
    if key in PACKED_AFFINE_MAPPED_ARMS and key not in configs:
        from .memory_admission import mapped_packed_affine_recovery

        # Recompose from the live codec and the current per-rank host cap.
        # Never restore worker settings or a RAM allowance from the receipt.
        source, mapped = key.removesuffix("_mapped"), "hash_index_mapped"
        if key in admitted or any(k not in configs or admitted.get(k) is not True for k in (source, mapped)):
            return None
        arm = mapped_packed_affine_recovery(configs[source], configs[mapped], save_all_states=save_all_states)
        if arm is None or arm.recipe.candidate != key:
            return None
    elif key in _DYNAMIC and key not in configs:
        template = profile.get("template")
        if not isinstance(template, dict) or key in admitted:
            return None
        source = template.get("source")
        limits = template.get("limits")
        if (not isinstance(source, str) or source in _DYNAMIC or source not in configs
                or admitted.get(source) is not True or template.get("source_identity") != _identity(configs[source])
                or not isinstance(limits, dict) or set(limits) != set(_WORKSPACE_FIELDS)
                or any(type(n) is not int or n < 1 for n in limits.values())):
            return None
        arm = _resize(configs[source], limits, _DYNAMIC[key])
    elif arm is None or admitted.get(key) is not True:
        return None
    if (key in PACKED_AFFINE_MAPPED_ARMS
            and evidence.get("hash_coordinate_recipes", {}).get(key) != arm.recipe.evidence()):
        return None
    if save_all_states and not _archive_matches_arm(profile["geometry"], key, arm):
        return None
    if profile.get("expanded_snapshot") is True:
        from .capacity_recovery import live_snapshot_arm

        if world is None or env is None or world != len(profile.get("pressure") or ()):
            return None
        arm = live_snapshot_arm(arm, env, world, shared_budget=cluster_budget,
                                replay_limit=profile.get("snapshot_limit_bytes_per_rank"))
        if arm is None:
            return None
    return arm if _identity(arm) == profile.get("arm_identity") else None


def _pilot_stop(selection):
    marker = selection.get("pilot_capacity_replan")
    if (selection.get("reused") or not isinstance(marker, dict) or not marker.get("candidate")
            or marker["candidate"] == selection["selected"]
            or marker.get("selected") != selection["selected"] or not marker.get("reason")):
        return False
    last = next((row for row in reversed(selection.get("attempts", ()))
                 if row.get("candidate") == marker.get("candidate")), {})
    return (marker.get("last_depth") == last.get("last_depth")
            and (marker["reason"] == pilot_capacity_stop(last)
                 or marker["reason"] in EXECUTION_MEMORY_REFUSALS and marker["reason"] == last.get("admission")))


def _recovered(selection, report):
    # Local publishing may add the PILOT_REPLAN receipt after the cache write.
    receipt = report.get("capacity_recovery")
    if receipt is None:
        return _pilot_stop(selection)
    key = selection["selected"]
    sizes = report["layer_sizes"]
    attempts = receipt.get("attempts") if isinstance(receipt, dict) else None
    if (not attempts or receipt.get("status") != "COMPLETE" or receipt.get("selected") != key
            or receipt.get("completed_depth") != len(sizes) - 1):
        return False
    if receipt.get("selected_attempt_index", len(attempts) - 1) != len(attempts) - 1:
        return False
    last = attempts[-1]
    if (last.get("candidate") != key or last.get("status") != "COMPLETE"
            or last.get("reason") != report["reason"] or last.get("states") != sum(sizes)
            or last.get("completed_depth") != len(sizes) - 1):
        return False
    if receipt.get("mode") == "PILOT_REPLAN":
        return (len(attempts) == 1 and receipt.get("pilot_stop") == selection.get("pilot_capacity_replan")
                and _pilot_stop(selection))
    if receipt.get("mode") == "ARCHIVE_CHECKPOINT":
        depth = receipt.get("archive_restored_through_depth")
        return (report.get("state_archive") is not None and type(depth) is int and 0 < depth < len(sizes)
                and last.get("archive_restored_through_depth") == depth
                and receipt.get("archive_completed_through_depth") == len(sizes) - 1
                and any(a.get("capacity_stop") and a.get("archive_completed_through_depth") == depth
                        for a in attempts[:-1]))
    first = attempts[0]
    preseed = (first.get("stage") == "PRE_SEED" and first.get("status") == "REFUSED"
               and first.get("reason") in EXECUTION_MEMORY_REFUSALS
               and bool(first.get("candidate")) and first["candidate"] != key
               and "completed_depth" not in first and "states" not in first)
    return (receipt.get("mode") == "RESTART_FROM_SEED" and len(attempts) > 1
            and (bool(first.get("capacity_stop")) or preseed))


def _complete_output(report, archive):
    sizes = report.get("layer_sizes")
    return (report.get("status") == "COMPLETE" and report.get("reason") in _FULL_REASONS
            and (hash_archive_recipe(report) is not None if archive else
                 report.get("state_archive") is None and not report.get("save_all_states"))
            and report.get("path_targets") is None and report.get("path_window") is None
            and isinstance(sizes, (tuple, list)) and bool(sizes) and sizes[0] == 1
            and all(type(n) is int and n > 0 for n in sizes))


def _admission(selection, report):
    ranks = report.get("segment_memory_by_rank")
    world = report.get("world")
    plans = _rank_geometry(report)
    if (type(world) is not int or not plans or len(plans) != world
            or not isinstance(ranks, list) or len(ranks) != world
            or any(not isinstance(row, dict) or row.get("rank", i) != i for i, row in enumerate(ranks))):
        return None
    batches = _admitted_batches(report)
    queues = _admitted_queue_capacities(report)
    if (not batches or not queues
            or any(row.get("segment_strategy", selection["launch_segment_strategy"])
                   != selection["launch_segment_strategy"] for row in ranks)):
        return None
    out = dict(selected_rank_geometry=plans, selected_admitted_batches=batches,
               selected_admitted_queue_capacities=queues)
    if report.get("backend") == _BACKENDS["segmented24"]:
        # Local non-external HASH uses the launch cuts directly. A partial
        # external collective must never be filled in with those planned cuts.
        if any("admitted_owner_cuts" in row for row in ranks):
            cuts = _admitted_hash_owner_cuts(report)
            if cuts is None:
                return None
        else:
            cuts = report.get("owner_cuts")
        out["selected_admitted_hash_owner_cuts"] = cuts
    return out if _confirm_hash_storage(selection, report) else None


def confirm_recovery_profile(selection, report):
    """Validate a completed replay, without inheriting a speed comparison."""
    selection.pop("production_archive_prefix_confirmed", None)
    selection.update(production_recovery_confirmed=False, production_geometry_confirmed=False,
                     speed_status="UNVERIFIED", public_balanced_slowdown_status="UNVERIFIED")
    profile = selection.get("recovery_profile")
    if (not isinstance(profile, dict) or profile.get("recovery_version") != 1
            or selection.get("status") != "CAPACITY_REPLANNED" or selection.get("reused") is not True
            or selection.get("selected") != profile.get("selected")
            or not isinstance(profile.get("evidence"), dict)
            or selection.get("requested_result_contract") not in ("STATE_ARCHIVE", "LAYER_COUNTS")
            or selection.get("requested_result_contract") != profile["evidence"].get("requested_result_contract")
            or report.get("graph_digest") != profile.get("graph_digest")
            or report.get("backend") != profile.get("backend")
            or report.get("capacity_recovery") is not None):
        return False
    saved = profile["evidence"]
    _check_prefix(tuple(report["layer_sizes"]), report.get("status") == "COMPLETE",
                  tuple(saved["completed_candidate_layer_sizes"]), True)
    archive = saved["requested_result_contract"] == "STATE_ARCHIVE"
    if (not _complete_output(report, archive)
            or archive and hash_archive_recipe(report) != profile["geometry"].get("hash_archive_recipe")
            or hash_recipe_storage(report) != profile["storage"]
            or report.get("segment_strategy", selection.get("launch_segment_strategy"))
            != selection.get("launch_segment_strategy")):
        return False
    if profile.get("expanded_snapshot") is True:
        limit = profile.get("snapshot_limit_bytes_per_rank")
        if type(limit) is not int or any(row.get("hash_index_mapped_host_limit_bytes") != limit
                                         for row in report.get("segment_memory_by_rank") or ()):
            return False
    actual = _admission(selection, report)
    if not actual:
        return False
    if "selected_admitted_hash_owner_cuts" in actual:
        cuts = actual["selected_admitted_hash_owner_cuts"]
        selection.update(production_admitted_hash_owner_cuts=cuts,
                         production_hash_owner_cuts_confirmed=cuts == selection.get("selected_admitted_hash_owner_cuts"))
    # A fresh native owner map may rebind cuts and capacity, never the recipe.
    if (any(selection.get(k) != v for k, v in actual.items())
            or any(saved.get(k) != selection.get(k) for k in (
                "launch_memory_backend", "launch_segment_strategy", "launch_memory_preset"))):
        return False
    if archive:
        selection["production_archive_prefix_confirmed"] = True
    selection.update(production_geometry_confirmed=True, production_recovery_confirmed=True)
    return True


def _archive_matches_arm(geometry, key, arm):
    archive = geometry.get("hash_archive_recipe")
    if not isinstance(archive, dict) or arm.memory.workers.cold_history is not None:
        return False
    if not arm.memory.workers.affine_packed:
        return archive.get("packed_certificate") is None
    return (key in PACKED_AFFINE_MAPPED_ARMS and arm.recipe.archive
            and archive.get("packed_certificate") == arm.recipe.certificate)


def recovery_profile(graph, report, selection, configs, *, preset, save_all_states, pressure):
    """Return a JSON-safe, non-recursive record of the actual final production attempt."""
    contract = "STATE_ARCHIVE" if save_all_states else "LAYER_COUNTS"
    if (preset != "maxmemory" or not pressure or not _complete_output(report, save_all_states)
            or not isinstance(selection, dict) or selection.get("status") != "CAPACITY_REPLANNED"
            or selection.get("requested_result_contract", "LAYER_COUNTS") != contract
            or report.get("graph_digest") != graph.digest()):
        return None
    key = selection.get("selected")
    arm = configs.get(key)
    if (arm is None or not admission_only_execution_eligible(key)
            or arm.memory.backend not in _BACKENDS or report.get("backend") != _BACKENDS[arm.memory.backend]
            or selection.get("launch_memory_backend") != arm.memory.backend
            or selection.get("launch_segment_strategy") != arm.memory.strategy
            or selection.get("launch_memory_preset") != arm.preset
            or report.get("segment_strategy", arm.memory.strategy) != arm.memory.strategy):
        return None
    if (key in PACKED_AFFINE_MAPPED_ARMS
            and selection.get("hash_coordinate_recipes", {}).get(key) != arm.recipe.evidence()):
        return None
    warm = selection.get("warm_archive_placement") or {}
    direct_archive = (save_all_states and key in PACKED_AFFINE_MAPPED_ARMS
                      and warm.get("source") == key.removesuffix("_mapped")
                      and warm.get("placement") == "hash_index_mapped"
                      and selection.get("pilot_skip_reason") == "COLD_ARCHIVE_RESERVE_UNAVAILABLE"
                      and report.get("capacity_recovery") is None)
    if selection.get("reused"):
        previous = selection.get("recovery_profile")
        if (not isinstance(previous, dict) or previous.get("arm_identity") != _identity(arm)
                or not confirm_recovery_profile(selection, report)):
            return None
    elif not direct_archive and not _recovered(selection, report):
        return None
    oracle = selection.get("cpu_prefix") or {}
    if oracle.get("layer_sizes"):
        _check_prefix(tuple(report["layer_sizes"]), True, tuple(oracle["layer_sizes"]),
                      oracle.get("stop") == "EXHAUSTED")
    native = _admission(selection, report)
    geometry = _cached_launch_geometry(report, arm, selection)
    if not native or not geometry or len(pressure) != report["world"]:
        return None
    if save_all_states and not _archive_matches_arm(geometry, key, arm):
        return None
    template = None
    if key in _DYNAMIC:
        template = _template(arm, configs)
        if not template or arm.memory.reason != _DYNAMIC[key]:
            return None
    evidence = recovery_selection({}, key, arm)
    evidence.update(native, candidates=[key], attempts=[], seconds=0.0,
                    requested_result_contract=contract, completed_candidate=key,
                    completed_candidate_layer_sizes=list(report["layer_sizes"]),
                    completed_candidate_geometry=native["selected_rank_geometry"],
                    scope="FULL_BFS")
    if selection.get("reused"):
        expanded = previous.get("expanded_snapshot") is True
    elif direct_archive:
        expanded = "snapshot_limit_bytes_per_rank" in warm
    else:
        attempts = (report.get("capacity_recovery") or {}).get("attempts") or ()
        expanded = bool(attempts and "snapshot_retry_limit_bytes_per_rank" in attempts[-1])
    if expanded:
        cap = arm.memory.workers.hash_index_host_bytes
        rows = report.get("segment_memory_by_rank") or ()
        if (not cap or not cap.isdecimal() or len(rows) != report["world"]
                or any(row.get("hash_index_mapped_host_limit_bytes") != int(cap) for row in rows)):
            return None
        expected = (previous.get("snapshot_limit_bytes_per_rank", int(cap)) if selection.get("reused")
                    else warm["snapshot_limit_bytes_per_rank"] if direct_archive
                    else attempts[-1]["snapshot_retry_limit_bytes_per_rank"])
        if type(expected) is not int or expected != int(cap):
            return None
    return deepcopy(dict(recovery_version=1, selected=key, graph_digest=graph.digest(),
                         expanded_snapshot=expanded, snapshot_limit_bytes_per_rank=int(cap) if expanded else None,
                         backend=report["backend"], arm_identity=_identity(arm), template=template,
                         geometry=geometry, pressure=pressure, storage=hash_recipe_storage(report),
                         evidence=evidence))
