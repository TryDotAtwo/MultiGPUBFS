"""Shared slowdown policy for exact BFS presets."""

DEFAULT_MAXMEMORY_SLOWDOWN = 4.0
HALF_PEAK_MAXMEMORY_SLOWDOWN = 10.0


def maxmemory_slowdown_limit(balanced_peak_vram_bytes=None, maxmemory_peak_vram_bytes=None):
    """Use the 10× tier only for comparable, observed device-wide peak VRAM.

    Callers must supply peaks for the same scope of work, hardware, and pressure.
    Allocation estimates and peaks from unmatched runs are treated as unavailable.
    """
    peaks = (balanced_peak_vram_bytes, maxmemory_peak_vram_bytes)
    if (all(type(peak) is int and peak > 0 for peak in peaks)
            and maxmemory_peak_vram_bytes * 2 <= balanced_peak_vram_bytes):
        return HALF_PEAK_MAXMEMORY_SLOWDOWN
    return DEFAULT_MAXMEMORY_SLOWDOWN


_PHYSICAL_BASELINE_TOLERANCE = 64 << 20
_FULL_REASONS = {"FRONTIER_EXHAUSTED", "GRAPH_EXHAUSTED"}


def guarded_candidate_peak(peaks, baseline, reference_baseline, *, free_snapshots=()):
    """Charge each device its observed idle drift before taking the busiest device."""
    drift = [abs(left - right) for left, right in zip(baseline, reference_baseline, strict=True)]
    if free_snapshots:
        spans = (max(values) - min(values) for values in zip(*free_snapshots, strict=True))
        drift = [max(extra, span) for extra, span in zip(drift, spans, strict=True)]
    return max(value + extra for value, extra in zip(peaks, drift, strict=True)), drift


def _covers_declared_ranks(report, count):
    world = report.get("world", count)
    plans = report.get("rank_plans")
    return (type(world) is int and world == count and count > 0
            and (plans is None or (isinstance(plans, (tuple, list)) and len(plans) == count
                                   and all(isinstance(plan, dict) and plan.get("world", count) == count
                                           for plan in plans))))


def _observed_memory(report):
    from .gpu_memory import physical_work_identity

    peaks = report.get("physical_peak_bytes_by_rank")
    devices = report.get("physical_devices_by_rank")
    baseline = report.get("physical_baseline_bytes_by_rank")
    if (not isinstance(peaks, (list, tuple)) or not peaks or
            not all(type(peak) is int and peak > 0 for peak in peaks)):
        return {}
    # Two equally truncated samples must not certify a memory saving.
    if not _covers_declared_ranks(report, len(peaks)):
        return {}
    if devices is not None and (not isinstance(devices, (list, tuple)) or len(devices) != len(peaks)):
        return {}
    if baseline is not None and (
        not isinstance(baseline, (list, tuple)) or len(baseline) != len(peaks) or
        any(type(value) is not int or not 0 <= value < peak for value, peak in zip(baseline, peaks))
    ):
        return {}
    work = report.get("physical_work_identity")
    # A time/resource stop can include an unfinished layer in the whole-run peak.
    if (not isinstance(work, dict) or work.get("result_contract") not in ("LAYER_COUNTS", "STATE_ARCHIVE")
            or not (report.get("status") == "COMPLETE" and report.get("reason") in _FULL_REASONS
                    or report.get("status") == "INCOMPLETE" and report.get("reason") == "PROFILE_LAYER_LIMIT")
            or work != physical_work_identity(work.get("graph_digest"), report,
                                              save_all_states=work.get("result_contract") == "STATE_ARCHIVE")):
        work = None
    return {
        "physical_peak_bytes_by_rank": list(peaks),
        "physical_peak_scope": report.get("physical_peak_scope"),
        "physical_devices_by_rank": None if devices is None else list(devices),
        "physical_baseline_bytes_by_rank": None if baseline is None else list(baseline),
        "physical_work_identity": work,
    }


def _compatible_memory(row, reference):
    peaks = row.get("physical_peak_bytes_by_rank")
    if not peaks or len(peaks) != len(reference["physical_peak_bytes_by_rank"]):
        return False
    devices = row.get("physical_devices_by_rank")
    scope = row.get("physical_peak_scope")
    work = row.get("physical_work_identity")
    if (not isinstance(scope, str) or not scope
            or not isinstance(devices, (list, tuple)) or len(devices) != len(peaks)
            or any(not isinstance(device, str) or not device for device in devices)
            or len(set(devices)) != len(devices) or not isinstance(work, dict) or not work
            or scope != reference.get("physical_peak_scope")
            or devices != reference.get("physical_devices_by_rank")
            or work != reference.get("physical_work_identity")):
        return False
    baseline = row.get("physical_baseline_bytes_by_rank")
    reference_baseline = reference.get("physical_baseline_bytes_by_rank")
    if baseline is None or reference_baseline is None:
        return False
    return all(abs(current - previous) <= _PHYSICAL_BASELINE_TOLERANCE
               for current, previous in zip(baseline, reference_baseline))


def _capacity_comparison(row, reference, timing):
    reference_peaks = reference.get("physical_peak_bytes_by_rank")
    if not reference_peaks or not _compatible_memory(row, reference):
        return None
    peaks = row["physical_peak_bytes_by_rank"]
    baseline = row["physical_baseline_bytes_by_rank"]
    reference_baseline = reference["physical_baseline_bytes_by_rank"]
    peak, _ = guarded_candidate_peak(peaks, baseline, reference_baseline)
    return peak, row[timing] / reference[timing], maxmemory_slowdown_limit(max(reference_peaks), peak)


def _production_observation(result, preset, *, coverage_only=False):
    """Use the actual execution and its own samples, never a pilot or an allocation estimate."""
    from math import isfinite
    from .gpu_memory import physical_work_identity

    report = getattr(result, "report", result)
    if not isinstance(report, dict):
        return None
    policy = report.get("session_policy")
    choice = report.get("execution_selection")
    peak = report.get("production_gpu_memory")
    identity = report.get("runtime_identity")
    world = report.get("world")
    seconds = report.get("bfs_seconds")
    if (not all(isinstance(row, dict) and row for row in (policy, choice, peak, identity))
            or policy.get("preset") != preset or not choice.get("selected")
            or type(world) is not int or world < 1
            or type(seconds) not in (int, float) or seconds <= 0 or not isfinite(seconds)
            or any(not identity.get(k) for k in ("native_sha256", "python_runtime_sha256", "cuda_library_sha256"))):
        return None
    recovery = report.get("capacity_recovery")
    ranks = report.get("segment_memory_by_rank")
    if not coverage_only and (
            (isinstance(recovery, dict) and recovery.get("mode") == "ARCHIVE_CHECKPOINT")
            or (isinstance(ranks, (list, tuple)) and any(
                isinstance(row, dict) and row.get("archive_restored_through_depth") is not None
                for row in ranks))
            or choice.get("production_prefix_confirmed") is not True
            or choice.get("production_geometry_confirmed") is not True
            or report.get("status") != "COMPLETE" or report.get("reason") not in _FULL_REASONS):
        return None
    archive = report.get("state_archive")
    contract = "STATE_ARCHIVE" if archive is not None else "LAYER_COUNTS"
    if choice.get("requested_result_contract") != contract:
        return None
    if archive is not None and (
            not isinstance(archive, dict)
            or (not coverage_only and choice.get("production_archive_prefix_confirmed") is not True)
            or archive.get("graph_digest") != report.get("graph_digest")
            or archive.get("layer_sizes") != report.get("layer_sizes")):
        return None
    work = physical_work_identity(report.get("graph_digest"), report, save_all_states=archive is not None)
    if not work or peak.get("error"):
        return None
    if "peak_bytes_by_rank" in peak:
        if type(peak.get("samples")) is not int or peak["samples"] < 3:
            return None
        fields = dict(physical_devices_by_rank=peak.get("pci_bus_ids_by_rank"),
                      physical_peak_scope=peak.get("scope"),
                      physical_peak_bytes_by_rank=peak["peak_bytes_by_rank"],
                      physical_baseline_bytes_by_rank=peak.get("baseline_bytes_by_rank"))
    else:
        fields = {k: v for k, v in peak.items() if k.startswith("physical_")}
    fields["physical_work_identity"] = work
    observed = _observed_memory(dict(report, **fields))
    if not observed or (not coverage_only and not _compatible_memory(observed, observed)):
        return None
    return dict(observed, seconds=seconds, runtime=identity, selected=choice["selected"])


def _coverage_environment(report, preset):
    """Bind a coverage claim to execution, independent of matched-pilot timing."""
    sample = _production_observation(report, preset, coverage_only=True)
    if not sample:
        return None
    world, sizes = report["world"], report["layer_sizes"]
    devices, scope = sample["physical_devices_by_rank"], sample["physical_peak_scope"]
    if (not devices or any(not isinstance(d, str) or not d.strip() for d in devices)
            or len(set(devices)) != world or not isinstance(scope, str) or not scope
            or sample["physical_baseline_bytes_by_rank"] is None or sizes[0] != 1):
        return None
    choice, policy = report["execution_selection"], report["session_policy"]
    if (not isinstance(sample["selected"], str) or not sample["selected"].strip()
            or report["production_gpu_memory"].get("measurement_window", "production_launch") != "production_launch"):
        return None
    archive = report.get("state_archive")
    if archive is not None and (archive.get("archive_status") != report["status"]
                                or archive.get("completed_through_depth") != len(sizes) - 1
                                or archive.get("world") != world):
        return None
    # An admission-only or restarted plan has no pilot geometry to replay.
    # Use the actual merged native rank plans, never the requested footprint.
    plans = report.get("rank_plans")
    if (choice.get("production_prefix_confirmed") is not True
            or choice.get("production_geometry_confirmed") is not True):
        if (not plans or not all(p.get("world") == world and p.get("generator_backend") == "cuda" for p in plans)
                or not report.get("states_sha256") or not policy.get("memory_backend")):
            return None
    if (choice.get("launch_memory_backend", policy.get("memory_backend")) != policy.get("memory_backend")
            or choice.get("launch_segment_strategy", report.get("segment_strategy")) != report.get("segment_strategy")):
        return None
    rows = report.get("segment_memory_by_rank")
    limits = (None,) * world
    if rows is not None:
        if (not isinstance(rows, (list, tuple)) or len(rows) != world
                or any(not isinstance(row, dict) or row.get("rank", rank) != rank for rank, row in enumerate(rows))):
            return None
        for row in rows:
            detail = row.get("resource_detail")
            if detail is not None and (not isinstance(detail, dict) or not isinstance(detail.get("reason"), str)):
                return None
        limits = tuple(row.get("capacity_limit_per_rank") for row in rows)
    if report.get("capacity_recovery") is not None or choice.get("status") == "CAPACITY_FALLBACK_UNVERIFIED":
        recovery = report.get("capacity_recovery")
        if not isinstance(recovery, dict) or not isinstance(recovery.get("attempts"), list) or not recovery["attempts"]:
            return None
        final = recovery["attempts"][-1]
        pilot_only = recovery.get("mode") == "PILOT_REPLAN"
        checkpoint = recovery.get("mode") == "ARCHIVE_CHECKPOINT"
        if checkpoint:
            # Imported layers establish coverage, never fresh generation speed.
            depth = recovery.get("archive_restored_through_depth")
            if (archive is None or type(depth) is not int or not 0 < depth < len(sizes)
                    or not isinstance(final, dict) or final.get("archive_restored_through_depth") != depth
                    or not rows or any(row.get("archive_restored_through_depth") != depth for row in rows)
                    or not any(isinstance(old, dict) and old.get("status") == "INCOMPLETE"
                               and old.get("capacity_stop") and old.get("archive_completed_through_depth") == depth
                               and old.get("completed_depth") == depth and old.get("states") == sum(sizes[:depth + 1])
                               for old in recovery["attempts"][:-1])):
                return None
        if pilot_only:
            stop = recovery.get("pilot_stop")
            if (not isinstance(stop, dict) or stop != choice.get("pilot_capacity_replan")
                    or choice.get("reused") or choice.get("status") != "CAPACITY_REPLANNED"
                    or stop.get("selected") != sample["selected"] or len(recovery["attempts"]) != 1):
                return None
        if (preset != "maxmemory" or recovery.get("status") != "COMPLETE"
                or not pilot_only and not checkpoint and recovery.get("mode") != "RESTART_FROM_SEED"
                or recovery.get("completed_depth") != len(sizes) - 1
                or recovery.get("selected", sample["selected"]) != sample["selected"]
                or not isinstance(final, dict) or final.get("candidate") != sample["selected"]
                or final.get("status") != "COMPLETE" or final.get("reason") != report["reason"]
                or final.get("completed_depth") != len(sizes) - 1 or final.get("states") != sum(sizes)):
            return None
    environment = (report["graph_digest"], choice["requested_result_contract"], sample["runtime"], devices, scope,
                   report.get("rank_hostnames"), report.get("profile_pressure_namespace"), report.get("devices"), limits)
    return environment, sample["physical_baseline_bytes_by_rank"]


def _capacity_completion(control, result):
    from .capacity_recovery import capacity_stop

    unknown = {"status": "UNVERIFIED"}
    if (not isinstance(result, dict) or result.get("status") != "COMPLETE"
            or result.get("reason") not in _FULL_REASONS):
        return unknown
    left = _coverage_environment(control, "balanced")
    right = _coverage_environment(result, "maxmemory")
    if not left or not right or left[0] != right[0]:
        return unknown
    drift = [abs(a - b) for a, b in zip(left[1], right[1])]
    sizes, complete = list(control["layer_sizes"]), list(result["layer_sizes"])
    if max(drift) > _PHYSICAL_BASELINE_TOLERANCE or complete[:len(sizes)] != sizes:
        return unknown
    stop = capacity_stop(control)
    if not stop:
        return unknown
    if stop != "LAYER_CAPACITY_LIMIT":
        for rank, row in enumerate(control["segment_memory_by_rank"]):
            detail = row.get("resource_detail")
            if detail is None:
                continue
            if (type(detail.get("completed_depth")) is not int or detail.get("rank", rank) != rank
                    or detail.get("target_depth", len(sizes)) != len(sizes)
                    or capacity_stop(dict(control, segment_memory_by_rank=[row])) != stop):
                return unknown
            if stop == "HASH_SERIES_LIMIT":
                series, limit = detail.get("series"), detail.get("limit")
                if (type(series) is not int or type(limit) is not int or not series > limit > 0
                        or row.get("hash_lookup_series_limit", limit) != limit):
                    return unknown
            elif stop in ("SEGMENT_MEMORY_BUDGET", "DESCRIPTOR_MEMORY_BUDGET"):
                requested, remaining, free, reserve = (detail.get(k) for k in (
                    "requested_bytes", "remaining_budget_bytes", "device_free_bytes", "reserve_bytes"))
                if (any(type(x) is not int or x < 0 for x in (requested, remaining, free, reserve))
                        or requested <= min(remaining, max(0, free - reserve))):
                    return unknown
    kind = {"HASH_SERIES_LIMIT": "HASH_LOOKUP_LIMIT", "SEGMENT_MEMORY_BUDGET": "VRAM_BUDGET",
            "DESCRIPTOR_MEMORY_BUDGET": "VRAM_BUDGET", "SEGMENT_CUDA_ALLOCATION": "CUDA_ALLOCATION",
            "DESCRIPTOR_CUDA_ALLOCATION": "CUDA_ALLOCATION", "LAYER_CAPACITY_LIMIT": "LAYER_LIMIT",
            "EXACT_HISTORY_DISK_LIMIT": "DISK_BUDGET", "EXACT_HISTORY_TMPFS_LIMIT": "TMPFS_BUDGET"}
    if stop not in kind:
        return unknown
    return dict(status="CONFIRMED_CAPACITY_COMPLETION", scope="MATCHED_PREFIX",
                graph_digest=control["graph_digest"], balanced_stop=stop, stop_kind=kind[stop],
                result_contract=control["execution_selection"]["requested_result_contract"],
                selected=[r["execution_selection"]["selected"] for r in (control, result)],
                matched_layer_sizes=sizes, balanced_completed_depth=len(sizes) - 1, balanced_states=sum(sizes),
                maxmemory_completed_depth=len(complete) - 1, maxmemory_states=sum(complete),
                baseline_drift_bytes_by_rank=drift, speed_status="UNVERIFIED", physical_peak_gain_status="UNVERIFIED")


def compare_preset_runs(balanced, maxmemory):
    """Compare production traversals on the same ordered devices.

    Pass session results or their reports. Pair runs on the same physical host
    and keep the resource limits fixed. A comparable pair measures performance
    only for this workload. If balanced stops at a verified capacity limit,
    compare completed layer counts only. The failed expansion and any restarts
    prevent a speed or peak-memory claim. Independent correctness checks remain separate.
    """
    unknown = {"status": "UNVERIFIED"}
    control = getattr(balanced, "report", balanced)
    if isinstance(control, dict) and control.get("status") == "INCOMPLETE":
        return _capacity_completion(control, getattr(maxmemory, "report", maxmemory))
    reference = _production_observation(balanced, "balanced")
    candidate = _production_observation(maxmemory, "maxmemory")
    if not reference or not candidate or reference["runtime"] != candidate["runtime"]:
        return unknown
    comparison = _capacity_comparison(candidate, reference, "seconds")
    if comparison is None:
        return unknown
    guarded, slowdown, limit = comparison
    reference_peak = max(reference["physical_peak_bytes_by_rank"])
    saved = reference_peak - guarded
    status = ("NO_MEMORY_GAIN" if saved <= 0 else
              "SLOWDOWN_EXCEEDED" if slowdown > limit else "MEASURED_MEMORY_GAIN")
    return dict(status=status, scope="FULL_BFS", work=reference["physical_work_identity"],
                selected=[reference["selected"], candidate["selected"]],
                balanced_peak_bytes_by_rank=reference["physical_peak_bytes_by_rank"],
                maxmemory_peak_bytes_by_rank=candidate["physical_peak_bytes_by_rank"],
                guarded_maxmemory_peak_bytes=guarded, guarded_bytes_saved=saved,
                native_slowdown=slowdown, slowdown_limit=limit)
