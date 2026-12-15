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
    peak = max(peaks) if baseline is None else max(
        value + abs(idle - ref_idle) for value, idle, ref_idle in zip(peaks, baseline, reference_baseline)
    )
    return peak, row[timing] / reference[timing], maxmemory_slowdown_limit(max(reference_peaks), peak)


def _production_observation(result, preset):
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
            or choice.get("production_prefix_confirmed") is not True
            or choice.get("production_geometry_confirmed") is not True
            or type(world) is not int or world < 1
            or report.get("status") != "COMPLETE" or report.get("reason") not in _FULL_REASONS
            or type(seconds) not in (int, float) or seconds <= 0 or not isfinite(seconds)
            or any(not identity.get(k) for k in ("native_sha256", "python_runtime_sha256", "cuda_library_sha256"))):
        return None
    archive = report.get("state_archive")
    contract = "STATE_ARCHIVE" if archive is not None else "LAYER_COUNTS"
    if choice.get("requested_result_contract") != contract:
        return None
    if archive is not None and (
            not isinstance(archive, dict) or choice.get("production_archive_prefix_confirmed") is not True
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
    if not observed or not _compatible_memory(observed, observed):
        return None
    return dict(observed, seconds=seconds, runtime=identity, selected=choice["selected"])


def compare_preset_runs(balanced, maxmemory):
    """Compare two actual complete native traversals on the same ordered devices.

    Pass session results or their reports. Pair runs on the same physical host
    and keep the resource limits fixed. A comparable pair measures performance
    only for this workload. Independent correctness checks remain separate.
    """
    unknown = {"status": "UNVERIFIED"}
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
