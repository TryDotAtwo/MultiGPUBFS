"""Bounded, exact production restarts after a committed memory stop."""

from pathlib import Path
import tempfile
import time


_ALLOCATION_STOPS = {
    "cuda_allocation": "SEGMENT_CUDA_ALLOCATION",
    "descriptor_budget": "DESCRIPTOR_MEMORY_BUDGET",
    "descriptor_cuda_allocation": "DESCRIPTOR_CUDA_ALLOCATION",
}


def capacity_stop(report):
    """An ordinary failure, cancellation or an uncommitted layer is never retry evidence."""
    if not isinstance(report, dict) or report.get("status") != "INCOMPLETE":
        return None
    sizes = report.get("layer_sizes")
    if (not isinstance(sizes, (list, tuple)) or not sizes or sizes[0] != 1
            or any(type(n) is not int or n < 1 for n in sizes)):
        return None
    reason = report.get("reason")
    if reason == "LAYER_CAPACITY_LIMIT":
        return reason
    if reason != "RESOURCE_10":
        return None
    from .execution_selection import _COLD_STORAGE_LIMITS, _HASH_CAPACITY_STOPS

    for row in report.get("segment_memory_by_rank") or ():
        detail = row.get("resource_detail") if isinstance(row, dict) else None
        if not isinstance(detail, dict) or detail.get("completed_depth") != len(sizes) - 1:
            continue
        if detail.get("reason") in _HASH_CAPACITY_STOPS:
            return _HASH_CAPACITY_STOPS[detail["reason"]]
        if detail.get("reason") in _ALLOCATION_STOPS:
            return _ALLOCATION_STOPS[detail["reason"]]
        if detail.get("detail") in _COLD_STORAGE_LIMITS.values():
            return detail["detail"]
    return None


def _storage(key, arm):
    from .memory_admission import COLD_HISTORY_MEDIA

    mem = arm.memory
    worker = mem.workers
    if key in COLD_HISTORY_MEDIA:
        return ("cold", COLD_HISTORY_MEDIA[key])
    if mem.backend == "permutation_bitmap":
        layout = mem.launch_options.get("bitmap_owner_layout")
        return ("bitmap", arm.rank_domain, worker.dense_color_bits or "3",
                mem.launch_options.get("bitmap_frontier"), str(layout))
    # Generation, transport and peer filtering alone do not increase capacity.
    return ("hash", arm.preset, mem.strategy, worker.affine_packed,
            bool(mem.launch_options.get("resident_alphabet8")), worker.hash_index_host_bytes,
            worker.hash_index_vram_bytes, worker.hash_full_history)


def recovery_candidates(selected, configs, admitted, execution, *, save_all_states=False, stop=None):
    """Try one exact, supported plan per distinct storage arrangement."""
    from .execution_selection import admission_only_execution_eligible

    if selected not in configs:
        return []
    seen = {_storage(selected, configs[selected])}
    measured = {}
    for row in (execution or {}).get("attempts", ()):
        key = row.get("candidate")
        if key in configs and row.get("capacity_stop"):
            seen.add(_storage(key, configs[key]))
        if row.get("scope") == "FULL_BFS" and not row.get("comparison_excluded"):
            measured[key] = row.get("native_seconds") or float("inf")

    def priority(key):
        arm = configs[key]
        storage = _storage(key, arm)
        kind = storage[0]
        if key in measured:
            return (0, measured[key])
        if kind == "bitmap":
            return (1, (arm.rank_domain or 2**64) * int(arm.memory.workers.dense_color_bits or 3))
        if kind == "cold":
            return (6, int(storage[1] == "disk"))
        if stop == "HASH_SERIES_LIMIT" and arm.memory.strategy != configs[selected].memory.strategy:
            # Moving an index to host memory does not change its series bound.
            # First try a genuinely different lookup with full key comparison.
            return (2, int(arm.preset != "maxmemory"))
        if arm.memory.workers.affine_packed or arm.memory.workers.hash_index_host_bytes not in (None, "0"):
            return (3, 0)
        return (4, int(arm.preset != "maxmemory"))

    usable = [k for k, arm in configs.items() if k != selected and admitted.get(k) is True
              and arm.memory.backend in {"segmented24", "permutation_bitmap"}
              and admission_only_execution_eligible(k)]
    result = []
    for key in sorted(usable, key=priority):
        arm = configs[key]
        placement = _storage(key, arm)
        if placement in seen:
            continue
        if save_all_states and arm.memory.workers.cold_history is not None:
            if arm.memory.workers.cold_history.archive_disk_bytes is None:
                continue
        seen.add(placement)
        result.append(key)
    return result


def check_overlap(previous, current):
    a, b = previous["layer_sizes"], current["layer_sizes"]
    n = min(len(a), len(b))
    if (not n or list(a[:n]) != list(b[:n]) or current.get("graph_digest") != previous.get("graph_digest")
            or current.get("status") == "COMPLETE" and len(b) < len(a)
            or previous.get("status") == "COMPLETE" and len(a) < len(b)):
        raise RuntimeError("CAPACITY_RECOVERY_PREFIX_MISMATCH")


def recovery_selection(previous, key, arm):
    from .memory_admission import bind_traversal_recipe

    fresh = {k: previous[k] for k in ("cpu_prefix", "candidates", "excluded", "attempts", "seconds")
             if k in previous}
    fresh.update(status="CAPACITY_FALLBACK_UNVERIFIED", selected=key,
                 speed_status="UNVERIFIED", public_balanced_slowdown_status="UNVERIFIED",
                 launch_memory_preset=arm.preset, launch_memory_backend=arm.memory.backend,
                 launch_segment_strategy=arm.memory.strategy)
    bind_traversal_recipe(fresh, key, arm)
    return fresh


def attempt_record(key, report):
    sizes = report.get("layer_sizes") or ()
    return dict(candidate=key, status=report.get("status"), reason=report.get("reason"),
                capacity_stop=capacity_stop(report), completed_depth=len(sizes)-1,
                states=sum(sizes), native_seconds=report.get("bfs_seconds"))


def annotate_recovery(report, attempts):
    """Keep the public capacity result separate from timing and pilot evidence."""
    receipt = dict(status="COMPLETE" if report["status"] == "COMPLETE" else "INCOMPLETE",
                   mode="RESTART_FROM_SEED", attempts=list(attempts), speed_status="UNVERIFIED",
                   completed_depth=len(report["layer_sizes"]) - 1)
    report["capacity_recovery"] = receipt
    return receipt


def local_recovery(output, report, execution, configs, admitted, launch, *, deadline, save_all_states):
    """Only replace a sealed run after the replacement supplies at least as much coverage."""
    from .execution_selection import EXECUTION_MEMORY_REFUSALS
    from .process_control import NativeGraphAdmissionError

    first = key = execution["selected"]
    attempts = [attempt_record(key, report)]
    plan = execution
    output = Path(output)
    for candidate in recovery_candidates(first, configs, admitted, execution,
                                         save_all_states=save_all_states, stop=capacity_stop(report)):
        remaining = 0 if deadline is None else int(deadline - time.perf_counter())
        if deadline is not None and remaining <= 0:
            break
        arm = configs[candidate]
        with tempfile.TemporaryDirectory(prefix=".mgbfs-recovery-", dir=output.parent) as directory:
            trial = Path(directory) / "trial"
            try:
                result = launch(arm, trial, remaining)
            except NativeGraphAdmissionError as exc:
                if exc.native_code not in EXECUTION_MEMORY_REFUSALS:
                    raise
                if trial.exists() and (exc.drained_rank_output != trial.absolute()
                                       or (trial / "report.json").exists()):
                    raise
                attempts.append(dict(candidate=candidate, status="REFUSED", reason=exc.native_code))
                continue
            check_overlap(report, result)
            attempts.append(attempt_record(candidate, result))
            if len(result["layer_sizes"]) > len(report["layer_sizes"]) or result["status"] == "COMPLETE":
                if save_all_states and not result.get("state_archive"):
                    raise RuntimeError("CAPACITY_RECOVERY_MISSING_ARCHIVE")
                old = output.with_name(trial.parent.name + "-previous")
                output.rename(old)
                try:
                    trial.rename(output)
                except BaseException:
                    old.rename(output)
                    raise
                old.rename(trial)
                key, report = candidate, result
                plan = recovery_selection(execution, key, arm)
            if not capacity_stop(result):
                break
    annotate_recovery(report, attempts)["selected"] = key
    return report, plan
