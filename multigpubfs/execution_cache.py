"""Admission rules shared by local and external execution profiles."""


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
