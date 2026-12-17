"""Choose a bounded RAM-backed path index before launch or on one exact restart."""

from pathlib import Path

from .host_memory import cold_history_inventory, mapped_hash_inventory
from .memory_admission import mapped_hash_index_available, mapped_hash_index_budget


_REPLAY = "mapped-index"
_PINNED = ("MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES", "MGBFS_SEGMENT_HASH_HOST_BYTES",
           "MGBFS_SEGMENT_MAX_RANK_STATES", "MGBFS_SEGMENT_TEST_MAX_LOOKUP_SERIES")


def window_root(root, receipt):
    # No rename/copy or partially replaced rank directory. Both generations
    # belong to the query's temporary directory until the writer is done.
    if receipt.get("path_capacity_recovery", {}).get("selected_attempt") == 1:
        return Path(root) / _REPLAY
    return root


def _observation(native, env, output, window, remaining):
    from .launch import _native_key_info

    seconds = remaining()
    if seconds is not None and seconds <= 0:
        return {"blocked": "WORK_DEADLINE"}
    if any(key in env for key in _PINNED):
        return {"blocked": "EXPLICIT_PATH_LIMIT"}
    if not mapped_hash_index_available(_native_key_info(native, env), env, save_all_states=False):
        return {"blocked": "MAPPED_INDEX_UNAVAILABLE"}
    host = mapped_hash_inventory()
    if host is None:
        return {"blocked": "RAM_UNVERIFIED"}
    row = {"host": host}
    if window is not None:
        disk = cold_history_inventory(output)
        if not disk or disk["node"] != host[0]:
            return {"blocked": "LINEAGE_VOLUME_UNVERIFIED"}
        row["disk_bytes"] = disk["disk_bytes"]
    row["remaining"] = remaining()
    return row


def _proposal(rows, window, first, bidirectional):
    for row in rows:
        if row.get("blocked"):
            return {"blocked": row["blocked"]}
    # One limit per arena. A bidirectional query keeps both sides live.
    budget = mapped_hash_index_budget([row["host"] for row in rows]) // (2 if bidirectional else 1)
    if not budget:
        return {"blocked": "RAM_BUDGET"}
    seconds = min((row["remaining"] for row in rows if row["remaining"] is not None), default=None)
    if seconds is not None and seconds <= 0:
        return {"blocked": "WORK_DEADLINE"}
    if window is not None:
        # Even distinct mounts may share one volume. The first CSR stays
        # readable throughout the retry. Leave half the observed space free.
        reserved = max(item["lineage_peak_bytes"] for item in first["ranks"])
        disk = min(row["disk_bytes"] for row in rows) // (2 * len(rows))
        quota = min(disk, window["disk_budget"] - reserved)
        if quota <= 0 or quota < reserved:
            return {"blocked": "LINEAGE_RESTART_BUDGET"}
        window = dict(window, disk_budget=quota)
    return {"seconds": seconds, "window": window, "env": {
        "MGBFS_SEGMENT_HASH_HOST_BYTES": str(budget), "MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES": "0",
    }}


def _attempt(result):
    attempt = {key: result[key] for key in (
        "status", "stop_reason", "native_path_admission", "d_min", "search_confirmed_through_depth",
        "native_search_depths", "graph_completed_through_depth", "production_gpu_memory",
    ) if key in result}
    if "ranks" in result:
        attempt["lineage_peak_bytes_by_rank"] = [rank["lineage_peak_bytes"] for rank in result["ranks"]]
    return attempt


def _cold_restart_risk(inventory):
    """A stopped packet epoch may retire NCCL. Assess the cold reserve at today's free bytes."""
    ranks = []
    for rank, item in enumerate(inventory):
        free = item.get("free_bytes")
        warm = item.get("additional_reserve_bytes")
        cold = item.get("cold_additional_reserve_bytes")
        if (item.get("nccl_warmed") is not True
                or not all(type(v) is int and v >= 0 for v in (free, warm, cold))
                or free <= warm or cold <= warm):
            return None
        ranks.append(dict(rank=rank, free_bytes=free, warm_reserve_bytes=warm, cold_reserve_bytes=cold,
                          warm_headroom_bytes=free - warm, cold_reserve_shortfall_bytes=max(0, cold - free)))
    return ranks if any(row["cold_reserve_shortfall_bytes"] for row in ranks) else None


def preselect_path_index(inventory, *, native, env, bidirectional, remaining, world, rank=0, store=None):
    """Agree on one initial placement before live graph admission, without retrying a cold job."""
    if store is None:
        risk = _cold_restart_risk(inventory)
    else:
        if rank == 0:
            store.put("path-initial/risk", _cold_restart_risk(inventory))
        risk = store.get("path-initial/risk")
    if risk is None:
        return None
    # A first launch has no retained CSR. Keep its original window contract,
    # including disk admission, and charge the bounded index to shared RAM.
    observation = _observation(native, env, None, None, remaining)
    if store is None:
        plan = _proposal([observation] * world, None, None, bidirectional)
    else:
        store.put(f"path-initial/observation/{rank}", observation)
        if rank == 0:
            rows = [store.get(f"path-initial/observation/{i}") for i in range(world)]
            store.put("path-initial/plan", _proposal(rows, None, None, bidirectional))
        plan = store.get("path-initial/plan")
    if "blocked" in plan:
        return None
    return dict(plan, ranks=risk, arenas_per_rank=2 if bidirectional else 1)


def record_initial_path_index(result, placement):
    """Report requested limits, not the number of snapshots the device actually created."""
    attempt = _attempt(result)
    budget = int(placement["env"]["MGBFS_SEGMENT_HASH_HOST_BYTES"])
    attempt["requested_hash_host_bytes_per_arena"] = budget
    history = dict(mode="PRESELECT_MAPPED_INDEX", reason="COLD_RESTART_RESERVE_RISK",
                   ranks=placement["ranks"], requested_hash_host_bytes_per_rank=budget * placement["arenas_per_rank"],
                   attempts=[attempt], selected_attempt=0)
    return dict(result, path_capacity_recovery=history)


def _prefer_replay(first, second, window, target_count, generator_count):
    from .path_search import _validate_native_nearest_receipt

    if second.get("native_path_admission"):
        return False
    for key in ("native_storage", "native_exchange", "native_state_bytes"):
        if second.get(key) != first.get(key):
            raise RuntimeError("PATH_CAPACITY_REPLAY_CONTRACT")
    if window is None:
        status, distance, _, _, _, depth = _validate_native_nearest_receipt(second, target_count, generator_count)
        confirmed = first["search_confirmed_through_depth"]
        if distance is not None and distance <= confirmed:
            raise RuntimeError("PATH_CAPACITY_REPLAY_DISTANCE")
        return status in ("COMPLETE", "UNREACHABLE") or distance is not None or (
            depth is not None and depth > confirmed)

    # The owner cuts can change at live admission. Compare global counts on
    # every overlapping layer, not rank-local row addresses or their order.
    def layers(result, side):
        rows = [item["layer_rows"] if side is None else item["side_layer_rows"][side]
                for item in result["ranks"]]
        return [sum(layer) for layer in zip(*rows, strict=True)]

    if len(first["ranks"]) != len(second["ranks"]):
        raise RuntimeError("PATH_CAPACITY_REPLAY_RANKS")
    for side in ((0, 1) if "min_length" in window else (None,)):
        old, new = layers(first, side), layers(second, side)
        overlap = min(len(old), len(new))
        if old[:overlap] != new[:overlap]:
            raise RuntimeError("PATH_CAPACITY_REPLAY_LAYERS")
    depth = second["graph_completed_through_depth"]
    return depth is not None and (depth > first["graph_completed_through_depth"]
                                  or second["status"] == "COMPLETE" and depth == first["graph_completed_through_depth"])


def recover_path(first, *, native, env, output, window, world, bidirectional, target_count,
                 generator_count, remaining, launch, window_d_min=None, rank=0, store=None):
    """Return a single complete generation of search evidence, never a splice."""
    from .path_search import _validate_native_nearest_receipt

    if (first.get("status") != "INCOMPLETE" or first.get("stop_reason") != "CUDA_MEMORY"
            or first.get("native_path_admission")):
        return first
    history = {"mode": "RESTART_FROM_SEED", "attempts": [_attempt(first)], "selected_attempt": 0}

    def blocked(reason):
        return dict(first, path_capacity_recovery=dict(history, blocked=reason))

    nearest = window is None
    expected = "SEGMENTED_BATCH_HASH" if nearest else "SEGMENTED_LAYER_BATCH_HASH"
    if (first.get("native_storage") != expected or first.get("native_exchange") != "COMPACT_PACKET"
            or world < 2):
        return blocked("PATH_STORAGE_UNSUPPORTED")
    if nearest:
        _, distance, _, _, _, depth = _validate_native_nearest_receipt(first, target_count, generator_count)
        if distance is not None or depth is None:
            return blocked("NO_UNRESOLVED_COMMITTED_PREFIX")
    else:
        depth = first.get("graph_completed_through_depth")
        if depth is None or len(first["ranks"]) != world:
            return blocked("NO_COMMITTED_CSR")
        # Only the bidirectional CSR carries min_length on the native wire.
        # Before the nearest proof's d_min a forward CSR has no words to emit.
        # With no proof, keep the remaining time for the first generation.
        first_length = window.get("min_length", window_d_min)
        if remaining() is not None and (
            type(first_length) is not int or not depth < first_length <= window["max_length"]
        ):
            return blocked("PRESERVE_WINDOW_OUTPUT_DEADLINE")
    observation = _observation(native, env, output, window, remaining)
    if store is None:
        plan = _proposal([observation] * world, window, first, bidirectional)
    else:
        # All ranks enter from the same merged receipt. One node's RAM or
        # disk refusal prevents every rank from entering the next collective.
        store.put(f"path-replan/observation/{rank}", observation)
        if rank == 0:
            rows = [store.get(f"path-replan/observation/{i}") for i in range(world)]
            store.put("path-replan/plan", _proposal(rows, window, first, bidirectional))
        plan = store.get("path-replan/plan")
    if "blocked" in plan:
        return blocked(plan["blocked"])
    replay = launch(Path(output) / _REPLAY, plan)
    if replay is None:
        return blocked("WORK_DEADLINE")
    attempt = _attempt(replay)
    attempt["requested_hash_host_bytes_per_arena"] = int(plan["env"]["MGBFS_SEGMENT_HASH_HOST_BYTES"])
    history["attempts"].append(attempt)
    if not nearest:
        attempt["lineage_rank_budget_bytes"] = plan["window"]["disk_budget"]
        history["lineage_peak_upper_bound_bytes"] = sum(
            sum(row["lineage_peak_bytes_by_rank"]) for row in history["attempts"])
    use_replay = _prefer_replay(first, replay, window, target_count, generator_count)
    history["selected_attempt"] = int(use_replay)
    return dict(replay if use_replay else first, path_capacity_recovery=history)
