"""Plan the path index and tighten packet queues on a resource restart."""

from math import isqrt
from pathlib import Path

from .host_memory import cold_history_inventory, mapped_hash_inventory
from .memory_admission import mapped_hash_index_available, mapped_hash_index_budget


_REPLAY = "mapped-index"
_QUEUE_REPLAY = "queue-only"
_FLOOR = "packet-floor"
_MAPPED_FLOOR = "packet-mapped-floor"
_DEVICE_FLOOR = "packet-device-floor"
_GROWN_FLOOR = "packet-grown-floor"
_DEVICE_PARENTS = "device-parents"
_SHRUNK = "packet-reduced"
_PRESEED = "REPLAN_BEFORE_SEED"
DRAINED_PATH_CODES = frozenset(("SEGMENTED_BATCH_ROUTE_ADMISSION", "SEGMENTED_LANE_ADMISSION_FAILED"))
_QUEUE_CAP = "MGBFS_SEGMENT_QUEUE_CAP"
_PARENT_HOST = "MGBFS_PATH_PARENT_HOST_BYTES"
_PINNED = (_PARENT_HOST, "MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES", "MGBFS_SEGMENT_HASH_HOST_BYTES",
           "MGBFS_SEGMENT_MAX_RANK_STATES", "MGBFS_SEGMENT_TEST_MAX_LOOKUP_SERIES")


def _occupied(path):
    # A dangling symlink or inaccessible location cannot be reused safely.
    try:
        Path(path).lstat()
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return True


def _directory_choices(root, name):
    """Bit 0 permits the usual name, bit 1 a fresh sibling. Never reuse a directory."""
    import os
    import stat

    path = Path(root) / name
    try:
        info = path.lstat()
    except FileNotFoundError:
        choices = 1
    except OSError:
        return 0
    else:
        if not stat.S_ISDIR(info.st_mode) or getattr(info, "st_reparse_tag", 0):
            return 0
        try:
            with os.scandir(path) as entries:
                if next(entries, None) is not None:
                    return 0
        except OSError:
            return 0
        choices = 0
    if not _occupied(Path(root) / (name + "-fresh")):
        choices |= 2
    return choices


def _common_directory(choices):
    mask = 3
    for choice in choices:
        mask &= choice
    return "" if mask & 1 else "-fresh" if mask & 2 else None


def _packet_directory(trial, rows, generators, mapped, *, envelope=False):
    if rows == generators:
        return _DEVICE_FLOOR if mapped else _MAPPED_FLOOR
    if envelope:
        # The preceding measured-to-floor interval was already split.
        return _FLOOR
    return _SHRUNK if trial == 0 and rows // 2 >= 32 * generators else _FLOOR


def drained_path_refusal(code, world, window):
    """For the supervisor after unanimous rank retirement before the first layer."""
    from .path_search import _path_preflight_stop

    if code not in DRAINED_PATH_CODES or type(world) is not int or world < 2:
        raise ValueError("PATH_CAPACITY_REFUSAL_SCOPE")
    receipt = _path_preflight_stop(code, world, window)
    receipt["native_path_admission"].update(
        launched=True, retired_ranks=world, native_phase="segmented-host-memory",
    )
    return receipt


def window_root(root, receipt):
    # No rename/copy or partially replaced rank directory. Both generations
    # belong to the query's temporary directory until the writer is done.
    history = receipt.get("path_capacity_recovery", {})
    # A refused graph plan normally leaves the original location available.
    # A local communication rehearsal may already have used its evidence path.
    if type(history.get("selected_attempt")) is int and history["selected_attempt"] >= 2:
        name = history.get("selected_directory", _FLOOR)
        if not any(name in (base, base + "-fresh")
                   for base in (_SHRUNK, _FLOOR, _MAPPED_FLOOR, _DEVICE_FLOOR, _GROWN_FLOOR)):
            raise RuntimeError("PATH_CAPACITY_REPLAY_DIRECTORY")
        return Path(root) / name
    if history.get("selected_attempt") == 1:
        directory = _QUEUE_REPLAY if history.get("replay_plan") == "QUEUE_ONLY" else _REPLAY
        if history.get("replay_directory") == directory + "-fresh":
            directory += "-fresh"
        if history.get("mode") != _PRESEED or history.get("replay_directory") == directory:
            return Path(root) / directory
    return root


def _observation(native, env, output, window, remaining, generator_count):
    from .launch import _MAXMEMORY_QUEUE_ROWS, _native_key_info

    seconds = remaining()
    if seconds is not None and seconds <= 0:
        return {"blocked": "WORK_DEADLINE"}
    if any(key in env for key in _PINNED):
        return {"blocked": "EXPLICIT_PATH_LIMIT"}
    # Missing host evidence rules out a mapped index. The unchanged device
    # index can still use a strictly smaller packet after a resource stop.
    capabilities = _native_key_info(native, env)
    row = {"parent_host": capabilities.get("path_parent_host_v1") is True,
           "native_queue_envelope": capabilities.get("path_queue_envelope_v1") is True}
    if not mapped_hash_index_available(capabilities, env, save_all_states=False):
        row["mapped_index_blocked"] = "MAPPED_INDEX_UNAVAILABLE"
    else:
        row["host"] = mapped_hash_inventory()
        if row["host"] is None:
            row["mapped_index_blocked"] = "RAM_UNVERIFIED"
    # Raw path packets keep original action labels, including duplicates
    # and loops. Size for a whole parent even if every child has one owner.
    # The native allocator applies min(admitted_rows, cap) before allocating
    # the producer, TX/RX slots, route scratch and owner tile.
    queue_cap = None
    if (_QUEUE_CAP not in env and "MGBFS_SEGMENT_TEST_QUEUE_CAP" not in env
            and type(generator_count) is int and 0 < generator_count < 0x7fff_ffff):
        queue_cap = (generator_count if row["native_queue_envelope"]
                     else max(_MAXMEMORY_QUEUE_ROWS, generator_count))
    row["queue_cap"] = queue_cap
    if window is not None:
        disk = cold_history_inventory(output)
        if not disk or (row.get("host") is not None and disk["node"] != row["host"][0]):
            return {"blocked": "LINEAGE_VOLUME_UNVERIFIED"}
        row["disk_bytes"] = disk["disk_bytes"]
    row["remaining"] = remaining()
    return row


def _packet_geometry(config, env, world, generators):
    """The agreed raw packet layout. This is not a count of bytes touched."""
    plan = config.get("plan") if isinstance(config, dict) else None
    if (not isinstance(plan, dict) or type(world) is not int or not 2 <= world <= 128
            or type(generators) is not int or generators <= 0 or plan.get("world") != world
            or plan.get("compact_transport") is not True or plan.get("compact_packet_slots") != 3
            or plan.get("compact_receive_slots") != 3 or "MGBFS_SEGMENT_TEST_QUEUE_CAP" in env):
        return None
    batch, rows = plan.get("batch"), plan.get("queue_capacity")
    if type(batch) is not int or type(rows) is not int or not 0 < batch * generators < 1 << 31:
        return None
    # generic_distributed_memory sizes one recipient across all shards.
    # Paths retain every original label. Only the producer rounds down to
    # whole parents, not the packet. arena.rs applies min(plan, env cap).
    if rows != max(generators, (batch * generators + world - 1) // world):
        return None
    cap = min(rows, int(env.get(_QUEUE_CAP, rows)))
    # PacketRuntime::new sizes the producer independently of TX and RX.
    # Route scratch admission may further lower the number of active parents.
    row_budget = min(cap * min(world, 4), 0x7fff_fffe)
    parents = min(batch, max(1, row_budget // generators))
    geometry = dict(world=world, generators=generators, planned_batch_parents=batch,
                    planned_queue_rows=rows, admitted_queue_rows=cap,
                    producer_capacity_rows=parents * generators,
                    tx_slots=plan["compact_packet_slots"], rx_slots=plan["compact_receive_slots"],
                    route_lookahead=plan.get("compact_route_lookahead", False))
    for key in ("elements", "state_bytes", "shards"):
        if key in plan:
            geometry[key] = plan[key]
    for key in ("additional_reserve_bytes", "path_workspace_bytes", "shared_path_queue_bytes"):
        if key in config:
            geometry[key] = config[key]
    for section, key, field in (
        ("rank_plans", "device_bytes", "plan_device_bytes_by_rank"),
        ("rank_plans", "capacity", "plan_capacity_by_rank"),
        ("inventory", "free_bytes", "free_bytes_by_rank"),
    ):
        entries = config.get(section)
        if isinstance(entries, list) and len(entries) == world and all(
            isinstance(entry, dict) and type(entry.get(key)) is int for entry in entries
        ):
            geometry[field] = [entry[key] for entry in entries]
    note = config.get("path_queue_admission")
    if note is not None:
        if (not isinstance(note, dict) or note.get("method") != "SEGMENTED_PATH_RESOURCE_ENVELOPE_V1"
                or note.get("scope") != "PLAN_ONLY" or note.get("batch") != batch
                or note.get("queue_rows") != rows or note.get("producer_rows") != parents * generators):
            raise RuntimeError("PATH_QUEUE_ADMISSION_MISMATCH")
        geometry["queue_admission"] = note
    return geometry


def with_path_packet_geometry(receipt, config, env, generators):
    """Attach only after the workers agree, before publishing the result."""
    if (env.get("MGBFS_GENERIC_PATH_MAXMEMORY") != "1"
            or receipt.get("native_storage") not in ("SEGMENTED_BATCH_HASH", "SEGMENTED_LAYER_BATCH_HASH")
            or receipt.get("native_exchange") != "COMPACT_PACKET"):
        return receipt
    geometry = _packet_geometry(config, env, config["plan"].get("world"), generators)
    return receipt if geometry is None else dict(receipt, path_packet_plan=geometry)


def _admitted_packet_rows(output, env, world, generators, first):
    """A drained worker may have reached queue setup without a path receipt."""
    from .metadata_io import read_json

    geometry = first.get("path_packet_plan")
    if geometry is None:
        try:
            config = read_json(Path(output) / "launch.json")
        except (OSError, ValueError):
            return None
        geometry = _packet_geometry(config, env, world, generators)
    if (not isinstance(geometry, dict) or geometry.get("world") != world
            or geometry.get("generators") != generators or type(geometry.get("admitted_queue_rows")) is not int):
        return None
    return geometry["admitted_queue_rows"]


def _envelope_retry(output, env, world, generators, first, before_launch):
    """The set of distinct smaller packet ceilings is [generators, previous - 1]."""
    if before_launch:
        # Without a launched packet there is no observed upper endpoint.
        return {"cap": generators}
    previous = _admitted_packet_rows(output, env, world, generators, first)
    if previous is None or previous < generators:
        return {"blocked": "PACKET_PLAN_UNVERIFIED"}
    if previous == generators:
        return {"blocked": "NO_DISTINCT_PACKET_PLAN", "previous_queue_rows": previous}
    # With no fitted latency or success curve, minimize the worst relative
    # distance to an unknown ceiling: max(c / low, high / c). The optimum
    # straddles sqrt(low * high). Compare the two integer losses exactly.
    product = generators * (previous - 1)
    k = isqrt(product)
    cap = k + int(k * (k + 1) < product)
    return {"cap": cap, "previous_queue_rows": previous}


def _normal_packet_rows(world, generators):
    # Legacy CLI without path_queue_envelope_v1 caps implicit parent batches at 8192.
    return max(generators, (8192 * generators + world - 1) // world)


def _queue_only_retry(output, env, world, generators, first, cap):
    refusal = first.get("native_path_admission")
    if refusal and refusal.get("launched") is False:
        # No workers ran. Tighten the automatic ceiling without claiming
        # that the original request allocated any particular packet.
        ceiling = _normal_packet_rows(world, generators)
        return {"cap": min(cap, max(generators, ceiling // 2))}
    previous = _admitted_packet_rows(output, env, world, generators, first)
    if previous is None:
        return {"blocked": "PACKET_PLAN_UNVERIFIED"}
    if previous <= generators:
        return {"blocked": "NO_DISTINCT_PACKET_PLAN", "previous_queue_rows": previous}
    if cap >= previous:
        cap = max(generators, previous // 2)
    return {"cap": cap, "previous_queue_rows": previous}


def _retained_lineage(root, receipt):
    """Charge committed files and any unremoved spill after the worker retired."""
    import os

    peak = receipt["lineage_peak_bytes"]
    committed = receipt.get("lineage_bytes")
    verified = type(committed) is int and receipt["lineage_csr_bytes"] <= committed <= peak
    # Native rank output is flat except for per-layer CSR directories.
    # Count logical file lengths, as in native Lineage. Never read the edges.
    total = 0
    pending = [root]
    try:
        if root.is_symlink():
            return max(peak, total)
        while pending:
            path = pending.pop()
            with os.scandir(path) as entries:
                for entry in entries:
                    if entry.is_file(follow_symlinks=False):
                        if path != root or entry.name != "path.json":
                            total += entry.stat(follow_symlinks=False).st_size
                    elif path == root and entry.is_dir(follow_symlinks=False):
                        pending.append(entry.path)
                    else:
                        return max(peak, total)
    except OSError:
        return max(peak, total)
    # Spill files can outlive the worker's accounting. An observed excess
    # always counts, even for an older worker without a committed byte count.
    return total if verified and total >= committed else max(peak, total)


def _lineage_replay_floor(receipt, charges):
    """Estimate space to reproduce the selected prefix, excluding retired spill."""
    floor = 0
    for row, charge in zip(receipt["ranks"], charges, strict=True):
        committed = row.get("lineage_bytes")
        if type(committed) is not int or not row.get("lineage_csr_bytes", 0) <= committed <= charge:
            committed = charge
        floor = max(floor, committed)
    return floor


def _arena_budget(hosts, bidirectional, *, include_parents=False):
    if any(host is None for host in hosts):
        return 0
    # The index snapshot is bounded independently. Parent links grow with
    # every retained row, so use the rest of the same node allowance.
    available = (mapped_hash_index_budget(hosts, ceiling=(1 << 63) - 1)
                 if include_parents else mapped_hash_index_budget(hosts))
    return available // (2 if bidirectional else 1)


def _proposal(rows, window, first, bidirectional):
    for row in rows:
        if row.get("blocked"):
            return {"blocked": row["blocked"]}
    if len({row.get("native_queue_envelope", False) for row in rows}) != 1:
        return {"blocked": "PATH_QUEUE_ABI_MISMATCH"}
    seconds = min((row["remaining"] for row in rows if row["remaining"] is not None), default=None)
    if seconds is not None and seconds <= 0:
        return {"blocked": "WORK_DEADLINE"}
    # One limit per arena. A bidirectional query keeps both sides live.
    mapped_reason = next((row["mapped_index_blocked"] for row in rows if row.get("mapped_index_blocked")), None)
    # A missing capability on any rank outranks transient RAM evidence.
    if any(row.get("mapped_index_blocked") == "MAPPED_INDEX_UNAVAILABLE" for row in rows):
        mapped_reason = "MAPPED_INDEX_UNAVAILABLE"
    if not mapped_reason:
        budget = _arena_budget([row["host"] for row in rows], bidirectional)
        if not budget:
            mapped_reason = "RAM_BUDGET"
    if mapped_reason:
        offers = [row.get("queue_only") for row in rows]
        fallback = offers[0]
        if all(offer and "blocked" not in offer for offer in offers):
            # The packet ABI and previous geometry must agree. Each new
            # ceiling already allows every label of a complete parent.
            caps = [offer.get("cap") for offer in offers]
            if (any(type(cap) is not int or cap <= 0 for cap in caps)
                    or any(offer.get("previous_queue_rows") != fallback.get("previous_queue_rows")
                           for offer in offers)):
                return {"blocked": "PACKET_PLAN_UNVERIFIED", "mapped_index_blocked": mapped_reason}
            fallback = dict(fallback, cap=min(caps))
        elif any(offer != fallback for offer in offers):
            return {"blocked": "PACKET_PLAN_UNVERIFIED", "mapped_index_blocked": mapped_reason}
        if not fallback:
            return {"blocked": mapped_reason}
        if "blocked" in fallback:
            return {"blocked": fallback["blocked"], "mapped_index_blocked": mapped_reason}
    retained = {}
    if window is not None:
        # Even distinct mounts may share one volume. The first CSR stays
        # readable throughout the retry. Leave half the observed space free.
        charges = [row.get("retained_lineage_bytes", item["lineage_peak_bytes"])
                   for row, item in zip(rows, first["ranks"], strict=True)]
        reserved = max(charges)
        retained["retained_lineage_bytes_by_rank"] = charges
        disk = min(row["disk_bytes"] for row in rows) // (2 * len(rows))
        quota = min(disk, window["disk_budget"] - reserved)
        if quota <= 0 or quota < _lineage_replay_floor(first, charges):
            return {"blocked": "LINEAGE_RESTART_BUDGET"}
        window = dict(window, disk_budget=quota)
    if mapped_reason:
        return dict(seconds=seconds, window=window, env={_QUEUE_CAP: str(fallback["cap"])},
                    replay_plan="QUEUE_ONLY", mapped_index_blocked=mapped_reason,
                    previous_queue_rows=fallback.get("previous_queue_rows"), **retained)
    # Preselection passes first=None. Only the maxmemory recovery path
    # may split the existing node allowance after a resource refusal.
    # Window's preliminary nearest call uses window=None. The subsequent
    # all-words traversal keeps its own disk lineage and has no ParentLink.
    parent_budget = 0
    if window is None and first is not None and all(row.get("parent_host") is True for row in rows):
        parent_budget = _arena_budget([row["host"] for row in rows], bidirectional,
                                      include_parents=True) - budget
    env = {
        "MGBFS_SEGMENT_HASH_HOST_BYTES": str(budget), "MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES": "0",
    }
    if parent_budget >= 4096:
        env[_PARENT_HOST] = str(parent_budget)
    caps = [row["queue_cap"] for row in rows]
    previous = rows[0].get("previous_queue_rows")
    if any(row.get("previous_queue_rows") != previous for row in rows):
        return {"blocked": "PACKET_PLAN_UNVERIFIED"}
    if any(cap is not None for cap in caps):
        if any(type(cap) is not int or cap <= 0 for cap in caps):
            return {"blocked": "PACKET_PLAN_UNVERIFIED"}
        env[_QUEUE_CAP] = str(min(caps))
    plan = {"seconds": seconds, "window": window, "env": env, **retained}
    if previous is not None:
        plan["previous_queue_rows"] = previous
    return plan


def _requested_limits(plan):
    # Requests are observable even for a failed admission. Do not infer the
    # allocated queue length or RAM actually touched by the worker.
    env = plan["env"]
    limits = {}
    if _PARENT_HOST in env:
        limits["requested_parent_host_bytes_per_arena"] = int(env[_PARENT_HOST])
    if "MGBFS_SEGMENT_HASH_HOST_BYTES" in env:
        limits["requested_hash_host_bytes_per_arena"] = int(env["MGBFS_SEGMENT_HASH_HOST_BYTES"])
    if _QUEUE_CAP in env:
        limits["requested_queue_cap_rows"] = int(env[_QUEUE_CAP])
    return limits


def _attempt(result):
    attempt = {key: result[key] for key in (
        "status", "stop_reason", "native_path_admission", "d_min", "search_confirmed_through_depth",
        "native_search_depths", "graph_completed_through_depth", "production_gpu_memory", "path_packet_plan",
    ) if key in result}
    if "ranks" in result:
        attempt["lineage_peak_bytes_by_rank"] = [rank["lineage_peak_bytes"] for rank in result["ranks"]]
    return attempt


def _no_cold_workspace(ranks):
    # Older receipts recorded only the shortfall. Zero alone cannot prove
    # equality unless the remaining headroom was measured too.
    return any(row.get("cold_reserve_shortfall_bytes", 0) > 0
               or row.get("cold_headroom_bytes") == 0 for row in ranks or ())


def _cold_restart_risk(inventory, *, isolated_archive=False):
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
                          warm_headroom_bytes=free - warm, cold_headroom_bytes=free - cold,
                          cold_reserve_shortfall_bytes=max(0, cold - free)))
    if _no_cold_workspace(ranks):
        return ranks
    if isolated_archive:
        # An extra isolated CUDA context and route queues still need space
        # above the communicator reserve. Use one bounded warm margin as a
        # scheduling hint only. Never subtract it from production capacity.
        for row in ranks:
            row["isolated_archive_margin_bytes"] = min(256 << 20, row["warm_reserve_bytes"])
        if any(r["cold_headroom_bytes"] < r["isolated_archive_margin_bytes"] for r in ranks):
            return ranks
    return None


def _warm_queue_cap(risk, world, generators, elements, bidirectional, automatic_cap, state_bytes=8):
    """Limit wide packet buffers when losing the warm communicator risks a cold refusal."""
    if automatic_cap is None or type(elements) is not int or elements <= 0 or not risk:
        return None
    # Estimate the full-width compact path charge in generic_distributed_memory.
    # TX3, RX3 and two extra decoded receive windows are shared across sides.
    # Each side keeps its own producers. Unknown widths use raw i64.
    copies = 8 + min(4, max(2, world)) * (2 if bidirectional else 1)
    row_bytes = copies * (32 + state_bytes * elements)
    budget = min(row["warm_headroom_bytes"] for row in risk) // 4
    # The regular maxmemory path already limits parents to 8192. Keep its
    # batch intact if it fits. Live admission still charges scratch and history.
    normal = _normal_packet_rows(world, generators)
    if normal <= generators or normal * row_bytes <= budget:
        return None
    rows = max(1, budget // row_bytes)
    # A cold restart cannot use these warm bytes. Charge the actual width
    # now, even below the usual replay cap. Preserve all labels of a parent.
    return max(generators, 1 << (rows.bit_length() - 1))


def preselect_path_index(inventory, *, native, env, bidirectional, remaining, world, generator_count=None,
                         state_elements=None, graph=None,
                         rank=0, store=None):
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
    observation = _observation(native, env, None, None, remaining, generator_count)
    if observation.get("native_queue_envelope"):
        # The common native admission accounts for all simultaneous arenas
        # and the actual representation after the placement decision.
        observation["queue_cap"] = None
    elif "blocked" not in observation:
        automatic_cap = observation["queue_cap"]
        observation["queue_cap"] = _warm_queue_cap(
            risk, world, generator_count, state_elements, bidirectional, automatic_cap)
        # The warm packet bound depends on VRAM alone. Offer it on every
        # rank in case any node cannot admit a host index.
        device_cap = observation["queue_cap"]
        if graph is not None and graph.action["kind"] == "permutation":
            from .memory_admission import permutation_state_bytes
            device_cap = _warm_queue_cap(
                risk, world, generator_count, state_elements, bidirectional, automatic_cap,
                permutation_state_bytes(graph))
        if device_cap is not None:
            observation["queue_only"] = {"cap": device_cap}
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
    attempt.update(_requested_limits(placement))
    history = dict(reason="COLD_RESTART_RESERVE_RISK", ranks=placement["ranks"],
                   attempts=[attempt], selected_attempt=0)
    if placement.get("replay_plan") == "QUEUE_ONLY":
        history.update(mode="PRESELECT_QUEUE_ONLY", mapped_index_blocked=placement["mapped_index_blocked"])
    else:
        budget = attempt["requested_hash_host_bytes_per_arena"]
        history.update(mode="PRESELECT_MAPPED_INDEX",
                       requested_hash_host_bytes_per_rank=budget * placement["arenas_per_rank"])
    return dict(result, path_capacity_recovery=history)


def _prefer_replay(first, second, window, target_count, generator_count):
    from .path_search import _validate_native_nearest_receipt

    if second.get("native_path_admission"):
        return False
    if first.get("native_path_admission"):
        # There is no earlier rank layout, checked depth or witness. Only
        # the requested segmented path contract constrains the first job.
        expected = "SEGMENTED_BATCH_HASH" if window is None else "SEGMENTED_LAYER_BATCH_HASH"
        if second.get("native_storage") != expected or second.get("native_exchange") != "COMPACT_PACKET":
            raise RuntimeError("PATH_CAPACITY_REPLAY_CONTRACT")
        if window is None:
            _validate_native_nearest_receipt(second, target_count, generator_count)
        elif len(second["ranks"]) != len(first["ranks"]):
            raise RuntimeError("PATH_CAPACITY_REPLAY_RANKS")
        return True
    for key in ("native_storage", "native_exchange", "native_state_bytes"):
        if second.get(key) != first.get(key):
            raise RuntimeError("PATH_CAPACITY_REPLAY_CONTRACT")
    if window is None:
        status, distance, _, _, _, depth = _validate_native_nearest_receipt(second, target_count, generator_count)
        confirmed = first["search_confirmed_through_depth"]
        if distance is not None and confirmed is not None and distance <= confirmed:
            raise RuntimeError("PATH_CAPACITY_REPLAY_DISTANCE")
        return status in ("COMPLETE", "UNREACHABLE") or distance is not None or (
            depth is not None and (confirmed is None or depth > confirmed))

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
    confirmed = first["graph_completed_through_depth"]
    return depth is not None and (confirmed is None or depth > confirmed
                                  or second["status"] == "COMPLETE" and depth == confirmed)


def recover_path(first, *, first_phase_seconds, launch, rank=0, **options):
    """Time whole phase calls without altering the receipts used as restart proofs."""
    from time import perf_counter

    durations = [first_phase_seconds]

    def measured(folder, plan):
        started = perf_counter()
        receipt = launch(folder, plan)
        durations.append(perf_counter() - started if receipt is not None else None)
        return receipt

    result = _recover_path(first, launch=measured, rank=rank, phase_times=durations, **options)
    history = result.get("path_capacity_recovery")
    if history is not None and rank == 0:
        # Rank zero observes collective waits. Summing separate rank clocks
        # would count concurrent work twice. Replanning is outside these calls.
        for row, elapsed in zip(history["attempts"], durations, strict=True):
            row["phase_wall_seconds"] = elapsed
        selected = history["selected_attempt"]
        history["phase_wall_seconds_total"] = sum(t for t in durations if t is not None)
        history["unselected_phase_wall_seconds"] = sum(
            t for i, t in enumerate(durations) if i != selected and t is not None)
    return result


def _recover_path(first, *, native, env, output, window, world, bidirectional, target_count,
                 generator_count, remaining, launch, window_d_min=None, rank=0, store=None, initial=None,
                 phase_times=None):
    """Return a single complete generation of search evidence, never a splice."""
    from .launch import _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW
    from .path_search import _PATH_MEMORY_REFUSALS, _path_preflight_stop, _validate_native_nearest_receipt

    original = first if initial is None else record_initial_path_index(first, initial)
    if first.get("status") != "INCOMPLETE" or first.get("stop_reason") != "CUDA_MEMORY":
        return original
    nearest = window is None
    refusal = first.get("native_path_admission")
    before_seed = refusal is not None
    drained = False
    unretired = False
    if before_seed:
        # Only the native supervisor can certify a launched refusal. Never
        # infer it from an error string, missing CSR or an empty directory.
        mode = _PATH_SEGMENTED_NEAREST if nearest else _PATH_SEGMENTED_WINDOW
        code = refusal.get("native_code") if isinstance(refusal, dict) else None
        if world < 2 or env.get(mode) != "1" or not isinstance(code, str):
            return original
        if code in DRAINED_PATH_CODES:
            if (refusal.get("launched") is not True or type(refusal.get("retired_ranks")) is not int
                    or first != drained_path_refusal(code, world, window)):
                return original
            drained = True
            # Rank retirement is certified above. Only the chosen placement
            # needs a free sibling, checked after the collective RAM vote.
            unretired = not Path(output).is_dir() or Path(output).is_symlink()
        elif code not in _PATH_MEMORY_REFUSALS or first != _path_preflight_stop(code, world, window):
            return original
        else:
            unretired = _occupied(output)
        if unretired and store is None:
            raise RuntimeError("PATH_CAPACITY_UNRETIRED_OUTPUT")
    history = {"mode": _PRESEED if before_seed else "RESTART_FROM_SEED",
               "attempts": [_attempt(first)], "selected_attempt": 0}
    if initial is not None:
        previous_history = original["path_capacity_recovery"]
        history.update(previous_history, mode=history["mode"], initial_mode=previous_history["mode"])

    best = first

    def blocked(reason):
        return dict(best, path_capacity_recovery=dict(history, blocked=reason))

    expected = "SEGMENTED_BATCH_HASH" if nearest else "SEGMENTED_LAYER_BATCH_HASH"
    if not before_seed and (first.get("native_storage") != expected
                            or first.get("native_exchange") != "COMPACT_PACKET" or world < 2):
        return blocked("PATH_STORAGE_UNSUPPORTED")
    if nearest and not before_seed:
        _, distance, *_ = _validate_native_nearest_receipt(first, target_count, generator_count)
        # A successful collective can report RESOURCE during the first
        # target lookup. Explicit null means no depth checked, even zero.
        if distance is not None or "search_confirmed_through_depth" not in first:
            return blocked("NO_UNRESOLVED_COMMITTED_PREFIX")
    elif not before_seed:
        depth = first.get("graph_completed_through_depth")
        if "graph_completed_through_depth" not in first or len(first["ranks"]) != world:
            return blocked("NO_COMMITTED_CSR")
        # Only the bidirectional CSR carries min_length on the native wire.
        # Before the nearest proof's d_min a forward CSR has no words to emit.
        # With no proof, keep the remaining time for the first generation.
        first_length = window.get("min_length", window_d_min)
        if depth is not None and remaining() is not None and (
            type(first_length) is not int or not depth < first_length <= window["max_length"]
        ):
            return blocked("PRESERVE_WINDOW_OUTPUT_DEADLINE")
    # No earlier CSR, even at length zero, competes with a first launch
    # for space or output time. Keep the submitted window budget.
    retained_window = None if before_seed else window
    observation = _observation(native, env, output, retained_window, remaining, generator_count)
    if not nearest:
        # A pre-seed window has no retained disk lineage yet, but it still
        # stores every labelled edge rather than a nearest-parent column.
        observation["parent_host"] = False
    envelope = observation.get("native_queue_envelope", False)
    if envelope and observation.get("queue_cap") is not None:
        first_env = {**env, **(initial or {}).get("env", {})}
        packet = _envelope_retry(output, first_env, world, generator_count, first, before_seed and not drained)
        observation["queue_only"] = packet
        if packet.get("previous_queue_rows") is not None:
            observation["previous_queue_rows"] = packet["previous_queue_rows"]
        # A distinct placement may still be legal without any reducible
        # packet. In that case request exactly one parent's labels.
        observation["queue_cap"] = packet.get("cap", generator_count)
        if packet.get("blocked") == "PACKET_PLAN_UNVERIFIED" and initial is not None:
            observation = {"blocked": "PACKET_PLAN_UNVERIFIED"}
        else:
            observation["remaining"] = remaining()
    elif initial is None and observation.get("queue_cap") is not None:
        # Each peer offers its fallback even when its own mapped budget is
        # available. Only the collective plan decides whether to use it.
        observation["queue_only"] = _queue_only_retry(
            output, env, world, generator_count, first, observation["queue_cap"])
        # A mapped index can change admission and enlarge the producer batch.
        # Carry the observed packet ceiling into that plan too. At the
        # one-parent floor only the index placement can change.
        packet = observation["queue_only"]
        previous = packet.get("previous_queue_rows")
        if previous is not None and previous >= generator_count:
            observation["previous_queue_rows"] = previous
            observation["queue_cap"] = packet.get("cap", previous)
        observation["remaining"] = remaining()
    elif initial is not None and observation.get("queue_cap") is not None:
        # The first plan may already have limited packets. A smaller requested cap alone
        # need not shrink the packet if live admission reduced the batch.
        if before_seed and not drained:
            # Graph admission failed before any worker ran. There is no
            # queue to measure or launch.json, only the requested bound.
            # A preselected mapped index can have no explicit packet cap.
            # Reusing the same index with a cap above the normal packet
            # ceiling would repeat the refused admission unchanged.
            normal = _normal_packet_rows(world, generator_count)
            previous = min(normal, int(initial["env"].get(_QUEUE_CAP, normal)))
        else:
            previous = _admitted_packet_rows(output, initial["env"], world, generator_count, first)
            if previous is None:
                observation = {"blocked": "PACKET_PLAN_UNVERIFIED"}
            else:
                observation["previous_queue_rows"] = previous
                observation["remaining"] = remaining()
        if previous is not None and observation["queue_cap"] >= previous:
            observation["queue_cap"] = max(generator_count, previous // 2)
        # RAM availability may change after a mapped first attempt. Every
        # rank must offer the device plan before the collective RAM vote.
        # A preflight ceiling is not an observed packet size.
        if previous is not None:
            observation["queue_only"] = dict(cap=observation["queue_cap"],
                                             previous_queue_rows=observation.get("previous_queue_rows"))
    def owner_observation(i):
        if retained_window is None or "blocked" in observation:
            return observation
        charge = _retained_lineage(Path(output) / f"rank-{i}", first["ranks"][i])
        return dict(observation, retained_lineage_bytes=charge, remaining=remaining())

    if store is None:
        plan = _proposal([owner_observation(i) for i in range(world)], retained_window, first, bidirectional)
    else:
        # All ranks enter from the same merged receipt and agree on both
        # index placement and packet limits before the next admission.
        # A rank-local conflict must not strand peers inside the next collective.
        vote = dict(owner_observation(rank), unretired=unretired,
                    choices={d: _directory_choices(output, d) for d in (_REPLAY, _QUEUE_REPLAY)})
        store.put(f"path-replan/observation/{rank}", vote)
        if rank == 0:
            rows = [store.get(f"path-replan/observation/{i}") for i in range(world)]
            decision = _proposal(rows, retained_window, first, bidirectional)
            directory = _QUEUE_REPLAY if decision.get("replay_plan") == "QUEUE_ONLY" else _REPLAY
            decision["suffix"] = _common_directory(row["choices"][directory] for row in rows)
            if any(row["unretired"] for row in rows) or (
                    "blocked" not in decision and decision["suffix"] is None):
                decision = {"blocked": "PATH_CAPACITY_UNRETIRED_OUTPUT"}
            store.put("path-replan/plan", decision)
        plan = store.get("path-replan/plan")
    if "mapped_index_blocked" in plan:
        history["mapped_index_blocked"] = plan["mapped_index_blocked"]
    if "blocked" in plan:
        return blocked(plan["blocked"])
    queue_only = plan.get("replay_plan") == "QUEUE_ONLY"
    if queue_only:
        history["replay_plan"] = "QUEUE_ONLY"
    # Moving the index in either direction is a distinct plan, even
    # when a packet is already down to one parent's original labels.
    if _PARENT_HOST in plan["env"]:
        history["replay_plan"] = "MAPPED_INDEX_AND_PARENTS"
    elif initial is not None and queue_only == (initial.get("replay_plan") == "QUEUE_ONLY"):
        old_cap = plan.get("previous_queue_rows", initial["env"].get(_QUEUE_CAP))
        new_cap = plan["env"].get(_QUEUE_CAP)
        if new_cap is None or (old_cap is not None and int(new_cap) >= int(old_cap)):
            # A mapped snapshot must fit in its entirety. A larger shared
            # budget can make the next snapshot possible even at the packet
            # floor. Compare the collective per-arena limits once, before
            # the retry loop, and ignore small free-memory fluctuations.
            host_key = "MGBFS_SEGMENT_HASH_HOST_BYTES"
            old_host = int(initial["env"].get(host_key, 0))
            if (queue_only or before_seed or not old_host
                    or plan.get("previous_queue_rows") != generator_count
                    or new_cap is None or int(new_cap) != generator_count
                    or int(plan["env"].get(host_key, 0)) < 2 * old_host):
                return blocked("NO_DISTINCT_PACKET_PLAN")
            history["replay_plan"] = "GROW_MAPPED_INDEX"
    if plan.get("previous_queue_rows") is not None:
        history["attempts"][0]["admitted_queue_rows"] = plan["previous_queue_rows"]
    if before_seed:
        plan = dict(plan, window=window)
    directory = _QUEUE_REPLAY if queue_only else _REPLAY
    folder = Path(output)
    if not before_seed or drained or (store is None and Path(str(output) + "-communication-evidence").exists()):
        suffix = plan["suffix"] if store is not None else _common_directory([_directory_choices(output, directory)])
        if suffix is None:
            return blocked("PATH_CAPACITY_UNRETIRED_OUTPUT")
        directory += suffix
        folder /= directory
        if before_seed or suffix:
            history["replay_directory"] = directory
    if not nearest:
        previous = history["attempts"][0]["lineage_peak_bytes_by_rank"]
        retained = plan.get("retained_lineage_bytes_by_rank", previous)
        history["attempts"][0]["retained_lineage_bytes_by_rank"] = retained
        history["lineage_peak_upper_bound_bytes"] = sum(
            max(charge, peak) for charge, peak in zip(retained, previous, strict=True))

    # A graph-plan refusal already tested minimum storage. A launched
    # generation can instead fail while allocating a larger packet.
    # Allow one placement change at minimum packet size if the original
    # collective lacked RAM evidence. Never retry an identical mapped plan.
    reconsider = queue_only and plan.get("mapped_index_blocked") in ("RAM_UNVERIFIED", "RAM_BUDGET")
    # A collective phase name owns a single vote and result namespace.
    # Preserve the old worker protocol for pre-envelope clients.
    from .distributed_launch import _PATH_PHASES
    unused = set(_PATH_PHASES) - {"production"}
    for trial in range(len(unused) if envelope else 4):
        if envelope:
            phase = plan.get("packet_phase", "path-replay")
            if phase not in unused:
                return blocked("NO_DISTINCT_PACKET_PLAN")
            unused.remove(phase)
        requested_limits = _requested_limits(plan)
        replay = launch(folder, plan)
        if replay is None:
            history["attempts"].append(dict(status="NOT_LAUNCHED", stop_reason="TIME_LIMIT", **requested_limits))
            return blocked("WORK_DEADLINE")
        attempt = _attempt(replay)
        attempt.update(requested_limits)
        history["attempts"].append(attempt)
        code = replay.get("native_path_admission", {}).get("native_code")
        if not nearest:
            attempt["lineage_rank_budget_bytes"] = plan["window"]["disk_budget"]
            history["lineage_peak_upper_bound_bytes"] = max(
                history["lineage_peak_upper_bound_bytes"],
                sum(retained) + sum(attempt["lineage_peak_bytes_by_rank"]))
        # An admitted search can exhaust its arena after committing layers.
        search_stop = (
            not replay.get("native_path_admission")
            and replay.get("status") == "INCOMPLETE" and replay.get("stop_reason") == "CUDA_MEMORY"
            and (("search_confirmed_through_depth" in replay and replay.get("d_min") is None)
                 if nearest else "graph_completed_through_depth" in replay)
            and replay.get("path_packet_plan") is not None
        )
        mapped = "MGBFS_SEGMENT_HASH_HOST_BYTES" in plan["env"]
        # A device packet with one complete parent cannot shrink further.
        # Do not revisit it after changing the placement in the other direction.
        device_floor_seen = any(
            "requested_hash_host_bytes_per_arena" not in prior
            and generator_count in (prior.get("admitted_queue_rows"), prior.get("requested_queue_cap_rows"))
            for prior in history["attempts"][:-1]
        )
        # Allow one growth decision per request, including a preselected
        # index. Never reissue an earlier, larger floor after a RAM dip.
        can_grow = (mapped and search_stop and history.get("replay_plan") != "GROW_MAPPED_INDEX"
                    and not any(a.get("next_index_reason") == "RAM_BUDGET_GREW" for a in history["attempts"]))
        can_move = reconsider or (mapped and not device_floor_seen) or can_grow
        floor_request = requested_limits.get("requested_queue_cap_rows", 0) <= generator_count
        if (not unused or (not can_move and floor_request)
                or (not envelope and (trial == 3 or (not can_move and trial == 2)))):
            break
        if search_stop:
            if _prefer_replay(best, replay, window, target_count, generator_count):
                best = replay
                history["selected_attempt"] = len(history["attempts"]) - 1
                if history["selected_attempt"] >= 2:
                    history["selected_directory"] = directory
        elif code not in DRAINED_PATH_CODES or replay != drained_path_refusal(code, world, plan["window"]):
            break
        rows = _admitted_packet_rows(folder, {**env, **plan["env"]}, world, generator_count, replay)
        # A drained generation releases its index, but retained output and
        # other jobs may have changed node headroom since the first vote.
        refresh = rows and (reconsider or mapped)
        host = mapped_hash_inventory() if refresh else None
        seconds = remaining()
        elapsed = phase_times[-1] if phase_times else None
        after_warp = any(a.get("next_queue_reason") == "NEAREST_PREFIX_REPLAY_TIME_FORECAST"
                         for a in history["attempts"])
        # Returning just the parent column to the GPU is a distinct
        # placement even when the packet is already one parent wide.
        reached = replay.get("search_confirmed_through_depth")
        prior = best.get("search_confirmed_through_depth")
        parent_regression = (
            nearest and search_stop and mapped and _PARENT_HOST in plan["env"]
            and reached is not None and prior is not None and 0 < reached < prior
            and not any(a.get("next_parent_reason") for a in history["attempts"])
        )
        if store is not None:
            key = f"path-replan/packet-{trial}"
            choices = (0 if rows is None else
                       _directory_choices(output, _MAPPED_FLOOR if after_warp and rows > generator_count
                                          else _packet_directory(trial, rows, generator_count, mapped, envelope=envelope)))
            growth = _directory_choices(output, _GROWN_FLOOR) if can_grow and rows == generator_count else 0
            store.put(f"{key}/{rank}", {"seconds": seconds, "rows": rows, "choices": choices, "host": host,
                                       "parents": _directory_choices(output, _DEVICE_PARENTS) if parent_regression else 0,
                                       "growth": growth, "elapsed": elapsed})
            if rank == 0:
                votes = [store.get(f"{key}/{i}") for i in range(world)]
                limits = [v["seconds"] for v in votes if v["seconds"] is not None]
                store.put(f"{key}/budget", dict(seconds=min(limits, default=None),
                          elapsed=max((v["elapsed"] for v in votes if v.get("elapsed") is not None),
                                      default=None),
                          suffix=_common_directory(v["choices"] for v in votes),
                          growth_suffix=_common_directory(v["growth"] for v in votes),
                          parent_suffix=_common_directory(v.get("parents", 0) for v in votes),
                          ram=_arena_budget([v.get("host") for v in votes], bidirectional,
                                            include_parents=_PARENT_HOST in plan["env"]),
                          rows=rows if all(v["rows"] == rows for v in votes) else None))
            agreed = store.get(f"{key}/budget")
            seconds, rows = agreed["seconds"], agreed["rows"]
            elapsed = agreed.get("elapsed")
        if rows is None:
            return blocked("PACKET_PLAN_UNVERIFIED")
        attempt["admitted_queue_rows"] = rows
        live = agreed["ram"] if store is not None else _arena_budget(
            [host] * world, bidirectional, include_parents=_PARENT_HOST in plan["env"])
        if _PARENT_HOST in plan["env"]:
            index_budget = min(live, (512 << 20) // (2 if bidirectional else 1))
            parent_budget = live - index_budget
            live = index_budget
        remap = reconsider and bool(live)
        to_device = mapped and not live and not device_floor_seen
        grow = can_grow and live >= 2 * max(
            a.get("requested_hash_host_bytes_per_arena", 0) for a in history["attempts"])
        retry_device_parents = (
            parent_regression and live and not grow
            and parent_budget < int(plan["env"][_PARENT_HOST]) * 2
            and not any(
                a.get("requested_hash_host_bytes_per_arena") == min(live, int(plan["env"]["MGBFS_SEGMENT_HASH_HOST_BYTES"]))
                and "requested_parent_host_bytes_per_arena" not in a
                and a.get("admitted_queue_rows", a.get("requested_queue_cap_rows")) == rows
                for a in history["attempts"][:-1])
        )
        if rows < generator_count or (rows == generator_count and not (remap or to_device or grow or retry_device_parents)):
            return blocked("NO_DISTINCT_PACKET_PLAN")
        if seconds is not None and seconds <= 0:
            return blocked("WORK_DEADLINE")
        if search_stop and not nearest:
            depth = best.get("graph_completed_through_depth")
            first_length = window.get("min_length", window_d_min)
            if seconds is not None and depth is not None and (
                    type(first_length) is not int or not depth < first_length <= window["max_length"]):
                return blocked("PRESERVE_WINDOW_OUTPUT_DEADLINE")

            # Keep all generations readable. Only the owner can inspect
            # its retired files. Refresh free bytes after the second write.
            def disk_vote(i):
                charge = _retained_lineage(folder / f"rank-{i}", replay["ranks"][i])
                disk = cold_history_inventory(folder)
                return dict(charge=charge, free=disk["disk_bytes"] if disk else 0, seconds=remaining())

            if store is None:
                votes = [disk_vote(i) for i in range(world)]
            else:
                key = f"path-replan/lineage-{trial}"
                store.put(f"{key}/{rank}", disk_vote(rank))
                if rank == 0:
                    store.put(f"{key}/all", [store.get(f"{key}/{i}") for i in range(world)])
                votes = store.get(f"{key}/all")
            charges = [v["charge"] for v in votes]
            attempt["retained_lineage_bytes_by_rank"] = charges
            history["lineage_peak_upper_bound_bytes"] = max(
                history["lineage_peak_upper_bound_bytes"], sum(retained) + sum(
                    max(charge, peak) for charge, peak in zip(
                        charges, attempt["lineage_peak_bytes_by_rank"], strict=True)))
            retained = [a + b for a, b in zip(retained, charges, strict=True)]
            free = min(v["free"] for v in votes)
            if free <= 0:
                return blocked("LINEAGE_VOLUME_UNVERIFIED")
            quota = min(window["disk_budget"] - max(retained), free // (2 * world))
            selected = history["attempts"][history["selected_attempt"]]
            if quota <= 0 or quota < _lineage_replay_floor(best, selected["retained_lineage_bytes_by_rank"]):
                return blocked("LINEAGE_RESTART_BUDGET")
            seconds = min((v["seconds"] for v in votes if v["seconds"] is not None), default=seconds)
            if seconds is not None and seconds <= 0:
                return blocked("WORK_DEADLINE")
            plan = dict(plan, window=dict(window, disk_budget=quota))
        # One intermediate step avoids serializing long searches when a
        # transient refusal clears. Keep it only for at least a warp of
        # complete parent label sets. The last attempt always uses the floor.
        grow_floor = grow and rows == generator_count
        directory = _GROWN_FLOOR if grow_floor else _packet_directory(
            trial, rows, generator_count, mapped, envelope=envelope)
        if after_warp and rows > generator_count:
            directory = _MAPPED_FLOOR
        reduced = directory == _SHRUNK
        cap = rows // 2 if reduced else generator_count
        # A committed nearest prefix already got through packet setup.
        # Shrinking a packet cannot increase a mapped column's row budget.
        # If moving both columns lost depth, isolate the parent placement
        # while retaining the host index and the last admitted packet.
        if retry_device_parents:
            directory = _DEVICE_PARENTS
            cap = rows
            attempt["next_parent_reason"] = "MAPPED_PARENT_PREFIX_REGRESSED"
        elif nearest and search_stop and rows > generator_count and mapped and live and not grow:
            if reached is not None and prior is not None and reached > 0:
                if (not envelope and not after_warp and not reduced and rows >= 2 * 32 * generator_count
                      and seconds is not None and elapsed is not None and elapsed > 0
                      and seconds * (32 * generator_count) < elapsed * rows
                      and history["selected_attempt"] != len(history["attempts"]) - 1):
                    # The floor serializes a long prefix. Keep at least
                    # one warp of parents when the observed replay cost
                    # leaves little room for additional packet launches.
                    cap = 32 * generator_count
                    attempt.update(replay_seconds_observed=elapsed, remaining_seconds=seconds)
                    attempt["next_queue_reason"] = "NEAREST_PREFIX_REPLAY_TIME_FORECAST"
        suffix_key = "parent_suffix" if retry_device_parents else "growth_suffix" if grow_floor else "suffix"
        suffix = (agreed[suffix_key] if store is not None
                  else _common_directory([_directory_choices(output, directory)]))
        if suffix is None:
            return blocked("PATH_CAPACITY_UNRETIRED_OUTPUT")
        directory += suffix
        folder = Path(output) / directory
        next_env = {**plan["env"], _QUEUE_CAP: str(cap)}
        if remap:
            next_env.update(MGBFS_SEGMENT_HASH_HOST_BYTES=str(live), MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES="0")
            if initial is not None and _requested_limits(initial) == _requested_limits({"env": next_env}):
                return blocked("NO_DISTINCT_PACKET_PLAN")
            queue_only = reconsider = False
            attempt["next_index_reason"] = "RAM_BUDGET_RECOVERED"
        elif mapped:
            previous = int(next_env["MGBFS_SEGMENT_HASH_HOST_BYTES"])
            if not live:
                del next_env["MGBFS_SEGMENT_HASH_HOST_BYTES"]
                next_env.pop(_PARENT_HOST, None)
                next_env.pop("MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES", None)
                queue_only = True
                attempt["next_index_reason"] = "NO_VERIFIED_RAM_BUDGET"
            elif grow:
                next_env["MGBFS_SEGMENT_HASH_HOST_BYTES"] = str(live)
                attempt["next_index_reason"] = "RAM_BUDGET_GREW"
            elif live < previous:
                next_env["MGBFS_SEGMENT_HASH_HOST_BYTES"] = str(live)
                attempt["next_index_reason"] = "RAM_BUDGET_REDUCED"
            if retry_device_parents:
                next_env.pop(_PARENT_HOST)
            elif _PARENT_HOST in next_env:
                if parent_budget >= 4096:
                    next_env[_PARENT_HOST] = str(parent_budget)
                else:
                    del next_env[_PARENT_HOST]
        phase = "path-reduced" if reduced else "path-floor"
        if after_warp and rows > generator_count:
            phase = "path-mapped-floor"
        if rows == generator_count:
            phase = "path-device-floor" if mapped else "path-mapped-floor"
            if grow_floor:
                phase = "path-grown-floor"
        if retry_device_parents:
            phase = "path-device-parents"
        plan = dict(plan, seconds=seconds, packet_phase=phase, env=next_env)
    if replay.get("native_path_admission", {}).get("native_code") == "WORK_DEADLINE":
        return blocked("WORK_DEADLINE")
    if replay.get("native_path_admission", {}).get("launched") is True:
        return blocked("QUEUE_ONLY_RANK_MEMORY_REFUSAL" if queue_only else "MAPPED_INDEX_RANK_MEMORY_REFUSAL")
    if _prefer_replay(best, replay, window, target_count, generator_count):
        best = replay
        history["selected_attempt"] = len(history["attempts"]) - 1
        if history["selected_attempt"] >= 2:
            history["selected_directory"] = directory
    return dict(best, path_capacity_recovery=history)
