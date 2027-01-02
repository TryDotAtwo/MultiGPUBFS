"""Bounded exact retries after live memory refusal or a committed capacity stop."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
import math
from pathlib import Path
import tempfile
import time
import sys


def _exchange_generation(staged, published):
    """Swap two existing directories. On Linux the public name never disappears."""
    if sys.platform == "linux":
        from .external_archive_pilot import _rename_directory

        _rename_directory(staged, published, exchange=True)
        return
    # Preserve exception rollback on platforms without Linux renameat2.
    backup = staged.with_name(staged.name + ".previous")
    published.rename(backup)
    try:
        staged.rename(published)
    except BaseException:
        backup.rename(published)
        raise
    backup.rename(staged)


_HASH_CAPACITY_STOPS = {
    "hash_lookup_series_limit": "HASH_SERIES_LIMIT",
    "segment_budget": "SEGMENT_MEMORY_BUDGET",
}
_COLD_STORAGE_LIMITS = {"disk": "EXACT_HISTORY_DISK_LIMIT", "tmpfs": "EXACT_HISTORY_TMPFS_LIMIT"}
_ALLOCATION_STOPS = {
    "cuda_allocation": "SEGMENT_CUDA_ALLOCATION",
    "descriptor_budget": "DESCRIPTOR_MEMORY_BUDGET",
    "descriptor_cuda_allocation": "DESCRIPTOR_CUDA_ALLOCATION",
    # Batch hash metadata uses storage_allocation's exact budget labels.
    # Only a failed CUDA allocation appends the suffix to the entire label.
    "hash_directory_budget": "DESCRIPTOR_MEMORY_BUDGET",
    "hash_directory_growth_budget": "DESCRIPTOR_MEMORY_BUDGET",
    "hash_view_budget": "DESCRIPTOR_MEMORY_BUDGET",
    "hash_directory_budget_cuda_allocation": "DESCRIPTOR_CUDA_ALLOCATION",
    "hash_directory_growth_budget_cuda_allocation": "DESCRIPTOR_CUDA_ALLOCATION",
    "hash_view_budget_cuda_allocation": "DESCRIPTOR_CUDA_ALLOCATION",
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
    for row in report.get("segment_memory_by_rank") or ():
        detail = row.get("resource_detail") if isinstance(row, dict) else None
        if (not isinstance(detail, dict) or type(detail.get("completed_depth")) is not int
                or detail["completed_depth"] != len(sizes) - 1):
            continue
        if detail.get("reason") in _HASH_CAPACITY_STOPS:
            return _HASH_CAPACITY_STOPS[detail["reason"]]
        if detail.get("reason") in _ALLOCATION_STOPS:
            return _ALLOCATION_STOPS[detail["reason"]]
        if (detail.get("reason") == "exact_cold_history_retire"
                and detail.get("detail") in _COLD_STORAGE_LIMITS.values()):
            return detail["detail"]
    return None


def pilot_capacity_stop(attempt):
    """Only a native resource receipt tied to this exact pilot prefix permits a replan."""
    depth = attempt.get("capacity_stop_depth")
    if (attempt.get("reason") != "RESOURCE_10" or type(depth) is not int or depth < 0
            or type(attempt.get("last_depth")) is not int or depth != attempt["last_depth"]
            or attempt.get("comparison_excluded") or attempt.get("external_trial_failure")):
        return None
    stop = attempt.get("capacity_stop")
    if stop in (*_HASH_CAPACITY_STOPS.values(), *_ALLOCATION_STOPS.values(), *_COLD_STORAGE_LIMITS.values()):
        return stop
    return None


def _storage(key, arm):
    from .memory_admission import COLD_HISTORY_MEDIA

    mem = arm.memory
    worker = mem.workers
    if key in COLD_HISTORY_MEDIA:
        return ("cold", COLD_HISTORY_MEDIA[key])
    if mem.backend == "permutation_bitmap":
        # The route preset controls the implicit queue even when there is
        # no explicit cap. Equal history planes do not imply equal scratch
        # requirements. Use the resolved launch, not the recipe label.
        options = mem.launch_options
        # Owner partitions can require different rank-local arenas at the
        # same domain. Auto can keep a flat index where grouped frees scratch.
        layout = (options.get("bitmap_owner_layout"), options.get("bitmap_owner_page") or 0,
                  worker.dense_mixed_interval, worker.dense_weighted_interval,
                  worker.dense_weighted_ordinal, worker.dense_weighted_rotation,
                  worker.dense_weighted_rotation_multiset)
        return ("bitmap", arm.rank_domain, worker.dense_color_bits or "3",
                options.get("bitmap_frontier"), str(layout), arm.preset,
                options.get("shards"), options.get("_batch"), options.get("queue_capacity"),
                options.get("transport"), worker.dense_prefix or "auto", worker.dense_active_index)
    # Generation, transport and peer filtering alone do not increase capacity.
    return ("hash", arm.preset, mem.strategy, worker.affine_packed,
            bool(mem.launch_options.get("resident_alphabet8")), worker.hash_index_host_bytes,
            worker.hash_index_vram_bytes, worker.hash_full_history)


_SEGMENT_BYTES = ("requested_bytes", "remaining_budget_bytes", "device_free_bytes", "reserve_bytes")


def _segment_deficit(row, depth):
    detail = row.get("resource_detail")
    if (not isinstance(detail, dict) or detail.get("reason") != "segment_budget"
            or type(detail.get("completed_depth")) is not int or detail["completed_depth"] != depth
            or ("rank" in detail and detail["rank"] != row.get("rank"))
            or any(type(detail.get(k)) is not int or detail[k] < 0 for k in _SEGMENT_BYTES)):
        return None
    # A retry must restore the reserve before it can fit a new segment.
    available = min(detail["remaining_budget_bytes"], detail["device_free_bytes"] - detail["reserve_bytes"])
    return max(0, detail["requested_bytes"] - available)


_RING_FIELDS = ("tx_exchange_slots", "rx_exchange_slots", "tx_allocated_bytes", "rx_allocated_bytes",
                "wire_record_bytes_per_row", "wire_state_bytes_per_row")


def _carousel_stride(packet, capacity, shards):
    """Recognize the full TX3/RX3 PacketBytes allocation, excluding headers from savings."""
    fields = [packet.get(k) for k in _RING_FIELDS]
    if any(type(value) is not int or value < 0 for value in fields):
        return 0
    tx, rx, sent, received, record, payload = fields
    if tx != 3 or rx != 3 or not record:
        return 0
    # One eight-byte ShardRun descriptor per representable shard per slot.
    size = 8 * min(shards, capacity) + capacity * (record + payload)
    return (tx + rx) * (record + payload) if sent == received == 3 * size else 0


def _compact_producer_stride(packet, rows, size, world, shards):
    """Recognize Queue::compact including sampled-peer status words.

    Older receipts without an evidence-model field may be ambiguous.
    Use the smallest valid row stride rather than crediting fixed header
    bytes as removable row bytes.
    """
    model = packet.get("rank_prefilter_evidence_model")
    if model == "sampled-peer-v2" and world > 2:
        extras = (world,)
    elif model == "total-v1" or model is None and world <= 2:
        extras = (0,)
    elif model is None:
        extras = (0, world)
    else:
        return None
    strides = []
    for extra in extras:
        stride, remainder = divmod(size - 4 * (world * shards + 2 + extra), rows)
        if not remainder and stride >= 32:
            strides.append(stride)
    return min(strides, default=None)


def _queue_deficit_limits(report, generators, shards, *, shard_limits=None):
    """Price the last failed segment against Queue::new or Queue::compact."""
    world = report["world"]
    for plan, row in zip(report["rank_plans"], report["segment_memory_by_rank"]):
        gap = _segment_deficit(row, len(report["layer_sizes"]) - 1)
        if not gap:
            continue
        packet = row.get("packet_transport")
        if packet is not None:
            if not isinstance(packet, dict) or packet.get("producer_layout") != "compact_tile":
                continue
            slots, rows, size = (packet.get(k) for k in (
                "producer_slots", "producer_rows", "producer_queue_allocated_bytes"))
            if (any(type(v) is not int or v <= 0 for v in (slots, rows, size))
                    or slots > 2 or rows % generators or slots * size > row["queues_allocated_bytes"]):
                continue
            # Per-slot counts include two status words.
            stride = _compact_producer_stride(packet, rows, size, world, plan["shards"])
            if stride is None:
                continue
            capacity = row["actual_queue_capacity"]
            ring = _carousel_stride(packet, capacity, plan["shards"])
            if ring and slots == 2:
                # Both launchers cap batch at floor(queue / generators).
                # Even if the producer expands to the new queue ceiling,
                # its two tiles and six wire slots fit this byte envelope.
                # Ignore decoded rows, headers and any drop in slot count.
                tile = slots * stride
                ceiling = (rows * tile + capacity * ring - gap) // (tile + ring)
                if generators <= ceiling < capacity:
                    yield dict(rank=row["rank"], deficit_bytes=gap, field="queue_capacity",
                               limit=ceiling, carousel_bytes_per_row=ring)
                    continue
            drop = (gap + slots * stride - 1) // (slots * stride)
            field, limit = "batch", (rows - drop) // generators
        else:
            if plan.get("compact_transport"):
                continue
            banks = world * (2 if world == 1 else 3)
            boxes = banks * plan["shards"]
            size = row["queues_allocated_bytes"]
            stride, remainder = divmod(size - 4 * boxes, boxes * row["actual_queue_capacity"])
            if remainder or stride < 32:
                continue
            # One complete parent per box is the hard row floor. At that
            # floor the remaining lever is the number of boxes on this rank.
            if shard_limits is not None:
                shard_limits.append(dict(rank=row["rank"], max_shards=max(
                    0, (size - gap) // (banks * (4 + generators * stride)))))
            field = "queue_capacity"
            limit = ((size - gap) // (banks * shards) - 4) // stride
        # A queue alone cannot cover a larger gap. Keep throughput for
        # combinations with host storage instead of forcing a one-row tile.
        if limit >= (1 if field == "batch" else generators):
            yield dict(rank=row["rank"], deficit_bytes=gap, field=field, limit=limit)


def _deficit_envelope(report, generators, before, lanes):
    """Largest retained resource fractions under a *measured* queue deficit.

    This only prices recognized queue allocations at the same transport
    class; all other admission costs and full completion remain unverified.
    Unknown, incomplete, or insufficient receipts do not become constraints.
    """
    from fractions import Fraction

    if report["reason"] != "RESOURCE_10" or before["queue_capacity"] < generators:
        return None
    world, shards = report["world"], before["shards"]
    if not 1 <= world <= 128 or not 1 <= shards <= 4096 or not 1 <= generators < 0x7fffffff:
        return None
    if type(lanes) is not int or not 1 <= lanes <= shards:
        return None
    for row in report["segment_memory_by_rank"]:
        actual = row.get("owner_lanes", 0)
        if type(actual) is not int or not 0 <= actual <= shards:
            return None
        lanes = max(lanes, actual)
    depth = len(report["layer_sizes"]) - 1
    rectangular, compact = [], []
    for plan, row in zip(report["rank_plans"], report["segment_memory_by_rank"]):
        detail = row.get("resource_detail")
        if detail is None:
            continue
        gap = _segment_deficit(row, depth)
        if not gap:
            return None
        capacity, size = row["actual_queue_capacity"], row["queues_allocated_bytes"]
        packet = row.get("packet_transport")
        if packet is None:
            if plan.get("compact_transport") or plan.get("dense_local_direct_rank") or row.get("dense_local_direct_rank"):
                return None
            banks = world * (2 if world == 1 else 3)
            boxes = banks * shards
            stride, remainder = divmod(size - 4 * boxes, boxes * capacity)
            if remainder or stride < 32:
                return None
            rectangular.append((row["rank"], gap, size, banks, stride))
        else:
            if (not isinstance(packet, dict) or packet.get("producer_layout") != "compact_tile"
                    or plan.get("compact_transport") is False):
                return None
            slots, rows, tile = (packet.get(k) for k in (
                "producer_slots", "producer_rows", "producer_queue_allocated_bytes"))
            if (any(type(v) is not int or v <= 0 for v in (slots, rows, tile))
                    or slots > 2 or rows % generators or slots * tile > size):
                return None
            stride = _compact_producer_stride(packet, rows, tile, world, shards)
            if stride is None:
                return None
            if "compact_route_lookahead" in plan and (
                    type(plan["compact_route_lookahead"]) is not bool
                    or slots != 1 + int(plan["compact_route_lookahead"])):
                return None
            ring = _carousel_stride(packet, capacity, shards) if slots == 2 else 0
            compact.append((row["rank"], gap, rows, slots * stride, capacity, ring))
    if not rectangular and not compact or rectangular and compact:
        return None
    b0, q0 = before["batch"], before["queue_capacity"]

    # For nonnegative prices on the three retained resource fractions,
    # their minimum is the worst weighted retention. The sorted tuple
    # extends that objective without preferring one resource by guesswork.
    # Equal scores use a deterministic tie, not a throughput prediction.
    def score(sh, q, b):
        return tuple(sorted((Fraction(sh, shards), Fraction(q, q0), Fraction(b, b0))))

    def best(candidates):
        return max(candidates, key=lambda x: (score(*x), x), default=None)

    if rectangular:
        # Integer local_shards is an actual native contract, not power-of-two.
        # Changing the hash shard count does not change owner/key semantics;
        # a new owner/queue allocation still requires live native admission.
        if any(row.get("packet_transport") is not None or plan.get("compact_transport")
               or plan.get("dense_local_direct_rank") or row.get("dense_local_direct_rank")
               for plan, row in zip(report["rank_plans"], report["segment_memory_by_rank"])):
            return None

        def candidates():
            for sh in range(lanes, shards + 1):
                cap = min(q0, min(((size - gap) // (banks * sh) - 4) // stride
                                  for _, gap, size, banks, stride in rectangular))
                batch = min(b0, cap // generators)
                if batch >= 1:
                    yield sh, cap, batch
        chosen = best(candidates())
        if chosen is None:
            return None
        sh, cap, batch = chosen
        limits = [dict(rank=rank, deficit_bytes=gap, field="queue_capacity",
                       limit=((size - gap) // (banks * sh) - 4) // stride)
                  for rank, gap, size, banks, stride in rectangular]
        extra = dict(segment_shard_limits=[
            dict(rank=rank, max_shards=max(0, (size-gap)//(banks*(4+generators*stride))))
            for rank,gap,size,banks,stride in rectangular])
        savings = [dict(rank=rank, deficit_bytes=gap,
                        released_queue_bytes_lower=size-banks*sh*(4+cap*stride))
                   for rank,gap,size,banks,stride in rectangular]
    else:
        # Keep the descriptor/ring headers and shard geometry fixed. Every
        # producer can issue at most batch*G complete rows. If the exact
        # ring receipt is absent, price only the producer and do not assume
        # any saving from the other buffers.
        if any(row.get("packet_transport") is None for row in report["segment_memory_by_rank"]):
            return None
        sh = shards
        bmax = min(b0, q0 // generators, *(rows // generators for _, _, rows, _, _, _ in compact))

        def cap_at(batch):
            cap = q0
            for _, gap, rows, tile, oldcap, ring in compact:
                spare = (rows - batch * generators) * tile - gap
                if ring:
                    cap = min(cap, oldcap + spare // ring)
                elif spare < 0:
                    return -1
            return cap

        def last_true(lo, hi, predicate):
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if predicate(mid):
                    lo = mid
                else:
                    hi = mid - 1
            return lo

        if bmax < 1 or cap_at(1) < generators:
            return None
        bmax = last_true(1, bmax, lambda b: cap_at(b) >= b * generators)
        # b/b0 increases, q(b)/q0 decreases. The lower envelope peaks
        # beside their crossing; extend a q plateau for Pareto efficiency.
        left = last_true(1, bmax, lambda b: b * q0 <= cap_at(b) * b0)
        choices = []
        for b in {1, left, min(left+1,bmax), bmax}:
            q = cap_at(b)
            end = last_true(b, bmax, lambda t: cap_at(t) == q)
            choices.append((sh, q, end))
        chosen = best(choices)
        sh, cap, batch = chosen
        limits = []
        for rank, gap, rows, tile, oldcap, ring in compact:
            # Each limit is conditional on the other selected coordinate.
            # Later recovery tightening never grows that coordinate.
            max_batch = (rows * tile - gap + (oldcap-cap)*ring) // (tile*generators)
            limits.append(dict(rank=rank, deficit_bytes=gap, field="batch", limit=max_batch))
            if ring:
                max_cap = oldcap + ((rows-batch*generators)*tile-gap)//ring
                limits.append(dict(rank=rank, deficit_bytes=gap, field="queue_capacity",
                                   limit=max_cap, carousel_bytes_per_row=ring))
        extra = {}
        savings = [dict(rank=rank, deficit_bytes=gap,
                        released_queue_bytes_lower=(rows-batch*generators)*tile+(oldcap-cap)*ring)
                   for rank,gap,rows,tile,oldcap,ring in compact]
    if chosen == (shards, q0, b0):
        # No actual common control changes; cannot certify a resize.
        return None
    return dict(shards=sh, queue_capacity=cap, batch=batch,
                selection="MEASURED_DEFICIT_RESOURCE_ENVELOPE_V1",
                comparison_scope="SAME_QUEUE_ALLOCATION_CLASS_ONLY",
                retained_fractions=[[x.numerator, x.denominator] for x in score(*chosen)],
                segment_deficit_limits=limits,
                queue_release_lower_by_rank=savings,
                constrained_ranks=sorted({x["rank"] for x in limits}),
                previous_queue_rows_by_rank=[r["actual_queue_capacity"] for r in report["segment_memory_by_rank"]],
                **extra)


def smaller_hash_geometry(report, arm, generators, env):
    """Propose one smaller queue and producer tile from actual per-rank limits.

    A smaller requested batch alone need not resize the packet windows. Cap
    queue rows below the constrained ranks' allocated capacity without
    increasing the ceiling on any other rank. Both the compact
    and rectangular queue layouts are monotone in these bounds and shards.
    This does not certify the total VRAM peak or replace live plan admission.
    """
    from .memory_admission import explicit_frontier_environment

    memory = arm.memory
    if (memory.backend != "segmented24" or memory.workers.cold_history is not None
            or capacity_stop(report) not in {"SEGMENT_MEMORY_BUDGET", "LAYER_CAPACITY_LIMIT",
                                             *_ALLOCATION_STOPS.values()}):
        return None, {"reason": "NOT_A_HASH_VRAM_LIMIT"}
    if explicit_frontier_environment(env):
        return None, {"reason": "EXPLICIT_WORKER_SETTINGS"}
    world = report.get("world")
    plans = report.get("rank_plans")
    ranks = report.get("segment_memory_by_rank")
    if (type(generators) is not int or generators < 1 or type(world) is not int or world < 1
            or not isinstance(plans, list) or not isinstance(ranks, list)
            or len(plans) != world or len(ranks) != world):
        return None, {"reason": "MISSING_RANK_GEOMETRY"}
    for i, (plan, row) in enumerate(zip(plans, ranks)):
        if (not isinstance(plan, dict) or not isinstance(row, dict)
                or type(row.get("rank")) is not int or row["rank"] != i
                or any(type(n) is not int or n <= 0 for n in (
                    plan.get("shards"), plan.get("batch"), row.get("admitted_batch"),
                    row.get("actual_queue_capacity"), row.get("queues_allocated_bytes")))
                or plan["shards"] != plans[0]["shards"] or plan["shards"] > 4096
                or row["admitted_batch"] > plan["batch"]):
            return None, {"reason": "INVALID_RANK_GEOMETRY", "rank": i}
    before = dict(shards=plans[0]["shards"],
                  batch=min(row["admitted_batch"] for row in ranks),
                  queue_capacity=min(row["actual_queue_capacity"] for row in ranks))
    lanes = memory.launch_options.get("owner_lanes") or 1
    measured = (_deficit_envelope(report, generators, before, lanes)
                if memory.strategy == "batch" else None)
    if measured is not None:
        options = dict(memory.launch_options, shards=measured["shards"],
                       _batch=measured["batch"], queue_capacity=measured["queue_capacity"])
        proposed = replace(arm, memory=replace(memory, launch_options=options,
                           reason="SMALLER_HASH_WORKSPACE"), alternatives=())
        return proposed, dict(measured, minimum_observed=before, reason="SMALLER_HASH_WORKSPACE")
    # Unverified legacy proposal: no recognized measured envelope. These
    # conservative controls are not a claim that the observed deficit fits.
    cap = max(generators, before["queue_capacity"] // 2)
    shards = before["shards"]
    if shards % 2 == 0 and shards // 2 >= lanes:
        shards //= 2
    shard_limits = []
    limits = (list(_queue_deficit_limits(report, generators, shards, shard_limits=shard_limits))
              if report["reason"] == "RESOURCE_10" else [])
    floor_evidence = {}
    # Follow the existing halving sequence without launching intermediate
    # jobs. Preserve owner lanes and avoid changing a compact producer plan.
    if shard_limits and all(row.get("packet_transport") is None for row in ranks):
        ceiling = min(item["max_shards"] for item in shard_limits)
        target = shards
        while target > ceiling and target % 2 == 0 and target // 2 >= lanes:
            target //= 2
        if target < shards and target <= ceiling:
            shards = target
            limits = list(_queue_deficit_limits(report, generators, shards))
            floor_evidence["segment_shard_limits"] = shard_limits
    # At the one-parent floor a rectangular queue can still shrink in
    # the shard dimension. Only count ranks whose allocation arithmetic
    # covers their observed deficit at the proposed shard count.
    floor_reducible = {
        item["rank"] for item in limits
        if (item["field"] == "queue_capacity" and shards < before["shards"])
        or (item["field"] == "batch"
            and ranks[item["rank"]]["packet_transport"]["producer_rows"] > generators)
    }
    if cap == before["queue_capacity"] and report["reason"] == "RESOURCE_10":
        # An unconstrained peer at the one-parent floor must not veto a
        # smaller queue on the ranks that actually ran out of memory.
        constrained = []
        for row in ranks:
            detail = row.get("resource_detail")
            if detail is None:
                continue
            if (not isinstance(detail, dict) or type(detail.get("completed_depth")) is not int
                    or detail["completed_depth"] != len(report["layer_sizes"]) - 1
                    or detail.get("reason") not in ("segment_budget", *_ALLOCATION_STOPS)
                    or (row["actual_queue_capacity"] <= cap and row["rank"] not in floor_reducible)):
                return None, {"reason": "NO_SMALLER_QUEUE", "minimum_observed": before}
            constrained.append(row["rank"])
        if constrained:
            floor_evidence.update(constrained_ranks=constrained,
                                  previous_queue_rows_by_rank=[r["actual_queue_capacity"] for r in ranks])
    if cap >= before["queue_capacity"] and not floor_evidence:
        return None, {"reason": "NO_SMALLER_QUEUE", "minimum_observed": before}
    batch = max(1, min(before["batch"] // 2, cap // generators))
    if limits:
        for item in limits:
            if item["field"] == "batch":
                batch = min(batch, item["limit"])
            else:
                cap = min(cap, item["limit"])
        batch = min(batch, cap // generators)
        floor_evidence["segment_deficit_limits"] = limits
    options = dict(memory.launch_options, shards=shards, _batch=batch, queue_capacity=cap)
    proposed = replace(arm, memory=replace(memory, launch_options=options, reason="SMALLER_HASH_WORKSPACE"),
                       alternatives=())
    return proposed, {"minimum_observed": before, "shards": shards, "batch": batch,
                      "queue_capacity": cap, "reason": "SMALLER_HASH_WORKSPACE",
                      "selection": "UNVERIFIED_LEGACY_SHRINK", **floor_evidence}


def _queue_savings(report, geometry):
    """Estimate only the rectangular Queue::new allocation, not a VRAM peak."""
    world = report["world"]
    banks = 2 if world == 1 else 3  # two send buffers and the distributed receive buffer
    old_boxes = banks * world * geometry["minimum_observed"]["shards"]
    new_boxes = banks * world * geometry["shards"]
    released = []
    for plan, row in zip(report["rank_plans"], report["segment_memory_by_rank"]):
        index = row.get("segment_index_allocated_bytes")
        if (plan.get("compact_transport") or row.get("packet_transport") is not None
                or type(index) is not int or index <= 0):
            return None
        # Each box has one u32 counter and q rows of a 32-byte record + payload.
        total = row["queues_allocated_bytes"]
        stride, remainder = divmod(total - 4 * old_boxes, old_boxes * row["actual_queue_capacity"])
        if remainder or stride < 32:
            return None
        saving = total - new_boxes * (4 + geometry["queue_capacity"] * stride)
        released.append(dict(estimated_queue_savings=saving, observed_segment_index_bytes=index))
    return released


def _recovery_observations(execution, archive):
    if not execution or execution.get("reused"):
        return {}
    contract = "STATE_ARCHIVE" if archive else "LAYER_COUNTS"
    if any(execution.get(field, contract) != contract
           for field in ("pilot_result_contract", "requested_result_contract")):
        return {}
    latest = {r["candidate"]: r for r in execution.get("attempts", ()) if r.get("candidate")}
    return {key: row for key, row in latest.items()
            if (not archive or row.get("archive_pilot_output_verified"))
            and not any(row.get(k) for k in ("comparison_excluded", "reused_full_pilot", "admission",
                                              "external_trial_failure", "archive_stop", "capacity_stop"))}


def _full_recovery_times(observations):
    return {key: seconds for key, row in observations.items()
            if row.get("scope") == "FULL_BFS"
            and type(seconds := row.get("native_seconds")) in (float, int)
            and math.isfinite(seconds) and seconds > 0}


def _order_bitmap_prefixes(order, configs, latest, measured, evidence):
    """Reorder tied slots only. A prefix never establishes completion or speed."""
    from .execution_selection import _PREFIX_REASONS

    groups = {}
    for i, key in enumerate(order):
        arm = configs[key]
        if key in measured or arm.memory.backend != "permutation_bitmap" or not arm.rank_domain:
            continue
        row = latest.get(key, {})
        sizes = row.get("layer_sizes")
        seconds = row.get("commit_seconds")
        if (row.get("scope") != "MATCHED_PREFIX" or row.get("reason") not in _PREFIX_REASONS
                or not isinstance(sizes, (list, tuple)) or len(sizes) < 2
                or sizes[0] != 1 or any(type(n) is not int or n <= 0 for n in sizes)
                or row.get("last_depth") != len(sizes) - 1
                or type(seconds) not in (float, int) or not math.isfinite(seconds) or seconds <= 0):
            continue
        group = (arm.rank_domain, int(arm.memory.workers.dense_color_bits or 3), tuple(sizes))
        groups.setdefault(group, []).append(i)
    for (_, _, sizes), slots in groups.items():
        if len(slots) < 2:
            continue
        times = {order[i]: latest[order[i]]["commit_seconds"] for i in slots}
        ranked = sorted(times, key=times.get)
        for i, key in zip(slots, ranked, strict=True):
            order[i] = key
        if evidence is not None:
            evidence.append(dict(layer_sizes=list(sizes), commit_seconds=times, order=ranked))


def recovery_candidates(selected, configs, admitted, execution, *, save_all_states=False, stop=None,
                        prefix_evidence=None):
    """Try one exact, supported plan per distinct storage arrangement."""
    from .execution_selection import admission_only_execution_eligible

    if selected not in configs:
        return []
    seen = {_storage(selected, configs[selected])}
    observations = _recovery_observations(execution, save_all_states)
    measured = _full_recovery_times(observations)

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
    order = sorted(usable, key=priority)
    _order_bitmap_prefixes(order, configs, observations, measured, prefix_evidence)
    for key in order:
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


_WORKSPACE_FIELDS = ("shards", "_batch", "queue_capacity")


def retired_preseed(output, error, *, private_trial=False):
    """Allow a refused admission or a generation whose workers are all retired."""
    from .execution_selection import EXECUTION_MEMORY_REFUSALS
    from .process_control import NativeGraphAdmissionError

    if (not isinstance(error, NativeGraphAdmissionError) or error.native_code not in EXECUTION_MEMORY_REFUSALS
            or error.retained_rank_output is not None):
        return False
    output = Path(output)
    if not output.exists():
        return error.drained_rank_output is None
    # A discarded private retry can contain a provisional terminal buffer.
    # Only a sealed report or archive commits it. Never displace a user's
    # existing terminal file when no earlier report has been retained.
    return (error.drained_rank_output == output.absolute() and output.is_dir()
            and (private_trial or not (output / "states.json").exists())
            and not any((output / name).exists() for name in ("report.json", "state-archive.json"))
            and not any(output.glob("rank-*/report.json")))


def preseed_attempt(key, code):
    """There was no committed layer, even at depth zero."""
    return dict(candidate=key, status="REFUSED", reason=code, stage="PRE_SEED")


def preseed_candidates(execution, configs, admitted, refusal, *, save_all_states=False):
    """Enumerate alternate placements only after a typed, retired memory refusal."""
    from .execution_selection import EXECUTION_MEMORY_REFUSALS

    if refusal not in EXECUTION_MEMORY_REFUSALS:
        return []
    return recovery_candidates(execution["selected"], configs, admitted, execution,
                               save_all_states=save_all_states, stop=refusal)


def _workspace_key(configs, admitted, key, arm):
    """Reuse an admitted equivalent or register a new proposal for live admission."""
    # A Registry hit can pin the same geometry as a catalog entry. Never
    # promote a timeout or a previous refusal to a positive admission.
    known = False
    for name, candidate in configs.items():
        if (_storage(name, candidate) == _storage(key, arm) and all(
                candidate.memory.launch_options.get(field) == arm.memory.launch_options[field]
                for field in _WORKSPACE_FIELDS)):
            if admitted.get(name) is True:
                return name
            known = True
    if known or key in configs or key in admitted:
        return None
    configs[key] = arm
    return key


def _mapped_workspace(choices, configs, admitted, smaller):
    """Combine the admitted Batch host budget with the smaller queue limits once."""
    mapped = "hash_index_mapped"
    if mapped not in choices or smaller.memory.strategy != "batch":
        return None
    base = configs[mapped]
    memory = base.memory
    workers = memory.workers
    limits = {k: smaller.memory.launch_options[k] for k in _WORKSPACE_FIELDS}
    if (base.preset != "maxmemory" or memory.backend != "segmented24" or memory.strategy != "batch"
            or workers.hash_index_vram_bytes != "0" or workers.hash_index_host_bytes in (None, "0")
            or workers.cold_history is not None or any(k in memory.launch_options for k in limits)
            or limits["shards"] < (memory.launch_options.get("owner_lanes") or 1)):
        return None
    # Inherit only the queue geometry from the stopped plan. In particular
    # never overlay a Registry worker's VRAM-only settings on the mapped index.
    combined = replace(memory, reason="SMALLER_MAPPED_HASH_WORKSPACE",
                       launch_options=dict(memory.launch_options, **limits))
    return _workspace_key(configs, admitted, "hash_index_mapped_geometry",
                          replace(base, memory=combined, alternatives=()))


def _schedule_mapped_resize(pending, attempts, configs, admitted, arm, resident):
    """A rejected device resize says nothing about its host-index counterpart."""
    mapped = "hash_index_mapped"
    stopped = any(row["candidate"] == mapped and row.get("capacity_stop") for row in attempts)
    if (mapped not in configs or admitted.get(mapped) is not True
            or (mapped not in pending and not stopped)
            or _storage(mapped, configs[mapped]) == _storage("hash_capacity_geometry", arm)):
        return None
    combined = _mapped_workspace([mapped], configs, admitted, arm)
    if combined is None or any(row["candidate"] == combined for row in attempts):
        return None
    if combined not in pending:
        last = max((i for i, k in enumerate(pending) if k in (mapped, resident)), default=None)
        index = last + 1 if last is not None else next(
            (i for i, k in enumerate(pending)
             if k in configs and configs[k].memory.workers.cold_history is not None), len(pending))
        pending.insert(index, combined)
    return combined


def recovery_portfolio(report, execution, configs, admitted, *, save_all_states, generators=None, env=None):
    """List distinct storage plans and bounded workspace combinations for live admission."""
    from .memory_admission import explicit_frontier_environment, mapped_packed_affine_recovery

    first = execution["selected"]
    stop = capacity_stop(report)
    if not stop or first not in configs:
        return [], None
    choices = recovery_candidates(first, configs, admitted, execution, save_all_states=save_all_states, stop=stop)
    if generators is None:
        return choices, None
    # Include the stopped plan itself as an operand. It is absent from choices
    # even when it supplies exactly the codec or the RAM allowance we need.
    mapped = "hash_index_mapped"
    if (stop in {"SEGMENT_MEMORY_BUDGET", *_ALLOCATION_STOPS.values()}
            and mapped in configs and admitted.get(mapped) is True
            and not explicit_frontier_environment(env or {})):
        tried = {_storage(k, configs[k]) for k in (first, *choices)}
        for source in (first, *choices):
            if not configs[source].memory.workers.affine_packed or admitted.get(source) is not True:
                continue
            packed = mapped_packed_affine_recovery(
                configs[source], configs[mapped], save_all_states=save_all_states)
            if packed is None:
                continue
            name = packed.recipe.candidate
            placement = _storage(name, packed)
            if name in configs or name in admitted or placement in tried:
                continue
            # Keep measured and bitmap alternatives ahead of this unmeasured
            # proposal. When either operand stopped, preserve it on the next
            # hash attempt. Otherwise try the two individual changes first.
            if first in (source, mapped):
                proved = _full_recovery_times(_recovery_observations(execution, save_all_states))
                index = next((i for i, k in enumerate(choices)
                              if k not in proved and configs[k].memory.backend == "segmented24"), len(choices))
            else:
                index = max(choices.index(k) for k in (source, mapped) if k in choices) + 1
            configs[name] = packed  # both launchers still readmit the combined plan
            choices.insert(index, name)
            tried.add(placement)
    arm, geometry = smaller_hash_geometry(report, configs[first], generators, env or {})
    if arm is None:
        return choices, geometry
    if first in {"registry_counts", "registry_archive"}:
        # Only a direct resize of the original Registry run may inherit
        # its process settings. Later retries have independent worker ABIs.
        arm = replace(arm, memory=replace(arm.memory, reason="SMALLER_REGISTRY_WORKSPACE"))
    key = _workspace_key(configs, admitted, "hash_capacity_geometry", arm)
    if key is None:
        combined = _schedule_mapped_resize(choices, (), configs, admitted, arm, None)
        if combined is not None:
            return choices, dict(geometry, mapped_candidate=combined, resident_resize="NOT_AVAILABLE")
        return choices, dict(geometry, reason="GEOMETRY_NOT_ADMITTED")
    if key not in choices:
        # Prefer a resident queue reduction to moving the index off the GPU
        # only if it saves more than the entire observed index on every rank.
        estimates = _queue_savings(report, geometry)
        prefer_queue = bool(estimates) and all(
            row["estimated_queue_savings"] > row["observed_segment_index_bytes"] for row in estimates)
        if estimates:
            geometry.update(estimates_by_rank=estimates, prefer_before_mapped_index=prefer_queue)
        proved = _full_recovery_times(_recovery_observations(execution, save_all_states))
        index = len(choices)
        for i, name in enumerate(choices):
            candidate = configs[name].memory
            if candidate.workers.cold_history is not None or (
                    prefer_queue and name not in proved and candidate.backend == "segmented24"
                    and not candidate.workers.affine_packed):
                index = i
                break
        choices.insert(index, key)
    combined = _schedule_mapped_resize(choices, (), configs, admitted, arm, key)
    if combined is not None:
        geometry["mapped_candidate"] = combined
    return choices, dict(geometry, candidate=key)


def extend_hash_workspace(workspace, pending, attempts, report, key, configs, admitted, generators, env):
    """Use the first actionable queue observation, even if it comes from a retry."""
    # The initial resize came from a different index placement. By the time
    # the mapped arm runs, live admission may already have tightened every
    # queue at least as far. Never discard a change of sharding or a saving
    # on even one rank. Only prune our own derived proposal.
    if key == "hash_index_mapped" and workspace:
        name = workspace.get("mapped_candidate")
        if (name == "hash_index_mapped_geometry" and name in pending and name in configs
                and configs[name].memory.reason == "SMALLER_MAPPED_HASH_WORKSPACE"):
            limits = configs[name].memory.launch_options
            rows = report.get("segment_memory_by_rank")
            plans = report.get("rank_plans")
            redundant = (isinstance(rows, list) and isinstance(plans, list)
                    and len(rows) == len(plans) == report.get("world") and rows
                    and all(isinstance(plan, dict) and isinstance(row, dict)
                            and row.get("rank") == i and plan.get("shards") == limits["shards"]
                            and type(row.get("admitted_batch")) is int
                            and 0 < row["admitted_batch"] <= limits["_batch"]
                            and type(row.get("actual_queue_capacity")) is int
                            and 0 < row["actual_queue_capacity"] <= limits["queue_capacity"]
                            for i, (plan, row) in enumerate(zip(plans, rows))))
            # The mapped index has its own allocation costs. Even a proposal
            # that saves some VRAM can miss its measured segment deficit.
            # Tighten the untried slot, never enlarge it or add a restart.
            if (generators is not None and name not in admitted and admitted.get(key) is True
                    and not any(a["candidate"] == name for a in attempts)):
                smaller, geometry = smaller_hash_geometry(report, configs[key], generators, env or {})
                deficits = geometry.get("segment_deficit_limits", ())
                if smaller is not None and deficits and (redundant or geometry["shards"] == limits["shards"]):
                    insufficient = any(limits["_batch" if item["field"] == "batch" else "queue_capacity"]
                                       > item["limit"] for item in deficits)
                    if redundant or insufficient:
                        cap = min(limits["queue_capacity"], geometry["queue_capacity"])
                        batch = min(limits["_batch"], geometry["batch"], cap // generators)
                        options = dict(smaller.memory.launch_options, queue_capacity=cap, _batch=batch)
                        smaller = replace(smaller, memory=replace(smaller.memory, launch_options=options))
                        alternatives = {k: v for k, v in configs.items() if k != name}
                        if _mapped_workspace([key], alternatives, admitted, smaller) == name:
                            configs[name] = alternatives[name]
                            return dict(workspace, mapped_resize=dict(geometry, observed_on=key, candidate=name,
                                                                      queue_capacity=cap, batch=batch))
            if redundant:
                pending.remove(name)
                workspace = dict(workspace, mapped_skip_reason="NO_SMALLER_LIVE_WORKSPACE")
    if generators is None or any((workspace or {}).get(field) is not None
                                 for field in ("candidate", "mapped_candidate")):
        return workspace
    arm, geometry = smaller_hash_geometry(report, configs[key], generators, env or {})
    if arm is None:
        return workspace
    name = _workspace_key(configs, admitted, "hash_capacity_geometry", arm)
    if any(row["candidate"] == name for row in attempts):
        name = None
    if name is not None and name not in pending:
        index = next((i for i, k in enumerate(pending)
                      if k in configs and configs[k].memory.workers.cold_history is not None), len(pending))
        pending.insert(index, name)
    combined = _schedule_mapped_resize(pending, attempts, configs, admitted, arm, name)
    if combined is not None:
        geometry["mapped_candidate"] = combined
    if name is None:
        if combined is None:
            return workspace
        return dict(geometry, resident_resize="NOT_AVAILABLE", observed_on=key)
    return dict(geometry, candidate=name, observed_on=key)


def _anchor_ball_floor(start, generators, depth):
    """Count injective words from a chain of point stabilizers.

    At each stage keep one word per destination of a unique symbol.
    Recurse using only generators fixing its seed position. Apply the
    recursive word FIRST, then the chosen word. The final symbol position
    identifies that last word, and a permutation preserves distinctions
    among its inputs. Thus the product counts distinct states even when
    the moves overlap. We never require inverse edges or a free action.
    """
    from collections import Counter, defaultdict

    from .workload_geometry import _convolve_layers

    frequencies = Counter(start)
    anchors = [i for i, value in enumerate(start) if frequencies[value] == 1]
    # Gather convention: the token at source travels to destination.
    edges = defaultdict(list)
    for label, move in enumerate(generators):
        for dst, src in enumerate(move):
            if src != dst:
                edges[src].append((label, dst))
    disabled = set()
    sizes = [1]
    budget = 32768
    # Prefer anchors that retire few moves, e.g. leaves of a swap tree.
    for anchor in sorted((i for i in anchors if i in edges), key=lambda i: len(edges[i])):
        seen = {anchor}
        frontier = [anchor]
        counts = [1]
        while frontier and len(counts) <= depth:
            cost = sum(len(edges[i]) for i in frontier)
            if cost + len(sizes) * (len(counts) + 1) > budget:
                break
            budget -= cost
            frontier = {dst for i in frontier for g, dst in edges[i]
                        if g not in disabled and dst not in seen}
            if frontier:
                seen.update(frontier)
                counts.append(len(frontier))
        if len(counts) == 1:
            if budget <= 0:
                break
            continue
        budget -= len(sizes) * len(counts)
        if budget < 0:
            break
        disabled.update(g for g, _ in edges[anchor])
        sizes = _convolve_layers(sizes, counts)[:depth + 1]
        if sum(sizes) >= 1 << 64:
            return 1 << 64
        if len(disabled) == len(generators):
            break
    # Repeated labels identify sets, not individual tokens. A move that
    # permutes the seed set internally remains legal in the next factor.
    # Only project small sets and spend the unused part of the same budget.
    groups = defaultdict(list)
    if budget > 0 and len(disabled) < len(generators):
        for i, value in enumerate(start):
            if 2 <= frequencies[value] <= 16:
                groups[value].append(i)
    for positions in sorted(groups.values(), key=len):
        seed = frozenset(positions)
        seen = {seed}
        frontier = [seed]
        counts = [1]
        retired = set()
        while frontier and len(counts) <= depth:
            fresh = set()
            for state in frontier:
                # Only labels touching an occupied position can change it.
                # Apply all moves of a label simultaneously, including cycles.
                changes = defaultdict(dict)
                budget -= sum(len(edges[i]) for i in state)
                if budget < 0:
                    break
                for i in state:
                    for label, dst in edges[i]:
                        if label not in disabled:
                            changes[label][i] = dst
                budget -= len(changes) * len(state)
                if budget < 0:
                    break
                for label, mapping in changes.items():
                    child = frozenset(mapping.get(i, i) for i in state)
                    if state == seed and child != seed:
                        retired.add(label)
                    if child not in seen:
                        fresh.add(child)
            if budget < 0 or not fresh:
                break
            seen.update(fresh)
            counts.append(len(fresh))
            frontier = fresh
        if len(counts) > 1:
            # Even if a later wave exhausted the budget, the first wave
            # was complete and certified every remaining seed stabilizer.
            if len(sizes) * len(counts) > 32768:
                break
            budget -= len(sizes) * len(counts)
            disabled.update(retired)
            sizes = _convolve_layers(sizes, counts)[:depth + 1]
            if sum(sizes) >= 1 << 64:
                return 1 << 64
        if budget <= 0 or len(disabled) == len(generators):
            break
    return sum(sizes)


def _ball_floor(graph, depth):
    """Reuse one certified bound across disk and per-plan VRAM admission."""
    from .graph_definition import GraphDefinition

    if not isinstance(graph, GraphDefinition):
        return 0
    cached = getattr(graph, "_recovery_ball", None)
    if cached is not None and cached[0] == depth:
        return cached[1]
    floor = _compute_ball_floor(graph, depth)
    # GraphDefinition owns a validated deep copy. Publish a single tuple
    # so concurrent requests cannot mix a depth and another call's bound.
    graph._recovery_ball = (depth, floor)
    return floor


def _compute_ball_floor(graph, depth):
    """Distinct witnesses reachable within depth, never a forecast of layer size."""
    from .matrix_residue import radix_ball_floor

    if graph.action_kind != "permutation":
        return radix_ball_floor(graph, depth)
    if depth < 1 or graph.state_elements * graph.generator_count > 250_000:
        return 0
    # Choose disjoint supports. Every word in one block leaves all the
    # others unchanged. Extra edges (even across blocks) can shorten these
    # witnesses, but cannot remove states from the ball.
    groups = {}
    start = graph.start
    for move in graph._data["action"]["generators"]:
        support = tuple(i for i, j in enumerate(move) if i != j)
        if not 2 <= len(support) <= 16:
            continue
        index = {j: i for i, j in enumerate(support)}
        groups.setdefault(support, set()).add(tuple(index[move[i]] for i in support))
    used = set()
    sizes = [1]
    remaining = 16384
    for support in sorted(groups, key=len):
        if not used.isdisjoint(support):
            continue
        seed = tuple(start[i] for i in support)
        seen = {seed}
        frontier = [seed]
        counts = [1]
        moves = groups[support]
        while frontier and len(counts) <= min(depth, 32):
            cost = len(frontier) * len(moves)
            if cost > remaining:
                break
            remaining -= cost
            fresh = {tuple(x[j] for j in move) for x in frontier for move in moves} - seen
            if not fresh:
                break
            seen.update(fresh)
            counts.append(len(fresh))
            frontier = fresh
        if len(counts) == 1:
            continue
        # Truncating either the local search or the product only drops
        # witnesses. Bound both the convolution work and integer width.
        if len(counts) * len(sizes) > remaining:
            break
        remaining -= len(counts) * len(sizes)
        from .workload_geometry import _convolve_layers

        sizes = _convolve_layers(sizes, counts)[:depth + 1]
        used.update(support)
        if sum(sizes) >= 1 << 64:
            return 1 << 64
    # Both constructions can witness the same states. Never add them.
    return max(sum(sizes), _anchor_ball_floor(start, graph._data["action"]["generators"], depth))


def recovery_geometry_options(key, arm, retained=None, graph=None):
    options = arm.memory.launch_options
    shape = options.get("shards"), options.get("_batch")
    result = {} if shape == (None, None) else {"geometry_by_arm": {key: shape}}
    workers = arm.memory.workers
    if (retained and arm.memory.backend == "segmented24" and workers.cold_history is None
            and not workers.affine_packed):
        result["resident_prefix_rows"] = sum(retained["layer_sizes"])
        if graph is not None:
            # A strictly larger ball also proves the retained frontier
            # cannot terminate the BFS without committing another layer.
            floor = _ball_floor(graph, len(retained["layer_sizes"]))
            if floor > result["resident_prefix_rows"]:
                result["resident_next_rows"] = floor
    return result


def resident_hash_ceiling(graph, plan, inventory, env):
    """Necessary physical storage for the admitted, unpacked device HASH.

    A sorted row keeps the state, a u64 key and a u32 position. Unsorted
    layouts need at least two u64 slots per state. Count *all* device RAM,
    even live allocations, so releasing a cache cannot invalidate the bound.
    """
    if (env.get("MGBFS_EXPERIMENTAL_SEGMENTED24") != "1" or env.get("MGBFS_EXPERIMENTAL_BITMAP") == "1"
            or env.get("MGBFS_SEGMENT_HISTORY_DIRECTORY") is not None
            or env.get("MGBFS_SEGMENT_AFFINE_PACKED_EXPECTED") is not None
            or env.get("MGBFS_SEGMENT_RESIDENT_ALPHABET8") == "1"
            or plan.get("graph_digest") != graph.digest() or not inventory):
        return None
    ranks = plan.get("rank_plans")
    if not isinstance(ranks, list) or len(ranks) != len(inventory):
        return None
    totals, row_bytes, devices = [], [], []
    for rank, device in zip(ranks, inventory):
        if not isinstance(rank, dict) or not isinstance(device, dict):
            return None
        total, number = device.get("total_bytes"), device.get("device")
        width, item = rank.get("elements"), rank.get("state_bytes")
        if (type(total) is not int or total <= 0 or type(number) is not int or number < 0
                or type(width) is not int or width != graph.state_elements or width <= 0
                or type(item) is not int or item not in (1, 8) or rank.get("resident_state") is not None
                or rank.get("history_algorithm") != "HASH" or rank.get("world") != len(inventory)
                or type(rank.get("history_layers")) is not int or rank["history_layers"] not in (1, 3)):
            return None
        totals.append(total)
        row_bytes.append(width * item + 12)
        devices.append(number)
    if (devices != plan.get("devices") or len(set(devices)) != len(devices)
            or len(set(row_bytes)) != 1):
        return None
    rows = sum(total // size for total, size in zip(totals, row_bytes))
    if 0 < rows < 1 << 64:
        return dict(total_bytes_by_rank=totals, minimum_bytes_per_row=row_bytes[0], optimistic_rows=rows)
    return None


def resident_prefix_refusal(plan, inventory, env, rows, next_rows=None):
    """Optimistic upper bound for v1 full-history device hash segments."""
    ranks = plan.get("rank_plans") or ()
    if (not rows or not inventory or len(ranks) != len(inventory)
            or env.get("MGBFS_EXPERIMENTAL_BITMAP") == "1"
            or env.get("MGBFS_SEGMENT_HISTORY_DIRECTORY")
            or env.get("MGBFS_SEGMENT_AFFINE_PACKED_EXPECTED")):
        return None
    ceiling = 0
    for rank, device in zip(ranks, inventory):
        if not isinstance(rank, dict) or not isinstance(device, dict):
            return None
        width, item = rank.get("elements"), rank.get("state_bytes")
        free, reserve = device.get("free_bytes"), device.get("additional_reserve_bytes")
        if (rank.get("history_algorithm") != "HASH" or rank.get("history_layers") != 1
                or rank.get("world") != len(inventory) or rank.get("resident_state") is not None
                or type(width) is not int or width <= 0 or type(item) is not int or item not in (1, 8)
                or type(free) is not int or free < 0 or type(reserve) is not int or reserve < 0):
            return None
        # SegmentLayout::sorted has 8-byte keys and 4-byte positions.
        # Unsorted hash uses at least two 8-byte slots per row. The optional
        # mapped lookup index is separate from this resident allocation.
        # Credit every reusable byte and assume perfect owner balance, no
        # queue/scratch costs and at most the warm communicator reserve.
        ceiling += max(0, free - min(reserve, 256 << 20)) // (width * item + 12)
    if ceiling < rows:
        return dict(status="NATIVE_ADMISSION_REFUSED", reason="RESIDENT_PREFIX_EXCEEDS_CAPACITY",
                    minimum_rows=rows, optimistic_rows=ceiling)
    if next_rows is not None and ceiling < next_rows:
        return dict(status="NATIVE_ADMISSION_REFUSED", reason="RESIDENT_NEXT_BALL_EXCEEDS_CAPACITY",
                    minimum_rows=next_rows, optimistic_rows=ceiling)
    return None


def recovery_environment(env, registry, memory):
    """Only the narrower version of a Registry plan retains its worker ABI."""
    if registry is None or memory.reason != "SMALLER_REGISTRY_WORKSPACE":
        return env
    settings = dict(registry.settings)
    settings["MGBFS_SEGMENT_QUEUE_CAP"] = str(memory.launch_options["queue_capacity"])
    return dict(env, **settings)


def check_overlap(previous, current):
    a, b = previous["layer_sizes"], current["layer_sizes"]
    n = min(len(a), len(b))
    if (not n or list(a[:n]) != list(b[:n]) or current.get("graph_digest") != previous.get("graph_digest")
            or current.get("status") == "COMPLETE" and len(b) < len(a)
            or previous.get("status") == "COMPLETE" and len(a) < len(b)):
        raise RuntimeError("CAPACITY_RECOVERY_PREFIX_MISMATCH")


def check_recovery_reference(initial, report):
    """Keep the original plan's full layer counts across storage changes."""
    # A readmitted plan can stop before its earlier complete BFS. The
    # replacement does not inherit its timing or geometry, but must agree
    # even on layers beyond the current memory stop.
    known = initial.get("completed_candidate_layer_sizes")
    if known and initial["selected"] == initial.get("completed_candidate"):
        from .execution_selection import _check_prefix

        _check_prefix(tuple(report["layer_sizes"]), report["status"] == "COMPLETE", tuple(known), True)


def archive_restart_eligible(previous, current):
    """Compare verified generations after checking their common BFS prefix.

    A structured disk limit can leave exactly one counted layer outside
    the sealed archive. Keep the whole run only if the strictly longer
    archive prefix is itself usable. Never splice counts and files.
    """
    from .traversal_receipt import _archive_prefix

    archive = current.get("state_archive")
    if not archive:
        raise RuntimeError("CAPACITY_RECOVERY_MISSING_ARCHIVE")
    if current.get("reason") != "STATE_ARCHIVE_DISK_BUDGET":
        return archive["layer_sizes"] == current["layer_sizes"]
    if current.get("state_archive_failed_depth") is None:
        raise RuntimeError("CAPACITY_RECOVERY_DISK_PREFIX_UNVERIFIED")
    sizes = _archive_prefix(current, archive.get("completed_through_depth"))
    if (archive.get("archive_status") != "INCOMPLETE" or archive.get("layer_sizes") != sizes
            or archive.get("rows") != sum(sizes) or archive.get("graph_digest") != current["graph_digest"]
            or archive.get("state_width") != previous["state_archive"]["state_width"]):
        raise RuntimeError("CAPACITY_RECOVERY_DISK_PREFIX_UNVERIFIED")
    return len(sizes) > len(previous["state_archive"]["layer_sizes"])


def recovery_selection(previous, key, arm):
    from .memory_admission import bind_traversal_recipe

    fresh = {k: previous[k] for k in ("cpu_prefix", "candidates", "excluded", "attempts", "seconds",
                                      "pilot_capacity_replan", "cache_decision", "pilot_skip_reason")
             if k in previous}
    # This describes the original portfolio, not a speed or winner claim.
    if previous.get("final_round_skipped") == "ALL_PILOTS_CAPACITY_STOPPED":
        fresh["final_round_skipped"] = previous["final_round_skipped"]
    fresh.update(status="CAPACITY_REPLANNED", selected=key,
                 speed_status="UNVERIFIED", public_balanced_slowdown_status="UNVERIFIED",
                 launch_memory_preset=arm.preset, launch_memory_backend=arm.memory.backend,
                 launch_segment_strategy=arm.memory.strategy)
    bind_traversal_recipe(fresh, key, arm)
    return fresh


def attempt_record(key, report):
    sizes = report.get("layer_sizes") or ()
    attempt = dict(candidate=key, status=report.get("status"), reason=report.get("reason"),
                   capacity_stop=capacity_stop(report), completed_depth=len(sizes)-1,
                   states=sum(sizes), native_seconds=report.get("bfs_seconds"))
    archive = report.get("state_archive")
    if isinstance(archive, dict) and "completed_through_depth" in archive:
        attempt["archive_completed_through_depth"] = archive["completed_through_depth"]
        restored = [row.get("archive_restored_through_depth") for row in report.get("segment_memory_by_rank", ())]
        if any(depth is not None for depth in restored):
            if (len(restored) != report.get("world") or any(type(depth) is not int or depth != restored[0]
                                                           or depth < 0 or depth >= len(sizes) for depth in restored)):
                raise RuntimeError("CAPACITY_RECOVERY_CHECKPOINT_DEPTH")
            if restored[0] > 0:
                attempt["archive_restored_through_depth"] = restored[0]
    fields = ("hash_index_mapped_host_limit_bytes", "hash_snapshot_mapped_peak_bytes",
              "hash_snapshot_mapped_host_bytes", "rank", "admitted_batch", "actual_queue_capacity", "queues_allocated_bytes",
              "segment_index_allocated_bytes", "hash_snapshot_mapped_host_installations",
              "hash_snapshot_reused_prefix_rows", "hash_snapshot_reused_prefix_rebuilds",
              "packet_capacity_drained")
    rows = report.get("segment_memory_by_rank") or ()
    if rows and all(isinstance(row, dict) and "queues_allocated_bytes" in row for row in rows):
        snapshots = attempt["workspace_by_rank"] = []
        plans = report.get("rank_plans")
        for i, row in enumerate(rows):
            snapshot = {k: row[k] for k in fields if k in row}
            snapshots.append(snapshot)
            if (isinstance(plans, list) and len(plans) == len(rows) and row.get("rank") == i
                    and isinstance(plans[i], dict)):
                snapshot["rank_plan"] = {k: plans[i][k] for k in ("shards", "batch", "compact_transport")
                                         if k in plans[i]}
            packet = row.get("packet_transport")
            if isinstance(packet, dict):
                snapshot["packet_transport"] = {k: packet[k] for k in (
                    "producer_layout", "producer_slots", "producer_rows", "producer_queue_allocated_bytes",
                    *_RING_FIELDS)
                    if k in packet}
            if attempt["capacity_stop"] == "SEGMENT_MEMORY_BUDGET":
                gap = _segment_deficit(row, attempt["completed_depth"])
                if gap is not None:
                    detail = row["resource_detail"]
                    snapshot["segment_deficit_bytes"] = gap
                    snapshot["resource_detail"] = {k: detail[k] for k in (
                        "reason", "completed_depth", "target_depth", "shard", "descriptor_transient_bytes",
                        *_SEGMENT_BYTES) if k in detail}
    return attempt


def annotate_recovery(report, attempts, *, selected=None, selected_index=None):
    """Keep the public capacity result separate from timing and pilot evidence."""
    receipt = dict(status="COMPLETE" if report["status"] == "COMPLETE" else "INCOMPLETE",
                   mode="RESTART_FROM_SEED", attempts=list(attempts), speed_status="UNVERIFIED",
                   completed_depth=len(report["layer_sizes"]) - 1)
    # Each report already accounts for parallel ranks. Sum sequential
    # traversals, including trials discarded after an earlier memory stop.
    seconds = [row.get("native_seconds") for row in attempts
               if row.get("status") != "NOT_ADMITTED" and row.get("stage") != "PRE_SEED"]
    total = None
    if seconds and all(type(s) in (int, float) and 0 <= s < math.inf for s in seconds):
        elapsed = sum(seconds)
        if elapsed < math.inf:
            total = elapsed
    receipt["native_attempts_seconds"] = total
    receipt["new_states_per_native_second"] = (
        (sum(report["layer_sizes"]) - 1) / total if total else None
    )
    archive = report.get("state_archive")
    if isinstance(archive, dict) and "completed_through_depth" in archive:
        receipt["archive_completed_through_depth"] = archive["completed_through_depth"]
    if selected is not None:
        receipt["selected"] = selected
        if selected_index is not None:
            winning = attempts[selected_index]
            if winning["candidate"] != selected or winning.get("completed_depth") != receipt["completed_depth"]:
                raise RuntimeError("CAPACITY_RECOVERY_SELECTED_ATTEMPT_MISMATCH")
            receipt["selected_attempt_index"] = selected_index
        else:
            winning = next((row for row in attempts if row["candidate"] == selected), {})
        if "archive_restored_through_depth" in winning:
            receipt.update(mode="ARCHIVE_CHECKPOINT",
                           archive_restored_through_depth=winning["archive_restored_through_depth"])
    report["capacity_recovery"] = receipt
    return receipt


_archive_source = ContextVar("archive_source", default=None)


@contextmanager
def _archive_retry_source(output, report, guard, arm, env, *, external=False):
    """Expose one sealed generation only inside this synchronous local trial."""
    source = None
    if (guard is not None and report is not None and arm.memory.backend == "segmented24"
            and arm.memory.strategy == "batch" and not arm.memory.workers.affine_packed
            and arm.memory.workers.cold_history is None and "MGBFS_SEGMENT_TEST_HASH_BITS" not in (env or {})):
        source = (output, report, guard, external)
    token = _archive_source.set(source)
    try:
        yield
    finally:
        _archive_source.reset(token)


def bind_archive_checkpoint(config):
    """The high hash bits choose a rank. The lower bits may be resharded locally."""
    source = _archive_source.get()
    if source is None:
        return
    output, report, guard, external = source
    world = report.get("world")
    cuts = report.get("owner_cuts")
    memory = report.get("segment_memory_by_rank")
    archive = report.get("state_archive") or {}
    sizes = archive.get("layer_sizes")
    ranks = archive.get("ranks")
    if (type(world) is not int or world < 2 or len(config.get("devices", ())) != world
            or report.get("graph_digest") != config["graph_digest"]
            or archive.get("graph_digest") != config["graph_digest"]
            or archive.get("archive_status") != "INCOMPLETE"
            or not isinstance(sizes, list) or len(sizes) < 2 or sizes != report.get("layer_sizes")
            or not isinstance(ranks, list) or len(ranks) != world
            or not isinstance(cuts, list) or len(cuts) != world + 1 or not config.get("owner_cuts")
            or not external and cuts != config["owner_cuts"]
            or any(type(c) is not int for c in cuts) or cuts[0] != 0 or cuts[-1] != 1 << 32
            or any(a >= b for a, b in zip(cuts, cuts[1:]))
            or not isinstance(memory, list) or len(memory) != world
            or any(row.get("rank") != i or row.get("resident_codec") != "unpacked-soa"
                   or row.get("admitted_owner_cuts", cuts) != cuts for i, row in enumerate(memory))):
        return
    if not guard():
        raise RuntimeError("CAPACITY_RECOVERY_CHECKPOINT_CHANGED")
    root = str(Path(output).resolve())
    field = "archive_checkpoint"
    if external:
        # The publication protocol relocates rank zero only. Other ranks
        # retain their own immutable generation, possibly on another host.
        from .traversal_receipt import _RANK_MANIFEST, _rank_location

        roots = [root]
        for i, row in enumerate(ranks[1:], 1):
            manifest = _rank_location(Path(root), row["path"])
            if (not manifest.is_absolute() or ".." in manifest.parts
                    or manifest.parts[-3:] != (f"rank-{i}", *Path(_RANK_MANIFEST).parts)):
                raise RuntimeError("CLUSTER_CAPACITY_ARCHIVE_LOCATION")
            roots.append(str(manifest.parents[2]))
        root = roots
        field = "external_archive_checkpoint"
    config[field] = dict(root=root, graph_digest=config["graph_digest"], layer_sizes=list(sizes),
                         manifests=[r["manifest_sha256"] for r in ranks], owner_cuts=list(cuts))


def archive_retry_guard(output, report, graph_digest, *, locator=None):
    """Bind error evidence to the retained files, never to a tentative retry.

    Remote files have already participated in the vote on locator. Only
    inspect the coordinator's own files in that case. Keep payload checksums
    streaming at layer read time, without rereading the full graph on error.
    """
    from stat import S_ISREG
    from .traversal_receipt import (
        _ARCHIVE, _RANK_FILES, _RANK_MANIFEST, _checked_column_ranks, _verified_locator, _verify_rank_manifest,
    )

    if report is None:
        return None

    def snapshot(*, verify):
        root = output.resolve()
        archive = report["state_archive"]
        digest = archive["manifest_sha256"]
        if (archive["schema"] != 1 or report["status"] != "INCOMPLETE"
                or graph_digest != report["graph_digest"] or locator is not None and digest != locator):
            return None
        paths = [(root / _ARCHIVE, None)]
        manifests = []
        for i, row in enumerate(archive["ranks"]):
            if locator is not None and i:
                continue
            relative = Path(f"rank-{i}") / _RANK_MANIFEST
            if locator is None and report["world"] == 1 and row["path"] == _RANK_MANIFEST:
                relative = Path(_RANK_MANIFEST)
            path = root / relative
            if Path(row["path"]) != relative or path.resolve() != path:
                return None
            manifests.append((path, row))
            paths.append((path, None))
            paths.extend((path.parent / name, row[key]["bytes"]) for key, name in _RANK_FILES.items())
        stamps = []
        for path, expected in paths:
            s = path.lstat()
            if not S_ISREG(s.st_mode) or expected is not None and s.st_size != expected:
                return None
            stamps.append((s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns))
        if verify:
            _verified_locator(root, archive)
            _checked_column_ranks(root, archive, report)
            for path, row in manifests:
                _verify_rank_manifest(path, row)
        return digest, tuple(stamps)

    try:
        held = snapshot(verify=False)
    except Exception:
        held = None
    return lambda: held is not None and held == snapshot(verify=True)


@contextmanager
def counts_retry_evidence(attempts, candidate, selected, retained, output, *, stage, archive_guard=None):
    """Keep the last verified generation visible on a fatal retry error.

    Never turn a broken launch or a disagreement into permission to continue.
    A tentative receipt appended before a collective vote is not a verified
    attempt. A projected archive also needs the identity of the retained
    locator after the archive transaction rolls back.
    """
    if output is None:
        yield
        return
    previous = len(attempts)
    try:
        yield
    except Exception as error:
        failed = dict(candidate=candidate, stage=stage, status="ERROR",
                      reason=getattr(error, "native_code", None) or type(error).__name__)
        error.capacity_attempts = [*attempts[:previous], failed]
        error.capacity_best_prefix = None
        valid = retained is not None
        if valid and archive_guard is not None:
            try:
                valid = archive_guard()
            except Exception:
                # A corrupt locator must neither replace the original error
                # nor turn the failed attempt into evidence for publication.
                valid = False
        if valid:
            error.capacity_best_prefix = dict(
                candidate=selected, output=str(output.absolute()), graph_digest=retained.get("graph_digest"),
                states_sha256=retained.get("states_sha256"), completed_depth=len(retained["layer_sizes"]) - 1,
                layer_sizes=list(retained["layer_sizes"]),
            )
            if isinstance(archive := retained.get("state_archive"), dict):
                error.capacity_best_prefix.update(
                    archive_manifest_sha256=archive.get("manifest_sha256"),
                    archive_completed_through_depth=archive.get("completed_through_depth"),
                )
        raise


def _archive_rows_floor(report, graph):
    if report is None:
        return 0
    sizes = report["layer_sizes"]
    # A larger certified ball forces progress beyond the retained layer.
    # A retry that cannot write it cannot improve the published prefix.
    return max(sum(sizes), _ball_floor(graph, len(sizes)))


def _archive_index_floor(layers):
    """Minimum bytes per rank for the native JSONL index, even on empty ranks."""
    # state_archive.rs stages an entry at each depth before admitting rows.
    # Zero is the shortest possible decimal for each unknown owner field.
    entry = b'{"depth":0,"byte_offset":0,"rows":0,"bytes":0,"sha256":""}\n'
    total = layers * (len(entry) + 64)
    power = 10
    while power < layers:
        total += layers - power
        power *= 10
    return total


def _archive_restart_limits(width, report, volumes, history, *, required_rows=None, common=False):
    """Keep the retained generation within any user cap and share live free space once."""
    from .host_memory import archive_finalization_reserve

    world = len(volumes)
    if not world or (report is not None and len(report["state_archive"]["ranks"]) != world):
        return None
    # Workers can share a filesystem even across hosts. Count the smallest
    # live observation once, including any competing cold-history scratch.
    available = min(v["free"] for v in volumes) - sum(h["disk_bytes"] for h in history or ())
    reserve = archive_finalization_reserve(width)
    limits = []
    for rank in range(world):
        held = 0
        if report is not None:
            row = report["state_archive"]["ranks"][rank]
            held = row["states"]["bytes"] + row["layers"]["bytes"]
        limit = volumes[rank]["limit"]
        cap = available if limit is None else min(available, limit - held)
        if history:
            # This is the new writer's allowance, partitioned from scratch
            # at preflight. The retained generation was already charged to
            # live free space and (if configured) the user limit above.
            cap = min(cap, history[rank]["archive_disk_bytes"])
        if cap < reserve + 8 * width + 256:
            return None
        limits.append(cap)
    # Allocate the smallest caps first. A capped writer cannot consume
    # its equal share, so the other ranks can use that free space without
    # borrowing its quota. Local launches still take the common minimum.
    ceilings = limits.copy()
    for index, rank in enumerate(sorted(range(world), key=limits.__getitem__)):
        share = available // (world - index)
        if share < reserve + 8 * width + 256:
            return None
        limits[rank] = min(limits[rank], share)
        available -= limits[rank]
    # A new owner map may redistribute states. Only the aggregate lower
    # bound is known until the new writer actually commits its layers.
    if required_rows is None:
        required_rows = _archive_rows_floor(report, None)
    retained = report["layer_sizes"] if report is not None else ()
    layers = len(retained) + int(required_rows > sum(retained))
    overhead = reserve + _archive_index_floor(layers)
    if common:
        limits = [min(limits)] * world
    # A row cannot straddle two writers. Keep the per-rank remainder
    # unavailable even if the remainders sum to a full state.
    if min(limits) < overhead:
        return None
    stride = width * 8
    missing = required_rows - sum((cap - overhead) // stride for cap in limits)
    if missing <= 0:
        return limits
    if common:
        return None
    # Water filling can strand partial rows. Redistribute only the excess
    # over whole records, leaving the minimum launch quota on every rank.
    minimum = reserve + stride + 256
    aligned = [max(minimum, cap - (cap - overhead) % stride) for cap in limits]
    spare = sum(limits) - sum(aligned)
    for rank in sorted(range(world), key=lambda i: (aligned[i] - overhead) % stride, reverse=True):
        room = ceilings[rank] - aligned[rank]
        credit = (aligned[rank] - overhead) % stride
        rows = min(missing, (min(spare, room) + credit) // stride)
        if rows:
            charge = rows * stride - credit
            aligned[rank] += charge
            spare -= charge
            missing -= rows
            if not missing:
                # Real offsets and counts may need extra decimal digits.
                # Give unused bytes back without disturbing any whole row.
                order = sorted(range(world), key=lambda i: ceilings[i] - aligned[i])
                for index, i in enumerate(order):
                    extra = min(ceilings[i] - aligned[i], spare // (world - index))
                    aligned[i] += extra
                    spare -= extra
                return aligned
    return None

class ExternalArchiveRecovery:
    """Retain a full distributed generation until its successor is published."""

    def __init__(self, output, rank, width, preflight, volume, *, graph=None):
        self.output = Path(output)
        self.retained = self.output
        self.rank = rank
        self.width = width
        self.initial = preflight["archive_volumes"]
        self.history = preflight.get("cold_history_budgets")
        self.volume = volume
        self.graph = graph

    @staticmethod
    def require_preseed(directory, error):
        """Only an all-rank retirement before the archive opened can start a new generation."""
        directory = Path(directory)
        if (error.drained_rank_output != directory.absolute() or not retired_preseed(directory, error)
                or any(directory.glob("rank-*/states-all")) or any(directory.glob("rank-*/states.json"))):
            raise RuntimeError("CLUSTER_CAPACITY_ARCHIVE_PRESEED_UNVERIFIED") from error

    def first_root_rows(self, directory, report, start):
        """Check this rank's index and the first payload against the original graph."""
        from hashlib import sha256
        import struct
        from .traversal_receipt import _RANK_MANIFEST, _read_rank_layer

        row = report["state_archive"]["ranks"][self.rank]
        path = Path(directory) / f"rank-{self.rank}" / _RANK_MANIFEST
        layer = _read_rank_layer(path, row, 0)
        if layer["rows"] > 1 or len(start) != self.width:
            raise RuntimeError("CLUSTER_CAPACITY_ARCHIVE_ROOT_MISMATCH")
        expected = struct.pack(f"<{self.width}q", *start) if layer["rows"] else b""
        with (path.parent / row["states"]["file"]).open("rb") as stream:
            data = stream.read(len(expected))
        if data != expected or sha256(data).hexdigest() != layer["sha256"]:
            raise RuntimeError("CLUSTER_CAPACITY_ARCHIVE_ROOT_MISMATCH")
        return layer["rows"]

    def verify(self, directory, report, quota=None):
        """Bind every vote to one global locator and this rank's own immutable files."""
        from hashlib import sha256
        from .host_memory import archive_finalization_reserve
        from .traversal_receipt import (
            _ARCHIVE, _JSON_ENCODER, _RANK_MANIFEST, _rank_location, _verify_rank_manifest,
            validate_state_archive_prefix,
        )

        directory = Path(directory).resolve()
        archive = report.get("state_archive")
        if (not isinstance(archive, dict) or archive.get("manifest") != _ARCHIVE
                or archive.get("world") != len(self.initial) or archive.get("graph_digest") != report["graph_digest"]
                or archive.get("state_width") != self.width or archive.get("archive_status") != report["status"]):
            raise RuntimeError("CLUSTER_CAPACITY_ARCHIVE_SCOPE")
        # Absolute paths belonging to other hosts are metadata only. The
        # coordinator's own locator is relative, so its directory can move.
        ranks = [dict(item, path=str(_rank_location(directory, item["path"]))) for item in archive["ranks"]]
        sizes = validate_state_archive_prefix(report, ranks)
        local = ranks[self.rank]
        path = directory / f"rank-{self.rank}" / _RANK_MANIFEST
        if (archive["ranks"][0]["path"] != f"rank-0/{_RANK_MANIFEST}"
                or Path(local["path"]) != path or local["state_width"] != self.width
                or archive.get("layer_sizes") != sizes or archive.get("rows") != sum(sizes)
                or archive.get("completed_through_depth") != local["completed_through_depth"]):
            raise RuntimeError("CLUSTER_CAPACITY_ARCHIVE_LOCATION")
        _verify_rank_manifest(path, local)
        for key in ("states", "layers"):
            if (path.parent / local[key]["file"]).stat().st_size != local[key]["bytes"]:
                raise RuntimeError("CLUSTER_CAPACITY_ARCHIVE_PAYLOAD")
        if quota is not None:
            observed = report["segment_memory_by_rank"][self.rank].get("state_archive_disk_budget_bytes")
            if (type(observed) is not int or observed != quota or local["states"]["bytes"] + local["layers"]["bytes"]
                    + archive_finalization_reserve(self.width) > quota):
                raise RuntimeError("CLUSTER_CAPACITY_ARCHIVE_QUOTA")
        manifest = {k: v for k, v in archive.items() if k not in ("manifest", "manifest_sha256")}
        digest = sha256(_JSON_ENCODER.encode(manifest).encode()).hexdigest()
        if (digest != archive.get("manifest_sha256")
                or self.rank == 0 and sha256((directory / _ARCHIVE).read_bytes()).hexdigest() != digest):
            raise RuntimeError("CLUSTER_CAPACITY_ARCHIVE_DIGEST")
        return digest

    def budgets(self, report, volumes, arm):
        """Charge retained files to user limits. Live free space already excludes them."""
        history = self.history if arm.memory.workers.cold_history is not None else None
        world = len(self.initial)
        if (len(volumes) != world or not all(volumes) or not all(self.initial)
                or any(old["identity"] != new["identity"] or old["limit"] != new["limit"]
                       for old, new in zip(self.initial, volumes))
                or arm.memory.workers.cold_history is not None and (
                    not history or len(history) != world or any(
                        type(row.get("archive_disk_bytes")) is not int for row in history))):
            return None
        return _archive_restart_limits(self.width, report, volumes, history,
                                       required_rows=_archive_rows_floor(report, self.graph))

    def publish(self, staging, token, store, label, *, first_manifest=None):
        """Keep worker paths stable. Retire old files only after rank zero commits."""
        import shutil

        if self.rank == 0:
            previous = staging / "result"
            _exchange_generation(previous, self.output)
            try:
                if first_manifest is not None:
                    from hashlib import sha256
                    from .traversal_receipt import _ARCHIVE

                    if sha256((self.output / _ARCHIVE).read_bytes()).hexdigest() != first_manifest:
                        raise RuntimeError("CLUSTER_CAPACITY_ARCHIVE_PUBLISHED_DIGEST")
                store.put(label, token)
                for rank in range(1, len(self.initial)):
                    if store.get(label + f"/ack/{rank}") != token:
                        raise RuntimeError("CLUSTER_CAPACITY_ARCHIVE_ACK_MISMATCH")
            except BaseException:
                # No worker can have deleted its old files before /retire.
                _exchange_generation(previous, self.output)
                raise
            # An ambiguous transport error here leaves the new generation
            # published and the old files intact on any unacknowledged host.
            store.put(label + "/retire", token)
            if first_manifest is None:
                shutil.rmtree(staging)
            else:
                # The old directory is failure evidence, not a retired archive.
                return str(previous.relative_to(self.output.parent))
        else:
            if store.get(label) != token:
                raise RuntimeError("CLUSTER_CAPACITY_ARCHIVE_PUBLISH_MISMATCH")
            store.put(label + f"/ack/{self.rank}", token)
            if store.get(label + "/retire") != token:
                raise RuntimeError("CLUSTER_CAPACITY_ARCHIVE_RETIRE_MISMATCH")
            previous, self.retained = self.retained, staging
            if first_manifest is None:
                shutil.rmtree(previous)
            else:
                return str(previous.relative_to(self.output.parent))


def _local_archive_limit(output, report, arm, env, *, world=None, graph=None):
    from shutil import disk_usage
    from .host_memory import STATE_ARCHIVE_DISK_ENV, parse_archive_disk_budget

    if report is None:
        if not world or graph is None:
            return None
        width, rows = graph.state_elements, 0
    else:
        archive = report.get("state_archive")
        if not archive or archive.get("layer_sizes") != report["layer_sizes"]:
            return None
        world, width = report["world"], archive["state_width"]
        rows = max(archive["rows"], _archive_rows_floor(report, graph))
    cap = parse_archive_disk_budget(env.get(STATE_ARCHIVE_DISK_ENV))
    if STATE_ARCHIVE_DISK_ENV in env and cap is None:
        return None
    try:
        free = disk_usage(output if report is not None else output.parent).free
    except OSError:
        return None
    cold = arm.memory.workers.cold_history
    history = [vars(cold)] * world if cold is not None else None
    limits = _archive_restart_limits(width, report, [dict(free=free, limit=cap)] * world, history,
                                     required_rows=rows, common=True)
    return limits[0] if limits else None


def _split_archive_arm(graph, capabilities, env, parent, world):
    """The native split writer accepts only a local, single-cgroup Batch job."""
    from .host_memory import split_archive_history_budget
    from .memory_admission import (
        COLD_HISTORY_TMPFS_ABI, COLD_HISTORY_TMPFS_ARCHIVE_ABI, COLD_HISTORY_TMPFS_CGROUP_ABI,
        _cold_history_arm, cold_history_available,
    )

    if not all(capabilities.get(key) is True for key in (
        COLD_HISTORY_TMPFS_ABI, COLD_HISTORY_TMPFS_ARCHIVE_ABI, COLD_HISTORY_TMPFS_CGROUP_ABI,
    )) or not cold_history_available(capabilities, env, save_all_states=True):
        return None, "SPLIT_ARCHIVE_UNSUPPORTED"
    budget = split_archive_history_budget(graph, parent, world)
    if budget is None:
        return None, "SPLIT_ARCHIVE_STORAGE_UNVERIFIED"
    arm = _cold_history_arm(graph, "maxmemory", budget, capabilities)
    return arm, None if arm is not None else "SPLIT_ARCHIVE_NOT_APPLICABLE"


def _verify_split_archive(result, budget, quota, trial):
    """Bind the actual per-rank placements before switching the retained directory."""
    from .transport_evidence import _cold_history_evidence

    history = _cold_history_evidence(result, "tmpfs", allow_invalidated_guard=True)
    device = trial.stat().st_dev
    if not history or any(
        row.get("split_archive", {}).get("device") != device
        or row.get("state_archive_disk_budget_bytes") != quota
        or row["tmpfs_budget_bytes"] != budget.tmpfs_bytes
        or row["ram_budget_bytes"] != budget.ram_bytes
        for row in history
    ):
        raise RuntimeError("CAPACITY_RECOVERY_SPLIT_ARCHIVE_MISMATCH")


def _snapshot_pressure(report, arm):
    """One bounded retry for a full mapped sort arena, preserving the probe cap."""
    if capacity_stop(report) != "HASH_SERIES_LIMIT" or arm is None:
        return None
    cap = arm.memory.workers.hash_index_host_bytes
    if not cap or not cap.isdecimal():
        return None
    rows = report.get("segment_memory_by_rank") or ()
    if not rows or len(rows) != report.get("world"):
        return None
    limit = int(cap)
    for i, row in enumerate(rows):
        if (not isinstance(row, dict) or row.get("rank") != i
                or row.get("hash_index_mapped_host_limit_bytes") != limit):
            return None
    if not any(isinstance(detail := row.get("resource_detail"), dict)
               and detail.get("reason") == "hash_lookup_series_limit"
               and detail.get("completed_depth") == len(report["layer_sizes"]) - 1
               and type(peak := row.get("hash_snapshot_mapped_peak_bytes")) is int
               and 9 * limit <= 10 * peak <= 10 * limit for row in rows):
        return None
    return limit


def _larger_snapshot_arm(report, arm, env):
    if _snapshot_pressure(report, arm):
        return live_snapshot_arm(arm, env, report["world"])
    return None


def live_snapshot_arm(arm, env, world, *, shared_budget=None, replay_limit=None):
    """Use live headroom for admission. A saved allowance can only narrow it."""
    from .host_memory import inventory

    if (arm is None or arm.preset != "maxmemory" or not world
            or "MGBFS_SEGMENT_HASH_HOST_BYTES" in env or "MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES" in env):
        return None
    workers = arm.memory.workers
    cap = workers.hash_index_host_bytes
    if (workers.cold_history is not None or workers.hash_index_vram_bytes != "0"
            or not cap or not cap.isdecimal() or not 0 < int(cap) < 1 << 30):
        return None
    limit = int(cap)
    if shared_budget is None:
        available = inventory()["available_bytes"]
        if type(available) is not int:
            return None
        shared_budget = available // (4 * world)
    if type(shared_budget) is not int:
        return None
    target = min(2 * limit, 1 << 30, shared_budget)
    if replay_limit is not None:
        if type(replay_limit) is not int or replay_limit > target:
            return None
        target = replay_limit
    if target * 4 < 5 * limit:
        return None
    return replace(arm, memory=replace(arm.memory, workers=replace(
        workers, hash_index_host_bytes=str(target))))


def _mapped_segment_stop(attempt):
    from .memory_admission import COLD_HISTORY_MEDIA

    key = attempt.get("candidate")
    if attempt.get("capacity_stop") != "SEGMENT_MEMORY_BUDGET" or key in COLD_HISTORY_MEDIA:
        return False
    # Legacy attempts may lack counters. Composed plans must demonstrate
    # actual mapped storage, independently of their codec or recipe name.
    return key == "hash_index_mapped" or any(
        type(n) is int and n > 0 for n in (
            row.get("hash_snapshot_mapped_host_bytes") for row in attempt.get("workspace_by_rank") or ()
        )
    )


def _prioritize_external_history(pending, execution, attempt):
    """Preserve the warm admission window after the mapped index fills."""
    from .memory_admission import COLD_HISTORY_MEDIA

    if not _mapped_segment_stop(attempt):
        return
    risk = execution.get("resident_admission_by_rank")
    if risk is None and not execution.get("reused"):
        replan = execution.get("pilot_capacity_replan") or {}
        placement = replan.get("warm_placement") or {}
        risk = placement.get("risk_by_rank")
    from .path_capacity import _no_cold_workspace
    if not _no_cold_workspace(risk):
        return
    # A later resource failure can retire the communicator. At that point
    # a fresh process may not fit even the reserve. Keep live readmission
    # mandatory and preserve all remaining alternatives and their order.
    pending.sort(key=lambda name: name not in COLD_HISTORY_MEDIA)


def _external_index_arm(arm, mapped, world, env):
    """Use remaining shared host headroom for lossless snapshot consolidation."""
    from .host_memory import inventory

    workers = arm.memory.workers
    history = workers.cold_history
    if (history is None or not mapped or not world or arm.preset != "maxmemory"
            or workers.hash_index_host_bytes != "0" or workers.hash_index_vram_bytes is not None
            or "MGBFS_SEGMENT_HASH_HOST_BYTES" in env or "MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES" in env):
        return arm
    cap = mapped.memory.workers.hash_index_host_bytes
    if not cap or not cap.isdecimal():
        return arm
    available = inventory(require_cgroup=history.tmpfs_bytes is not None)["available_bytes"]
    if type(available) is not int:
        return arm
    # History scratch, tmpfs pages and mapped sort scratch + index must fit
    # together in the same quarter-node allowance, shared across all ranks.
    room = available // (4 * world) - history.ram_bytes
    if history.tmpfs_bytes is not None:
        # The original volume may consume the entire startup allowance.
        # Reprice it before launch; native cgroup and mount checks still apply.
        mib = 1 << 20
        room -= mib
        if room < 4 * mib:
            return arm
        target = min(int(cap), room // 4)
        slack = min(32 * mib, room // 16)
        pages = min(history.tmpfs_bytes, (room - target - slack) // mib * mib)
        if pages < 2 * mib:
            return arm
        workers = replace(workers, cold_history=replace(history, tmpfs_bytes=pages))
        room -= pages
    budget = min(int(cap), room)
    if budget <= 0:
        return arm
    return replace(arm, memory=replace(arm.memory, workers=replace(
        workers, hash_index_host_bytes=str(budget))))


def local_recovery(output, report, execution, configs, admitted, launch, *, deadline, save_all_states,
                   archive_env=None, readmit=None, generators=None, env=None, archive_graph=None, capabilities=None,
                   preseed_error=None, world=None):
    """Only replace a sealed run after the replacement supplies at least as much coverage."""
    from .memory_admission import COLD_HISTORY_MEDIA, TMPFS_HISTORY_ARM
    from .process_control import NativeGraphAdmissionError

    key = execution["selected"]
    plan = execution
    output = Path(output)
    blocked = None
    if preseed_error is not None:
        if report is not None or readmit is None or not retired_preseed(output, preseed_error):
            raise preseed_error
        attempts = [preseed_attempt(key, preseed_error.native_code)]
        workspace = None
        pending = preseed_candidates(execution, configs, admitted, preseed_error.native_code,
                                     save_all_states=save_all_states)
    else:
        check_recovery_reference(execution, report)
        attempts = [attempt_record(key, report)]
        pending, workspace = recovery_portfolio(
            report, execution, configs, admitted, save_all_states=save_all_states,
            generators=generators if readmit is not None else None, env=env,
        )
    # Keep this candidate out of startup pilots and external ranks. Probe
    # live resources only if the resident alternatives have not finished.
    # A retired pre-seed refusal has no rank report yet. Use the requested
    # geometry until the first sealed attempt supplies the actual world.
    split_world = world if report is None else report.get("world")
    split = (save_all_states and archive_env is not None and archive_graph is not None
             and readmit is not None and split_world
             and (preseed_error is not None or capacity_stop(report))
             and TMPFS_HISTORY_ARM not in configs)
    def schedule_split(pending):
        before_disk = next((i for i, name in enumerate(pending) if name in COLD_HISTORY_MEDIA), len(pending))
        pending.insert(before_disk, TMPFS_HISTORY_ARM)
    if split:
        schedule_split(pending)
    split_refusal = None
    archive_guard = None
    if readmit is not None and not save_all_states:
        _prioritize_external_history(pending, execution, attempts[-1])
    selected_index = 0 if report is not None else None
    expanded = None
    if report is not None and readmit is not None:
        expanded = _larger_snapshot_arm(report, configs.get(key), env or {})
        if expanded is not None:
            pending.insert(0, key)
    expansion_key = key if expanded is not None else None
    while pending:
        candidate = pending.pop(0)
        remaining = 0 if deadline is None else int(deadline - time.perf_counter())
        if deadline is not None and remaining <= 0:
            blocked = "WORK_DEADLINE"
            break
        if split and candidate == TMPFS_HISTORY_ARM:
            arm, split_refusal = _split_archive_arm(
                archive_graph, capabilities or {}, archive_env, output.parent, split_world,
            )
            if arm is None:
                continue
            configs[candidate] = arm
        resizing = expanded is not None and candidate == expansion_key
        arm = expanded if resizing else configs[candidate]
        if resizing:
            expanded = None
        if not save_all_states and readmit is not None and candidate in COLD_HISTORY_MEDIA:
            source = next((a["candidate"] for a in reversed(attempts) if _mapped_segment_stop(a)), None)
            if source is not None:
                arm = _external_index_arm(arm, configs.get(source), split_world, env or {})
        launch_options = {}
        if save_all_states:
            if archive_env is None:
                blocked = "ARCHIVE_RANK_BUDGET_UNAVAILABLE"
                break
            quota = _local_archive_limit(output, report, arm, archive_env, world=world, graph=archive_graph)
            if quota is None:
                blocked = "ARCHIVE_RESTART_BUDGET_UNAVAILABLE"
                attempts.append(dict(candidate=candidate, status="NOT_ADMITTED", reason=blocked))
                continue
            launch_options["archive_budget"] = quota
            if archive_guard is None and report is not None:
                digest = archive_graph.digest() if archive_graph is not None else report.get("graph_digest")
                archive_guard = archive_retry_guard(output, report, digest)
        blocked = None
        if readmit is not None:
            with counts_retry_evidence(attempts, candidate, key, report, output, stage="READMISSION",
                                       archive_guard=archive_guard):
                allowed, reason = readmit(candidate, arm, launch_options.get("archive_budget"), report)
            if not allowed:
                attempts.append(dict(candidate=candidate, status="NOT_ADMITTED", reason=reason))
                continue
            if deadline is not None:
                remaining = int(deadline - time.perf_counter())
                if remaining <= 0:
                    blocked = "WORK_DEADLINE"
                    break
        with tempfile.TemporaryDirectory(prefix=".mgbfs-recovery-", dir=output.parent) as directory:
            trial = Path(directory) / "trial"
            with counts_retry_evidence(attempts, candidate, key, report, output, stage="RETRY",
                                       archive_guard=archive_guard):
                try:
                    with _archive_retry_source(output, report, archive_guard, arm, env):
                        result = launch(arm, trial, remaining, **launch_options)
                except NativeGraphAdmissionError as exc:
                    if not retired_preseed(trial, exc, private_trial=True):
                        raise
                    attempts.append(preseed_attempt(candidate, exc.native_code))
                    # Launch probes live memory again after readmission. A
                    # rejected graph-plan starts no ranks and has no drain
                    # marker. Require an untouched private directory in that
                    # case, or the verified retirement above for launched jobs.
                    if readmit is None:
                        break
                    if exc.drained_rank_output is None and any(trial.parent.iterdir()):
                        blocked = "PRESEED_OUTPUT_UNVERIFIED"
                        break
                    continue
                if report is not None:
                    check_overlap(report, result)
                elif (not result.get("layer_sizes") or result["layer_sizes"][0] != 1
                      or archive_graph is not None and result.get("graph_digest") != archive_graph.digest()
                      or world is not None and result.get("world") != world):
                    raise RuntimeError("CAPACITY_RECOVERY_PREFIX_MISMATCH")
                check_recovery_reference(execution, result)
                if split and candidate == TMPFS_HISTORY_ARM:
                    _verify_split_archive(result, arm.memory.workers.cold_history, quota, trial)
                attempts.append(attempt_record(candidate, result))
                if resizing:
                    attempts[-1]["snapshot_retry_limit_bytes_per_rank"] = int(arm.memory.workers.hash_index_host_bytes)
            if save_all_states and report is not None and not archive_restart_eligible(report, result):
                blocked = "ARCHIVE_RESTART_UNSEALED"
                break
            if report is None and capacity_stop(result):
                # Only now do we have actual queue and batch geometry to resize.
                split_pending = split and TMPFS_HISTORY_ARM in pending
                pending, workspace = recovery_portfolio(
                    result, recovery_selection(execution, candidate, arm), configs, admitted,
                    save_all_states=save_all_states, generators=generators, env=env,
                )
                tried = {a["candidate"] for a in attempts}
                pending = [k for k in pending if k not in tried]
                if split_pending:
                    schedule_split(pending)
            elif readmit is not None and capacity_stop(result):
                workspace = extend_hash_workspace(
                    workspace, pending, attempts, result, candidate, configs, admitted, generators, env)
            if readmit is not None and not save_all_states:
                _prioritize_external_history(pending, execution, attempts[-1])
            # The mapped arena is independent of the archive. A larger
            # allowance still passes the retained-file quota and live
            # admission on the next iteration, before restoring any rows.
            if readmit is not None and expansion_key is None:
                expanded = _larger_snapshot_arm(result, arm, env or {})
                if expanded is not None:
                    expansion_key = candidate
                    pending.insert(0, candidate)
            if report is None or len(result["layer_sizes"]) > len(report["layer_sizes"]) or result["status"] == "COMPLETE":
                # Publication can fail after a successful private traversal.
                # Bind any error to the previous public directory only while
                # it still has the same identity and verified archive files.
                from os.path import samestat

                previous_dir = None

                def still_published():
                    return (previous_dir is not None and samestat(previous_dir, output.stat())
                            and (archive_guard is None or archive_guard()))

                with counts_retry_evidence(attempts[:-1], candidate, key, report, output,
                                           stage="PUBLISH", archive_guard=still_published):
                    if report is not None and output.exists():
                        previous_dir = output.stat()
                    if not output.exists():
                        trial.rename(output)
                    elif report is None and any(output.iterdir()):
                        # Stage outside TemporaryDirectory so a failed preseed's
                        # evidence survives even if interrupted just after exchange.
                        old = output.with_name(trial.parent.name + "-previous")
                        trial.rename(old)
                        _exchange_generation(old, output)
                        attempts[0]["evidence_directory"] = old.name
                    else:
                        _exchange_generation(trial, output)
                if resizing:
                    configs[candidate] = arm
                selected_index = len(attempts) - 1
                key, report = candidate, result
                archive_guard = None
                plan = recovery_selection(execution, key, arm)
                # Earlier quota refusals remain recorded in attempts.
                blocked = None
            if not capacity_stop(result):
                break
    if report is None:
        preseed_error.capacity_attempts = attempts
        if blocked:
            preseed_error.capacity_blocked = blocked
        raise preseed_error
    receipt = annotate_recovery(report, attempts, selected=key, selected_index=selected_index)
    if workspace:
        receipt["workspace"] = workspace
    if blocked:
        receipt["blocked"] = blocked
    if split_refusal:
        receipt["split_archive_excluded"] = split_refusal
    return report, plan


def late_low_bit_recovery(output, report, execution, offer, launch, *, deadline):
    """Try an independently proved fixed arena after ordinary memory recovery.

    A bounded full restart has no established completion cost merely because
    its representation fits. Do not spend a finite remainder speculatively.
    Preserve the old sealed generation until an exact private attempt supplies
    longer coverage or a completed BFS.
    """
    from ._topspin import FrontierUnavailable
    from os.path import samestat

    stop=capacity_stop(report)
    if stop is None or stop=="LAYER_CAPACITY_LIMIT" or report.get("state_archive"):
        return report,execution,False
    old=report.get("capacity_recovery") or {}
    selected=execution["selected"]
    attempts=list(old.get("attempts") or [attempt_record(selected,report)])
    selected_index=old.get("selected_attempt_index")
    if selected_index is None:
        selected_index=next((i for i in range(len(attempts)-1,-1,-1)
                             if attempts[i].get("candidate")==selected
                             and attempts[i].get("completed_depth")==len(report["layer_sizes"])-1),None)
    def annotate(current,key,index,outcome):
        receipt=annotate_recovery(current,attempts,selected=key,selected_index=index)
        for field in ("workspace","split_archive_excluded","pilot_stop"):
            if field in old:receipt[field]=old[field]
        if "blocked" in old:
            receipt["ordinary_recovery_blocked"]=old["blocked"]
            if outcome.get("status")!="PUBLISHED":receipt["blocked"]=old["blocked"]
        receipt["low_bit_restart"]=outcome
    if deadline is not None:
        annotate(report,selected,selected_index,dict(status="DEFERRED",reason="FULL_RESTART_COST_UNVERIFIED"))
        return report,execution,False
    with counts_retry_evidence(attempts,"low_bit_capacity",selected,report,output,stage="READMISSION"):
        proposal=offer()
    if proposal is None:
        annotate(report,selected,selected_index,dict(status="NOT_OFFERED",reason="NO_CERTIFIED_FIXED_ARENA"))
        return report,execution,False
    key,request=proposal
    if any(a.get("candidate")==key for a in attempts):
        annotate(report,selected,selected_index,dict(status="DEFERRED",reason="ALREADY_ATTEMPTED"))
        return report,execution,False
    output=Path(output)
    with tempfile.TemporaryDirectory(prefix=".mgbfs-low-bit-recovery-",dir=output.parent) as directory:
        trial=Path(directory)/"trial"
        with counts_retry_evidence(attempts,key,selected,report,output,stage="RETRY"):
            try:
                result=launch(request,trial)
            except FrontierUnavailable as error:
                attempts.append(dict(candidate=key,status="NOT_ADMITTED",reason=str(error)))
                annotate(report,selected,selected_index,dict(status="NATIVE_ADMISSION_REFUSED",candidate=key))
                return report,execution,False
            check_overlap(report,result)
            check_recovery_reference(execution,result)
            if not (trial/"states.json").is_file():
                raise RuntimeError("CAPACITY_RECOVERY_MISSING_TERMINAL_STATE_FILE")
            attempts.append(attempt_record(key,result))
        if result["status"]!="COMPLETE" and len(result["layer_sizes"])<=len(report["layer_sizes"]):
            annotate(report,selected,selected_index,dict(status="NO_LONGER_PREFIX",candidate=key))
            return report,execution,False
        previous_dir=output.stat()
        def still_published():
            return output.exists() and samestat(previous_dir,output.stat())
        with counts_retry_evidence(attempts[:-1],key,selected,report,output,stage="PUBLISH",archive_guard=still_published):
            _exchange_generation(trial,output)
        annotate(result,key,len(attempts)-1,dict(status="PUBLISHED",candidate=key))
        fresh={k:execution[k] for k in ("cpu_prefix","candidates","excluded","attempts","seconds",
                    "pilot_capacity_replan","cache_decision","pilot_skip_reason") if k in execution}
        fresh["candidates"]=list(dict.fromkeys([*fresh.get("candidates",()),key]))
        fresh.update(status="CAPACITY_REPLANNED",selected=key,speed_status="UNVERIFIED",
                     public_balanced_slowdown_status="UNVERIFIED",launch_memory_preset="maxmemory",
                     launch_memory_backend=result["backend"],launch_segment_strategy="exact_low_bit")
        return result,fresh,True
