"""Bind pilot and production evidence to the same committed work.

All packet, owner, storage and generation counts come from individual ranks.
The selector consumes these checks for both local and external launches.
"""

from collections import Counter


_PILOT_DEPTH = 64


def _heavy_prefix_window(sizes):
    # Commit i -> i+1 expands frontier i. A prefix may already be past its
    # maximum width, so select work around the peak using source layers.
    if len(sizes) < 5:
        return None
    sources = sizes[:-1]
    peak = max(range(len(sources)), key=sources.__getitem__)
    target = (sum(sources) + 1) // 2
    first = work = 0
    best = None
    for last, count in enumerate(sources, start=1):
        work += count
        if last <= peak:
            continue
        while first < peak and last - first > 2 and work - sources[first] >= target:
            work -= sources[first]
            first += 1
        if last - first >= 2 and work >= target:
            window = (last - first, -work, first, last)
            if best is None or window < best:
                best = window
    return None if best is None else best[2:]


def _loop_counts_between(row, first, last):
    boundary = row["scope"], row["last_depth"]
    if (first == 0 and last == boundary[1] + int(boundary[0] == "FULL_BFS")
            and row.get("loop_route_counter_boundary") == boundary):
        return row.get("loop_route_candidate_counts")
    checkpoints = row.get("loop_route_committed_counts_by_rank")
    if checkpoints and last < len(checkpoints[0]):
        return [counts[last] - counts[first] for counts in checkpoints]
    return None


def _wide_sender_counts_between(row, first, last):
    evidence = row.get("wide_sender_filter")
    if evidence is None:
        return None
    boundary = row["scope"], row["last_depth"]
    keys = ("raw_by_rank", "removed_by_rank", "policy_removed_by_rank")
    if (first == 0 and last == boundary[1] + int(boundary[0] == "FULL_BFS")
            and row.get("wide_sender_counter_boundary") == boundary):
        if "generated_by_rank" in evidence:
            keys += ("generated_by_rank",)
        return {key: evidence[key] for key in keys}
    checkpoints = evidence.get("committed_by_rank")
    if checkpoints and last < len(checkpoints[0]):
        result = {key: [counts[last][i] - counts[first][i] for counts in checkpoints]
                  for i, key in enumerate(keys)}
        if "generated_by_rank" in evidence:
            generated = evidence.get("committed_generated_by_rank")
            if generated is None:
                return None
            result["generated_by_rank"] = [counts[last] - counts[first] for counts in generated]
        return result
    return None


def _generation_expansions(report, sizes, complete):
    # The native Dense runner checks domain exhaustion *before* expanding
    # another layer. Frontier exhaustion does expand the last nonempty layer.
    ranks = report.get("segment_memory_by_rank") or ()
    if complete and any(r.get("dense_rank_domain_exhausted") is True for r in ranks):
        reached = sum(sizes)
        if not all(r.get("dense_rank_domain_exhausted") is True
                   and r.get("bitmap_domain") == reached for r in ranks):
            return None
        return len(sizes) - 1
    return len(sizes) - int(not complete)


def _generation_transfers(report, sizes, complete, *, dense):
    """Verify peer witnesses and account only expansions of committed layers."""
    ranks = report.get("segment_memory_by_rank") or ()
    if (not isinstance(ranks, list) or not ranks or report.get("world") != len(ranks)
            or not all(isinstance(rank, dict) for rank in ranks)):
        return None
    end = _generation_expansions(report, sizes, complete)
    if end is None:
        return None
    limit = ranks[0].get("generation_transfer_depth_limit")
    row_bytes = ranks[0].get("generation_parent_row_bytes")
    if type(limit) is not int or limit <= 0 or type(row_bytes) is not int or row_bytes <= 0:
        return None
    if dense and row_bytes != 8:
        return None
    parent_format = "dense-local-rank-u64" if dense else "state-soa"
    model = ranks[0].get("generation_cost_model", "route-locality-v2")
    if model not in ("route-locality-v2","route-locality-serialized-v3","route-locality-serialized-budget-v4"):
        return None
    witnesses, depth_totals = {}, {}
    sent_total, received_total = 0, 0
    for physical, rank in enumerate(ranks):
        sent = rank.get("generation_delegated_parents_sent")
        received = rank.get("generation_delegated_parents_received")
        first = rank.get("generation_first_delegated_depth")
        entries = rank.get("generation_committed_transfers")
        slots = rank.get("generation_staging_rows")
        if (rank.get("generation_transfer_depth_limit") != limit
                or rank.get("generation_parent_format") != parent_format
                or rank.get("generation_cost_model","route-locality-v2") != model
                or rank.get("generation_parent_row_bytes") != row_bytes
                or type(sent) is not int or sent < 0 or type(received) is not int or received < 0
                or rank.get("generation_parent_payload_bytes_sent") != row_bytes * sent
                or rank.get("generation_parent_payload_bytes_received") != row_bytes * received
                or type(slots) is not int or slots < 0
                or rank.get("generation_staging_bytes") != (row_bytes * (slots + int(dense)) if slots else 0)
                or not isinstance(entries, list)
                or len(entries) > min(end, limit)
                or ((type(first) is not int or not 0 <= first < end) if received else first is not None)):
            return None
        sent_in_scope, received_in_scope = 0, 0
        first_in_scope = None
        previous = -1
        for entry in entries:
            if not isinstance(entry, list) or len(entry) != 2 or not isinstance(entry[1], dict):
                return None
            depth, transfer = entry
            source, helper, rows = (transfer.get(key) for key in ("source", "helper", "rows"))
            if (not all(type(value) is int for value in (depth, source, helper, rows))
                    or not previous < depth < min(end, limit)
                    or not 0 <= source < len(ranks) or not 0 <= helper < len(ranks)
                    or source == helper or physical not in (source, helper) or not 0 < rows <= slots):
                return None
            previous = depth
            key = (depth, source, helper, rows)
            witnesses[key] = witnesses.get(key, 0) | (1 if physical == source else 2)
            if physical == source:
                depth_totals[depth] = depth_totals.get(depth, 0) + rows
                sent_in_scope += rows
            else:
                received_in_scope += rows
                if first_in_scope is None:
                    first_in_scope = depth
        if (sent_in_scope > sent or received_in_scope > received
                or end <= limit and (sent_in_scope != sent or received_in_scope != received)
                or (first if first is not None and first < limit else None) != first_in_scope):
            return None
        sent_total += sent
        received_total += received
    if (sent_total != received_total or sent_total > sum(sizes[:end])
            or any(mask != 3 for mask in witnesses.values())
            or any(rows > sizes[depth] for depth, rows in depth_totals.items())):
        return None
    result={"limit": limit, "rows": [list(row) for row in sorted(witnesses)]}
    if model!="route-locality-v2":result["cost_model"]=model
    return result


def _generation_samples(report, sizes, complete):
    """Retain bounded, committed telemetry only. It never qualifies a timing comparison."""
    rows = [rank.get("generation_samples") for rank in report["segment_memory_by_rank"]]
    expanded = _generation_expansions(report, sizes, complete)
    if expanded is None:
        return None
    end = min(65, expanded)
    if not rows or any(not isinstance(rank, list) or len(rank) != end for rank in rows):
        return None
    for depth, layer in enumerate(zip(*rows)):
        if any(not isinstance(row, dict) or row.get("source_depth") != depth
               or type(row.get("source_parents")) is not int or row["source_parents"] < 0 for row in layer):
            return None
        if sum(row["source_parents"] for row in layer) != sizes[depth]:
            return None
    return rows


def _generation_window(transfers, first, last):
    if transfers is None or not 0 <= first < last <= transfers["limit"]:
        return None
    return [row for row in transfers["rows"] if first <= row[0] < last]


def _generation_parent_overlap(report):
    # Earlier CLIs only ran the serialized schedule and omit this field.
    modes = [rank.get("generation_parent_overlap", False) for rank in report["segment_memory_by_rank"]]
    if modes and type(modes[0]) is bool and all(mode is modes[0] for mode in modes):
        return modes[0]
    return None


def _compare_generation_work(adaptive, control, timing, stamps, evidence):
    sizes = adaptive["layer_sizes"]
    last_commit = len(sizes) - 1
    first, last = evidence.get("heavy_window_checkpoints", (0, last_commit))
    heavy = _heavy_prefix_window(sizes)
    if heavy is not None:
        first, last = max(first, heavy[0]), min(last, heavy[1])
    transfers = _generation_window(adaptive.get("generation_transfers"), first, last)
    if not transfers:
        return "DELEGATION_NOT_VERIFIED_IN_REPRESENTATIVE_WORK"
    active = {row[0] for row in transfers}
    idle = [depth for depth in range(first, last) if depth not in active]
    stamps = stamps or {}
    compared = [stamps.get(row["candidate"]) for row in (adaptive, control)]
    if any(values is None or len(values) <= last for values in compared):
        return "DELEGATION_LAYER_TIME_UNAVAILABLE"
    whole_timing = "commit_seconds" if timing == "heavy_commit_seconds" else timing
    if adaptive[whole_timing] >= control[whole_timing]:
        return "MATCHED_WHOLE_CONTROL_FASTER_OR_EQUAL"

    def elapsed(values, depths):
        return sum(values[depth + 1] - values[depth] for depth in depths)

    active_times = [elapsed(values, sorted(active)) for values in compared]
    idle_times = [elapsed(values, idle) for values in compared]
    # Control for drift that also improves layers where neither run moves parents.
    faster = active_times[0] < active_times[1]
    if min(idle_times) > 0:
        faster = faster and active_times[0] * idle_times[1] < active_times[1] * idle_times[0]
    if not faster:
        return "DELEGATION_LAYER_GAIN_UNVERIFIED"
    return {
        "control": control["candidate"], "expansion_checkpoints": [first, last],
        "transferred_source_depths": sorted(active), "transfers": len(transfers),
        "measured_transfers": transfers,
        **({"generation_cost_model": adaptive["generation_transfers"]["cost_model"]}
           if "cost_model" in adaptive["generation_transfers"] else {}),
        "parents": sum(row[3] for row in transfers), "expanded_parents": sum(sizes[first:last]),
        "transfer_layer_seconds": active_times, "other_layer_seconds": idle_times,
        "timing_basis": timing, "adaptive_seconds": adaptive[timing], "control_seconds": control[timing],
        "whole_work_comparison": {"timing_basis": whole_timing, "adaptive_seconds": adaptive[whole_timing],
                                  "control_seconds": control[whole_timing]},
    }


def _confirm_generation_work(comparison, report, sizes, complete, first, last, *, dense):
    if not isinstance(comparison, dict):
        return None
    checkpoints = comparison.get("expansion_checkpoints")
    measured = comparison.get("measured_transfers")
    if not checkpoints or len(checkpoints) != 2 or not measured:
        return None
    start, end = checkpoints
    if not first <= start < end <= last:
        return None
    receipt=_generation_transfers(report, sizes, complete, dense=dense)
    if receipt is None or receipt.get("cost_model","route-locality-v2") != comparison.get(
            "generation_cost_model","route-locality-v2"):
        return None
    transfers = _generation_window(receipt, start, end)
    if transfers is None:
        return None
    actual_rows = {tuple(row[:3]): row[3] for row in transfers}
    if any(actual_rows.get(tuple(row[:3]), 0) < row[3] for row in measured):
        return None
    return transfers


def _hash_full_history_executed(report):
    world = report.get("world")
    ranks = report.get("segment_memory_by_rank")
    return (type(world) is int and world > 0 and isinstance(ranks, list) and len(ranks) == world
            and all(isinstance(row, dict) and row.get("banks") == 1
                    and row.get("segment_strategy") == "batch" and not row.get("bitmap_bytes")
                    and row.get("exact_cold_history") is None for row in ranks))


def _cold_history_evidence(report, medium, *, allow_invalidated_guard=False):
    ranks = report.get("segment_memory_by_rank")
    world = report.get("world")
    if type(world) is not int or world < 1 or not isinstance(ranks, list) or len(ranks) != world:
        return None
    if medium == "tmpfs":
        storage, peak, budget = "storage_bytes", "peak_storage_bytes_upper_bound", "tmpfs_budget_bytes"
        fields = ("storage_medium", "tmpfs_page_reserve_bytes")
    else:
        storage, peak, budget = "disk_bytes", "peak_disk_bytes_upper_bound", "disk_budget_bytes"
        fields = ()
    numeric_fields = ("rows", storage, peak, "ram_budget_bytes", budget)
    group_fields = ("tmpfs_groups_sha256", "tmpfs_group_index", "tmpfs_group_ranks")
    history = []
    split_archive = None
    for rank in ranks:
        if (not isinstance(rank, dict) or rank.get("banks") != 3
                or rank.get("segment_strategy") != "batch" or rank.get("exact_exchange") is not True
                or rank.get("packet_transport") is not None):
            return None
        stats = rank.get("exact_cold_history")
        if (not isinstance(stats, dict)
                or any(type(stats.get(field)) is not int or stats[field] < 0 for field in numeric_fields)
                or stats["ram_budget_bytes"] == 0 or stats[budget] == 0
                or not stats[storage] <= stats[peak] <= stats[budget]
                or bool(stats["rows"]) != bool(stats[storage])):
            return None
        observed = medium
        guard = stats.get("tmpfs_swap_guard")
        verified = stats.get("tmpfs_swap_guard_verified")
        guarded = "tmpfs_swap_guard" in stats or "tmpfs_swap_guard_verified" in stats
        if guarded:
            if medium != "tmpfs" or guard != "cgroup-v2-zero-swap" or type(verified) is not bool:
                return None
            if not verified:
                if not allow_invalidated_guard:
                    return None
                observed = "tmpfs-unverified"
        if stats.get("storage_medium", "disk") != observed:
            return None
        if medium == "tmpfs":
            reserve = stats.get("tmpfs_page_reserve_bytes")
            if (type(reserve) is not int or not 0 < reserve < stats[budget]
                    or stats[peak] and stats[peak] < reserve + stats[storage]):
                return None
        row = {field: stats[field] for field in (*numeric_fields, *fields)}
        if "split_archive" in stats or medium == "tmpfs" and "state_archive_disk_budget_bytes" in rank:
            from .host_memory import SPLIT_ARCHIVE_FILESYSTEMS

            split = stats.get("split_archive")
            if (medium != "tmpfs" or not guarded or any(key in stats for key in group_fields)
                    or not isinstance(split, dict) or not isinstance(split.get("filesystem"), str)
                    or split["filesystem"] not in SPLIT_ARCHIVE_FILESYSTEMS
                    or type(split.get("device")) is not int or split["device"] < 0
                    or type(split.get("rank_budget_bytes")) is not int
                    or split["rank_budget_bytes"] != rank.get("state_archive_disk_budget_bytes")
                    or split_archive is not None and split_archive != split):
                return None
            split_archive = row["split_archive"] = split
        if guarded:
            row.update(tmpfs_swap_guard=guard, tmpfs_swap_guard_verified=verified)
        if any(field in stats for field in group_fields):
            digest, index, count = (stats.get(field) for field in group_fields)
            if (not guarded or not isinstance(digest, str) or len(digest) != 64
                    or any(value not in "0123456789abcdef" for value in digest)
                    or type(index) is not int or not 0 <= index < world
                    or type(count) is not int or not 1 <= count <= world):
                return None
            row.update((field, stats[field]) for field in group_fields)
        if "state_archive_disk_budget_bytes" in rank:
            archive_disk = rank["state_archive_disk_budget_bytes"]
            if type(archive_disk) is not int or archive_disk <= 0:
                return None
            row["state_archive_disk_budget_bytes"] = archive_disk
        history.append(row)
    if split_archive is not None and any("split_archive" not in row for row in history):
        return None
    grouped = [row for row in history if group_fields[0] in row]
    if grouped:
        counts = Counter(row["tmpfs_group_index"] for row in grouped)
        if (len(grouped) != world or len({row["tmpfs_groups_sha256"] for row in grouped}) != 1
                or set(counts) != set(range(len(counts)))
                or any(counts[row["tmpfs_group_index"]] != row["tmpfs_group_ranks"] for row in grouped)):
            return None
    return history


def _segmented_exchange(report):
    world = report.get("world")
    ranks = report.get("segment_memory_by_rank")
    if type(world) is not int or world < 2 or not isinstance(ranks, list) or len(ranks) != world:
        return None
    if not all(isinstance(row, dict) and row.get("exact_exchange") is True for row in ranks):
        return None
    packets = [row.get("packet_transport") for row in ranks]
    if all(packet is None for packet in packets):
        return "exact"
    if all(isinstance(packet, dict) and packet.get("protocol") in (
            "nccl_compact_credit_v1", "nccl_compact_credit_v2") for packet in packets):
        if len({packet["protocol"] for packet in packets}) == 1:
            return "compact"
    return None


def _compact_carousel_shape(report, slots):
    if _segmented_exchange(report) != "compact":
        return None
    ranks = report["segment_memory_by_rank"]
    plans = report.get("rank_plans") or ()
    if len(plans) != len(ranks):
        return None
    # These are invariant across the two schedules. Protocol v2 and the
    # dedicated pack/unpack streams are specific to TX3/RX3.
    rank_fields = ("segment_strategy", "resident_codec", "owner_lanes", "banks", "actual_queue_capacity",
                   "configured_segment_rows", "compact_positions", "admitted_owner_cuts", "bitmap_owner_page",
                   "bitmap_logical_owner", "bitmap_owner_rows", "hash_lookup_series_limit", "batch_owner_tile",
                   "batch_hash_merge_rows", "batch_hash_prefix_probe", "candidate_route",
                   "boundary_moves_per_parent_bound")
    packet_fields = ("producer_rows", "wire_record_bytes_per_row", "wire_state_bytes_per_row", "pack4_direct_owner",
                     "byte_direct_owner", "wide_sender_filter_policy", "rank_prefilter_policy",
                     "rank_prefilter_evidence_model")
    pin_requested = any("owner_weights_pinned" in rank for rank in ranks)
    cuts = report.get("owner_cuts")
    if pin_requested:
        # A stale pin is a valid exact run, but isn't the requested transport comparison.
        if (not isinstance(cuts, list) or len(cuts) != len(ranks) + 1
                or any(rank.get("owner_weights_pinned") is not True
                       or rank.get("legacy_plan_capacity_is_not_the_segment_limit") is not True
                       or rank.get("admitted_owner_cuts") != cuts
                       or any(type(rank.get(key)) is not int or rank[key] <= 0
                              for key in ("rows_per_bank", "slots_per_segment", "bytes_per_segment"))
                       for rank in ranks)):
            return None
        rank_fields += ("rows_per_bank", "slots_per_segment", "bytes_per_segment",
                        "capacity_limit_per_rank", "capacity_limit_scope")
    ring = slots == 3
    shape = []
    for plan, rank in zip(plans, ranks):
        packet = rank["packet_transport"]
        if (not isinstance(plan, dict) or plan.get("compact_transport") is not True
                or plan.get("compact_route_lookahead", False) is not False
                or plan.get("compact_packet_slots", 1) != slots or plan.get("compact_receive_slots", 1) != slots
                or packet.get("protocol") != ("nccl_compact_credit_v2" if ring else "nccl_compact_credit_v1")
                or packet.get("tx_exchange_slots") != slots or packet.get("rx_exchange_slots") != slots
                or packet.get("producer_slots") != 1
                or packet.get("tx_pack_stream_separate") is not ring
                or packet.get("rx_unpack_stream_separate") is not ring):
            return None
        shape.append(dict({key: rank.get(key) for key in rank_fields},
                          **{key: packet.get(key,"total-v1" if key=="rank_prefilter_evidence_model" else None)
                             for key in packet_fields}))
    result = {"owner_cuts": cuts, "ranks": shape}
    if pin_requested:
        result["owner_weights_pinned"] = True
    return result


def _compact_hash_rank_geometry(geometry, shape):
    if geometry is not None and shape is not None and shape.get("owner_weights_pinned") is True:
        # Segmented hash allocates extents independently of this legacy estimate.
        return [{key: value for key, value in plan.items() if key != "capacity"} for plan in geometry]
    return geometry


def _wide_sender_checkpoints(checkpoints, expanded_depths, totals):
    if not isinstance(checkpoints, list) or len(checkpoints) != min(expanded_depths, _PILOT_DEPTH) + 1:
        return False
    if checkpoints[0] != [0, 0, 0] or any(
        not isinstance(row, list) or len(row) != 3 or any(type(value) is not int for value in row)
        for row in checkpoints
    ):
        return False
    for previous, current in zip(checkpoints, checkpoints[1:]):
        raw, removed, policy = (right - left for left, right in zip(previous, current))
        if not 0 <= policy <= removed <= raw:
            return False
    return all(left <= right for left, right in zip(checkpoints[-1], totals))


def _boundary_filter_shape(report):
    if _segmented_exchange(report) != "compact":
        return None
    ranks = report["segment_memory_by_rank"]
    rank_fields = ("boundary_moves_per_parent_bound", "actual_queue_capacity", "owner_lanes", "banks")
    packet_fields = ("producer_rows", "producer_slots", "tx_exchange_slots", "rx_exchange_slots",
                     "wire_record_bytes_per_row", "wire_state_bytes_per_row")
    shape = []
    for rank in ranks:
        packet = rank["packet_transport"]
        if (rank.get("candidate_route") != "adjacent-boundary" or rank.get("segment_strategy") != "batch"
                or "generation_delegated_parents_received" in rank
                or any(type(rank.get(key)) is not int or rank[key] <= 0 for key in rank_fields)
                or any(type(packet.get(key)) is not int or packet[key] <= 0 for key in packet_fields)):
            return None
        shape.append({**{key: rank[key] for key in rank_fields},
                      **{key: packet[key] for key in packet_fields},
                      "admitted_owner_cuts": rank.get("admitted_owner_cuts")})
    if len({row["boundary_moves_per_parent_bound"] for row in shape}) != 1:
        return None
    return shape


def _wide_sender_evidence(report, *, adaptive, expanded_depths, boundary=False):
    if expanded_depths < 0 or _segmented_exchange(report) != "compact":
        return None
    raw, removed, active_removed, depths, committed = [], [], [], [], []
    generated, committed_generated = [], []
    for rank in report["segment_memory_by_rank"]:
        packet = rank["packet_transport"]
        before = packet.get("wide_sender_filter_raw_remote_rows")
        reduction = packet.get("wide_sender_filter_removed_remote_rows")
        policy = packet.get("wide_sender_filter_auto")
        if (packet.get("wide_sender_filter_enabled") is not adaptive
                or packet.get("wide_sender_filter_policy") != ("auto" if adaptive else "off")
                or type(before) is not int or type(reduction) is not int or not 0 <= reduction <= before):
            return None
        if not adaptive:
            if policy is not None or reduction != 0:
                return None
            count, depth = 0, None
        else:
            if not isinstance(policy, dict):
                return None
            count = policy.get("committed_policy_removed_rows")
            depth = policy.get("first_committed_policy_removal_depth")
            if (type(count) is not int or not 0 <= count <= reduction
                    or depth is not None and (type(depth) is not int or not 0 <= depth < expanded_depths)
                    or (count == 0) != (depth is None)):
                return None
        checkpoints = packet.get("wide_sender_committed_counters")
        if checkpoints is not None and not _wide_sender_checkpoints(
            checkpoints, expanded_depths, (before, reduction, count),
        ):
            return None
        if boundary:
            # Send counters can include an interrupted expansion. The
            # compact route total, like these checkpoints, stops at Commit.
            covers_end = checkpoints is not None and expanded_depths < len(checkpoints)
            if covers_end:
                before, reduction, policy_removed = checkpoints[-1]
                if policy_removed != count:
                    return None
            routed = rank.get("compact_batch_routed_candidates")
            if type(routed) is not int or not 0 <= before - reduction <= routed:
                return None
            total = routed + reduction
            if total >= (1 << 64) - 1:
                return None  # Native counters may have saturated.
            generated.append(total)
            rows = packet.get("wide_sender_committed_generated_rows")
            if rows is not None:
                if (checkpoints is None or not isinstance(rows, list) or len(rows) != len(checkpoints)
                        or rows[0] != 0 or any(type(value) is not int for value in rows)
                        or rows[-1] > total or (covers_end and rows[-1] != total)
                        or any(next_count - count < next_remote[0] - remote[0]
                               for count, next_count, remote, next_remote in
                               zip(rows, rows[1:], checkpoints, checkpoints[1:]))):
                    return None
            committed_generated.append(rows)
        committed.append(checkpoints)
        active_removed.append(count)
        depths.append(depth)
        raw.append(before)
        removed.append(reduction)
    if adaptive and not any(active_removed):
        return None
    result = {"raw_by_rank": raw, "removed_by_rank": removed, "policy_removed_by_rank": active_removed,
              "first_policy_removal_depth_by_rank": depths,
              "committed_by_rank": committed if all(value is not None for value in committed) else None}
    if boundary:
        result["generated_by_rank"] = generated
        if all(rows is not None for rows in committed_generated):
            result["committed_generated_by_rank"] = committed_generated
    return result


def _loop_route_evidence(report):
    if _segmented_exchange(report) != "exact":
        return None
    ranks = report["segment_memory_by_rank"]
    route = ranks[0].get("candidate_route")
    if route not in ("all-generators", "permutation-self-loop"):
        return None
    counts = [rank.get("exact_batch_routed_candidates") for rank in ranks]
    if not all(rank.get("segment_strategy") == "batch" and rank.get("candidate_route") == route
               and type(count) is int and count >= 0 for rank, count in zip(ranks, counts)):
        return None
    return route, counts


def _loop_route_checkpoints(report, totals):
    checkpoints = [rank.get("exact_batch_committed_candidates") for rank in report["segment_memory_by_rank"]]
    length = min(len(report["layer_sizes"]), _PILOT_DEPTH + 1)
    if length and all(
        isinstance(values, list) and len(values) == length and values[0] == 0
        and all(type(count) is int and 0 <= count <= total for count in values)
        and all(left <= right for left, right in zip(values, values[1:]))
        for values, total in zip(checkpoints, totals)
    ):
        return checkpoints
    return None
