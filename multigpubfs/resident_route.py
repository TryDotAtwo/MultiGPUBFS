"""Route proposals for measured, fixed-width direct BFS counts.

The generic HASH capacity in the launch plan is neither free memory nor
the number of resident bitmap states. Only use current rank inventory,
actual queues and observed direct producers. The native loader has the
last word on every attempt, including production.
"""
from math import isfinite

from .pilot_value import layout_probe_value


def _positive(n):
    return type(n) is int and n > 0


def record_transport(report, stamps):
    ranks = report.get("segment_memory_by_rank") or ()
    plans = report.get("rank_plans") or ()
    if (not stamps or len(plans) != len(ranks) or len(ranks) < 2
            or not all(isinstance(row, dict) and row.get("compact_transport") is True for row in plans)
            or not all(isinstance(row, dict) for row in ranks)):
        return None
    records = []
    for rank in ranks:
        fields = ("bitmap_storage_bytes", "queue_batch_ceiling", "actual_queue_capacity",
                  "transport_device_peak_bytes", "product_route_generators")
        if not all(_positive(rank.get(field)) for field in fields):
            return None
        payload = {key: rank[key] for key in fields}
        for key in ("frontier_workspace_bytes", "batch_route_scratch_bytes", "queues_allocated_bytes",
                    "transport_allocated_bytes", "storage_allocated_bytes", "reserve_bytes",
                    "owner_control_allocated_bytes", "owner_spill_allocated_bytes"):
            n = rank.get(key)
            if type(n) is not int or n < 0:
                return None
            payload[key] = n
        records.append(payload)
    return dict(ranks=records, stamps=list(stamps))


def _proposal(attempt, inventory, layers, domain):
    route = attempt.get("committed_route") or {}
    ranks, plans = route.get("ranks"), attempt.get("rank_geometry")
    if (not inventory or not ranks or not plans or len(ranks) != len(inventory)
            or len(ranks) != len(plans) or not attempt.get("admitted_batches")
            or len(attempt["admitted_batches"]) != len(plans)):
        return None
    batches = {p.get("batch") for p in plans}
    if len(batches) != 1 or not _positive(current := batches.pop()):
        return None
    # The largest measured expansion gives a useful-work ceiling. No
    # post-stop layer or expected graph size enters this decision.
    limit = min(max(layers[:-1]), (domain + len(ranks) - 1) // len(ranks))
    bounds = []
    for inv, rank, plan, active in zip(inventory, ranks, plans, attempt["admitted_batches"]):
        free, reserve = inv.get("free_bytes"), inv.get("additional_reserve_bytes")
        physical = inv.get("physical_free_bytes", free)
        if (not _positive(free) or not _positive(physical) or type(reserve) is not int or reserve < 0
                or not _positive(active) or active > current or rank["queue_batch_ceiling"] > active
                or plan.get("world") != len(plans) or plan.get("shards") != 1
                or not _positive(plan.get("capacity")) or plan.get("queue_capacity") != rank["actual_queue_capacity"]):
            return None
        # Vary the requested tile, including its scatter and exchange
        # workspaces. Count observed fixed components at least once.
        # This linear scenario prices a proposal only. Allocator rounding,
        # communication staging and the new plan are checked live.
        available = (min(free, physical) - max(reserve, rank["reserve_bytes"])
                     - rank["bitmap_storage_bytes"] - rank["storage_allocated_bytes"]
                     - rank["owner_control_allocated_bytes"])
        charge = (max(rank["transport_device_peak_bytes"], rank["transport_allocated_bytes"])
                  + rank["frontier_workspace_bytes"] + rank["batch_route_scratch_bytes"]
                  + rank["queues_allocated_bytes"] + rank["owner_spill_allocated_bytes"])
        memory = max(0, available) * active // charge
        # The direct producer and its sort use a signed row count strictly
        # below INT_MAX. A fixed-batch plan also needs capacity >= batch.
        abi = (2**31 - 2) // rank["product_route_generators"]
        limit = min(limit, memory, abi, plan["capacity"])
        bounds.append(dict(available_bytes=available, observed_workspace_bytes=charge,
                           memory_batch=memory, producer_batch=abi, live_batch=rank["queue_batch_ceiling"]))
    # More parents than all observed rank tiles together proves that
    # some source needed multiple waves, independently of the owner skew.
    if limit <= current or max(layers[:-1]) <= sum(b["live_batch"] for b in bounds):
        return None
    return current, limit, bounds


def route_offer(evidence, inventory, budget):
    """Price a whole geometry cohort before changing any launch."""
    if (evidence.get("status") != "FIXED_DOMAIN_CAPACITY"
            or evidence.get("final_round_skipped") != "HASH_STORAGE_LOWER_BOUND"
            or not isfinite(budget) or budget <= 0):
        return None
    layers = evidence.get("matched_layer_sizes")
    selected = evidence.get("selected")
    domain = (evidence.get("selected_fixed_domain") or {}).get("domain")
    trials = evidence.get("attempts") or ()
    if not _positive(domain) or not layers or len(layers) < 2 or not trials:
        return None
    offers = {}
    for row in trials:
        key = row["candidate"]
        if (key in offers or row.get("reason") != "PROFILE_HASH_FOOTPRINT"
                or row.get("layer_sizes") != layers or not row.get("native_seconds")
                or row.get("comparison_excluded") not in (None, "CANONICAL_FASTER_OR_CONTRADICTORY_TIMING")
                or row.get("pilot_launch_mode") not in ("isolated", "resident")):
            return None
        proposal = _proposal(row, inventory, layers, domain)
        if proposal is None:
            return None
        current, bound, ranks = proposal
        price = layout_probe_value(layers, row["committed_route"]["stamps"], domain,
                                   row["wall_seconds"], budget)
        if "posteriors" not in price:
            return None
        offers[key] = dict(batch=current, limit=bound, by_rank=ranks, price=price)
    if selected not in offers or len({x["batch"] for x in offers.values()}) != 1:
        return None
    size = min(x["limit"] for x in offers.values())
    # Credit only improving the *current winner*. Pay for all controls
    # at their observed wall times or predicted charges, whichever costs
    # more. Do not count the same expected saving once per layout.
    post = offers[selected]["price"]["posteriors"]
    margins = {}
    for model, winner in post.items():
        spend = sum(max(row["wall_seconds"],
                        offers[row["candidate"]]["price"]["posteriors"][model]["expected_trial_seconds"])
                    for row in trials)
        gain = winner["net_seconds"]["growth"] + winner["expected_trial_seconds"]
        margins[model] = dict(projected_saving_seconds=gain, charged_seconds=spend,
                              net_seconds=gain - spend)
    buy = all(row["net_seconds"] > 0 and row["charged_seconds"] <= budget for row in margins.values())
    return dict(probe=buy, reason="POSITIVE_COHORT_VALUE" if buy else "INSUFFICIENT_COHORT_VALUE",
                current_batch=offers[selected]["batch"], proposed_batch=size, hard_seconds=budget,
                scenarios=margins, alternatives=offers)
