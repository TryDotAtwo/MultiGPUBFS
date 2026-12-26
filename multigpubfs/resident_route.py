"""Priced changes to measured, fixed-width direct BFS counts.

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
                           memory_batch=memory, producer_batch=abi, live_batch=rank["queue_batch_ceiling"],
                           active_batch=active))
    # More parents than all observed rank tiles together proves that
    # some source needed multiple waves, independently of the owner skew.
    if limit <= current or max(layers[:-1]) <= sum(b["live_batch"] for b in bounds):
        return None
    return current, limit, bounds


def _program_bytes(proof, operator):
    if operator:
        return operator["certificate"]["program_bytes"]
    # The native dense program is [tag,p,r,G], then a bias vector
    # and a square matrix of u64 words for each original action.
    r = len(proof["basis"])
    return 8 * (4 + len(proof["move_linear"]) * (r + r * r))


def _program_choices(evidence):
    """All negotiated programs on the same coordinates and physical maps."""
    from .memory_admission import DENSE_COORDINATE_RECIPES, coordinate_generation_program

    recipes = evidence.get("dense_plan_recipes") or {}
    alternatives = {}
    rows = evidence["attempts"]
    for index, row in enumerate(rows):
        key = row["candidate"]
        template, recipe = DENSE_COORDINATE_RECIPES.get(key), recipes.get(key) or {}
        phase = row.get("cyclic_phase_rank") or {}
        proof = recipe.get("coordinate_certificate")
        old = recipe.get("generation_operator")
        if (not template or template.expansion != "push" or template.control
                or template.color_control or template.execution_control
                or not template.coordinates.generation_operators or not proof
                or not proof.get("basis") or not proof.get("move_linear")
                or phase.get("certificate") != proof or phase.get("generation_operator") != old
                or phase.get("generation") != "compact-mixed" or recipe.get("generation") != "direct"):
            return
        options = {}
        for other in evidence["candidates"]:
            if other in (evidence.get("excluded") or {}):
                continue
            alt, spec = DENSE_COORDINATE_RECIPES.get(other), recipes.get(other) or {}
            if (not alt or alt.operator == template.operator or alt.control
                    or alt.color_control or alt.execution_control
                    or alt.coordinates != template.coordinates or alt.owner_layout != template.owner_layout
                    or alt.expansion != template.expansion or alt.frontier_bits != template.frontier_bits
                    or alt.route_geometry != template.route_geometry or spec.get("generation") != "direct"
                    or spec.get("expansion_policy", "push") != "push"
                    or any(spec.get(k) != recipe.get(k) for k in (
                        "coordinate_certificate", "coordinate_codec", "logical_owners", "frontier_bits",
                        "route_geometry", "owner_layout", "coordinate_request_digest"))):
                continue
            operator = spec.get("generation_operator")
            if alt.operator:
                compiled = coordinate_generation_program(alt.operator, proof)
                if (not compiled or not compiled["mixed_rank_action"] or compiled["mode"] == "tagged-affine-v1"
                        or operator != dict(key=alt.operator.key, receipt_field=alt.operator.receipt_field,
                                            certificate=compiled)):
                    continue
            elif operator is not None or not old or old["certificate"]["mode"] == "tagged-affine-v1":
                continue
            group = {} if not index else alternatives.get(alt.operator)
            if group is None or alt.coordinate_control != group.get(template.coordinate_control):
                continue
            options[alt.operator] = dict(group, **{key: other})
        alternatives = options
    for group in alternatives.values():
        first = rows[0]["candidate"]
        spec = recipes[first]
        proof = spec["coordinate_certificate"]
        delta = (_program_bytes(proof, recipes[group[first]].get("generation_operator"))
                 - _program_bytes(proof, spec.get("generation_operator")))
        yield group, delta


def _wave_count(layers, limits):
    total = sum(limits)
    # Pigeonhole lower bound on waves across simultaneous ranks per layer.
    # The real execution may be skewed and slower.
    return sum((n + total - 1) // total for n in layers[:-1])


def resident_offers(evidence, inventory, budget):
    """Reprice after each decision using only the current matched cohort.

    Unknown effects are exchangeable scheduling hypotheses. The arithmetic
    and geometry trials each replay every active map with its dependencies.
    No prior speed is copied to a new program, width or worker group.
    """
    if (evidence.get("status") != "FIXED_DOMAIN_CAPACITY"
            or evidence.get("final_round_skipped") != "HASH_STORAGE_LOWER_BOUND"
            or not isfinite(budget) or budget <= 0):
        return
    layers = evidence.get("matched_layer_sizes")
    selected = evidence.get("selected")
    domain = (evidence.get("selected_fixed_domain") or {}).get("domain")
    trials = evidence.get("attempts") or ()
    if not _positive(domain) or not layers or len(layers) < 2 or not trials:
        return
    prices, changes, batches = {}, {}, set()
    for row in trials:
        key = row["candidate"]
        plans = row.get("rank_geometry") or ()
        active = row.get("committed_route") or {}
        if (key in prices or row.get("reason") != "PROFILE_HASH_FOOTPRINT"
                or row.get("layer_sizes") != layers or not row.get("native_seconds")
                or row.get("comparison_excluded") not in (None, "CANONICAL_FASTER_OR_CONTRADICTORY_TIMING")
                or row.get("pilot_launch_mode") not in ("isolated", "resident")
                or not plans or not active.get("stamps") or len(active.get("ranks", ())) != len(plans)
                or not all(_positive(p.get("batch")) for p in plans)):
            return
        batches.update(p["batch"] for p in plans)
        price = layout_probe_value(layers, active["stamps"], domain, row["wall_seconds"], budget)
        if "posteriors" not in price:
            return
        prices[key] = price
        proposal = _proposal(row, inventory, layers, domain)
        if proposal is not None:
            changes[key] = proposal
    if selected not in prices or len(batches) != 1:
        return
    current = batches.pop()
    margins = {}
    for model, winner in prices[selected]["posteriors"].items():
        spend = sum(max(row["wall_seconds"],
                        prices[row["candidate"]]["posteriors"][model]["expected_trial_seconds"])
                    for row in trials)
        gain = winner["net_seconds"]["growth"] + winner["expected_trial_seconds"]
        margins[model] = dict(projected_saving_seconds=gain, charged_seconds=spend,
                              net_seconds=gain - spend)
    buy = all(row["net_seconds"] > 0 and row["charged_seconds"] <= budget for row in margins.values())
    common = dict(probe=buy, reason="POSITIVE_COHORT_VALUE" if buy else "INSUFFICIENT_COHORT_VALUE",
                  current_batch=current, hard_seconds=budget, scenarios=margins)
    for partners, delta in _program_choices(evidence):
        offers = {k: dict(price=prices[k], replacement=v) for k, v in partners.items()}
        yield dict(common, kind="program", proposed_batch=current, alternatives=offers,
                   projected_extra_bytes_per_rank=delta)
    if len(changes) != len(trials):
        return
    size = min(proposal[1] for proposal in changes.values())
    offers = {}
    extra = 0
    for key, (_, limit, ranks) in changes.items():
        live = [r["live_batch"] for r in ranks]
        projected = [r["live_batch"] * size // r["active_batch"] for r in ranks]
        before = _wave_count(layers, live)
        after = _wave_count(layers, projected)
        if after >= before:
            return
        extra = max(extra, *(r["observed_workspace_bytes"] * (size - r["active_batch"])
                             // r["active_batch"] for r in ranks))
        offers[key] = dict(batch=current, limit=limit, by_rank=ranks, price=prices[key],
                           observed_wave_floor=before, projected_wave_floor=after, replacement=key)
    yield dict(common, kind="route", proposed_batch=size, alternatives=offers,
               projected_extra_bytes_per_rank=extra)
