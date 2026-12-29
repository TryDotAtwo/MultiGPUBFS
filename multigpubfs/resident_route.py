"""Priced changes to measured, fixed-width direct BFS counts.

The generic HASH capacity in the launch plan is neither free memory nor
the number of resident bitmap states. Only use current rank inventory,
actual queues and observed direct producers. The native loader has the
last word on every attempt, including production.
"""
import json
from math import fsum, isfinite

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
        for key in ("remote_records_sent", "remote_candidate_payload_bytes", "remote_submitted_nccl_bytes"):
            value = rank.get(key)
            if type(value) is int and value >= 0:
                payload[key] = value
        records.append(payload)
    return dict(ranks=records, stamps=list(stamps))


def _directional_load_ratio(before, after):
    """Worst ratio of peak per-owner work for common nonnegative send/receive prices.

    Normalize receive price to one and sweep send price t >= 0. Between
    breakpoints of the original upper envelope each competing line divided
    by the original peak is monotone. Check the endpoints and the send-only
    limit. Parallel lines need only the largest intercept.
    """
    from fractions import Fraction

    outgoing, incoming = before["by_source"], before["by_destination"]
    proposed = tuple(zip(after["by_source"], after["by_destination"], strict=True))
    slopes = {}
    for sent, received in zip(outgoing, incoming, strict=True):
        slopes[sent] = max(slopes.get(sent, 0), received)
    hull = []
    for sent, received in sorted(slopes.items()):
        while hull:
            last, intercept, start = hull[-1]
            cross = Fraction(intercept - received, sent - last)
            if cross > start:
                break
            hull.pop()
        hull.append((sent, received, cross if hull else Fraction(0)))
    worst = Fraction(max(after["by_source"]), max(outgoing))
    for sent, received, price in hull:
        work = max(a * price.numerator + b * price.denominator for a, b in proposed)
        reference = sent * price.numerator + received * price.denominator
        worst = max(worst, Fraction(work, reference))
    return worst


def _logical_exposure(proposal):
    """Tie-break on logical volume and peak directional load over the full box.

    The worst ratio bounds every nonnegative combination of these costs.
    It does not predict physical bytes, frontier occupancy or elapsed time.
    """
    from fractions import Fraction

    proof = proposal.get("basis_proof") or {}
    before = proof.get("canonical_measure") or {}
    after = proof.get("proposed_measure") or {}
    if not all(x.get("scope") == "FULL_COORDINATE_DOMAIN" and x.get("exact") is True
               and x.get("by_source") and x.get("total") == sum(x["by_source"]) for x in (before, after)):
        return None
    if not before["total"] or len(before["by_source"]) != len(after["by_source"]):
        return None
    volume = Fraction(after["total"], before["total"])
    if all("by_destination" not in x for x in (before, after)):
        # Historical receipts only support the send-side comparison.
        return max(volume, Fraction(max(after["by_source"]), max(before["by_source"])))
    if not all(x.get("by_destination") and len(x["by_destination"]) == len(x["by_source"])
               and sum(x["by_destination"]) == x["total"] for x in (before, after)):
        return None
    return max(volume, _directional_load_ratio(before, after))


def layout_exposure(proposal, charge):
    """Share the same physical uncertainty set across local and external probes."""
    exposure = _logical_exposure(proposal)
    if exposure is not None:
        charge["full_box_worst_relative_load"] = [exposure.numerator, exposure.denominator]
        measure = proposal["basis_proof"]["canonical_measure"]
        charge["load_scope"] = ("VOLUME_AND_PEAK_SEND_RECEIVE" if "by_destination" in measure
                                else "VOLUME_AND_PEAK_SEND")
    proof = proposal.get("basis_proof") or {}
    old = (proof.get("canonical_measure") or {}).get("inter_node")
    new = (proof.get("proposed_measure") or {}).get("inter_node")
    if old and new and old.get("rank_runs") and old["rank_runs"] == new.get("rank_runs"):
        # Zero traffic before and after is still measured on this topology.
        # Keep those siblings comparable to a first cross-node transfer.
        charge["network_rank_runs"] = old["rank_runs"]
        if old["total"]:
            network = _logical_exposure(dict(basis_proof=dict(canonical_measure=old,
                                                              proposed_measure=new)))
            if network is not None and exposure is not None:
                charge["network_worst_relative_load"] = [network.numerator, network.denominator]
                exposure = max(exposure, network)
        elif new["total"]:
            # No finite relative bound for introducing network traffic.
            charge["network_load_unbounded"] = True
    return exposure


def _measured_cut(proposal):
    return (proposal.get("model_target") == "AFFINE_INTERVAL_CROSSINGS"
            or (proposal.get("basis_proof") and (proposal.get("owner_mode") == "cyclic_rank"
                or proposal.get("model_target") == "AFFINE_CYCLIC_OWNER_CUT")))


def order_interval_leaves(order, leaves, recipes, dependencies, evidence):
    """Order interchangeable optional probes within their existing slots.

    Never move a control, a reserved launch, or a candidate across operator
    families. The worst ratio is a structural tie-break only. No transfer
    count is converted to seconds or used to prune a feasible program.
    """
    groups = {}
    for index, key in enumerate(order):
        parent = leaves.get(key)
        if not parent or parent not in order:
            continue
        recipe = recipes.get(key) or {}
        proposal = recipe.get("coordinate_proposal") or {}
        if not _measured_cut(proposal):
            continue
        charge = dict(candidate=key, control=parent)
        exposure = layout_exposure(proposal, charge)
        if exposure is None:
            continue
        group = (parent, tuple(dependencies.get(key, ())), recipe.get("generation"),
                 recipe.get("frontier_bits"), recipe.get("route_geometry"),
                 tuple(recipe.get("logical_owners") or ()), charge["load_scope"],
                 tuple(tuple(map(tuple, spans)) for spans in charge.get("network_rank_runs", ())))
        groups.setdefault(group, []).append((index, charge.get("network_load_unbounded", False),
                                             exposure, charge))
    result = list(order)
    for entries in groups.values():
        if len(entries) < 2:
            continue
        ranked = sorted(entries, key=lambda entry: entry[1:3])
        evidence.setdefault("interval_probe_order", []).append([entry[3] for entry in ranked])
        for (slot, *_), (_, _, _, charge) in zip(entries, ranked, strict=True):
            result[slot] = charge["candidate"]
    return result


def _subset_cut(measure, work):
    """Logical labeled crossings only. No density, wire or timing assumption."""
    slopes = measure.get("cut_envelope")
    if not slopes or measure.get("exact") is not True:
        return None
    domain = sum(n for _, n in slopes)
    if not 0 <= work <= domain:
        return None

    def upper(count):
        value = 0
        for degree, size in slopes:
            take = min(count, size)
            value += degree * take
            count -= take
            if not count:
                break
        return value

    return measure["total"] - upper(domain - work), upper(work)


def _replay_bounds(proposal, work):
    measure = (proposal.get("basis_proof") or {}).get("proposed_measure") or {}
    bounds = _subset_cut(measure, work)
    if bounds is None:
        return None
    result = dict(expanded=work, rank_cut=bounds)
    if measure.get("inter_node"):
        result["node_cut"] = _subset_cut(measure["inter_node"], work)
    # For either direction the busiest participant cannot exceed
    # the whole subset cut or its own full-box volume. The complement
    # removes at most total - lower edges from any single participant.
    for scope, cut in (("rank", measure), ("node", measure.get("inter_node"))):
        pair = result.get(scope + "_cut")
        if not pair:
            continue
        low, high = pair
        for direction, field in (("send", "by_source"), ("receive", "by_destination")):
            counts = cut.get(field)
            if counts and sum(counts) == cut["total"]:
                peak = max(counts)
                floor = max((low + len(counts) - 1) // len(counts), peak - (cut["total"] - low))
                result[scope + "_" + direction] = (floor, min(peak, high))
    return result


def _prefer_replay_bounds(tied):
    # Compare only siblings on identical work and topology. This is a
    # minimax volume and directional peak tie-break, never a veto on a legal representation.
    if len(tied) < 2:
        return tied
    rows = [item[4] for item in tied]
    bounds = [row.get("replay_cut_bounds") for row in rows]
    if not all(bounds) or any(
            row["control"] != rows[0]["control"]
            or row.get("network_rank_runs") != rows[0].get("network_rank_runs")
            or b["expanded"] != bounds[0]["expanded"] for row, b in zip(rows, bounds)):
        return tied
    keys = [k for k in ("rank_cut", "rank_send", "rank_receive", "node_cut", "node_send", "node_receive")
            if bounds[0].get(k)]
    if any({k for k, value in b.items() if k != "expanded" and value} != set(keys) for b in bounds):
        return tied
    costs = [tuple(b[k][1] for k in keys) for b in bounds]
    return [item for item, cost in zip(tied, costs)
            if not any(other != cost and all(a <= b for a, b in zip(other, cost)) for other in costs)]


def _prefer_cyclic_volume(tied, recipes, deadline):
    """Break an equal-value tie only on proved full-replay edge volume.

    The cyclic owner is the rank residue. Replaying a complete certified
    box expands every input once. No throughput or link price is implied.
    Keep overlapping bounds and all candidates in the next decision.
    """
    from time import monotonic
    from .owner_layout_evidence import affine_owner_bounds

    if len(tied) < 2 or len({item[4]["control"] for item in tied}) != 1:
        return tied

    def check():
        if monotonic() >= deadline:
            raise TimeoutError

    bounds = []
    for _, _, key, parent, charge in tied:
        cert = recipes[key].get("coordinate_certificate") or {}
        owners = recipes[key].get("logical_owners") or ()
        if (not owners or cert.get("domain") != parent.get("certified_reachable_states")
                or not parent.get("certified_reachable_states")
                or (cert.get("layout") or {}).get("schema") not in (1, 2)
                or tuple(owners) != tuple((recipes.get(charge["control"]) or {}).get("logical_owners") or ())):
            return tied
        try:
            proof = affine_owner_bounds(cert, len(owners), check=check)
        except TimeoutError:
            return tied
        if not proof:
            return tied
        low, high = proof["cyclic_crossings_lower"], proof["cyclic_crossings_upper"]
        charge["full_replay_cyclic_crossings"] = [low, high]
        bounds.append((low, high))
    best_upper = min(high for _, high in bounds)
    return [item for item, (low, _) in zip(tied, bounds) if low <= best_upper]


def next_layout(evidence, candidates, observed, leader, stamps, budget, *, replay=False):
    """Reprice every ready branch of the actual layout dependency graph.

    A measured direct prefix is both a storage fallback and an observation.
    Losing to a parent does not invalidate the prefix as a control. A timed
    cohort replay has already paid for its entire dependency chain.
    """
    from time import monotonic
    from .memory_admission import DENSE_LAYOUT_CONTROLS

    started = monotonic()
    recipes = evidence["dense_plan_recipes"]
    best = leader["candidate"]
    domain = leader["fixed_domain"]["domain"]
    options = []
    for key in candidates:
        parent = DENSE_LAYOUT_CONTROLS.get(key)
        control = observed.get(parent)
        proposal = (recipes.get(key) or {}).get("coordinate_proposal") or {}
        # The control registry certifies the dependency, not a particular
        # traffic model. A legal basis need not have a full-box cut.
        if (not control or key in observed or not control.get("native_seconds")
                or not proposal or not stamps.get(best)
                or control.get("layer_sizes") != leader.get("layer_sizes")):
            continue
        if replay:
            return key, control
        siblings = []
        for other, row in observed.items():
            if (DENSE_LAYOUT_CONTROLS.get(other) == parent and row.get("wall_seconds")
                    and row.get("layer_sizes") == control["layer_sizes"]
                    and row.get("fixed_domain") == control.get("fixed_domain")
                    and row.get("comparison_excluded") in (None, "CANONICAL_FASTER_OR_CONTRADICTORY_TIMING")
                    and all(row.get(k) == control.get(k) for k in (
                        "pilot_launch_mode", "pilot_communicator_reused_by_rank",
                        "admitted_batches", "admitted_queue_capacities"))):
                siblings.append((stamps.get(other), row["wall_seconds"]))
        price = layout_probe_value(control["layer_sizes"], stamps.get(parent), domain,
                                   control["wall_seconds"], budget, incumbent_stamps=stamps.get(best),
                                   siblings=siblings, incumbent_wall=leader["wall_seconds"], proofs=(control, leader))
        charge = dict(price, candidate=key, control=parent, incumbent=best)
        exposure = layout_exposure(proposal, charge)
        evidence.setdefault("resident_layout_offer", charge)
        evidence.setdefault("resident_layout_offers", []).append(charge)
        if price["probe"]:
            bounds = _replay_bounds(proposal, sum(control["layer_sizes"][:-1]))
            if bounds:
                charge["replay_cut_bounds"] = bounds
            margin = min(m["decision_seconds"] for m in price["posteriors"].values())
            options.append((margin, exposure, key, control, charge))
    if not options:
        return None
    margin = max(x[0] for x in options)
    tied = [x for x in options if x[0] == margin]
    # Unknown network prices include the case of dominant inter-node cost.
    finite = [x for x in tied if not x[4].get("network_load_unbounded")]
    if finite:
        tied = finite
    tied = _prefer_replay_bounds(tied)
    # Do not spend more on ordering than the modeled value of this probe.
    # Full-box volume alone must not erase a surviving peak-load
    # tradeoff on the actual replay. Use it only without subset evidence.
    if not any(item[4].get("replay_cut_bounds") for item in tied):
        tied = _prefer_cyclic_volume(tied, recipes, min(started + budget, monotonic() + margin))
    if monotonic() - started >= budget:
        return None
    chosen = min(tied, key=lambda x: x[1]) if all(x[1] is not None for x in tied) else tied[0]
    chosen[4]["purchased"] = True
    return chosen[2], chosen[3]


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
    # A frontier bounds useful source rows, not the requested tile.
    # Admission and queue limits may both attenuate that request.
    useful = min(max(layers[:-1]), (domain + len(ranks) - 1) // len(ranks))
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
        feasible = min(memory, abi, plan["capacity"])
        bounds.append(dict(available_bytes=available, observed_workspace_bytes=charge,
                           memory_batch=memory, producer_batch=abi, live_batch=rank["queue_batch_ceiling"],
                           active_batch=active, requested_batch=current, useful_rows=useful,
                           feasible_request=feasible))
    limit = min(row["feasible_request"] for row in bounds)
    if limit <= current:
        return None
    return current, limit, bounds


def _program_bytes(proof, operator):
    if operator:
        return operator["certificate"]["program_bytes"]
    from .memory_admission import affine_tagged_program_bytes

    return affine_tagged_program_bytes(proof)


def _same_receipt(left, right):
    # JSON numbers, booleans and nulls are not interchangeable wire types.
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def _matched_program(template, recipe, proof):
    from .memory_admission import AFFINE_PROGRAM_WORDS, coordinate_generation_program

    if (recipe.get("coordinate_plan", template.candidate) != template.candidate
            or recipe.get("coordinate_control") != template.coordinate_control
            or recipe.get("coordinate_codec") != template.coordinates.receipt_codec
            or recipe.get("frontier_bits") != template.frontier_bits
            or recipe.get("route_geometry", "requested") != template.route_geometry
            or recipe.get("owner_layout", "cyclic") != template.owner_layout
            or recipe.get("expansion_policy", "push") != template.expansion
            or recipe.get("generation") != "direct" or template.generation == "materialized"):
        return False
    operator = template.operator
    if operator is None:
        return (recipe.get("generation_operator") is None
                and _program_bytes(proof, None) <= 8 * AFFINE_PROGRAM_WORDS)
    compiled = coordinate_generation_program(operator, proof)
    return (compiled is not None and compiled["mixed_rank_action"]
            and _same_receipt(recipe.get("generation_operator"), dict(
                key=operator.key, receipt_field=operator.receipt_field, certificate=compiled)))


def _program_choices(evidence):
    """All negotiated programs on the same coordinates and physical maps."""
    from .memory_admission import DENSE_COORDINATE_RECIPES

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
                or not _same_receipt(phase.get("certificate"), proof)
                or not _same_receipt(phase.get("generation_operator"), old)
                or phase.get("generation") != "compact-mixed" or not _matched_program(template, recipe, proof)):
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
                    or alt.route_geometry != template.route_geometry
                    or not _same_receipt(spec.get("coordinate_certificate"), proof)
                    or any(spec.get(k) != recipe.get(k) for k in ("logical_owners", "coordinate_request_digest"))
                    or not _matched_program(alt, spec, proof)):
                continue
            operator = spec.get("generation_operator")
            # Different ABI spellings may still produce the same native code.
            old_mode = old["certificate"]["mode"] if old else "tagged-affine-v1"
            mode = operator["certificate"]["mode"] if operator else "tagged-affine-v1"
            if mode == old_mode:
                continue
            group = {} if not index else alternatives.get(alt.operator)
            if group is None or alt.coordinate_control != group.get(template.coordinate_control):
                continue
            options[alt.operator] = dict(group, **{key: other})
        alternatives = options
    for group in alternatives.values():
        # Programs can have different sizes before and after Q. Charge the
        # largest change over the measured controls, not just the first one.
        delta = max(
            _program_bytes(recipes[key]["coordinate_certificate"], recipes[other].get("generation_operator"))
            - _program_bytes(recipes[key]["coordinate_certificate"], recipes[key].get("generation_operator"))
            for key, other in group.items()
        )
        yield group, delta


def _can_reduce_source_waves(layers, live, projected):
    """Necessary opportunity, not evidence of actual rank imbalance.

    A source can own at most the whole expanded layer. If it could own
    old + 1 parents, a wider queue could avoid a second wave. Equal
    aggregate lower bounds cannot rule that out. The terminal layer is
    not expanded in this comparison.
    """
    largest = max(layers[:-1], default=0)
    return any(old < largest and new > old for old, new in zip(live, projected))


def _wave_count(layers, limits):
    total = sum(limits)
    # Pigeonhole lower bound on waves across simultaneous ranks per layer.
    # The real execution may be skewed and slower.
    return sum((n + total - 1) // total for n in layers[:-1])


def _projected_width(rank, target):
    """Conditional request-to-queue response anchored at the observed request."""
    requested = rank.get("requested_batch", rank["active_batch"])
    live = rank["live_batch"]
    # A source already covering every measured expansion has no further
    # opportunity on this replay. Do not forecast an artificial regression.
    projected = live * target // requested
    return min(projected, max(live, rank.get("useful_rows", projected)))


def _cohort_width(changes):
    """Least shared request matching every useful queue at the feasible ceiling.

    For a requested width x, the linear model yields floor(live*x/requested).
    Inverting the floor for each attainable integer target and taking their
    maximum preserves every rank's modeled opportunity, including skew.
    """
    ceiling = min(limit for _, limit, _ in changes.values())
    return max((_projected_width(rank, ceiling) * current + rank["live_batch"] - 1)
               // rank["live_batch"]
               for current, _, ranks in changes.values() for rank in ranks)


def _remaining_wave_ratio(old, active, proposal, target):
    """Relative changes in reciprocal tile width, for each source independently."""
    ratios = []
    ranks = proposal.get("by_rank", ())
    if len(ranks) != len(old) or len(active) != len(old):
        return None
    for previous, current, projected in zip(old, active, ranks):
        a, b = previous["queue_batch_ceiling"], current["queue_batch_ceiling"]
        if projected["live_batch"] != b or not 0 < a <= b:
            return None
        c = _projected_width(projected, target)
        if a == b == c:
            continue
        if c < b or a == b:
            # No previous response for a newly changing source.
            return None
        # (1/b - 1/c) / (1/a - 1/b). With nonnegative fixed cost per
        # wave, any mixture of these source effects is <= their maximum.
        ratios.append(a * (c - b) / (c * (b - a)))
    return max(ratios, default=None)


def price_repeated_axis(evidence, offer, accepted):
    """Update the price of a new replay after a paired response on this machine.

    The original exchangeable forecast allows interactions to change the
    result. The additional sensitivity model preserves dimensionless program
    responses, or a local nonnegative charge per wave. Neither model supplies
    a production timing or authorizes a launch without the ordinary controls.
    """
    prior = next((item for item in reversed(accepted) if item[0]["kind"] == offer["kind"]), None)
    if prior is None:
        return offer
    old_offer, original, changed = prior
    old = {r["candidate"]: r for r in original}
    new = {r["candidate"]: r for r in changed}
    now = {r["candidate"]: r for r in evidence["attempts"]}
    leader = evidence["selected"]
    sizes = evidence["matched_layer_sizes"]
    if set(now) != set(new) or leader not in now or set(offer["alternatives"]) != set(now):
        return offer
    rows = []
    for key, arm in old_offer["alternatives"].items():
        replacement = arm["replacement"]
        if key not in old or replacement not in new:
            return offer
        candidate = offer["alternatives"][replacement]
        if candidate["replacement"] != key:
            return offer
        before, after, current = old[key], new[replacement], now[replacement]
        factor = None
        if offer["kind"] == "route":
            if old_offer["proposed_batch"] != offer["current_batch"]:
                return offer
            factor = _remaining_wave_ratio(before["committed_route"]["ranks"],
                                           after["committed_route"]["ranks"],
                                           candidate, offer["proposed_batch"])
            if factor is None:
                return offer
        rows.append((before, after, current, factor))
    # One common split, chosen from committed work. The empirical response
    # is meaningful only on equal work and the same request-local cohort.
    observations = [r for before, after, current, _ in rows for r in (before, after, current)]
    if len(rows) != len(now) or any(r.get("layer_sizes") != sizes for r in observations):
        return offer
    stamps = [r["committed_route"]["stamps"] for r in observations]
    total = sum(sizes[:-1])
    split = None
    prefix = 0
    for i, n in enumerate(sizes[:-2], 1):
        prefix += n
        if all(len(t) == len(sizes) and t[0] < t[i] < t[-1] for t in stamps):
            split = min(split or (total, i, prefix), (abs(2 * prefix - total), i, prefix))
    if split is None:
        return offer
    _, mid, first = split
    work = offer["alternatives"][leader]["price"]["remaining_states"]
    paths = [v for name, v in work.items() if name.startswith("path_")]
    # Savings scale linearly with work. Require the repeat to pay for
    # itself under both the exchangeable and recent work forecasts.
    # A reachability proof leaves a single path. Legacy receipts without
    # paths cannot establish a repeat's value from growth alone.
    if not paths:
        return dict(offer, probe=False, reason="MISSING_REPEAT_WORK_EVIDENCE")
    remaining = min(fsum(paths) / len(paths), paths[-1])
    opportunities = []
    for left, right, inputs in ((0, mid, first), (mid, -1, total - first)):
        def elapsed(row):
            t = row["committed_route"]["stamps"]
            return t[right] - t[left]
        # Give each matched block perfect hindsight among all arms.
        # This is optimistic even before charging the whole control cohort.
        incumbent = elapsed(now[leader])
        best = incumbent
        for before, after, current, factor in rows:
            ratio = elapsed(before) / elapsed(after)
            if factor is not None:
                ratio = max(0., 1. - max(0., ratio - 1.) * factor)
            best = min(best, elapsed(current) * ratio)
        opportunities.append((incumbent - best) * remaining / inputs)
    # Bayesian bootstrap over the paired blocks. The posterior gives one
    # count to each observed block, no unobserved pseudo-counts. Its mean
    # is the empirical mean. Reset uses only the most recent block.
    support = {"pooled": sum(opportunities) / len(opportunities), "reset": opportunities[-1]}
    scenarios = {}
    for name, previous in offer["scenarios"].items():
        gain = min(previous["projected_saving_seconds"], support[name])
        scenarios[name] = dict(previous, exchangeable_saving_seconds=previous["projected_saving_seconds"],
                               paired_saving_seconds=support[name], projected_saving_seconds=gain,
                               net_seconds=gain - previous["charged_seconds"])
    buy = offer["probe"] and all(s["net_seconds"] > 0 for s in scenarios.values())
    return dict(offer, probe=buy, scenarios=scenarios,
                reason=offer["reason"] if buy else "NO_ROBUST_REPEAT_VALUE",
                paired_response=dict(kind=offer["kind"], remaining_inputs=remaining, split=mid, expanded_inputs=[first, total-first],
                                     previous_batch=old_offer["current_batch"],
                                     accepted_batch=old_offer["proposed_batch"],
                                     block_opportunity_seconds=opportunities,
                                     scope="LOCAL_RESPONSE_SENSITIVITY_ONLY"))


def _price_width_response(common, alternatives, trials, selected, layers, domain, budget):
    """Price changing only a tile before observing its response.

    Contrast the unrestricted proposal with an unchanged per-input cost
    plus any nonnegative per-wave costs on any ranks. In the continuous
    stream approximation those terms scale as 1 / usable tile width. For
    a sum or the maximum across ranks the smallest retained fraction is
    a lower bound on the new pace within this model. Take the best
    attainable pace over the whole cohort, including losing layouts.
    Waves need not be full in production, and changes to contention, cache
    or overlap can violate this model. It never certifies a speed or fit.
    """
    floors = {}
    constrained = {}
    work = sum(layers[:-1])
    for row in trials:
        key = row["candidate"]
        ranks = alternatives[key]["by_rank"]
        stamps = row["committed_route"]["stamps"]
        fraction = min(r["live_batch"] / r["projected_live_batch"] for r in ranks)
        floors[key] = fraction * (stamps[-1] - stamps[0]) / work
        constrained[key] = layout_probe_value(
            layers, stamps, domain, row["wall_seconds"], budget, pace_floor=floors[key], proofs=trials)
        if "posteriors" not in constrained[key]:
            return None
    best = min(floors.values())
    leader = next(r for r in trials if r["candidate"] == selected)
    value = layout_probe_value(layers, leader["committed_route"]["stamps"], domain,
                               leader["wall_seconds"], budget, pace_floor=best, proofs=trials)
    scenarios = {}
    for name, old in common["scenarios"].items():
        result = value["posteriors"][name]
        gain = result["decision_seconds"] + result["expected_trial_seconds"]
        cost = sum(max(row["wall_seconds"], constrained[row["candidate"]]["posteriors"][name][
            "expected_trial_seconds"]) for row in trials)
        scenarios[name] = dict(exchangeable_saving_seconds=old["projected_saving_seconds"],
                               projected_saving_seconds=gain, charged_seconds=cost,
                               net_seconds=gain - cost)
    buy = common["probe"] and all(x["net_seconds"] > 0 and x["charged_seconds"] <= budget
                                  for x in scenarios.values())
    reason = ("NO_NET_WAVE_VALUE" if common["probe"] and not buy else common["reason"])
    return dict(common, probe=buy, scenarios=scenarios, reason=reason,
                response=dict(model="continuous_nonnegative_wave_cost_v1",
                              scope="CONDITIONAL_FORECAST_ONLY", best_pace_floor=best,
                              pace_floor_by_candidate=floors))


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
        price = layout_probe_value(layers, active["stamps"], domain, row["wall_seconds"], budget, proofs=(row,))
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
        gain = winner["decision_seconds"] + winner["expected_trial_seconds"]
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
    size = _cohort_width(changes)
    if size <= current:
        return
    offers = {}
    extra = 0
    for key, (_, limit, ranks) in changes.items():
        live = [r["live_batch"] for r in ranks]
        projected = [_projected_width(r, size) for r in ranks]
        before = _wave_count(layers, live)
        after = _wave_count(layers, projected)
        if not _can_reduce_source_waves(layers, live, projected):
            return
        ranks = [dict(r, projected_live_batch=b) for r, b in zip(ranks, projected)]
        extra = max(extra, *(r["observed_workspace_bytes"] * (size - r["active_batch"])
                             // r["active_batch"] for r in ranks))
        offers[key] = dict(batch=current, limit=limit, by_rank=ranks, price=prices[key],
                           observed_wave_floor=before, projected_wave_floor=after, replacement=key)
    route = _price_width_response(common, offers, trials, selected, layers, domain, budget)
    if route is None:
        return
    yield dict(route, kind="route", proposed_batch=size, alternatives=offers,
               projected_extra_bytes_per_rank=extra)


def _block_share(a, b):
    """Mean share of work of block A under a paired Bayesian bootstrap."""
    from decimal import Decimal, localcontext
    from sys import float_info

    if a == b:
        return 0.5  # symmetry
    with localcontext() as ctx:
        # Squared difference of adjacent integer exposures can cost twice
        # their digit count in precision in the analytic integral.
        ctx.prec = 2 * len(str(max(a, b))) + len(str(1 << float_info.mant_dig))
        x, y = Decimal(a), Decimal(b)
        return float(x * ((x - y) - y * (x / y).ln()) / (x - y) ** 2)


def continuation_cost(before, after, sizes, domain, clock_error):
    """Conditional expected saving on restart given a matched busy phase.

    The caller checks matched operators, worker state, proof and prefix.
    Only the contiguous suffix requiring multiple batches on both arms
    informs the marginal pace. The entire cold prefix is charged once.
    """
    from math import fsum

    if (not sizes or not all(map(_positive, sizes)) or not _positive(domain)
            or sum(sizes) >= domain):
        return None
    limits, times, walls = [], [], []
    for row in (before, after):
        stamps = (row.get("committed_route") or {}).get("stamps") or ()
        wall = row.get("wall_seconds")
        plans = row.get("rank_geometry") or ()
        widths = [p.get("batch") for p in plans]
        if (not widths or not all(map(_positive, widths))
                or row.get("layer_sizes") != sizes or len(stamps) != len(sizes)
                or not all(type(t) in (float, int) and isfinite(t) and t >= 0 for t in stamps)
                or any(t > u for t, u in zip(stamps, stamps[1:]))
                or type(wall) not in (int, float) or not isfinite(wall)
                or not 0 < stamps[-1] - stamps[0] <= wall):
            return None
        # A requested tile can exceed the usable queue on a subset of
        # ranks. Only a complete, consistent receipt tightens the bound.
        ranks = row["committed_route"].get("ranks") or ()
        live = [rank.get("queue_batch_ceiling") for rank in ranks]
        if len(live) == len(widths) and all(_positive(q) and q <= w for q, w in zip(live, widths)):
            widths = live
        limits.append(sum(widths))
        times.append(stamps)
        walls.append(wall)
    # Even an ideal owner assignment cannot fit in a single producer round.
    ceiling = max(limits)
    if sizes[-1] <= ceiling:
        return None
    end = start = len(sizes) - 1
    while start and sizes[start - 1] > ceiling:
        start -= 1
    total = sum(sizes[start:end])
    split = None
    first = 0
    for i in range(start + 1, end):
        first += sizes[i - 1]
        if all(t[start] < t[i] < t[end] for t in times):
            point = (abs(total - 2 * first), i, first)
            if split is None or point < split:
                split = point
    if split is None:
        return None
    _, mid, first = split
    last = total - first
    # One observed count per matched block, no added observations. The
    # random frequency W has law Beta(1,1). Integrate W*a/(W*a+(1-W)*b)
    # to average the ratio of elapsed time to work for a long stream.
    share = _block_share(first, last)

    def saving(i, j, n):
        a, b = times
        return (fsum((a[j], -a[i], -b[j], b[i])) / n,
                clock_error(a[j], a[i], b[j], b[i]) / n)

    early, early_err = saving(start, mid, first)
    late, late_err = saving(mid, end, last)
    average = share * early + (1 - share) * late
    error = share * early_err + (1 - share) * late_err
    replay = walls[0] - walls[1]
    # A changed producer or basis preserves the reachable orbit. Only
    # without that proof do we need both endpoints of the affine forecast.
    remaining = [sizes[-1], domain - sum(sizes[:-1])]
    exact = None
    for row in (before, after):
        count = row.get("certified_reachable_states")
        if count is None:
            continue
        if (type(count) is not int or not sum(sizes) <= count <= domain
                or exact is not None and exact != count):
            raise RuntimeError("INCONSISTENT_PREFIX_REACHABILITY")
        exact = count
    if exact is not None:
        remaining = [exact - sum(sizes[:-1])]
    scenarios = {}
    for model, rate, err in (("paired", average, error), ("reset", late, late_err)):
        scenarios[model] = dict(seconds_saved_per_parent=rate,
                                net_seconds=[replay + rate * n for n in remaining],
                                clock_error_seconds=[clock_error(*walls) + err * n for n in remaining])
    improves = all(v > err for row in scenarios.values()
                   for v, err in zip(row["net_seconds"], row["clock_error_seconds"]))
    return dict(model="paired_work_bootstrap_v1", scope="CONDITIONAL_MULTI_BATCH_CONTINUATION",
                admitted_parent_limits=limits, checkpoints=[start, mid, end],
                expanded_inputs=[first, last], earlier_work_share=share,
                replay_saving_seconds=replay, remaining_inputs=remaining,
                scenarios=scenarios, improves=improves)
