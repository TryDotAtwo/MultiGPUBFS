"""Choose a source batch from exact external segmented BFS prefixes."""

from fractions import Fraction
from itertools import accumulate
import json
from math import fsum, isqrt, ulp
import time

from .execution_cache import coordinate_scope
from .pilot_value import matched_rate_evidence, ownership_probe_value

_PLAN_SIZING_FIELDS = {
    "batch", "capacity", "queue_capacity", "table_slots", "device_bytes",
    "sorted_owner_bytes", "driver_graph_reserve_bytes",
}


def _fixed_plan(plan):
    return {key: value for key, value in plan.items() if key not in _PLAN_SIZING_FIELDS}


def batch_profile_geometry(admission):
    ownership = admission["owner_cuts"]
    if "weighted_dense_owner_ends" in admission:
        ownership = {"weighted_dense_owner_ends": admission["weighted_dense_owner_ends"]}
        if "bitmap_rotation_rank" in admission:
            ownership["bitmap_rotation_rank"] = admission["bitmap_rotation_rank"]
    return [ownership, [
        dict(_fixed_plan(plan), batch=plan["batch"], queue_capacity=plan["queue_capacity"])
        for plan in admission["rank_plans"]
    ]]


def batch_profile_key(identity, env, inventory, baseline):
    ranks = [[row.get(field) for field in (
        "device", "total_bytes", "compute_major", "compute_minor", "sm_count", "l2_bytes",
        "cold_additional_reserve_bytes",
    )] for row in inventory]
    settings = {key: value for key, value in env.items()
                if key.startswith(("NCCL_", "CUDA_", "MGBFS_GENERIC_"))
                or key == "MGBFS_PROFILE_PRESSURE_NAMESPACE"}
    return json.dumps([{key: value for key, value in identity.items() if key != "seconds"},
                       settings, ranks, batch_profile_geometry(baseline), coordinate_scope.get()], sort_keys=True)


def remember_batch_profile(cache, key, admission, profile, result):
    cache.pop(key, None)
    if (profile["status"] not in ("MEASURED_EQUAL_PREFIX_EXTERNAL_BATCH_PROFILE",
                                  "REUSED_MEASURED_EXTERNAL_BATCH_PROFILE")
            or result["status"] != "COMPLETE"):
        return
    prefix = profile["common_layer_sizes"]
    if result["layer_sizes"][:len(prefix)] != prefix:
        return
    trial = next(item for item in profile["pilots"] if item["requested_batch"] == profile["selected_batch"])
    if (trial["comparison"] != "MATCHED_PREFIX"
            or trial["admitted_batches_by_rank"] != [row["admitted_batch"] for row in result["segment_memory_by_rank"]]
            or trial["admitted_owner_cuts"] != result["owner_cuts"]):
        return
    cache[key] = (batch_profile_geometry(admission), profile)


def _pilot_evidence(admission, reports, requested_batch=None):
    """Validate a whole launch, with a uniform batch only for batch-only trials."""
    devices = admission["devices"]
    rank_plans = admission["rank_plans"]
    if (not devices or len(reports) != len(devices) or len(rank_plans) != len(devices)
            or requested_batch is not None and admission["plan"]["batch"] != requested_batch):
        raise RuntimeError("EXTERNAL_PROFILE_ADMISSION_MISMATCH")

    first = reports[0]
    sizes = first["layer_sizes"]
    if not sizes or sizes[0] != 1 or any(type(count) is not int or count < 1 for count in sizes):
        raise RuntimeError("EXTERNAL_PROFILE_PREFIX_MISMATCH")
    backend = first["backend"]
    strategy = first["segment_strategy"]
    if backend not in ("EXPERIMENTAL_SEGMENTED24", "EXPERIMENTAL_PERMUTATION_BITMAP"):
        raise RuntimeError("EXTERNAL_PROFILE_BACKEND_MISMATCH")

    owner_cuts = None
    if backend == "EXPERIMENTAL_SEGMENTED24":
        owner_cuts = first["segment_memory"].get("admitted_owner_cuts")
        if (not isinstance(owner_cuts, list) or len(owner_cuts) != len(devices) + 1
                or any(type(cut) is not int for cut in owner_cuts)
                or owner_cuts[0] != 0 or owner_cuts[-1] != 1 << 32
                or any(left >= right for left, right in zip(owner_cuts, owner_cuts[1:]))):
            raise RuntimeError("EXTERNAL_PROFILE_OWNER_CUTS_MISMATCH")

    committed, actual_batches = [], []
    for rank, (device, plan, report) in enumerate(zip(devices, rank_plans, reports)):
        planned_batch = plan.get("batch") if isinstance(plan, dict) else None
        if (type(planned_batch) is not int or planned_batch < 1
                or requested_batch is not None and planned_batch != requested_batch
                or report["rank"] != rank or report["world"] != len(devices) or report["device"] != device
                or report["graph_digest"] != admission["graph_digest"] or report["plan"] != plan):
            raise RuntimeError("EXTERNAL_PROFILE_RANK_GEOMETRY_MISMATCH")
        if any(report[key] != first[key] for key in ("status", "reason", "layer_sizes")):
            raise RuntimeError("EXTERNAL_PROFILE_PREFIX_MISMATCH")
        if report["backend"] != backend or report["segment_strategy"] != strategy:
            raise RuntimeError("EXTERNAL_PROFILE_BACKEND_MISMATCH")
        stamps = report["layer_committed_seconds"]
        if (len(stamps) != len(sizes) or stamps[0] != 0
                or any(type(stamp) not in (int, float) or not 0 <= stamp < float("inf") for stamp in stamps)
                or any(a > b for a, b in zip(stamps, stamps[1:]))):
            raise RuntimeError("EXTERNAL_PROFILE_INVALID_COMMIT_TIME")
        memory = report["segment_memory"]
        if owner_cuts is not None:
            rank_cuts = memory.get("admitted_owner_cuts")
            if rank_cuts != owner_cuts or any(type(cut) is not int for cut in rank_cuts):
                raise RuntimeError("EXTERNAL_PROFILE_OWNER_CUTS_MISMATCH")
        actual_batch = memory["admitted_batch"]
        if type(actual_batch) is not int or not 1 <= actual_batch <= planned_batch:
            raise RuntimeError("EXTERNAL_PROFILE_RANK_GEOMETRY_MISMATCH")
        committed.append(stamps)
        actual_batches.append(actual_batch)
    return sizes, committed, tuple(actual_batches), (backend, strategy), owner_cuts


def batch_observation_depth(prefix):
    """A depth counts global expansions, never per-device source batches.

    One root expansion has no batch choice. Two further input blocks are
    needed to contrast a pooled rate with a phase reset. Before a GPU price
    exists, minimize the worst multiplicative exposure in layers or parent
    work between that minimum and the known prefix. Include the last known
    frontier only if an expansion there could still discover another layer.
    """
    sizes = prefix.get("layer_sizes") or [1]
    minimum = 1 + 2
    certified = prefix.get("stop") == "EXHAUSTED"
    high = len(sizes) - int(certified)
    if high < minimum:
        return None if certified else minimum
    work = (0, *accumulate(sizes[:high]))

    def exposure(depth):
        return max(Fraction(depth, minimum), Fraction(high, depth),
                   Fraction(work[depth], work[minimum]), Fraction(work[high], work[depth]))

    return min(range(minimum, high + 1), key=exposure)


def _source_ceiling(sizes, batches, reports):
    """Upper envelope of useful source widths on committed expansions.

    Rank counts can be recovered from unfiltered exact route checkpoints
    only when they reproduce *all* input counts with the active degree.
    Without these counters, use global parents as an upper bound for each
    rank. Never assume an even split or include the pending output frontier.
    """
    rows = []
    for report in reports:
        memory = report["segment_memory"]
        counts = memory.get("exact_batch_committed_candidates")
        degree = memory.get("traversal_active_generators")
        if (type(degree) is not int or degree <= 0 or not isinstance(counts, list)
                or len(counts) < len(sizes) or counts[0] != 0
                or any(type(c) is not int for c in counts)):
            break
        differences = [b-a for a, b in zip(counts, counts[1:])]
        if any(d < 0 or d % degree for d in differences):
            break
        rows.append([d // degree for d in differences])
    else:
        if [sum(column) for column in zip(*rows)][:len(sizes)-1] == sizes[:-1]:
            return max(min(batch, max(row[1:len(sizes)-1]))
                       for batch, row in zip(batches, rows)), "EXACT_ROUTE_PARENT_COUNTS"
    return min(max(batches), max(sizes[1:-1])), "GLOBAL_INPUT_UPPER_BOUND"


def _next_width(limit, attempted):
    """Cover the entire positive integer range lazily, without a power grid.

    For an unknown useful width in [a, b], overfill and extra serial waves
    have worst relative exposures w/a and b/w. Their maximum is minimized
    at the integer on either side of sqrt(a*b) with smaller loss. Address
    the least resolved interval first. Each observed arm splits its interval.
    """
    start = 1
    gaps = []
    for width in sorted(set(attempted) | {limit}):
        if width > limit:
            break
        if start < width:
            end = width - 1
            gaps.append((Fraction(end, start), end, start))
        start = width + 1
    if not gaps:
        return None
    _, end, start = max(gaps)
    middle = isqrt(start * end)
    return min((middle, min(middle + 1, end)),
               key=lambda w: max(Fraction(w, start), Fraction(end, w)))


def _elapsed(committed, depth):
    # Compare offsets within each rank, not timestamps across machines.
    return [max(t[i] - t[1] for t in committed) for i in range(1, depth + 1)]


def _uncertainty(committed, depth):
    # Native commit durations are integer nanoseconds encoded in binary64.
    return max(sum(max(1e-9, ulp(t[i])) for i in (1, depth)) for t in committed)


def _contrast_value(observations, offer):
    """Sensitivity to the *observed* effect of changing source width.

    The positive-time posterior alone would keep exploring identical
    widths on a large frontier. For another exchangeable contrast, average
    the positive savings over all ordered pairs of distinct observed arms.
    This empirical scenario assumes the observed spread transfers, not
    that all untested widths are equal. No weights mix the two models.
    """
    n = len(observations)
    split = offer["split"]
    whole = offer["expanded"]
    right = sum(observations[0][1][split:-1])
    horizon = whole + offer["remaining_states"]["growth"]
    scenarios = {}
    for name, start, inputs in (("pooled", 0, whole), ("reset", split, right)):
        rates = sorted((stamps[-1] - stamps[start]) / inputs for _, _, stamps, _ in observations)
        # Each positive ordered difference appears once in this sum.
        spread = fsum((2 * i + 1 - n) * rate for i, rate in enumerate(rates))
        benefit = max(0., spread) * horizon / (n * (n - 1))
        cost = offer["posteriors"][name]["expected_trial_seconds"] + offer["readmission_seconds"]
        scenarios[name] = dict(expected_saving_seconds=benefit, net_seconds=benefit - cost)
    return scenarios


def select_batch_pilot(baseline, probe, *, deadline, prefix=None, clock=time.perf_counter):
    """Price the next cold replay after each comparable collective observation.

    probe(batch, cutoff) returns (admission, reports, admission_seconds).
    Its wall time includes ready, planning, bootstrap, all ranks and ACKs.
    A resident readmission is another query, priced by observed cold queries.
    """
    prefix = prefix or {}
    known = list(prefix.get("layer_sizes") or ())
    exact = prefix.get("stop") == "EXHAUSTED"
    # The u64 visited counter is an arithmetic ceiling, never a claim of
    # reachability. The growth scenario below uses the latest measured work.
    domain = sum(known) if exact else prefix.get("domain_upper_bound") or (1 << 64) - 1
    batch = baseline["plan"]["batch"]
    receipt = {
        "status": "INSUFFICIENT_PREFIX_CONSERVATIVE_PROFILE",
        "scope": "SAME_SEGMENTED_BACKEND_COMMITTED_LAYER_PREFIX_EXCLUDING_FIRST_LAYER",
        "measured": False, "baseline_batch": batch, "selected_batch": batch,
        "attempted_batches": [], "pilots": [], "common_depth": None,
        "common_layer_sizes": [], "scores_seconds": [], "offers": [],
    }
    if batch <= 1 or clock() >= deadline or batch_observation_depth(prefix) is None:
        return baseline, receipt

    def no_reference():
        receipt.update(status="EXTERNAL_PROFILE_REFERENCE_UNAVAILABLE", selected_batch=None)
        return None, receipt

    eligible = []
    reference = known
    terminal_depth = len(known)-1 if exact else None
    cold_anchor = engine = anchor_cuts = None
    selected = baseline
    requested, cutoff = batch, deadline
    readmission = 0.
    while requested is not None and clock() < cutoff:
        receipt["attempted_batches"].append(requested)
        trial = {"requested_batch": requested, "status": "UNAVAILABLE", "seconds": None}
        receipt["pilots"].append(trial)
        start = clock()
        result = probe(requested, cutoff)
        wall = trial["wall_seconds"] = clock() - start
        if result is None:
            if requested == batch:
                return no_reference()
            break
        admission, reports, planning = result
        readmission = max(readmission, planning)
        trial["admission_seconds"] = planning
        if any(admission[key] != baseline[key] for key in ("graph_digest", "devices")):
            raise RuntimeError("EXTERNAL_PROFILE_ADMISSION_MISMATCH")
        sizes, committed, actual_batches, backend, owner_cuts = _pilot_evidence(admission, reports, requested)
        common = min(len(reference), len(sizes))
        if reference[:common] != sizes[:common]:
            raise RuntimeError("EXTERNAL_PROFILE_PREFIX_MISMATCH")
        if len(sizes) > len(reference):
            reference = sizes
        status, reason = reports[0]["status"], reports[0]["reason"]
        if status == "COMPLETE":
            if terminal_depth is not None and terminal_depth != len(sizes) - 1:
                raise RuntimeError("EXTERNAL_PROFILE_PREFIX_MISMATCH")
            terminal_depth = len(sizes) - 1
        if terminal_depth is not None and len(reference) - 1 > terminal_depth:
            raise RuntimeError("EXTERNAL_PROFILE_PREFIX_MISMATCH")
        trial.update(status=status, reason=reason, completed_depth=len(sizes) - 1,
                     admitted_batches_by_rank=list(actual_batches), admitted_owner_cuts=owner_cuts)

        reference_plan = cold_anchor if cold_anchor is not None else baseline
        if (_fixed_plan(admission["plan"]) != _fixed_plan(reference_plan["plan"])
                or len(admission["rank_plans"]) != len(reference_plan["rank_plans"])
                or any(_fixed_plan(plan) != _fixed_plan(original)
                       for plan, original in zip(admission["rank_plans"], reference_plan["rank_plans"]))
                or (cold_anchor is not None
                    and (admission["owner_cuts"] != cold_anchor["owner_cuts"] or backend != engine
                         or owner_cuts != anchor_cuts))):
            trial["comparison"] = "INCOMPARABLE_GEOMETRY"
            if requested == batch:
                return no_reference()
            break
        if cold_anchor is None:
            cold_anchor, engine, anchor_cuts = admission, backend, owner_cuts

        complete = (status, reason) == ("COMPLETE", "FRONTIER_EXHAUSTED")
        committed_prefix = (len(sizes) > 1 and status == "INCOMPLETE"
                            and reason in ("PROFILE_LAYER_LIMIT", "DEADLINE"))
        if not (complete or committed_prefix):
            trial["comparison"] = "NO_USABLE_REPORT"
            if requested == batch:
                return no_reference()
            break
        if eligible and (any(value > bound for value, bound in zip(actual_batches, eligible[0][0]))
                         or any(actual_batches == entry[0] for entry in eligible)):
            trial["comparison"] = "NO_SMALLER_DISTINCT_BATCH"
            break
        depth = min([len(sizes) - 1] + [t["completed_depth"] for _, _, _, t in eligible])
        work = reference[1:depth + 1]
        stamps = _elapsed(committed, depth)
        if (matched_rate_evidence(work, stamps, stamps) is None or any(
                matched_rate_evidence(work, _elapsed(times, depth), stamps) is None
                for _, _, times, _ in eligible)):
            trial["comparison"] = "INSUFFICIENT_PREFIX"
            break
        if not eligible:
            domains = [r["segment_memory"].get("bitmap_domain") for r in reports]
            if (type(domains[0]) is int and domains[0] >= sum(sizes)
                    and all(n == domains[0] for n in domains)):
                domain = min(domain, domains[0])
            limit, source = _source_ceiling(sizes, actual_batches, reports)
            receipt.update(source_ceiling=limit, source_evidence=source)
        eligible.append((actual_batches, admission, committed, trial))

        # Recompute *all* comparisons on the same committed inputs if a
        # shorter replay arrived. A cold launch never owns production.
        observations = []
        winner, best, best_error, best_wall = baseline, None, None, None
        for _, plan, times, row in eligible:
            elapsed = _elapsed(times, depth)
            error = _uncertainty(times, depth)
            row.update(seconds=elapsed[-1], comparison="MATCHED_PREFIX", recording_error_seconds=error)
            observations.append((row["requested_batch"], work, elapsed, row["wall_seconds"]))
            if best is None:
                best, best_error, best_wall = elapsed, error, row["wall_seconds"]
            else:
                support = matched_rate_evidence(work, best, elapsed)
                row["rate_evidence"] = support
                if not support or not support["improves"] or best[-1] - elapsed[-1] <= error + best_error:
                    continue
                # Production replays the same prefix. Include measured
                # overhead as well as the next resident query. Only credit
                # the known remaining inputs, not an unproved address box.
                pending = (sum(reference[depth:]) if exact else work[-1])
                if complete and depth == len(sizes) - 1:
                    pending = 0
                recent = support["before"]["reset"] - support["after"]["reset"]
                pooled = (best[-1] - elapsed[-1]) / sum(work[:-1])
                query = readmission if winner is baseline else 0.
                net = best_wall - row["wall_seconds"] + min(recent, pooled) * pending - query
                row.update(switch_net_seconds=net, switch_known_inputs=pending)
                if net > error + best_error:
                    winner, best, best_error, best_wall = plan, elapsed, error, row["wall_seconds"]
        if len(eligible) > 1:
            selected = winner
            receipt.update(status="MEASURED_EQUAL_PREFIX_EXTERNAL_BATCH_PROFILE", measured=True,
                           selected_batch=selected["plan"]["batch"], common_depth=depth,
                           common_layer_sizes=reference[:depth + 1])
        if complete:
            break
        requested = _next_width(limit, receipt["attempted_batches"])
        if requested is None:
            break
        # Use the shared positive-time posterior. The uncertain intervention
        # here is source width; the rank owners must stay exactly matched.
        # Candidate timing is exchangeable only within this fixed execution.
        now = clock()
        budget = deadline - now - readmission
        if budget <= 0:
            break
        # Reserve a resident query even on a winning replay. Incorporate its
        # charge in the loss in addition to keeping it inside the hard lease.
        value = ownership_probe_value(observations, domain - 1, budget)
        if value is None:
            break
        value.update(model="BATCH_PREDICTIVE_V1", requested_batch=requested,
                     readmission_seconds=readmission)
        receipt["offers"].append(value)
        if not value["probe"]:
            if "posteriors" in value:
                value["reason"] = "NO_ROBUST_BATCH_VALUE"
            break
        net = min(row["net_seconds"]["growth"] for row in value["posteriors"].values()) - readmission
        value.update(net_after_readmission_seconds=net, probe=net > 0,
                     reason="POSITIVE_BATCH_VALUE" if net > 0 else "READMISSION_NOT_RECOVERED")
        if net <= 0:
            break
        if len(observations) > 1:
            contrast = value["observed_contrasts"] = _contrast_value(observations, value)
            if any(scenario["net_seconds"] <= 0 for scenario in contrast.values()):
                value.update(probe=False, reason="OBSERVED_BATCH_SPREAD_DOES_NOT_PAY")
                break
        cutoff = deadline - readmission
    receipt["scores_seconds"] = [trial["seconds"] for trial in receipt["pilots"]]
    return selected, receipt
