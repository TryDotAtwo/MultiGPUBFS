"""Selection and evidence for the native Dense bitmap ownership codecs."""

from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from itertools import accumulate
import json
from math import factorial, isfinite
from time import monotonic

from .memory_admission import (
    BITMAP_MULTISET_INTERVAL_ABI, BITMAP_OWNER_LAYOUT_ENV, bitmap_domain, bitmap_owner_interval_kind,
)
from .owner_layout_evidence import RELATIVE_ORDER, has_relative_order_certificate, owner_catalogue


_ABI = "bitmap_dense_rank_interval_v1"
_PLAN_FIELDS = ("world", "shards", "batch", "queue_capacity", "owner_lanes", "state_bytes",
                "compact_transport", "compact_packet_slots", "compact_receive_slots")


def owner_layout_env(env, option):
    selected = dict(env)
    page, order, suffix = BITMAP_OWNER_LAYOUT_ENV
    selected[page] = "0"
    selected.pop(order, None)
    selected.pop(suffix, None)
    if option == RELATIVE_ORDER:
        selected[order] = "1"
    elif option != "cyclic":
        selected[suffix] = str(0 if option == "lex-rank-interval" else option["suffix_length"])
    return selected


def _score(traffic, rates, nodes):
    generated = traffic["generated_by_rank"]
    accepted = traffic["owner_candidates_by_rank"]
    sent = [0] * len(nodes)
    received = sent.copy()
    node_tx, node_rx = dict.fromkeys(nodes, 0), dict.fromkeys(nodes, 0)
    remote = 0
    for source, target, count in traffic["remote_pairs"]:
        sent[source] += count
        received[target] += count
        remote += count
        if nodes[source] != nodes[target]:
            node_tx[nodes[source]] += count
            node_rx[nodes[target]] += count
    candidates = max(1, sum(generated))
    work = max(max(src, dst) / rate for src, dst, rate in zip(generated, accepted, rates)) / candidates
    link = max(max(tx, rx) for tx, rx in zip(sent, received)) / candidates
    nic = max(max(node_tx.values()), max(node_rx.values())) / candidates
    remote_fraction = remote / candidates
    # Link and NIC terms are candidate pressure. Measured bandwidth is not available at this boundary.
    return {
        "peak_rank_work_per_candidate": work,
        "peak_rank_exchange_per_candidate": link,
        "peak_node_exchange_per_candidate": nic,
        "remote_candidate_fraction": remote_fraction,
    }


def _fronts(rows, budgets=None):
    """Use Pareto fronts for trial order only. No conversion of bytes or edges to seconds."""
    def axes(row):
        support = row["generator_support_bound"]
        return (support["cross_node_candidates_upper_bound"], support["cross_rank_candidates_upper_bound"],
                *row["bitmap_bytes_by_rank"])

    def dominates(a, b):
        return a != b and all(x <= y for x, y in zip(a, b))

    pending = [(axes(row), row) for row in rows]
    front = 0
    while pending:
        survivors, contenders = [], []
        for point, row in pending:
            if any(dominates(other, point) for other, _ in pending):
                survivors.append((point, row))
            else:
                row["trial_front"] = front
                contenders.append((point, row))

        # A rank transfer costs r >= 0 and leaving the node adds n >= 0.
        # In units of r+n, the excess of a linear envelope over the best
        # envelope is convex in r/(r+n). Its maximum is at an endpoint.
        # Both axes count labelled edges. This bounds regret on envelopes
        # only, not actual traffic, elapsed time or posterior probability.
        best_node = min(p[0] for p, _ in contenders)
        best_rank = min(p[1] for p, _ in contenders)

        def trial_key(item):
            from fractions import Fraction
            point, row = item
            gaps = tuple(sorted((point[0] - best_node, point[1] - best_rank), reverse=True))
            row["worst_cut_envelope_gap"] = gaps[0]
            # Equal envelopes: protect the most constrained device first.
            pressure = tuple(sorted((Fraction(size, free) for size, free in zip(point[2:], budgets)),
                                    reverse=True)) if budgets else ()
            # Canonical serialization only breaks indistinguishable forecasts.
            return gaps, pressure, json.dumps(row["option"], sort_keys=True)

        for _, row in sorted(contenders, key=trial_key):
            yield row
        pending = survivors
        front += 1


def rank_layout_candidates(graph, inventory, nodes, *, deadline, cyclic_position_orbits, relative_order=False,
                           multiset_interval=False):
    """Return all compatible layouts and one first proposal for the paired API.

    Counts bound traffic before coalescing over the entire orbit envelope.
    They never veto a live comparison or count as a timing observation.
    """
    report = {"schema": 1, "status": "OWNER_LAYOUT_NO_PROPOSAL", "baseline": "cyclic", "measured": False}
    if len(inventory) == len(nodes) == 1:
        return None, dict(report, sampling_reason="SINGLE_RANK")
    if not 2 <= len(inventory) == len(nodes) <= 128:
        return None, dict(report, sampling_reason="NATIVE_WORLD_UNAVAILABLE")
    layouts, bounds = owner_catalogue(
        graph, nodes, deadline=deadline, cyclic_position_orbits=cyclic_position_orbits,
        relative_order=relative_order, multiset_interval=multiset_interval)
    if monotonic() >= deadline:
        return None, dict(report, sampling_reason="TIME_LIMIT")
    if not layouts:
        return None, dict(report, sampling_reason="OWNER_CODEC_UNAVAILABLE")
    budgets = [max(0, gpu["free_bytes"] - gpu.get("additional_reserve_bytes", 0)) for gpu in inventory]
    forecasts = []
    for layout in layouts:
        rows = layout.owner_rows()
        # Native dense storage has visited, current and next bitmaps, each
        # allocated in nonempty uint64 arrays even for a zero-row rank.
        planes = [3 * 8 * max(1, (n + 63) // 64) for n in rows]
        forecasts.append({
            "name": layout.name, "option": layout.option, "rank_domain": layout.domain,
            "root_logical_owner": layout.seed_owner,
            "owner_rows_by_rank": rows, "bitmap_bytes_by_rank": planes,
            "bitmap_planes_fit": all(used <= limit for used, limit in zip(planes, budgets)),
            "generator_support_bound": bounds[layout.name],
        })
    report.update(forecasts=forecasts, forecast_scope="ORBIT_ENVELOPE_LABELLED_CROSSINGS",
                  trial_order="PARETO_NODE_RANK_AND_PHYSICAL_PLANES", native_admission_required=True)
    eligible = list(_fronts((row for row in forecasts[1:] if row["bitmap_planes_fit"]), budgets))
    report["within_front_order"] = "MINIMAX_CUT_ENVELOPE_GAP_THEN_MEMORY_PRESSURE"
    if not eligible:
        return None, report
    winner = eligible[0]
    return deepcopy(winner["option"]), dict(report, status="OWNER_LAYOUT_PROPOSED", proposed=winner["option"],
                                            ranked_alternatives=[row["option"] for row in eligible])


def _admit_owner_alternative(first, receipt, baseline, query, deadline):
    """A failed plan says nothing about the next layout. Never run a GPU pilot here."""
    from .process_control import NativeGraphAdmissionError

    def options():
        yield first
        for option in receipt.get("ranked_alternatives", ()):
            if option != first:
                yield option

    for index, option in enumerate(options()):
        if monotonic() >= deadline:
            break
        try:
            plan = query(index, option)
        except NativeGraphAdmissionError as error:
            reason = error.native_code
        else:
            if plan is not None and matching_owner_geometry(baseline, plan):
                receipt["proposed"] = option
                return option, plan
            reason = "GEOMETRY_MISMATCH" if plan is not None else "NO_PLAN"
        receipt.setdefault("owner_admission_rejections", []).append(dict(option=option, reason=reason))
    return None, None


def matching_owner_geometry(baseline_plan, candidate_plan):
    """Reject a timing comparison if native admission changed another axis."""
    def normalized(admission):
        plans = admission.get("rank_plans") or [admission["plan"]]
        return [tuple(rank.get(field) for field in _PLAN_FIELDS) for rank in plans]

    return normalized(baseline_plan) == normalized(candidate_plan)


def _owner_prefix(rows):
    """Barrier time by committed depth. Expansion i consumes F_i."""
    if not rows:
        return None
    sizes = rows[0].get("layer_sizes")
    if (not sizes or len(sizes) < 3 or any(type(n) is not int or n <= 0 for n in sizes)
            or any(row.get("reason") not in ("PROFILE_LAYER_LIMIT", "FRONTIER_EXHAUSTED",
                                              "LAYER_CAPACITY_LIMIT") for row in rows)):
        return None
    curves = []
    for row in rows:
        if row.get("layer_sizes") != sizes:
            raise RuntimeError("OWNER_LAYOUT_PILOT_PREFIX_MISMATCH")
        committed = row.get("layer_committed_seconds")
        if committed is None:
            times = row.get("layer_seconds", ())
            if (len(times) < len(sizes) - 1
                    or any(type(t) not in (int, float) or not isfinite(t) or t < 0 for t in times)):
                return None
            committed = list(accumulate(times[:len(sizes) - 1], initial=0.0))
        if (len(committed) != len(sizes)
                or any(type(t) not in (int, float) or not isfinite(t) or t < 0 for t in committed)
                or any(a > b for a, b in zip(committed, committed[1:]))):
            return None
        curves.append([t - committed[0] for t in committed])
    return sizes, [max(times) for times in zip(*curves)]


def select_measured_owner(baseline_reports, candidate_reports, option, receipt):
    """Compare time to commit exactly the same finished layers on all ranks."""
    from .pilot_value import matched_rate_evidence

    report = dict(receipt, status="OWNER_LAYOUT_PILOT_INCONCLUSIVE")
    before, after = _owner_prefix(baseline_reports), _owner_prefix(candidate_reports)
    if not before or not after or len(baseline_reports) != len(candidate_reports):
        return "cyclic", report
    sizes, base = before
    other, trial = after
    if any(a != b for a, b in zip(sizes, other)):
        raise RuntimeError("OWNER_LAYOUT_PILOT_PREFIX_MISMATCH")
    if (sizes != other or {r["reason"] for r in baseline_reports + candidate_reports}
            not in ({"PROFILE_LAYER_LIMIT"}, {"LAYER_CAPACITY_LIMIT"}, {"FRONTIER_EXHAUSTED"})):
        return "cyclic", report
    rates = matched_rate_evidence(sizes, base, trial)
    if rates is None:
        return "cyclic", report
    report.update(measured=True, pilot_first_depth=1, pilot_last_depth=len(sizes) - 1,
                  pilot_states=sum(sizes[1:]), pilot_expanded_inputs=sum(sizes[:-1]),
                  baseline_seconds=base[-1], candidate_seconds=trial[-1], rate_evidence=rates)
    # A shorter prefix must also pay for its own startup. If components
    # disagree, preserve the incumbent without caching a forecast as fact.
    totals = [base[-1], trial[-1]]
    attempts = report.get("pilot_attempts") or ()
    if len(attempts) == 2:
        wall = [row.get("wall_seconds") for row in attempts]
        if all(type(t) in (int, float) and isfinite(t) and t >= v for v, t in zip(totals, wall)):
            report["pilot_wall_seconds"] = totals = wall
    prefix_win = rates["improves"] and trial[-1] < base[-1] and totals[1] < totals[0]
    baseline_win = (all(rates["before"][k] < rates["after"][k] for k in ("pooled", "reset"))
                    and base[-1] < trial[-1] and totals[0] < totals[1])
    price = receipt.get("owner_replay_value") or {}
    comparisons = price.get("replay_comparisons")
    if (comparisons and price.get("probe") and "pilot_wall_seconds" in report
            and price["expanded"] == sum(sizes[:-1])
            and baseline_reports[0]["reason"] == "PROFILE_LAYER_LIMIT"):
        # Freeze the decision-time horizons and incumbent. When both observed
        # paces coincide and overhead is as predicted, this is exactly the
        # switch cutoff integrated in ownership_probe_value. Otherwise charge
        # the measured wall and apply each pace to its own continuation.
        split = price["split"]
        if not 0 < trial[split] < trial[-1]:
            return "cyclic", report
        pace = dict(pooled=trial[-1] / price["expanded"],
                    reset=(trial[-1] - trial[split]) / sum(sizes[split:-1]))
        margins = [row["incumbent_seconds"] - (totals[1] + pace[row["model"]] * row["remaining"])
                   for row in comparisons]
        report["replay_margins_seconds"] = margins
        if min(margins) > 0:
            if not prefix_win:
                return option, dict(report, status="OWNER_LAYOUT_REPLAY_FORECAST")
        elif max(margins) >= 0 or not baseline_win:
            return "cyclic", report
    if prefix_win:
        return option, dict(report, status="OWNER_LAYOUT_MEASURED_PREFIX_WINNER")
    if baseline_win:
        return "cyclic", dict(report, status="OWNER_LAYOUT_BASELINE_FASTER")
    return "cyclic", report


def finalize_owner_layout(graph, option, receipt, world):
    name = f"suffix-{option['suffix_length']}" if isinstance(option, dict) else option
    evidence = next((row for row in receipt.get("forecasts", ()) if row["name"] == name), {})
    domain = evidence.get("rank_domain")
    physical_owners = intervals = None
    if domain is not None:
        root_owner = evidence["root_logical_owner"]
        physical_owners = list(range(world))
        physical_owners[root_owner], physical_owners[0] = 0, root_owner
        if option != "cyclic" and option != RELATIVE_ORDER:
            rows, tail = divmod(domain, world)
            intervals = [index * rows + min(index, tail) for index in range(world + 1)]
    abi = (BITMAP_MULTISET_INTERVAL_ABI
           if option != "cyclic" and bitmap_owner_interval_kind(graph) == "multiset" else _ABI)
    plan = {
        "schema": 1, "graph_digest": graph.digest(), "abi": abi, "world": world, "layout": option,
        "rank_domain": domain, "owner_rows_by_rank": evidence.get("owner_rows_by_rank"),
        "logical_to_physical_owner": physical_owners, "rank_interval_offsets": intervals,
    }
    if option == RELATIVE_ORDER:
        plan["relative_order_labels"] = [graph.state_elements - 1, graph.state_elements - 2]
    digest = sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return dict(receipt, chosen=option, plan=plan, plan_sha256=digest)


def certified_relative_owner_plan(graph, world):
    if world != 2 or not has_relative_order_certificate(graph):
        return None
    degree = graph.state_elements
    domain = factorial(degree)
    evidence = {
        "name": RELATIVE_ORDER,
        "rank_domain": domain,
        "owner_rows_by_rank": [domain // 2] * world,
        "root_logical_owner": int(graph.start.index(degree - 1) < graph.start.index(degree - 2)),
    }
    return finalize_owner_layout(graph, RELATIVE_ORDER, {
        "schema": 1, "status": "OWNER_LAYOUT_EXECUTION_ARM", "forecasts": [evidence],
    }, world)


def relative_owner_rank_routes_compatible(env, *, allow_direct_adjacent=False):
    adjacent = env.get("MGBFS_DENSE_ADJACENT_RANK", "auto")
    return ((adjacent in ("auto", "0") or adjacent == "1" and allow_direct_adjacent
             and env.get("MGBFS_SEGMENT_DENSE_OWNER_ADAPT") != "1")
            and env.get("MGBFS_DENSE_PRODUCT_RANK", "auto") in ("auto", "0"))


def owner_cache_path(graph, admission, runtime, topology, env, *, relative_order=False):
    from .artifact_paths import artifact_path

    if not topology or not runtime:
        return None
    context = {
        "schema": 3, "graph": graph.digest(), "runtime": runtime, "topology": topology,
        "settings": {key: value for key, value in env.items() if key.startswith((
            "MGBFS_SEGMENT_", "MGBFS_BITMAP_", "MGBFS_DENSE_ADJACENT_RANK", "MGBFS_DENSE_PRODUCT_RANK", "NCCL_", "CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES"))
            and key not in ("MGBFS_SEGMENT_PACKET_CONTROL_ADDR", "MGBFS_SEGMENT_PACKET_BIND_ADDR")},
        "ranks": [
            [item.get("device"), item.get("compute_major"), item.get("compute_minor"),
             item.get("sm_count"), item["free_bytes"], item.get("additional_reserve_bytes", 0)]
            for item in admission["inventory"]
        ],
        "geometry": [{name: rank.get(name) for name in _PLAN_FIELDS}
                     for rank in admission.get("rank_plans") or [admission["plan"]]],
    }
    if relative_order:
        context["relative_order_candidate"] = True
    key = sha256(json.dumps(context, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return artifact_path("owner-layout-profiles", env=env) / (key + ".json")


def read_owner_profile(path, *, graph=None, world=None, relative_order=False, multiset_interval=False):
    from .profile_cache import read_mapping

    if path is None:
        return None
    saved, _ = read_mapping(path)
    if saved is None or saved.get("schema") != 1 or saved.get("status") not in (
            "OWNER_LAYOUT_MEASURED_PREFIX_WINNER", "OWNER_LAYOUT_BASELINE_FASTER") or saved.get("measured") is not True:
        return None
    option = saved.get("chosen")
    if not (option in ("cyclic", "lex-rank-interval") or option == RELATIVE_ORDER and relative_order
            or isinstance(option, dict) and option.keys() == {"suffix_length"}
            and type(option["suffix_length"]) is int and 1 <= option["suffix_length"] <= (graph.state_elements if graph is not None else 16)):
        return None
    if graph is not None:
        name = f"suffix-{option['suffix_length']}" if isinstance(option, dict) else option
        forecasts = saved.get("forecasts")
        if not isinstance(forecasts, list) or any(not isinstance(row, dict) or "name" not in row for row in forecasts):
            return None
        evidence = next((row for row in forecasts if row["name"] == name), {})
        domain, root = evidence.get("rank_domain"), evidence.get("root_logical_owner")
        rows = evidence.get("owner_rows_by_rank")
        if (type(world) is not int or type(domain) is not int or domain < 1
                or type(root) is not int or not 0 <= root < world
                or not isinstance(rows, list) or len(rows) != world
                or any(type(value) is not int or value < 0 for value in rows) or sum(rows) != domain):
            return None
        if option == RELATIVE_ORDER:
            degree = graph.state_elements
            if (world != 2 or not has_relative_order_certificate(graph) or domain != factorial(degree)
                    or rows != [domain // 2] * 2
                    or root != int(graph.start.index(degree - 1) < graph.start.index(degree - 2))):
                return None
        elif option != "cyclic" and bitmap_owner_interval_kind(graph) == "multiset":
            if not multiset_interval or domain != bitmap_domain(graph):
                return None
        expected = finalize_owner_layout(graph, option, saved, world)
        if saved.get("plan") != expected["plan"] or saved.get("plan_sha256") != expected["plan_sha256"]:
            return None
    return option, dict(saved, status="OWNER_LAYOUT_REUSED_MEASURED_PREFIX")


def write_owner_profile(path, receipt):
    from .profile_cache import write_mapping

    if path is not None and receipt["status"] in (
            "OWNER_LAYOUT_MEASURED_PREFIX_WINNER", "OWNER_LAYOUT_BASELINE_FASTER"):
        write_mapping(path, receipt, prefix="owner-layout-")


def _admit_local_query(command, env, deadline):
    from .process_control import check_graph_admission, profile_budget, query

    with profile_budget(deadline):
        response = query(command, env=env, capture_output=True, text=True, resident=False)
        check_graph_admission(response)
    return json.loads(response.stdout)


def relative_owner_receipt_matches(memory, rank, plan=None, *, direct_adjacent=False):
    if (not isinstance(memory, dict) or memory.get("bitmap_owner_layout") != RELATIVE_ORDER
            or memory.get("bitmap_owner_page") != 0 or memory.get("bitmap_owner_suffix") is not None):
        return False
    if direct_adjacent:
        packet = memory.get("packet_transport")
        if plan is None or not isinstance(packet, dict):
            return False
        id_bytes = 4 if plan["owner_rows_by_rank"][rank] <= (1 << 32) else 8
        if packet.get("adjacent_rank_action") is not True or packet.get("destination_local_rank_bytes") != id_bytes:
            return False
    return plan is None or (
        memory.get("resident_codec") == "dense-ranked-v1"
        and memory.get("bitmap_domain") == plan["rank_domain"]
        and memory.get("bitmap_owner_rows") == plan["owner_rows_by_rank"][rank]
        and memory.get("bitmap_logical_owner") == plan["logical_to_physical_owner"].index(rank)
    )


def check_relative_owner_receipts(ranks, plan=None, *, direct_adjacent=False):
    if not isinstance(ranks, list) or len(ranks) != 2 or any(
        not relative_owner_receipt_matches(memory, rank, plan, direct_adjacent=direct_adjacent)
        for rank, memory in enumerate(ranks)
    ):
        raise RuntimeError("BITMAP_OWNER_RELATIVE_ORDER_RECEIPT_MISMATCH")


def check_multiset_interval_receipts(graph, ranks, suffix):
    layout = "lex-rank-interval" if suffix == 0 else "suffix-interval"
    domain = bitmap_domain(graph)
    if not isinstance(ranks, list) or len(ranks) < 2 or any(
        not isinstance(rank, dict) or rank.get("resident_codec") != "dense-ranked-v1"
        or rank.get("bitmap_owner_layout") != layout or rank.get("bitmap_owner_suffix") != suffix
        or rank.get("bitmap_domain") != domain for rank in ranks
    ):
        raise RuntimeError("BITMAP_OWNER_MULTISET_INTERVAL_RECEIPT_MISMATCH")


def owner_observation_depth(graph, receipt):
    """Cold comparison under depth and branching uncertainty.

    Minimize worst multiplicative exposure over early and late stops.
    For positive layers F(i+1) <= b F(i), W(d)/W(a) is at most the
    ratio of the two geometric sums (the largest possible growth).
    It is also at most U/a when U bounds all states. Price layer
    barriers separately. No coefficient in seconds is known yet.
    """
    from fractions import Fraction
    from .execution_selection import _PAIRED_OBSERVATIONS, _certified_cold_depth
    from .transport_evidence import _PILOT_DEPTH

    caps = [(row.get("generator_support_bound") or {}).get("reachable_states_upper_bound")
            for row in receipt.get("forecasts", ())]
    upper = min((v for v in caps if type(v) is int and v > 0), default=None)
    if upper is None:
        return min(_PAIRED_OBSERVATIONS, _PILOT_DEPTH)
    hi = min(upper, _PILOT_DEPTH)
    if has_relative_order_certificate(graph):
        layers = [1]
        for width in range(2, graph.state_elements + 1):
            prefix = [0, *accumulate(layers)]
            layers = [prefix[min(len(layers), i + 1)] - prefix[max(0, i + 1 - width)]
                      for i in range(len(layers) + width - 1)]
        return _certified_cold_depth(layers, hi)

    lo = min(hi, _PAIRED_OBSERVATIONS)
    # Only distinct nonidentity actions can enlarge the frontier.
    branch = len(set(map(tuple, graph.action["generators"])) - {tuple(range(graph.state_elements))})
    if not branch:
        return 1
    cone = [0]
    for _ in range(hi):
        cone.append(1 + branch * cone[-1])

    def ratio(a, b):
        return max(Fraction(b, a), min(Fraction(upper, a), Fraction(cone[b], cone[a])))

    return min(range(lo, hi + 1), key=lambda d: max(ratio(lo, d), ratio(d, hi)))


def owner_response_deadline(deadline, env, *, started=None, max_seconds=None):
    """Only caller bounds and the request/response contract can end the pair."""
    from .process_control import startup_timeout

    if max_seconds and started is not None:
        end = started + max_seconds
        deadline = end if deadline is None else min(end, deadline)
    if deadline is not None:
        return deadline
    # One cold plan and one execution response per side of a matched pair.
    return monotonic() + len(("cold_plan", "execution")) * len(("control", "alternative")) * startup_timeout(env)


def _continue_owner_trials(receipt, selected, reports, remaining, prepare_seconds, run):
    """Reuse the matched control. Only a completed comparable trial can displace it."""
    from .pilot_value import ownership_probe_value

    attempts = list(receipt["pilot_attempts"])
    limits = [(row.get("generator_support_bound") or {}).get("reachable_states_upper_bound")
              for row in receipt.get("forecasts", ())]
    domain = min((n for n in limits if type(n) is int and n > 0), default=None)
    if not receipt.get("measured") or not domain or len(attempts) != 2:
        return selected, receipt
    rejected = [r["option"] for r in receipt.get("owner_admission_rejections", ())]
    incumbent = int(selected != "cyclic")
    observations = []
    rows = list(reports)
    decisions = []
    for option in receipt.get("ranked_alternatives", ()):
        if option in rejected or any(a["layout"] == option for a in attempts):
            continue
        while len(observations) < len(rows):
            i = len(observations)
            prefix = _owner_prefix(rows[i])
            if not prefix or any(r.get("reason") != "PROFILE_LAYER_LIMIT" for r in rows[i]):
                return selected, receipt
            observations.append((i, *prefix, attempts[i]["wall_seconds"]))
        budget = remaining() - prepare_seconds
        price = ownership_probe_value(observations, domain, budget, eligible={incumbent})
        decision = dict(option=option, preparation_seconds=prepare_seconds, value=price)
        decisions.append(decision)
        receipt.update(owner_continuation=decisions, all_owner_attempts=attempts)
        if not price or not price["probe"]:
            break
        # Admission is a trial-only expense, not a recurring production charge.
        net = min(m["decision_seconds"] for m in price["posteriors"].values())
        if net <= prepare_seconds:
            decision["stop"] = "ADMISSION_COST"
            break
        result = run(option, net)
        if result is None:
            decision["stop"] = "UNAVAILABLE"
            break
        trial, attempt, preparation = result
        prepare_seconds = max(prepare_seconds, preparation)
        attempts.append(attempt)
        rows.append(trial)
        pair = dict(receipt, pilot_attempts=[attempts[0], attempt], proposed=option, measured=False,
                    owner_replay_value=price)
        winner, compared = select_measured_owner(rows[0], trial, option, pair)
        if not compared["measured"]:
            decision["stop"] = "UNMATCHED"
            break
        if "replay_margins_seconds" not in compared:
            decision["stop"] = "MISSING_REPLAY_MEASUREMENT"
            break
        decision["replay_margins_seconds"] = compared["replay_margins_seconds"]
        if winner != "cyclic":
            selected, receipt, incumbent = option, compared, len(rows) - 1
        decision["retained"] = selected
    return selected, receipt


def owner_replay_value(reports, receipt, budget):
    """Value of the challenger after charging the complete observed control."""
    from .pilot_value import ownership_probe_value

    prefix = _owner_prefix(reports)
    attempts = receipt.get("pilot_attempts", ())
    upper = [(row.get("generator_support_bound") or {}).get("reachable_states_upper_bound")
             for row in receipt.get("forecasts", ())]
    domain = min((v for v in upper if type(v) is int and v > 0), default=None)
    if not prefix or not attempts or domain is None:
        return None
    sizes, stamps = prefix
    if any(row.get("reason") == "FRONTIER_EXHAUSTED" for row in reports) or sum(sizes) >= domain:
        return dict(probe=False, reason="DOMAIN_ALREADY_COVERED")
    return ownership_probe_value([("cyclic", sizes, stamps, attempts[0]["wall_seconds"])], domain, budget)


@dataclass(frozen=True)
class _ResidentOwnerPilot:
    admission: dict | None
    selection: tuple
    cancel_at: float
    cleanup_deadline: float
    communicator_warm: bool | None = None
    save_all_states: bool = False
    enumerated_archive_depth: int | None = None
    direct_archive: bool = False
    archive_preflight: dict | None = None
    exact_counts: bool = False
    cold_archive_probe_depth: int | None = None


def select_local_owner(graph, native, env, baseline, command, directory, preset, deadline, *, relative_order=False):
    from pathlib import Path

    from .distributed_launch import _cold_profile_inventory, _match_resident_reserve
    from .generic_session import owner_pilot_selection, read_owner_pilot_inventory
    from .launch import run_graph
    from .native_distribution import runtime_identity
    from .process_control import NativeGraphAdmissionError, ProfileBudgetExpired, profile_budget
    from .profile_selection import local_profile_hardware

    devices = baseline["devices"]
    world = len(devices)
    relative_order = (relative_order and world == 2 and has_relative_order_certificate(graph)
                      and relative_owner_rank_routes_compatible(env))
    multiset_interval = env.get("_MGBFS_BITMAP_MULTISET_INTERVAL_CAPABLE") == "1"

    def result(option, evidence, admission):
        return owner_layout_env(env, option), finalize_owner_layout(graph, option, evidence, world), admission

    def admit_with_inventory(inventory, name, plan_env, cutoff):
        path = Path(directory) / f"owner-{name}-inventory.json"
        path.write_text(json.dumps(inventory), encoding="utf-8")
        plan_command = [command[0], "graph-plan", command[2], str(path), *command[4:]]
        # This CPU-only planner has no parked communicator of its own. Use
        # the exact reserve reported by the ranks that the inventory describes.
        return _admit_local_query(plan_command, _match_resident_reserve(plan_env, inventory), cutoff)

    selection = None
    cache = None
    try:
        with profile_budget(deadline):
            selection = owner_pilot_selection(native, devices, env, baseline["inventory"])
            hardware = local_profile_hardware(devices, env)
            if hardware is not None:
                runtime = runtime_identity(native, env)
                cache = owner_cache_path(graph, baseline, runtime, hardware, env, relative_order=relative_order)
            profile = read_owner_profile(cache, graph=graph, world=world, relative_order=relative_order,
                                         multiset_interval=multiset_interval)
        if profile is not None:
            option, saved = profile
            if option == "cyclic":
                return result(option, saved, baseline)
            selected_env = owner_layout_env(env, option)
            if selection is not None:
                fresh = admit_with_inventory(baseline["inventory"], "live", selected_env, deadline)
            else:
                fresh = _admit_local_query(command, selected_env, deadline)
            if matching_owner_geometry(baseline, fresh):
                return result(option, saved, fresh)
    except (NativeGraphAdmissionError, ProfileBudgetExpired):
        pass

    chosen, receipt = rank_layout_candidates(
        graph, baseline["inventory"], ("local",) * world, deadline=deadline,
        cyclic_position_orbits=env.get("_MGBFS_BITMAP_POSITION_ORBITS_CAPABLE") == "1", relative_order=relative_order,
        multiset_interval=multiset_interval)
    if chosen is None:
        return result("cyclic", receipt, baseline)
    pilot_depth = owner_observation_depth(graph, receipt)
    receipt["pilot_target_depth"] = pilot_depth
    if selection is not None:
        pilot_inventory = baseline["inventory"]
        pilot_env = env
    else:
        pilot_inventory = _cold_profile_inventory(baseline["inventory"])
        if pilot_inventory is None and all("physical_free_bytes" not in row and "cached_reusable_bytes" not in row
                                          for row in baseline["inventory"]):
            reserve = baseline.get("additional_reserve_bytes")
            if type(reserve) is int and reserve >= 0:
                # Standalone graph-info measured an unowned CUDA context.
                pilot_inventory = [dict(row, additional_reserve_bytes=reserve) for row in baseline["inventory"]]
        if pilot_inventory is None:
            return result("cyclic", dict(receipt, status="OWNER_LAYOUT_COLD_INVENTORY_UNAVAILABLE"), baseline)
        pilot_env = _match_resident_reserve(env, pilot_inventory)
    mode = "resident" if selection is not None else "isolated"
    receipt["pilot_attempts"] = []
    cutoff = deadline
    stage = "candidate-admission"
    try:
        planning = monotonic()
        chosen, alternative = _admit_owner_alternative(
            chosen, receipt, baseline, lambda _, option: admit_with_inventory(
                pilot_inventory, mode, owner_layout_env(pilot_env, option), cutoff), cutoff)
        if alternative is None:
            return result("cyclic", dict(receipt, status="OWNER_LAYOUT_GEOMETRY_MISMATCH"), baseline)
        setup = monotonic() - planning
        reports, actual_geometry = [], None

        def measure(index, layout, admission, now, phase_end):
            nonlocal actual_geometry
            attempt = {"layout": layout, "mode": mode, "allocated_seconds": phase_end - now}
            if index < 2:
                receipt["pilot_attempts"].append(attempt)
            phase_env = owner_layout_env(pilot_env, layout)
            pilot_launch = {"_profile_isolated": True}
            if selection is None:
                phase_env["_MGBFS_PROFILE_INVENTORY"] = json.dumps(pilot_inventory)
            else:
                pilot_launch = {"_resident_owner_pilot": _ResidentOwnerPilot(
                    admission, selection, cancel_at=phase_end, cleanup_deadline=deadline)}
            with profile_budget(phase_end):
                report = run_graph(
                    graph, Path(directory) / f"owner-pilot-{index}", devices=devices, executable=native,
                    backend="generic", memory_backend="permutation_bitmap", memory_preset=preset,
                    bitmap_owner_layout=None if layout == RELATIVE_ORDER else layout,
                    segment_strategy="atomic", autotune=False, max_seconds=None,
                    shards=baseline["plan"]["shards"], _batch=baseline["plan"]["batch"],
                    _profile_layers=pilot_depth, _native_env=phase_env,
                    _profile_deadline=phase_end, **pilot_launch)
            if layout == RELATIVE_ORDER:
                check_relative_owner_receipts(report.get("segment_memory_by_rank"))
            attempt.update(last_depth=len(report["layer_sizes"]) - 1, wall_seconds=monotonic() - now,
                           reason=report["reason"], setup_seconds=report.get("setup_seconds"))
            if (chosen if index == 0 else layout) == RELATIVE_ORDER and not (
                attempt["last_depth"] == pilot_depth and attempt["reason"] in ("PROFILE_LAYER_LIMIT", "FRONTIER_EXHAUSTED")
            ):
                return "OWNER_LAYOUT_PILOT_INCONCLUSIVE", None, attempt
            if selection is not None:
                pids = [worker.process.pid for worker in selection[2]]
                hits = report.get("pilot_communicator_reused_by_rank")
                attempt.update(worker_pids=report.get("rank_worker_pids"), communicator_reused_by_rank=hits)
                if report.get("rank_worker_pids") != pids or hits != [True] * world:
                    return "OWNER_LAYOUT_RESIDENT_PILOT_NOT_REUSED", None, attempt
            if not matching_owner_geometry(baseline, report):
                return "OWNER_LAYOUT_PILOT_GEOMETRY_MISMATCH", None, attempt
            fields = ("admitted_batch", "actual_queue_capacity", "owner_lanes", "capacity_limit_per_rank",
                      "capacity_limit_scope", "capacity_limit_is_hard")
            geometry = [{field: rank.get(field) for field in fields}
                        for rank in report.get("segment_memory_by_rank", ())]
            if (len(geometry) != world
                    or any(type(row[field]) is not int or row[field] < 1
                           for row in geometry for field in fields[:3])
                    or actual_geometry is not None and geometry != actual_geometry):
                return "OWNER_LAYOUT_PILOT_GEOMETRY_MISMATCH", None, attempt
            actual_geometry = geometry
            return None, report, attempt

        for index, (layout, admission) in enumerate((("cyclic", baseline), (chosen, alternative))):
            stage = f"pilot-{index}"
            now = monotonic()
            # No measured price before the matched pair. Both arms get the
            # same opportunity. The second inherits time the first returned.
            phase_end = now + (cutoff - now) / (2 - index)
            if phase_end <= now:
                return result("cyclic", dict(receipt, status="OWNER_LAYOUT_PILOT_INCONCLUSIVE"), baseline)
            if index:
                price = owner_replay_value([reports[0]], receipt, phase_end - now)
                if price:
                    receipt["owner_replay_value"] = price
                    if not price["probe"]:
                        return result("cyclic", dict(receipt, status="OWNER_LAYOUT_REPLAY_DEFERRED"), baseline)
            failure, report, _ = measure(index, layout, admission, now, phase_end)
            if failure:
                return result("cyclic", dict(receipt, status=failure), baseline)
            reports.append(report)
        receipt["pilot_admitted_batches_by_rank"] = [row["admitted_batch"] for row in actual_geometry]
        receipt["pilot_actual_geometry_by_rank"] = actual_geometry
        option, receipt = select_measured_owner([reports[0]], [reports[1]], chosen, receipt)

        def run_extra(layout, net):
            began = monotonic()
            try:
                plan = admit_with_inventory(pilot_inventory, mode, owner_layout_env(pilot_env, layout), cutoff)
                now = monotonic()
                if now >= cutoff or now - began >= net or not matching_owner_geometry(baseline, plan):
                    return None
                index = len(receipt["all_owner_attempts"])
                failure, row, attempt = measure(index, layout, plan, now, cutoff)
            except (NativeGraphAdmissionError, ProfileBudgetExpired):
                return None
            except RuntimeError as error:
                if str(error) != "AUTOTUNE_PILOT_WALL_DEADLINE":
                    raise
                return None
            if failure or row["reason"] != "PROFILE_LAYER_LIMIT":
                return None
            return [row], attempt, now - began

        option, receipt = _continue_owner_trials(
            receipt, option, [[row] for row in reports], lambda: cutoff - monotonic(), setup, run_extra)
        alternative_env = owner_layout_env(env, option)
    except (NativeGraphAdmissionError, ProfileBudgetExpired) as error:
        code = error.native_code if isinstance(error, NativeGraphAdmissionError) else "AUTOTUNE_STARTUP_DEADLINE"
        receipt = dict(receipt, status="OWNER_LAYOUT_ADMISSION_OR_DEADLINE",
                       pilot_failure={"stage": stage, "code": code})
    except RuntimeError as error:
        if str(error) != "AUTOTUNE_PILOT_WALL_DEADLINE":
            raise
        receipt = dict(receipt, status="OWNER_LAYOUT_PILOT_INCONCLUSIVE")
    else:
        # After the comparison a rejected winner must stop the request.
        # Keep live admission outside the optional candidate-probe handlers.
        if option != "cyclic":
            if selection is not None:
                fresh_inventory = read_owner_pilot_inventory(selection, alternative_env, deadline)
                if len(fresh_inventory) != world or any(row.get("nccl_warmed") is not True for row in fresh_inventory):
                    raise RuntimeError("OWNER_LAYOUT_RESIDENT_PILOT_NOT_REUSED")
                alternative = admit_with_inventory(fresh_inventory, "refreshed", alternative_env, deadline)
            else:
                alternative = _admit_local_query(command, alternative_env, deadline)
            if not matching_owner_geometry(baseline, alternative):
                raise RuntimeError("OWNER_LAYOUT_RESIDENT_GEOMETRY_CHANGED")
            selected = result(option, receipt, alternative)
            with profile_budget(deadline):
                write_owner_profile(cache, selected[1])
            return selected
    selected = result("cyclic", receipt, baseline)
    with profile_budget(deadline):
        write_owner_profile(cache, selected[1])
    return selected
