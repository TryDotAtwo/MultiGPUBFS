"""Selection and evidence for the native Dense bitmap ownership codecs."""

from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from itertools import accumulate
import json
from math import factorial, isfinite
from statistics import median
from time import monotonic

from .memory_admission import (
    BITMAP_MULTISET_INTERVAL_ABI, BITMAP_OWNER_LAYOUT_ENV, bitmap_domain, bitmap_owner_interval_kind,
)
from .owner_layout_evidence import RELATIVE_ORDER, collect_owner_layout_evidence, has_relative_order_certificate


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
        "candidate_cost": work + 0.75 * link + 2.0 * nic + 0.5 * remote_fraction / len(nodes),
        "peak_rank_work_per_candidate": work,
        "peak_rank_exchange_per_candidate": link,
        "peak_node_exchange_per_candidate": nic,
        "remote_candidate_fraction": remote_fraction,
    }


def _exact_domain_cost(support, generators, rates, nodes):
    if not support or not support.get("crossing_count_exact"):
        return None
    rows_per_rank = support["reachable_states_upper_bound"] * generators // 2
    per_direction = support["cross_rank_candidates_upper_bound"] // 2
    return _score({"generated_by_rank": [rows_per_rank] * 2,
                   "owner_candidates_by_rank": [rows_per_rank] * 2,
                   "remote_pairs": [(0, 1, per_direction), (1, 0, per_direction)]}, rates, nodes)["candidate_cost"]


def rank_layout_candidates(graph, inventory, nodes, *, deadline, cyclic_position_orbits, relative_order=False,
                           multiset_interval=False):
    """Propose at most one alternate for an independent common-depth GPU pilot."""
    report = {"schema": 1, "status": "OWNER_LAYOUT_NO_PROPOSAL", "baseline": "cyclic", "measured": False}
    if len(inventory) == len(nodes) == 1:
        return None, dict(report, sampling_reason="SINGLE_RANK")
    if not 2 <= len(inventory) == len(nodes) <= 128 or monotonic() >= deadline:
        return None, report
    evidence = collect_owner_layout_evidence(
        graph, len(inventory), deadline=min(deadline, monotonic() + 0.30),
        max_candidates=8_192, cyclic_position_orbits=cyclic_position_orbits, relative_order=relative_order,
        multiset_interval=multiset_interval, nodes=nodes)
    if monotonic() >= deadline:
        return None, dict(report, sampling_reason="TIME_LIMIT")
    if evidence["status"] != "COLLECTED":
        return None, dict(report, sampling_status=evidence["status"], sampling_reason=evidence.get("reason"))
    rates = [max(1, rank.get("sm_count", 1)) for rank in inventory]
    reference_speed = max(rates)
    rates = [speed / reference_speed for speed in rates]
    prefix = evidence["prefix"]
    selected_layers = prefix["layers"] if prefix["complete"] else sorted(
        prefix["layers"], key=lambda layer: layer["candidates"], reverse=True)[:3]
    holdout_count = evidence["holdout"]["candidates"]
    strata = evidence["holdout"]["by_walk_length"]
    heavy_layers = evidence.get("exact_layer_samples", ())
    heavy_veto_layers = [index for index, row in enumerate(heavy_layers)
                         if row["sampled_sources"] >= min(row["layer_size"], 4 * len(nodes))]
    stratum_minimum = min(12, max(4, len(nodes) // 4))
    comparable = [index for index, row in enumerate(strata) if row["distinct_sources"] >= stratum_minimum]
    complete = prefix["complete"]
    report.update(
        sampled_prefix_layers=prefix["layer_sizes"], holdout_candidates=holdout_count,
        prefix_exhausted=complete, sample_stop=[prefix["stop_reason"], evidence["holdout"]["stop_reason"]],
        holdout_walk_lengths=[{key: row[key] for key in ("steps", "candidates", "distinct_sources")}
                              for row in strata],
        comparable_holdout_strata=comparable,
        rank_domain_samples=evidence["rank_domain_samples"],
        exact_layer_samples=[{key: layer[key] for key in ("depth", "layer_size", "sampled_sources")}
                             for layer in heavy_layers],
        comparable_heavy_layer_strata=heavy_veto_layers,
        forecast_scope=("committed CPU prefix, distinct walk sources by length, and uniform parent samples "
                        "at certified heavy depths when available; traffic estimates use candidate counts"),
    )
    if not selected_layers or not complete and (
            holdout_count < max(32, graph.generator_count * 3)
            or evidence["holdout"]["distinct_sources"] < 4):
        return None, report
    forecasts = []
    budgets = [max(0, gpu["free_bytes"] - gpu.get("additional_reserve_bytes", 0)) for gpu in inventory]
    prefix_candidates = sum(layer["candidates"] for layer in selected_layers)
    for name, row in evidence["layouts"].items():
        if monotonic() >= deadline:
            return None, dict(report, sampling_reason="TIME_LIMIT")
        dense_bytes = [24 * max(1, (rows + 63) // 64) for rows in row["owner_rows_by_rank"]]
        prefix_cost = sum(layer["candidates"] * _score(layer["layouts"][name], rates, nodes)["candidate_cost"]
                          for layer in selected_layers) / prefix_candidates
        holdout = _score(row["holdout"], rates, nodes)
        by_stratum = [_score(stratum["layouts"][name], rates, nodes) for stratum in strata]
        heavy_costs = [_score(layer["layouts"][name], rates, nodes)["candidate_cost"] for layer in heavy_layers]
        support = evidence["support_bounds"].get(name)
        forecast = {
            "name": name, "option": row["option"], "rank_domain": row["domain"],
            "root_logical_owner": row["root_logical_owner"],
            "owner_rows_by_rank": row["owner_rows_by_rank"], "bitmap_bytes_by_rank": dense_bytes,
            "bitmap_planes_fit": all(used <= limit for used, limit in zip(dense_bytes, budgets)),
            "prefix_cost": prefix_cost,
            "holdout_cost": holdout["candidate_cost"],
            "holdout_remote_candidates": sum(count for _, _, count in row["holdout"]["remote_pairs"]),
            "holdout_pressure": holdout,
            "holdout_pressure_by_stratum": by_stratum,
            "sampled_heavy_layer_costs": heavy_costs,
            "generator_support_bound": support,
        }
        domain_cost = _exact_domain_cost(support, graph.generator_count, rates, nodes)
        if domain_cost is not None:
            forecast["exact_domain_aggregate_cost"] = domain_cost
        forecasts.append(forecast)
    report["forecasts"] = forecasts
    base = forecasts[0]

    def certified_crossing_fraction(row):
        support = row["generator_support_bound"]
        if support is None:
            return 1.0, 1.0
        maximum_candidates = max(1, support["reachable_states_upper_bound"] * graph.generator_count)
        return (support["cross_node_candidates_upper_bound"] / maximum_candidates,
                support["cross_rank_candidates_upper_bound"] / maximum_candidates)

    eligible = []
    for forecast in forecasts[1:]:
        prefix_ratio = forecast["prefix_cost"] / base["prefix_cost"]
        if not forecast["bitmap_planes_fit"]:
            continue
        if complete:
            if prefix_ratio <= 0.96:
                eligible.append((prefix_ratio, forecast))
            continue
        if len(comparable) < 2:
            continue
        holdout_ratio = forecast["holdout_cost"] / base["holdout_cost"]
        ratios = [forecast["holdout_pressure_by_stratum"][index]["candidate_cost"]
                  / base["holdout_pressure_by_stratum"][index]["candidate_cost"] for index in comparable]
        forecast["holdout_cost_ratios_by_stratum"] = ratios
        heavy_ratios = [candidate / reference for candidate, reference in zip(
            forecast["sampled_heavy_layer_costs"], base["sampled_heavy_layer_costs"])]
        if heavy_ratios:
            forecast["sampled_heavy_layer_cost_ratios"] = heavy_ratios
        if len(heavy_veto_layers) >= 2 and median(heavy_ratios[index] for index in heavy_veto_layers) > 1.20:
            continue
        typical = median(ratios)
        rank_crossing_bound = certified_crossing_fraction(forecast)[1]
        if forecast["name"] == RELATIVE_ORDER and "exact_domain_aggregate_cost" in forecast:
            domain_ratio = forecast["exact_domain_aggregate_cost"] / base["exact_domain_aggregate_cost"]
            # Full-domain crossings give the aggregate cost. Layer evidence
            # and independent walk strata can still veto adverse pressure.
            if (domain_ratio <= 0.94 and prefix_ratio <= 1.10 and holdout_ratio <= 1.05
                    and typical <= 1.02 and max(ratios) <= 1.12):
                forecast["prefix_admission"] = "EXACT_DOMAIN_CROSSINGS_WITH_HOLDOUT"
                eligible.append((0.5 * domain_ratio + 0.3 * typical + 0.2 * holdout_ratio, forecast))
                continue
        # An immature frontier can cluster around the start owner's interval.
        # A verified routing bound and a large gain in distinct walk sources can
        # earn one pilot despite that early skew. Live timing still decides.
        if prefix_ratio > 1.10:
            if not (prefix_ratio <= 1.40 and holdout_ratio <= 0.80 and typical <= 0.85 and rank_crossing_bound <= 0.30):
                continue
            forecast["prefix_admission"] = "CERTIFIED_LOCALITY_WITH_HOLDOUT"
        broad_gain = max(ratios) <= 1.10
        if not broad_gain and holdout_ratio <= 0.92 and typical <= 0.91:
            # A strong independent projection plus a certified locality bound can justify
            # spending a pilot even if one walk stratum shows a different bottleneck.
            broad_gain = rank_crossing_bound <= 0.66
        if holdout_ratio <= 1.00 and typical <= 0.98 and broad_gain and sum(r < 1 for r in ratios) >= 2:
            eligible.append((0.6 * typical + 0.4 * holdout_ratio, forecast))
    if monotonic() >= deadline:
        return None, dict(report, sampling_reason="TIME_LIMIT")
    if not eligible:
        return None, report

    near_best = 1.02 * min(score for score, _ in eligible)
    eligible.sort(key=lambda item: (item[0] > near_best,
                                    certified_crossing_fraction(item[1]) if item[0] <= near_best else (0, 0),
                                    item[0], item[1]["prefix_cost"], item[1]["holdout_remote_candidates"]))
    winner = eligible[0][1]
    return deepcopy(winner["option"]), dict(report, status="OWNER_LAYOUT_PROPOSED", proposed=winner["option"],
                                            ranked_alternatives=[row["option"] for _, row in eligible])


def matching_owner_geometry(baseline_plan, candidate_plan):
    """Reject a timing comparison if native admission changed another axis."""
    def normalized(admission):
        plans = admission.get("rank_plans") or [admission["plan"]]
        return [tuple(rank.get(field) for field in _PLAN_FIELDS) for rank in plans]

    return normalized(baseline_plan) == normalized(candidate_plan)


def select_measured_owner(baseline_reports, candidate_reports, option, receipt):
    """Compare time to commit exactly the same finished layers on all ranks."""
    report = dict(receipt, status="OWNER_LAYOUT_PILOT_INCONCLUSIVE")
    if not baseline_reports or not candidate_reports:
        return "cyclic", report
    all_reports = (*baseline_reports, *candidate_reports)
    if any(item.get("reason", "").startswith(("RESOURCE_", "CAPACITY", "NATIVE_"))
           for item in all_reports):
        return "cyclic", report
    sizes = [item["layer_sizes"] for item in all_reports]
    times = [item["layer_seconds"] for item in all_reports]
    # layer_seconds[i] measures expansion of F_i; it commits F_(i+1).
    end = min(min(map(len, sizes)) - 1, min(map(len, times)))
    if end < 4 or sum(sizes[0][1:end + 1]) < 4_096:
        return "cyclic", report
    if any(row[:end + 1] != sizes[0][:end + 1] for row in sizes[1:]):
        raise RuntimeError("OWNER_LAYOUT_PILOT_PREFIX_MISMATCH")
    baseline = max(sum(item["layer_seconds"][1:end]) for item in baseline_reports)
    alternative = max(sum(item["layer_seconds"][1:end]) for item in candidate_reports)
    if not all(isfinite(value) and value > 0 for value in (baseline, alternative)):
        return "cyclic", report
    report.update(measured=True, pilot_first_depth=2, pilot_last_depth=end,
                  pilot_states=sum(sizes[0][2:end + 1]), baseline_seconds=baseline,
                  candidate_seconds=alternative)
    if alternative >= 0.95 * baseline:
        return "cyclic", dict(report, status="OWNER_LAYOUT_BASELINE_FASTER")
    return option, dict(report, status="OWNER_LAYOUT_MEASURED_PREFIX_WINNER")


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
        "schema": 2, "graph": graph.digest(), "runtime": runtime, "topology": topology,
        "settings": {key: value for key, value in env.items() if key.startswith((
            "MGBFS_SEGMENT_", "MGBFS_BITMAP_", "MGBFS_DENSE_ADJACENT_RANK", "MGBFS_DENSE_PRODUCT_RANK", "NCCL_", "CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES"))
            and key not in ("MGBFS_SEGMENT_PACKET_CONTROL_ADDR", "MGBFS_SEGMENT_PACKET_BIND_ADDR")},
        "ranks": [
            [item.get("device"), item.get("compute_major"), item.get("compute_minor"),
             item.get("sm_count"), item["free_bytes"] // (256 << 20), item.get("additional_reserve_bytes", 0)]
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
            and type(option["suffix_length"]) is int and 1 <= option["suffix_length"] <= 4):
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


def _adjacent_pilot_depth(degree):
    # Inserting another label adds between zero and k-1 inversions, so this
    # gives the exact number of states at each depth from any start order.
    layers = [1]
    for width in range(2, degree + 1):
        prefix = [0, *accumulate(layers)]
        layers = [prefix[min(len(layers), i + 1)] - prefix[max(0, i + 1 - width)]
                  for i in range(len(layers) + width - 1)]
    return next((depth for depth, total in enumerate(accumulate(layers)) if total >= 1 << 25), len(layers) - 1)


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
        with profile_budget(min(monotonic() + 0.40, deadline)):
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
    if chosen == RELATIVE_ORDER:
        # The exact structural depth cap stops after a layer commit and parks
        # NCCL. A one-second native timeout can abort an in-flight packet and
        # deprive the second arm of the warmed communicator. Keep the outer
        # pilot deadline and cancel/cleanup limits in either case.
        pilot_depth = _adjacent_pilot_depth(graph.state_elements)
        pilot_native_seconds = None
        receipt["pilot_target_depth"] = pilot_depth
    else:
        pilot_depth, pilot_native_seconds = 36, 1
    alternative_env = owner_layout_env(env, chosen)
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
    cutoff = deadline - 0.50
    stage = "candidate-admission"
    try:
        alternative = admit_with_inventory(pilot_inventory, mode, owner_layout_env(pilot_env, chosen), cutoff)
        if not matching_owner_geometry(baseline, alternative):
            return result("cyclic", dict(receipt, status="OWNER_LAYOUT_GEOMETRY_MISMATCH"), baseline)
        reports, actual_geometry = [], None
        for index, (layout, admission) in enumerate((("cyclic", baseline), (chosen, alternative))):
            stage = f"pilot-{index}"
            now = monotonic()
            phase_end = now + min(2.15, (cutoff - now) / (2 - index))
            if phase_end - now < (0.65 if selection is not None else 0.35):
                return result("cyclic", dict(receipt, status="OWNER_LAYOUT_PILOT_INCONCLUSIVE"), baseline)
            attempt = {"layout": layout, "mode": mode, "allocated_seconds": phase_end - now}
            receipt["pilot_attempts"].append(attempt)
            phase_env = owner_layout_env(pilot_env, layout)
            pilot_launch = {"_profile_isolated": True}
            if selection is None:
                phase_env["_MGBFS_PROFILE_INVENTORY"] = json.dumps(pilot_inventory)
            else:
                pilot_launch = {"_resident_owner_pilot": _ResidentOwnerPilot(
                    admission, selection, cancel_at=phase_end - 0.40, cleanup_deadline=deadline)}
            with profile_budget(phase_end):
                reports.append(run_graph(
                    graph, Path(directory) / f"owner-pilot-{index}", devices=devices, executable=native,
                    backend="generic", memory_backend="permutation_bitmap", memory_preset=preset,
                    bitmap_owner_layout=None if layout == RELATIVE_ORDER else layout,
                    segment_strategy="atomic", autotune=False, max_seconds=pilot_native_seconds,
                    shards=baseline["plan"]["shards"], _batch=baseline["plan"]["batch"],
                    _profile_layers=pilot_depth, _native_env=phase_env,
                    _profile_deadline=phase_end, **pilot_launch))
            if layout == RELATIVE_ORDER:
                check_relative_owner_receipts(reports[-1].get("segment_memory_by_rank"))
            attempt.update(last_depth=len(reports[-1]["layer_sizes"]) - 1, wall_seconds=monotonic() - now,
                           reason=reports[-1]["reason"], setup_seconds=reports[-1].get("setup_seconds"))
            if chosen == RELATIVE_ORDER and not (
                attempt["last_depth"] == pilot_depth and attempt["reason"] in ("PROFILE_LAYER_LIMIT", "FRONTIER_EXHAUSTED")
            ):
                return result("cyclic", dict(receipt, status="OWNER_LAYOUT_PILOT_INCONCLUSIVE"), baseline)
            if selection is not None:
                pids = [worker.process.pid for worker in selection[2]]
                hits = reports[-1].get("pilot_communicator_reused_by_rank")
                attempt.update(worker_pids=reports[-1].get("rank_worker_pids"), communicator_reused_by_rank=hits)
                if reports[-1].get("rank_worker_pids") != pids or hits != [True] * world:
                    return result("cyclic", dict(receipt, status="OWNER_LAYOUT_RESIDENT_PILOT_NOT_REUSED"), baseline)
            if not matching_owner_geometry(baseline, reports[-1]):
                return result("cyclic", dict(receipt, status="OWNER_LAYOUT_PILOT_GEOMETRY_MISMATCH"), baseline)
            fields = ("admitted_batch", "actual_queue_capacity", "owner_lanes", "capacity_limit_per_rank",
                      "capacity_limit_scope", "capacity_limit_is_hard")
            geometry = [{field: rank.get(field) for field in fields}
                        for rank in reports[-1].get("segment_memory_by_rank", ())]
            if (len(geometry) != world
                    or any(type(row[field]) is not int or row[field] < 1
                           for row in geometry for field in fields[:3])
                    or actual_geometry is not None and geometry != actual_geometry):
                return result("cyclic", dict(receipt, status="OWNER_LAYOUT_PILOT_GEOMETRY_MISMATCH"), baseline)
            actual_geometry = geometry
        receipt["pilot_admitted_batches_by_rank"] = [row["admitted_batch"] for row in actual_geometry]
        receipt["pilot_actual_geometry_by_rank"] = actual_geometry
        option, receipt = select_measured_owner([reports[0]], [reports[1]], chosen, receipt)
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
