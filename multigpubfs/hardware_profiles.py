"""Physical proposals and same-prefix evidence for generic startup profiles."""
from itertools import accumulate
from math import ceil, fsum, isfinite, isqrt, ulp


# GenericRouteGeometry::new and GenericDistributedMemoryPlan::with_storage_layout.
# The multiply-high route accepts every integer in this range.
_MAX_SHARDS = 4096


def _positive(value):
    return type(value) is int and value > 0


def shard_candidates(inventory, plan):
    """Propose launch breakpoints, not bounds on legal or profitable geometries.

    A hash owner has one stream per shard. Sample serial delivery and the
    smallest possible overlap, then one stream per SM on each device. The
    table-size crossover models only an even split of its 64-bit slots.
    Shared overflow, conflicts and actual scheduling require measurement.
    Missing device metadata supplies no synthetic GPU characteristics.
    """
    values = [1, 2]
    slots = plan.get("table_slots")
    for rank in inventory or ():
        sm, cache = rank.get("sm_count"), rank.get("l2_bytes")
        if _positive(sm):
            values.append(sm)
        if _positive(slots) and _positive(cache):
            values.append((slots * 8 + cache - 1) // cache)
    # With no measured crossover, bisect the ABI interval in log space:
    # sqrt(lo * hi) minimizes the largest multiplicative distance to an end.
    if not any(2 < n <= _MAX_SHARDS for n in values):
        values.append(isqrt(_MAX_SHARDS))
    return list(dict.fromkeys(n for n in values if 1 <= n <= _MAX_SHARDS))


def startup_policy(inventory, plan):
    # Legacy allocates the requested arena up front. Preserve its admitted
    # capacity; neither SM count nor frontier width is a memory limit.
    return dict(shards=shard_candidates(inventory, plan),
                probe_capacity_per_rank=plan["capacity"],
                legal_shard_range=[1, _MAX_SHARDS],
                scope="stream and table proposals; individual admission and timing required")


def elapsed_supported(times):
    """A Rust Duration is reported as seconds from integer nanoseconds.

    Use the representation floor and floating-point resolution only. Two
    positive disjoint observations are necessary for the pooled and reset
    models. This is not a bound on launch jitter or throughput uncertainty.
    """
    if any(type(x) not in (int, float) or not isfinite(x) or x < 0 for x in times):
        raise RuntimeError("AUTOTUNE_INVALID_TIMING")
    return sum(t >= max(1e-9, ulp(t)) for t in times) >= 2


def matched_choice(pilots, indices):
    """Require a common committed input and a stable rate order over phases."""
    from .pilot_value import matched_rate_evidence

    indices = tuple(indices)
    times = [[p["layer_seconds"][i] for i in indices] for p in pilots]
    usable = [elapsed_supported(ts) for ts in times]
    scores = [fsum(ts) for ts in times]
    if len(pilots) < 2 or not all(usable):
        return 0, scores, None
    # Rate evidence uses sizes[:-1] as inputs. The sentinel is not work.
    parents = [pilots[0]["layer_sizes"][i] for i in indices]
    if not all(_positive(n) for n in parents):
        return 0, scores, None
    stamps = [list(accumulate(ts, initial=0.)) for ts in times]
    evidence = dict(model="PAIRED_COMMIT_RATES", inputs=sum(parents), comparisons=[])
    for i in sorted(range(1, len(pilots)), key=scores.__getitem__):
        rates = matched_rate_evidence([*parents, 0], stamps[0], stamps[i])
        tick = fsum(max(1e-9, ulp(t)) for j in (0, i) for t in times[j])
        evidence["comparisons"].append(dict(arm=i, rates=rates, rounding_seconds=tick))
        if rates and rates["improves"] and scores[0] - scores[i] > tick:
            return i, scores, evidence
    if not any(row["rates"] for row in evidence["comparisons"]):
        return 0, scores, None
    return 0, scores, evidence


# GenericDistributedLaunch::profile_max_layers is Option<u32>. A positive
# native duration is an integer count of seconds; zero requests unlimited work.
_NATIVE_QUANTUM = 1
_MAX_LAYERS = (1 << 32) - 1


def trial_layout(plan, shards, batch, transport, order, generator):
    """Comparable axes within one invocation (same graph, ranks and capacity)."""
    route = {key: plan[key] for key in (
        "state_bytes", "table_layout", "compact_transport", "dense_local_direct_rank",
        "compact_route_lookahead", "compact_packet_slots", "compact_receive_slots",
        "parent_transport", "sort_candidates") if key in plan}
    return dict(shards=shards, batch=batch, transport=transport, route=route,
                candidate_order=order, generator_backend=generator,
                history_algorithm=plan.get("history_algorithm", "HASH"),
                history_layers=plan.get("history_layers"),
                owner_lanes=plan.get("owner_lanes", 0))


def _independent_offer(pilots, offer, available):
    """Compare regrets without assigning a rate or win odds to an unseen backend.

    For a predicted incumbent loss L and probe charge C the possible saving
    ranges from zero to L. At zero, buying wastes C. At L, skipping forfeits
    max(0,L-C). Prefer buying only when it lowers worst regret for both
    continuation models, including the cheapest measured fallback.
    """
    from .resident_route import _block_share

    forecasts = []
    for row in pilots:
        times, layers = row["layer_seconds"], row["layer_sizes"]
        wall = row.get("wall_seconds")
        if (not elapsed_supported(times[1:]) or len(layers) != len(times) + 1
                or not all(map(_positive, layers)) or type(wall) not in (int, float)
                or not isfinite(wall) or not 0 < fsum(times) <= wall):
            continue
        # Exclude seed work from rate fitting. Forecast another block of
        # equal depth from observed growth, without claiming reachability.
        half = (len(times) - 1) // 2
        a, b = sum(layers[-1-2*half:-1-half]), sum(layers[-1-half:-1])
        early, late = fsum(times[-2*half:-half]), fsum(times[-half:])
        if min(early, late) <= 0:
            continue
        work = max(layers[-1], (b*b+a-1)//a)
        share = _block_share(a, b)
        paired = share * (early/a) + (1-share) * (late/b)
        # Bootstrap over paired work and duration blocks for this control
        # alone. Startup is a request-local cost scenario, never a guarantee
        # of what a new compiler or communicator will cost.
        forecasts.append(dict(paired=paired*work, reset=late/b*work,
                              projected_inputs=work, overhead=wall-fsum(times)))
    if not forecasts:
        return dict(offer, probe=False, reason="NO_INDEPENDENT_COST_EVIDENCE")
    cost = offer["native_seconds"] + max(x["overhead"] for x in forecasts)
    loss = min(available, min(min(x["paired"], x["reset"]) for x in forecasts))
    skip = max(0., loss-cost)
    run = cost < skip
    return dict(offer, probe=run, reason=("COLD_INDEPENDENT_CONTRAST" if run
                else "NO_NET_INDEPENDENT_VALUE"), control_forecasts=forecasts,
                buy_regret_seconds=cost, skip_regret_seconds=skip,
                scope="CONDITIONAL_REGRET_NO_CROSS_BACKEND_RATE")


def profile_offer(pilots, layout, remaining):
    """Price a restart only against compatible measurements from this call.

    A new transport, generator, or history has no exchangeable time sample.
    Its first contrast gets only the shortest finite native observation.
    For another map, batch or lane count, charge admission, launch, partial
    final work and return time in addition to the committed prefix. There
    is no inferred dollar rate and no transfer across algorithms or hosts.
    """
    # A useful cold comparison requires a reference and a challenger, and
    # the real invocation still needs a finite positive work allowance.
    reserve = (1 + int(not pilots)) * _NATIVE_QUANTUM
    available = remaining - reserve
    offer = dict(layout=layout, native_seconds=_NATIVE_QUANTUM, depth=_MAX_LAYERS)
    if available < _NATIVE_QUANTUM:
        return dict(offer, probe=False, reason="NO_NATIVE_TRIAL_WINDOW")
    if not pilots:
        return dict(offer, probe=True, reason="COLD_REFERENCE")
    if any(p["status"] == "COMPLETE" for p in pilots):
        return dict(offer, probe=False, reason="NO_UNSEEN_SUFFIX")
    compatible = {"shards": [], "batch": [], "owner_lanes": []}
    for row in pilots:
        known = row.get("trial_layout")
        if not known:
            continue
        changed = [k for k in layout if known.get(k) != layout[k]]
        if not changed:
            return dict(offer, probe=False, reason="ALREADY_SAMPLED_LAYOUT")
        if len(changed) == 1 and changed[0] in compatible:
            compatible[changed[0]].append(row)
    # The reference supplies matched input depth, never a rate prior for
    # a different algorithm. Do not cap everyone at an unresolved prefix.
    depth = max((len(p["layer_seconds"]) for p in pilots
                 if elapsed_supported(p["layer_seconds"][1:])), default=0)
    if depth:
        offer["depth"] = depth
    groups = {axis: rows for axis, rows in compatible.items() if rows}
    if not groups:
        return _independent_offer(pilots, offer, available)
    # A candidate can have multiple equal-work controls. Keep the axes
    # separate and require positive value under each applicable contrast.
    # Never pool a change in owner routing with a change in lane count.
    depth = min((len(p["layer_seconds"]) for rows in groups.values() for p in rows
                 if elapsed_supported(p["layer_seconds"][1:])), default=0)
    if not depth:
        return dict(offer, probe=False, reason="NO_RESOLVED_CONTROL")
    offer["depth"] = depth
    quotes = [_price_axis(axis, rows, depth, available) for axis, rows in groups.items()]
    if len(quotes) == 1:
        return dict(offer, **quotes[0])
    seconds = min(q.get("native_seconds", _NATIVE_QUANTUM) for q in quotes)
    if all(q["probe"] for q in quotes):
        # Compare the same cancellable experiment under every supported axis.
        quotes = [_price_axis(axis, rows, depth, available, seconds)
                  for axis, rows in groups.items()]
    run = all(q["probe"] for q in quotes)
    return dict(offer, probe=run, reasons_by_axis=quotes,
                reason="ALL_CONTRASTS_SUPPORTED" if run else "CONTRAST_NOT_SUPPORTED",
                native_seconds=seconds)


def _price_axis(axis, peers, depth, available, seconds_limit=None):
    from .pilot_value import layout_probe_value, ownership_probe_value

    offer = dict(axis=axis)
    obs = []
    non_native = []
    native = []
    for p in peers:
        # The seed is part of the price, never a steady-state rate sample.
        if len(p["layer_seconds"]) < depth:
            continue
        sizes = p["layer_sizes"][1:depth+1]
        stamps = list(accumulate(p["layer_seconds"][1:depth], initial=0.))
        wall = p["wall_seconds"]
        total = fsum(p["layer_seconds"][:depth])
        if (len(sizes) != depth or not all(_positive(n) for n in sizes)
                or not isfinite(wall) or not 0 < stamps[-1] <= total <= wall):
            continue
        native.append(total)
        non_native.append(wall - total)
        obs.append((p["trial_layout"][axis], sizes, stamps, wall))
    if not obs:
        return dict(offer, probe=False, reason="NO_COMPARABLE_WALL_CLOCK")
    sizes = obs[0][1]
    if any(other != sizes for _, other, _, _ in obs):
        raise RuntimeError("AUTOTUNE_PREFIX_CORRECTNESS_MISMATCH")
    # Do not equate the admitted capacity with the orbit or remaining
    # work. Forecast one further equal-depth block beyond the frontier.
    half = (depth - 1) // 2
    before = sum(sizes[-1-2*half:-1-half])
    after = sum(sizes[-1-half:-1])
    horizon = sum(sizes) + (after * after + before - 1) // before
    # The trial can spend at most the observed prefix rounded up to a
    # native second, plus the largest directly observed non-prefix cost.
    overhead = max(non_native)
    seconds = min(ceil(max(native)), available - overhead)
    if seconds_limit is not None:
        seconds = min(seconds, seconds_limit)
    if seconds < _NATIVE_QUANTUM:
        return dict(offer, probe=False, reason="INSUFFICIENT_TIME_AFTER_SETUP",
                    observed_overhead_seconds=overhead)
    offer.update(native_seconds=int(seconds), horizon="PROJECTED_BLOCK")
    budget = offer["native_seconds"] + overhead
    if axis == "shards":
        value = ownership_probe_value(obs, horizon, budget)
    else:
        # Batch and stream counts leave owners fixed. Keep each full wall
        # paired with its own prefix. Do not mix a fast kernel's timings
        # with a different layout's setup, or assume odds across controls.
        best = min(obs, key=lambda v: v[2][-1])[2]
        values = [layout_probe_value(sizes, t, horizon, wall, budget, incumbent_stamps=best)
                  for _, _, t, wall in obs]
        if len(values) > 1:
            run = all(row["probe"] for row in values)
            return dict(offer, probe=run, controls=values, reason=(
                "POSITIVE_UNDER_ALL_CONTROLS" if run else "NO_ROBUST_LAYOUT_VALUE"))
        value = values[0]
    if not value:
        return dict(offer, probe=False, reason="UNAVAILABLE_PAIRED_PACE")
    return dict(offer, probe=value["probe"], reason=value["reason"], value=value)


def _one_wave(inventory):
 # This is an upper bound on simultaneous threads, not measured throughput
 # or achieved occupancy. Old inventories may omit the device limit.
 if not inventory:return 0
 if any(type(rank.get(k)) is not int or rank[k]<1
        for rank in inventory for k in ('sm_count','threads_per_sm')):return 0
 return sum(rank['sm_count']*rank['threads_per_sm'] for rank in inventory)

def small_permutation_workload(graph,inventory):
 """Bound the entire orbit, not the current layer or admitted VRAM capacity."""
 limit=_one_wave(inventory)
 if graph.action['kind']!='permutation' or not limit:return False
 from collections import Counter
 from math import comb
 bound=1;used=0
 for count in Counter(graph.start).values():
  bound*=comb(used+count,count);used+=count
  if bound>limit:return False
 return bound<=limit

def small_matrix_workload(graph,inventory):
 """Use the same work bound for a canonical, common-modulus action."""
 if graph.action['kind']!='matrix':return False
 limit=_one_wave(inventory)
 if not limit:return False
 moduli={g['modulo'] for g in graph.action['generators']}
 if len(moduli)!=1:return False
 modulus=moduli.pop()
 if not modulus or any(not 0<=v<modulus for v in graph.start):return False
 bound=1
 for _ in graph.start:
  bound*=modulus
  if bound>limit:return False
 return True


def sorted_lane_contrast(env, shards):
    """All supported owner stream counts at one common shard count.

    with_sorted_admission requires 1 <= lanes <= min(shards, 8). Use the
    smallest proposed geometry admitting every requested count, or the
    smallest legal geometry if no proposal can cover the set. Admission
    and pilot economics still determine which comparisons actually run.
    """
    pin = env.get("MGBFS_GENERIC_OWNER_LANES")
    lanes = [int(pin)] if pin is not None else list(range(1, 9))
    if not 1 <= lanes[0] <= 8:
        raise ValueError("INVALID_OWNER_LANES")
    required = max(lanes)
    count = min((n for n in shards if n >= required), default=required)
    return [(count, lane) for lane in lanes]
