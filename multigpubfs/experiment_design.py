"""Price unseen *combinations* using matched interventions in this call.

An execution plan may change several physical choices together. The receipt
defines a contrast, not a prior speed. Only rectangles completed in other
contexts on the current run can predict their fourth corner. In particular
neither the name of a graph/arm nor a device identifier is a covariate.
"""
from itertools import accumulate
from math import expm1, fsum, isfinite, log1p


def factors(recipe):
    """Return the actual choices. Digests only test equality of the program."""
    if not recipe or not recipe.get("coordinate_codec"):
        return None
    operator = recipe.get("generation_operator") or {}
    return dict(
        codec=recipe["coordinate_codec"],
        basis=recipe.get("coordinate_request_digest"),
        expansion=recipe.get("expansion_policy", "push"),
        generation=recipe.get("generation"),
        operator=operator.get("key"),
        bits=recipe.get("frontier_bits"),
        grouping=tuple(recipe.get("xor_pull_grouping") or ()),
        grouped=bool(recipe.get("xor_pull_grouped")),
        owners=tuple(recipe.get("logical_owners") or ()),
        placement=recipe.get("owner_layout", "cyclic"),
        geometry=recipe.get("route_geometry"),
        color_control=bool(recipe.get("color_control")),
    )


def rotation_factors(request):
    """Same call, same graph. Coordinate equality identifies a program, not its speed."""
    if (request.get("mode") != "dense" or request.get("rotation_full_domain") is not True
            or not request.get("rotation_moves") or not request.get("coordinates")
            or "arena" in request or request.get("orbit_kind", "rotation") != "rotation"):
        return None
    return factors(dict(coordinate_codec=request["rank_layout"],
                        coordinate_request_digest=tuple(request["coordinates"]),
                        generation="default" if "rotation_direct_steps" not in request
                        else request["rotation_direct_steps"],
                        frontier_bits=request.get("orbit_storage_bits", 3)))


def rotation_geometry(report, request):
    """Accept only the allocation observed by the native traversal."""
    proof = report.get("orbit_full_domain_allocation") or {}
    devices = report.get("devices")
    ends = proof.get("owner_ends")
    if (proof.get("scope") != "FIXED_DEVICE_ARENAS" or not devices or not ends
            or len(ends) != len(devices) or not report.get("cuda_library_sha256")
            or proof.get("domain") != request["rank_domain"]
            or proof.get("bits") != request.get("orbit_storage_bits", 3)
            or report.get("topspin_rank_layout") != request["rank_layout"]
            or report.get("rotation_direct_steps") != request.get("rotation_direct_steps")):
        return None
    return dict(devices=list(devices), ends=list(ends), library=report["cuda_library_sha256"])


def contrast(before, after):
    if not before or not after:
        return ()
    return tuple((name, a, after[name]) for name, a in before.items() if after[name] != a)


def _timed(row, times):
    if not row or row.get("scope") != "MATCHED_PREFIX" or not times:
        return False
    if row.get("reason") not in ("PROFILE_LAYER_LIMIT", "LAYER_CAPACITY_LIMIT"):
        return False
    if any(row.get(k) for k in ("comparison_excluded", "capacity_stop", "external_trial_failure",
                                "admission", "reused_full_pilot")):
        return False
    sizes = row.get("layer_sizes")
    wall = row.get("wall_seconds")
    return (sizes and len(sizes) == len(times) and len(times) >= 3
            and all(type(s) is int and s > 0 for s in sizes)
            and type(wall) in (int, float) and isfinite(wall)
            and all(type(t) in (int, float) and isfinite(t) and t >= 0 for t in times)
            and all(a <= b for a, b in zip(times, times[1:]))
            and 0 < times[-1] - times[0] <= wall)


def _same_launch(first, other):
    # A control and its treatment must actually have been installed in
    # comparable environments. An unreported multi-rank geometry is unknown.
    if not first.get("rank_geometry") and not first.get("local_geometry"):
        return False
    return all(first.get(k) == other.get(k) for k in (
        "rank_geometry", "local_geometry", "admitted_batches", "admitted_queue_capacities",
        "pilot_launch_mode", "pilot_communicator_reused_by_rank", "layer_sizes"))


def _value(samples, prefix, overhead, horizon, incumbent, budget, *, switch_on_finish=False):
    """Net value of one censored probe. The observation reveals the effect.

    Positive multiplicative slowdowns X | rate ~ Exp(rate). The invariant
    scale prior d(rate)/rate yields Gamma(n, sum X) after n blocks. The
    predictive survival (1+x/sum X)^(-n) is integrated to the actual
    cancellation and break-even points, never to infinity. This is a
    conditional model of recurring interventions, not a timing guarantee.
    """
    n, total = len(samples), fsum(samples)
    limit = max(0., (budget - overhead) / prefix)

    def truncated(x):
        log_tail = log1p(x / total)
        if n == 1:
            return total * log_tail
        return -total * expm1((1-n)*log_tail) / (n-1)

    expected = min(budget, overhead + prefix * truncated(limit))
    target = max(0., (incumbent - overhead) / horizon)
    cap = limit if switch_on_finish else min(limit, target)
    probability = -expm1(-n * log1p(cap / total))
    # A common observable stopping time also commits the switch on paths
    # where growth later collapses. Keep that loss in the expectation.
    moment = max(0., truncated(cap) - cap * (1 - probability))
    benefit = (incumbent - overhead) * probability - horizon * moment
    better = -expm1(-n * log1p(min(cap, target) / total))
    return dict(blocks=n, sum_ratios=total, expected_gain_seconds=benefit,
                expected_probe_seconds=expected, net_seconds=benefit-expected,
                probability_better_and_finished=better, switch_probability=probability)


def _purchase_window(models, budget, *, mixtures=None):
    """Maximize worst expected net over contexts and work distributions.

    Within a distribution only horizon H and incumbent I vary. After
    dividing by positive predictive density, the derivative has sign
    n E[max(0, I-overhead-H*x)] - prefix*(sum_ratios+x).
    This decreases even across break-even points. The binding distribution
    therefore rules out one side of the midpoint, down to clock precision.
    """
    groups = mixtures if mixtures is not None else [(m,) for m in models]
    lo = max(group[0][2] for group in groups)
    if lo >= budget:
        return budget
    # A mixture cannot peak outside the range of component maxima.
    def peak(m):
        samples, prefix, overhead, horizon, incumbent = m
        n = len(samples)
        x = (n*(incumbent-overhead)-prefix*fsum(samples))/(n*horizon+prefix)
        return min(budget, max(lo, overhead+prefix*x))

    peaks = [peak(m) for group in groups for m in group]
    lo, hi = min(peaks), max(peaks)

    def gain(group, cap):
        return fsum(_value(*m, cap)["net_seconds"] for m in group)/len(group)

    while lo < hi:
        mid = lo + (hi-lo)/2
        if mid == lo or mid == hi:
            break
        active = min(groups, key=lambda group: gain(group, mid))
        samples, prefix, overhead, _, _ = active[0]
        x = (mid-overhead)/prefix
        upside = fsum(max(0., i-overhead-h*x) for _, _, _, h, i in active)/len(active)
        if len(samples)*upside > prefix*(fsum(samples)+x):
            lo = mid
        else:
            hi = mid
    return max((lo, hi), key=lambda cap: min(gain(group, cap) for group in groups))


def _forecasts(anchor, left, right, reports, stamps, domain, budget):
    sizes = reports[anchor]["layer_sizes"]
    expanded = sum(sizes[:-1])
    if type(domain) is not int or domain <= sum(sizes):
        return None
    keys = [k for k, row in reports.items() if _timed(row, stamps.get(k))
            and row["layer_sizes"] == sizes]
    # Use aligned nonempty input blocks for the witnesses. No division by
    # unobserved work, CPU clock ticks or a partial final layer.
    valid = [(abs(expanded-2*work), i, work)
             for i, work in enumerate(accumulate(sizes[:-2]), 1)
             if all(stamps[k][0] < stamps[k][i] < stamps[k][-1] for k in (anchor, left, right))]
    if not valid:
        return None
    _, split, prior = min(valid)
    blocks = {k: (stamps[k][split]-stamps[k][0], stamps[k][-1]-stamps[k][split]) for k in keys}
    charge = max(reports[k]["wall_seconds"] - (stamps[k][-1]-stamps[k][0])
                 for k in (anchor, left, right))
    early, late = (t/c for t, c in zip(blocks[right], blocks[left]))
    if not all(isfinite(x) and x > 0 for x in (early, late, early+late)):
        return None
    # The next frontier must be processed. A continuation of observed
    # growth is a scenario, and the rank domain is only a work ceiling.
    half = (len(sizes)-1)//2
    prev, curr = sum(sizes[-1-2*half:-1-half]), sum(sizes[-1-half:-1])
    bounds = dict(frontier=sizes[-1], growth=min(domain-expanded, max(sizes[-1], curr*curr/prev)),
                  domain=domain-expanded)
    from .pilot_value import production_work_samples
    paths = production_work_samples(sizes, domain, domain-expanded, (reports[k] for k in keys))
    if not paths:
        return None
    bounds.update(paths)
    cases = {}
    for name, sample, work in (("stationary", (early, late), expanded),
                               ("new_phase", (late,), expanded-prior)):
        duration = {k: sum(blocks[k]) if name == "stationary" else blocks[k][1] for k in keys}
        if any(t <= 0 for t in duration.values()):
            return None
        prefix = sum(blocks[anchor])
        cases[name] = {}
        for scenario, inputs in bounds.items():
            costs = {k: reports[k]["wall_seconds"] + duration[k]*inputs/work for k in keys}
            horizon = prefix + duration[anchor]*inputs/work
            if not isfinite(max(costs.values()) + horizon):
                return None
            cases[name][scenario] = (sample, prefix, charge, horizon, costs)
    return dict(anchor=anchor, witnesses=[left, right], split=split, overhead_seconds=charge,
                future_inputs=bounds, posteriors=cases)


def experiment_values(pending, dependencies, choices, reports, stamps, domains, budget, *, protected=(), cost_groups=None):
    """No priors for unseen contrasts, no pooling across calls or machines.

    A -> A' observed, B measured, B' optional. Every changed field and its
    old/new value must match. A' and A can differ on multiple axes. Treat
    each context as its own sensitivity analysis, since witnesses sharing a
    control aren't independent. Only the optional leaf may be postponed.
    """
    if not isfinite(budget) or budget <= 0 or len(reports) < 3:
        return {}
    support = [k for k in reports if choices.get(k) and _timed(reports[k], stamps.get(k))]
    if len(support) < 3:
        return {}
    transitions = {}
    for left in support:
        for right in support:
            if left == right or not _same_launch(reports[left], reports[right]):
                continue
            change = contrast(choices[left], choices[right])
            if change:
                transitions.setdefault(change, []).append((left, right))
    # A control can be worth buying on its own. A nonpositive standalone
    # value cannot defer it behind a dependent whose value is still unknown.
    pending = tuple(pending)
    controls = {key for arm in pending for key in dependencies.get(arm, ())}
    out = {}
    for arm in pending:
        if not choices.get(arm) or arm in protected or arm in reports:
            continue
        need = dependencies.get(arm, ())
        if any(k not in support for k in need):
            continue
        scenarios = []
        for anchor in support:
            # The unlaunched arm has no observed geometry. Bind its planned
            # launcher and ordered devices to the actual measured anchor.
            # The other witnesses still have to match its observed geometry.
            if cost_groups:
                target = cost_groups.get(arm)
                if target is None or cost_groups.get(anchor) != target:
                    continue
                local = reports[anchor].get("local_geometry")
                if local and tuple(local["devices"]) != tuple(target[1]):
                    continue
            change = contrast(choices[anchor], choices[arm])
            if not change or not transitions.get(change):
                continue
            for left, right in transitions[change]:
                if anchor in (left, right) or not _same_launch(reports[anchor], reports[left]):
                    continue
                if any(not _same_launch(reports[anchor], reports[k]) for k in need):
                    continue
                if cost_groups and any(cost_groups.get(k) != target for k in (left, right, *need)):
                    continue
                boxes = [domains.get(k) for k in (anchor, arm, left, right)]
                if any(type(n) is not int or n <= 0 for n in boxes):
                    continue
                result = _forecasts(anchor, left, right, reports, stamps, min(boxes), budget)
                if result is not None:
                    scenarios.append(dict(result, changed=[k for k, _, _ in change]))
        if not scenarios:
            continue
        cap, net = _price_interventions(scenarios, budget)
        if arm in controls and min(net) <= 0:
            continue
        out[arm] = dict(model="MATCHED_FACTOR_POSTERIOR_V2", scope="CURRENT_CALL_ONLY",
                        calibration="CONDITIONAL_EXCHANGEABLE_RATIOS", support=scenarios,
                        budget_seconds=cap, available_seconds=budget, net_range_seconds=[min(net), max(net)],
                        probe=min(net) > 0)
    return out


def _price_interventions(scenarios, budget):
    # Neither the future horizon nor the phase is observable when deciding
    # whether to buy the next measurement. A fixed replay plan has affine
    # cost in work, so average costs before selecting an action.
    models = []
    for r in scenarios:
        for phase in r["posteriors"].values():
            paths = tuple(v for k, v in phase.items() if k.startswith("path_"))
            for group in (paths, paths[-1:]):
                sample, prefix, setup, _, costs = group[0]
                horizon = fsum(v[3] for v in group) / len(group)
                expected = {k: fsum(v[4][k] for v in group) / len(group) for k in costs}
                models.append((sample, prefix, setup, horizon, expected))
    floors = [min(m[4].values()) for m in models]
    regrets = {key: max(m[4][key] - floor for m, floor in zip(models, floors))
               for key in models[0][4]}
    incumbent = min(regrets, key=regrets.get)
    fixed = [(s, p, o, h, c[incumbent]) for s, p, o, h, c in models]
    # Use one wall deadline for all witnesses. Within this interval a
    # finished trial beats the fallback in expectation under every model.
    # The optimum can never justify buying additional wait past that switch.
    switch = min(o + p * max(0., (i-o)/h) for _, p, o, h, i in fixed)
    cap = _purchase_window(fixed, min(budget, switch))
    net = []
    for r in scenarios:
        r.update(work_models={}, incumbent=incumbent, fallback_regret_seconds=regrets,
                 switch_wall_seconds=switch)
        for name, phase in r["posteriors"].items():
            for scenario, model in phase.items():
                phase[scenario] = _value(*model[:4], model[4][incumbent], cap, switch_on_finish=True)
            values = [v["net_seconds"] for k, v in phase.items() if k.startswith("path_")]
            prices = dict(exchangeable=fsum(values)/len(values), recent=values[-1])
            r["work_models"][name] = prices
            net.extend(prices.values())
    return cap, net


def placement_value(anchor, target, ends, groups, sources, reports, stamps, domain, budget):
    """Price a repeated ordered placement change, conditional on storage context.

    Require the same graph prefix, program coordinates and launch path.
    Only storage varies between contexts. Never infer time from bytes.
    """
    def signature(k):
        row = reports[k]
        actual = row.get("orbit_execution") or {}
        group = groups.get(k)
        if (not group or not actual.get("cuda_library_sha256")
                or tuple(actual.get("devices") or ()) != tuple(group[1])
                or not actual.get("topspin_coordinates")
                or actual.get("orbit_storage_bits_per_state") is None
                or not _timed(row, stamps.get(k))):
            return None
        return (group[0], row.get("pilot_launch_mode"), row.get("layer_sizes"),
                *(actual.get(f) for f in ("cuda_library_sha256", "topspin_rank_layout",
                                          "topspin_coordinates", "rotation_direct_steps", "frontier_mode")))

    sig = signature(anchor)
    if not sig or target not in groups or groups[target][0] != sig[0]:
        return None
    def cuts(k):
        return tuple((reports[k].get("fixed_domain") or {}).get("owner_ends") or ())
    def bits(k):
        return reports[k]["orbit_execution"]["orbit_storage_bits_per_state"]
    peers = [k for k in reports if k != anchor and signature(k) == sig]
    scenarios = []
    for left in peers:
        if groups[left] != groups[anchor] or cuts(left) != cuts(anchor) or bits(left) == bits(anchor):
            continue
        for right in peers:
            if (groups[right] != groups[target] or cuts(right) != tuple(ends)
                    or sources.get(left, left) != sources.get(right, right) or bits(left) != bits(right)):
                continue
            case = _forecasts(anchor, left, right, reports, stamps, domain, budget)
            if case:
                scenarios.append(case)
    if not scenarios:
        return None
    cap, net = _price_interventions(scenarios, budget)
    return dict(model="MATCHED_PLACEMENT_RATIO", calibration="CONDITIONAL_ON_STORAGE_CONTEXT",
                support=scenarios, budget_seconds=cap, net_range_seconds=[min(net), max(net)],
                probe=min(net) > 0)


def depth_purchase(reports, stamps, eligible, fresh, budget, *, domain=None, launch_paths=None):
    """Can another nonproductive prefix pay before the next decision?

    All arms see the same labelled graph. A committed, nonempty input
    frontier must still be expanded. Neither growth nor filling the rank
    box is certain. Model speed only on *observed* arms, never the as yet
    unseen one. Give information the optimistic value of replacing all
    remaining timed work, including the replay, by a free kernel. The cost
    comparison is conditional on repeating the cheapest measured launch
    overhead. Also expose the zero-overhead sensitivity, not a hard bound.

    If this fails to pay even at the optimistic extreme for the committed
    frontier, promote the next intact experiment to a productive launch.
    It still competes, can provide deeper observations and can finish this
    very call. Never remove it, declare a winner or shorten the caller cap.
    """
    if not fresh:
        return None
    return _depth_decision(reports, stamps, eligible, fresh, budget, domain, launch_paths)


def replay_choice(reports, stamps, eligible, incumbent, budget, *, domain=None):
    """Price execution from scratch after a matched, non-retained prefix.

    The prefix wall includes its own dispatch and setup. Sunk experimental
    time is already absent from the remaining deadline. Preserve the
    incumbent on ties and when any required evidence is missing.
    """
    if incumbent not in eligible or not eligible:
        return None
    result = _depth_decision(reports, stamps, eligible, (), budget, domain, None)
    if not result:
        return None
    regrets = result["replay_regret_seconds"]
    selected = min(eligible, key=lambda key: (regrets[key], key != incumbent))
    return dict(selected=selected, prefix_leader=incumbent, replay_regret_seconds=regrets,
                replay_ranges_seconds=result["replay_ranges_seconds"],
                remaining_inputs=result["remaining_inputs"], remaining_layers=result["remaining_layers"],
                layer_model=result["layer_model"], remaining_layer_ceiling=result["remaining_layer_ceiling"],
                budget_seconds=budget, calibration="CONDITIONAL_WINDOW_REPLAY",
                model="MINIMAX_POSTERIOR_REPLAY_REGRET",
                prefix_wall_seconds={k: reports[k]["wall_seconds"] for k in eligible},
                input_cut=result["input_cut"], time_cut=result["time_cut"])


def _depth_decision(reports, stamps, eligible, fresh, budget, domain, launch_paths):
    if (not isfinite(budget) or budget <= 0 or not eligible or (fresh and len(eligible) < 2)
            or len(set(eligible)) != len(eligible)):
        return None
    rows = []
    for key in eligible:
        row, ts = reports.get(key), stamps.get(key)
        if not _timed(row, ts):
            return None
        sizes = row["layer_sizes"]
        if rows and sizes != rows[0][1]["layer_sizes"]:
            return None
        rows.append((key, row, ts))
    sizes = rows[0][1]["layer_sizes"]
    depth = len(sizes) - 1
    expanded, frontier = sum(sizes[:-1]), sizes[-1]
    if domain is not None and (type(domain) is not int or domain < expanded + frontier):
        return None
    # Prefix work is sunk, but the current frontier still needs expansion.
    # Only a proof for this graph, never a capacity estimate, fixes the
    # number of inputs to a full traversal. Depth extensions still have to pay
    # for themselves on their own shorter observation horizon.
    exact = None
    remaining_layers = None
    layer_ceiling = None
    for _, row, _ in rows:
        count = row.get("certified_reachable_states")
        if count is None:
            continue
        if (type(count) is not int or count < expanded + frontier
                or domain is not None and count > domain
                or exact is not None and count != exact):
            return None
        exact = count
        diameter = row.get("certified_diameter_bound")
        if diameter is not None:
            if type(diameter) is not int or diameter < depth + int(count > expanded+frontier):
                return None
            limit = diameter + 1 - depth
            layer_ceiling = limit if layer_ceiling is None else min(layer_ceiling, limit)
        layers = row.get("certified_layer_count")
        if layers is not None:
            if (type(layers) is not int or not 1 <= layers-depth <= count-expanded-frontier+1
                    or (layers == depth+1) != (count == expanded+frontier)
                    or remaining_layers is not None and layers-depth != remaining_layers):
                return None
            remaining_layers = layers-depth
    # A fully occupied certified rank space leaves no unseen vertex.
    # Collapse repeated, identical window forecasts to that exact case.
    if (exact if exact is not None else domain) == expanded + frontier:
        if remaining_layers not in (None, 1):
            return None
        exact, remaining_layers = domain, 1
    if remaining_layers is not None and layer_ceiling is not None and remaining_layers > layer_ceiling:
        return None
    remaining_inputs = None if exact is None else exact - expanded
    # Contrasts need two disjoint durations. Split each clock at its
    # closest observable exposure midpoint, shared by all alternatives.
    cuts = [i for i in range(1, depth) if all(t[0] < t[i] < t[-1] for _, _, t in rows)]
    if not cuts:
        return None
    cumulative = list(accumulate(sizes[:-1]))
    input_cut = min(cuts, key=lambda i: abs(2*cumulative[i-1]-expanded))
    time_cut = min(cuts, key=lambda i: abs(2*i-depth))
    work = cumulative[input_cut-1], expanded-cumulative[input_cut-1]
    wall = min(row["wall_seconds"] for _, row, _ in rows)
    startup = min(row["wall_seconds"] - (t[-1]-t[0]) for _, row, t in rows)
    paths = launch_paths or {}
    prices = {}
    for arm in fresh:
        path = paths.get(arm)
        peers = [row["wall_seconds"] for key, row, _ in rows
                 if path is not None and paths.get(key) == path]
        # No measured price for this launcher means no identified
        # opportunity cost. Do not transfer another launcher\'s rate.
        if paths and not peers:
            return None
        prices[arm] = min(peers) if peers else wall
    charge = fsum(prices.values())
    if fresh and not (0 < charge < budget and 0 <= startup <= wall):
        return None
    # Over an equal number of next commits, repeat the measured work
    # ratio. It is a scenario, not a claim that depth predicts progress.
    half = depth // 2
    former, latest = sum(sizes[-1-2*half:-1-half]), sum(sizes[-1-half:-1])
    growth = max(frontier, (latest*latest + former-1)//former)
    horizons = {"frontier": frontier, "growth": growth}
    # Bound even the speculative scenarios by proven reachable work.
    # The immediate frontier still prices the next observation alone.
    ceiling = exact if exact is not None else domain
    if ceiling is not None:
        horizons.update(growth=min(growth, ceiling-expanded), box=ceiling-expanded)
    def forecast(states, levels, *, detailed=False):
        # A serial layer clock and an input-rate clock bracket nonnegative
        # mixtures at unchanged pace. Refit both after the phase boundary.
        cases = {}
        for unit, cut, exposure, upcoming in (("input", input_cut, work, states),
                ("layer", time_cut, (time_cut, depth-time_cut), levels)):
            for policy, k in (("persist", 2), ("reset", 1)):
                losses = []
                for key, row, ts in rows:
                    first, last = ts[cut]-ts[0], ts[-1]-ts[cut]
                    rate_sum = last/exposure[-1]
                    if k == 2:
                        rate_sum += first/exposure[0]
                    try:
                        scale = rate_sum*upcoming
                    except OverflowError:
                        return None
                    if not (isfinite(scale) and scale > 0):
                        return None
                    # X | rate ~ Exp(rate), prior d(rate)/rate. The
                    # posterior predictive survival is (s/(s+x))**k.
                    # Integrate only to the time available after replay.
                    replay = row["wall_seconds"]
                    cap = max(0., budget-replay)
                    expected = scale*log1p(cap/scale) if k == 1 else cap*(scale/(scale+cap))
                    if not isfinite(expected):
                        return None
                    losses.append((min(budget, replay+expected), key))
                if detailed:
                    cases[unit+"_"+policy] = {key: loss for loss, key in losses}
                    continue
                best, key = min(losses, key=lambda x: x[0])
                cases[unit+"_"+policy] = dict(anchor=key, expected_seconds=best,
                    net_if_free_kernel=best-startup-charge, net_if_free_run=best-charge)
        return cases

    estimates = {}
    for name, states in horizons.items():
        cases = forecast(states, (states+frontier-1)//frontier)
        if cases is None:
            return None
        estimates[name] = cases
    # A breadth-only experiment has to repay its own wall. Even the
    # largest optimistic gain for the known work fails this test. If a
    # longer phase would reverse it, seek deeper evidence in the next
    # trial instead of assuming the unobserved tail is either full or empty.
    productive = max(v["net_if_free_kernel"] for v in estimates["frontier"].values()) <= 0
    replay_regret = {}
    replay_ranges = {}
    if productive or not fresh:
        from .pilot_value import _remaining_work_samples

        # Compare only observed production routes. Unknown programs have
        # no inferred speed. Normalize prior windows to today's frontier.
        # Each window has half+1 input layers, possibly shortened by the
        # domain ceiling. A layer cannot consume more inputs than remain.
        if remaining_layers is not None:
            trajectories = [forecast(remaining_inputs, remaining_layers, detailed=True)]
        elif remaining_inputs is None:
            paths_work = _remaining_work_samples(sizes, domain-expanded if domain else float("inf"))
            from .pilot_value import _layer_paths
            levels = _layer_paths(sizes, [row for _, row, _ in rows], paths_work,
                                  domain-expanded if domain else float("inf"))
            if not levels:
                return None
            if len(levels) == 1:
                levels *= len(paths_work)
            trajectories = [forecast(states, steps, detailed=True)
                            for states, steps in zip(paths_work.values(), levels, strict=True)]
        else:
            from .pilot_value import certified_input_layer_paths
            trajectories = [forecast(remaining_inputs, levels, detailed=True)
                            for levels in certified_input_layer_paths(sizes, remaining_inputs, layer_ceiling)]
        if not trajectories or any(sample is None for sample in trajectories):
            return None
        # Minimax regret over alternative conditional posterior means:
        # no invented odds for clock choice, change point or window reuse.
        replay_regret = dict.fromkeys(eligible, 0.)
        replay_ranges = {key: [budget, 0.] for key in eligible}
        for model in trajectories[-1]:
            mean = {key: fsum(sample[model][key] for sample in trajectories)/len(trajectories)
                    for key in eligible}
            for losses in (mean, trajectories[-1][model]):
                best = min(losses.values())
                for key, loss in losses.items():
                    replay_regret[key] = max(replay_regret[key], loss-best)
                    low, high = replay_ranges[key]
                    replay_ranges[key] = [min(low, loss), max(high, loss)]
    return dict(model="frontier_option_v1", calibration="UNVERIFIED", decision=(
                    "PRODUCTIVE_PROBE" if productive else "KEEP_SCREEN"),
                controls=list(eligible), fresh=list(fresh), input_cut=input_cut, time_cut=time_cut, block_work=list(work),
                input_scenarios=horizons, observed_setup_seconds=startup, price_seconds=charge,
                launch_prices=prices, launch_paths={k: paths.get(k) for k in fresh},
                budget_seconds=budget, forecasts=estimates, replay_regret_seconds=replay_regret,
                replay_ranges_seconds=replay_ranges, remaining_inputs=remaining_inputs,
                remaining_layers=remaining_layers, remaining_layer_ceiling=layer_ceiling,
                layer_model=("CERTIFIED_LAYERS" if remaining_layers is not None else
                             "WINDOW_RELATIVE_WIDTH" if exact is not None else "OBSERVED_WINDOW"))
