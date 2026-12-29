"""Finite joint scenarios for optional pilots after hard admission.

Columns are joint worlds, not independent samples for each implementation.
Each pilot partitions those worlds by the observation available to the
caller. Include noise in the worlds when measurements are not deterministic.
"""

from dataclasses import dataclass
from itertools import accumulate
from math import exp, expm1, fsum, isfinite, log1p


@dataclass(frozen=True)
class Probe:
    name: str
    outcomes: tuple
    seconds: tuple
    # Only an exact result satisfying the request can end a branch.
    reusable: tuple = ()


def posterior(prior, likelihood):
    """Condition once per observation. An unsupported outcome invalidates the model."""
    if any(not isfinite(p) or p < 0 for row in (prior, likelihood) for p in row):
        raise ValueError("INVALID_PILOT_WEIGHT")
    mass = tuple(p * q for p, q in zip(prior, likelihood, strict=True))
    total = fsum(mass)
    return tuple(p / total for p in mass) if total else None


def choose_probe(weights, losses, probes, budget, *, horizon=2):
    """Minimize expected remaining API seconds including pilot expenditure.

    A loss row describes an admissible execution strategy, potentially
    including recovery. Production time is not charged to the tuning clock.
    The budget must cover every live branch, including a conditional second
    measurement. The caller replans on actual observations.
    """
    n = len(weights)
    prior = posterior(weights, (1,) * n)
    if prior is None or not losses or horizon not in (1, 2):
        raise ValueError("INVALID_PILOT_SCENARIOS")
    if len({p.name for p in probes}) != len(probes):
        raise ValueError("DUPLICATE_PILOT")
    for row in (*losses.values(), *(p.seconds for p in probes)):
        if len(row) != n or any(not isfinite(x) or x < 0 for x in row):
            raise ValueError("INVALID_PILOT_SECONDS")
    for p in probes:
        if len(p.outcomes) != n or (p.reusable and len(p.reusable) != n):
            raise ValueError("INVALID_PILOT_OUTCOMES")

    def solve(ids, available, left, depth):
        mass = fsum(prior[i] for i in ids)

        def mean(row):
            return fsum(prior[i] * row[i] for i in ids) / mass

        stop = min(losses, key=lambda k: mean(losses[k]))
        base = best = mean(losses[stop])
        choice = None
        branches = {}
        if depth:
            perfect = fsum(prior[i] * min(row[i] for row in losses.values()) for i in ids) / mass
            # A reusable result can beat even the best production plan.
            floor = 0 if any(p.reusable and any(p.reusable[i] for i in ids) for p in available) else perfect
            for p in available:
                cost = mean(p.seconds)
                if cost + floor >= best or max(p.seconds[i] for i in ids) > left:
                    continue
                groups = {}
                for i in ids:
                    if not p.reusable or not p.reusable[i]:
                        groups.setdefault(p.outcomes[i], []).append(i)
                rest = tuple(other for other in available if other is not p)
                follow = {}
                for outcome, group in groups.items():
                    remaining = left - max(p.seconds[i] for i in group)
                    child = solve(group, rest, remaining, depth - 1)
                    cost += child["expected_seconds"] * fsum(prior[i] for i in group) / mass
                    follow[outcome] = child["probe"]
                if cost < best:
                    best, choice, branches = cost, p.name, follow
        return dict(probe=choice, stop_plan=stop, stop_seconds=base, expected_seconds=best,
                    net_seconds=base - best, next_probe=branches)

    return solve([i for i in range(n) if prior[i]], tuple(probes), budget, horizon)


def _ratio_integrals(count, scale, limit):
    """E[min(Y,limit)], P(Y<limit), E[Y; Y<limit] for one or two observations."""
    if limit <= 0.:
        return 0., 0., 0.
    p = limit / (scale + limit)
    if count == 1:
        spent = scale * log1p(limit / scale)
        return spent, p, max(0., spent - scale * p)
    if count != 2:
        raise ValueError("UNSUPPORTED_PAIRED_OBSERVATIONS")
    return scale * p, p * (2 - p), scale * p * p


def _replay_cost_basis(times, split, depth, work):
    """Fit seconds per parent and barrier under a nonnegative decomposition.

    Each block's mean cost per layer equals a + b*mean_width. If the
    two mean widths are indistinguishable, the pure barrier case is
    retained alongside the pure input model. Outside the positive cone
    use its nonnegative boundary, preserving the total elapsed time.
    """
    total = sum(times)
    slope = 0.
    if len(times) == 2:
        determinant = work[depth] * split - work[split] * depth
        if determinant:
            slope = (times[1] * split - times[0] * (depth - split)) / determinant
            slope = max(0., min(slope, total / work[depth]))
    return slope, max(0., total - slope * work[depth]) / depth


def certified_replay(sizes, depth, ceiling, leader, finalists, attempts, seconds, *, only=None):
    """Value a *decision* on a known layer curve, charging every fresh control.

    The unknown Y is the challenger/leader duration ratio for the new
    work. Conditional on it persisting, the selected suffix costs Y times
    the leader's. If it is transient noise the experiment loses its cost.
    This is a scheduling model. No full traversal speed is certified here.
    """
    from itertools import accumulate

    if not (leader in finalists and len(finalists) > 1 and 0 < depth < ceiling <= len(sizes)
            and isfinite(seconds) and seconds > 0):
        return None
    if any(type(size) is not int or size <= 0 for size in sizes):
        return None
    curve = (0, *accumulate(sizes))
    rows = {r["candidate"]: r for r in attempts if r["candidate"] in finalists}
    if set(rows) != set(finalists):
        return None
    for r in rows.values():
        native, wall = r.get("native_seconds"), r.get("wall_seconds")
        if (r.get("scope") != "MATCHED_PREFIX" or r.get("reason") != "PROFILE_LAYER_LIMIT"
                or any(r.get(k) for k in ("comparison_excluded", "reused_full_pilot",
                                          "external_trial_failure", "capacity_stop"))
                or tuple(r.get("layer_sizes") or ()) != tuple(sizes[:depth+1])
                or not all(type(v) in (float, int) and isfinite(v) and v > 0 for v in (native, wall))
                or native > wall or wall >= seconds):
            return None
    if fsum(r["wall_seconds"] for r in rows.values()) >= seconds:
        return None
    blocks = {k: r.get("matched_commit_blocks") for k, r in rows.items()}
    split = depth // 2
    if not all(t and len(t) == 2 and all(isfinite(x) and x > 0 for x in t)
               and sum(t) <= rows[k]["wall_seconds"] for k, t in blocks.items()):
        # Missing timestamps do not create a second observation. An
        # exact equal-work pair still gives one measured native ratio.
        blocks = {k: [r["native_seconds"]] for k, r in rows.items()}
    n = len(blocks[leader])
    scenarios = [("whole", 1, 0)] if n == 1 else [("pooled", 2, 0), ("reset", 1, split)]
    # A pure input model can greatly overprice an unvisited suffix if
    # most measured time was per-layer work. Also require the extension
    # to pay for itself under the fitted nonnegative cost decomposition.
    basis = {k: _replay_cost_basis(t, split, depth, curve) for k, t in blocks.items()}
    scenarios.append(("barrier_and_input", n, 0))
    base = rows[leader]
    future = curve[-1] - curve[depth]
    if future <= 0:
        return None
    charges = sum(r["wall_seconds"] for r in rows.values())
    best = None
    for target in range(depth + 1, ceiling + 1):
        more = curve[target] - curve[depth]
        if more <= 0:
            continue
        # Buy one complete comparison, using the same launch caps in
        # all scenarios. A relatively costly control can take more than
        # an equal share. Preserve the largest common slowdown factor.
        projected = {}
        for key, (slope, fixed) in basis.items():
            extensions = [more * slope + (target-depth) * fixed]
            extensions.extend(more * sum(blocks[key][-count:]) / (curve[depth]-curve[start])
                              for name, count, start in scenarios if name != "barrier_and_input")
            projected[key] = rows[key]["wall_seconds"] + max(extensions)
        total = fsum(projected.values())
        if total > seconds:
            break
        budgets = {key: seconds * (cost / total) for key, cost in projected.items()}
        for challenger in finalists:
            if leader == challenger or (only is not None and challenger != only):
                continue
            values = {}
            for name, count, start in scenarios:
                measured = curve[depth] - curve[start]
                if measured <= 0:
                    return None
                if name == "barrier_and_input":
                    extension = {k: more * b + (target-depth) * a for k, (b, a) in basis.items()}
                    marginal, barrier = basis[leader]
                    tail = future * marginal + (len(sizes)-depth) * barrier
                else:
                    pace = {k: sum(t[-count:]) / measured for k, t in blocks.items()}
                    extension = {k: more * rate for k, rate in pace.items()}
                    tail = future * pace[leader]
                # Jeffreys scale prior over the positive relative duration,
                # exactly as for rank_challengers. Integrate time up to
                # cancellation. A switch must pay for production setup
                # over the certified suffix, not just win the added tile.
                scale = sum(b / a for b, a in zip(blocks[challenger][-count:], blocks[leader][-count:]))
                trial = extension[leader]
                delta = base["wall_seconds"] - rows[challenger]["wall_seconds"]
                if not all(isfinite(x) and x > 0 for x in (trial, tail, scale)):
                    return None
                cap = (budgets[challenger] - rows[challenger]["wall_seconds"]) / trial
                spent, _, _ = _ratio_integrals(count, scale, cap)
                # Charge the whole replay even when an aligned heavy
                # window would distinguish only the new expansions.
                _, wins, moment = _ratio_integrals(count, scale, min(cap, 1 + delta / tail))
                # Value one named challenger without assuming independence
                # between alternatives. The rest of the cohort, including
                # the leader, is charged at the scenario's own observed pace.
                gain = (delta + tail) * wins - tail * moment
                charge = charges + spent * trial + sum(extension[k] for k in rows if k != challenger)
                if not (isfinite(gain) and isfinite(charge)):
                    return None
                values[name] = dict(gain_seconds=gain, charged_seconds=charge, net_seconds=gain-charge)
            if len(values) != len(scenarios):
                continue
            score = min(v["net_seconds"] for v in values.values())
            # Equal value keeps the earlier (smaller) depth.
            if best is None or score > best["net_seconds"]:
                best = dict(depth=target, expanded_inputs=more, challenger=challenger, net_seconds=score,
                            scenarios=values, remaining_inputs=future, replay_wall_seconds=charges,
                            launch_budgets=budgets, projected_wall_seconds=projected)
    if best is None:
        return dict(probe=False, reason="CONTROL_REPLAY_OUTSIDE_BUDGET")
    return dict(best, probe=best["net_seconds"] > 0,
                reason="POSITIVE_REPLAY_VALUE" if best["net_seconds"] > 0 else "REPLAY_NOT_ECONOMIC",
                model="certified_suffix_ratio_v2", calibration="UNVERIFIED")


def _remaining_work_samples(sizes, ceiling, layer_cap=None):
    """Replay observed frontier paths, normalized to today's pending wave.

    Use the same half-prefix transition span as the timing model. Under
    exchangeable window origins the Bayesian bootstrap predictive mean
    assigns each observed path equal mass. Overlap is not independent
    evidence: make no confidence claim and also price a recent-only reset.
    No unseen continuation beyond the window is credited. Clip each path
    before pricing, not the mean after pricing.
    """
    span = (len(sizes) - 1) // 2
    if layer_cap is not None:
        # One expansion is already committed to the pending frontier.
        # Rebuild shorter observed windows, never retain inputs from
        # layers ruled out by a graph certificate.
        span = min(span, layer_cap - 1)
    total = sum(sizes[:span + 1])
    paths = {}
    for i in range(len(sizes) - span):
        if i:
            total += sizes[i + span] - sizes[i - 1]
        if sizes[i] <= 0:
            continue
        paths[f"path_{i}"] = min(ceiling, sizes[-1] * total / sizes[i])
    return paths


def _remaining_layer_limits(depth, proofs):
    level_cap = exact_levels = None
    for proof in proofs:
        diameter = proof.get("certified_diameter_bound")
        count = proof.get("certified_layer_count")
        if diameter is not None:
            if type(diameter) is not int or diameter < depth:
                return None
            cap = diameter + 1 - depth
            level_cap = cap if level_cap is None else min(level_cap, cap)
        if count is not None:
            if type(count) is not int or count <= depth or exact_levels not in (None, count-depth):
                return None
            exact_levels = count-depth
    if exact_levels is not None and level_cap is not None and exact_levels > level_cap:
        return None
    return level_cap, exact_levels


def production_work_samples(sizes, domain, ceiling, rows):
    """Remaining inputs for a full replay, separate from the trial length.

    A reachable-size proof applies to the graph, including a different
    physical layout. Never clip a proof to a speculative growth scenario.
    Incompatible evidence cannot justify a purchase.
    """
    rows = tuple(rows)
    limits = _remaining_layer_limits(len(sizes) - 1, rows)
    if limits is None:
        return {}
    cap, levels = limits
    minimum = sizes[-1] + (levels - 1 if levels is not None else 0)
    if domain is not None and domain < sum(sizes[:-1]) + minimum:
        return {}
    exact = None
    for row in rows:
        count = row.get("certified_reachable_states")
        if count is None:
            continue
        if (type(count) is not int or count < sum(sizes)
                or domain is not None and count > domain
                or exact is not None and exact != count):
            return {}
        exact = count
    if exact is not None:
        inputs = exact - sum(sizes[:-1])
        if inputs < minimum or ((levels or cap) == 1 and inputs != sizes[-1]):
            return {}
        return {"path_certified": inputs}
    if (levels or cap) == 1 or domain == sum(sizes):
        return {"path_certified": sizes[-1]}
    paths = _remaining_work_samples(sizes, ceiling, levels or cap)
    return {k: max(minimum, n) for k, n in paths.items()}


def certified_input_layer_paths(sizes, remaining_inputs, layer_ceiling):
    """Project commits from certified inputs using observed relative widths.

    The pending layer is known. Each window estimates the mean width
    after that layer relative to its first width. No timing transfer.
    """
    half = (len(sizes)-1) // 2
    frontier = sizes[-1]
    unseen = remaining_inputs - frontier
    width_sum = sum(sizes[1:half+1])
    for i in range(len(sizes)-half):
        if i:
            width_sum += sizes[i+half] - sizes[i]
        denominator = frontier * width_sum
        tail = (unseen * half * sizes[i] + denominator - 1) // denominator
        levels = 1 + min(unseen, tail)
        yield min(levels, layer_ceiling) if layer_ceiling is not None else levels


def _layer_paths(matched, proofs, paths, ceiling):
    """Use identical graph evidence for queue ordering and wave purchase."""
    mid = (len(matched) - 1) // 2
    depth = len(matched) - 1
    limits = _remaining_layer_limits(depth, proofs)
    if limits is None:
        return None
    level_cap, exact_levels = limits
    if "path_certified" in paths:
        ceiling = paths["path_certified"]
    if isfinite(ceiling):
        upper = ceiling - matched[-1] + 1
        level_cap = upper if level_cap is None else min(level_cap, upper)
    if exact_levels is not None:
        if (level_cap is not None and exact_levels > level_cap
                or "path_certified" in paths and (exact_levels == 1) != (ceiling == matched[-1])):
            return None
        levels = [exact_levels]
    elif "path_certified" in paths:
        if ceiling > matched[-1] and level_cap == 1:
            return None
        # With no unseen state there is one trajectory regardless of
        # how many historical windows could repeat it.
        levels = ([1] if ceiling == matched[-1] else
                  list(certified_input_layer_paths(matched, ceiling, level_cap)))
    else:
        # The pending frontier consumes one whole expansion. Each
        # additional nonempty layer needs at least one NEW input.
        # For fractional window forecasts the same affine bound holds
        # in expectation. Keep the subtraction before the addition.
        levels = [min(mid + 1, 1 + max(0, n - matched[-1]), level_cap or mid + 1)
                  for n in paths.values()]
    return levels


def _work_decision(row, paths):
    values = [row["net_seconds"][k] for k in paths]
    row["work_models"] = dict(exchangeable=fsum(values)/len(values), recent=values[-1])
    row["decision_seconds"] = min(row["work_models"].values())
    return row["decision_seconds"]


def next_wave_value(rows, leader, challenger, sizes, domain, seconds, timing):
    """Value a single committed block when only its input frontier is known.

    Use a fixed production horizon independent of the experiment. Report
    both an immediate collapse and continuation of measured block growth.
    The latter is a scenario, not an estimate of orbit cardinality.
    """
    depth = len(sizes) - 1
    half = depth // 2
    if half < 1 or not isfinite(seconds) or seconds <= 0:
        return None
    earlier = sum(sizes[-1-2*half:-1-half])
    later = sum(sizes[-1-half:-1])
    wave = sizes[-1]
    if min(earlier, later, wave) <= 0:
        return None
    horizon = max(wave, later * later / earlier)
    if domain is not None:
        if domain < sum(sizes):
            return None
        horizon = min(horizon, domain - sum(sizes[:-1]))
    for row in rows.values():
        blocks = row.get("matched_commit_blocks")
        if (row.get("scope") != "MATCHED_PREFIX" or row.get("layer_sizes") != sizes
                or row.get("reason") != "PROFILE_LAYER_LIMIT"
                or any(row.get(k) for k in ("admission", "comparison_excluded", "capacity_stop",
                                             "reused_full_pilot", "external_trial_failure"))
                or not blocks or len(blocks) != 2 or not all(isfinite(x) and x > 0 for x in blocks)
                or not row.get("native_seconds") or not row.get("wall_seconds")
                or not sum(blocks) <= row["native_seconds"] <= row["wall_seconds"] < seconds):
            return None
    paths = production_work_samples(sizes, domain, horizon, rows.values())
    if not paths:
        return None
    anchor, rival = rows[leader], rows[challenger]
    if timing not in ("native_seconds", "commit_seconds"):
        return None
    if not all(row.get(timing) and isfinite(row[timing]) and row[timing] > 0 for row in rows.values()):
        return None
    ceiling = domain - sum(sizes[:-1]) if domain is not None else float("inf")
    levels = _layer_paths(sizes, rows.values(), paths, ceiling)
    if not levels:
        return None
    # A fixed input count can have several possible layer counts, or
    # vice versa. Otherwise both forecasts use the same window origins.
    count = max(len(paths), len(levels))
    inputs = list(paths.values())
    if len(inputs) == 1:
        inputs *= count
    if len(levels) == 1:
        levels *= count
    keys = list(paths) if len(paths) == count else [f"trajectory_{i}" for i in range(count)]
    curve = (0, *accumulate(sizes))
    basis = {k: _replay_cost_basis(row["matched_commit_blocks"], half, depth, curve)
             for k, row in rows.items()}
    overhead_delta = anchor["wall_seconds"] - rival["wall_seconds"]
    costs = fsum(r["wall_seconds"] for r in rows.values())
    # Reserve each mandatory replay once at its own observed price.
    # One schedule must be feasible under both modeled timing regimes.
    budgets = {}
    for k, row in rows.items():
        if k == challenger:
            continue
        first, last = row["matched_commit_blocks"]
        extension_cost = wave * max((first + last) / sum(sizes[:-1]), last / sum(sizes[depth//2:-1]))
        marginal, barrier = basis[k]
        budgets[k] = row["wall_seconds"] + max(extension_cost, wave * marginal + barrier)
    slot = seconds - fsum(budgets.values())
    if slot <= rival["wall_seconds"]:
        return None
    budgets[challenger] = slot
    scenarios = {}
    for model, n, start in (("pooled", 2, 0), ("reset", 1, half), ("barrier_and_input", 2, 0)):
        if model == "barrier_and_input":
            extension = {k: wave * slope + fixed for k, (slope, fixed) in basis.items()}
            marginal, barrier = basis[leader]
        else:
            parents = sum(sizes[start:-1])
            extension = {k: wave * sum(v["matched_commit_blocks"][-n:]) / parents
                         for k, v in rows.items()}
            marginal, barrier = extension[leader] / wave, 0.
        scale = fsum(y/x for x, y in zip(anchor["matched_commit_blocks"][-n:],
                                         rival["matched_commit_blocks"][-n:]))
        w = extension[leader]
        cap = (slot - rival["wall_seconds"]) / w
        # A censored observation pays the slot and cannot replace a result.
        spent, _, _ = _ratio_integrals(n, scale, cap)
        charge = costs + w * spent + fsum(t for k, t in extension.items() if k != challenger)
        # A fresh pass pays its entire prefix. Conditional on observing
        # relative duration y the posterior mean is (scale+y)/n. Choose
        # one switch threshold before learning which trajectory occurs.
        durations = [marginal * work + barrier * steps
                     for work, steps in zip(inputs, levels, strict=True)]
        horizons = (fsum(durations) / len(durations), durations[-1])
        cutoff = min(cap, *(n * (1 + overhead_delta / tail) - scale for tail in horizons))
        _, switch, moment = _ratio_integrals(n, scale, cutoff)
        net = {}
        tails = dict(collapse=w, growth=marginal * horizon + barrier * min(half + 1, 1 + (horizon - wave)))
        tails.update(zip(keys, durations, strict=True))
        for case, tail in tails.items():
            gain = switch * (overhead_delta + tail * (1 - scale/n)) - tail * moment/n
            net[case] = gain - charge
        if not all(isfinite(x) for x in net.values()):
            return None
        scenarios[model] = dict(net_seconds=net, expected_charge_seconds=charge,
                                switch_probability=switch)
    return dict(model="ONE_COMMITTED_WAVE", calibration="CONDITIONAL_WINDOW_REPLAY", work_samples=paths,
                trajectory_keys=keys, remaining_layers=levels, depth=depth+1, launch_budgets=budgets, timing_basis=timing, projected_remaining_inputs=paths.get('path_certified', horizon), scenarios=scenarios,
                net_seconds=min(_work_decision(s, keys) for s in scenarios.values()))


def _challenger_value(count, total, work, replay, incumbent, cap, *, probe_work=None):
    """Expected gain from one more matched block after paying for prefix replay.

    Model a positive relative duration Y by an exponential given its rate.
    With only a mean constraint this maximizes entropy on positive durations.
    The scale-invariant prior d(rate)/rate gives Gamma(count, rate=total)
    after the paired observations. Use either the last block or both.
    """
    # Predictive survival is (total / (total + y)) ** count. Integrate
    # survival up to the timeout, so the censored branch pays the full cap.
    # The observation spans the next frontier. Production can span many
    # more frontiers. Its uncertain duration must not affect censoring.
    trial = work if probe_work is None else probe_work
    deadline = (cap - replay) / trial
    spent, _, _ = _ratio_integrals(count, total, deadline)
    charge = min(cap, replay + trial * spent)

    # Only a completed measurement can change the incumbent. After y the
    # posterior mean relative duration for production is (total+y)/count.
    # The reset model has no finite predictive mean *before* observing y.
    # We need only a bounded probe cost and the mean after an actual commit.
    available = incumbent - replay + work
    cutoff = min(deadline, count * available / work - total)
    if cutoff <= 0:
        return -charge
    # Integrate gain on 0 < Y < cutoff. This prices the choice conditioned
    # on the observed duration rather than on the unobservable true rate.
    _, probability, moment = _ratio_integrals(count, total, cutoff)
    gain = probability * (available - work * total / count) - work * moment / count
    return max(0., gain) - charge


def prefix_information_ceiling(rows, winner, cohort, sizes, domain, *, max_levels=None):
    """Optimistic perfect-information value under paired_rate_v3.

    Conditional on the leader's pace and stable prefix prices, even an
    oracle can only save the best prefix difference plus the best suffix
    improvement. Bound the maximum by a sum of positive parts, requiring
    no independence between contenders. Never infer a reachable orbit
    or the probability of a regime change from an encoding domain.
    """
    d = len(sizes) - 1
    if (type(domain) is not int or domain < sum(sizes) or d < 2
            or winner not in cohort or len(cohort) < 2):
        return None
    blocks = {}
    for key in cohort:
        row = rows.get(key) or {}
        pair = row.get("matched_commit_blocks")
        if (not pair or len(pair) != 2 or not all(isfinite(t) and t > 0 for t in pair)
                or sum(pair) > row["wall_seconds"]):
            return None
        blocks[key] = pair
    first, last = blocks[winner]
    pending = domain - sum(sizes[:-1])
    levels = domain - sum(sizes) + 1
    if max_levels is not None:
        levels = min(levels, max_levels)
    mid = d // 2
    try:
        pooled = (first + last) * max(pending / sum(sizes[:-1]), levels / d)
        reset = last * max(pending / sum(sizes[mid:-1]), levels / (d - mid))
    except OverflowError:
        return None
    if not isfinite(pooled + reset):
        return None

    # For relative rate L ~ Gamma(n, rate=s), the fractional gain is
    # (1-1/L)+. Conditional on L>1, concavity gives an upper bound at
    # E[L | L>1]. For n=1,2 the survival and residual mean are analytic.
    gains = {}
    for key, (a, b) in blocks.items():
        if key == winner:
            continue
        late = b / last
        both = a / first + late
        if not isfinite(both):
            return None
        gains[key] = dict(
            pooled=exp(-both) * (1 + both) * ((both + 2) / (both + 1)) /
                   (both + (both + 2) / (both + 1)),
            reset=exp(-late) / (1 + late))
    prefix = rows[winner]["wall_seconds"] - min(rows[k]["wall_seconds"] for k in cohort)
    values = {mode: prefix + suffix * min(1., fsum(g[mode] for g in gains.values()))
              for mode, suffix in (("pooled", pooled), ("reset", reset))}
    return dict(model="paired_rate_v3", calibration="UNVERIFIED",
                fractional_gain_ceiling=gains, oracle_seconds=values, remaining_layer_ceiling=levels,
                optimistic_seconds=max(values.values()))


def rank_challengers(rows, winner, ordered, matched, budget, *, domain=None):
    """Price optional same-work comparisons. Mandatory controls are scheduled separately."""
    if not matched or len(matched) < 3 or matched[-1] <= 0 or budget <= 0:
        return {}

    def usable(row):
        blocks = row.get("matched_commit_blocks")
        wall = row.get("wall_seconds")
        # A time limit still supplies valid completed layers to the ordinary
        # comparison. Its wall time also includes an unknown partial layer.
        # Likewise the cost of a longer, trimmed pilot is not a replay price.
        return (row.get("scope") == "MATCHED_PREFIX"
                and row.get("reason") in ("PROFILE_LAYER_LIMIT", "LAYER_CAPACITY_LIMIT")
                and row.get("layer_sizes") == matched
                and not any(row.get(k) for k in ("comparison_excluded", "capacity_stop",
                                                  "external_trial_failure", "admission", "reused_full_pilot"))
                and blocks and len(blocks) == 2 and all(isfinite(t) and t > 0 for t in blocks)
                and wall and isfinite(wall) and sum(blocks) <= wall < budget)

    rows = tuple(rows)
    arms = {row["candidate"]: row for row in rows if usable(row)}
    anchor = arms.get(winner)
    if not anchor:
        return {}
    first, last = anchor["matched_commit_blocks"]
    mid = (len(matched) - 1) // 2
    earlier = sum(matched[:mid])
    later = sum(matched[mid:-1])
    if not earlier or not later:
        return {}
    # Price the marginal next wave before choosing a cohort. The actual
    # extension is priced again at its chosen depth with controls included.
    # A domain is an upper bound only. With no bound, use the finite
    # observed paths as-is. Average work BEFORE taking the switch option:
    # a future timing observation does not reveal the future graph.
    if type(domain) is int and domain < sum(matched):
        return {}
    ceiling = domain - sum(matched[:-1]) if type(domain) is int else float("inf")
    # A timed-out or unaffordable arm cannot supply a price. A graph
    # certificate from the same committed prefix remains valid.
    proofs = [row for row in rows if row.get("layer_sizes") == matched]
    paths = production_work_samples(matched, domain, ceiling, proofs)
    if not paths:
        return {}
    levels = _layer_paths(matched, proofs, paths, ceiling)
    if not levels:
        return {}
    depth = len(matched) - 1
    if "path_certified" in paths:
        ceiling = paths["path_certified"]
    layers = dict(exchangeable=fsum(levels) / len(levels), recent=levels[-1])
    inputs = dict(exchangeable=fsum(paths.values()) / len(paths), recent=next(reversed(paths.values())))
    trial = last * matched[-1] / later
    blocks = ceiling / later if isfinite(ceiling) else None
    scores = {}
    for key in ordered:
        row = arms.get(key)
        if not row or key == winner:
            continue
        a, b = row["matched_commit_blocks"]
        wall = row["wall_seconds"]
        before, now = a / first, b / last
        if not (0 < now and 0 < before and isfinite(before + now)):
            continue
        # Both scenarios use each included observation once. The phase
        # reset discards the early block. Neither needs a fixed noise scale.
        scenarios = ((2, before + now), (1, now))
        net = [_challenger_value(count, total, last * work / later, wall,
                                 anchor["wall_seconds"], budget, probe_work=trial)
               for count, total in scenarios for work in inputs.values()]
        # Compare the same observed ratios when elapsed time is driven
        # by barriers. A trial buys one expansion, independently of width.
        per_layer = last / (depth - mid)
        net.extend(_challenger_value(count, total, per_layer * steps, wall,
                                     anchor["wall_seconds"], budget, probe_work=per_layer)
                   for count, total in scenarios for steps in layers.values())
        if not all(isfinite(value) for value in net):
            continue
        # Even a free suffix and a separate choice for the prefix must
        # cover the replay. This veto uses no posterior odds. The leader's
        # extrapolated cost is conditional on the observed rate persisting.
        optimistic = None
        if blocks is not None:
            optimistic = max(0., anchor["wall_seconds"] - wall) + blocks * last - wall
        reversal = before > 1 > now
        # Gamma survival at rate 1 is the probability of a faster mean.
        wins = [exp(-total) * (1 + total) if count == 2 else exp(-total)
                for count, total in scenarios]
        scores[key] = dict(launch_seconds=wall, net_seconds=net, full_domain_net_seconds=optimistic,
                           probe_inputs=matched[-1], probe_anchor_seconds=trial, remaining_inputs=inputs,
                           remaining_layers=layers, probe_barrier_seconds=per_layer,
                           clock_order=["input", "layer"],
                           late_reversal=reversal, win_probability=wins, block_ratios=[before, now],
                           defer=not reversal and optimistic is not None and max(*net, optimistic) <= 0)
    return scores


@dataclass(frozen=True)
class _Pace:
    """Posterior for a shared rate and the costs of two future blocks.

    A normalized block duration has maximum-entropy exponential law when
    only its positive mean is specified. Under d(rate)/rate the observed
    durations give Gamma(k, rate=sum(duration/exposure)). Here a and b
    are that sum times the exposures of the next expansion and the rest.
    Conditional on the common rate the two draws are independent. They
    are dependent after marginalization. Both phases retain full support.
    """

    k: int
    a: float
    b: float
    basis: str

    def success(self, budget):
        # Integral over X+Y <= budget. The two posterior shapes correspond
        # to the latest block alone and the two disjoint blocks together.
        if budget <= 0:
            return 0.
        u, v = budget / (budget + self.a), budget / (budget + self.b)
        return u * v if self.k == 1 else u * v * (3 - u - v)

    def gain_through(self, cut, budget, saving):
        """Net seconds when we continue only if X <= cut, including X itself."""
        if cut >= budget:
            p = self.success(budget)
            return p * saving - (1 - p) * budget
        # X has survival (a/(a+x))^k. Charge min(X,budget) on stopped paths.
        a, b = self.a, self.b
        p = cut / (a + cut)
        if self.k == 1:
            stopped = cut * (1 - p) + a * log1p((budget - cut) / (a + cut))
        else:
            stopped = cut * (1 - p) ** 2 + a * (1 - p) * ((budget - cut) / (a + budget))
            p *= 2 - p
        # P(X <= cut, X+Y > budget) from integrating the joint law.
        left = b / (b + budget)
        right = 1 / (1 + cut / a + (budget - cut) / b)
        miss = (cut / a) * left * right
        if self.k == 2:
            miss *= left + right
        return saving * p - (saving + budget) * miss - stopped

    def continue_interval(self, budget, saving):
        """After observing x, continue iff its posterior expected saving is positive.

        The new Gamma shape is k+1 and the suffix scale is b*(1+x/a).
        Stopping now loses x. Relative to that, a success pays saving+x
        and a timeout loses budget-x. Removing the common positive factor
        gives a concave sign test. Find the interval to floating-point
        resolution, without a probability threshold or a duration grid.
        """
        total = saving + budget
        k = self.k + 1

        def margin(x):
            q = (saving + x) / total
            return total * fsum(q ** (j / k) for j in range(1, k + 1)) - self.b * (1 + x / self.a)

        def rising(x):
            q = (saving + x) / total
            return fsum((j / k) * q ** (j / k - 1) for j in range(1, k + 1)) > self.b / self.a

        # Only the positive interval matters. Avoid finding the maximum
        # when either endpoint is already strictly profitable.
        start, end = margin(0.), margin(budget)
        if start > 0:
            peak = 0.
        elif end > 0:
            peak = budget
        else:
            peak = _boundary(0., budget, rising)[0]
            if margin(peak) <= 0:
                return None
        low = 0. if start > 0 else _boundary(0., peak, lambda x: margin(x) <= 0)[1]
        high = budget if end > 0 else _boundary(peak, budget, lambda x: margin(x) > 0)[0]
        return (low, high) if low < high else None


def _boundary(low, high, lower):
    """Bracket one sign change or return a boundary endpoint."""
    while True:
        middle = low + (high - low) / 2
        if not low < middle < high:
            return low, high
        if lower(middle):
            low = middle
        else:
            high = middle


def _observed_paces(sizes, stamps, domain, wall, *, allow_last=False):
    """Use only committed input work. No likelihood for an unfinished layer."""
    if (not isinstance(sizes, (tuple, list)) or not isinstance(stamps, (tuple, list))
            or len(stamps) != len(sizes) or len(sizes) < 3
            or any(type(n) is not int or n <= 0 for n in sizes)
            or type(domain) is not int or sum(sizes) > domain or (not allow_last and sum(sizes) == domain)
            or not all(type(t) in (int, float) and isfinite(t) and t >= 0 for t in stamps)
            or any(a > b for a, b in zip(stamps, stamps[1:]))
            or not isfinite(wall) or not 0 < stamps[-1] - stamps[0] <= wall):
        return None
    # Two disjoint blocks are the minimum to contrast persistence and a
    # change of pace. Split at the nearest work midpoint with two timings.
    expanded = sum(sizes[:-1])
    prior = 0
    split = None
    for i, size in enumerate(sizes[:-2], 1):
        prior += size
        if stamps[0] < stamps[i] < stamps[-1]:
            candidate = (abs(2 * prior - expanded), i, prior)
            if split is None or candidate < split:
                split = candidate
    if split is None:
        return None
    _, i, first = split
    rows = (first, expanded - first)
    layers = (i, len(sizes) - 1 - i)
    times = (stamps[i] - stamps[0], stamps[-1] - stamps[i])
    # Fixed layer cost and cost per input state are distinct hypotheses.
    # The former holds the current frontier size constant for the suffix.
    # The address space is a work scenario, never a completion certificate.
    frontier = sizes[-1]
    rest = domain - expanded - frontier
    paces = []
    for name, work, current, suffix in (
        ("input_states", rows, frontier, rest),
        ("layer_plateau", layers, 1, (rest + frontier - 1) // frontier),
    ):
        early, late = (t / n for t, n in zip(times, work))
        for count, rate_sum in ((1, late), (2, early + late)):
            a, b = rate_sum * current, rate_sum * suffix
            if not (a > 0 and (b > 0 or (allow_last and rest == 0)) and isfinite(a + b)):
                return None
            paces.append(_Pace(count, a, b, name))
    return paces, dict(block_states=rows, block_layers=layers, block_seconds=times,
                       expanded=expanded, frontier=frontier, domain=domain)


def matched_rate_evidence(sizes, before, after):
    """Compare predictive truncated time at any common positive horizon.

    Two disjoint equal-work-across-arms blocks give scale posteriors for
    the rate under d(rate)/rate. At equal sample count k, a smaller scale
    s gives strictly smaller predictive survival (s/(s+y))**k for all y>0.
    This orders expected capped loss without odds for persistence vs reset
    or assuming an unbounded mean exists. Split once on a shared commit.
    """
    if not before or not after or len(before) != len(sizes) or len(after) != len(sizes):
        return None
    total = sum(sizes[:-1])
    first, split = 0, None
    for i, rows in enumerate(sizes[:-2], 1):
        first += rows
        if all(t[0] < t[i] < t[-1] for t in (before, after)):
            split = min(split or (total, i, first), (abs(2 * first - total), i, first))
    if split is None:
        return None
    _, i, first = split
    work = total - first
    def scales(t):
        early, late = (t[i] - t[0]) / first, (t[-1] - t[i]) / work
        return dict(pooled=early + late, reset=late)
    a, b = scales(before), scales(after)
    return dict(shared_split=i, expanded_inputs=[first, work], before=a, after=b,
                improves=all(b[k] < a[k] for k in a))


def ownership_probe_value(observations, domain, budget, *, proofs=(), eligible=None):
    """Value a previously unmeasured owner map on the current execution.

    Each entry is (key, sizes, commit stamps, wall) from this hardware and
    graph. Treat wall minus expansion as a separate fixed replay charge.
    The model is conditional on exchangeable effective times among these
    owner maps. It estimates the value of a trial, never a winner.
    """
    if not observations or not isfinite(budget) or budget <= 0:
        return None
    sizes = observations[0][1]
    if not sizes or any(other != sizes for _, other, _, _ in observations):
        return None
    if type(domain) is not int or domain < sum(sizes):
        return None
    if domain == sum(sizes):
        return dict(probe=False, reason="DOMAIN_ALREADY_COVERED")
    data = []
    for key, _, stamps, wall in observations:
        if type(wall) not in (int, float) or not isfinite(wall) or wall <= 0:
            return None
        obs = _observed_paces(sizes, stamps, domain, wall)
        if not obs:
            return None
        data.append((key, stamps, wall, wall - (stamps[-1] - stamps[0])))
    # Use the same split across every map. Zero-duration blocks cannot
    # support the positive timing likelihood, even at very high throughput.
    expanded = sum(sizes[:-1])
    splits = [(abs(expanded - 2 * work), i, work)
              for i, work in enumerate(accumulate(sizes[:-2]), 1)
              if all(t[0] < t[i] < t[-1] for _, t, _, _ in data)]
    if not splits:
        return None
    _, split, left = min(splits)
    right = expanded - left
    half = (len(sizes) - 1) // 2
    earlier = sum(sizes[-1-2*half:-1-half])
    later = sum(sizes[-1-half:-1])
    horizons = dict(frontier=sizes[-1], growth=min(domain - expanded,
                    max(sizes[-1], later * later / earlier)), full_box=domain - expanded)
    paths = production_work_samples(sizes, domain, horizons["growth"], proofs)
    if not paths:
        return None
    horizons.update(paths)
    # Use the largest observed setup/return overhead. Actual complete
    # launch costs include native admission and returning the committed data.
    overhead = max(setup for _, _, _, setup in data)
    result = dict(observations=[v[0] for v in data], expanded=expanded, split=split,
                  remaining_states=horizons, overhead_seconds=overhead, hard_seconds=budget,
                  model="OWNER_MAP_PREDICTIVE_V2", calibration="CONDITIONAL_EXCHANGEABILITY")
    if overhead >= budget:
        return dict(result, probe=False, reason="NO_TIME_AFTER_OBSERVED_OVERHEAD")
    limit = (budget - overhead) / expanded
    # A placement decision precedes both the future frontier and the
    # choice of timing model. Costs are affine in remaining work, so the
    # mean of each predictive work model suffices for a fixed action.
    work_models = (fsum(paths.values()) / len(paths), next(reversed(paths.values())))
    models = {}
    for name, reset in (("pooled", False), ("reset", True)):
        rates = []
        for key, t, wall, _ in data:
            early, late = (t[split] - t[0]) / left, (t[-1] - t[split]) / right
            rates.append((wall, late if reset else (t[-1] - t[0]) / expanded,
                          (late,) if reset else (early, late)))
        models[name] = rates
    # No odds between models. Pick one measured fallback minimizing the
    # largest expected regret. The challenger must clear one observable
    # pace cutoff across these same models, including its production replay.
    forecasts = [(n, [wall + pace * n for wall, pace, _ in rates])
                 for rates in models.values() for n in work_models]
    # A valid but losing timing still informs the predictive scale and
    # overhead. Only production-eligible observations define the fallback
    # and the opportunity cost of choosing that fallback.
    actions = [i for i, row in enumerate(data) if eligible is None or row[0] in eligible]
    if not actions:
        return None
    result["eligible_incumbents"] = [data[i][0] for i in actions]
    minima = [min(costs[i] for i in actions) for _, costs in forecasts]
    def regret(i):
        return max(costs[i] - best for (_, costs), best in zip(forecasts, minima))
    chosen = min(actions, key=regret)
    cap = max(0., min(limit, *((costs[chosen] - overhead) / (expanded + n)
                              for n, costs in forecasts)))
    result.update(incumbent=data[chosen][0], incumbent_max_regret_seconds=regret(chosen),
                  switch_pace_cutoff=cap,
                  replay_comparisons=[dict(model=name, remaining=n, incumbent_seconds=costs[chosen])
                                      for name, (n, costs) in zip(
                                          (name for name in models for _ in work_models), forecasts, strict=True)])
    details = {}
    for name, rates in models.items():
        samples = [v for _, _, block in rates for v in block]
        k, scale = len(samples), fsum(samples)

        # d(lambda)/lambda and positive exponential times give posterior
        # Gamma(k, scale) in rate parametrization. Predictive survival at
        # x is (scale/(scale+x))**k. Integrate only to the wall deadline.
        def truncated(x):
            t = log1p(x / scale)
            if k == 1:
                return scale * t
            return -scale * expm1(-(k - 1) * t) / (k - 1)

        cost = min(budget, overhead + expanded * truncated(limit))
        probability = -expm1(-k * log1p(cap / scale))
        # E[X 1{X <= cap}]. A single switch policy applies even on a
        # realized path where the chosen alternative turns out slower.
        moment = truncated(cap) - cap * (1 - probability)
        wall, pace, _ = rates[chosen]
        net, improve = {}, {}
        for case, remaining in horizons.items():
            gain = ((wall + pace * remaining - overhead) * probability
                    - (expanded + remaining) * moment)
            net[case] = gain - cost
            beneficial = max(0., (wall + pace * remaining - overhead) / (expanded + remaining))
            improve[case] = -expm1(-k * log1p(min(cap, beneficial) / scale))
        details[name] = dict(observed_blocks=k, scale=scale, expected_trial_seconds=cost,
                             net_seconds=net, switch_probability=probability, probability_of_better_completed_trial=improve)
    probe = min(_work_decision(row, paths) for row in details.values()) > 0
    return dict(result, probe=probe, posteriors=details,
                reason="POSITIVE_OWNER_TRIAL_VALUE" if probe else "NO_ROBUST_OWNER_TRIAL_VALUE")


def _restart_predictive(paces):
    """Return E[min(X,x)] and P(X >= x) for one new whole-prefix pace.

    X = a + Exp(lambda), with unknown common work a >= 0. The reference
    measure da d(lambda)/lambda is flat in location and log rate. Given
    n paces the location density is proportional to (sum(X)-n*a)^(-n)
    on [0,min(X)]. Use it only with measured variation. A single pace or
    unresolved ties retain the scale-only model, never zero uncertainty.
    """
    n = len(paces)
    m = min(paces)
    residual = fsum(x - m for x in paces)
    if not residual:
        scale = fsum(paces)

        def unshifted(x):
            z = log1p(x / scale)
            spent = scale * z if n == 1 else -scale * expm1((1-n)*z) / (n-1)
            return spent, exp(-n*z)

        return unshifted, "SCALE_ONLY"

    # t=(m-a)/residual normalizes the largest posterior density to one.
    # Integrate (base + slope*u)^(-power) over u in [0,width].
    def integral(base, slope, width, power):
        z = log1p(slope * width / base)
        if power == 1:
            return z / slope
        return base**(1-power) * (-expm1((1-power)*z)) / ((power-1)*slope)

    norm = integral(1., n, m / residual, n)

    def shifted(x):
        if x <= 0:
            return 0., 1.
        # Locations above x pay the cap and never switch. For a <= x
        # integrate the conditional Lomax survival and truncated mean.
        start = max(m-x, 0.) / residual
        width = min(m, x) / residual
        base = 1. + n * start
        tail = base + max(x-m, 0.) / residual
        above = integral(1., n, start, n)
        mass = integral(base, n, width, n)
        first = integral(base, n, width, n-1)
        location = m * mass - residual * (first - mass) / n
        duration = residual * (first - integral(tail, n+1, width, n-1)) / (n-1)
        survival = (above + integral(tail, n+1, width, n)) / norm
        spent = fsum((x * above, location, duration)) / norm
        return min(x, max(0., spent)), min(1., max(0., survival))

    return shifted, "COMMON_LOCATION_AND_SCALE"


def _paired_restart(profiles, work, budget, rates, incumbent_wall, work_models,
                    paths, scenarios, data, floor):
    """One replay duration and one switch event across both phase forecasts.

    Fit whole-prefix pace using one observation per launch. Independently
    resample a joint (suffix/whole pace, overhead) profile using Bayesian
    bootstrap predictive weights, one per matched launch. Independence of
    scale and profile is a scheduling hypothesis, not a speed certificate.
    """
    count = len(profiles)
    predict, data["pace_model"] = _restart_predictive([row[0] for row in profiles])
    floor_gain = floor - predict(floor)[0]
    costs, fixed, moments, chances, cutoffs = [], [], [], [], []
    for whole, suffix, overhead in profiles:
        shape = suffix / whole
        prefix = incumbent_wall - overhead
        limit = max(0., (budget - overhead) / work)
        costs.append(min(budget, overhead + work * (
            predict(limit)[0] + floor_gain)))
        # Production replays the entire prefix even in the reset model.
        # Only subsequent inputs run at the projected suffix pace.
        cutoff = min(limit, *((prefix + n * rate) / (work + n * factor)
                              for rate, factor in zip(rates, (1., shape)) for n in work_models))
        cutoffs.append(cutoff)
        if cutoff <= floor:
            continue
        capped, survival = predict(cutoff)
        probability = 1. - survival
        moment = max(0., fsum((capped, -cutoff * survival, floor_gain)))
        chances.append(probability)
        fixed.append(prefix * probability - work * moment)
        moments.append((moment, shape * moment))
    data.update(incumbent_wall_seconds=incumbent_wall, restart_cutoffs=cutoffs)
    if not chances:
        return dict(probe=False, reason="RESTART_CANNOT_PAY", observed=data)
    cost = fsum(costs) / count
    gain = fsum(fixed) / count
    posteriors = {}
    for i, name in enumerate(("pooled", "reset")):
        unit = (rates[i] * fsum(chances) - fsum(row[i] for row in moments)) / count
        posteriors[name] = dict(expected_trial_seconds=cost, restart_prefix_gain_seconds=gain,
            break_even_states=max(0., cost - gain) / unit if unit > 0 else None,
            net_seconds={key: gain + n * unit - cost for key, n in scenarios.items()})
    probe = min(_work_decision(row, paths) for row in posteriors.values()) > 0
    return dict(probe=probe, reason="PERSISTENT_LAYOUT_EFFECT" if probe else "NO_ROBUST_REPLAY_VALUE",
                model="paired_restart_profile_v3", observed=data, remaining_states=scenarios,
                posteriors=posteriors, hard_seconds=budget, conditional_pace_floor=floor)


def layout_probe_value(sizes, stamps, domain, wall, budget, *, incumbent_stamps=None, pace_floor=0., siblings=(),
                       incumbent_wall=None, proofs=()):
    """Price one cold replay after a certified resident prefix.

    A layout probe keeps the arithmetic and route fixed. A program
    or batch probe keeps the physical owners fixed. Before its first
    timing, model the alternative's effective time per
    expanded state as one new positive draw on the current machine.
    The exchangeability assumption is for scheduling only. If the same
    measured layout effect persists, observing it lets production use the
    cheaper rate. If all variation is noise the value is minus trial cost.

    A caller can also test a mechanistic hypothesis X_actual=max(X, floor).
    The floor is conditional on the assumptions supplied by that caller.
    It is neither an observation nor an exclusion from the legal catalog.
    """
    if not (type(wall) in (int, float) and isfinite(wall) and 0 < wall <= budget
            and isfinite(budget)):
        return dict(probe=False, reason="REPLAY_OUTSIDE_BUDGET")
    observation = _observed_paces(sizes, stamps, domain, wall)
    if observation is None:
        return dict(probe=False, reason="COMMITTED_PACE_UNAVAILABLE")
    _, data = observation
    first, last = (t / n for t, n in zip(data["block_seconds"], data["block_states"]))
    work = data["expanded"]
    elapsed = stamps[-1] - stamps[0]
    overhead = wall - elapsed  # include admission, launch, synchronization and return
    # After moving ownership, a new basis uses the measured interval as
    # its cost reference. Savings must also beat the current winner, even
    # when that interval lost. Charge the same wall cost either way.
    incumbent = elapsed / work
    if incumbent_stamps is not None:
        if (len(incumbent_stamps) != len(stamps)
                or not all(type(v) in (float, int) and isfinite(v) for v in incumbent_stamps)
                or any(a > b for a, b in zip(incumbent_stamps, incumbent_stamps[1:]))):
            return dict(probe=False, reason="INCUMBENT_PACE_UNAVAILABLE")
        incumbent = min(incumbent, (incumbent_stamps[-1] - incumbent_stamps[0]) / work)
    # Each previously tried sibling supplies one replay, not one sample
    # per layer. Use its matched suffix for reset, whole duration for pooled.
    # The controls and clock boundaries must agree before sharing evidence.
    split = data["block_layers"][0]
    observed = []
    for times, seconds in siblings:
        if (not times or len(times) != len(stamps)
                or not all(type(t) in (int, float) and isfinite(t) for t in times)
                or any(a > b for a, b in zip(times, times[1:]))
                or not (0 < times[-1] - times[split] <= times[-1] - times[0] <= seconds)
                or not isfinite(seconds)):
            continue
        duration = times[-1] - times[0]
        observed.append((duration / work, (times[-1] - times[split]) / data["block_states"][1],
                         seconds - duration))
    if observed:
        overhead = fsum([overhead, *(row[2] for row in observed)]) / (1 + len(observed))
    data["matched_siblings"] = len(observed)
    data["replay_overhead_seconds"] = overhead
    limit = (budget - overhead) / work
    cutoff = min(limit, incumbent)
    # Restart charges each observed overhead separately. An expensive
    # sibling can exhaust its own budget without excluding cheaper profiles.
    if cutoff <= 0 and incumbent_wall is None:
        return dict(probe=False, reason="NO_TIMED_WORK")
    # Forecast only the next equal-depth block, using the last two
    # disjoint blocks with the same number of layers. Include at least
    # the pending frontier. Domain is a cap, never a reachability claim.
    half = (len(sizes) - 1) // 2
    previous = sum(sizes[-1-2*half:-1-half])
    latest = sum(sizes[-1-half:-1])
    scenarios = dict(frontier=sizes[-1], growth=min(domain - work,
                     max(sizes[-1], latest * latest / previous)), full_box=domain - work)
    paths = production_work_samples(sizes, domain, scenarios["growth"], proofs)
    if not paths:
        return dict(probe=False, reason="INCONSISTENT_WORK_EVIDENCE")
    scenarios.update(paths)
    restart = incumbent_wall is not None
    if restart:
        if (not incumbent_stamps or not isfinite(incumbent_wall)
                or not 0 < incumbent_stamps[-1] - incumbent_stamps[0] <= incumbent_wall):
            return dict(probe=False, reason="INCUMBENT_WALL_UNAVAILABLE")
        # A fresh production pass pays its prefix once. A single switch
        # must be justifiable before learning which future path occurs.
        work_models = (fsum(paths.values()) / len(paths), next(reversed(paths.values())))
        rates = ((incumbent_stamps[-1] - incumbent_stamps[0]) / work,
                 (incumbent_stamps[-1] - incumbent_stamps[split]) / data["block_states"][1])
        profiles = [(elapsed / work, last, wall - elapsed), *observed]
        return _paired_restart(profiles, work, budget, rates, incumbent_wall, work_models,
                               paths, scenarios, data, pace_floor)
    posteriors = {}
    for name, count, scale in (("pooled", 2, first + last), ("reset", 1, last)):
        # As for ranked challengers, a positive exponential duration with
        # prior d(rate)/rate gives predictive survival (s / (s+x))**count.
        # Integrate the wall charge up to cancellation, and savings only
        # on observations that could finish and beat the canonical pass.
        count += len(observed)
        scale += fsum(row[1 if name == "reset" else 0] for row in observed)
        # Integrate predictive survival (1+x/scale)^(-count). This
        # remains valid after any number of comparable completed trials.
        def truncated(a):
            log_ratio = log1p(a / scale)
            if count == 1:
                return scale * log_ratio
            return -scale * expm1((1-count) * log_ratio) / (count-1)

        def clipped_gain(a):
            return max(0., a - truncated(a))

        probability = -expm1(-count * log1p(cutoff / scale))
        spent = truncated(limit) + clipped_gain(min(limit, pace_floor))
        cost = min(budget, overhead + work * spent)
        unit = (0. if pace_floor >= cutoff else
                max(0., clipped_gain(cutoff) + (incumbent-cutoff)*probability - clipped_gain(pace_floor)))
        fixed = 0.
        posteriors[name] = dict(expected_trial_seconds=cost, restart_prefix_gain_seconds=fixed,
            break_even_states=max(0., cost - fixed) / unit if unit > 0 else None,
            net_seconds={key: fixed + n * unit - cost for key, n in scenarios.items()})
    probe = min(_work_decision(row, paths) for row in posteriors.values()) > 0
    return dict(probe=probe, reason="PERSISTENT_LAYOUT_EFFECT" if probe else "NO_ROBUST_REPLAY_VALUE",
                model="exchangeable_layout_pace_v1", observed=data, remaining_states=scenarios,
                posteriors=posteriors, hard_seconds=budget, conditional_pace_floor=pace_floor)


def _price(paces, cap, replay, saving):
    """A new process pays prefix replay on every branch, including timeouts."""
    probabilities = [pace.success(cap - replay) for pace in paces]
    gains = [p * saving - (1 - p) * cap for p in probabilities]
    return dict(seconds=cap, reuse_probability_range=[min(probabilities), max(probabilities)],
                net_seconds_range=[min(gains), max(gains)])


def completion_window(paces, wall, slot, remaining, screening_cost):
    """Compare the ordinary slot with all time left after required reservations.

    Keep the caller's recovery share and the estimated cost of the pending
    screen. No value is credited to a hypothetical observation on timeout.
    A real censored receipt can independently justify a later restart.
    """
    caps = {slot}
    if remaining is not None:
        if not isfinite(remaining):
            return None
        spare = remaining - screening_cost - slot
        if spare <= 0:
            return None
        caps = {min(slot, spare), spare}
    choices = [_price(paces, cap, wall, screening_cost) for cap in sorted(caps)]
    best = max(choices, key=lambda choice: choice["net_seconds_range"][0])
    gains = [choice["net_seconds_range"][0] for choice in choices]
    ok = min(best["net_seconds_range"]) > 0
    return dict(model="observed_window_v3", calibration="UNVERIFIED",
                decision="TRY_COMPLETION" if ok else "CONTINUE_SCREEN",
                seconds=best["seconds"] if ok else 0., caps=sorted(caps),
                min_gain_seconds_by_cap=gains, min_gain_seconds=max(gains),
                assumed_screen_seconds=screening_cost, choices=choices)


def completion_decision(sizes, stamps, domain, wall, slot, *, remaining=None, screening_cost=None):
    """Price fresh completion using observed launch cost and committed work."""
    observed = _observed_paces(sizes, stamps, domain, wall)
    saving = wall if screening_cost is None else screening_cost
    if not observed or not isfinite(slot) or slot <= 0 or not isfinite(saving) or saving <= 0:
        return None
    paces, evidence = observed
    window = completion_window(paces, wall, slot, remaining, saving)
    if window is None:
        return None
    first = window["choices"][0]
    priced = max(window["choices"], key=lambda choice: choice["net_seconds_range"][0])
    single = "TRY_COMPLETION" if min(first["net_seconds_range"]) > 0 else "CONTINUE_SCREEN"
    return dict(model="committed_pace_v2", calibration="UNVERIFIED",
                decision=window["decision"], single_slot_decision=single,
                window=window if remaining is not None else None,
                slot_seconds=slot, assumed_next_launch_seconds=saving,
                prefix_replay_seconds=wall, **evidence,
                priced_seconds=priced["seconds"],
                reuse_probability_range=priced["reuse_probability_range"],
                net_seconds_range=priced["net_seconds_range"])


def _live_policy(paces, budget, saving, *, observe=True):
    """A continuation lives inside the caller's existing hard deadline."""
    direct = _price(paces, budget, 0., saving)
    direct["decision"] = "EXTEND"
    best = direct if min(direct["net_seconds_range"]) > 0 else None
    if not observe:
        return best
    # Use one observable rule in every model, never a hidden best choice
    # per world. A second observation must pay for itself before we wait.
    intervals = [pace.continue_interval(budget, saving) for pace in paces]
    if any(interval is None for interval in intervals):
        return best
    low = max(interval[0] for interval in intervals)
    high = min(interval[1] for interval in intervals)
    if high <= low or (not low and high == budget):
        return best
    gains = [pace.gain_through(high, budget, saving) - pace.gain_through(low, budget, saving)
             + pace.gain_through(0., budget, saving) for pace in paces]
    if min(gains) > (min(best["net_seconds_range"]) if best else 0.):
        return dict(decision="CHECK_NEXT_LAYER", seconds=budget,
                    next_layer_min_seconds=low, next_layer_limit_seconds=high,
                    net_seconds_range=[min(gains), max(gains)])
    return best


def completion_retry(sizes, stamps, domain, wall, remaining, screening_cost, *, live=False,
                     diagnostics=None, observe=True, diameter_bound=None):
    """An existing process can reuse its prefix. A new process cannot."""
    if diagnostics is not None:
        diagnostics.update(decision="INSUFFICIENT_EVIDENCE")
    if (not isfinite(remaining) or remaining <= 0 or not isfinite(screening_cost)
            or screening_cost < 0 or (not live and not screening_cost)):
        return None
    observed = _observed_paces(sizes, stamps, domain, wall, allow_last=live)
    if not observed:
        return None
    paces, evidence = observed
    if live:
        # The worker has independently verified reachable cardinality.
        # Current frontier expansion consumes one commit. At most one
        # subsequent nonempty layer per unseen vertex can remain.
        depth = len(sizes) - 1
        unseen = domain - sum(sizes)
        ceiling = unseen + 1
        if diameter_bound is not None:
            if (type(diameter_bound) is not int or diameter_bound < depth
                    or (diameter_bound == depth and unseen)):
                return None
            ceiling = min(ceiling, diameter_bound + 1 - depth)
        # With every reachable state discovered the pending frontier
        # still costs one commit. There is no later decision or suffix.
        # _Pace.success with b=0 is exactly the one-block predictive CDF.
        if unseen == 0:
            observe = False
        plateau = (unseen + sizes[-1] - 1) // sizes[-1]
        paths = list(certified_input_layer_paths(sizes, domain - evidence["expanded"], ceiling))
        paths.append(min(ceiling, 1 + plateau))
        # For any fixed next-layer stopping interval, increasing the
        # suffix scale reduces success conditional on every observation.
        # Thus the extrema suffice for both ends of the gain range.
        endpoints = sorted({min(paths), max(paths)})
        fitted = [pace for pace in paces if pace.basis != "layer_plateau"]
        for pace in paces:
            if pace.basis == "layer_plateau":
                for levels in endpoints:
                    scale = pace.a * (levels - 1)
                    if not isfinite(scale):
                        return None
                    fitted.append(_Pace(pace.k, pace.a, scale, "layer_window"))
        paces = fitted
        evidence.update(remaining_layer_ceiling=ceiling, layer_scenarios=endpoints)
    # The worker receives time net of the parent's cancellation reserve.
    # A separate launch has to protect the pending screen itself. Its
    # measured wall is a conservative replay estimate, not an uncensored
    # time for the interrupted layer.
    cap = remaining if live else remaining - screening_cost
    replay = 0. if live else wall
    if cap <= replay:
        if diagnostics is not None:
            diagnostics.update(decision="NO_FEASIBLE_DEADLINE")
        return None
    saving = screening_cost + (wall if live else 0.)
    if live:
        policy = _live_policy(paces, cap, saving, observe=observe)
    else:
        policy = _price(paces, cap, replay, saving)
        policy["decision"] = "RESTART"
    if not policy or min(policy["net_seconds_range"]) <= 0:
        if diagnostics is not None:
            diagnostics.update(decision="NO_ROBUST_GAIN", seconds=cap, **evidence)
        return None
    return dict(policy, model="live_committed_pace_v5" if live else "restart_committed_pace_v2",
                calibration="UNVERIFIED", replay_seconds=wall if live else 0.,
                prefix_replay_seconds=replay, assumed_screen_seconds=screening_cost, **evidence)
