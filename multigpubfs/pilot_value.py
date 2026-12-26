"""Finite joint scenarios for optional pilots after hard admission.

Columns are joint worlds, not independent samples for each implementation.
Each pilot partitions those worlds by the observation available to the
caller. Include noise in the worlds when measurements are not deterministic.
"""

from dataclasses import dataclass
from math import erf, exp, fsum, isfinite, log, log1p, sqrt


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


def _challenger_value(count, total, work, replay, incumbent, cap):
    """Expected gain from one more matched block after paying for prefix replay.

    Model a positive relative duration Y by an exponential given its rate.
    With only a mean constraint this maximizes entropy on positive durations.
    The scale-invariant prior d(rate)/rate gives Gamma(count, rate=total)
    after the paired observations. Use either the last block or both.
    """
    # Predictive survival is (total / (total + y)) ** count. Integrate
    # survival up to the timeout, so the censored branch pays the full cap.
    deadline = (cap - replay) / work
    if count == 1:
        spent = total * log1p(deadline / total)
    else:
        spent = total * (deadline / (total + deadline))
    charge = min(cap, replay + work * spent)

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
    p = cutoff / (total + cutoff)
    if count == 1:
        probability = p
        moment = total * (log1p(cutoff / total) - p)
    else:
        probability = p * (2 - p)
        moment = total * p * p
    gain = probability * (available - work * total / count) - work * moment / count
    return max(0., gain) - charge


def rank_challengers(rows, winner, ordered, matched, budget, *, domain=None):
    """Price optional same-work comparisons. Mandatory controls are scheduled separately."""
    if not matched or len(matched) < 5 or budget <= 0:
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
    growth = later / earlier
    # A new production pass owes its prefix once and still has to expand
    # the last committed frontier. The domain bounds work, not reachability.
    blocks = ((domain - sum(matched[:-1])) / later
              if type(domain) is int and domain >= sum(matched) else None)
    scales = [min(s, blocks) if blocks is not None else s for s in (1., growth)]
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
        net = [_challenger_value(count, total, scale * last, wall,
                                 anchor["wall_seconds"], budget)
               for count, total in scenarios for scale in scales]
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
                           late_reversal=reversal, win_probability=wins, block_ratios=[before, now],
                           defer=not reversal and optimistic is not None and max(*net, optimistic) <= 0)
    return scores


def completion_decision(sizes, stamps, domain, wall, slot, *, remaining=None, screening_cost=None):
    """Price one optional reusable counts launch from a certified arena.

    Condition on the earlier block to set the scale. The later block is
    the only likelihood observation. Time per layer is modelled as a
    mixture of fixed and frontier-proportional work. The frontier is the
    *input* to each transition, not the population it discovers.
    """
    if (len(sizes) < 9 or not isinstance(stamps, (tuple, list)) or len(stamps) != len(sizes)
            or not all(type(t) in (int, float) and isfinite(t) for t in stamps)
            or any(a > b for a, b in zip(stamps, stamps[1:]))
            or not 0 < stamps[-1] - stamps[0] <= wall or sum(sizes) >= domain):
        return None
    width = (len(sizes) - 1) // 2
    x = sum(sizes[-2 * width - 1:-width - 1])
    y = sum(sizes[-width - 1:-1])
    early = stamps[-width - 1] - stamps[-2 * width - 1]
    late = stamps[-1] - stamps[-width - 1]
    if min(early, late) <= 0 or not x or not y:
        return None
    # Cold assumptions, deliberately exposed for held-out calibration.
    # No historical winner, graph identifier or device model enters here.
    fractions = (0.0, 0.01, 0.1, 0.5, 1.0)
    ratios = [(1 - f) + f * (y / x) for f in fractions]
    residuals = [log(late) - log(early) - log(r) for r in ratios]
    if min(map(abs, residuals)) > log(4):
        return None
    # The remaining expansion includes the last committed frontier.
    # Model both continued growth and a plateau. Never infer that the
    # addressable domain proves reachability or successful completion.
    unexpanded = domain - sum(sizes[:-1])
    plateau = unexpanded / sizes[-1]
    growth = max(0., log(y / x) / width)
    rising = log(1 + plateau * (exp(growth) - 1)) / growth if growth > 1e-6 else plateau
    layers = (max(1., rising), max(1., plateau))
    times = tuple(wall + early * ((1 - f) * count / width + f * unexpanded / x)
                  for f in fractions for count in layers)
    if not all(isfinite(t) for t in times):
        return None
    # Continuing screening costs at least one alternative in the model.
    # A successful launch replaces production. A timeout buys no result.
    # Compare two noise scales and both frontier priors. If the sign is
    # unstable, preserve the pre-existing schedule.
    alternative = wall if screening_cost is None else screening_cost
    decisions = []
    scenarios = []
    for noise in (log(1.5), log(3)):
        likelihood = [exp(-0.5 * (delta / noise) ** 2) for delta in residuals]
        mixture = posterior([1.] * len(fractions), likelihood)
        for weight in (0.25, 0.75):
            weights = tuple(p * q for p in mixture for q in (weight, 1 - weight))
            scenarios.append(weights)
            done = tuple(t <= slot for t in times)
            probe = Probe("complete", done, tuple(min(t, slot) for t in times), done)
            # Cancel the common subsequent execution cost on failure.
            # This avoids numerical cancellation for very large domains.
            loss = tuple(t + alternative if ok else 0. for t, ok in zip(times, done))
            choice = choose_probe(weights, {"continue": loss}, [probe], slot, horizon=1)
            success = fsum(p for p, ok in zip(weights, done) if ok)
            decisions.append(dict(reuse_probability=success, probe=choice["probe"],
                                  gain_seconds=success * alternative - (1 - success) * slot))
    actions = {d["probe"] for d in decisions}
    decision = ("KEEP_SCHEDULE" if len(actions) > 1 else
                "TRY_COMPLETION" if "complete" in actions else "CONTINUE_SCREEN")
    single_slot_decision = decision
    window = None
    if remaining and screening_cost and remaining >= 4 * slot:
        window = completion_window(times, scenarios, slot, remaining, screening_cost)
        decision = window["decision"]
    return dict(model="frontier_cost_v1", calibration="UNVERIFIED",
                decision=decision, single_slot_decision=single_slot_decision,
                window=window, block_layers=width, input_rows=[x, y], seconds=[early, late],
                slot_seconds=slot, assumed_next_launch_seconds=alternative,
                reuse_probability_range=[min(d["reuse_probability"] for d in decisions),
                                         max(d["reuse_probability"] for d in decisions)],
                net_seconds_range=[min(d["gain_seconds"] for d in decisions),
                                   max(d["gain_seconds"] for d in decisions)])


def completion_window(predictions, scenarios, slot, remaining, screening_cost):
    """Compare first deadlines including the option of a fresh, conditional retry.

    Model a noisy rate estimate after censoring. Reprice the actual restart
    from measured blocks, never from the predicted observation.
    """
    if remaining < 4 * slot or screening_cost <= 0:
        return None
    # Beyond the deadline every action falls back. Cancel the common
    # production tail there to avoid numerical loss in the comparison.
    times = tuple(min(t, remaining) for t in predictions for _ in range(3))
    signals = tuple(round(log(t / slot, 2)) + error for t in predictions for error in (-1, 0, 1))
    caps = sorted({slot, 2 * slot, min(3 * slot, remaining / 3)})
    rows = []
    baselines = []
    direct = []
    for prior in scenarios:
        weights = tuple(p * q for p in prior for q in (1, 2, 1))
        baselines.append(fsum(w * (t + screening_cost) for w, t in zip(weights, times)) / sum(weights))
        costs = []
        no_retry = []
        for cap in caps:
            done = tuple(t + .5 <= cap for t in times)
            # A hard timeout may return no usable stamps. The first launch
            # must also pay for itself when no restart can be priced.
            no_retry.append(fsum(w * (screening_cost if ok else -cap)
                                 for w, ok in zip(weights, done)) / sum(weights))
            cost = fsum(w * (t if ok else cap) for w, t, ok in zip(weights, times, done))
            left = (remaining - cap) / 2
            for signal in set(signals):
                ids = [i for i, s in enumerate(signals) if s == signal and weights[i] and not done[i]]
                if not ids:
                    continue
                # A failed launch loses the entire cap. Screen only if
                # another run is too expensive given this observation.
                fallback = tuple(times[i] + screening_cost for i in ids)
                branch = [weights[i] for i in ids]
                probes = []
                for limit in sorted({times[i] + .5 for i in ids if times[i] + .5 <= left}):
                    reuse = tuple(times[i] + .5 <= limit for i in ids)
                    probes.append(Probe(str(limit), reuse, tuple(
                        times[i] if ok else limit for i, ok in zip(ids, reuse)), reuse))
                choice = choose_probe(branch, {"screen": fallback}, probes, left, horizon=1)
                cost += sum(branch) * choice["expected_seconds"]
            costs.append(cost / sum(weights))
        rows.append(costs)
        direct.append(no_retry)
    gains = [min(base - row[i] for base, row in zip(baselines, rows)) for i in range(len(caps))]
    floors = [min(row[i] for row in direct) for i in range(len(caps))]
    feasible = [i for i in range(len(caps)) if floors[i] > 0 and gains[i] > 0]
    best = max(feasible, key=gains.__getitem__, default=None)
    return dict(model="conditional_window_v2", calibration="UNVERIFIED",
                decision="TRY_COMPLETION" if best is not None else "CONTINUE_SCREEN",
                seconds=caps[best] if best is not None else 0., caps=caps, expected_seconds=rows,
                screen_seconds=baselines, min_direct_gain_seconds_by_cap=floors,
                min_gain_seconds_by_cap=gains, min_gain_seconds=gains[best] if best is not None else 0.,
                unsupported_tail=min(predictions) > max(caps),
                assumed_screen_seconds=screening_cost)


def _live_policy(times, priors, limits, saving, fraction, noises):
    """Choose one deadline and optionally stop at the next committed layer.

    Under each rate scenario the current frontier consumes a known share
    of the remaining work. A slower observation loses the price of that
    layer even when it avoids the rest of an unsuccessful extension.
    """
    best, value = None, 0.
    for cap in limits:
        if cap <= 0.5:
            continue
        # Project the next layer's rate onto the remaining work. A layer
        # slower than the last block can still finish inside the deadline.
        threshold = (cap - 0.5) * fraction
        for conditional in (False, True):
            gains = []
            for weights, noise in zip(priors, noises, strict=True):
                payoffs = []
                for t in times:
                    value_if_kept = saving if t + 0.5 <= cap else -cap
                    if not conditional:
                        payoffs.append(value_if_kept)
                        continue
                    # A noisy next layer is an imperfect observation of
                    # the remaining rate. Price false stops on viable paths
                    # and integrate the cost of the stopped layer (lognormal).
                    median = t * fraction
                    z = log(threshold / median) / noise
                    keep = (1 + erf(z / sqrt(2))) / 2
                    stop_cost = median * exp(noise**2 / 2) * (1 - erf((z - noise) / sqrt(2))) / 2
                    payoffs.append(keep * value_if_kept - stop_cost)
                gains.append(fsum(p * v for p, v in zip(weights, payoffs)))
            if min(gains) > value:
                value = min(gains)
                best = dict(seconds=cap, net_seconds_range=[value, max(gains)],
                            decision="CHECK_NEXT_LAYER" if conditional else "EXTEND")
                if conditional:
                    best["next_layer_limit_seconds"] = threshold
    return best


def completion_retry(sizes, stamps, domain, wall, remaining, screening_cost, *, live=False,
                     diagnostics=None):
    """Price restarting a censored completion probe. No checkpoint assumed.

    Use two consecutive blocks containing similar work, not equal layer
    counts. Sparse startup and the latest dense wave need not have the
    same rate. A late commit only bounds the full traversal from below.
    """
    if diagnostics is not None:
        diagnostics.update(decision="INSUFFICIENT_EVIDENCE")
    if (not isinstance(stamps, (tuple, list)) or len(stamps) != len(sizes)
            or len(sizes) < 5 or screening_cost < 0 or (not live and screening_cost == 0)
            or remaining <= (0 if live else 2 * wall)
            or not all(type(t) in (int, float) and isfinite(t) for t in stamps)
            or any(a > b for a, b in zip(stamps, stamps[1:]))):
        return None
    expanded = sum(sizes[:-1])
    if not 0 < expanded < domain:
        return None
    split, first = 0, 0
    while first * 2 < expanded:
        first += sizes[split]
        split += 1
    second = expanded - first
    t1, t2 = stamps[split] - stamps[0], stamps[-1] - stamps[split]
    if not second or min(t1, t2) <= 0 or t1 + t2 > wall:
        return None
    # The first block sets a time scale. Condition once on the second
    # block's per-state cost. Sensitivity to the noise model must not
    # change the decision to spend another launch.
    ratio = (t2 / second) / (t1 / first)
    factors = (0.125, 0.25, 0.5, 1., 2., 4., 8.)
    if not factors[0] <= ratio <= factors[-1]:
        return None
    # An in-flight continuation owes only future expansion. Stopping
    # forfeits the committed prefix and production must replay it.
    replay = wall if live else 0.
    times = tuple(wall - replay + (domain - expanded) * (t1 / first) * f for f in factors)
    # A live caller already reserved the other pilots before giving us
    # the hard deadline. Only a new process needs a separate retry reserve.
    budget = remaining if live else remaining / 2
    limits = sorted({min(budget, t + 0.5) for t in times} | ({budget} if live else set()))
    if limits[-1] < times[0] + 0.5:
        if diagnostics is not None:
            diagnostics.update(decision="NO_FEASIBLE_DEADLINE")
        return None
    noises = (log(1.5), log(2))
    priors = [posterior((1.,) * len(factors), [exp(-0.5 * (log(ratio / f) / noise) ** 2)
                                              for f in factors]) for noise in noises]
    if live:
        if not 0 < sizes[-1] < domain - expanded:
            return None
        policy = _live_policy(times, priors, limits, screening_cost + replay,
                              sizes[-1] / (domain - expanded), noises)
        if not policy:
            if diagnostics is not None:
                diagnostics.update(decision="NO_ROBUST_GAIN")
            return None
        return dict(policy, model="live_frontier_v3", calibration="UNVERIFIED",
                    replay_seconds=replay, assumed_screen_seconds=screening_cost,
                    expanded=expanded, domain=domain, block_states=[first, second], block_seconds=[t1, t2])
    # More than one deadline for the same launch is a set of mutually
    # exclusive actions. Success returns the result, timeout resumes the
    # existing portfolio with its original unexpired deadline.
    probes = []
    for i, cap in enumerate(limits):
        done = tuple(t + 0.5 <= cap for t in times)
        probes.append(Probe(str(i), done, tuple(t if ok else cap for t, ok in zip(times, done)), done))
    decisions = []
    for weights in priors:
        decisions.append(choose_probe(weights, {"screen": tuple(t + screening_cost + replay for t in times)},
                                      probes, remaining, horizon=1))
    if any(d["probe"] is None for d in decisions):
        return None
    # Only accept a common deadline profitable under both assumptions.
    cap = max(limits[int(d["probe"])] for d in decisions)
    gains = []
    for weights in priors:
        gains.append(fsum(p * (screening_cost + replay if t + 0.5 <= cap else -cap)
                          for p, t in zip(weights, times)))
    if min(gains) <= 0:
        return None
    return dict(model="censored_frontier_v1",
                calibration="UNVERIFIED", seconds=cap, replay_seconds=replay,
                net_seconds_range=[min(gains), max(gains)], assumed_screen_seconds=screening_cost,
                expanded=expanded, domain=domain, block_states=[first, second], block_seconds=[t1, t2])
