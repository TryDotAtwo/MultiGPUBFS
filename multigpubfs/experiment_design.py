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


def _value(samples, prefix, overhead, horizon, incumbent, budget):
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
    cap = min(limit, target)
    probability = -expm1(-n * log1p(cap / total))
    benefit = horizon * max(0., (target-cap)*probability + cap - truncated(cap))
    return dict(blocks=n, sum_ratios=total, expected_gain_seconds=benefit,
                expected_probe_seconds=expected, net_seconds=benefit-expected,
                probability_better_and_finished=probability)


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
    cases = {}
    for name, sample, work in (("stationary", (early, late), expanded),
                               ("new_phase", (late,), expanded-prior)):
        duration = {k: sum(blocks[k]) if name == "stationary" else blocks[k][1] for k in keys}
        if any(t <= 0 for t in duration.values()):
            return None
        prefix = sum(blocks[anchor])
        cases[name] = {}
        for scenario, inputs in bounds.items():
            best = min(reports[k]["wall_seconds"] + duration[k]*inputs/work for k in keys)
            horizon = prefix + duration[anchor]*inputs/work
            if not isfinite(best + horizon):
                return None
            cases[name][scenario] = _value(sample, prefix, charge, horizon, best, budget)
    return dict(anchor=anchor, witnesses=[left, right], split=split, overhead_seconds=charge,
                future_inputs=bounds, posteriors=cases)


def experiment_values(pending, dependencies, choices, reports, stamps, domains, budget, *, protected=()):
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
    out = {}
    for arm in pending:
        if not choices.get(arm) or arm in protected or arm in reports:
            continue
        need = dependencies.get(arm, ())
        if any(k not in support for k in need):
            continue
        scenarios = []
        for anchor in support:
            change = contrast(choices[anchor], choices[arm])
            if not change or not transitions.get(change):
                continue
            for left, right in transitions[change]:
                if anchor in (left, right) or not _same_launch(reports[anchor], reports[left]):
                    continue
                if any(not _same_launch(reports[anchor], reports[k]) for k in need):
                    continue
                boxes = [domains.get(k) for k in (anchor, arm, left, right)]
                if any(type(n) is not int or n <= 0 for n in boxes):
                    continue
                result = _forecasts(anchor, left, right, reports, stamps, min(boxes), budget)
                if result is not None:
                    scenarios.append(dict(result, changed=[k for k, _, _ in change]))
        if not scenarios:
            continue
        net = [p["growth"]["net_seconds"] for r in scenarios for p in r["posteriors"].values()]
        out[arm] = dict(model="MATCHED_FACTOR_POSTERIOR_V1", scope="CURRENT_CALL_ONLY",
                        calibration="CONDITIONAL_EXCHANGEABLE_RATIOS", support=scenarios,
                        budget_seconds=budget, net_range_seconds=[min(net), max(net)],
                        probe=min(net) > 0)
    return out
