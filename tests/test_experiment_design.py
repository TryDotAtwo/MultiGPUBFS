"""Counterfactual decisions from the information available before a launch."""
from multigpubfs.experiment_design import experiment_values, factors


def request(*, slow=False, overhead=0., mismatch=False, censored=False, required=False, dependent=False,
            capacity=1 << 30, exact=None):
    # Change two independent physical choices. One intervention has been
    # measured in a second context. Neither unseen result enters the design.
    choices = {name: factors({"coordinate_codec": "one", "generation": op,
                              "frontier_bits": bits, "route_geometry": geometry})
               for name, op, bits, geometry in [
                   ("p", "scalar", 3, "standard"), ("q", "scalar", 2, "standard"),
                   ("r", "packed", 3, "standard"), ("s", "packed", 2, "standard"),
                   ("t", "packed", 2, "unobserved")]}
    report, stamps = {}, {}
    for name, cost in (("p", 1.), ("q", 32. if slow else .25), ("r", .25)):
        stamps[name] = [0., cost, 2*cost, 3*cost, 4*cost]
        report[name] = dict(scope="MATCHED_PREFIX", reason="PROFILE_LAYER_LIMIT",
                            layer_sizes=[1, 4, 16, 64, 256], wall_seconds=4*cost+overhead,
                            rank_geometry=[{"batch": 64}], admitted_batches=[64])
    if exact is not None:
        report["p"]["certified_reachable_states"] = exact
    if mismatch:
        report["q"]["admitted_batches"] = [32]
    if censored:
        report["p"]["reason"] = "DEADLINE"
    dependencies = {"s": ["r"]}
    if dependent:
        dependencies["t"] = ["s"]
    return experiment_values(["s", "t"], dependencies, choices, report, stamps,
                             dict.fromkeys(choices, capacity), 100., protected={"s"} if required else ())


def test_intervention_repriced_on_current_work_and_total_wall():
    priced = request()
    assert set(priced) == {"s"} and priced["s"]["probe"]
    assert priced["s"]["net_range_seconds"][0] > 0
    prices = [v for row in priced["s"]["support"] for model in row["work_models"].values()
              for v in model.values()]
    assert priced["s"]["net_range_seconds"] == [min(prices), max(prices)]
    assert not request(slow=True)["s"]["probe"]
    assert not request(overhead=80.)["s"]["probe"]
    assert not request(mismatch=True)
    assert not request(censored=True)
    assert not request(required=True)
    assert not request(slow=True, dependent=True)
    assert request(dependent=True)["s"]["probe"]


def test_posterior_prices_a_short_probe_when_long_one_wastes_work():
    from multigpubfs.experiment_design import _purchase_window, _value
    # One exponential observation. With no setup cost, the optimum is
    # (incumbent - prefix * sample) / (horizon + prefix) in ratio units.
    model = ((1.,), 1., 0., 2., 2.)
    cap = _purchase_window([model], 100.)
    assert cap == 1 / 3
    assert _value(*model, cap)['net_seconds'] > 0 > _value(*model, 100.)['net_seconds']
    assert _purchase_window([model], .1) == .1
    result = request()['s']
    assert 0 < result['budget_seconds'] < result['available_seconds']


def test_orbit_intervention_requires_observed_placement_and_matching_prefix():
    from multigpubfs.experiment_design import rotation_factors, rotation_geometry

    choices, reports, stamps = {}, {}, {}
    for k, bits, decoded, cost in (("a", 3, False, 1.), ("b", 2, False, .25),
                                    ("c", 3, True, .25), ("d", 2, True, None)):
        spec = dict(mode="dense", rank_layout="permutations", rotation_full_domain=True,
                    coordinates=(0, 1), rotation_moves=((1, 0),), orbit_storage_bits=bits,
                    rank_domain=1 << 30)
        if decoded:
            spec["rotation_direct_steps"] = False
        choices[k] = rotation_factors(spec)
        if cost is None:
            continue
        allocation = dict(scope="FIXED_DEVICE_ARENAS", owner_ends=[1 << 29], bits=bits, domain=1 << 30)
        actual = dict(devices=[0], cuda_library_sha256="lib", topspin_rank_layout="permutations",
                      rotation_direct_steps=spec.get("rotation_direct_steps"))
        assert rotation_geometry(actual, spec) is None
        geometry = rotation_geometry(dict(actual, orbit_full_domain_allocation=allocation), spec)
        stamps[k] = [i*cost for i in range(5)]
        reports[k] = dict(scope="MATCHED_PREFIX", reason="PROFILE_LAYER_LIMIT",
                          layer_sizes=[1, 4, 16, 64, 256], wall_seconds=4*cost, local_geometry=geometry)

    def price(groups=None):
        return experiment_values(["d"], {}, choices, reports, stamps, dict.fromkeys(choices, 1 << 30), 100.,
                                 cost_groups=groups)

    assert price()["d"]["probe"]
    groups = dict.fromkeys(choices, ("library", (0,)))
    assert price(groups)["d"]["probe"]
    assert not price(dict(groups, b=("external", (0,))))
    assert not price(dict(groups, d=("library", (1,))))
    assert not price(dict.fromkeys(choices, ("library", (1,))))
    reports["b"]["local_geometry"]["devices"] = [1]
    assert not price()
    reports["b"]["local_geometry"]["devices"] = [0]
    reports["c"]["layer_sizes"][-1] += 1
    assert not price()


def test_work_distribution_changes_cancellation_even_with_same_speed_evidence():
    from multigpubfs.experiment_design import _purchase_window
    short = ((1.,), 1., 0., 1., 1.)
    long = ((1.,), 1., 0., 5., 5.)
    # Both terms are active at x=1/2, where mean upside = 1+x.
    from math import isclose
    assert isclose(_purchase_window(None, 10., mixtures=[(short, long)]), .5)
    assert _purchase_window([long], 10.) > .5


def test_depth_purchase_prices_only_the_pending_dispatch_path():
    from multigpubfs.experiment_design import depth_purchase
    times = {"a": [0., .1, .2], "b": [0., .1, .2]}
    rows = {k: dict(scope="MATCHED_PREFIX", reason="PROFILE_LAYER_LIMIT",
                    layer_sizes=[1, 3, 4], wall_seconds=cost)
            for k, cost in (("a", 1.), ("b", 9.))}
    paths = dict(a="one", b="other", new="other")
    def price():
        return depth_purchase(rows, times, list(rows), ["new"], 100., launch_paths=paths)
    assert price()["price_seconds"] == 9.
    assert price()["observed_setup_seconds"] == 9. - .2
    paths["a"] = "other"
    assert price()["price_seconds"] == 5.
    paths["a"] = "one"
    rows["a"].update(certified_reachable_states=9, certified_layer_count=4)
    decision = price()
    assert decision["remaining_inputs"] == 5
    assert decision["remaining_layers"] == 2
    assert decision["input_scenarios"] == {"frontier": 4, "growth": 5, "box": 5}
    rows["b"]["certified_reachable_states"] = 10
    assert price() is None
    del rows["b"]["certified_reachable_states"]
    paths["new"] = "one"
    assert price()["price_seconds"] == 1.
    paths["new"] = "unseen"
    assert price() is None


def test_replay_prices_setup_and_can_switch_with_remaining_work():
    from multigpubfs.experiment_design import replay_choice

    times = {"quick_start": [0., 1., 2.], "quick_kernel": [0., .01, .02]}
    rows = {k: dict(scope="MATCHED_PREFIX", reason="PROFILE_LAYER_LIMIT",
                    layer_sizes=[1, 1, 1], wall_seconds=wall)
            for k, wall in (("quick_start", 2.), ("quick_kernel", 20.))}
    def choose():
        return replay_choice(rows, times, list(rows), "quick_kernel", 1000.)
    assert choose()["selected"] == "quick_start"
    rows["quick_start"]["fixed_domain"] = {"domain": 1000}
    assert choose()["remaining_inputs"] is None
    rows["quick_start"]["certified_reachable_states"] = 1000
    assert choose()["remaining_inputs"] == 998
    assert choose()["selected"] == "quick_kernel"
    rows["quick_start"]["certified_diameter_bound"] = 11
    assert choose()["remaining_layer_ceiling"] == 10
    rows["quick_start"]["certified_layer_count"] = 12
    assert choose()["remaining_layers"] == 10
    assert choose()["layer_model"] == "CERTIFIED_LAYERS"
    rows["quick_start"]["certified_layer_count"] = 3
    assert choose() is None
    del rows["quick_start"]["certified_layer_count"]
    del rows["quick_start"]["certified_diameter_bound"]
    rows["quick_kernel"]["certified_reachable_states"] = 999
    assert choose() is None
    for row in rows.values():
        row.pop("certified_reachable_states")
    rows["quick_start"].pop("fixed_domain")
    for row in rows.values():
        row["layer_sizes"] = [1, 100, 10000]
    assert choose()["selected"] == "quick_kernel"
    rows["quick_kernel"]["reason"] = "TIME_LIMIT"
    assert choose() is None


def test_full_domain_frontier_has_only_one_expansion_left():
    from multigpubfs.experiment_design import replay_choice
    from multigpubfs.pilot_value import _layer_paths

    sizes = [1, 2, 4, 8, 16]
    assert _layer_paths(sizes, [], {"a": 16, "b": 17, "c": 18}, 18) == [1, 2, 3]
    times = {"a": [0., 1., 2., 3., 4.], "b": [0., .2, .8, 2., 5.]}
    rows = {k: dict(scope="MATCHED_PREFIX", reason="PROFILE_LAYER_LIMIT",
                    layer_sizes=sizes, wall_seconds=ts[-1]) for k, ts in times.items()}
    def price():
        return replay_choice(rows, times, list(rows), "a", 100., domain=sum(sizes))
    inferred = price()
    rows["a"].update(certified_reachable_states=sum(sizes), certified_layer_count=len(sizes))
    exact = price()
    assert inferred["replay_ranges_seconds"] == exact["replay_ranges_seconds"]
    assert inferred["replay_regret_seconds"] == exact["replay_regret_seconds"]
    for domain in (None, sum(sizes) ** 2):
        result = replay_choice(rows, times, list(rows), "a", 100., domain=domain)
        assert result["remaining_inputs"] == sizes[-1]
        assert result["replay_ranges_seconds"] == exact["replay_ranges_seconds"]
        assert result["input_scenarios"]["box"] == sizes[-1]
    del rows["a"]["certified_reachable_states"]
    del rows["a"]["certified_layer_count"]
    rows["b"]["certified_diameter_bound"] = len(sizes) - 1
    bounded = replay_choice(rows, times, list(rows), "a", 100., domain=None)
    assert bounded["replay_ranges_seconds"] == exact["replay_ranges_seconds"]
    rows["a"]["certified_reachable_states"] = sum(sizes) + 1
    assert replay_choice(rows, times, list(rows), "a", 100., domain=None) is None


def test_placement_ratio_requires_same_order_and_measured_storage_pair():
    from multigpubfs.experiment_design import placement_value
    groups = {k: ("library", (7, 2) if k in ("a", "b") else (7,)) for k in "abcd"}
    reports = {}
    stamps = {}
    for k in "abc":
        reports[k] = dict(scope="MATCHED_PREFIX", reason="PROFILE_LAYER_LIMIT",
            layer_sizes=[1, 4, 16, 64, 256], wall_seconds=4.,
            fixed_domain=dict(owner_ends=[10] if k == "c" else [5, 10]),
            orbit_execution=dict(devices=list(groups[k][1]), cuda_library_sha256="lib",
                topspin_coordinates=[1, 0], topspin_rank_layout="permutations",
                orbit_storage_bits_per_state=2 if k == "a" else 3))
        stamps[k] = list(range(5))

    def quote():
        return placement_value("a", "d", [10], groups, {"c": "b", "d": "a"}, reports,
                               stamps, 1 << 30, 100.)
    reports["c"]["wall_seconds"] = 400.
    assert not quote()["probe"]
    reports["c"]["wall_seconds"] = .04
    stamps["c"] = [i * .01 for i in range(5)]
    assert quote()["probe"]
    reports["b"]["orbit_execution"]["devices"].reverse()
    assert quote() is None


def test_intervention_commits_one_fallback_and_switch_before_work_is_known():
    from multigpubfs.experiment_design import _price_interventions

    # The fast-start plan loses on long continuations. A trial finishing
    # within the common wall limit can still lose on the short path.
    phase = dict(path_0=((1.,), 1., 0., 100., {"startup": 1., "steady": 2.}),
                 path_1=((1.,), 1., 0., 101., {"startup": 201., "steady": 30.}))
    row = dict(posteriors={"stationary": phase})
    cap, net = _price_interventions([row], 1.)
    assert row["incumbent"] == "steady"
    assert row["fallback_regret_seconds"] == {"startup": 171., "steady": 0.}
    assert 0 < cap <= row["switch_wall_seconds"]
    short, long = phase.values()
    assert short["switch_probability"] == long["switch_probability"]
    assert short["switch_probability"] > short["probability_better_and_finished"]
    assert short["expected_gain_seconds"] < 0
    assert net[0] == (short["net_seconds"] + long["net_seconds"]) / 2


def test_intervention_uses_pending_frontier_even_if_physical_box_is_full():
    count = sum([1, 4, 16, 64, 256])
    tight = request(capacity=count)["s"]
    loose = request(exact=count)["s"]
    assert tight["net_range_seconds"] == loose["net_range_seconds"]
    assert tight["budget_seconds"] == loose["budget_seconds"]
    for row in loose["support"]:
        assert set(row["future_inputs"].values()) == {256}


def test_depth_decision_prices_censoring_and_controls_before_optional_launch():
    from multigpubfs.experiment_design import depth_purchase

    sizes = [1, 1, 1]
    stamps = {k: [0., .5, 1.] for k in ("a", "b")}
    rows = {k: dict(scope="MATCHED_PREFIX", reason="PROFILE_LAYER_LIMIT",
                    layer_sizes=sizes, wall_seconds=1.25,
                    certified_reachable_states=102, certified_layer_count=102) for k in stamps}

    def price(cap, group=("new",)):
        return depth_purchase(rows, stamps, ["a", "b"], group, 1000., probe_cap=cap)

    blocked = price(.125)
    assert blocked["decision"] == "PRODUCTIVE_PROBE"
    assert blocked["acquisition"]["net_seconds_range"] == [-.125, -.125]
    useful = price(10.)
    assert useful["decision"] == "KEEP_SCREEN"
    quote = useful["acquisition"]
    assert .25 < quote["cap_seconds"] <= 10.
    assert quote["net_seconds_range"][0] > 0 and quote["launches"] == 2
    bundle = price(10., ("new", "control"))
    assert bundle["acquisition"]["sibling_seconds"] == 1.25
    assert bundle["acquisition"]["net_seconds_range"][0] == quote["net_seconds_range"][0] - 1.25
    rows["a"].update(certified_reachable_states=3, certified_layer_count=3)
    rows["b"].update(certified_reachable_states=3, certified_layer_count=3)
    assert price(10.)["decision"] == "PRODUCTIVE_PROBE"


def test_depth_survival_update_is_path_and_observation_specific():
    from multigpubfs.experiment_design import depth_purchase
    from math import isclose

    stamps = {k: [0., .5, 1.] for k in ("a", "b")}
    rows = {k: dict(scope="MATCHED_PREFIX", reason="PROFILE_LAYER_LIMIT",
                    layer_sizes=[1,1,1], wall_seconds=1.25,
                    certified_reachable_states=102, certified_layer_count=102) for k in stamps}
    paths = dict.fromkeys(("a", "b", "first", "next"), ("library", (1,0)))

    def quote(key, previous=()):
        return depth_purchase(rows, stamps, list(rows), [key], 1000., probe_cap=.5,
                              launch_paths=paths, previous=previous)["acquisition"]

    first = quote("first")
    assert first["cap_seconds"] == .5
    timeout = dict(candidate="first", depth_prediction=first, reason="PILOT_DEADLINE", wall_seconds=.75)
    updated = quote("next", [timeout])
    assert updated["launches"] == 2 and updated["censored_launches"] == 1
    assert updated["censored_exposure_seconds"] == [.25, .25]
    assert updated["cap_seconds"] == .5
    # Two completions, one censored interval and a quarter second of setup.
    assert isclose(updated["finish_probability_range"][0], 1 - (2.25 / 2.5)**2)
    assert updated["finish_probability_range"][1] < first["finish_probability_range"][0]
    for excluded in (dict(timeout, wall_seconds=.49), dict(timeout, admission="MEMORY"),
                     dict(timeout, depth_prediction=dict(first, depth=3))):
        assert quote("next", [excluded]) == quote("next")
    paths["first"] = ("library", (0,1))
    assert quote("next", [timeout]) == quote("next")
