"""Counterfactual decisions from the information available before a launch."""
from multigpubfs.experiment_design import experiment_values, factors


def request(*, slow=False, overhead=0., mismatch=False, censored=False, required=False):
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
    if mismatch:
        report["q"]["admitted_batches"] = [32]
    if censored:
        report["p"]["reason"] = "DEADLINE"
    return experiment_values(["t", "s"], {"s": ["r"]}, choices, report, stamps,
                             dict.fromkeys(choices, 1 << 30), 100., protected={"s"} if required else ())


def test_intervention_repriced_on_current_work_and_total_wall():
    priced = request()
    assert set(priced) == {"s"} and priced["s"]["probe"]
    assert priced["s"]["net_range_seconds"][0] > 0
    assert not request(slow=True)["s"]["probe"]
    assert not request(overhead=80.)["s"]["probe"]
    assert not request(mismatch=True)
    assert not request(censored=True)
    assert not request(required=True)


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
