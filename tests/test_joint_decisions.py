from multigpubfs.execution_selection import _decision_cohorts, _joint_certified_replay


def test_shared_prerequisites_are_charged_once_and_missing_control_is_not_dropped():
    options = dict(_decision_cohorts(["base", "a", "control", "b", "c"], "a",
                                    {"a": ["control"], "b": ["control"], "c": ["missing"]}))
    assert options["b"] == ["base", "a", "control", "b"]
    assert "c" not in options


def test_unaffordable_full_group_can_still_buy_a_useful_pair():
    sizes = [1, 2, 4, 8, 16, 4096]
    def trial(key, blocks, overhead):
        return dict(candidate=key, scope="MATCHED_PREFIX", layer_sizes=sizes[:5],
                    matched_commit_blocks=blocks, native_seconds=sum(blocks),
                    wall_seconds=sum(blocks)+overhead, reason="PROFILE_LAYER_LIMIT")
    attempts = [trial("a", [.3, .7], .2), trial("b", [.6, .5], .2), trial("c", [1., 1.], 30.)]
    order = [r["candidate"] for r in attempts]
    def price(controls):
        return _joint_certified_replay(sizes, 4, "a", order, controls, attempts, 10.)
    offer = price({})
    assert offer["cohort"] == ["a", "b"] and offer["depth"] == 5
    assert offer["net_seconds"] > 0
    assert price({"b": ["c"]}) is None
    # A necessary control exceeds one third of the available wall even
    # before expansion, but the entire decision still fits.
    attempts[2] = trial("c", [.75, .75], 1.9)
    joint = price({"b": ["c"]})
    assert joint["cohort"] == ["a", "b", "c"]
    assert joint["launch_budgets"]["c"] > 10. / len(order)
    assert joint["net_seconds"] > 0


def test_joint_next_wave_uses_single_known_input_and_prices_the_whole_contrast():
    from multigpubfs.execution_selection import _joint_next_wave

    sizes = [1, 1, 1000, 1000, 1000]
    def trial(k, wall):
        return dict(candidate=k, scope="MATCHED_PREFIX", layer_sizes=sizes,
                    reason="PROFILE_LAYER_LIMIT", matched_commit_blocks=[.1, 1.],
                    native_seconds=1.1, wall_seconds=wall)
    screen = dict(attempts=[trial("a", 2.), trial("b", 2.), trial("c", 30.)],
                  matched_layer_sizes=sizes, timing_basis="native_seconds")
    def quote(deps, domain=None):
        return _joint_next_wave(screen, "a", ["a","b","c"], deps, domain, 20.)

    # Equal blocks give no posterior expected improvement under reset.
    assert quote({}) is None
    # A slow early phase followed by a much cheaper late phase can
    # reverse the comparison only when there is substantial future work.
    screen["attempts"][0]["matched_commit_blocks"] = [1., .1]
    screen["attempts"][1]["matched_commit_blocks"] = [1.09, .01]
    # A single jump followed by a plateau cannot fund a long suffix.
    assert quote({}) is None
    sizes[:] = [1, 1000, 1000000, 1000000000, 1000000000]
    # Rising width alone cannot justify a long suffix: the measured
    # leader actually got faster as work grew, so a constant barrier
    # still explains the observations without a positive per-input cost.
    assert quote({}) is None
    # With the same graph and wall costs, input-sensitive timings
    # support the trial even after charging the fixed layer component.
    screen["attempts"][0]["matched_commit_blocks"] = [.001, 1.]
    screen["attempts"][1]["matched_commit_blocks"] = [.00109, .1]
    offer = quote({})
    assert offer["cohort"] == ["a","b"] and offer["depth"] == len(sizes)
    assert offer["net_seconds"] > 0
    assert all(v["net_seconds"]["collapse"] < 0 for v in offer["scenarios"].values())
    screen["timing_basis"] = "heavy_commit_seconds"
    for row in screen["attempts"]:
        row["commit_seconds"] = sum(row["matched_commit_blocks"])
    assert quote({})["net_seconds"] == offer["net_seconds"]
    screen["timing_basis"] = "native_seconds"
    # With the same clocks and allocation, a proof that the current
    # frontier covers the remaining states removes the speculative gain.
    anchor = screen["attempts"][0]
    anchor["certified_diameter_bound"] = len(sizes) - 1
    assert quote({}) is None
    del anchor["certified_diameter_bound"]
    anchor["certified_reachable_states"] = sum(sizes)
    assert quote({}) is None
    anchor["certified_reachable_states"] = sum(sizes[:-1]) + 10**13
    exact = quote({})
    assert exact["work_samples"] == {"path_certified": 10**13}
    assert exact["launch_budgets"] == offer["launch_budgets"]
    del anchor["certified_reachable_states"]
    assert quote({"b": ["c"]}) is None
    # A control can cost more than an equal time share while the
    # complete experiment still fits. Its measured price is paid once.
    screen["attempts"][2]["wall_seconds"] = 9.
    joint = quote({"b": ["c"]})
    assert joint["challenger"] == "b"
    assert joint["launch_budgets"]["c"] > 9.
    from math import fsum, ulp
    assert abs(fsum(joint["launch_budgets"].values()) - 20.) <= ulp(20.)
    screen["attempts"][2]["wall_seconds"] = 30.
    assert quote({}, sum(sizes)) is None
    screen["attempts"][1]["reason"] = "DEADLINE"
    assert quote({}) is None


def test_owner_offer_uses_one_action_before_future_frontier_is_known():
    from math import isclose
    from multigpubfs.pilot_value import ownership_probe_value

    sizes = [1, 2, 4, 8, 6]
    # Short prefix favors the first plan, long suffix the second.
    measured = [("cheap_setup", sizes, [0., 1., 3., 7., 15.], 15.),
                ("cheap_work", sizes, [0., .5, 1.5, 3.5, 7.5], 30.)]
    offer = ownership_probe_value(measured, 1000, 200.)
    assert offer["remaining_states"]["path_0"] > 30 > offer["remaining_states"]["path_2"]
    assert offer["incumbent"] == "cheap_work"
    assert offer["switch_pace_cutoff"] == .5
    for model in offer["posteriors"].values():
        net = model["net_seconds"]
        # A fixed action has affine savings, even across the crossing.
        work = offer["remaining_states"]
        slopes = [(net[k] - net["frontier"]) / (n - work["frontier"])
                  for k, n in work.items() if n > work["frontier"]]
        assert slopes and all(isclose(v, slopes[0]) for v in slopes)
    assert ownership_probe_value(measured[::-1], 1000, 200.)["incumbent"] == "cheap_work"
    constrained = ownership_probe_value(measured, 1000, 200., eligible={"cheap_setup"})
    assert constrained["incumbent"] == "cheap_setup"
    assert constrained["incumbent_max_regret_seconds"] == 0
    assert constrained["observations"] == offer["observations"]
    assert constrained["posteriors"]["pooled"]["scale"] == offer["posteriors"]["pooled"]["scale"]


def test_measured_placement_reference_preserves_mandatory_controls():
    from multigpubfs.execution_selection import _measured_placement_reference
    screen = dict(status="MEASURED", scope="MATCHED_PREFIX",
                  placement_reference=dict(previous="cold", anchor="a", peer="b"),
                  compared_seconds={"a": 1., "b": .5})
    assert _measured_placement_reference(screen, "b", {})
    assert not _measured_placement_reference(screen, "b", {"b": ["cold"]})
    del screen["compared_seconds"]["a"]
    assert not _measured_placement_reference(screen, "b", {})


def test_shared_lease_preserves_each_public_observation(tmp_path, monkeypatch):
    import io, json, runpy, tarfile
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts/vast_bfs"))
    collect = runpy.run_path(str(root / "scripts/vast_bfs/transport.py"))["write_evidence"]
    record = runpy.run_path(str(root / "benchmarks/portability/observe.py"))["record"]
    plan = {"perm:3": dict(case="perm", gpus=3), "perm:2": dict(case="perm", gpus=2)}
    binding = dict(workload="portability", cases=list(plan), case_plan=plan, stand=dict(gpus=3))
    checkpoint = tmp_path / "comparison.json"
    record(checkpoint, {k: {} for k in plan})
    for key, row in plan.items():
        record(tmp_path / "row.json", dict(row, observation_id=key, status="COMPLETE"), checkpoint)
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w:gz") as tar:
        for name, value in {"status": dict(mode="gpu", phase="finished"), "hardware": {},
                            "source": binding, "comparison": json.loads(checkpoint.read_text())}.items():
            entry = tarfile.TarInfo(name + ".json")
            data = json.dumps(value).encode()
            entry.size = len(data)
            tar.addfile(entry, io.BytesIO(data))
    collect(raw.getvalue(), tmp_path / "paired.tgz", "gpu", binding)
    assert set(json.loads((tmp_path / "paired.json").read_text())) == set(plan)


def test_layer_evidence_survives_rounds_and_limits_work_before_pricing():
    import pytest
    from multigpubfs.execution_selection import _merge_graph_bounds, _check_graph_bounds
    from multigpubfs.pilot_value import production_work_samples

    sizes = [1, 2, 4, 8, 16]
    inherited = dict(certified_diameter_bound=5, wall_seconds=8)
    proof = _merge_graph_bounds(dict(certified_diameter_bound=8), inherited)
    assert proof == {"certified_diameter_bound": 5}
    # One pending wave and at most one more, not a three-wave replay.
    paths = production_work_samples(sizes, None, float("inf"), iter([proof]))
    assert set(paths.values()) == {16 + 32}
    proof = _merge_graph_bounds(proof, dict(certified_layer_count=len(sizes)))
    assert production_work_samples(sizes, None, float("inf"), [proof]) == {"path_certified": 16}
    assert not production_work_samples(sizes, None, float("inf"),
                                       [proof, dict(certified_reachable_states=sum(sizes)+1)])
    with pytest.raises(RuntimeError, match="INCONSISTENT_PREFIX_LAYER_BOUND"):
        _check_graph_bounds(sizes + [1], False, proof)
    with pytest.raises(RuntimeError, match="INCONSISTENT_PREFIX_LAYER_BOUND"):
        _check_graph_bounds(sizes[:-1], True, proof)


def test_live_last_frontier_pays_one_expansion_without_a_second_observation():
    from multigpubfs.pilot_value import completion_retry
    # Two observed unit inputs and one pending input. The reset posterior
    # gives P(T <= 2) = 2/3 and the pooled one gives 1 - (2/4)^2.
    def decide(wall, count=3):
        return completion_retry([1,1,1], [0.,1.,2.], count, wall, 2., 0.,
                                live=True, diameter_bound=2)
    result = decide(3.)
    assert result["decision"] == "EXTEND" and result["layer_scenarios"] == [1]
    assert result["reuse_probability_range"] == [2/3, .75]
    assert decide(3., 4) is None  # inconsistent reachable count at diameter
    assert completion_retry([1,1,100], [0.,1.,2.], 102, 2., 2., 0., live=True) is None


def test_replay_budget_uses_placement_prices_and_complete_control_unions():
    from multigpubfs.execution_selection import (
        _final_replay_prices, _priced_final_cohort, _replay_slots, _replay_fits)
    groups = {"base": ("worker", [1,0]), "fast": ("worker", (1,0)),
              "other": ("worker", (0,1)), "new": ("worker", (2,)),
              "control": ("worker", (1,0))}
    rows = [dict(candidate=k, wall_seconds=t, scope="MATCHED_PREFIX", layer_sizes=[1,3])
            for k, t in (("base", 2.), ("other", 90.), ("control", 1.))]
    order = ["base", "other", "fast", "control"]
    prices = _final_replay_prices([*order, "new"], rows, set(), groups, [1,3])
    assert prices == {"base": 2., "other": 90., "control": 1., "fast": 1.5}
    controls = {"fast": ["control"], "base": ["control"]}
    def choose(seconds, reusable):
        slots = _replay_slots(order, reusable, prices, seconds)
        return _priced_final_cohort(order, ["base"], [], controls, reusable, slots, set(),
            fits=lambda cohort: _replay_fits(cohort, reusable, prices, seconds))[0]
    assert choose(4.5, set()) == ["base", "fast", "control"]
    assert choose(4., set()) == ["base", "control"]
    assert choose(3.5, {"control"}) == ["base", "fast", "control"]
    assert not _replay_fits(["base", "new"], set(), prices, 2.)


def test_final_launch_window_reserves_asymmetric_prices_and_returns_slack():
    from multigpubfs.execution_selection import _replay_window
    prices = {"a": 7., "b": 1.}
    assert _replay_window("a", ["a","b"], prices, 10.) == 8.
    assert _replay_window("b", ["b","a"], prices, 10.) == 2.
    assert _replay_window("b", ["b"], prices, 4.) == 4.
    assert _replay_window("new", ["new","a","b"], prices, 11.) == 1.
    assert _replay_window("a", ["a","b"], prices, 4.) == 3.5
