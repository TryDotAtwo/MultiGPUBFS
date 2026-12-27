from multigpubfs.execution_selection import _priced_prefix_extension


def test_cohort_cost_counts_replays_and_keeps_production_prefix():
    sizes = [1, 2, 4]
    screen = dict(matched_layer_sizes=sizes, attempts=[
        dict(candidate=k, scope="MATCHED_PREFIX", reason="PROFILE_LAYER_LIMIT",
             layer_sizes=sizes, wall_seconds=wall, native_seconds=3.)
        for k, wall in (("a", 5.), ("b", 7.))])

    def price(seconds, arms=("a", "b"), degree=2, domain=None):
        return _priced_prefix_extension(screen, "a", arms, degree, domain, 20, seconds)

    # Next commit costs four parent-seconds on both arms and production.
    assert price(9 + 11 + 9)["depth"] == 2
    first = price(30)
    assert first["depth"] == 3
    assert first["cohort_seconds"] == 20
    assert first["production_prefix_seconds"] == 9
    assert price(30, ("a", "b", "control"))["depth"] == 2
    assert price(46)["depth"] == 4
    assert price(46, degree=3)["depth"] == 3
    assert price(46, degree=3, domain=10)["extra_parents_ceiling"] == 7
    screen["attempts"][0]["capacity_stop"] = True
    assert price(46) is None


def test_ordinary_launch_receives_priced_depth(tmp_path, monkeypatch):
    from multigpubfs import GraphDefinition, execution_selection as selector
    from time import monotonic

    # Synthetic timing trace. The graph supplies the API shape and degree only.
    graph = GraphDefinition.matrix(2, 1, [([1, 1, 0, 1], 2), ([1, 0, 1, 1], 2)], [0, 1])
    clock = [monotonic()]
    monkeypatch.setattr(selector, "monotonic", lambda: clock[0])
    calls = []
    end = clock[0] + 100

    def launch(key, path, depth, deadline, **kw):
        calls.append((key, depth, deadline))
        clock[0] += 2
        return dict(status="INCOMPLETE", reason="PROFILE_LAYER_LIMIT",
                    layer_sizes=[2**i for i in range(depth+1)], bfs_seconds=1.)

    _, result = selector.choose_execution(
        graph, ["current", "other", "third"], "balanced", end, launch,
        pilot_directory=tmp_path, reference_prefix=dict(layer_sizes=[1], stop="WORK_LIMIT"))
    assert "screening" in result, (calls, result.get("status"), result.get("final_round_skipped"))
    price = result["screening"]["prefix_extension"]
    assert calls[0][1] < price["depth"] == calls[-1][1] < selector._PILOT_DEPTH
    assert calls[-1][2] <= end - price["production_prefix_seconds"]


def test_information_ceiling_prices_only_discarded_comparisons():
    from math import exp, isclose

    sizes = [1, 2, 4, 8, 16]
    attempts = [dict(candidate=k, scope="MATCHED_PREFIX", reason="PROFILE_LAYER_LIMIT",
                     layer_sizes=sizes, wall_seconds=4., native_seconds=2.,
                     matched_commit_blocks=[1., 1.]) for k in ("a", "b")]
    screen = dict(matched_layer_sizes=sizes, attempts=attempts)

    def price(domain, **kwargs):
        return _priced_prefix_extension(screen, "a", ("a", "b"), 2, domain, 20, 100., **kwargs)

    result = price(sum(sizes))
    gains = result["information"]["fractional_gain_ceiling"]["b"]
    assert isclose(gains["reset"], exp(-1) / 2)
    assert isclose(gains["pooled"], 3 * exp(-2) * 2 / 5)
    assert result["stop"] == "PREFIX_REPLAY_EXCEEDS_INFORMATION"
    assert price(sum(sizes), can_retain=True)["depth"] > 4
    # A deeper exact prefix can rule out retention even with a callback.
    witnessed = _priced_prefix_extension(screen, "a", ("a", "b"), 2, 32, 5, 100.,
                                         can_retain=True, known_layers=[*sizes, 1])
    assert witnessed["stop"] == "PREFIX_REPLAY_EXCEEDS_INFORMATION"
    assert witnessed["proposed_depth"] == 5
    assert price(None)["depth"] > 4
    assert price(1000)["depth"] > 4
    attempts[1].pop("matched_commit_blocks")
    assert price(sum(sizes))["depth"] > 4


def test_shared_rank_bound_prices_a_hash_incumbent(monkeypatch, tmp_path):
    from time import monotonic
    from multigpubfs import GraphDefinition, execution_selection as selector

    graph = GraphDefinition.matrix(2, 1, [([2, 0, 0, 1], 128), ([2, 1, 0, 1], 128)], [0, 1])
    clock = [monotonic()]
    monkeypatch.setattr(selector, "monotonic", lambda: clock[0])
    # A synthetic timing stream with one cheap incumbent and expensive restart.
    def launch(key, path, depth, deadline, **kw):
        clock[0] += 10
        duration = 1. if key == "current" else 2.
        return dict(status="INCOMPLETE", reason="PROFILE_LAYER_LIMIT",
                    layer_sizes=[1]+[2**i for i in range(depth)], bfs_seconds=duration,
                    layer_committed_seconds=[duration*i/depth for i in range(depth+1)])

    domains = {"ranked_dense": 128}
    _, result = selector.choose_execution(
        graph, ["current", "other", "ranked_dense"], "balanced", clock[0]+500, launch,
        pilot_directory=tmp_path, reference_prefix=dict(layer_sizes=[1, 1, 2, 4], stop="WORK_LIMIT"),
        dense_domains=domains)
    screen = result.get("screening", result)
    bound = screen["followup_budget"]["opportunity"]
    assert bound["anchor"] == "current" and bound["domain"] == 128
    assert "current" not in domains
