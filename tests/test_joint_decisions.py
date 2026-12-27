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
