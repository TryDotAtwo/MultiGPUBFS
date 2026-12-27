from multigpubfs.execution_selection import _owner_followups


def test_price_repeated_owner_maps_before_scheduling_them():
    layers = [1, 2, 4, 8, 16]
    prior = dict(matched_layer_sizes=layers, attempts=[], compared_seconds={})
    order = ["base", "best", "other", "protected", "late", "control"]
    for key in order:
        blocks = [2., .5] if key == "late" else [1., 1.]
        prior["attempts"].append(dict(candidate=key, rank_geometry=[1], layer_sizes=layers,
                                      scope="MATCHED_PREFIX", reason="PROFILE_LAYER_LIMIT",
                                      matched_commit_blocks=blocks, wall_seconds=30.))
        prior["compared_seconds"][key] = sum(blocks)
    eligible = dict.fromkeys(order[1:-1], "control")

    def plan(deps):
        return _owner_followups(order, eligible, {"base", "protected", "control"}, deps,
                                prior, {}, 500.)

    ranked, offered = plan({})
    assert ranked == ["base", "best", "control", "protected", "late", "other"]
    assert list(offered) == ["other"]
    assert offered["other"]["witness"] == "best"
    assert plan({"control": ["protected"]}) == (order, {})
    prior["attempts"][2]["rank_geometry"] = [2]
    assert plan({}) == (order, {})
