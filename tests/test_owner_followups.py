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


def test_final_round_needs_fresh_owner_contrast(monkeypatch, tmp_path):
    from time import monotonic
    from multigpubfs import execution_selection as selector, GraphDefinition

    graph = GraphDefinition.matrix(2, 1, [([2, 0, 0, 1], 128), ([2, 1, 0, 1], 128)], [0, 1])
    clock = [monotonic()]
    monkeypatch.setattr(selector, "monotonic", lambda: clock[0])
    first, second, parent = "ranked_dense_owner", "ranked_dense_owner_1", "ranked_dense"
    order = ["current", first, second, parent]
    sizes = [1, 1, 2, 4, 8]
    prior = dict(matched_layer_sizes=sizes, attempts=[], compared_seconds=dict.fromkeys(order, 2.))
    for key in order:
        prior["attempts"].append(dict(candidate=key, scope="MATCHED_PREFIX",
                                      reason="PROFILE_LAYER_LIMIT", layer_sizes=sizes,
                                      matched_commit_blocks=[1., 1.], rank_geometry=[1], wall_seconds=30.))
    calls = []

    def launch(key, path, depth, deadline, **kw):
        calls.append(key)
        clock[0] += 30.
        return dict(status="INCOMPLETE", reason="PROFILE_LAYER_LIMIT", layer_sizes=sizes+[16],
                    layer_committed_seconds=[0., .1, .2, .4, .8, 1.6], bfs_seconds=1.6,
                    rank_plans=[dict(world=1, shards=1, batch=1, queue_capacity=1, capacity=128, state_bytes=4)])

    _, evidence = selector._compare_execution(
        graph, order, "balanced", clock[0]+500, launch, pilot_depth=5, pilot_directory=tmp_path,
        owner_screen=prior, dense_domains=dict.fromkeys(order[1:], 128),
        reference_prefix=dict(layer_sizes=sizes, stop="WORK_LIMIT"))
    assert calls == ["current", first, parent], (calls, evidence.get("owner_followups"))
    assert set(evidence["owner_replay_values"][second]["observations"]) == {parent, first}
