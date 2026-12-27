from multigpubfs.execution_selection import _next_cold_comparison


def test_reprice_only_next_experiment_with_transitive_controls():
    controls = {"live": ("owed",), "compare": ("parent",), "parent": ("root",)}
    order = ["live", "compare", "root", "parent", "owed"]
    for tail in ([], ["optional"], ["optional", "other"]):
        assert _next_cold_comparison(order + tail, 0, {}, controls) == tuple(order[1:])
        assert _next_cold_comparison(order + tail, 0, {"parent", "owed"}, controls) == ("compare", "root")
    assert _next_cold_comparison(order, 0, set(order[1:]), controls) == ()


def test_refused_launch_does_not_consume_a_comparison_witness():
    from multigpubfs.execution_selection import _screen_offer

    def offer(prefix, tail, controls, completed=()):
        attempts = [dict(candidate=k, reason="NativeGraphAdmissionError", wall_seconds=.1)
                    for k in prefix]
        return _screen_offer(prefix + tail, len(prefix), attempts, controls, 2, 12.,
                             set(completed), "balanced")

    for refusals in (["a"], ["a", "b"], ["a", "b", "c"]):
        for optional in ([], ["later", "another"]):
            assert offer(refusals, ["reference", "other"] + optional, {}) == (6., None)
            controls = {"treatment": ("control",), "control": ("root",)}
            assert offer(refusals, ["treatment", "control", "root"] + optional,
                         controls) == (4., None)
            assert offer(refusals, ["treatment", "control", "root"] + optional,
                         controls, {"control", "root"}) == (12., None)
        assert offer(refusals, ["only"], {}) == (12., None)
    # A refused arm no longer needs witnesses of its own.
    assert offer(["refused"], ["left", "right", "unused"],
                 {"refused": ("unused",)}) == (6., None)
