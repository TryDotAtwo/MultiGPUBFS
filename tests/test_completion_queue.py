from multigpubfs.execution_selection import _next_cold_comparison


def test_reprice_only_next_experiment_with_transitive_controls():
    controls = {"live": ("owed",), "compare": ("parent",), "parent": ("root",)}
    order = ["live", "compare", "root", "parent", "owed"]
    for tail in ([], ["optional"], ["optional", "other"]):
        assert _next_cold_comparison(order + tail, 0, {}, controls) == tuple(order[1:])
        assert _next_cold_comparison(order + tail, 0, {"parent", "owed"}, controls) == ("compare", "root")
    assert _next_cold_comparison(order, 0, set(order[1:]), controls) == ()
