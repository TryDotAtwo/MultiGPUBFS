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
