import pytest

from multigpubfs.segmented_profile import select_batch_pilot


@pytest.mark.parametrize("case", [
    "matched", "bitmap", "planned-cuts-changed", "live-cuts-changed",
    "rank-cuts-disagree", "invalid-cuts", "wrong-short-prefix",
    "deadline-at-seed", "complete-at-seed", "expensive", "reset-disagrees",
    "same-pace", "expensive-switch",
])
def test_external_batch_pilots_compare_commits_from_every_rank(case):
    # Two short followed by two long input layers give a meaningful
    # growth scenario, even after paying both first-layer setup costs.
    exact = [1, 2, 4, 300, 600, 1200]
    now = [0.0]

    def admission(batch, capacity=65536, cut=1 << 31):
        plan = {"batch": batch, "queue_capacity": 2 * batch, "shards": 4, "world": 2, "capacity": capacity}
        return {"graph_digest": "fixture", "devices": [0, 0], "owner_cuts": [0, cut, 1 << 32],
                "plan": plan, "rank_plans": [plan, plan]}

    attempted = []

    def probe(batch, deadline):
        if len(attempted) >= 2:
            return None
        attempted.append(batch)
        anchor = len(attempted) == 1
        cut = 1 << (29 if not anchor and case == "planned-cuts-changed" else 30)
        candidate = admission(batch, capacity=32768, cut=cut)
        if anchor or case == "same-pace":
            timings = ([0, 10, 11, 12, 13, 14], [0, 1, 2.5, 4, 5.5, 7])
        elif case == "wrong-short-prefix":
            timings = ([0, 1], [0, 2])
        elif case == "reset-disagrees":
            timings = ([0, 1, 1.1, 1.2, 3.2], [0, 1, 1.1, 1.2, 3.2])
        elif case == "expensive-switch":
            timings = ([0, 20, 20.5, 21, 22], [0, 1, 2, 2.5, 3.5])
        else:
            timings = ([0, 10, 10.5, 11, 12], [0, 1, 2, 2.5, 3.5])
        now[0] += 999 if case == "expensive" else max(t[-1] for t in timings)
        assert now[0] <= deadline
        reports = []
        for rank, stamps in enumerate(timings):
            if case.endswith("-at-seed"):
                stamps = [0]
            sizes = exact[:len(stamps)]
            if not anchor and case == "wrong-short-prefix":
                sizes[-1] += 1
            bitmap = case == "bitmap"
            memory = {"admitted_batch": batch}
            if not bitmap:
                live_cut = 1 << 30
                if not anchor and (case == "live-cuts-changed" or case == "rank-cuts-disagree" and rank == 1):
                    live_cut = 1 << 29
                if not anchor and case == "invalid-cuts":
                    live_cut = 0
                memory["admitted_owner_cuts"] = [0, live_cut, 1 << 32]
            reports.append({"rank": rank, "world": 2, "device": 0, "plan": candidate["rank_plans"][rank],
                            "graph_digest": "fixture",
                            "backend": "EXPERIMENTAL_PERMUTATION_BITMAP" if bitmap else "EXPERIMENTAL_SEGMENTED24",
                            "segment_strategy": "warp", "segment_memory": memory,
                            "status": "INCOMPLETE", "reason": "PROFILE_LAYER_LIMIT",
                            "layer_sizes": sizes, "layer_committed_seconds": stamps})
            if case == "deadline-at-seed":
                reports[-1].update(reason="DEADLINE")
            if case == "complete-at-seed":
                reports[-1].update(status="COMPLETE", reason="FRONTIER_EXHAUSTED")
        return candidate, reports, 0.5

    def choose(base):
        return select_batch_pilot(base, probe, deadline=1000., clock=lambda: now[0])

    if case == "wrong-short-prefix":
        with pytest.raises(RuntimeError, match="EXTERNAL_PROFILE_PREFIX_MISMATCH"):
            choose(admission(64))
        assert len(attempted) == 2 and 0 < attempted[-1] < 64
        return
    if case in ("rank-cuts-disagree", "invalid-cuts"):
        with pytest.raises(RuntimeError, match="EXTERNAL_PROFILE_OWNER_CUTS_MISMATCH"):
            choose(admission(64))
        assert len(attempted) == 2 and 0 < attempted[-1] < 64
        return

    baseline = admission(64)
    selected, receipt = choose(baseline)
    if case.endswith("-at-seed"):
        assert attempted == [64] and not receipt["measured"]
        if case == "deadline-at-seed":
            assert selected is None and receipt["selected_batch"] is None
            assert receipt["status"] == "EXTERNAL_PROFILE_REFERENCE_UNAVAILABLE"
        else:
            assert selected is baseline and receipt["selected_batch"] == 64
        return
    if case == "expensive":
        assert selected is baseline and attempted == [64] and not receipt["measured"]
        assert receipt["offers"] and not receipt["offers"][0]["probe"]
        return
    assert attempted == receipt["attempted_batches"][:2] and 0 < attempted[1] < attempted[0]
    assert receipt["offers"][0]["probe"] is True
    if case in ("planned-cuts-changed", "live-cuts-changed"):
        assert selected is baseline and not receipt["measured"]
        assert receipt["pilots"][1]["comparison"] == "INCOMPARABLE_GEOMETRY"
        if case == "live-cuts-changed":
            assert receipt["pilots"][1]["admitted_owner_cuts"] == [0, 1 << 29, 1 << 32]
        return
    if case == "same-pace":
        assert selected is baseline and receipt["measured"]
        assert len(receipt["attempted_batches"]) == 2
        assert receipt["offers"][-1]["reason"] == "OBSERVED_BATCH_SPREAD_DOES_NOT_PAY"
        return
    if case == "expensive-switch":
        assert selected is baseline and receipt["measured"]
        assert receipt["pilots"][1]["switch_net_seconds"] < 0
        return
    if case == "reset-disagrees":
        assert selected is baseline and receipt["measured"]
        assert not receipt["pilots"][1]["rate_evidence"]["improves"]
        return
    assert selected["plan"]["batch"] == receipt["selected_batch"] == attempted[1]
    assert receipt["common_depth"] == 4 and receipt["common_layer_sizes"] == exact[:5]
    assert receipt["scores_seconds"][:2] == [4.5, 2.5]
    expected_cuts = None if case == "bitmap" else [0, 1 << 30, 1 << 32]
    assert all(trial["admitted_owner_cuts"] == expected_cuts for trial in receipt["pilots"][:2])


def test_batch_candidates_follow_committed_input_work_and_rank_distribution():
    from multigpubfs.segmented_profile import _next_width, _source_ceiling

    # The final frontier is pending. It cannot supply observations for any
    # candidate here. Multiplying by two converts parents to directed edges.
    sizes = [1, 4, 6, 10**9]
    reports = [{"segment_memory": {"traversal_active_generators": 2,
                                    "exact_batch_committed_candidates": row}}
               for row in ([0, 2, 6, 12], [0, 0, 4, 10])]
    assert _source_ceiling(sizes, [64, 64], reports) == (3, "EXACT_ROUTE_PARENT_COUNTS")
    reports[0]["segment_memory"]["exact_batch_committed_candidates"][-1] += 2
    assert _source_ceiling(sizes, [64, 64], reports) == (6, "GLOBAL_INPUT_UPPER_BOUND")
    # A lazily split interval can eventually expose every distinct smaller
    # width. The protocol, not a predefined attempt count, owns cancellation.
    for limit in (1, 2, 17):
        tried = [limit]
        while (candidate := _next_width(limit, tried)) is not None:
            assert 0 < candidate < limit and candidate not in tried
            tried.append(candidate)
        assert sorted(tried) == list(range(1, limit + 1))
