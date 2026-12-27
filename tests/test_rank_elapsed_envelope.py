from multigpubfs.traversal_receipt import merge_rank_traversal
from multigpubfs.execution_selection import _committed_times


def test_prefix_clocks_cover_every_rank_without_adding_unrelated_stalls():
    layers = [1, 2, 3]
    config = dict(devices=[0, 1], rank_plans=[{}, {}])
    reports = [dict(rank=i, world=2, device=i, plan={}, layer_sizes=layers,
                    layer_seconds=delta, layer_committed_seconds=clock,
                    status="INCOMPLETE", reason="PROFILE_LAYER_LIMIT",
                    setup_seconds=0., bfs_seconds=clock[-1])
               for i, (delta, clock) in enumerate([([3., 1.], [0., 3., 4.]),
                                                  ([1., 4.], [0., 1., 5.])])]

    def read():
        row, _ = merge_rank_traversal(reports, [dict(current=[], previous_small=[])] * 2,
                                      config, error_prefix="TEST", segmented=False, bitmap=False)
        assert row["layer_sizes"] == layers
        return _committed_times(row, layers)

    assert read() == [0., 3., 5.]
    for bad in (None, [0., 1.], [0., 2., 1.], [0., 1., 6.]):
        reports[1]["layer_committed_seconds"] = bad
        assert read() is None
