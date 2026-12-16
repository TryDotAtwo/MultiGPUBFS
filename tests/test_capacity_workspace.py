import pytest

from multigpubfs.capacity_recovery import recovery_portfolio
from multigpubfs.memory_admission import TraversalArm, TraversalMemory, WorkerPlan


@pytest.mark.parametrize("case,first", [
    ("rectangular", "hash_capacity_geometry"),
    ("one-small-queue", "hash_index_mapped"),
    ("compact", "hash_index_mapped"),
    ("unknown-layout", "hash_index_mapped"),
    ("full-pilot", "hash_index_mapped"),
])
def test_queue_must_beat_resident_index_on_every_rank_before_preferring_it(case, first):
    base = TraversalMemory("segmented24", "batch", "default", {})
    mapped = TraversalMemory("segmented24", "batch", "mapped", {},
                             WorkerPlan(hash_index_host_bytes="1000000", hash_index_vram_bytes="0"))
    arms = {"current": TraversalArm(base, "balanced"), "hash_index_mapped": TraversalArm(mapped, "maxmemory")}
    rows = [
        dict(rank=i, admitted_batch=128, actual_queue_capacity=1024, segment_index_allocated_bytes=40000,
             queues_allocated_bytes=6 * (4 + 1024 * 480)) for i in range(2)
    ]
    rows[0]["resource_detail"] = dict(reason="segment_budget", completed_depth=1)
    if case == "one-small-queue":
        rows[1]["segment_index_allocated_bytes"] = 2_000_000
    if case == "unknown-layout":
        rows[1]["queues_allocated_bytes"] -= 1
    report = dict(world=2, status="INCOMPLETE", reason="RESOURCE_10", layer_sizes=[1, 7],
                  rank_plans=[dict(shards=1, batch=128, compact_transport=case == "compact")] * 2,
                  segment_memory_by_rank=rows)
    execution = {"selected": "current"}
    if case == "full-pilot":
        execution["attempts"] = [dict(candidate="hash_index_mapped", scope="FULL_BFS", native_seconds=1)]
    pending, geometry = recovery_portfolio(report, execution, arms, dict.fromkeys(arms, True),
                                           save_all_states=False, generators=8)
    assert pending[0] == first
    assert len(pending) == len(set(pending)) == 2
    if case == "rectangular":
        assert [row["estimated_queue_savings"] for row in geometry["estimates_by_rank"]] == [6 * 512 * 480] * 2
