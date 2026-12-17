"""Recovery must preserve the deepest readable all-state archive."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from multigpubfs import GraphDefinition
from multigpubfs.capacity_recovery import archive_restart_eligible, local_recovery
from multigpubfs.memory_admission import TraversalArm, TraversalMemory, WorkerPlan
from multigpubfs.traversal_receipt import iter_archived_states, write_analytic_state_archive, write_state_archive


def _sealed_run(folder, depth, *, disk_stop=False):
    graph = GraphDefinition.matrix(2, 1, [([1, 1, 0, 1], 7)], [0, 1])
    orbit = SimpleNamespace(iter_layer_states=lambda d: [(d, 1)])
    layers = [1] * (depth + 1)
    folder.mkdir()
    rank, *_ = write_analytic_state_archive(
        folder, graph, orbit, layers, None, count_complete=False, sample_limit=1)
    report = dict(status="INCOMPLETE", world=1, graph_digest=graph.digest(), layer_sizes=layers)
    if disk_stop:
        report.update(reason="STATE_ARCHIVE_DISK_BUDGET", layer_sizes=layers + [1],
                      state_archive_failed_depth=depth + 1)
    else:
        report.update(reason="RESOURCE_10", segment_memory_by_rank=[
            dict(resource_detail=dict(reason="segment_budget", completed_depth=depth))])
    write_state_archive(folder, report, [rank])
    return report


@pytest.mark.parametrize("retry_depth", [0, 1, 3])
def test_archive_recovery_compares_committed_files_before_replacing_counts(tmp_path, retry_depth):
    output = tmp_path / "run"
    first = _sealed_run(output, 1)
    base = TraversalMemory("segmented24", "batch", "base", {})
    arms = dict(current=TraversalArm(base, "balanced"))
    for key, vram in (("hash_index_mapped", "0"), ("hash_index_hybrid", None)):
        workers = WorkerPlan(hash_index_host_bytes="1000000", hash_index_vram_bytes=vram)
        arms[key] = TraversalArm(replace(base, workers=workers), "maxmemory")
    launched = []

    def launch(arm, folder, seconds, *, archive_budget):
        assert archive_budget > 0
        launched.append(arm)
        return _sealed_run(folder, retry_depth, disk_stop=True)

    result, selection = local_recovery(
        output, first, {"selected": "current"}, arms, dict.fromkeys(arms, True), launch,
        deadline=None, save_all_states=True, archive_env={}, readmit=lambda *args: (True, None))
    assert len(launched) == 1
    assert result["status"] == "INCOMPLETE"
    chosen = "hash_index_mapped" if retry_depth > 1 else "current"
    assert selection["selected"] == chosen
    evidence = result["capacity_recovery"]
    depth = max(1, retry_depth)
    assert evidence["archive_completed_through_depth"] == depth
    assert evidence["completed_depth"] == (retry_depth + 1 if retry_depth > 1 else 1)
    assert [(a["completed_depth"], a["archive_completed_through_depth"]) for a in evidence["attempts"]] == [
        (1, 1), (retry_depth + 1, retry_depth)]
    assert list(iter_archived_states(output, result["state_archive"], depth)) == [(depth, 1)]
    with pytest.raises(IndexError, match="STATE_ARCHIVE_DEPTH_UNAVAILABLE"):
        list(iter_archived_states(output, result["state_archive"], depth + 1))


def test_archive_recovery_rejects_ambiguous_stops_and_inconsistent_boundaries(tmp_path):
    first = _sealed_run(tmp_path / "base", 1)
    second = _sealed_run(tmp_path / "retry", 3, disk_stop=True)
    assert not archive_restart_eligible(first, dict(second, reason="STATE_ARCHIVE_LAYER"))
    with pytest.raises(RuntimeError, match="DISK_PREFIX_UNVERIFIED"):
        archive_restart_eligible(first, dict(second, state_archive_failed_depth=None))
    with pytest.raises(RuntimeError, match="STATE_ARCHIVE_TRAVERSAL_PREFIX"):
        archive_restart_eligible(first, dict(second, state_archive_failed_depth=3))
    with pytest.raises(RuntimeError, match="DISK_PREFIX_UNVERIFIED"):
        archive_restart_eligible(first, dict(second, state_archive=dict(second["state_archive"], rows=99)))
