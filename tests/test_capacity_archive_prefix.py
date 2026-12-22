"""Recovery must preserve the deepest readable all-state archive."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from multigpubfs import GraphDefinition
from multigpubfs.capacity_recovery import archive_restart_eligible, local_recovery
from multigpubfs.memory_admission import TraversalArm, TraversalMemory, WorkerPlan
from multigpubfs.traversal_receipt import iter_archived_states, write_analytic_state_archive, write_state_archive


def _sealed_run(folder, depth, *, disk_stop=False, complete=False):
    graph = GraphDefinition.matrix(2, 1, [([1, 1, 0, 1], 7)], [0, 1])
    orbit = SimpleNamespace(iter_layer_states=lambda d: [(d, 1)])
    layers = [1] * (depth + 1)
    folder.mkdir()
    rank, *_ = write_analytic_state_archive(
        folder, graph, orbit, layers, None, count_complete=complete, sample_limit=1)
    report = dict(status="INCOMPLETE", world=1, graph_digest=graph.digest(), layer_sizes=layers)
    if complete:
        report.update(status="COMPLETE", reason="FRONTIER_EXHAUSTED")
    elif disk_stop:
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


@pytest.mark.parametrize("case", ["admission", "retry", "publish", "wrong-locator", "damaged-files"])
def test_archive_retry_error_only_exposes_the_retained_generation(tmp_path, case, monkeypatch):
    output = tmp_path / "run"
    first = _sealed_run(output, 1)
    base = TraversalMemory("segmented24", "batch", "base", {})
    arms = {"current": TraversalArm(base, "balanced")}
    for key, vram in (("hash_index_mapped", "0"), ("hash_index_hybrid", None)):
        workers = WorkerPlan(hash_index_host_bytes="1000000", hash_index_vram_bytes=vram)
        arms[key] = TraversalArm(replace(base, workers=workers), "maxmemory")
    failure = OSError("retry error")
    retained = []

    def readmit(key, arm, quota, best):
        assert quota > 0
        if case == "admission":
            raise failure
        return True, None

    def launch(arm, folder, seconds, *, archive_budget):
        if not retained:
            retained.append(_sealed_run(folder, 3))
            return retained[0]
        result = _sealed_run(folder, 6, complete=True)
        if case == "publish":
            def fail_swap(staged, published):
                assert published == output and staged == folder
                raise failure
            monkeypatch.setattr("multigpubfs.capacity_recovery._exchange_generation", fail_swap)
            return result
        if case == "wrong-locator":
            (output / "state-archive.json").write_bytes((folder / "state-archive.json").read_bytes())
        elif case == "damaged-files":
            (output / "states-all" / "states.bin").write_bytes(b"truncated")
        raise failure

    with pytest.raises(OSError) as caught:
        local_recovery(output, first, {"selected": "current"}, arms, dict.fromkeys(arms, True), launch,
                       deadline=None, save_all_states=True, archive_env={}, readmit=readmit)
    assert caught.value is failure
    *previous, failed = failure.capacity_attempts
    assert [a["archive_completed_through_depth"] for a in previous] == ([1] if not retained else [1, 3])
    assert failed == dict(candidate="hash_index_mapped" if not retained else "hash_index_hybrid",
                          stage="READMISSION" if not retained else "PUBLISH" if case == "publish" else "RETRY",
                          status="ERROR", reason="OSError")
    prefix = failure.capacity_best_prefix
    if case in ("wrong-locator", "damaged-files"):
        assert prefix is None
        return
    archive = (retained[0] if retained else first)["state_archive"]
    assert prefix["output"] == str(output)
    assert prefix["candidate"] == previous[-1]["candidate"]
    assert prefix["archive_manifest_sha256"] == archive["manifest_sha256"]
    depth = prefix["archive_completed_through_depth"]
    assert depth == previous[-1]["completed_depth"]
    assert list(iter_archived_states(output, archive, depth)) == [(depth, 1)]


@pytest.mark.parametrize("case", ["complete", "preseed", "replan", "missing-abi", "no-guard", "wrong-quota", "wrong-volume"])
def test_local_archive_restart_with_guarded_tmpfs(tmp_path, monkeypatch, case):
    from multigpubfs import host_memory
    from multigpubfs.execution_selection import confirms_execution
    from multigpubfs.memory_admission import (
        COLD_HISTORY_TMPFS_ABI, COLD_HISTORY_TMPFS_ARCHIVE_ABI, COLD_HISTORY_TMPFS_CGROUP_ABI, TMPFS_HISTORY_ARM,
    )

    graph = GraphDefinition.matrix(2, 1, [([1, 1, 0, 1], 7)], [0, 1])
    output = tmp_path / "run"
    cap = 4 << 20
    refusal = None
    if case in {"preseed", "replan"}:
        from multigpubfs.process_control import NativeGraphAdmissionError
        refusal = NativeGraphAdmissionError("no arena", "SEGMENTED_NO_CAPACITY")
        first, expected = None, cap
    else:
        first = _sealed_run(output, 1)
        retained = first["state_archive"]["ranks"][0]
        expected = cap - retained["states"]["bytes"] - retained["layers"]["bytes"]
    features = dict.fromkeys((
        "graph_save_all_states_v1", "graph_profile_state_archive_v1", "graph_state_archive_rank_budget_v1",
        "segmented_exact_cold_history_v1", "segmented_exact_exchange_v1", COLD_HISTORY_TMPFS_ABI,
        COLD_HISTORY_TMPFS_ARCHIVE_ABI, COLD_HISTORY_TMPFS_CGROUP_ABI,
    ), True)
    features["segmented_strategies_v1"] = {"batch": True}
    if case == "missing-abi":
        del features[COLD_HISTORY_TMPFS_ARCHIVE_ABI]
    arms = {"current": TraversalArm(TraversalMemory("segmented24", "batch", "base", {}), "balanced")}
    checked = []

    if case == "replan":
        dense = TraversalMemory("permutation_bitmap", "atomic", "DENSE", {"bitmap_frontier": "dense"})
        arms["ranked_dense"] = TraversalArm(dense, "maxmemory", 7)

    def inventory(path, *, medium):
        assert case != "missing-abi"
        common = dict(directory=str(path), ram_bytes=256 << 20, node="local")
        if medium == "split_archive":
            assert path == tmp_path
            return dict(common, disk_bytes=512 << 20)
        assert medium == "tmpfs" and path == "/dev/shm"
        return dict(common, tmpfs_device="0:42", tmpfs_bytes=64 << 20,
                    tmpfs_grouped_cgroup_identity=None if case == "no-guard" else "a" * 64)

    def readmit(key, arm, quota, best):
        if key == "ranked_dense":
            assert quota == cap
            return True, None
        assert key == TMPFS_HISTORY_ARM and quota == expected
        options, env = arm.memory.compile_launch({})
        assert options["transport"] == "exact" and arm.memory.strategy == "batch"
        assert env[host_memory.HISTORY_TMPFS_CGROUP_ENV] == "a" * 64
        assert host_memory.HISTORY_TMPFS_GROUPS_ENV not in env
        assert "MGBFS_SEGMENT_HISTORY_DISK_BYTES" not in env
        checked.append(key)
        return True, None

    def restart(arm, folder, seconds, *, archive_budget):
        nonlocal first, expected
        if arm is arms.get("ranked_dense"):
            first = _sealed_run(folder, 1)
            retained = first["state_archive"]["ranks"][0]
            expected = cap - retained["states"]["bytes"] - retained["layers"]["bytes"]
            return first
        assert checked == [TMPFS_HISTORY_ARM] and archive_budget == expected
        if first is not None:
            assert list(iter_archived_states(output, first["state_archive"], 1)) == [(1, 1)]
        result = _sealed_run(folder, 6, complete=True)
        budget = arm.memory.workers.cold_history
        split = dict(filesystem="ext4", device=folder.stat().st_dev + int(case == "wrong-volume"),
                     rank_budget_bytes=archive_budget + int(case == "wrong-quota"))
        history = dict(storage_medium="tmpfs", tmpfs_swap_guard="cgroup-v2-zero-swap",
                       tmpfs_swap_guard_verified=True, tmpfs_page_reserve_bytes=4096, rows=4,
                       storage_bytes=96, peak_storage_bytes_upper_bound=8192, tmpfs_budget_bytes=budget.tmpfs_bytes,
                       ram_budget_bytes=budget.ram_bytes, split_archive=split)
        result["segment_memory_by_rank"] = [dict(banks=3, segment_strategy="batch", exact_exchange=True,
                                                  state_archive_disk_budget_bytes=archive_budget,
                                                  exact_cold_history=history)]
        return result

    monkeypatch.setattr(host_memory, "cold_history_inventory", inventory)

    def recover():
        return local_recovery(
            output, first, {"selected": "current"}, arms, dict.fromkeys(arms, True), restart,
            deadline=None, save_all_states=True, archive_graph=graph, capabilities=features,
            preseed_error=refusal, world=1,
            archive_env={host_memory.STATE_ARCHIVE_DISK_ENV: str(cap)}, readmit=readmit,
        )

    if case in {"wrong-quota", "wrong-volume"}:
        with pytest.raises(RuntimeError, match="CAPACITY_RECOVERY_SPLIT_ARCHIVE_MISMATCH"):
            recover()
        assert list(iter_archived_states(output, first["state_archive"], 1)) == [(1, 1)]
        return
    result, selection = recover()
    if case not in {"complete", "preseed", "replan"}:
        assert not checked and result["status"] == "INCOMPLETE"
        assert result["capacity_recovery"]["split_archive_excluded"] == (
            "SPLIT_ARCHIVE_UNSUPPORTED" if case == "missing-abi" else "SPLIT_ARCHIVE_STORAGE_UNVERIFIED")
        return
    assert selection["selected"] == TMPFS_HISTORY_ARM and result["status"] == "COMPLETE"
    attempts = result["capacity_recovery"]["attempts"]
    if refusal:
        assert attempts[0]["stage"] == "PRE_SEED"
    depths = ([None] if refusal else []) + ([1] if first else []) + [6]
    assert [row.get("archive_completed_through_depth") for row in attempts] == depths
    assert [list(iter_archived_states(output, result["state_archive"], d)) for d in range(7)] == [
        [(d, 1)] for d in range(7)]
    confirms_execution(selection, result)
    assert selection["production_cold_history_by_rank"][0]["split_archive"]["rank_budget_bytes"] == expected


def test_retry_charges_index_for_empty_owners_and_indivisible_rows():
    import json
    from multigpubfs.capacity_recovery import _archive_index_floor, _archive_restart_limits
    from multigpubfs.host_memory import archive_finalization_reserve

    sizes = [1] * 11
    report = dict(layer_sizes=sizes, state_archive=dict(ranks=[
        dict(states=dict(bytes=0), layers=dict(bytes=0)) for _ in range(2)]))
    records = [json.dumps(dict(depth=d, byte_offset=0, rows=0, bytes=0, sha256="0"*64),
                          separators=(",", ":")) + "\n" for d in range(12)]
    index = len("".join(records))
    assert _archive_index_floor(12) == index
    overhead = archive_finalization_reserve(4) + index
    # The next certified ball has 13 rows. At 6.5 rows per writer only
    # twelve whole rows fit. Unequal external caps can fit 6 and 7.
    free = 2 * overhead + 13 * 32
    volumes = [dict(free=free, limit=None) for _ in range(2)]
    assert _archive_restart_limits(4, report, volumes, None, required_rows=13, common=True) is None
    assert sorted(_archive_restart_limits(4, report, volumes, None, required_rows=13)) == [
        overhead + 6 * 32, overhead + 7 * 32]
    extra = [dict(v, free=free + 20) for v in volumes]
    assert sorted(_archive_restart_limits(4, report, extra, None, required_rows=13)) == [
        overhead + 6 * 32 + 10, overhead + 7 * 32 + 10]
    volumes[0]["limit"] = overhead + 6 * 32
    assert _archive_restart_limits(4, report, volumes, None, required_rows=13) == [
        overhead + 6 * 32, overhead + 7 * 32]
    assert _archive_restart_limits(4, report, volumes, None, required_rows=13, common=True) is None



@pytest.mark.parametrize("enough_disk", [True, False])
def test_mapped_series_retry_preserves_archive_until_publication(tmp_path, monkeypatch, enough_disk):
    from multigpubfs import capacity_recovery as recovery, host_memory

    output = tmp_path / "run"
    first = _sealed_run(output, 1)
    key = "hash_index_mapped"
    workers = WorkerPlan(hash_index_host_bytes="1000000", hash_index_vram_bytes="0")
    base = TraversalMemory("segmented24", "batch", "base", {})
    arms = {key: TraversalArm(replace(base, workers=workers), "maxmemory")}
    first["segment_memory_by_rank"][0].update(
        rank=0, hash_index_mapped_host_limit_bytes=1000000, hash_snapshot_mapped_peak_bytes=990000,
        resource_detail=dict(reason="hash_lookup_series_limit", completed_depth=1))
    monkeypatch.setattr(recovery, "recovery_portfolio", lambda *a, **kw: ([], None))
    monkeypatch.setattr(host_memory, "inventory", lambda: dict(available_bytes=6000000))
    env = {} if enough_disk else {host_memory.STATE_ARCHIVE_DISK_ENV: "1"}

    def launch(arm, folder, seconds, *, archive_budget):
        assert enough_disk and archive_budget > 0
        assert arm.memory.workers.hash_index_host_bytes == "1500000"
        assert list(iter_archived_states(output, first["state_archive"], 1)) == [(1, 1)]
        return _sealed_run(folder, 6, complete=True)

    result, _ = local_recovery(
        output, first, dict(selected=key), arms, {key: True}, launch,
        deadline=None, save_all_states=True, archive_env=env, readmit=lambda *args: (True, None))
    receipt = result["capacity_recovery"]
    assert receipt["selected_attempt_index"] == int(enough_disk)
    if enough_disk:
        assert receipt["attempts"][1]["snapshot_retry_limit_bytes_per_rank"] == 1500000
        assert result["status"] == "COMPLETE"
    else:
        assert receipt["blocked"] == "ARCHIVE_RESTART_BUDGET_UNAVAILABLE"
    depth = 6 if enough_disk else 1
    assert list(iter_archived_states(output, result["state_archive"], depth)) == [(depth, 1)]
