"""Path recovery before publication. Native rank execution is substituted."""

from contextlib import nullcontext
import errno
import json
from pathlib import Path
from struct import pack
import subprocess
from types import SimpleNamespace

import pytest

from multigpubfs import launch, path_capacity, path_search
from multigpubfs.graph_definition import GraphDefinition


@pytest.mark.parametrize("mapped", [True, False])
def test_path_collective_uses_tightest_compatible_packet_limit(mapped, monkeypatch):
    monkeypatch.setattr(path_capacity, "mapped_hash_index_budget", lambda hosts: 1 << 26)
    rows = [dict(remaining=10, host=("node", 1 << 30), queue_cap=cap, previous_queue_rows=4096,
                 queue_only=dict(cap=cap, previous_queue_rows=4096)) for cap in (2048, 512)]
    if not mapped:
        rows[1]["mapped_index_blocked"] = "RAM_UNVERIFIED"
    plan = path_capacity._proposal(rows, None, None, False)
    assert plan["env"]["MGBFS_SEGMENT_QUEUE_CAP"] == "512"
    assert ("MGBFS_SEGMENT_HASH_HOST_BYTES" in plan["env"]) == mapped
    assert plan["previous_queue_rows"] == 4096
    rows[1]["previous_queue_rows"] = rows[1]["queue_only"]["previous_queue_rows"] = 1024
    assert path_capacity._proposal(rows, None, None, False)["blocked"] == "PACKET_PLAN_UNVERIFIED"


@pytest.mark.parametrize("case", [
    "nearest", "resident-window", "one-refusal", "mixed-votes", "secondary", "stale-phase",
    "path.json", "partial.csr", "survivor", "balanced", "pinned",
])
def test_local_path_replay_requires_unanimous_drained_memory_vote(tmp_path, monkeypatch, resources, case):
    from multigpubfs import generic_session, gpu_memory, host_memory, nccl_preflight
    from multigpubfs.process_control import NativeGraphAdmissionError

    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    output = tmp_path / "ranks"
    window = None
    if case == "resident-window":
        resources["MGBFS_SEGMENT_WINDOW_V1"] = "1"
        window = dict(max_length=1, disk_budget=1 << 20)
    if case == "pinned":
        resources["MGBFS_SEGMENT_MAX_RANK_STATES"] = "10"
    code = "SEGMENTED_LANE_ADMISSION_FAILED" if window else "SEGMENTED_BATCH_ROUTE_ADMISSION"
    admissions = []
    pool = SimpleNamespace(generation=1, workers=[], poisoned=False)
    pool.close_workers = pool.workers.clear

    def query(command, env, **kwargs):
        assert command[1] == "graph-info"
        admissions.append(env.get("MGBFS_SEGMENT_HASH_HOST_BYTES"))
        config = dict(graph_digest=graph.digest(), devices=[0, 1],
                      plan=_compact_plan(2, 4096, graph.generator_count))
        return subprocess.CompletedProcess(command, 0, json.dumps(config), "")

    def select(native, devices, env):
        if not window or len(admissions) > 1:
            assert not pool.workers and not pool.poisoned
            return None
        monkeypatch.setattr(generic_session, "_active", pool)
        for rank in range(2):
            worker = SimpleNamespace(root=tmp_path / f"worker-{rank}", rank=rank, device=rank,
                                     process=SimpleNamespace(pid=10 + rank, poll=lambda: 1))
            worker.root.mkdir()
            pool.workers.append(worker)
        return pool, 1, tuple(pool.workers), native, tuple(devices)

    def submit(argv, env, log, devices, *, _selection):
        rank, root = int(argv[4]), Path(argv[6])
        root.mkdir()
        if len(admissions) > 1:
            assert root.parent == output / "mapped-index"
            assert env["MGBFS_SEGMENT_QUEUE_CAP"] == "1024"
            reply = _nearest(found=True) if not window else dict(
                status="COMPLETE", stop_reason=None, graph_completed_through_depth=1,
                lineage_peak_bytes=8, lineage_csr_bytes=8, layer_rows=[1 - rank, rank],
                native_storage="SEGMENTED_LAYER_BATCH_HASH", native_exchange="COMPACT_PACKET",
                native_state_bytes=8)
            (root / "path.json").write_text(json.dumps(reply))
            return SimpleNamespace(pid=20 + rank, returncode=0, poll=lambda: 0)
        # The native collective broadcasts the first error even when rank 1
        # was ready or failed for an entirely different reason.
        votes = Path(argv[5] + ".segmented-host")
        votes.mkdir(exist_ok=True)
        detail = f"{code} required_bytes={16 + rank}"
        if rank and case in ("one-refusal", "mixed-votes"):
            detail = None if case == "one-refusal" else "TRANSPORT_FAILURE"
        (votes / f"memory-rank-{rank}.json").write_text(json.dumps(
            dict(schema=1, phase="memory", world=2, rank=rank, error=detail, descriptor=None)))
        message = f"SEGMENTED_HOST_FAILURE phase=memory rank=0 error={code} required_bytes=16"
        stage = "segmented-host-memory"
        fault = dict(phase=stage, kind="host", call="host-agreement", code=-1, message=message,
                     rank=rank, device=rank, layer=None, last_completed_layer=None)
        phase = dict(schema=1, rank=rank, device=rank, pid=10 + rank, entered={stage: 1}, phase=stage,
                     sequence="", native_error=fault, native_last_error=fault, layer=None,
                     last_completed_layer=None, native_secondary_error_count=int(rank and case == "secondary"))
        line = "MGBFS_NATIVE_ERROR " + json.dumps(fault) + "\n"
        if _selection:
            worker = pool.workers[rank]
            worker.job = generic_session.Job(worker, 3)
            (worker.root / "worker.log").write_text(line)
            (worker.root / "phase-00000003.json").write_text(json.dumps(dict(phase, sequence="3", phase="failed")))
            (worker.root / "response-00000003.json").write_text(json.dumps(
                dict(schema=1, sequence=3, ok=False, error=message)))
            return worker.job
        if rank and case in ("path.json", "partial.csr"):
            (root / case).touch()
        if rank and case == "stale-phase":
            phase["pid"] = 77
        Path(env["MGBFS_JOB_PHASE_PATH"]).write_text(json.dumps(phase))
        log.write(line)
        log.flush()
        return SimpleNamespace(pid=10 + rank, returncode=1, poll=lambda: 1)

    monkeypatch.setattr(host_memory, "admit", lambda *args, **kwargs: {})
    monkeypatch.setattr(launch, "native_runtime", lambda *args, **kwargs: ("native", {}))
    monkeypatch.setattr(launch, "_fresh_loopback_packet_address", lambda: "127.0.0.1:12345")
    monkeypatch.setattr(nccl_preflight, "prepare", lambda native, devices, env, *args: (env, None))
    monkeypatch.setattr(launch, "native_query", query)
    monkeypatch.setattr(generic_session, "launch_group_selection", select)
    monkeypatch.setattr(generic_session, "launch", submit)
    monkeypatch.setattr(gpu_memory, "sample_local_peak", lambda *args: nullcontext({}))
    if case == "survivor":
        monkeypatch.setattr(launch, "_stop_rank_jobs", lambda jobs: [11])

    def run():
        return path_search._launch_native_path(
            graph, output, devices=(0, 1), executable="native", _native_env=resources,
            memory_preset="balanced" if case == "balanced" else "maxmemory", _path_window=window,
            _path_bidirectional=False, _path_targets=[(1, 0)], backend="generic", autotune=False, shards=1,
            deadline=None, max_seconds=None)

    if case not in ("nearest", "resident-window", "pinned"):
        with pytest.raises(NativeGraphAdmissionError):
            run()
        assert admissions == [None]
        return
    result = run()
    history = result["path_capacity_recovery"]
    first = history["attempts"][0]
    assert first["native_path_admission"] == path_capacity.drained_path_refusal(code, 2, window)["native_path_admission"]
    assert first["graph_completed_through_depth" if window else "search_confirmed_through_depth"] is None
    if case == "pinned":
        assert history["blocked"] == "EXPLICIT_PATH_LIMIT" and admissions == [None]
        return
    assert (output / "failure-evidence" / "summary.json").is_file()
    assert admissions == [None, str(16 << 20)]
    assert result["status"] == "COMPLETE" and history["selected_attempt"] == 1
    assert "requested_queue_cap_rows" not in first
    assert first["admitted_queue_rows"] == 2048
    assert history["attempts"][1]["requested_queue_cap_rows"] == 1024
    assert "path_packet_plan" not in first
    geometry = history["attempts"][1]["path_packet_plan"]
    assert geometry["planned_batch_parents"] == 4096
    assert geometry["producer_capacity_rows"] == 2048
    assert geometry["planned_queue_rows"] == 2048
    assert geometry["admitted_queue_rows"] == 1024
    if window:
        assert path_capacity.window_root(output, result) == output / "mapped-index"
    else:
        assert result["generator_ids"] == [0]


@pytest.fixture
def resources(monkeypatch):
    info = dict(segmented24_v1=True, segmented32_v2=True, segmented_memory_presets_v1=True,
                segmented_strategies_v1={"batch": True}, segmented_hash_series_v1=True,
                graph_path_segmented_nearest_v1=True, graph_path_segmented_window_v1=True)
    monkeypatch.setattr(launch, "_native_key_info", lambda *args: info)
    monkeypatch.setattr(path_capacity, "mapped_hash_inventory", lambda: ("host", 128 << 20))
    monkeypatch.setattr(path_capacity, "cold_history_inventory", lambda path: dict(
        node="host", disk_bytes=1 << 30))
    return {"MGBFS_SEGMENT_NEAREST_V1": "1"}


def _nearest(*, found=False, reason="CUDA_MEMORY"):
    return dict(native_storage="SEGMENTED_BATCH_HASH", native_exchange="COMPACT_PACKET",
                native_state_bytes=8, search_confirmed_through_depth=int(found),
                status="COMPLETE" if found else "INCOMPLETE", stop_reason=None if found else reason,
                d_min=1 if found else None, target_index=0 if found else None, generator_ids=[0] if found else [])


@pytest.mark.parametrize("bidirectional", [False, True])
@pytest.mark.parametrize("window", [None, {"max_length": 2, "disk_budget": 1 << 20}])
def test_parent_host_requires_collective_capability_and_splits_ram(resources, bidirectional, window):
    caps = launch._native_key_info("native", resources)
    caps["path_parent_host_v1"] = True
    row = path_capacity._observation("native", resources, ".", window, lambda: 60, 1)
    first = path_capacity.drained_path_refusal("SEGMENTED_LANE_ADMISSION_FAILED", 2, window)
    # The index must keep its share, even if there is no room for parents.
    small = path_capacity._proposal([row, row], None, first, bidirectional)
    assert "MGBFS_PATH_PARENT_HOST_BYTES" not in small["env"]
    row = dict(row, host=("same-node", 24 << 30))
    plan = path_capacity._proposal([row, row], None, first, bidirectional)
    limits = path_capacity._requested_limits(plan)
    share = (512 << 20) // (2 if bidirectional else 1)
    total = (24 << 30) // 4 // 2 // (2 if bidirectional else 1)
    assert limits["requested_parent_host_bytes_per_arena"] == total - share
    assert limits["requested_hash_host_bytes_per_arena"] == share
    assert "MGBFS_PATH_PARENT_HOST_BYTES" not in path_capacity._proposal(
        [row, row], None, None, bidirectional)["env"]
    legacy = path_capacity._proposal([row, dict(row, parent_host=False)], None, first, bidirectional)
    assert "MGBFS_PATH_PARENT_HOST_BYTES" not in legacy["env"]
    assert int(legacy["env"]["MGBFS_SEGMENT_HASH_HOST_BYTES"]) == share


@pytest.mark.parametrize("occupied", ["queue-only", "mapped-index"])
def test_drained_replay_checks_only_selected_directory(tmp_path, resources, occupied):
    first = path_capacity.drained_path_refusal("SEGMENTED_BATCH_ROUTE_ADMISSION", 2, None)
    old = tmp_path / occupied
    old.mkdir()
    marker = old / "prior"
    marker.write_bytes(b"keep")
    calls = []

    def launch_retry(folder, plan):
        calls.append(folder)
        return _nearest(found=True)

    result = path_capacity._recover_path(
        first, native="native", env=resources, output=tmp_path, window=None, world=2,
        bidirectional=False, target_count=1, generator_count=1, remaining=lambda: 60,
        launch=launch_retry)
    history = result["path_capacity_recovery"]
    assert marker.read_bytes() == b"keep"
    if occupied == "queue-only":
        assert calls == [tmp_path / "mapped-index"]
        assert result["status"] == "COMPLETE" and history["selected_attempt"] == 1
    else:
        assert calls == [] and history["blocked"] == "PATH_CAPACITY_UNRETIRED_OUTPUT"


@pytest.mark.parametrize("remaining, initial_rows, expected", [
    (90, 45056, [2048, 2048, 352, 11]), (900, 45056, [2048, 2048, 11]),
    (90, 11, [11, 11]), (90, 88, [44, 44, 11]),
])
def test_nearest_regressed_parent_placement_keeps_parallel_replay_before_floor(
        tmp_path, monkeypatch, resources, remaining, initial_rows, expected):
    launch._native_key_info("native", resources)["path_parent_host_v1"] = True
    monkeypatch.setattr(path_capacity, "mapped_hash_inventory", lambda: ("host", 24 << 30))
    times = [80.]
    calls = []

    def stopped(depth, rows):
        return dict(_nearest(), search_confirmed_through_depth=depth,
                    path_packet_plan=dict(world=2, generators=11, admitted_queue_rows=rows))

    def retry(folder, plan):
        folder.mkdir()
        env = plan["env"]
        rows = int(env["MGBFS_SEGMENT_QUEUE_CAP"])
        assert ("MGBFS_PATH_PARENT_HOST_BYTES" in env) == (not calls)
        assert int(env["MGBFS_SEGMENT_HASH_HOST_BYTES"]) == 512 << 20
        calls.append(rows)
        times.append(60.)
        if len(calls) == 2:
            assert folder.name == "device-parents"
            assert plan["packet_phase"] == "path-device-parents"
        if rows == 11 and len(calls) > 1:
            return dict(_nearest(found=True), search_confirmed_through_depth=11, d_min=11,
                        generator_ids=list(range(11)))
        return stopped(8 if len(calls) == 1 else 9, rows)

    result = path_capacity._recover_path(
        stopped(9, initial_rows), native="native", env=resources, output=tmp_path, window=None, world=2,
        bidirectional=False, target_count=1, generator_count=11, remaining=lambda: remaining,
        launch=retry, phase_times=times)
    assert calls == expected
    assert result["d_min"] == 11
    history = result["path_capacity_recovery"]
    assert history["selected_attempt"] == len(calls)
    assert history["attempts"][1]["next_parent_reason"] == "MAPPED_PARENT_PREFIX_REGRESSED"


def _compact_plan(world, batch, generators):
    return dict(world=world, compact_transport=True, compact_packet_slots=3, compact_receive_slots=3,
                batch=batch, queue_capacity=max(generators, (batch * generators + world - 1) // world))


@pytest.mark.parametrize("finish", ["complete", "shallower", "refused", "ram-return", "ram-loss",
                                    "ram-growth", "ram-growth-shrink"])
def test_nearest_preserves_mapped_prefix_at_packet_floor(tmp_path, monkeypatch, resources, finish):
    pytest.importorskip("pyarrow")
    from multigpubfs.process_control import NativeGraphAdmissionError

    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    calls = []
    recovered = finish == "ram-return"
    lost = finish == "ram-loss"
    growth = finish.startswith("ram-growth")
    switched = recovered or lost or finish == "ram-growth"
    if growth:
        threshold = 3 if switched else 2
        monkeypatch.setattr(path_capacity, "mapped_hash_inventory",
                            lambda: ("host", (256 if len(calls) >= threshold else 128) << 20))
    elif switched:
        monkeypatch.setattr(path_capacity, "mapped_hash_inventory",
                            lambda: ("host", 128 << 20) if (len(calls) >= 3) == recovered else None)

    def run(graph, output, **options):
        env = options["_native_env"]
        calls.append(env.get("MGBFS_SEGMENT_QUEUE_CAP"))
        if recovered and len(calls) <= 3:
            assert "MGBFS_SEGMENT_HASH_HOST_BYTES" not in env
        if len(calls) == (4 if switched else 3):
            if growth:
                assert output.name == ("packet-grown-floor" if switched else "packet-floor")
                assert env["MGBFS_SEGMENT_HASH_HOST_BYTES"] == str(16 << 20)
                return _nearest(found=True)
            if lost:
                assert output.name == "packet-device-floor"
                assert "MGBFS_SEGMENT_HASH_HOST_BYTES" not in env
                assert "MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES" not in env
                return _nearest(found=True)
            assert output.name == ("packet-mapped-floor" if recovered else "packet-floor")
            assert env["MGBFS_SEGMENT_HASH_HOST_BYTES"] == str(8 << 20)
            if finish == "refused":
                raise NativeGraphAdmissionError("refused", "GENERIC_DISTRIBUTED_HEADROOM")
            if finish == "complete" or switched:
                return _nearest(found=True)
            return dict(_nearest(), search_confirmed_through_depth=None)
        output.mkdir()
        return dict(_nearest(), search_confirmed_through_depth=None if len(calls) == 1 else 0,
                    path_packet_plan=dict(world=2, generators=1,
                                          admitted_queue_rows={1: 2048, 2: 32}.get(len(calls), 1)))

    monkeypatch.setattr(launch, "run_graph", run)
    result = path_search.solve(
        graph, targets=[[1, 0]], direction="bidirectional", output=tmp_path, max_seconds=60,
        preset="maxmemory", native=("mgbfs", resources, (0, 1), True))
    assert calls == [None, "1024", "1"] + (["1"] if switched else [])
    history = result.report["path_capacity_recovery"]["nearest"]
    assert history["selected_attempt"] == (3 if switched else 2 if finish == "complete" or growth else 1)
    if growth:
        assert history["attempts"][-2]["next_index_reason"] == "RAM_BUDGET_GREW"
    if lost:
        assert history["attempts"][2]["requested_hash_host_bytes_per_arena"] == 8 << 20
        assert history["attempts"][2]["next_index_reason"] == "NO_VERIFIED_RAM_BUDGET"
    if recovered:
        assert history["attempts"][2]["next_index_reason"] == "RAM_BUDGET_RECOVERED"
    if finish == "complete" or switched or growth:
        assert [row["generator_ids"] for row in result.iter_paths()] == [[0]]
    else:
        assert result.status == "INCOMPLETE" and result.report["search_confirmed_through_depth"] == 0


@pytest.mark.parametrize("scenario", ["replay", "balanced", "limit", "timeout", "admission", "unprobed", "cancel"])
def test_nearest_one_mapped_retry_on_confirmed_memory_only(tmp_path, monkeypatch, resources, scenario):
    pytest.importorskip("pyarrow")
    from multigpubfs.process_control import NativeGraphAdmissionError

    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    if scenario == "limit":
        resources["MGBFS_SEGMENT_MAX_RANK_STATES"] = "10"
    calls = []

    def run(graph, output, **options):
        calls.append(options)
        if len(calls) == 1:
            output.mkdir()
            if scenario == "unprobed":
                return dict(_nearest(), search_confirmed_through_depth=None)
            return _nearest(reason="TIME_LIMIT" if scenario == "timeout" else "CUDA_MEMORY")
        assert options["_path_bidirectional"] and options["_path_targets"] == [(1, 0)]
        assert options["devices"] == (0, 1) and 0 < options["max_seconds"] <= calls[0]["max_seconds"]
        assert options["_native_env"]["MGBFS_SEGMENT_HASH_HOST_BYTES"] == str(8 << 20)
        assert options["_native_env"]["MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES"] == "0"
        if scenario == "admission":
            raise NativeGraphAdmissionError("refused", "GENERIC_DISTRIBUTED_HEADROOM")
        if scenario == "cancel":
            return dict(_nearest(reason="CANCELLED"), search_confirmed_through_depth=None)
        return _nearest(found=True)

    monkeypatch.setattr(launch, "run_graph", run)
    result = path_search.solve(
        graph, targets=[[1, 0]], direction="bidirectional", output=tmp_path, max_seconds=60,
        preset="balanced" if scenario == "balanced" else "maxmemory", native=("mgbfs", resources, (0, 1), True))
    assert len(calls) == (2 if scenario in {"replay", "admission", "unprobed", "cancel"} else 1)
    assert "MGBFS_SEGMENT_HASH_HOST_BYTES" not in resources
    if scenario in {"replay", "unprobed"}:
        assert result.status == "COMPLETE" and result.report["d_min"] == 1
        assert [row["generator_ids"] for row in result.iter_paths()] == [[0]]
        history = result.report["path_capacity_recovery"]["nearest"]
        assert [a["search_confirmed_through_depth"] for a in history["attempts"]] == [
            None if scenario == "unprobed" else 0, 1]
        elapsed = [a["phase_wall_seconds"] for a in history["attempts"]]
        assert min(elapsed) >= 0 and history["phase_wall_seconds_total"] == sum(elapsed)
        assert history["unselected_phase_wall_seconds"] == elapsed[0]
    else:
        assert result.status == "INCOMPLETE" and result.report["search_confirmed_through_depth"] == 0
        if scenario == "cancel":
            history = result.report["path_capacity_recovery"]["nearest"]
            assert result.report["stop_reason"] == "CANCELLED" and history["selected_attempt"] == 0
            assert history["attempts"][0]["stop_reason"] == "CUDA_MEMORY"
        if scenario == "admission":
            history = result.report["path_capacity_recovery"]["nearest"]
            assert history["selected_attempt"] == 0
            assert history["attempts"][1]["native_path_admission"]["launched"] is False
            assert history["unselected_phase_wall_seconds"] == history["attempts"][1]["phase_wall_seconds"]


@pytest.mark.parametrize("preset, pinned", [
    ("maxmemory", False), ("maxmemory", True), ("balanced", False), ("maxmemory", "queue"),
    ("maxmemory", "stopped"),
])
def test_local_resident_path_placement(tmp_path, monkeypatch, resources, preset, pinned):
    from multigpubfs import generic_session

    if pinned == "queue":
        resources["MGBFS_SEGMENT_QUEUE_CAP"] = "9001"
    elif pinned is True:
        resources["MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES"] = "1048576"
    probes, jobs = [], []

    def inventory(native, devices, env, seconds):
        assert env["MGBFS_EXPERIMENTAL_SEGMENTED24"] == "1"
        probes.append(devices)
        return [dict(device=i, free_bytes=n << 20, nccl_warmed=True, additional_reserve_bytes=256 << 20,
                     cold_additional_reserve_bytes=2 << 30) for i, n in enumerate((3072, 1088))]

    pool = SimpleNamespace(active_kind="generic", nearest_active=False, poisoned=False, workers=(0, 1),
                           identity="same", worker_identity=lambda *_: "same", inventory=inventory)
    monkeypatch.setattr(generic_session, "_active", pool)

    def run(graph, folder, **options):
        jobs.append(options["_native_env"])
        if pinned == "stopped" and len(jobs) == 1:
            (folder / "launch.json").write_text(json.dumps(dict(plan=_compact_plan(2, 512, graph.generator_count))))
        return _nearest(found=pinned != "stopped" or len(jobs) == 2)

    monkeypatch.setattr(launch, "run_graph", run)
    result = path_search._launch_native_path(
        GraphDefinition.permutation([[1, 0]] * (2051 if pinned == "stopped" else 1), [0, 1]), tmp_path, deadline=None,
        devices=(0, 1), executable="native", _native_env=resources, memory_preset=preset,
        _path_bidirectional=True, _path_targets=[(1, 0)], max_seconds=None,
    )
    assert len(jobs) == (2 if pinned == "stopped" else 1) and "MGBFS_SEGMENT_HASH_HOST_BYTES" not in resources
    if preset == "balanced" or pinned is True:
        assert jobs[0] == resources and "path_capacity_recovery" not in result
        if preset == "balanced":
            assert not probes
    else:
        history = result["path_capacity_recovery"]
        assert probes == [(0, 1)] and history.get("initial_mode", history["mode"]) == "PRESELECT_MAPPED_INDEX"
        assert history["ranks"][1]["cold_reserve_shortfall_bytes"] == (2048 - 1088) << 20
        assert len(history["attempts"]) == len(jobs) and history["selected_attempt"] == len(jobs) - 1
        assert history["requested_hash_host_bytes_per_rank"] == 16 << 20
        assert jobs[0]["MGBFS_SEGMENT_HASH_HOST_BYTES"] == str(8 << 20)
        if pinned == "queue":
            assert jobs[0]["MGBFS_SEGMENT_QUEUE_CAP"] == "9001"
            assert "requested_queue_cap_rows" not in history["attempts"][0]
        elif pinned == "stopped":
            assert jobs[0]["MGBFS_SEGMENT_QUEUE_CAP"] == "262144"
            assert history["attempts"][0]["requested_queue_cap_rows"] == 262144
        else:
            assert "MGBFS_SEGMENT_QUEUE_CAP" not in resources
            assert "MGBFS_SEGMENT_QUEUE_CAP" not in jobs[0]
            assert "requested_queue_cap_rows" not in history["attempts"][0]
        if pinned == "stopped":
            assert history["mode"] == "RESTART_FROM_SEED"
            assert jobs[1]["MGBFS_SEGMENT_QUEUE_CAP"] == "2051"
            assert history["attempts"][1]["requested_queue_cap_rows"] == 2051


def test_wide_path_queue_preserves_shorter_warm_admission():
    risk = [{"warm_headroom_bytes": 4 << 30}, {"warm_headroom_bytes": 767 << 20}]
    cap = path_capacity._warm_queue_cap
    assert cap(risk, 2, 4, 136, False, 2048) is None
    risk[1]["warm_headroom_bytes"] = 448 << 20
    assert cap(risk, 2, 4, 136, False, 2048) == 8192
    assert cap(risk, 2, 4, 136, False, None) is None
    risk[1]["warm_headroom_bytes"] = 116 << 20
    assert cap(risk, 2, 2, 512, False, 2048) == 512
    assert cap(risk, 2, 2, 1024, False, 2048) == 256
    assert cap(risk, 2, 2, 1024, False, 2048, state_bytes=1) == 2048
    assert cap(risk, 2, 523, 512, False, 2048) == 523


@pytest.mark.parametrize("case,world,generators,batch,expected", [
    ("preseed", 2, 2, None, 1024),
    ("uncapped-preseed", 8, 1, None, 512),
    ("at-cap", 2, 2, 8192, 1024),
    ("device-only", 2, 2, 8192, 1024),
    ("host-lost", 2, 2, 8192, 1024),
    ("host-lost-floor", 2, 2, 1, 2),
    ("host-recovers", 2, 2, 1, 2),
    ("host-grows", 2, 2, 1, 2),
    ("host-jitter", 2, 2, 1, None),
    ("short-batch", 3, 5, 335, 279),  # ceil(335 * 5 / 3) = 559 rows, not 2048
    ("one-parent", 2, 2, 1, None),
    ("missing-plan", 2, 2, None, None),
    ("explicit", 2, 2, 8192, None),
])
def test_preselected_queue_retry_uses_real_packet_bound(
        tmp_path, monkeypatch, resources, case, world, generators, batch, expected):
    from multigpubfs import generic_session
    from multigpubfs.process_control import NativeGraphAdmissionError

    if case == "explicit":
        resources["MGBFS_SEGMENT_QUEUE_CAP"] = "2048"
    inventory = [dict(free_bytes=640 << 20, nccl_warmed=True, additional_reserve_bytes=256 << 20,
                      cold_additional_reserve_bytes=2 << 30) for _ in range(world)]
    monkeypatch.setattr(generic_session, "resident_path_inventory", lambda *args: inventory)
    start = list(range(2 if case == "uncapped-preseed" else 512))
    shift = start[1:] + [0]
    graph = GraphDefinition.permutation([shift] + [[1, 0, *start[2:]]] * (generators - 1), start)
    jobs = []
    device_first = case in ("device-only", "host-recovers")
    host_lost = case in ("host-lost", "host-lost-floor")
    if case in ("host-grows", "host-jitter"):
        after = 256 if case == "host-grows" else 129
        monkeypatch.setattr(path_capacity, "mapped_hash_inventory",
                            lambda: ("host", (after if jobs else 128) << 20))
    if host_lost:
        monkeypatch.setattr(path_capacity, "mapped_hash_inventory",
                            lambda: None if jobs else ("host", 128 << 20))
    if device_first:
        monkeypatch.setattr(path_capacity, "mapped_hash_inventory",
                            lambda: ("host", 128 << 20) if jobs and case == "host-recovers" else None)

    def run(graph, folder, **options):
        env = options["_native_env"]
        if (device_first and (not jobs or case == "device-only")) or (host_lost and jobs):
            assert not {"MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES", "MGBFS_SEGMENT_HASH_HOST_BYTES"} & env.keys()
        else:
            assert env["MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES"] == "0"
        jobs.append(int(env.get("MGBFS_SEGMENT_QUEUE_CAP", 0)))
        if len(jobs) == 2:
            assert not folder.exists()
            return _nearest(found=True)
        if case in ("preseed", "uncapped-preseed"):
            raise NativeGraphAdmissionError("headroom", "GENERIC_DISTRIBUTED_HEADROOM")
        folder.mkdir()
        if batch is not None:
            (folder / "launch.json").write_text(json.dumps(dict(plan=_compact_plan(world, batch, generators))))
        return _nearest()

    monkeypatch.setattr(launch, "run_graph", run)
    result = path_search._launch_native_path(
        graph, tmp_path / "query", deadline=None, devices=tuple(range(world)), executable="native",
        _native_env=resources, memory_preset="maxmemory", _path_bidirectional=False,
        _path_targets=[tuple(shift)], max_seconds=None,
    )
    history = result["path_capacity_recovery"]
    first = history["attempts"][0]
    if expected is None:
        assert jobs == [2048] and history["selected_attempt"] == 0 and result["status"] == "INCOMPLETE"
        assert history["blocked"] == ("PACKET_PLAN_UNVERIFIED" if case == "missing-plan"
                                      else "NO_DISTINCT_PACKET_PLAN")
        return
    assert jobs == [0 if case == "uncapped-preseed" else 2048, expected] and history["selected_attempt"] == 1
    if host_lost:
        assert history["initial_mode"] == "PRESELECT_MAPPED_INDEX"
        assert history["replay_plan"] == "QUEUE_ONLY"
        assert history["mapped_index_blocked"] == "RAM_UNVERIFIED"
        assert "requested_hash_host_bytes_per_arena" not in history["attempts"][1]
    if device_first:
        assert history["initial_mode"] == "PRESELECT_QUEUE_ONLY"
        assert "requested_hash_host_bytes_per_arena" not in first
        assert ("requested_hash_host_bytes_per_arena" in history["attempts"][1]) == (case == "host-recovers")
        assert (history.get("replay_plan") == "QUEUE_ONLY") == (case == "device-only")
    assert [a.get("requested_queue_cap_rows", 0) for a in history["attempts"]] == jobs
    if case in ("preseed", "uncapped-preseed"):
        assert first["native_path_admission"]["launched"] is False and "admitted_queue_rows" not in first
    else:
        assert first["admitted_queue_rows"] == {"short-batch": 559, "host-recovers": 2, "host-lost-floor": 2,
                                                "host-grows": 2}.get(case, 2048)
        assert generators <= expected <= first["admitted_queue_rows"]
        assert (expected == first["admitted_queue_rows"]) == (case in ("host-recovers", "host-lost-floor", "host-grows"))
        if case == "host-grows":
            assert history["replay_plan"] == "GROW_MAPPED_INDEX"
            assert [a["requested_hash_host_bytes_per_arena"] for a in history["attempts"]] == [16 << 20, 32 << 20]
    assert result["status"] == "COMPLETE" and result["generator_ids"] == [0]


def _window(output, depth, *, first_target=0):
    replies = []
    layers = 0 if depth is None else depth + 1
    for rank in range(2):
        root = output / f"rank-{rank}"
        root.mkdir(parents=True)
        for d in range(layers):
            hit = rank == 0 and d >= first_target
            (root / f"{d}.targets").write_bytes(pack("<QQ", 0, 0) if hit else b"")
            if d:
                csr = root / f"{d}.csr"
                csr.mkdir()
                (csr / "offsets").write_bytes(pack("<QQ", 0, 2) if rank == 0 else pack("<Q", 0))
                (csr / "edges").write_bytes(pack("<QIIQII", 0, 0, 0, 0, 0, 1) if rank == 0 else b"")
        replies.append(dict(
            native_storage="SEGMENTED_LAYER_BATCH_HASH", native_exchange="COMPACT_PACKET", native_state_bytes=8,
            graph_completed_through_depth=depth, layer_rows=[1 - rank] * layers,
            lineage_peak_bytes=512, lineage_csr_bytes=64 * max(0, layers - 1),
            status="COMPLETE" if depth == 2 else "INCOMPLETE", stop_reason=None if depth == 2 else "CUDA_MEMORY"))
    return path_search._agree_window_receipts(replies, max_length=2)


@pytest.mark.parametrize("case", ["nearest", "window", "queue-window", "both-refused", "balanced", "floor"])
def test_path_preseed_admission_has_no_synthetic_layer(tmp_path, monkeypatch, resources, case):
    pytest.importorskip("pyarrow")
    from multigpubfs.process_control import NativeGraphAdmissionError

    window = case in ("window", "queue-window")
    if case == "queue-window":
        monkeypatch.setattr(path_capacity, "mapped_hash_inventory", lambda: None)
    if window:
        resources["MGBFS_SEGMENT_WINDOW_V1"] = "1"
    graph = (GraphDefinition.permutation([[0], [0]], [7]) if window
             else GraphDefinition.permutation([[1, 0], [1, 0]], [0, 1]))
    calls = []

    def run(graph, output, **options):
        if window and options["_path_window"] is None:
            return dict(status="COMPLETE", stop_reason=None, d_min=0, target_index=0, generator_ids=[])
        assert not output.exists()
        calls.append((output, options))
        if len(calls) == 1:
            raise NativeGraphAdmissionError("admission", "GENERIC_DISTRIBUTED_NO_CAPACITY")
        expected_root = calls[0][0]
        if len(calls) >= 3:
            expected_root /= "packet-reduced" if len(calls) == 3 else "packet-floor"
        assert output == expected_root
        assert 0 < options["max_seconds"] <= calls[0][1]["max_seconds"]
        if case == "queue-window":
            assert options["_native_env"] == dict(resources, MGBFS_SEGMENT_QUEUE_CAP="2048")
        else:
            assert options["_native_env"]["MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES"] == "0"
        if case == "both-refused":
            raise NativeGraphAdmissionError("headroom", "GENERIC_DISTRIBUTED_HEADROOM")
        if case == "floor":
            if len(calls) in (2, 3):
                output.mkdir()
                (output / "launch.json").write_text(json.dumps(dict(plan=_compact_plan(2, 4096, 2))))
                error = NativeGraphAdmissionError("route", "SEGMENTED_BATCH_ROUTE_ADMISSION")
                error.drained_rank_output = output.absolute()
                error.drained_path_devices = (0, 1)
                raise error
            assert options["_native_env"]["MGBFS_SEGMENT_QUEUE_CAP"] == "2"
        if window:
            assert options["_path_window"] == calls[0][1]["_path_window"] == dict(max_length=2, disk_budget=4096)
            return _window(output, 2)
        return dict(_nearest(found=True), generator_ids=[1])

    monkeypatch.setattr(launch, "run_graph", run)
    result = path_search.solve(
        graph, targets=[[7]] if window else [[1, 0]], goal_mode="window" if window else "nearest",
        extra_steps=2 if window else 0, output=tmp_path, max_seconds=60, max_lineage_bytes=8192,
        preset="balanced" if case == "balanced" else "maxmemory", native=("mgbfs", resources, (0, 1), True))
    report = result.report
    if case == "balanced":
        assert len(calls) == 1 and "path_capacity_recovery" not in report
        assert result.status == "INCOMPLETE" and report["search_confirmed_through_depth"] is None
        return
    history = report["path_capacity_recovery"]["window" if window else "nearest"]
    if case == "floor":
        assert len(calls) == len(history["attempts"]) == 4
        assert history["selected_attempt"] == 3 and result.status == "COMPLETE"
        assert [a.get("requested_queue_cap_rows") for a in history["attempts"]] == [None, 2048, 1024, 2]
        assert [tuple(row["generator_ids"]) for row in result.iter_paths()] == [(1,)]
        return
    assert history["mode"] == "REPLAN_BEFORE_SEED" and len(calls) == len(history["attempts"]) == 2
    refused, retry = history["attempts"]
    if case == "queue-window":
        assert history["replay_plan"] == "QUEUE_ONLY" and history["mapped_index_blocked"] == "RAM_UNVERIFIED"
        assert "admitted_queue_rows" not in refused and "requested_hash_host_bytes_per_arena" not in retry
        assert retry["requested_queue_cap_rows"] == 2048
    assert refused["native_path_admission"]["launched"] is False
    assert refused["graph_completed_through_depth" if window else "search_confirmed_through_depth"] is None
    if case == "both-refused":
        assert history["selected_attempt"] == 0
        assert retry["native_path_admission"]["native_code"] == "GENERIC_DISTRIBUTED_HEADROOM"
        assert result.status == "INCOMPLETE" and report["search_confirmed_through_depth"] is None
        assert report["completed_through_length"] is report["d_min"] is None and not list(result.iter_paths())
        return
    assert history["selected_attempt"] == 1 and result.status == "COMPLETE"
    assert report["completed_through_length"] == (2 if window else 1)
    expected = [(), (0,), (1,), (0, 0), (0, 1), (1, 0), (1, 1)] if window else [(1,)]
    assert sorted(tuple(row["generator_ids"]) for row in result.iter_paths()) == sorted(expected)


@pytest.mark.parametrize("committed", [None, 8])
def test_retained_spill_exceeds_worker_peak(tmp_path, committed):
    row = dict(lineage_peak_bytes=512, lineage_csr_bytes=8, lineage_bytes=committed)
    (tmp_path / "edges").write_bytes(bytes(8))
    (tmp_path / "spill.tmp").write_bytes(bytes(592))
    assert path_capacity._retained_lineage(tmp_path, row) == 600


@pytest.mark.parametrize("case", ["complete", "shorter", "disk", "timeout"])
def test_window_floor_accounts_for_both_retained_generations(tmp_path, monkeypatch, resources, case):
    pytest.importorskip("pyarrow")
    resources["MGBFS_SEGMENT_WINDOW_V1"] = "1"
    graph = GraphDefinition.permutation([[0], [0]], [7])
    calls = []

    def run(graph, output, **options):
        config = options["_path_window"]
        if config is None:
            return dict(status="COMPLETE", stop_reason=None, d_min=0, target_index=0, generator_ids=[])
        calls.append(output)
        env = options["_native_env"]
        if len(calls) == 3:
            assert output == calls[0] / "packet-floor"
            assert config["disk_budget"] == 4096 - 2 * 512
            assert env["MGBFS_SEGMENT_QUEUE_CAP"] == "2"
            receipt = _window(output, 2 if case == "complete" else 0)
            if case == "timeout":
                receipt["stop_reason"] = "TIME_LIMIT"
                for rank in receipt["ranks"]:
                    rank["stop_reason"] = "TIME_LIMIT"
            return receipt
        return path_capacity.with_path_packet_geometry(
            _window(output, len(calls)-1), {"plan": _compact_plan(2, 64, 2)},
            dict(env, MGBFS_GENERIC_PATH_MAXMEMORY="1"), 2)

    monkeypatch.setattr(launch, "run_graph", run)
    result = path_search.solve(
        graph, targets=[[7]], goal_mode="window", extra_steps=2, preset="maxmemory", output=tmp_path,
        native=("mgbfs", resources, (0, 1), True), max_lineage_bytes=2048 if case == "disk" else 8192)
    history = result.report["path_capacity_recovery"]["window"]
    assert len(calls) == (2 if case == "disk" else 3)
    assert history["lineage_peak_upper_bound_bytes"] == len(calls) * 1024
    assert history["selected_attempt"] == (2 if case == "complete" else 1)
    if case == "timeout":
        assert result.report["stop_reason"] == "TIME_LIMIT"
        assert history["attempts"][1]["stop_reason"] == "CUDA_MEMORY"
    if case == "disk":
        assert history["blocked"] == "LINEAGE_RESTART_BUDGET"
    words = [(), (0,), (1,)]
    if case == "complete":
        words.extend([(0, 0), (0, 1), (1, 0), (1, 1)])
    assert result.report["completed_through_length"] == (2 if case == "complete" else 1)
    assert sorted(tuple(row["generator_ids"]) for row in result.iter_paths()) == sorted(words)


@pytest.mark.parametrize("case", ["extend", "shallower", "disk-limit", "pinned", "one-parent",
                                  "mapped", "mapped-empty", "mapped-floor", "retired-spill", "spill-pressure"])
def test_window_packet_replan_keeps_one_verified_generation(tmp_path, monkeypatch, resources, case):
    pytest.importorskip("pyarrow")
    resources["MGBFS_SEGMENT_WINDOW_V1"] = "1"
    if case == "pinned":
        resources["MGBFS_SEGMENT_QUEUE_CAP"] = "512"
    mapped = case.startswith("mapped")
    extend = case in ("extend", "retired-spill", "spill-pressure") or mapped
    floor = case in ("one-parent", "mapped-floor")
    if not mapped:
        monkeypatch.setattr(launch, "_native_key_info", lambda *args: {})
    graph = GraphDefinition.permutation([[0], [0]], [7])
    calls = []

    def run(graph, output, **options):
        config = options["_path_window"]
        if config is None:
            return dict(status="COMPLETE", stop_reason=None, d_min=0, target_index=0, generator_ids=[])
        calls.append(output)
        env = options["_native_env"]
        if len(calls) == 1:
            plan = _compact_plan(2, 1 if floor else 512, graph.generator_count)
            first = _window(output, 1)
            if case == "mapped-empty":
                (output / "mapped-index").mkdir()
            if case in ("retired-spill", "spill-pressure"):
                for row, csr, size in zip(first["ranks"], (48, 8), (80, 8)):
                    row.update(lineage_csr_bytes=csr, lineage_bytes=size)
                if case == "spill-pressure":
                    first["ranks"][1]["lineage_peak_bytes"] = 640
                (output / "rank-1" / "spill.tmp").write_bytes(bytes(592 if case == "spill-pressure" else 96))
            return path_capacity.with_path_packet_geometry(
                first, {"plan": plan}, dict(env, MGBFS_GENERIC_PATH_MAXMEMORY="1"),
                graph.generator_count)
        name = "mapped-index" if mapped else "queue-only"
        assert output == calls[0] / (name + "-fresh" if case == "mapped-empty" else name)
        assert config["disk_budget"] == {"retired-spill": 664, "spill-pressure": 552}.get(case, 3584)
        if mapped:
            assert env["MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES"] == "0"
            assert env["MGBFS_SEGMENT_QUEUE_CAP"] == ("2" if floor else "256")
        else:
            assert env == dict(resources, MGBFS_SEGMENT_QUEUE_CAP="256")
        return _window(output, 2 if extend else 0)

    monkeypatch.setattr(launch, "run_graph", run)
    result = path_search.solve(
        graph, targets=[[7]], goal_mode="window", extra_steps=2, preset="maxmemory", output=tmp_path,
        native=("mgbfs", resources, (0, 1), True),
        max_lineage_bytes={"disk-limit": 1024, "retired-spill": 1536, "spill-pressure": 2304}.get(case, 8192))
    history = result.report["path_capacity_recovery"]["window"]
    if case in ("retired-spill", "spill-pressure"):
        assert history["attempts"][0]["retained_lineage_bytes_by_rank"] == [80, 600 if case == "spill-pressure" else 104]
        assert history["lineage_peak_upper_bound_bytes"] == 80 + (600 if case == "spill-pressure" else 104) + 2 * 512
    assert len(calls) == len(history["attempts"]) == (2 if extend or case == "shallower" else 1)
    if len(calls) == 2:
        if not mapped:
            assert history["replay_plan"] == "QUEUE_ONLY"
            assert history["mapped_index_blocked"] == "MAPPED_INDEX_UNAVAILABLE"
        assert history["attempts"][0]["admitted_queue_rows"] == (2 if floor else 512)
        assert history["attempts"][1]["requested_queue_cap_rows"] == (2 if floor else 256)
    else:
        assert history["blocked"] == {"disk-limit": "LINEAGE_RESTART_BUDGET", "pinned": "MAPPED_INDEX_UNAVAILABLE",
                                      "one-parent": "NO_DISTINCT_PACKET_PLAN"}[case]
    assert history["selected_attempt"] == int(extend)
    assert result.report["completed_through_length"] == (2 if extend else 1)
    expected = [(), (0,), (1,)]
    if extend:
        expected.extend([(0, 0), (0, 1), (1, 0), (1, 1)])
    assert sorted(tuple(row["generator_ids"]) for row in result.iter_paths()) == sorted(expected)


@pytest.mark.parametrize("case", ["rank-directory", "retained", "drained", "transport"])
def test_path_rank_failure_is_not_a_preseed_refusal(tmp_path, monkeypatch, resources, case):
    from multigpubfs.process_control import NativeGraphAdmissionError

    calls = []

    def run(graph, output, **options):
        calls.append(output)
        if case == "transport":
            raise RuntimeError("NCCL_FAILED")
        error = NativeGraphAdmissionError("rank failed", "GENERIC_DISTRIBUTED_HEADROOM")
        if case == "rank-directory":
            output.mkdir()
        else:
            setattr(error, case + "_rank_output", output)
        raise error

    monkeypatch.setattr(launch, "run_graph", run)
    with pytest.raises(RuntimeError, match="NCCL_FAILED|rank failed"):
        path_search._launch_native_path(
            GraphDefinition.permutation([[1, 0]], [0, 1]), tmp_path / "rank", deadline=None,
            devices=(0, 1), executable="native", _native_env=resources, memory_preset="maxmemory",
            _path_bidirectional=False, _path_targets=[(1, 0)], max_seconds=None)
    assert calls == [tmp_path / "rank"]


def test_path_preseed_retry_charges_the_second_local_admission(tmp_path, monkeypatch, resources):
    from multigpubfs import generic_session, host_memory, nccl_preflight

    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    output = tmp_path / "ranks"
    now = 0.0
    admissions = []

    def query(command, env, **kwargs):
        nonlocal now
        assert command[1] == "graph-info"
        admissions.append(env.get("MGBFS_SEGMENT_HASH_HOST_BYTES"))
        if len(admissions) == 1:
            return subprocess.CompletedProcess(command, 1, "", json.dumps(
                dict(status="ERROR", error="GENERIC_DISTRIBUTED_NO_CAPACITY")))
        # A positive budget before admission becomes less than one wire second.
        now = 9.5
        config = dict(graph_digest=graph.digest(), devices=[0, 1],
                      plan=dict(world=2, compact_transport=True, compact_packet_slots=3, compact_receive_slots=3))
        return subprocess.CompletedProcess(command, 0, json.dumps(config), "")

    monkeypatch.setattr(host_memory, "admit", lambda *args, **kwargs: {})
    monkeypatch.setattr(launch, "native_runtime", lambda *args, **kwargs: ("native", {}))
    monkeypatch.setattr(launch, "_fresh_loopback_packet_address", lambda: "127.0.0.1:12345")
    monkeypatch.setattr(nccl_preflight, "prepare", lambda native, devices, env, *args: (env, None))
    monkeypatch.setattr(launch, "native_query", query)
    monkeypatch.setattr(launch, "time", SimpleNamespace(monotonic=lambda: now, perf_counter=lambda: now))
    monkeypatch.setattr(path_search, "perf_counter", lambda: now)
    monkeypatch.setattr(generic_session, "launch_group_selection", lambda *args: pytest.fail("late rank launch"))
    result = path_search._launch_native_path(
        graph, output, devices=(0, 1), executable="native", _native_env=resources, memory_preset="maxmemory",
        _path_bidirectional=False, _path_targets=[(1, 0)], backend="generic", autotune=False, shards=1,
        deadline=10, max_seconds=10)
    assert not output.exists() and admissions == [None, str(16 << 20)]
    assert result["search_confirmed_through_depth"] is None
    history = result["path_capacity_recovery"]
    assert history["blocked"] == "WORK_DEADLINE" and history["selected_attempt"] == 0
    assert history["attempts"][1]["stop_reason"] == "TIME_LIMIT"
    assert path_search._request_stop_reason(result) == "TIME_LIMIT"
    assert history["attempts"][1]["native_path_admission"]["launched"] is False


@pytest.mark.parametrize("preset,scenario", [
    ("maxmemory", "memory"), ("maxmemory", "disk"), ("maxmemory", "existing_generation"),
    ("balanced", "disk"),
])
def test_first_window_host_refusal_keeps_recovered_nearest(tmp_path, monkeypatch, resources, preset, scenario):
    pytest.importorskip("pyarrow")
    from multigpubfs import host_memory

    graph = GraphDefinition.permutation([[0, 1], [1, 0]], [0, 1])
    resources["MGBFS_SEGMENT_WINDOW_V1"] = "1"
    calls = []

    def run(graph, output, **options):
        calls.append(options["_path_window"])
        if calls[-1] is None:
            output.mkdir()
            if preset == "balanced":
                return dict(_nearest(found=True), generator_ids=[1])
            if len(calls) == 1:
                return _nearest()
            assert output.name == "mapped-index"
            return dict(_nearest(found=True), generator_ids=[1])
        if scenario == "existing_generation":
            output.mkdir()
        with monkeypatch.context() as patch:
            ram = 128 << 20 if scenario == "memory" else 1 << 30
            patch.setattr(host_memory, "inventory", lambda: {"available_bytes": ram})
            patch.setattr(host_memory, "shutil", SimpleNamespace(disk_usage=lambda _: SimpleNamespace(free=0)))
            host_memory.admit(graph, output=output)
        pytest.fail("the first window reservation should fail")

    monkeypatch.setattr(launch, "run_graph", run)

    def solve():
        return path_search.solve(
            graph, targets=[[1, 0]], goal_mode="window", extra_steps=2, preset=preset, output=tmp_path,
            native=("mgbfs", resources, (0, 1), True))

    if scenario == "existing_generation":
        with pytest.raises(host_memory.HostDiskAdmissionError):
            solve()
        return
    result = solve()
    assert len(calls) == (3 if preset == "maxmemory" else 2) and calls[-1]["max_length"] == 3
    report = result.report
    code = "HOST_MEMORY_ADMISSION_FAILED" if scenario == "memory" else "HOST_DISK_ADMISSION_FAILED"
    assert result.status == "INCOMPLETE" and report["stop_reason"] == code
    assert report["native_path_admission"] == dict(phase="window", launched=False, native_code=code)
    assert report["nearest_witness"] == dict(target_index=0, generator_ids=[1])
    assert report["search_confirmed_through_depth"] == report["d_min"] == 1 and report["max_length"] == 3
    if preset == "maxmemory":
        recovery = report["path_capacity_recovery"]["nearest"]
        assert recovery["selected_attempt"] == 1 and len(recovery["attempts"]) == 2
    else:
        assert not report.get("path_capacity_recovery")
    assert report["window_lineage_available_through_length"] is report["completed_through_length"] is None
    assert list(result.iter_paths()) == []


@pytest.mark.parametrize("scenario", [
    "complete", "shallower", "disk_limit", "deadline", "row_enospc", "footer_enospc", "uncommitted",
    "disk_admission", "memory_admission",
])
def test_window_selects_one_intact_csr_before_parquet(tmp_path, monkeypatch, resources, scenario):
    pq = pytest.importorskip("pyarrow.parquet")
    resources["MGBFS_SEGMENT_WINDOW_V1"] = "1"
    graph = GraphDefinition.permutation([[0], [0]], [7])
    calls = []
    faults = []
    fail_output = scenario.endswith("_enospc")
    host_refusal = scenario.endswith("_admission")
    replay_complete = scenario in {"complete", "uncommitted"} or fail_output
    if fail_output:
        # Keep the default row-group cap. The failure is on the extension
        # of the recovered CSR, after both one-step labels were written.
        class FaultingWriter(pq.ParquetWriter):
            last_length = None

            def write_table(self, table, *args, **kwargs):
                self.last_length = table["length"][0].as_py()
                if self.last_length == 2 and scenario == "row_enospc":
                    faults.append(self.last_length)
                    raise OSError(errno.ENOSPC, "window row group")
                return super().write_table(table, *args, **kwargs)

            def close(self):
                if self.last_length == 2 and scenario == "footer_enospc" and not faults:
                    faults.append(self.last_length)
                    raise OSError(errno.ENOSPC, "window footer")
                return super().close()

        monkeypatch.setattr(pq, "ParquetWriter", FaultingWriter)

    def run(graph, output, **options):
        calls.append(options["_path_window"])
        if calls[-1] is None:
            return dict(status="COMPLETE", stop_reason=None, d_min=0, target_index=0, generator_ids=[])
        if len(calls) == 2:
            return _window(output, None if scenario == "uncommitted" else 1)
        if scenario == "uncommitted":
            assert output.name == "mapped-index" and (output.parent / "rank-0").is_dir()
        else:
            assert (output.parent / "rank-0" / "1.csr" / "edges").is_file()
        assert calls[-1]["disk_budget"] == 4096 - 512
        if host_refusal:
            from multigpubfs import host_memory

            # The first generation still fits. Exercise the real control
            # reservation made by run_graph before any second rank starts.
            free = host_memory._compact_output_reserve(graph, 1) - 1
            ram = 128 << 20 if scenario == "memory_admission" else 1 << 30
            with monkeypatch.context() as patch:
                patch.setattr(host_memory, "inventory", lambda: {"available_bytes": ram})
                patch.setattr(host_memory, "shutil", SimpleNamespace(disk_usage=lambda _: SimpleNamespace(free=free)))
                host_memory.admit(graph, output=output)
            pytest.fail("control admission should refuse the second launch")
        return _window(output, 2 if replay_complete else 0)

    monkeypatch.setattr(launch, "run_graph", run)
    result = path_search.solve(
        graph, targets=[[7]], goal_mode="window", extra_steps=2, preset="maxmemory", output=tmp_path,
        native=("mgbfs", resources, (0, 1), True), max_lineage_bytes=1024 if scenario == "disk_limit" else 8192,
        max_seconds=60 if scenario in {"deadline", "uncommitted"} else None)
    assert len(calls) == (3 if replay_complete or host_refusal or scenario == "shallower" else 2)
    assert result.report["nearest_witness"] == dict(target_index=0, generator_ids=[])
    assert result.report["d_min"] == 0
    assert result.report["completed_through_length"] == (2 if scenario in {"complete", "uncommitted"} else 1)
    recovery = result.report["path_capacity_recovery"]["window"]
    assert recovery["selected_attempt"] == int(replay_complete)
    if host_refusal:
        first, refused = recovery["attempts"]
        assert result.status == "INCOMPLETE" and result.report["stop_reason"] == "CUDA_MEMORY"
        assert first["graph_completed_through_depth"] == 1 and refused["graph_completed_through_depth"] is None
        code = "HOST_DISK_ADMISSION_FAILED" if scenario == "disk_admission" else "HOST_MEMORY_ADMISSION_FAILED"
        assert refused["native_path_admission"] == dict(phase="window", launched=False, native_code=code)
        assert refused["stop_reason"] == code
    if scenario == "uncommitted":
        assert recovery["attempts"][0]["graph_completed_through_depth"] is None
    if fail_output:
        assert faults == [2]
        assert result.status == "INCOMPLETE" and result.report["stop_reason"] == "OUTPUT_LIMIT"
        assert result.report["window_lineage_available_through_length"] == 2
        assert result.report["path_count"] == 3
        assert result.report["counts"] == [{"length": 0, "count": 1}, {"length": 1, "count": 2}]
        assert not list(tmp_path.glob(".*.tmp"))
    words = [tuple(row["generator_ids"]) for row in result.iter_paths()]
    expected = [(), (0,), (1,)]
    if scenario in {"complete", "uncommitted"}:
        expected.extend([(0, 0), (0, 1), (1, 0), (1, 1)])
    assert sorted(words) == sorted(expected)


@pytest.mark.parametrize("distance", [1, 2])
def test_forward_window_deadline_protects_only_emittable_words(tmp_path, monkeypatch, resources, distance):
    pytest.importorskip("pyarrow")
    resources["MGBFS_SEGMENT_WINDOW_V1"] = "1"
    # Two different labels for the same rotation. The first CSR stops at depth 1.
    graph = GraphDefinition.permutation([[1, 2, 0], [1, 2, 0]], [0, 1, 2])
    target = [1, 2, 0] if distance == 1 else [2, 0, 1]
    calls = []

    def run(graph, output, **options):
        config = options["_path_window"]
        if config is None:
            return dict(status="COMPLETE", stop_reason=None, d_min=distance, target_index=0,
                        generator_ids=[0] * distance)
        calls.append(options["max_seconds"])
        assert not options["_path_bidirectional"]
        assert config == dict(max_length=2, disk_budget=4096 if len(calls) == 1 else 4096 - 512)
        if len(calls) == 2:
            assert 0 < calls[1] <= calls[0]
            assert options["_native_env"]["MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES"] == "0"
        return _window(output, len(calls), first_target=distance)

    monkeypatch.setattr(launch, "run_graph", run)
    result = path_search.solve(
        graph, targets=[target], goal_mode="window", extra_steps=2 - distance, preset="maxmemory",
        output=tmp_path, native=("mgbfs", resources, (0, 1), True), max_lineage_bytes=8192, max_seconds=60)
    recovery = result.report["path_capacity_recovery"]["window"]
    assert len(calls) == len(recovery["attempts"]) == distance
    assert recovery["selected_attempt"] == distance - 1
    if distance == 1:
        assert recovery["blocked"] == "PRESERVE_WINDOW_OUTPUT_DEADLINE"
        assert result.status == "INCOMPLETE" and result.report["stop_reason"] == "CUDA_MEMORY"
        expected = [(0,), (1,)]
    else:
        assert result.status == "COMPLETE"
        expected = [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert result.report["completed_through_length"] == distance
    assert sorted(tuple(row["generator_ids"]) for row in result.iter_paths()) == expected


@pytest.mark.parametrize("scenario", [
    "complete", "no_ram", "expired_after_admission", "cold_risk", "cold_risk_stop", "cold_risk_drift", "cold_risk_ram_lost",
    "cold_risk_expired", "balanced", "pinned", "forward_window", "window_without_proof", "preseed_window",
    "rank_nearest", "rank_window", "rank_relayed", "rank_output", "rank_balanced", "floor_window", "rank_occupied", "floor_occupied", "floor_empty",
])
def test_external_path_replay_requires_all_rank_admission(tmp_path, monkeypatch, resources, scenario):
    from multigpubfs import cluster, distributed_launch, gpu_memory, host_memory

    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    records, admissions, jobs = {}, [], []
    floor = scenario in ("floor_window", "floor_occupied", "floor_empty")
    before_seed = scenario == "preseed_window" or floor
    window = before_seed or scenario in {"forward_window", "window_without_proof", "rank_window"}
    rank_refusal = scenario.startswith("rank_")
    code = "SEGMENTED_LANE_ADMISSION_FAILED" if window else "SEGMENTED_BATCH_ROUTE_ADMISSION"

    warm = dict(device=0, free_bytes=3 << 30, nccl_warmed=True,
                additional_reserve_bytes=256 << 20, cold_additional_reserve_bytes=2 << 30)

    def get(key, *, deadline=None):
        if (key == "production/inventory/1" and not window and not rank_refusal
                and scenario not in {"complete", "expired_after_admission"}):
            return dict(warm, device=1, free_bytes=1088 << 20)
        if ((key in ("path-initial/observation/1", "path-replan/observation/1") and scenario == "no_ram")
                or (key == "path-replan/observation/1" and scenario == "cold_risk_ram_lost")):
            return dict(records[key[:-1] + "0"], host=None, mapped_index_blocked="RAM_UNVERIFIED")
        if key == "path-replan/observation/1" and scenario == "rank_occupied":
            return dict(records["path-replan/observation/0"], choices={"mapped-index": 0, "queue-only": 3})
        if key == "path-replan/packet-0/1" and scenario == "floor_empty":
            return dict(records["path-replan/packet-0/0"], choices=2, host=None)
        if key == "path-replan/packet-0/1" and scenario == "floor_window":
            return dict(records["path-replan/packet-0/0"], host=("host", 64 << 20))
        if key == "path-replan/packet-0/1" and scenario == "floor_occupied":
            return dict(records["path-replan/packet-0/0"], choices=0)
        if key == "path-replan/observation/1" and scenario == "cold_risk_drift":
            return dict(records["path-replan/observation/0"], previous_queue_rows=3072)
        if key == "production/remaining/1" and scenario == "cold_risk_expired":
            return 0
        if key == "path-replay/remaining/1" and scenario == "expired_after_admission":
            return 0
        return records.get(key, records.get(key.removesuffix("/1") + "/0"))

    def query(command, env, **options):
        assert command[1] == "graph-plan"
        admissions.append(env.get("MGBFS_SEGMENT_HASH_HOST_BYTES"))
        if scenario in ("no_ram", "cold_risk_ram_lost") and len(admissions) == 2:
            assert "MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES" not in env
            assert env["MGBFS_SEGMENT_QUEUE_CAP"] == "2048"
        cold = (rank_refusal and len(admissions) > 1) or (floor and len(admissions) == 3)
        reserve = (2 << 30) if cold else (256 << 20)
        assert env["MGBFS_GENERIC_VRAM_RESERVE_BYTES"] == str(reserve)
        if before_seed and len(admissions) == 1:
            return subprocess.CompletedProcess(command, 1, "", json.dumps(
                dict(status="ERROR", error="GENERIC_DISTRIBUTED_NO_CAPACITY")))
        config = dict(graph_digest=graph.digest(), additional_reserve_bytes=reserve,
                      plan=_compact_plan(2, 8192, graph.generator_count))
        return subprocess.CompletedProcess(command, 0, json.dumps(config), "")

    def failed_worker(command, root):
        agreement = Path(command[5] + ".segmented-host")
        agreement.mkdir()
        # A peer can report the same remote failure without failing locally.
        local = None if scenario == "rank_relayed" else code + " required_bytes=1024"
        (agreement / "memory-rank-0.json").write_text(json.dumps(
            dict(schema=1, rank=0, world=2, phase="memory", error=local)))
        if scenario == "rank_output":
            (root / "path.json").write_text("{}")
        phase = dict(rank=0, last_completed_layer=None, native_secondary_error_count=0,
                     native_error=dict(phase="segmented-host-memory",
                                       message=f"SEGMENTED_HOST_FAILURE phase=memory rank=1 error={code}"))
        worker = tmp_path / "worker"
        worker.mkdir()
        (worker / "phase-00000001.json").write_text(json.dumps(phase))
        process = SimpleNamespace(wait=lambda timeout: 1, poll=lambda: 1)
        resident.worker = SimpleNamespace(root=worker, process=process, rank=0, device=0)
        return SimpleNamespace(worker=resident.worker, sequence=1, phase=lambda: phase,
                               poll=lambda: 1, wait=lambda timeout: 1, returncode=1)

    def launch_rank(command, env, log):
        config = json.loads(Path(command[3]).read_text())
        assert config["max_seconds"] > 0
        jobs.append(env.get("MGBFS_SEGMENT_HASH_HOST_BYTES"))
        assert jobs[-1] == admissions[-1]
        assert env.get("MGBFS_SEGMENT_QUEUE_CAP") == (None, "2048", "1024")[len(admissions)-1]
        root = Path(command[6])
        root.mkdir()
        if scenario == "floor_empty" and len(jobs) == 2:
            assert "MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES" not in env
        if floor and len(jobs) == 1:
            return failed_worker(command, root)
        if rank_refusal:
            if len(jobs) == 1:
                return failed_worker(command, root)
            assert resident.worker == "replacement"
            assert root == tmp_path / "query" / "mapped-index" / "rank-0"
        if window:
            assert env["MGBFS_SEGMENT_WINDOW_V1"] == "1"
            depth = 1 if before_seed else len(jobs) - 1
            retained = 0 if rank_refusal or before_seed else (len(jobs) - 1) * 512
            assert config["path_window"] == dict(max_length=1, disk_budget=4096 - retained)
            receipt = dict(native_storage="SEGMENTED_LAYER_BATCH_HASH", native_exchange="COMPACT_PACKET",
                           native_state_bytes=8, graph_completed_through_depth=depth, layer_rows=[1] * (depth + 1),
                           lineage_peak_bytes=512, lineage_csr_bytes=64 * depth,
                           status="COMPLETE" if depth else "INCOMPLETE", stop_reason=None if depth else "CUDA_MEMORY")
        else:
            assert env["MGBFS_SEGMENT_NEAREST_V1"] == "1" and "MGBFS_SEGMENT_WINDOW_V1" not in env
            receipt = _nearest(found=len(jobs) == 2 or scenario == "cold_risk")
        (root / "path.json").write_text(json.dumps(receipt))
        return SimpleNamespace(poll=lambda: 0, wait=lambda timeout: 0, returncode=0)

    def inventory(*args):
        if (rank_refusal or floor) and jobs:
            assert resident.worker is None
            resident.worker = "replacement"
            return dict(warm, nccl_warmed=False, additional_reserve_bytes=2 << 30)
        return warm

    def exchange(key, vote, *, ranks, deadline):
        label = "path-replay" if floor else "production"
        assert key == label + "/path-preseed-proof/" and deadline and resident.worker is None
        assert (tmp_path / "query" / "failure-evidence" / "summary.json").is_file()
        return [vote, code]

    store = SimpleNamespace(put=lambda k, v, **kw: records.__setitem__(k, v), get=get,
                            try_get=lambda k, ranks, deadline: [records[k+"0"]] * ranks,
                            exchange_ranks=exchange, close=lambda: None, release_prefix=lambda key: None)
    resident = SimpleNamespace(inventory=inventory, launch_rank=launch_rank,
                               _close_worker=lambda: setattr(resident, "worker", None))
    monkeypatch.setattr(cluster, "current_cluster", lambda: resident)
    monkeypatch.setattr(distributed_launch, "ControlStore", lambda *args: store)
    monkeypatch.setattr(distributed_launch, "_native_artifact_hashes", lambda *args: {"cuda": "stub"})
    monkeypatch.setattr(distributed_launch, "native_query", query)
    monkeypatch.setattr(host_memory, "admit", lambda *args: {})
    monkeypatch.setattr(gpu_memory, "sample_local_peak", lambda *args: nullcontext({}))
    for name, value in dict(MASTER_ADDR="127.0.0.1", MASTER_PORT="9000", WORLD_SIZE="2", RANK="0").items():
        monkeypatch.setenv(name, value)
    env = dict(resources, MGBFS_SEGMENT_EXTERNAL_LINK="1", MGBFS_GENERIC_PATH_MAXMEMORY="1",
               MGBFS_SEGMENT_PACKET_CONTROL_ADDR="127.0.0.1:12345")
    if scenario in {"balanced", "rank_balanced"}:
        env.pop("MGBFS_GENERIC_PATH_MAXMEMORY")
    if scenario == "pinned":
        env["MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES"] = "1234"
    if window:
        env.pop("MGBFS_SEGMENT_NEAREST_V1")
        env["MGBFS_SEGMENT_WINDOW_V1"] = "1"
    def run():
        return distributed_launch.run_external(
            graph, tmp_path / "query", devices=(0,), native="mgbfs", autotune=False, native_env=env,
            shards=1, capacity=None, max_seconds=60, path_targets=[(1, 0)],
            path_window=dict(max_length=1, disk_budget=4096) if window else None,
            path_window_d_min=1 if scenario == "forward_window" else None)

    if scenario in {"rank_balanced", "rank_output", "rank_relayed"}:
        error = "EXTERNAL_NATIVE_RANK_FAILED" if scenario == "rank_balanced" else "EXTERNAL_PATH_PRESEED_PROOF_MISMATCH"
        with pytest.raises(RuntimeError, match=error):
            run()
        assert jobs == admissions == [None]
        return
    result = run()
    if scenario in ("rank_occupied", "floor_occupied"):
        history = result["path_capacity_recovery"]
        assert history["blocked"] == "PATH_CAPACITY_UNRETIRED_OUTPUT"
        assert result["status"] == "INCOMPLETE" and history["selected_attempt"] == 0
        assert len(jobs) == 1
        return
    if rank_refusal:
        history = result["path_capacity_recovery"]
        assert history["selected_attempt"] == 1 and history["replay_directory"] == "mapped-index"
        first, second = history["attempts"]
        assert history["phase_wall_seconds_total"] == first["phase_wall_seconds"] + second["phase_wall_seconds"]
        assert history["unselected_phase_wall_seconds"] == first["phase_wall_seconds"]
        assert first["native_path_admission"] == dict(phase="window" if window else "nearest", launched=True,
                                                      retired_ranks=2, native_code=code,
                                                      native_phase="segmented-host-memory")
        assert first["graph_completed_through_depth" if window else "search_confirmed_through_depth"] is None
        assert second["status"] == result["status"] == "COMPLETE"
        assert jobs == admissions == [None, str(16 << 20)]
        assert records["production/config"]["packet_job_token"] != records["path-replay/config"]["packet_job_token"]
        if window:
            assert path_capacity.window_root(tmp_path / "query", result) == tmp_path / "query" / "mapped-index"
        return
    if window:
        history = result["path_capacity_recovery"]
        if before_seed:
            assert history["mode"] == "REPLAN_BEFORE_SEED"
            if floor:
                expected = None if scenario == "floor_empty" else str(8 << 20)
                assert admissions == [None, str(16 << 20), expected] and jobs == admissions[1:]
                assert "path-replay/config" in records and "path-reduced/config" in records
                assert history["selected_attempt"] == 2 and result["graph_completed_through_depth"] == 1
                name = "packet-reduced-fresh" if scenario == "floor_empty" else "packet-reduced"
                assert path_capacity.window_root(tmp_path / "query", result) == tmp_path / "query" / name
                assert (tmp_path / "query" / name / "rank-0" / "path.json").is_file()
                return
            assert admissions == [None, str(16 << 20)] and jobs == admissions[1:]
            assert "production/config" not in records and "path-replay/config" in records
            assert history["selected_attempt"] == result["graph_completed_through_depth"] == 1
            assert path_capacity.window_root(tmp_path / "query", result) == tmp_path / "query"
        elif scenario == "forward_window":
            assert records["identity/0"]["path_window_d_min"] == 1
            assert jobs == admissions == [None, str(16 << 20)]
            assert history["selected_attempt"] == result["graph_completed_through_depth"] == 1
        else:
            assert jobs == admissions == [None]
            assert history["blocked"] == "PRESERVE_WINDOW_OUTPUT_DEADLINE"
        return
    if scenario.startswith("cold_risk"):
        lost = scenario == "cold_risk_ram_lost"
        attempts = 2 if lost or scenario == "cold_risk_stop" else 1
        assert admissions == ([str(16 << 20), None] if lost else [str(16 << 20)] * attempts)
        history = result["path_capacity_recovery"]
        assert history.get("initial_mode", history["mode"]) == "PRESELECT_MAPPED_INDEX"
        assert len(history["attempts"]) == attempts and history["selected_attempt"] == attempts - 1
        assert history["attempts"][0]["requested_hash_host_bytes_per_arena"] == 16 << 20
        assert "requested_queue_cap_rows" not in history["attempts"][0]
        if attempts == 2:
            assert history["attempts"][0]["admitted_queue_rows"] == 4096
            assert history["attempts"][1]["requested_queue_cap_rows"] == 2048
            # A native build admitting the full batch still applies the
            # requested queue limit in the arena. Report both quantities.
            packet = history["attempts"][1]["path_packet_plan"]
            assert packet["planned_queue_rows"] == 4096 and packet["admitted_queue_rows"] == 2048
            assert packet["producer_capacity_rows"] == 4096 and packet["additional_reserve_bytes"] == 256 << 20
        assert history["ranks"][1]["cold_reserve_shortfall_bytes"] == 960 << 20
        if scenario == "cold_risk_expired":
            assert not jobs and result["stop_reason"] == "TIME_LIMIT"
        elif scenario == "cold_risk_drift":
            assert jobs == admissions and result["search_confirmed_through_depth"] == 0
            assert history["blocked"] == "PACKET_PLAN_UNVERIFIED"
        else:
            assert jobs == admissions
            assert result["search_confirmed_through_depth"] == 1
        return
    if scenario in {"balanced", "pinned"}:
        assert admissions == jobs == [None]
        assert "path-initial/observation/0" not in records or scenario == "pinned"
        return
    assert admissions == ([None, None] if scenario == "no_ram" else [None, str(16 << 20)])
    if scenario in ("complete", "no_ram"):
        assert jobs == admissions and result["d_min"] == 1
        assert records["production/config"]["packet_job_token"] != records["path-replay/config"]["packet_job_token"]
        if scenario == "no_ram":
            history = result["path_capacity_recovery"]
            assert history["replay_plan"] == "QUEUE_ONLY" and history["mapped_index_blocked"] == "RAM_UNVERIFIED"
            assert history["selected_attempt"] == 1 and history["attempts"][0]["admitted_queue_rows"] == 4096
            retry = history["attempts"][1]
            assert retry["path_packet_plan"]["admitted_queue_rows"] == retry["requested_queue_cap_rows"] == 2048
            assert "requested_hash_host_bytes_per_arena" not in retry
    else:
        assert jobs == [None] and result["search_confirmed_through_depth"] == 0
        assert result["path_capacity_recovery"]["blocked"] == "WORK_DEADLINE"


def test_native_queue_envelope_survives_warm_admission_and_restart(tmp_path, resources):
    launch._native_key_info("native", resources)["path_queue_envelope_v1"] = True
    inventory = [dict(device=i, free_bytes=n << 20, nccl_warmed=True,
                      additional_reserve_bytes=256 << 20, cold_additional_reserve_bytes=2 << 30)
                 for i, n in enumerate((3072, 1088, 4608))]
    placement = path_capacity.preselect_path_index(
        inventory, native="native", env=resources, world=3, generator_count=5,
        state_elements=55000, bidirectional=False, remaining=lambda: None)
    assert "MGBFS_SEGMENT_HASH_HOST_BYTES" in placement["env"]
    assert "MGBFS_SEGMENT_QUEUE_CAP" not in placement["env"]
    env = dict(resources, MGBFS_GENERIC_PATH_MAXMEMORY="1")
    plan = _compact_plan(3, 335, 5)
    note = dict(method="SEGMENTED_PATH_RESOURCE_ENVELOPE_V1", scope="PLAN_ONLY",
                batch=335, queue_rows=559, producer_rows=1675)
    config = dict(plan=plan, path_queue_admission=note)
    first = path_capacity.with_path_packet_geometry(_nearest(), config, env, 5)
    assert first["path_packet_plan"]["queue_admission"] == note
    caps = []

    def retry(folder, attempt):
        folder.mkdir()
        rows = int(attempt["env"]["MGBFS_SEGMENT_QUEUE_CAP"])
        caps.append(rows)
        if rows == 5:
            return _nearest(found=True)
        return dict(_nearest(), path_packet_plan=dict(world=3, generators=5, admitted_queue_rows=rows))

    result = path_capacity._recover_path(
        first, native="native", env=env, output=tmp_path, window=None, world=3,
        bidirectional=False, target_count=1, generator_count=5, remaining=lambda: None,
        initial=placement, launch=retry)
    assert result["d_min"] == 1
    optimum = min(range(5, 559), key=lambda x: max(x / 5, 558 / x))
    assert caps == [optimum, 5]
    assert result["path_capacity_recovery"]["attempts"][0]["admitted_queue_rows"] == 559
    with pytest.raises(RuntimeError, match="PATH_QUEUE_ADMISSION_MISMATCH"):
        path_capacity.with_path_packet_geometry(
            _nearest(), dict(config, path_queue_admission=dict(note, producer_rows=1670)), env, 5)


def test_native_queue_recovery_agrees_before_collective():
    result = path_capacity._proposal([dict(native_queue_envelope=True), {}], None, None, False)
    assert result == {"blocked": "PATH_QUEUE_ABI_MISMATCH"}


def test_direction_covers_equal_radius_independently_of_label_order():
    start = list(range(4))
    swaps = []
    for j in start[1:]:
        action = start.copy()
        action[0], action[j] = action[j], action[0]
        swaps.append(action)
    for actions in (swaps, [start] * 33 + swaps, swaps[::-1] + [start] * 33):
        graph = GraphDefinition.permutation(actions, start)
        target = tuple(reversed(start))
        plan = path_search._auto_nearest_direction(graph, [target], "nearest")
        assert plan["selected"] == "bidirectional"
        assert plan["forward_labelled_edges"] == 3 * len(actions)
        assert plan["reverse_labelled_edges"] == len(actions)
        assert plan["forward_second_rows_lower"] >= plan["reverse_ball_rows"] == 4
        direct = path_search._auto_nearest_direction(graph, [tuple(swaps[0])], "nearest")
        assert direct["reason"] == "DIRECT_TARGET"


def test_direction_charges_distinct_reverse_rows_before_choosing_two_arenas():
    state = list(range(7))
    graph = GraphDefinition.permutation([state[i:] + state[:i] for i in range(1, 5)], state)
    target = tuple(state[6:] + state[:6])
    plan = path_search._auto_nearest_direction(graph, [target], "nearest")
    assert plan["selected"] == "forward"
    assert plan["forward_second_rows_lower"] == 2 and plan["reverse_ball_rows"] == 5
    assert plan["reason"] == "REVERSE_BALL_REQUIRES_MORE_ROWS"
