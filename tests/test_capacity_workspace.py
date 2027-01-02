from dataclasses import replace
from types import SimpleNamespace

import pytest

from multigpubfs.capacity_recovery import (
    local_recovery, recovery_environment, recovery_geometry_options, recovery_portfolio,
)
from multigpubfs.memory_admission import TraversalArm, TraversalMemory, WorkerPlan


def test_archive_checkpoint_only_binds_verified_compatible_trial(tmp_path):
    from multigpubfs.capacity_recovery import _archive_retry_source, attempt_record
    from multigpubfs.launch import _rank_launch_config

    arms, report = _workspace_case()
    cuts = [0, 1 << 31, 1 << 32]
    admission = dict(graph_digest="g", devices=[0, 1], owner_cuts=cuts)
    for row in report["segment_memory_by_rank"]:
        row["resident_codec"] = "unpacked-soa"
    report.update(owner_cuts=cuts, state_archive=dict(
        graph_digest="g", archive_status="INCOMPLETE", layer_sizes=[1, 7], completed_through_depth=1,
        ranks=[dict(manifest_sha256=c * 64) for c in "ab"]))
    def config(**changes):
        return _rank_launch_config(dict(admission, **changes), "g", save_all_states=True)

    with _archive_retry_source(tmp_path, report, lambda: True, arms["hash_index_mapped"], {}):
        assert "archive_checkpoint" not in config(owner_cuts=[0, 2, 1 << 32])
        checkpoint = config()["archive_checkpoint"]
        assert checkpoint["manifests"] == ["a" * 64, "b" * 64]
        assert checkpoint["root"] == str(tmp_path.resolve())
        assert "archive_restored_through_depth" not in attempt_record("retry", report)
        report["segment_memory_by_rank"][0]["archive_restored_through_depth"] = 1
        with pytest.raises(RuntimeError, match="CHECKPOINT_DEPTH"):
            attempt_record("retry", report)
        report["segment_memory_by_rank"][1]["archive_restored_through_depth"] = 1
        assert attempt_record("retry", report)["archive_restored_through_depth"] == 1
    assert "archive_checkpoint" not in config()
    remote = tmp_path / "worker-1" / "retained" / "result"
    report["state_archive"]["ranks"][1]["path"] = str(remote / "rank-1/states-all/manifest.json")
    with _archive_retry_source(tmp_path, report, lambda: True, arms["current"], {}, external=True):
        # Live device capacities determine final external cuts after the planner.
        shared = config(owner_cuts=[0, 2, 1 << 32])
        assert "archive_checkpoint" not in shared
        source = shared["external_archive_checkpoint"]
        assert source["root"] == [str(tmp_path.resolve()), str(remote)]
        assert source["owner_cuts"] == cuts
        report["state_archive"]["ranks"][1]["path"] = str(remote / "rank-0/states-all/manifest.json")
        with pytest.raises(RuntimeError, match="ARCHIVE_LOCATION"):
            config()


@pytest.mark.parametrize("second_queue,keep", [(2048, False), (8192, True)])
def test_mapped_resize_uses_actual_limits_of_each_retry_rank(second_queue, keep):
    from multigpubfs.capacity_recovery import extend_hash_workspace

    arms, report = _workspace_case()
    for row in report["segment_memory_by_rank"]:
        row.update(admitted_batch=8192, actual_queue_capacity=8192)
    report["rank_plans"] = [dict(shards=1, batch=8192)] * 2
    admitted = dict.fromkeys(arms, True)
    pending, workspace = recovery_portfolio(report, {"selected": "current"}, arms, admitted,
                                             save_all_states=True, generators=2, env={})
    for row, capacity in zip(report["segment_memory_by_rank"], (2048, second_queue)):
        row.update(admitted_batch=2048, actual_queue_capacity=capacity)
    name = workspace["mapped_candidate"]
    assert name in pending
    updated = extend_hash_workspace(workspace, pending, [], report, "hash_index_mapped",
                                    arms, admitted, 2, {})
    assert (name in pending) == keep
    assert updated.get("mapped_skip_reason") == (None if keep else "NO_SMALLER_LIVE_WORKSPACE")


def _workspace_case():
    base = TraversalMemory("segmented24", "batch", "default", {})
    mapped = TraversalMemory("segmented24", "batch", "mapped", {},
                             WorkerPlan(hash_index_host_bytes="1000000", hash_index_vram_bytes="0"))
    arms = {"current": TraversalArm(base, "balanced"), "hash_index_mapped": TraversalArm(mapped, "maxmemory")}
    rows = [
        dict(rank=i, admitted_batch=128, actual_queue_capacity=1024, segment_index_allocated_bytes=40000,
             queues_allocated_bytes=6 * (4 + 1024 * 480)) for i in range(2)
    ]
    rows[0]["resource_detail"] = dict(reason="segment_budget", completed_depth=1)
    report = dict(world=2, status="INCOMPLETE", reason="RESOURCE_10", layer_sizes=[1, 7], graph_digest="g",
                  rank_plans=[dict(shards=1, batch=128)] * 2, segment_memory_by_rank=rows)
    return arms, report


def test_radix_floor_is_a_ball_bound_even_with_collisions_and_dependent_coordinates():
    from multigpubfs.graph_definition import GraphDefinition
    from multigpubfs.matrix_residue import radix_ball_floor

    # Nonunit stride 2, shuffled labels, nonzero seed, invariant difference
    # of two moving rows. The fourth row translates both by one.
    moves = [([3, a, -a, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1], 18) for a in (5, 1, 3)]
    graph = GraphDefinition.matrix(4, 1, moves, [4, 1, 0, 1])
    reached = {tuple(graph.start)}
    for depth, expected in enumerate([3, 9, 9], 1):
        reached |= {tuple(graph.successor(list(x), g)) for x in reached for g in range(3)}
        assert radix_ball_floor(graph, depth) == expected <= len(reached)
    moves[0][0][7] = 2
    assert radix_ball_floor(GraphDefinition.matrix(4, 1, moves, graph.start), 2) == 0
    moves[0][0][7] = 1
    moves[0][0][0] = (1 << 62) + 3
    assert radix_ball_floor(GraphDefinition.matrix(4, 1, moves, graph.start), 2) == 0


def test_subset_ball_bound_with_reset_and_repeated_digits():
    from multigpubfs.graph_definition import GraphDefinition
    from multigpubfs.matrix_residue import radix_ball_floor

    # The reset breaks the full alphabet recurrence. The two binary digits
    # alone still witness all residues up to saturation.
    moves = [([a, b, 0, 1], 17) for a, b in [(2, 1), (0, 0), (2, 0), (2, 1)]]
    graph = GraphDefinition.matrix(2, 1, moves, [0, 1])
    reached = {tuple(graph.start)}
    arms, _ = _workspace_case()
    for depth in range(1, 6):
        reached |= {tuple(graph.successor(list(x), g)) for x in reached for g in range(len(moves))}
        assert radix_ball_floor(graph, depth) == len(reached) == min(17, 2 ** depth)
    key = "hash_index_mapped"
    assert recovery_geometry_options(key, arms[key], {"layer_sizes": [1, 1, 2, 4]}, graph) == {
        "resident_prefix_rows": 8, "resident_next_rows": 16}
    # Two equal offsets cannot witness both digits.
    moves[2] = moves[0]
    assert radix_ball_floor(GraphDefinition.matrix(2, 1, moves, [0, 1]), 4) == 0


@pytest.mark.parametrize("external", [False, True])
def test_resident_hash_retry_must_fit_retained_prefix(monkeypatch, external):
    import time
    from multigpubfs import cluster, distributed_launch

    arms, report = _workspace_case()
    key = "hash_index_mapped"
    options = recovery_geometry_options(key, arms[key], report)
    assert options == {"resident_prefix_rows": 8}
    ranks = [dict(history_algorithm="HASH", history_layers=1, state_bytes=8, elements=4, world=2)
             for _ in range(2)]
    monkeypatch.setattr(distributed_launch, "_execution_graph_plan",
                        lambda *args, **kw: {"rank_plans": ranks})
    graph = SimpleNamespace(to_json=lambda: "{}")
    deadline = time.monotonic() + 30
    reserve = 256 << 20
    live = [dict(free_bytes=reserve + 44 * n, additional_reserve_bytes=reserve) for n in (3, 5)]

    def admit():
        if external:
            response = cluster._preflight_execution_candidates(
                graph, None, {}, {key: {}}, live, None, (), None, deadline, **options)
            return response["generic"][key], response["excluded"].get(key)
        allowed, refused = distributed_launch.preflight_execution_candidates(
            graph, None, {key: dict}, live, deadline, **options)
        return allowed[key], refused.get(key)

    assert admit() == (True, None)
    live[1]["free_bytes"] -= 1
    assert admit() == (False, dict(status="NATIVE_ADMISSION_REFUSED",
                                   reason="RESIDENT_PREFIX_EXCEEDS_CAPACITY",
                                   minimum_rows=8, optimistic_rows=7))
    from multigpubfs.graph_definition import GraphDefinition

    # Same graph and initial headroom as the cubic archive measurement.
    q = (1 << 25) + 32
    graph = GraphDefinition.matrix(4, 1, [
        ([2,0,0,h, 4*h,4,0,h*h, 6*h*h,12*h,8,h**3, 0,0,0,1], q) for h in (0, 5)
    ], [0, 0, 0, 1])
    report["layer_sizes"] = [1] + [1 << i for i in range(23)]
    options = recovery_geometry_options(key, arms[key], report, graph)
    for device in live:
        device["free_bytes"] = 568000512
    assert admit() == (False, dict(status="NATIVE_ADMISSION_REFUSED",
                                   reason="RESIDENT_NEXT_BALL_EXCEEDS_CAPACITY",
                                   minimum_rows=1 << 24, optimistic_rows=2*((568000512-reserve)//44)))
    for device in live:
        device["free_bytes"] = reserve + (1 << 23)*44
    assert admit() == (True, None)
    for rank in ranks:
        rank["history_layers"] = 3
    live[1]["free_bytes"] -= 1
    assert admit() == (True, None)


@pytest.mark.parametrize("shards,extra_byte,lanes,expected", [
    (2, 0, 1, 1), (2, 1, 1, None),
    (8, 0, 1, 4), (8, 1, 1, 3), (8, 1, 4, None),
])
def test_one_parent_queue_can_release_a_shard_on_every_constrained_rank(shards, extra_byte, lanes, expected):
    from multigpubfs.capacity_recovery import smaller_hash_geometry

    arms, report = _workspace_case()
    report["rank_plans"] = [dict(shards=shards, batch=1) for _ in range(2)]
    released = 6 * (4 + 8 * 480)
    for i, row in enumerate(report["segment_memory_by_rank"]):
        row.update(admitted_batch=1, actual_queue_capacity=8, queues_allocated_bytes=shards * released,
                   resource_detail=dict(reason="segment_budget", completed_depth=1,
                                        requested_bytes=(shards // 2) * released + i * extra_byte,
                                        remaining_budget_bytes=0, reserve_bytes=0, device_free_bytes=0))
    base = arms["current"]
    if lanes > 1:
        base = replace(base, memory=replace(base.memory, launch_options=dict(owner_lanes=lanes)))
    arm, evidence = smaller_hash_geometry(report, base, 8, {})
    if expected is None:
        assert arm is None and evidence["reason"] == "NO_SMALLER_QUEUE"
    else:
        assert arm.memory.launch_options == dict(shards=expected, _batch=1, queue_capacity=8)
        assert evidence["constrained_ranks"] == [0, 1]
        if expected < shards // 2:
            assert [item["max_shards"] for item in evidence["segment_shard_limits"]] == [4, 3]


@pytest.mark.parametrize("compact", [False, True])
def test_workspace_prices_real_segment_deficit_on_tightest_rank(compact):
    from multigpubfs.capacity_recovery import attempt_record

    arms, report = _workspace_case()
    for i, row in enumerate(report["segment_memory_by_rank"]):
        if compact:
            size = 16 + 1024 * 480
            row.update(packet_transport=dict(producer_layout="compact_tile", producer_slots=2,
                                             producer_rows=1024, producer_queue_allocated_bytes=size),
                       queues_allocated_bytes=2 * size + 8)
        # Rank zero hits the plan budget. Rank one is already 256 KiB
        # below reserve and must release 768 rows per slot.
        gap = (2 if compact else 6) * 480 * (512 if not i else 767) + 1
        row["resource_detail"] = dict(reason="segment_budget", completed_depth=1,
                                      requested_bytes=gap - 262144 if i else gap + 100,
                                      remaining_budget_bytes=100 if not i else gap + 100,
                                      device_free_bytes=268173312 if i else gap + 268435556,
                                      reserve_bytes=268435456)
    _, geometry = recovery_portfolio(report, {"selected": "current"}, arms, dict.fromkeys(arms, True),
                                     save_all_states=False, generators=8)
    assert geometry["queue_capacity"] == (1024 if compact else 256)
    assert geometry["batch"] == 32
    assert geometry["segment_deficit_limits"][-1]["rank"] == 1
    saved = attempt_record("current", report)["workspace_by_rank"]
    assert saved[1]["segment_deficit_bytes"] == gap
    assert saved[1]["rank_plan"]["shards"] == 1
    if compact:
        assert saved[1]["packet_transport"]["producer_rows"] == 1024
    row["resource_detail"]["completed_depth"] = 0
    assert saved[1]["resource_detail"]["completed_depth"] == 1
    assert "segment_deficit_bytes" not in attempt_record("current", report)["workspace_by_rank"][1]
    for name in (geometry["candidate"], geometry["mapped_candidate"]):
        assert arms[name].memory.launch_options["_batch"] == 32


@pytest.mark.parametrize("mapped_stopped", [False, True])
def test_late_hash_observation_can_combine_ram_index_and_smaller_queues(mapped_stopped):
    from multigpubfs.capacity_recovery import extend_hash_workspace

    arms, report = _workspace_case()
    pending = ["hash_index_mapped"]
    attempts = [{"candidate": "current", "status": "INCOMPLETE"}]
    if mapped_stopped:
        attempts.insert(0, dict(candidate=pending.pop(), capacity_stop="SEGMENT_MEMORY_BUDGET"))
    scheduled = pending.copy()
    geometry = extend_hash_workspace(None, pending, attempts, report, "current", arms,
                                     dict.fromkeys(arms, True), 8, {})
    assert pending == scheduled + ["hash_capacity_geometry", "hash_index_mapped_geometry"]
    combined = arms[geometry["mapped_candidate"]].memory
    assert combined.workers == arms["hash_index_mapped"].memory.workers
    assert combined.launch_options == arms[geometry["candidate"]].memory.launch_options
    assert combined.launch_options["queue_capacity"] == 512


@pytest.mark.parametrize("source", ["registry_counts", "registry_archive", "current"])
def test_only_direct_registry_resize_inherits_settings(source):
    arms, report = _workspace_case()
    arms[source] = arms.pop("current")
    registry = SimpleNamespace(settings={"MGBFS_SEGMENT_HASH_HOST_BYTES": "0", "MGBFS_SEGMENT_QUEUE_CAP": "1024"})
    _, proposal = recovery_portfolio(report, {"selected": source}, arms, dict.fromkeys(arms, True),
                                     save_all_states=source == "registry_archive", generators=8)
    env = recovery_environment({}, registry, arms[proposal["candidate"]].memory)
    assert env == ({} if source == "current" else dict(registry.settings, MGBFS_SEGMENT_QUEUE_CAP="512"))


@pytest.mark.parametrize("case,first", [
    ("rectangular", "hash_capacity_geometry"),
    ("one-small-queue", "hash_index_mapped"),
    ("compact", "hash_index_mapped"),
    ("unknown-layout", "hash_index_mapped"),
    ("full-pilot", "hash_index_mapped"),
    ("archive-pilot-for-counts", "hash_capacity_geometry"),
    ("stale-pilot", "hash_capacity_geometry"),
])
def test_queue_must_beat_resident_index_on_every_rank_before_preferring_it(case, first):
    arms, report = _workspace_case()
    rows = report["segment_memory_by_rank"]
    if case == "one-small-queue":
        rows[1]["segment_index_allocated_bytes"] = 2_000_000
    if case == "unknown-layout":
        rows[1]["queues_allocated_bytes"] -= 1
    report["rank_plans"][0]["compact_transport"] = case == "compact"
    execution = {"selected": "current"}
    if case in {"full-pilot", "archive-pilot-for-counts", "stale-pilot"}:
        execution["attempts"] = [dict(candidate="hash_index_mapped", scope="FULL_BFS", native_seconds=1)]
    if case == "archive-pilot-for-counts":
        execution.update(pilot_result_contract="STATE_ARCHIVE", requested_result_contract="LAYER_COUNTS")
    if case == "stale-pilot":
        execution["attempts"].append(dict(candidate="hash_index_mapped", admission="REFUSED"))
    pending, geometry = recovery_portfolio(report, execution, arms, dict.fromkeys(arms, True),
                                           save_all_states=False, generators=8)
    assert pending[0] == first
    assert set(pending[:2]) == {"hash_capacity_geometry", "hash_index_mapped"}
    assert pending[2:] == [geometry["mapped_candidate"]] == ["hash_index_mapped_geometry"]
    if case == "rectangular":
        assert [row["estimated_queue_savings"] for row in geometry["estimates_by_rank"]] == [6 * 512 * 480] * 2


@pytest.mark.parametrize("admitted,reprice", [(True, False), (False, False), (True, True), (False, True), (True, 'partial')])
def test_mapped_smaller_queues_require_their_own_live_admission(tmp_path, admitted, reprice):
    arms, report = _workspace_case()
    output = tmp_path / "out"
    output.mkdir()
    combined = "hash_index_mapped_geometry"
    checks, runs = [], []
    registry = SimpleNamespace(settings={"MGBFS_SEGMENT_HASH_HOST_BYTES": "0", "MGBFS_SEGMENT_QUEUE_CAP": "1024"})

    def readmit(key, arm, quota, best):
        checks.append(key)
        if key != combined:
            return True, None
        batch = 8 if reprice else 64
        assert recovery_geometry_options(key, arm) == {"geometry_by_arm": {key: (1, batch)}}
        options, env = arm.memory.compile_launch(recovery_environment({}, registry, arm.memory))
        assert options == {"shards": 1, "_batch": batch, "queue_capacity": 8 * batch}
        assert env == {"MGBFS_SEGMENT_HASH_HOST_BYTES": "1000000", "MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES": "0"}
        return admitted, "NO_HEADROOM"

    def launch(arm, target, seconds):
        key = checks[-1]
        assert arm is arms[key] and (key != combined or admitted)
        runs.append(key)
        target.mkdir()
        (target / "winner").write_text(key)
        if key == combined:
            return dict(report, status="COMPLETE", reason="FRONTIER_EXHAUSTED", layer_sizes=[1, 7, 9, 2])
        if key == "hash_index_mapped":
            if reprice:
                capacity = 1024 if reprice == "partial" else 256
                rows = [dict(rank=i, actual_queue_capacity=capacity, admitted_batch=capacity // 8,
                             queues_allocated_bytes=6 * (4 + capacity * 480)) for i in range(2)]
                rows[0]["resource_detail"] = dict(reason="segment_budget", completed_depth=2,
                    requested_bytes=1024, remaining_budget_bytes=1024, reserve_bytes=1 << 28,
                    device_free_bytes=(1 << 28) + 1024 - (capacity - 64) * 6 * 480)
                return dict(report, layer_sizes=[1, 7, 9], segment_memory_by_rank=rows)
            return dict(report, layer_sizes=[1, 7, 9], segment_memory_by_rank=[
                dict(rank=0, resource_detail=dict(reason="segment_budget", completed_depth=2)), dict(rank=1)])
        return report

    result, plan = local_recovery(output, report, {"selected": "current"}, arms, dict.fromkeys(arms, True),
                                  launch, deadline=None, save_all_states=False, readmit=readmit, generators=8)
    assert checks == ["hash_capacity_geometry", "hash_index_mapped", combined]
    assert runs == (checks if admitted else checks[:-1])
    assert (output / "winner").read_text() == plan["selected"] == runs[-1]
    assert result["capacity_recovery"]["native_attempts_seconds"] is None
    assert result["capacity_recovery"]["new_states_per_native_second"] is None
    attempts = result["capacity_recovery"]["attempts"]
    if reprice:
        resize = result["capacity_recovery"]["workspace"]["mapped_resize"]
        assert attempts[2]["workspace_by_rank"][0]["segment_deficit_bytes"] == (960 if reprice == "partial" else 192) * 6 * 480
        assert (resize["observed_on"], resize["candidate"], resize["queue_capacity"]) == (
            "hash_index_mapped", combined, 64)
    assert [row.get("completed_depth") for row in attempts] == [1, 1, 2, 3 if admitted else None]
    assert attempts[-1]["status"] == ("COMPLETE" if admitted else "NOT_ADMITTED")


@pytest.mark.parametrize("case", ["live_refusal", "expired", "unexpected_files", "unretired"])
def test_committed_resource_stop_survives_retry_plan_refusal(tmp_path, monkeypatch, case):
    from multigpubfs import capacity_recovery
    from multigpubfs.process_control import NativeGraphAdmissionError

    arms, report = _workspace_case()
    output = tmp_path / "out"
    output.mkdir()
    (output / "generation").write_text("current")
    now = [100]
    report["bfs_seconds"] = 1.5
    monkeypatch.setattr(capacity_recovery, "time", SimpleNamespace(perf_counter=lambda: now[0]))
    checks = []

    def readmit(key, arm, quota, best):
        assert arm is arms[key] and quota is None
        assert (output / "generation").read_text() == "current"
        checks.append(key)
        return True, None

    def launch(arm, target, seconds):
        assert arm is arms[checks[-1]]
        if len(checks) == 1:
            assert seconds == 10
            now[0] += 10 if case == "expired" else 3
            if case == "unexpected_files":
                (target.parent / "unexpected").touch()
            if case == "unretired":
                target.mkdir()
            raise NativeGraphAdmissionError("live graph-plan refused", "GENERIC_DISTRIBUTED_HEADROOM")
        assert seconds == 7 and checks[-1] == "hash_index_mapped"
        target.mkdir()
        (target / "generation").write_text(checks[-1])
        return dict(world=2, graph_digest="g", status="COMPLETE", reason="FRONTIER_EXHAUSTED",
                    layer_sizes=[1, 7, 9, 2], bfs_seconds=3.0)

    def recover():
        return local_recovery(output, report, {"selected": "current"}, arms, dict.fromkeys(arms, True),
                              launch, deadline=110, save_all_states=False, readmit=readmit, generators=8)

    if case == "unretired":
        with pytest.raises(NativeGraphAdmissionError) as exc:
            recover()
        assert checks == ["hash_capacity_geometry"]
        assert exc.value.capacity_best_prefix["layer_sizes"] == [1, 7]
        assert (output / "generation").read_text() == "current"
        return

    result, selection = recover()
    recovery = result["capacity_recovery"]
    attempts = recovery["attempts"]
    assert attempts[0]["capacity_stop"] == "SEGMENT_MEMORY_BUDGET" and attempts[0]["completed_depth"] == 1
    assert attempts[1] == dict(candidate="hash_capacity_geometry", status="REFUSED", stage="PRE_SEED",
                               reason="GENERIC_DISTRIBUTED_HEADROOM")
    assert (output / "generation").read_text() == recovery["selected"] == selection["selected"]
    if case == "live_refusal":
        assert result["bfs_seconds"] == 3.0
        assert recovery["native_attempts_seconds"] == 4.5
        assert recovery["new_states_per_native_second"] == 18 / 4.5
        assert checks == ["hash_capacity_geometry", "hash_index_mapped"]
        assert result["status"] == "COMPLETE" and result["layer_sizes"] == [1, 7, 9, 2]
        assert len(attempts) == 3 and attempts[2]["candidate"] == recovery["selected"] == "hash_index_mapped"
        assert recovery["speed_status"] == "UNVERIFIED"
    else:
        assert checks == ["hash_capacity_geometry"] and len(attempts) == 2
        assert result["status"] == "INCOMPLETE" and result["layer_sizes"] == [1, 7]
        assert recovery["blocked"] == ("WORK_DEADLINE" if case == "expired" else "PRESEED_OUTPUT_UNVERIFIED")


@pytest.mark.parametrize("mapped_admitted", [True, False])
def test_local_preseed_recovery_records_refusals_without_a_committed_root(tmp_path, mapped_admitted):
    from multigpubfs.process_control import NativeGraphAdmissionError

    arms, _ = _workspace_case()
    dense = TraversalMemory("permutation_bitmap", "atomic", "DENSE", {"bitmap_frontier": "dense"})
    arms["ranked_dense"] = TraversalArm(dense, "maxmemory", 24)
    output = tmp_path / "out"
    output.mkdir()
    initial = NativeGraphAdmissionError("first rank group refused", "SEGMENTED_BATCH_ROUTE_ADMISSION")
    initial.drained_rank_output = output.absolute()
    checks, runs = [], []

    def readmit(key, arm, quota, best):
        assert arm is arms[key] and quota is None
        checks.append(key)
        if key == "hash_index_mapped" and not mapped_admitted:
            return False, "SEGMENTED_NO_CAPACITY"
        return True, None

    def launch(arm, target, seconds):
        key = checks[-1]
        assert arm is arms[key]
        runs.append(key)
        target.mkdir()
        if key == "ranked_dense":
            refused = NativeGraphAdmissionError("alternate rank group refused", "DENSE_BITMAP_NO_VRAM")
            refused.drained_rank_output = target.absolute()
            raise refused
        assert key == "hash_index_mapped" and mapped_admitted
        (target / "winner").write_text(key)
        return dict(world=2, graph_digest="g", status="COMPLETE", reason="FRONTIER_EXHAUSTED",
                    layer_sizes=[1, 7, 9, 2])

    def recover():
        return local_recovery(output, None, {"selected": "current"}, arms, dict.fromkeys(arms, True),
                              launch, deadline=None, save_all_states=False, readmit=readmit,
                              generators=8, preseed_error=initial)

    refused_attempts = [
        dict(candidate="current", status="REFUSED", reason=initial.native_code, stage="PRE_SEED"),
        dict(candidate="ranked_dense", status="REFUSED", reason="DENSE_BITMAP_NO_VRAM", stage="PRE_SEED"),
    ]
    if mapped_admitted:
        result, selection = recover()
        assert result["layer_sizes"] == [1, 7, 9, 2]
        assert (output / "winner").read_text() == selection["selected"] == "hash_index_mapped"
        attempts = result["capacity_recovery"]["attempts"]
        assert attempts[:-1] == refused_attempts
        assert attempts[-1]["candidate"] == selection["selected"] and attempts[-1]["status"] == "COMPLETE"
        assert attempts[-1]["completed_depth"] == 3 and attempts[-1]["states"] == 19
    else:
        with pytest.raises(NativeGraphAdmissionError) as failure:
            recover()
        assert failure.value is initial
        assert list(initial.capacity_attempts) == refused_attempts + [
            dict(candidate="hash_index_mapped", status="NOT_ADMITTED", reason="SEGMENTED_NO_CAPACITY")
        ]
        assert not (output / "winner").exists()
    assert checks == ["ranked_dense", "hash_index_mapped"]
    assert runs == (checks if mapped_admitted else ["ranked_dense"])


@pytest.mark.parametrize("failure", ["readmission", "launch", "after-improvement"])
def test_fatal_counts_retry_keeps_history_and_last_verified_generation(tmp_path, failure):
    arms, report = _workspace_case()
    output = tmp_path / "out"
    output.mkdir()
    (output / "generation").write_text("current")
    error = OSError("retry failed")
    runs = []

    def readmit(key, arm, quota, best):
        if failure == "readmission":
            raise error
        return True, None

    def launch(arm, target, seconds):
        runs.append(arm)
        target.mkdir()
        if failure == "after-improvement" and len(runs) == 1:
            (target / "generation").write_text("hash_capacity_geometry")
            return dict(report, layer_sizes=[1, 7, 9], segment_memory_by_rank=[
                dict(rank=0, resource_detail=dict(reason="segment_budget", completed_depth=2)), dict(rank=1)])
        (target / "generation").write_text("unverified")
        raise error

    with pytest.raises(OSError) as failed:
        local_recovery(output, report, {"selected": "current"}, arms, dict.fromkeys(arms, True),
                       launch, deadline=None, save_all_states=False, readmit=readmit, generators=8)
    assert failed.value is error
    improved = failure == "after-improvement"
    assert len(runs) == (0 if failure == "readmission" else 1 + int(improved))
    *previous, last = error.capacity_attempts
    assert [a["completed_depth"] for a in previous] == ([1, 2] if improved else [1])
    assert last == dict(candidate="hash_index_mapped" if improved else "hash_capacity_geometry",
                        status="ERROR", reason="OSError", stage="READMISSION" if failure == "readmission" else "RETRY")
    best = error.capacity_best_prefix
    assert best["output"] == str(output) and best["candidate"] == previous[-1]["candidate"]
    assert (output / "generation").read_text() == best["candidate"]
    assert best["layer_sizes"] == ([1, 7, 9] if improved else [1, 7])
    assert "capacity_recovery" not in report


@pytest.mark.parametrize("case", ["stopped-prefix", "restart-tail", "matched"])
def test_readmitted_recovery_keeps_full_layer_reference_until_publication(tmp_path, case):
    arms, report = _workspace_case()
    output = tmp_path / "out"
    output.mkdir()
    (output / "generation").write_text("original")
    key = "hash_index_mapped"
    execution = dict(status="CAPACITY_REPLANNED", selected=key, reused=True, completed_candidate=key,
                     completed_candidate_layer_sizes=[1, 7, 9, 2])
    if case == "stopped-prefix":
        report["layer_sizes"] = [1, 6]
    launches = []

    def launch(arm, target, seconds):
        launches.append(arm)
        target.mkdir()
        (target / "generation").write_text("replacement")
        tail = [8, 3] if case == "restart-tail" else [9, 2]
        return dict(report, status="COMPLETE", reason="FRONTIER_EXHAUSTED",
                    layer_sizes=report["layer_sizes"] + tail)

    def recover():
        return local_recovery(output, report, execution, arms, dict.fromkeys(arms, True),
                              launch, deadline=None, save_all_states=False)

    if case == "matched":
        result, plan = recover()
        assert result["status"] == "COMPLETE" and plan["selected"] == "current"
        assert plan["speed_status"] == "UNVERIFIED"
        assert (output / "generation").read_text() == "replacement"
    else:
        with pytest.raises(RuntimeError, match="EXECUTION_PILOT_PREFIX_MISMATCH") as failed:
            recover()
        assert (output / "generation").read_text() == "original"
        if case == "restart-tail":
            retained, rejected = failed.value.capacity_attempts
            assert retained["candidate"] == key and retained["completed_depth"] == 1
            assert rejected["status"] == "ERROR" and "completed_depth" not in rejected
            assert failed.value.capacity_best_prefix["layer_sizes"] == [1, 7]
    assert launches == ([] if case == "stopped-prefix" else [arms["current"]])


@pytest.mark.parametrize("case", ["mapped-refused", "equivalent-refused", "pinned", "explicit"])
def test_mapped_workspace_respects_refusals_and_pins(case):
    arms, report = _workspace_case()
    key = "hash_index_mapped"
    mapped = arms[key]
    if case in ("equivalent-refused", "pinned"):
        options = {"queue_capacity": 512, "shards": 1, "_batch": 64}
        arms["prior" if case == "equivalent-refused" else key] = replace(
            mapped, memory=replace(mapped.memory, launch_options=options))
    pending, _ = recovery_portfolio(
        report, {"selected": "current"}, arms, {"current": True, key: case != "mapped-refused", "prior": False},
        save_all_states=False, generators=8, env={"MGBFS_SEGMENT_QUEUE_CAP": "1024"} if case == "explicit" else {},
    )
    assert "hash_index_mapped_geometry" not in arms
    assert "prior" not in pending


@pytest.mark.parametrize("shortfall,stop,first", [
    (1176764416, "SEGMENT_MEMORY_BUDGET", "hash_cold_history"),
    (0, "SEGMENT_MEMORY_BUDGET", "capacity_default"),
    (1176764416, "HASH_SERIES_LIMIT", "capacity_default"),
])
def test_external_history_before_loss_of_warm_admission(shortfall, stop, first):
    from multigpubfs.capacity_recovery import _prioritize_external_history

    pending = ["capacity_default", "hash_dedup_alternate", "hash_cold_history"]
    original = pending.copy()
    selection = dict(resident_admission_by_rank=[dict(cold_reserve_shortfall_bytes=v) for v in (0, shortfall)])
    _prioritize_external_history(pending, selection, dict(candidate="hash_index_mapped", capacity_stop=stop))
    assert pending == [first] + [key for key in original if key != first]


def test_external_index_charges_history_and_tmpfs_before_mapped_sort(monkeypatch):
    from multigpubfs import host_memory
    from multigpubfs.capacity_recovery import _external_index_arm

    mib = 1 << 20
    history = host_memory.ColdHistoryBudget("/dev/shm", 2*mib, 0, tmpfs_bytes=4*mib)
    worker = WorkerPlan(hash_index_host_bytes="0", cold_history=history)
    arm = TraversalArm(TraversalMemory("segmented24", "batch", "cold", {}, worker), "maxmemory")
    mapped = replace(arm, memory=replace(arm.memory, workers=WorkerPlan(hash_index_host_bytes=str(8*mib))))
    def available(*, require_cgroup):
        assert require_cgroup
        return {"available_bytes": 80*mib}
    monkeypatch.setattr(host_memory, "inventory", available)
    result = _external_index_arm(arm, mapped, 2, {})
    assert result.memory.workers.hash_index_host_bytes == str(3*mib)
    assert result.memory.workers.cold_history == history
    tight = replace(arm, memory=replace(arm.memory, workers=replace(
        worker, cold_history=replace(history, tmpfs_bytes=7*mib))))
    resized = _external_index_arm(tight, mapped, 2, {}).memory.workers
    assert resized.cold_history.tmpfs_bytes < 7*mib
    assert int(resized.hash_index_host_bytes) + resized.cold_history.tmpfs_bytes <= 7*mib
    assert _external_index_arm(arm, mapped, 4, {}) is arm
    assert _external_index_arm(arm, mapped, 2, {"MGBFS_SEGMENT_HASH_HOST_BYTES": "0"}) is arm


@pytest.mark.parametrize("late", [False, True])
def test_declined_device_resize_does_not_veto_host_index_with_same_queue(late):
    from multigpubfs.capacity_recovery import extend_hash_workspace

    arms, report = _workspace_case()
    base = arms["current"]
    limits = dict(shards=1, _batch=64, queue_capacity=512)
    arms["prior"] = replace(base, memory=replace(base.memory, launch_options=limits))
    admitted = dict(current=True, prior=False, hash_index_mapped=True)
    if late:
        pending = []
        attempts = [dict(candidate="hash_index_mapped", capacity_stop="SEGMENT_MEMORY_BUDGET")]
        geometry = extend_hash_workspace(None, pending, attempts, report, "current",
                                         arms, admitted, 8, {})
    else:
        pending, geometry = recovery_portfolio(report, dict(selected="current"), arms, admitted,
                                               save_all_states=False, generators=8)
    name = geometry["mapped_candidate"]
    assert pending == ([] if late else ["hash_index_mapped"]) + [name]
    assert name not in admitted and "hash_capacity_geometry" not in arms
    assert arms[name].memory.launch_options == limits
    assert arms[name].memory.workers == arms["hash_index_mapped"].memory.workers


@pytest.mark.parametrize("invalid", [None, "rx_allocated_bytes", "wire_state_bytes_per_row", "tx_exchange_slots"])
def test_compact_resize_accounts_for_verified_carousel_only(invalid):
    from multigpubfs.capacity_recovery import smaller_hash_geometry, attempt_record

    arms, report = _workspace_case()
    row = report["segment_memory_by_rank"][0]
    tile = 16 + 1024 * 480
    pool = 3 * (8 + 1024 * (32 + 448))
    packet = dict(producer_layout="compact_tile", producer_slots=2, producer_rows=1024,
                  producer_queue_allocated_bytes=tile, tx_exchange_slots=3, rx_exchange_slots=3,
                  tx_allocated_bytes=pool, rx_allocated_bytes=pool,
                  wire_record_bytes_per_row=32, wire_state_bytes_per_row=448)
    if invalid:
        packet[invalid] -= 1
    # The producer alone cannot pay this deficit. All eight buffers can,
    # but keeping 257 rows would leave the reserve short by one byte.
    gap = (1024 - 257) * 8 * 480 + 1
    row.update(packet_transport=packet, queues_allocated_bytes=2 * tile,
               resource_detail=dict(reason="segment_budget", completed_depth=1,
                                    requested_bytes=gap, remaining_budget_bytes=0,
                                    reserve_bytes=0, device_free_bytes=0))
    arm, evidence = smaller_hash_geometry(report, arms["current"], 8, {})
    assert arm.memory.launch_options["queue_capacity"] == (512 if invalid else 256)
    assert arm.memory.launch_options["_batch"] == (64 if invalid else 32)
    if invalid:
        assert "segment_deficit_limits" not in evidence
    else:
        assert evidence["segment_deficit_limits"][0]["carousel_bytes_per_row"] == 6 * 480
        assert attempt_record("current", report)["workspace_by_rank"][0]["packet_transport"] == packet


@pytest.mark.parametrize("mapped,reused,cold_first", [(0, False, False), (4096, True, False), (4096, False, True)])
def test_first_composed_stop_uses_live_replan_pressure(tmp_path, monkeypatch, mapped, reused, cold_first):
    from multigpubfs import capacity_recovery as recovery

    arms, report = _workspace_case()
    source = "composed"
    arms[source] = arms.pop("hash_index_mapped")
    report["segment_memory_by_rank"][1]["hash_snapshot_mapped_host_bytes"] = mapped
    selection = dict(selected=source, reused=reused, pilot_capacity_replan=dict(
        selected=source, warm_placement=dict(risk_by_rank=[dict(cold_reserve_shortfall_bytes=42)])))
    cold = "hash_cold_history"
    arms[cold] = replace(arms["current"], preset="maxmemory")
    monkeypatch.setattr(recovery, "recovery_portfolio", lambda *a, **kw: (["current", cold], None))
    donors = []

    def combine(arm, donor, world, env):
        donors.append(donor)
        return arm

    monkeypatch.setattr(recovery, "_external_index_arm", combine)
    checked = []

    def refuse(candidate, arm, budget, retained):
        checked.append(candidate)
        return False, "NO_HEADROOM"

    retained, _ = local_recovery(tmp_path, report, selection, arms, dict.fromkeys(arms, True),
                                 None, deadline=None, save_all_states=False, readmit=refuse)
    assert checked == ([cold, "current"] if cold_first else ["current", cold])
    assert donors == ([arms[source]] if mapped else [])
    assert retained["layer_sizes"] == [1, 7]


def test_mapped_snapshot_retry_preserves_candidate_and_accounts_for_both_runs(tmp_path, monkeypatch):
    from multigpubfs import capacity_recovery as recovery, host_memory

    arms, report = _workspace_case()
    key = "hash_index_mapped"
    rows = report["segment_memory_by_rank"]
    for row in rows:
        row.update(hash_index_mapped_host_limit_bytes=1000000, hash_snapshot_mapped_peak_bytes=950000)
    rows[0]["resource_detail"] = dict(reason="hash_lookup_series_limit", completed_depth=1)
    report["bfs_seconds"] = 3
    monkeypatch.setattr(recovery, "recovery_portfolio", lambda *a, **kw: ([], None))
    monkeypatch.setattr(host_memory, "inventory", lambda: dict(available_bytes=12000000))
    assert recovery._larger_snapshot_arm(report, arms[key], {"MGBFS_SEGMENT_HASH_HOST_BYTES":"1000000"}) is None
    rows[0]["hash_snapshot_mapped_peak_bytes"] = 500000
    assert recovery._larger_snapshot_arm(report, arms[key], {}) is None
    rows[0]["hash_snapshot_mapped_peak_bytes"] = 950000
    def retry(arm, target, seconds):
        assert arm.memory.workers.hash_index_host_bytes == "1500000"
        target.mkdir()
        return dict(report, status="COMPLETE", reason="FRONTIER_EXHAUSTED", layer_sizes=[1,7,2], bfs_seconds=4)

    retained, _ = local_recovery(tmp_path / "output", report, dict(selected=key), arms,
                                 {key:True}, retry, deadline=None, save_all_states=False,
                                 readmit=lambda *args: (True,None))
    proof = retained["capacity_recovery"]
    assert proof["native_attempts_seconds"] == 7
    assert proof["selected_attempt_index"] == 1
    assert proof["attempts"][1]["snapshot_retry_limit_bytes_per_rank"] == 1500000
    assert retained["layer_sizes"] == [1,7,2]


@pytest.mark.parametrize("peer,expected", [("node-a", 1500000), ("node-b", 2000000), (None, None)])
@pytest.mark.parametrize("with_archive", [False, True])
def test_cluster_mapped_series_recovery_agrees_on_shared_ram(tmp_path, monkeypatch, peer, expected, with_archive):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    import time
    from multigpubfs import capacity_recovery, host_memory
    from multigpubfs.cluster import Cluster

    local = threading.local()
    condition = threading.Condition()
    slots = {}

    class Store:
        def put(self, key, value, **kwargs):
            with condition:
                slots[key] = value
                condition.notify_all()

        def get(self, key, **kwargs):
            with condition:
                assert condition.wait_for(lambda: key in slots, 5), key
                return slots[key]

    monkeypatch.setattr(host_memory, "mapped_hash_inventory", lambda:
                        ("node-a", 16000000) if not local.rank else (peer, 12000000) if peer else None)
    monkeypatch.setattr(capacity_recovery, "recovery_portfolio", lambda *a, **kw: ([], None))

    monkeypatch.setattr(capacity_recovery, "archive_retry_guard", lambda *a, **kw: lambda: True)

    def run(rank):
        local.rank = rank
        output = tmp_path / str(rank)
        output.mkdir()
        cluster = SimpleNamespace(placement=SimpleNamespace(rank=rank, world=2), store=Store(),
                                  _release_traversal_memory=lambda: None)
        arms, report = _workspace_case()
        key = "hash_index_mapped"
        for row in report["segment_memory_by_rank"]:
            row.update(hash_index_mapped_host_limit_bytes=1000000, hash_snapshot_mapped_peak_bytes=980000)
        report["segment_memory_by_rank"][0]["resource_detail"] = dict(
            reason="hash_lookup_series_limit", completed_depth=1)

        archive = None
        if with_archive:
            report["state_archive"] = dict(layer_sizes=[1,7], completed_through_depth=1)
            archive = SimpleNamespace(
                verify=lambda *a: "locator", volume=lambda: {"free": 9000},
                budgets=lambda *a: [6000, 7000], publish=lambda *a, **kw: "published")

        def admit(name, live, end, quotas, retained):
            assert quotas == ([6000, 7000] if with_archive else None)
            assert rank == 0 and arms[name].memory.workers.hash_index_host_bytes == str(expected)
            return True, None

        def launch(name, path, live, token, seconds, quota):
            assert arms[name].memory.workers.hash_index_host_bytes == str(expected)
            path.mkdir()
            trial = dict(report, status="COMPLETE", reason="FRONTIER_EXHAUSTED", layer_sizes=[1,7,2])
            if with_archive:
                assert quota == [6000, 7000][rank]
                trial["state_archive"] = dict(layer_sizes=[1,7,2], completed_through_depth=2)
                trial["segment_memory_by_rank"] = [dict(row, archive_restored_through_depth=1)
                                                   for row in report["segment_memory_by_rank"]]
            return trial

        result, _ = Cluster._recover_capacity(
            cluster, output, "test/", report, dict(selected=key), arms, {key:True},
            time.perf_counter(), None, lambda **kw: [], admit, launch, archive=archive, archive_capable=with_archive)
        receipt = result["capacity_recovery"]
        assert receipt["selected_attempt_index"] == int(expected is not None)
        assert receipt["attempts"][-1].get("snapshot_retry_limit_bytes_per_rank") == expected
        if with_archive and expected:
            assert receipt["mode"] == "ARCHIVE_CHECKPOINT"
            assert receipt["archive_restored_through_depth"] == 1
        return result["layer_sizes"]

    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(run, range(2))) == [[1,7,2] if expected else [1,7]] * 2


def test_recovery_permutation_ball_counts_distinct_witnesses():
    from multigpubfs import GraphDefinition
    from multigpubfs.capacity_recovery import _archive_rows_floor

    # Two ternary factors with repeated symbols, a duplicate edge and a
    # coupled extra move. The coupled edge can only shorten paths.
    a = [1, 2, 0, 3, 4, 5]
    b = [0, 1, 2, 4, 5, 3]
    graph = GraphDefinition.permutation([a, a, b, [1, 2, 0, 4, 5, 3]], [1, 0, 0, 2, 0, 0])
    seen = {tuple(graph.start)}
    frontier = seen
    arms, _ = _workspace_case()
    key = "hash_index_mapped"
    sizes = []
    for floor in (3, 6, 8, 9):
        sizes.append(len(frontier))
        frontier = {tuple(graph.successor(list(x), g)) for x in frontier
                    for g in range(graph.generator_count)} - seen
        seen |= frontier
        retained = dict(layer_sizes=list(sizes))
        expected = max(sum(sizes), floor)
        assert _archive_rows_floor(retained, graph) == expected <= len(seen)
        options = recovery_geometry_options(key, arms[key], retained, graph)
        assert options.get("resident_next_rows", sum(sizes)) == expected


@pytest.mark.parametrize("moves,start,full", [
    ([[1, 0, 2, 3], [0, 2, 1, 3], [0, 1, 3, 2]], [0, 1, 2, 3], 24),
    ([[1, 2, 3, 0], [0, 2, 1, 3]], [7, 8, 9, 9], 8),
])
def test_anchor_ball_with_overlapping_moves(moves, start, full):
    from multigpubfs import GraphDefinition
    from multigpubfs.capacity_recovery import _ball_floor

    graph = GraphDefinition.permutation(moves, start)
    seen = {tuple(start)}
    for depth in range(1, 7):
        seen |= {tuple(graph.successor(list(x), g)) for x in seen for g in range(len(moves))}
        floor = _ball_floor(graph, depth)
        assert floor <= len(seen)
        if full == 24:
            assert floor == len(seen)
    assert floor == full



def test_repeated_color_recovery_shares_certified_depth(monkeypatch):
    from multigpubfs import GraphDefinition, capacity_recovery as recovery

    # Two copies of each color. The first swap fixes the initial state,
    # but becomes useful after the middle swap.
    graph = GraphDefinition.permutation(
        [[1, 0, 2, 3], [0, 2, 1, 3], [0, 1, 3, 2]], [7, 7, -2, -2])
    calls = []
    compute = recovery._compute_ball_floor

    def observe(graph, depth):
        calls.append(depth)
        return compute(graph, depth)

    monkeypatch.setattr(recovery, "_compute_ball_floor", observe)
    arms, _ = _workspace_case()
    key = "hash_index_mapped"
    seen = {tuple(graph.start)}
    frontier = seen
    sizes = []
    for depth in range(1, 5):
        sizes.append(len(frontier))
        frontier = {tuple(graph.successor(list(x), g)) for x in frontier
                    for g in range(graph.generator_count)} - seen
        seen |= frontier
        retained = dict(layer_sizes=list(sizes))
        assert recovery._archive_rows_floor(retained, graph) == len(seen)
        assert recovery_geometry_options(key, arms[key], retained, graph)["resident_next_rows"] == len(seen)
    assert len(seen) == 6 and calls == [1, 2, 3, 4]


def test_measured_deficit_small_gap_preserves_geometry_and_actual_owner_lanes():
    from multigpubfs.capacity_recovery import smaller_hash_geometry

    arms, report = _workspace_case()
    report["rank_plans"] = [dict(shards=8, batch=128)] * 2
    for i, row in enumerate(report["segment_memory_by_rank"]):
        row.update(owner_lanes=8, queues_allocated_bytes=6*8*(4+1024*480))
        row["resource_detail"] = dict(reason="segment_budget", completed_depth=1,
            requested_bytes=1, remaining_budget_bytes=0, reserve_bytes=0, device_free_bytes=0)
    arm, receipt = smaller_hash_geometry(report, arms["current"], 8, {})
    assert receipt["selection"] == "MEASURED_DEFICIT_RESOURCE_ENVELOPE_V1"
    assert arm.memory.launch_options == dict(shards=8, queue_capacity=1023, _batch=127)
    # A malformed later rank is not silently ignored as a known bound.
    report["segment_memory_by_rank"][1]["resource_detail"]["completed_depth"] = 0
    _, receipt = smaller_hash_geometry(report, arms["current"], 8, {})
    assert receipt["selection"] == "UNVERIFIED_LEGACY_SHRINK"


def test_compact_peer_status_words_are_not_priced_as_rows():
    from multigpubfs.capacity_recovery import _compact_producer_stride

    # Both possible fixed-header interpretations divide exactly; the
    # missing version must not overstate release by one byte per row.
    world, shards, rows = 3, 2, 3
    total = 4*(world*shards+2+world)+rows*32
    assert _compact_producer_stride(dict(rank_prefilter_evidence_model="sampled-peer-v2"),
                                    rows,total,world,shards) == 32
    assert _compact_producer_stride({},rows,total,world,shards) == 32
    assert _compact_producer_stride(dict(rank_prefilter_evidence_model="unknown"),
                                    rows,total,world,shards) is None


@pytest.mark.parametrize("compact", [False, True])
def test_measured_deficit_envelope_matches_independent_integer_oracle(compact):
    import random
    from fractions import Fraction
    from multigpubfs.capacity_recovery import _deficit_envelope

    rng = random.Random(37501)
    for _ in range(180):
        world = rng.randrange(1,5)
        gen = rng.randrange(1,5)
        shards = rng.randrange(1,9)
        lanes = rng.randrange(1,shards+1)
        q0 = rng.randrange(gen,gen*7+1)
        b0 = rng.randrange(1,q0//gen+1)
        ranks, plans, raw = [], [], []
        for i in range(world):
            capacity=q0+(rng.randrange(0,6) if i else 0)
            batch=b0+(rng.randrange(0,4) if i else 0)
            stride=32+rng.randrange(0,4)*8
            plan=dict(shards=shards,batch=batch,compact_transport=compact)
            row=dict(rank=i,owner_lanes=lanes,admitted_batch=batch,actual_queue_capacity=capacity)
            if compact:
                # The old actual producer can be limited below admitted
                # batches by its transport geometry. Fix the slot class.
                count=min(batch,max(1,capacity//gen))*gen
                slots=rng.choice((1,2))
                extras=world if world>2 else 0
                tile=4*(world*shards+2+extras)+count*stride
                ring=0
                packet=dict(producer_layout="compact_tile",producer_slots=slots,
                    producer_rows=count,producer_queue_allocated_bytes=tile,
                    rank_prefilter_evidence_model="sampled-peer-v2" if extras else "total-v1")
                if slots==2 and world>1 and rng.choice((True,False)):
                    payload=rng.randrange(0,5)*8
                    pool=3*(8*min(shards,capacity)+capacity*(32+payload))
                    packet.update(tx_exchange_slots=3,rx_exchange_slots=3,tx_allocated_bytes=pool,
                        rx_allocated_bytes=pool,wire_record_bytes_per_row=32,wire_state_bytes_per_row=payload)
                    ring=6*(32+payload)
                row.update(packet_transport=packet,queues_allocated_bytes=slots*tile)
                max_gain=(count-gen)*slots*stride+(capacity-gen)*ring
                gap=rng.randrange(1,max_gain+2)
                raw.append((capacity,count,slots*stride,ring,gap))
            else:
                banks=world*(2 if world==1 else 3)
                size=banks*shards*(4+capacity*stride)
                row["queues_allocated_bytes"]=size
                max_gain=size-banks*lanes*(4+gen*stride)
                gap=rng.randrange(1,max_gain+2)
                raw.append((size,banks,stride,gap))
            row["resource_detail"]=dict(reason="segment_budget",completed_depth=1,
                requested_bytes=gap,remaining_budget_bytes=0,reserve_bytes=0,device_free_bytes=0)
            ranks.append(row);plans.append(plan)
        report=dict(world=world,status="INCOMPLETE",reason="RESOURCE_10",
                    layer_sizes=[1,3],rank_plans=plans,segment_memory_by_rank=ranks)
        before=dict(shards=shards,batch=b0,queue_capacity=q0)
        feasible=[]
        for sh in ([shards] if compact else range(lanes,shards+1)):
            for q in range(gen,q0+1):
                for b in range(1,min(b0,q//gen)+1):
                    if compact:
                        ok=all(b*gen<=n and (n-b*gen)*tile+(cap-q)*ring>=gap
                               for cap,n,tile,ring,gap in raw)
                    else:
                        ok=all(size-banks*sh*(4+q*stride)>=gap for size,banks,stride,gap in raw)
                    if ok:
                        score=tuple(sorted((Fraction(sh,shards),Fraction(q,q0),Fraction(b,b0))))
                        feasible.append((score,(sh,q,b)))
        expected=max(feasible, default=None)
        actual=_deficit_envelope(report,gen,before,1)
        if expected is None or expected[1]==(shards,q0,b0):
            assert actual is None
        else:
            assert actual is not None
            assert (actual["shards"],actual["queue_capacity"],actual["batch"])==expected[1]
            assert all(r["released_queue_bytes_lower"]>=r["deficit_bytes"]
                       for r in actual["queue_release_lower_by_rank"])
