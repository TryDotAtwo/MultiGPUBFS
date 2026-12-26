"""Admission and result ownership are the same for both native entry points."""

from contextlib import ExitStack
import json

import pytest

from multigpubfs.production_selection import LocalPilotResult, NativeSelectionError, require_native_selection


def test_resident_reference_needs_live_generation_and_a_proven_cold_shortfall(monkeypatch):
    from multigpubfs import generic_session
    from multigpubfs.production_selection import resident_reference

    def choose(usable, rows):
        monkeypatch.setattr(generic_session, "owner_pilot_selection",
                            lambda native, devices, env, inventory: usable and env == {"current": "1"})
        return resident_reference(rows, "native", [0, 1], lambda: {"current": "1"})

    ok = dict(nccl_warmed=True, additional_reserve_bytes=256, cold_additional_reserve_bytes=2048,
              free_bytes=2100)
    low = dict(ok, free_bytes=1792)
    assert choose(True, [ok, low])[1]["cold_reserve_shortfall_bytes"] == 256
    boundary = choose(True, [ok, dict(ok, free_bytes=2048)])[1]
    assert boundary["cold_headroom_bytes"] == boundary["cold_reserve_shortfall_bytes"] == 0
    assert choose(True, [ok, dict(ok, free_bytes=2049)]) is None
    assert choose(False, [ok, low]) is None
    assert choose(True, [ok, ok]) is None
    assert choose(True, [dict(ok, nccl_warmed=False), low]) is None
    assert choose(True, [ok, dict(low, free_bytes=255)]) is None


@pytest.mark.parametrize("case", ["warm", "archive", "device_first", "device_refused", "narrow", "pinned", "packed", "dense", "retired", "mapped_refused"])
def test_resident_hash_window_needs_live_workers_and_mapped_recovery(monkeypatch, case):
    from dataclasses import replace
    from time import monotonic

    from multigpubfs import api, distributed_launch, generic_session, launch
    from multigpubfs.capacity_recovery import recovery_candidates
    from multigpubfs.graph_definition import GraphDefinition
    from multigpubfs.memory_admission import TraversalMemory, compile_traversal_arms
    from multigpubfs.production_selection import resident_hash_plan

    graph = GraphDefinition.matrix(2, 1, [([2, 0, 0, 1], 96), ([2, 1, 0, 1], 96)], [0, 1])
    archive = case in ("archive", "device_first", "device_refused")
    caps = dict(segmented_strategies_v1={"batch": True}, segmented_hash_series_v1=True,
                segmented_packet_transport_v1=True, segmented_exact_exchange_v1=True,
                graph_save_all_states_v1=archive, graph_profile_state_archive_v1=archive)
    memory = TraversalMemory("segmented24", "batch", "SEGMENTED_BOUNDED_HASH", {})
    host_budget = lambda: 128 << 20
    configs = compile_traversal_arms(
        graph, "maxmemory", memory, lambda preset: memory, caps, {}, balanced_key="current",
        automatic=True, compact_allowed=True, save_all_states=archive, world=2, host_budget=host_budget,
    )
    selected, control = "hash_index_hybrid", "hash_index_mapped"
    if case == "packed":
        worker = replace(memory.workers, affine_packed="matrix")
        configs["packed"] = replace(configs[selected], memory=replace(memory, workers=worker))
    elif case == "dense":
        configs["dense"] = replace(configs[selected], rank_domain=1024)
    admitted = dict.fromkeys(configs, True)
    env = {"MGBFS_SEGMENT_QUEUE_CAP": "1536"} if case == "pinned" else {}
    inventory = [dict(device=i, free_bytes=1792 << 20, physical_free_bytes=1792 << 20,
                      nccl_warmed=True, additional_reserve_bytes=256 << 20,
                      cold_additional_reserve_bytes=2048 << 20) for i in range(2)]
    if case == "narrow":
        inventory[1]["physical_free_bytes"] = 320 << 20
    if case == "device_refused":
        admitted["current"] = False
    if case == "archive":
        for row in inventory:
            row.update(free_bytes=2112 << 20, physical_free_bytes=2112 << 20)

    def prepare(arm):
        options, worker = arm.memory.compile_launch(env)
        worker = api._traversal_exchange_env(worker, caps, 2, None, arm.preset, False, lambda: "localhost:9000")
        return launch.run_graph(
            graph, None, devices=(0, 1), memory_preset=arm.preset, memory_backend=arm.memory.backend,
            segment_strategy=arm.memory.strategy, backend="generic", _native_env=worker, autotune=False,
            _prepare_execution_env=True, **options,
        )

    plans, excluded = [], {}

    def plan(native, settings, definition, directory, rows, shards, *, raise_refusal):
        assert rows is inventory and raise_refusal
        plans.append((settings["MGBFS_SEGMENT_QUEUE_CAP"], settings.get("MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES")))
        return None if case == "mapped_refused" and len(plans) == 2 else {"plan": {}}

    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(launch, "native_runtime", lambda *a, **k: ("native", {}))
    monkeypatch.setattr(launch, "_require_memory_backend", lambda *a: caps)
    monkeypatch.setattr(distributed_launch, "_execution_graph_plan", plan)
    monkeypatch.setattr(generic_session, "owner_pilot_selection",
                        lambda *a: ("pool", 2 if case == "retired" and plans else 1))
    result = resident_hash_plan(graph, configs, admitted, inventory, native="native", devices=[0, 1],
                                env=env, prepare=prepare, host_budget=host_budget,
                                deadline=monotonic() + 5, excluded=excluded, save_all_states=archive)
    if case not in ("warm", "archive", "device_first", "device_refused"):
        assert result is None
        if case == "mapped_refused":
            assert excluded["resident_hash_index_mapped"]["reason"] == "MISSING_GRAPH_PLAN"
        return
    arm, risk, evidence = result
    assert evidence["save_all_states"] is archive
    assert plans == [("32768", None), ("2048", "0")]
    if case == "device_first":
        assert evidence["candidate"] == "current" and evidence["deferred_candidate"] == selected
        assert int(arm.memory.workers.hash_index_host_bytes) == host_budget()
        assert configs["current"].memory.workers.hash_index_host_bytes == "0"
        assert evidence["deferred_queue_capacity"] == arm.memory.launch_options["queue_capacity"]
        retries = recovery_candidates("current", {**configs, selected: arm}, admitted, {},
                                      save_all_states=True, stop="SEGMENT_MEMORY_BUDGET")
        assert {selected, control} <= set(retries)
        return
    assert evidence["candidate"] == selected
    assert evidence["estimated_queue_bytes"] <= evidence["queue_budget_bytes"]
    assert evidence["queue_capacity"] == arm.memory.launch_options["queue_capacity"] == 32768
    if case == "archive":
        assert risk[0]["cold_reserve_shortfall_bytes"] == 0
        assert risk[0]["cold_headroom_bytes"] == 64 << 20
        assert risk[0]["isolated_archive_margin_bytes"] == 256 << 20
    else:
        assert risk[0]["cold_reserve_shortfall_bytes"] == 256 << 20
    assert control in recovery_candidates(selected, {**configs, selected: arm}, admitted, {},
                                          stop="SEGMENT_MEMORY_BUDGET")
    assert not configs[control].memory.launch_options


@pytest.mark.parametrize("admission", ["refused", "changed", "accepted"])
def test_external_owner_readmission_never_replaces_winner(admission):
    from multigpubfs.distributed_launch import _readmit_external_owner
    from multigpubfs.memory_admission import BITMAP_OWNER_LAYOUT_ENV

    requests = []
    selected = dict(chosen="lex-rank-interval", status="OWNER_LAYOUT_MEASURED_PREFIX_WINNER")

    def query(label, inventory, shards, capacity, batch, env):
        requests.append((batch, env[BITMAP_OWNER_LAYOUT_ENV[-1]]))
        if admission == "refused":
            return dict(error="BITMAP_DOMAIN_NO_VRAM")
        return dict(value=dict(plan=dict(batch=batch + (admission == "changed"))))

    response = _readmit_external_owner(selected, dict(plan=dict(batch=8192)), [], 1, None, None, {}, query)
    assert requests == [(8192, "0")] and selected["chosen"] == "lex-rank-interval"
    if admission == "accepted":
        assert response["value"]["plan"]["batch"] == 8192
    else:
        assert response == dict(error="BITMAP_DOMAIN_NO_VRAM" if admission == "refused"
                                else "OWNER_LAYOUT_RESIDENT_GEOMETRY_CHANGED")


def test_local_measured_owner_refusal_preserves_native_error(tmp_path, monkeypatch):
    from time import monotonic
    from multigpubfs import generic_session, launch, owner_layout, profile_selection
    from multigpubfs.process_control import NativeGraphAdmissionError

    baseline = dict(devices=[0, 1], inventory=[{}, {}], additional_reserve_bytes=0,
                    plan=dict(shards=1, batch=8192))
    monkeypatch.setattr(generic_session, "owner_pilot_selection", lambda *a: None)
    monkeypatch.setattr(profile_selection, "local_profile_hardware", lambda *a: None)
    monkeypatch.setattr(owner_layout, "read_owner_profile", lambda *a, **kw: None)
    monkeypatch.setattr(owner_layout, "rank_layout_candidates", lambda *a, **kw: ("lex-rank-interval", {}))

    def admit(cmd, env, end):
        if cmd[1] == "graph-plan":
            return baseline
        raise NativeGraphAdmissionError("BITMAP_DOMAIN_NO_VRAM", "BITMAP_DOMAIN_NO_VRAM")

    def pilot(*args, bitmap_owner_layout, **kwargs):
        row = dict(admitted_batch=8192, actual_queue_capacity=4096, owner_lanes=1)
        return dict(plan=baseline["plan"], layer_sizes=[1, 20, 400, 2000, 5000],
                    layer_seconds=[2 if bitmap_owner_layout == "cyclic" else 1] * 4,
                    segment_memory_by_rank=[row, row], reason="PROFILE_LAYER_LIMIT")

    monkeypatch.setattr(owner_layout, "_admit_local_query", admit)
    monkeypatch.setattr(launch, "run_graph", pilot)
    with pytest.raises(NativeGraphAdmissionError, match="BITMAP_DOMAIN_NO_VRAM"):
        owner_layout.select_local_owner(object(), "native", {}, baseline,
                                        ["native", "graph-info", "graph", "0,1"],
                                        tmp_path, "balanced", monotonic() + 5)


def test_empty_catalog_explains_preflight_without_inventing_a_pilot():
    exclusion = dict(status="NATIVE_ADMISSION_REFUSED", native_code="GENERIC_DISTRIBUTED_HEADROOM")
    selection = dict(selected="current", candidates=[], attempts=[], excluded={"current": exclusion})
    with pytest.raises(NativeSelectionError, match="native_code=GENERIC_DISTRIBUTED_HEADROOM") as refused:
        require_native_selection(selection, {"current": False})
    assert refused.value.reason == "NOT_IN_ADMITTED_CATALOG"
    assert refused.value.selection is selection and not selection["attempts"]


def test_failed_pilot_cannot_authorize_an_unobserved_plan():
    attempt = dict(candidate="current", reason="ExternalTrialUnavailable",
                   external_trial_failure=dict(index=0, reason="RANK_EXIT"))
    evidence = dict(selected="current", status="INCONCLUSIVE", attempts=[attempt])
    admitted = {"current": True, "other": True}
    with pytest.raises(NativeSelectionError, match="RANK_EXIT") as refused:
        require_native_selection(evidence, admitted)
    assert refused.value.selection is evidence
    evidence["selected"] = "other"
    with pytest.raises(NativeSelectionError, match="NO_PILOT_FOR_SELECTED_PLAN"):
        require_native_selection(evidence, admitted)


def test_small_selection_moves_one_complete_output_and_cannot_replay_old_states(tmp_path):
    output = tmp_path / "result"
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    (pilot / "states.json").write_text(json.dumps({"current": [[2, 1]]}))
    report = dict(status="COMPLETE", reason="FRONTIER_EXHAUSTED", layer_sizes=[1, 1])
    evidence = dict(selected="current", completed_candidate="current", status="SMALL_NATIVE_COMPLETE",
                    scope="FULL_BFS", matched_layer_sizes=[1, 1], completed_candidate_layer_sizes=[1, 1])
    with ExitStack() as stack:
        result = LocalPilotResult(stack, output)
        result.capture("current", pilot, report)
        wrong = dict(evidence, matched_layer_sizes=[1, 2])
        with pytest.raises(NativeSelectionError, match="CONTRACT_MISMATCH"):
            result.publish(wrong)
        assert not output.exists()
        assert result.publish(evidence) is report
        assert result.publish(dict(evidence, reused=True)) is None
    assert json.loads((output / "states.json").read_text()) == {"current": [[2, 1]]}


def test_local_measured_first_counts_identify_one_full_launch(tmp_path):
    from hashlib import sha256
    from types import SimpleNamespace

    graph = SimpleNamespace(digest=lambda: "same-graph")
    report = dict(status="COMPLETE", reason="FRONTIER_EXHAUSTED", layer_sizes=[1, 2],
                  graph_digest=graph.digest(), states_sha256=sha256(b"{}").hexdigest(), bfs_seconds=0.3)
    trial = dict(candidate="current", native_seconds=0.3, reason=report["reason"],
                 scope="FULL_BFS", layer_sizes=[1, 2])
    selected = dict(status="MEASURED", selected="current", balanced_reference="current",
                    timing_basis="native_seconds", compared_seconds={"current": 0.3, "other": 0.5},
                    scope="FULL_BFS", matched_layer_sizes=[1, 2], attempts=[trial])
    with ExitStack() as stack:
        pilot = LocalPilotResult(stack, tmp_path / "out")
        folder = tmp_path / "first"
        folder.mkdir()
        (folder / "states.json").write_bytes(b"{}")
        pilot.capture("current", folder, report, layout_graph=graph)
        assert pilot.publish(dict(selected, attempts=[trial, trial])) is None
        assert pilot.publish(dict(selected, timing_basis="two_round_mean_native_seconds")) is None
        assert pilot.publish(dict(selected, scope="MATCHED_PREFIX")) is None
        assert pilot.publish(selected) == report
        assert (pilot.output / "states.json").read_bytes() == b"{}"


@pytest.mark.parametrize("unrated", [False, True])
def test_local_retains_only_fastest_complete_challenger(tmp_path, unrated):
    from hashlib import sha256
    from types import SimpleNamespace

    graph = SimpleNamespace(digest=lambda: "same-graph")
    times = {"current": 0.5, "second": 0.3, "third": 0.2, "fourth": 0.4}
    trials = []
    with ExitStack() as stack:
        pilot = LocalPilotResult(stack, tmp_path / "out")
        for key, elapsed in times.items():
            folder = tmp_path / key
            folder.mkdir()
            data = json.dumps({"candidate": key}).encode()
            (folder / "states.json").write_bytes(data)
            report = dict(status="COMPLETE", reason="FRONTIER_EXHAUSTED", layer_sizes=[1, 2],
                          graph_digest=graph.digest(), states_sha256=sha256(data).hexdigest(), bfs_seconds=elapsed)
            trials.append(dict(candidate=key, scope="FULL_BFS", native_seconds=elapsed,
                               layer_sizes=[1, 2], reason=report["reason"]))
            pilot.capture(key, folder, report, layout_graph=graph)
            if key == "second":
                retired = pilot._challenger[2]
        assert not retired.exists()
        selection = dict(status="MEASURED", selected="third", balanced_reference="third",
                         timing_basis="native_seconds", compared_seconds=times, scope="FULL_BFS",
                         matched_layer_sizes=[1, 2], attempts=trials)
        if unrated:
            selection.update(status="COMPLETION_FALLBACK_UNVERIFIED", speed_status="UNVERIFIED",
                             completed_candidate="third", completed_candidate_layer_sizes=[1, 2],
                             attempts=[dict(candidate="third", reason="PILOT_DEADLINE"), trials[2]])
            assert pilot.publish(dict(selection, completed_candidate_layer_sizes=[1, 3])) is None
            assert pilot.publish(dict(selection, attempts=[trials[2], trials[2]])) is None
        assert pilot.publish(selection)["bfs_seconds"] == 0.2
        if unrated:
            assert selection["production_result_source"] == "COMPLETED_UNRATED_LOCAL_PILOT"
            assert selection["production_performance_status"] == "UNVERIFIED"
    assert json.loads((pilot.output / "states.json").read_bytes()) == {"candidate": "third"}


def test_measured_layout_can_only_publish_its_own_intact_current_counts(tmp_path):
    from hashlib import sha256
    from types import SimpleNamespace
    from multigpubfs.memory_admission import DENSE_LAYOUT_CONTROLS

    layout, canonical = next(iter(DENSE_LAYOUT_CONTROLS.items()))
    pair = dict(layout=layout, canonical=canonical)
    graph = SimpleNamespace(digest=lambda: "this-graph")
    selected = dict(status="MEASURED", selected=layout, completed_layout_screen=pair,
                    scope="FULL_BFS", final_round_skipped="COMPLETE_LAYOUT_LAUNCH_OVERHEAD",
                    attempts=[dict(candidate=layout, scope="FULL_BFS", layer_sizes=[1, 2])],
                    matched_layer_sizes=[1, 2])
    with ExitStack() as stack:
        pilot = LocalPilotResult(stack, tmp_path / "out")
        pilot.capture("base", tmp_path, {"status": "INCOMPLETE"})
        for key in (canonical, layout):
            folder = tmp_path / key
            folder.mkdir()
            encoded = json.dumps({"candidate": key}).encode()
            (folder / "states.json").write_bytes(encoded)
            pilot.capture(key, folder, dict(status="COMPLETE", reason="FRONTIER_EXHAUSTED",
                          graph_digest=graph.digest(), layer_sizes=[1, 2],
                          states_sha256=sha256(encoded).hexdigest()), layout_graph=graph)
        assert pilot.publish(dict(selected, reused=True)) is None
        assert pilot.publish(dict(selected, scope="MATCHED_PREFIX")) is None
        assert pilot.publish(dict(selected, requested_result_contract="STATE_ARCHIVE")) is None
        _, winning, _ = pilot.layouts[layout]
        _, losing, _ = pilot.layouts[canonical]
        (winning / "states.json").write_bytes((losing / "states.json").read_bytes())
        with pytest.raises(NativeSelectionError, match="COUNTS_INVALID"):
            pilot.publish(selected)
        assert not pilot.output.exists()


def _small_archive(pilot, *, external_rank=False):
    from hashlib import sha256
    from types import SimpleNamespace

    from multigpubfs import GraphDefinition
    from multigpubfs.traversal_receipt import write_analytic_state_archive, write_state_archive

    graph = GraphDefinition.permutation([[1, 0]], [-7, 301])
    orbit = SimpleNamespace(iter_layer_states=lambda d: [graph.start[::-1] if d else graph.start])
    pilot.mkdir()
    rank_dir = (pilot.parent if external_rank else pilot) / "rank-0"
    rank_dir.mkdir()
    rank, current, previous, _ = write_analytic_state_archive(
        rank_dir, graph, orbit, [1, 1], None, count_complete=True, sample_limit=2)
    snapshot = json.dumps(dict(current=current, previous_small=previous)).encode()
    (pilot / "states.json").write_bytes(snapshot)
    report = dict(status="COMPLETE", reason="FRONTIER_EXHAUSTED", layer_sizes=[1, 1], world=1,
                  graph_digest=graph.digest(), states_sha256=sha256(snapshot).hexdigest())
    write_state_archive(pilot, report, [rank])
    return graph, report


def test_small_archive_survives_pilot_cleanup_and_publication(tmp_path):
    from multigpubfs.traversal_receipt import iter_archived_states

    pilot, output = tmp_path / "pilot", tmp_path / "result"
    graph, report = _small_archive(pilot)
    evidence = dict(selected="current", completed_candidate="current", status="SMALL_NATIVE_COMPLETE",
                    scope="FULL_BFS", matched_layer_sizes=[1, 1], completed_candidate_layer_sizes=[1, 1],
                    pilot_result_contract="STATE_ARCHIVE", requested_result_contract="STATE_ARCHIVE")
    with ExitStack() as stack:
        result = LocalPilotResult(stack, output)
        assert result.capture_archive(graph, "current", pilot, report) is True
        assert not output.exists()
        assert result.publish(evidence) is report
        assert evidence["production_result_source"] == "COMPLETED_LOCAL_PILOT"
    assert not pilot.exists()
    assert [list(iter_archived_states(output, report["state_archive"], depth))
            for depth in (0, 1)] == [[(-7, 301)], [(301, -7)]]


def _quota_archive(pilot, failed):
    from hashlib import sha256
    from types import SimpleNamespace

    from multigpubfs import GraphDefinition
    from multigpubfs.execution_selection import _archive_quota_prefix, _bind_selected_pilot
    from multigpubfs.host_memory import archive_finalization_reserve
    from multigpubfs.traversal_receipt import write_analytic_state_archive, write_state_archive

    graph = GraphDefinition.matrix(2, 64, [([1, 1, 0, 1], 5)], [0] * 64 + [1] * 64)
    sizes = [1] * (failed + 1)
    orbit = SimpleNamespace(iter_layer_states=lambda d: [[d] * 64 + [1] * 64])
    # Leave room for the first index entry, but not one more 1024-byte row.
    budget = archive_finalization_reserve(graph.state_elements) + 1024 * failed + 192
    rank_dir = pilot / "rank-0"
    rank_dir.mkdir(parents=True)
    rank, _, _, stopped = write_analytic_state_archive(
        rank_dir, graph, orbit, sizes, None, count_complete=False, sample_limit=2, disk_budget=budget)
    assert stopped and rank["rows"] == failed
    snapshot = json.dumps(dict(current=orbit.iter_layer_states(failed),
                               previous_small=[graph.start] if failed else [])).encode()
    (pilot / "states.json").write_bytes(snapshot)
    geometry = [dict(world=1, shards=1, batch=32, queue_capacity=32, capacity=128, state_bytes=1024)]
    report = dict(status="INCOMPLETE", reason="STATE_ARCHIVE_DISK_BUDGET", world=1,
                  state_archive_failed_depth=failed, graph_digest=graph.digest(), layer_sizes=sizes,
                  rank_plans=geometry, segment_memory_by_rank=[dict(state_archive_disk_budget_bytes=budget)],
                  states_sha256=sha256(snapshot).hexdigest(), bfs_seconds=0.1)
    write_state_archive(pilot, report, [rank])
    proof = _archive_quota_prefix(report)
    assert proof and proof["failed_depth"] == failed
    trial = dict(candidate="current", scope="COMMITTED_PREFIX", reason=report["reason"], archive_stop=report["reason"],
                 last_depth=failed, layer_sizes=sizes, rank_geometry=geometry, native_seconds=0.1)
    selection = dict(status="ARCHIVE_QUOTA_PREFIX", selected="current", attempts=[trial],
                     scope="COMMITTED_PREFIX", speed_status="UNVERIFIED", completed_pilot_preset="maxmemory",
                     matched_layer_sizes=sizes, archive_quota_prefix=proof,
                     pilot_result_contract="STATE_ARCHIVE", requested_result_contract="STATE_ARCHIVE")
    _bind_selected_pilot(selection, trial)
    return graph, report, selection


@pytest.mark.parametrize("failed", [0, 1])
def test_quota_publishes_only_sealed_layers_and_preserves_computed_frontier(tmp_path, failed):
    from multigpubfs.traversal_receipt import iter_archived_states

    pilot, output = tmp_path / "pilot", tmp_path / "published"
    graph, report, selection = _quota_archive(pilot, failed)
    require_native_selection(selection, {"current": True})
    with ExitStack() as stack:
        result = LocalPilotResult(stack, output)
        assert result.capture_archive(graph, "current", pilot, report)
        assert not result.capture_archive(graph, "current", pilot, report)
        assert not output.exists()
        assert result.publish(selection) is report
        assert selection["production_result_source"] == "QUOTA_LIMITED_LOCAL_ARCHIVE_PILOT"
        with pytest.raises(NativeSelectionError, match="OUTPUT_MISSING"):
            result.publish(selection)
    assert report["status"] == "INCOMPLETE"
    assert len(report["layer_sizes"]) == failed + 1
    assert json.loads((output / "states.json").read_text())["current"] == [[failed] * 64 + [1] * 64]
    archive = report["state_archive"]
    assert archive["layer_sizes"] == [1] * failed
    if failed:
        assert list(iter_archived_states(output, archive, 0)) == [tuple(graph.start)]
    with pytest.raises(IndexError, match="DEPTH_UNAVAILABLE"):
        list(iter_archived_states(output, archive, failed))


@pytest.mark.parametrize("failed,path", [
    (0, "rank-0/states-all/layers.jsonl"), (0, "rank-0/states-all/states.bin"),
    (0, "rank-0/states-all/manifest.json"), (1, "states.json"), (1, "state-archive.json"),
])
def test_quota_refuses_lost_or_changed_output_instead_of_launching_again(tmp_path, failed, path):
    graph, report, selection = _quota_archive(tmp_path / "pilot", failed)
    with ExitStack() as stack:
        result = LocalPilotResult(stack, tmp_path / "out")
        with pytest.raises(NativeSelectionError, match="OUTPUT_MISSING"):
            result.publish(selection)
        assert result.capture_archive(graph, "current", tmp_path / "pilot", report)
        altered = result.retained[1] / path
        altered.write_bytes(altered.read_bytes() + b" ")
        with pytest.raises(NativeSelectionError, match="ARCHIVE_QUOTA_OUTPUT_INVALID"):
            result.publish(selection)
        assert not result.output.exists()


def test_quota_is_bound_to_one_partial_trial_and_external_trial_zero(tmp_path):
    _, _, selection = _quota_archive(tmp_path / "pilot", 1)
    trial, = selection["attempts"]
    for overrides in (dict(attempts=[]), dict(attempts=[trial, trial]), dict(reused=True),
                      dict(scope="FULL_BFS"), dict(requested_result_contract="LAYER_COUNTS"),
                      dict(attempts=[dict(trial, archive_stop="STATE_ARCHIVE_WRITE_FAILED")]),
                      dict(attempts=[dict(trial, last_depth=0)]), dict(matched_layer_sizes=[1])):
        with pytest.raises(NativeSelectionError, match="ARCHIVE_QUOTA_TRIAL_MISMATCH"):
            require_native_selection(dict(selection, **overrides), {"current": True})
    external = dict(selection, selected="balanced_default", selected_external_trial=0,
                    attempts=[dict(trial, candidate="balanced_default", external_trial=0)])
    require_native_selection(external, {"balanced_default": True})
    with pytest.raises(NativeSelectionError, match="ARCHIVE_QUOTA_TRIAL_MISMATCH"):
        require_native_selection(dict(external, selected_external_trial=1), {"balanced_default": True})
    with ExitStack() as stack, pytest.raises(NativeSelectionError, match="ARCHIVE_QUOTA_TRIAL_MISMATCH"):
        LocalPilotResult(stack, tmp_path / "out").publish(external)


@pytest.mark.parametrize("contract,reason", [
    ("STATE_ARCHIVE", "CAPACITY_ARCHIVE_LAUNCH_DOMINATED"),
    ("LAYER_COUNTS", "CAPACITY_COUNTS_LAUNCH_DOMINATED"),
])
def test_maxmemory_complete_result_needs_a_fresh_launch_cost_witness(contract, reason):
    from multigpubfs.api import _record_execution_scope
    from multigpubfs.execution_selection import confirms_execution

    sizes = [1, 120000]
    trial = dict(candidate="current", scope="FULL_BFS", layer_sizes=sizes,
                 native_seconds=0.1, wall_seconds=3.0, reason="FRONTIER_EXHAUSTED")
    evidence = dict(selected="current", completed_candidate="current", status="SMALL_NATIVE_COMPLETE",
                    scope="FULL_BFS", matched_layer_sizes=sizes, completed_candidate_layer_sizes=sizes,
                    pilot_result_contract=contract, requested_result_contract=contract,
                    final_round_skipped=reason, attempts=[trial])
    report = dict(status="COMPLETE", reason="FRONTIER_EXHAUSTED", layer_sizes=sizes)
    if contract == "STATE_ARCHIVE":
        report["state_archive"] = dict(archive_status="COMPLETE", layer_sizes=sizes, completed_through_depth=1)
    assert confirms_execution(evidence, report)
    other = "LAYER_COUNTS" if contract == "STATE_ARCHIVE" else "STATE_ARCHIVE"
    assert not confirms_execution(dict(evidence, requested_result_contract=other), report)
    for change in (dict(wall_seconds=0.11), dict(reused_full_pilot=True), dict(scope="MATCHED_PREFIX"),
                   dict(layer_sizes=[1, 119999]), dict(reason="TIME_LIMIT")):
        assert not confirms_execution(dict(evidence, attempts=[dict(trial, **change)]), report)
    for reused in (False, True):
        policy = {}
        _record_execution_scope(policy, dict(execution_selection=dict(evidence, reused=reused)))
        assert policy["execution_comparison_scope"] == "UNVERIFIED"


def _screen_with_headroom(headroom):
    from functools import partial
    from multigpubfs.execution_selection import _small_action_screen
    inventory = [dict(free_bytes=headroom * 2, additional_reserve_bytes=0),
                 dict(free_bytes=headroom + 1, additional_reserve_bytes=1)]
    return partial(_small_action_screen, inventory=inventory)


def test_small_screen_bounds_synchronized_components_and_compiled_ranks():
    from multigpubfs import GraphDefinition
    _small_action_screen = _screen_with_headroom(3**10 * 30 * 8)

    # Twelve triples, one marker per triple. One move rotates all at once.
    # The product is 3**12 but an exact shared phase has only three values.
    move = [3*i + (j+1)%3 for i in range(12) for j in range(3)]
    graph = GraphDefinition.permutation([move], [1, 0, 0]*12, expected_max_unique_states=3)
    assert not _small_action_screen(graph)
    assert _small_action_screen(graph, 3)
    assert not _small_action_screen(graph, 3**12)
    # Ten such triples fit by component multisets alone, unlike C(30,10).
    assert _small_action_screen(GraphDefinition.permutation([move[:30]], [1, 0, 0]*10))


def test_medium_archive_screen_limits_work_and_requires_a_cheap_complete_trial():
    from multigpubfs import GraphDefinition
    from multigpubfs.execution_selection import _completion_reason
    _small_action_screen = _screen_with_headroom(362880 * 9 * 2 * 8)

    cycle = list(range(1, 9)) + [0]
    swap = [1, 0] + list(range(2, 9))
    graph = GraphDefinition.permutation([cycle, swap], list(range(9)))
    assert not _small_action_screen(graph, archive=True) and _small_action_screen(graph)
    graph = GraphDefinition.permutation([cycle, swap], [*range(7), 7, 7])
    assert _small_action_screen(graph, archive=True)
    from multigpubfs.execution_selection import _cold_archive_probe
    cold = dict(nccl_warmed=False, cold_additional_reserve_bytes=2 << 30,
                additional_reserve_bytes=2 << 30, free_bytes=9 << 30)
    assert _cold_archive_probe(graph, [cold, cold], 32)
    for change in (dict(nccl_warmed=True), dict(free_bytes=2 << 30),
                   dict(additional_reserve_bytes=256 << 20), dict(cold_additional_reserve_bytes=None)):
        assert not _cold_archive_probe(graph, [cold, dict(cold, **change)], 32)
    assert not _cold_archive_probe(graph, [cold, cold], 0)
    assert not _small_action_screen(GraphDefinition.permutation([cycle, swap, swap], list(range(9))), archive=True)
    assert _completion_reason("balanced", "current", [1, 362879], .6, 4, "STATE_ARCHIVE") == "ARCHIVE_SETUP_DOMINATES"
    assert not _completion_reason("balanced", "current", [1, 362879], .6, 1, "STATE_ARCHIVE")
    resident = dict(pilot_launch_mode="resident")
    for wall, expected in [(1.0, "RESIDENT_REFERENCE_ARCHIVE_COMPLETE"), (4.0, "ARCHIVE_SETUP_DOMINATES")]:
        assert _completion_reason("balanced", "current", [1, 362879], .6, wall, "STATE_ARCHIVE",
                                  evidence=resident) == expected
    assert _completion_reason("balanced", "current", [1, 524288], .6, 1, "STATE_ARCHIVE",
                              evidence=resident) == "RESIDENT_REFERENCE_ARCHIVE_COMPLETE"
    assert _completion_reason("balanced", "current", [1, 524288], .4, .6, "STATE_ARCHIVE",
                              evidence=resident) == "RESIDENT_REFERENCE_ARCHIVE_COMPLETE"
    assert _completion_reason("maxmemory", "current", [1, 524288], .4, .9, "STATE_ARCHIVE")
    assert not _completion_reason("balanced", "balanced_default", [1, 524288], .4, 2, "STATE_ARCHIVE", 1)
    assert _completion_reason("maxmemory", "current", [1, 362879], .6, 1.3, "STATE_ARCHIVE")
    assert not _completion_reason("maxmemory", "current", [1, 362879], .6, 1, "STATE_ARCHIVE")
    assert _completion_reason("balanced", "current", [1, 2000000], .12, .5, "LAYER_COUNTS") == "LOCAL_COUNTS_SETUP_DOMINATES"
    for arm, trial, label in [("current", None, "LOCAL"), ("balanced_default", 0, "EXTERNAL")]:
        def reason(native, wall):
            return _completion_reason("balanced", arm, [1, 2000000], native, wall, "LAYER_COUNTS", trial)

        assert reason(.16, .5) == f"{label}_COUNTS_SETUP_DOMINATES"
        assert reason(1, 3) == f"{label}_COUNTS_SETUP_DOMINATES"
        assert reason(.5, 1.49) == f"{label}_COUNTS_SETUP_DOMINATES"
        assert reason(1.01, 4) == f"{label}_COUNTS_SETUP_DOMINATES"
        assert not reason(.5, .99)
        assert reason(.5, 1.) == f"{label}_COUNTS_SETUP_DOMINATES"
    assert not _completion_reason("balanced", "balanced_default", [1, 2000000], .4, 2, "LAYER_COUNTS", 1)


@pytest.mark.parametrize("key,external,native,wall", [
    ("current", None, 0.14, 0.45), ("balanced_default", 0, 0.09, 0.48),
    ("current", None, 0.4, 1.3), ("balanced_default", 0, 0.5, 1.6),
])
def test_large_fast_archive_requires_complete_first_reference(key, external, native, wall):
    from multigpubfs.execution_selection import confirms_execution

    sizes = [1, 2_000_000]
    trial = dict(candidate=key, scope="FULL_BFS", layer_sizes=sizes, native_seconds=native,
                 wall_seconds=wall, reason="FRONTIER_EXHAUSTED", external_trial=external)
    selection = dict(selected=key, completed_candidate=key, status="SMALL_NATIVE_COMPLETE",
                     scope="FULL_BFS", matched_layer_sizes=sizes, completed_candidate_layer_sizes=sizes,
                     completed_pilot_preset="balanced", selected_external_trial=external,
                     pilot_result_contract="STATE_ARCHIVE", requested_result_contract="STATE_ARCHIVE",
                     final_round_skipped="ARCHIVE_SETUP_DOMINATES", attempts=[trial])
    archive = dict(archive_status="COMPLETE", layer_sizes=sizes, completed_through_depth=1)
    result = dict(status="COMPLETE", reason="FRONTIER_EXHAUSTED", layer_sizes=sizes, state_archive=archive)
    assert confirms_execution(selection, result)
    for change in (dict(native_seconds=1.01, wall_seconds=1), dict(wall_seconds=1.9*native), dict(reused_full_pilot=True)):
        assert not confirms_execution(dict(selection, attempts=[dict(trial, **change)]), result)
    assert not confirms_execution(selection, dict(result, state_archive=dict(archive, archive_status="INCOMPLETE")))


def test_small_matrix_screen_counts_fixed_entries_and_external_seed():
    from multigpubfs import GraphDefinition
    _small_action_screen = _screen_with_headroom(65536 * 2 * 2 * 8)

    def fits(start, moduli):
        moves = [([1, 1, 0, 1], m) for m in moduli]
        return _small_action_screen(GraphDefinition.matrix(2, 1, moves, start))

    # Exactly one modular box fits, but an external seed adds a row.
    assert fits([0, 1], [65536, 7])
    assert not fits([-1, 1], [65536, 7])
    assert not fits([0, 7], [65536, 7])
    assert not fits([0, 1], [65536] * 5)
    assert not fits([0, 1], [65536, 0])

    # One varying entry despite two output columns and a nonidentity
    # second row. The other column stays zero under all words.
    graph = GraphDefinition.matrix(2, 2, [([1, 1, 0, -1], 65536)], [0, 0, 32768, 0])
    assert _small_action_screen(graph)
    # The first generator fixes the seed, but after the second generator
    # it can change the first row. Both variable rows count toward work.
    graph = GraphDefinition.matrix(3, 1, [
        ([1, 1, 0, 0, 1, 0, 0, 0, 1], 257),
        ([1, 0, 0, 0, 1, 1, 0, 0, 1], 257),
    ], [0, 0, 1])
    _small_action_screen = _screen_with_headroom(257**2 * 3 * 2 * 8)
    assert _small_action_screen(graph)
    assert not _small_action_screen(graph, archive=True)
    # A fixed point needs no modulus to bound its orbit.
    assert _small_action_screen(GraphDefinition.matrix(1, 1, [([-1], 0)], [0]))



@pytest.mark.parametrize("n,wall", [(131101, 3.0), (32797, 0.2), (1048605, 0.09)])
@pytest.mark.parametrize("recover", [False, True])
def test_maxmemory_counts_publishes_verified_terminal_states(tmp_path, monkeypatch, n, wall, recover):
    from hashlib import sha256
    from time import monotonic
    from multigpubfs import GraphDefinition, execution_selection

    graph = GraphDefinition.matrix(2, 1, [([2, 0, 0, 1], n), ([2, 1, 0, 1], n)], [0, 1])
    # Zero is the root. Only one one-bit integer is new at depth one.
    bits = n.bit_length() - 1
    sizes = [1] + [1 << i for i in range(bits)] + [29]
    snapshot = json.dumps({"current": [[x, 1] for x in range(1 << bits, n)]}).encode()
    clock = [monotonic()]
    monkeypatch.setattr(execution_selection, "monotonic", lambda: clock[0])
    calls = []

    def launch(key, directory, depth, end):
        calls.append(key)
        if recover and key == "current":
            return dict(status="INCOMPLETE", reason="RESOURCE_10", layer_sizes=sizes[:12],
                        segment_memory_by_rank=[dict(resource_detail=dict(reason="segment_budget", completed_depth=11))])
        directory.mkdir()
        (directory / "states.json").write_bytes(snapshot)
        clock[0] += wall
        return dict(status="COMPLETE", reason="FRONTIER_EXHAUSTED", layer_sizes=sizes,
                    graph_digest=graph.digest(), states_sha256=sha256(snapshot).hexdigest(), bfs_seconds=0.07)

    with ExitStack() as stack:
        output = tmp_path / "result"
        result = LocalPilotResult(stack, output)
        _, proof = execution_selection.choose_execution(
            graph, ("current", "capacity_default", "other"), "maxmemory", clock[0] + 110, launch,
            pilot_directory=tmp_path, capture_counts=result.capture_counts)
        assert calls == (["current", "capacity_default"] if recover else ["current"])
        expected = "CAPACITY_COMPLETED_LOCAL_COUNTS" if recover else "CAPACITY_COUNTS_LAUNCH_DOMINATED"
        if not recover and wall == 0.09:
            expected = "CAPACITY_COUNTS_SHORT_COMPLETE"
        assert proof["final_round_skipped"] == expected
        assert result.publish(proof)["layer_sizes"] == sizes
        assert proof["speed_status"] == "UNVERIFIED"
    assert (output / "states.json").read_bytes() == snapshot


@pytest.mark.parametrize("other", ["warp", "batch"])
def test_capacity_publishes_only_unanimous_alternate_hash(tmp_path, other):
    from hashlib import sha256
    from time import monotonic
    from multigpubfs import GraphDefinition, execution_selection

    graph = GraphDefinition.matrix(2, 1, [([2, b, 0, 1], 131101) for b in (0, 1)], [0, 1])
    sizes = [1] + [1 << i for i in range(17)] + [29]
    calls = []
    alt = "hash_dedup_alternate"

    def launch(key, directory, depth, end):
        calls.append(key)
        if key == "current":
            return dict(status="INCOMPLETE", reason="RESOURCE_10", layer_sizes=sizes[:12],
                        segment_memory_by_rank=[dict(resource_detail=dict(reason="segment_budget", completed_depth=11))])
        directory.mkdir()
        snapshot = json.dumps({"current": [[x, 1] for x in range(1 << 17, 131101)]}).encode()
        (directory / "states.json").write_bytes(snapshot)
        return dict(status="COMPLETE", reason="FRONTIER_EXHAUSTED", layer_sizes=sizes,
                    graph_digest=graph.digest(), states_sha256=sha256(snapshot).hexdigest(), bfs_seconds=.07,
                    world=2, segment_memory_by_rank=[dict(segment_strategy=s) for s in ("warp", other)])

    with ExitStack() as stack:
        result = LocalPilotResult(stack, tmp_path / "result")
        key, proof = execution_selection.choose_execution(
            graph, ("current", alt, "capacity_default"), "maxmemory", monotonic()+110, launch,
            pilot_directory=tmp_path, capture_counts=result.capture_counts)
        if other == "warp":
            assert calls == ["current", alt] and key == alt
            proof["launch_segment_strategy"] = "warp"
        else:
            assert calls == ["current", alt, "capacity_default"] and key == "capacity_default"
        assert proof["final_round_skipped"] == "CAPACITY_COMPLETED_LOCAL_COUNTS"
        assert result.publish(proof)["layer_sizes"] == sizes
        assert proof["speed_status"] == "UNVERIFIED"


@pytest.mark.parametrize("fault", ["damaged_manifest", "external_rank"])
def test_small_archive_rejects_corrupt_or_nonportable_manifest(tmp_path, fault):
    pilot, output = tmp_path / "pilot", tmp_path / "result"
    # The external rank has valid content and digests, but would not move with the pilot.
    graph, report = _small_archive(pilot, external_rank=fault == "external_rank")
    if fault == "damaged_manifest":
        manifest = pilot / report["state_archive"]["manifest"]
        manifest.write_bytes(manifest.read_bytes() + b"\n")
    with ExitStack() as stack:
        result = LocalPilotResult(stack, output)
        with pytest.raises(RuntimeError, match="^COMPLETED_PILOT_ARCHIVE"):
            result.capture_archive(graph, "current", pilot, report)
    assert not output.exists()


def _capacity_plans():
    from multigpubfs.memory_admission import TraversalArm, TraversalMemory, WorkerPlan

    return {
        "current": TraversalArm(TraversalMemory("segmented24", "batch", "resident", {}), "balanced"),
        "hash_index_mapped": TraversalArm(TraversalMemory(
            "segmented24", "batch", "mapped", {},
            WorkerPlan(hash_index_host_bytes="1000000", hash_index_vram_bytes="0")), "maxmemory"),
    }


def test_archive_keeps_live_mapped_group_only_when_cold_reserve_cannot_fit():
    from multigpubfs.production_selection import warm_archive_choice, select_native_plan
    from multigpubfs.memory_admission import TraversalArm, TraversalMemory, WorkerPlan

    plans = _capacity_plans()
    plans["hash_affine_packed_matrix"] = TraversalArm(TraversalMemory(
        "segmented24", "batch", "packed", {}, WorkerPlan(affine_packed="matrix")), "maxmemory")
    live = dict.fromkeys(plans, True)
    rows = [dict(nccl_warmed=True, free_bytes=m << 20, additional_reserve_bytes=256 << 20,
                 cold_additional_reserve_bytes=2048 << 20) for m in (510, 3000)]

    def choose():
        return warm_archive_choice(plans, live, rows, list(plans), {}, {})

    evidence = choose()["evidence"]
    assert select_native_plan(evidence, live, plans, "maxmemory", save_all_states=True) == "hash_index_mapped"
    assert evidence["attempts"] == [] and evidence["speed_status"] == "UNVERIFIED"
    assert evidence["risk_by_rank"][0]["cold_reserve_shortfall_bytes"] == 1538 << 20
    live["hash_index_mapped"] = False
    assert choose() is None
    live["hash_index_mapped"] = True
    rows[1]["nccl_warmed"] = False
    assert choose() is None
    rows[1]["nccl_warmed"] = True
    rows[0]["free_bytes"] = 3000 << 20
    assert choose() is None


@pytest.mark.parametrize("change,expected", [
    ({}, "compact"),
    ({"layer_sizes": [1, 5001, 4999]}, "wide"),
    ({"reason": "TIME_LIMIT"}, "wide"),
    ({"commit_seconds": float("nan")}, "wide"),
])
def test_capacity_replan_uses_only_matched_bitmap_commits(change, expected):
    from multigpubfs.memory_admission import TraversalArm, TraversalMemory
    from multigpubfs.production_selection import select_native_plan

    plans = _capacity_plans()
    for key, batch in (("wide", 512), ("compact", 128)):
        plans[key] = TraversalArm(TraversalMemory("permutation_bitmap", "batch", "default",
                                                 {"_batch": batch}), "maxmemory", 1 << 20)
    refused = dict(candidate="current", admission="SEGMENTED_BATCH_ROUTE_ADMISSION",
                   reason="NativeGraphAdmissionError")
    wide = dict(candidate="wide", reason="PROFILE_LAYER_LIMIT", scope="MATCHED_PREFIX",
                layer_sizes=[1, 5000, 5000], last_depth=2, commit_seconds=.8)
    compact = dict(wide, candidate="compact", commit_seconds=.2)
    compact.update(change)
    decision = dict(selected="current", attempts=[refused, wide, compact], status="INCONCLUSIVE")
    assert select_native_plan(decision, dict.fromkeys(plans, True), plans, "maxmemory") == expected
    assert decision["speed_status"] == "UNVERIFIED"
    comparisons = decision["pilot_capacity_replan"].get("bitmap_prefix_comparisons")
    if change:
        assert not comparisons
    else:
        assert comparisons[0]["order"] == ["compact", "wide"]


def test_only_maxmemory_can_replan_a_measured_memory_refusal():
    from multigpubfs.production_selection import select_native_plan

    plans = _capacity_plans()
    live = dict.fromkeys(plans, True)
    trial = dict(candidate="current", admission="SEGMENTED_BATCH_ROUTE_ADMISSION",
                 reason="NativeGraphAdmissionError")
    decision = dict(selected="current", attempts=[trial], status="INCONCLUSIVE",
                    selected_rank_geometry=[dict(batch=20)])
    with pytest.raises(NativeSelectionError, match=trial["admission"]):
        select_native_plan(decision, live, plans, "balanced")
    with pytest.raises(NativeSelectionError):
        select_native_plan(decision, dict(live, hash_index_mapped=False), plans, "maxmemory")
    assert select_native_plan(decision, live, plans, "maxmemory") == "hash_index_mapped"
    assert decision["attempts"] == [trial]
    assert decision["pilot_capacity_replan"]["reason"] == trial["admission"]
    assert decision["speed_status"] == "UNVERIFIED" and "selected_rank_geometry" not in decision


@pytest.mark.parametrize("trial", [
    dict(reason="STATE_ARCHIVE_LAYER", capacity_stop="STATE_ARCHIVE_WRITE_FAILED"),
    dict(reason="RESOURCE_10", capacity_stop="SEGMENT_MEMORY_BUDGET", capacity_stop_depth=3),
    dict(reason="RESOURCE_10", capacity_stop="UNKNOWN", capacity_stop_depth=4),
])
def test_maxmemory_never_replans_from_an_unconfirmed_pilot_stop(trial):
    from multigpubfs.production_selection import select_native_plan

    plans = _capacity_plans()
    decision = dict(selected="current", status="INCONCLUSIVE",
                    attempts=[dict(trial, candidate="current", last_depth=4)])
    with pytest.raises(NativeSelectionError):
        select_native_plan(decision, dict.fromkeys(plans, True), plans, "maxmemory")
    assert decision["selected"] == "current" and "pilot_capacity_replan" not in decision


def test_maxmemory_keeps_pilot_then_production_stops_on_completed_restart(tmp_path):
    from multigpubfs.capacity_recovery import local_recovery
    from multigpubfs.memory_admission import TraversalArm, TraversalMemory, WorkerPlan
    from multigpubfs.production_selection import select_native_plan

    plans = _capacity_plans()
    plans["hash_index_hybrid"] = TraversalArm(TraversalMemory(
        "segmented24", "batch", "hybrid", {}, WorkerPlan(hash_index_host_bytes="1000000")), "maxmemory")
    live = dict.fromkeys(plans, True)
    pilot = dict(candidate="current", reason="RESOURCE_10", capacity_stop="SEGMENT_MEMORY_BUDGET",
                 last_depth=4, capacity_stop_depth=4)
    decision = dict(selected="current", status="INCONCLUSIVE", attempts=[pilot],
                    final_round_skipped="ALL_PILOTS_CAPACITY_STOPPED")
    assert select_native_plan(decision, live, plans, "maxmemory") == "hash_index_mapped"
    output = tmp_path / "output"
    output.mkdir()
    report = dict(status="INCOMPLETE", graph_digest="g", layer_sizes=[1] * 8, reason="RESOURCE_10",
                  segment_memory_by_rank=[dict(resource_detail=dict(reason="segment_budget", completed_depth=7))])

    def launch(arm, target, seconds):
        assert arm == plans["hash_index_hybrid"]
        target.mkdir()
        return dict(status="COMPLETE", graph_digest="g", layer_sizes=[1] * 10, reason="FRONTIER_EXHAUSTED")

    result, plan = local_recovery(output, report, decision, plans, live, launch,
                                  deadline=None, save_all_states=False)
    assert plan["attempts"] == [pilot]
    assert plan["final_round_skipped"] == "ALL_PILOTS_CAPACITY_STOPPED"
    assert plan["pilot_capacity_replan"] == dict(
        candidate="current", last_depth=4, reason="SEGMENT_MEMORY_BUDGET", selected="hash_index_mapped")
    assert plan["selected"] == "hash_index_hybrid"
    assert [(a["candidate"], a["completed_depth"]) for a in result["capacity_recovery"]["attempts"]] == [
        ("hash_index_mapped", 7), ("hash_index_hybrid", 9)]


@pytest.mark.parametrize("peak, winner, status", [
    (128, "other", "MEASURED"),
    (256, "current", "NO_ADMISSIBLE_MEMORY_GAIN"),
    (None, "current", "PHYSICAL_PEAK_UNAVAILABLE"),
])
def test_local_capacity_uses_exact_retained_winner(tmp_path, peak, winner, status):
    from hashlib import sha256
    from types import SimpleNamespace

    graph = SimpleNamespace(digest=lambda: "same-graph")
    times = {"current": 0.3, "other": 0.5}
    attempts = []
    with ExitStack() as stack:
        pilot = LocalPilotResult(stack, tmp_path / "out")
        for key, elapsed in times.items():
            folder = tmp_path / key
            folder.mkdir()
            data = json.dumps({"candidate": key}).encode()
            (folder / "states.json").write_bytes(data)
            report = dict(status="COMPLETE", reason="FRONTIER_EXHAUSTED", layer_sizes=[1, 2],
                          graph_digest=graph.digest(), states_sha256=sha256(data).hexdigest(), bfs_seconds=elapsed)
            attempts.append(dict(candidate=key, native_seconds=elapsed, reason=report["reason"],
                                 scope="FULL_BFS", layer_sizes=[1, 2], physical_peak_scope="gpu",
                                 physical_peak_bytes_by_rank=[256 if key == "current" else peak or 128],
                                 physical_devices_by_rank=["node:1" if peak is None and key != "current" else "node:0"],
                                 physical_work_identity={"graph": "same"},
                                 physical_baseline_bytes_by_rank=[32]))
            pilot.capture_capacity(graph, key, folder, report)
            assert not folder.exists()
        selection = dict(status=status, selected=winner, balanced_reference="current",
                         balanced_reference_scope="MATCHED_PILOT_COHORT", compared_candidates=list(times),
                         timing_basis="native_seconds", compared_seconds=times, scope="FULL_BFS",
                         matched_layer_sizes=[1, 2], attempts=attempts)
        assert pilot.publish(dict(selection, attempts=attempts[:1])) is None
        actual = next(row for row in attempts if row["candidate"] == winner)
        assert pilot.publish(dict(selection, attempts=[*attempts, dict(actual)])) is None
        alias = dict(actual, reused_full_pilot=True, wall_seconds=0.0)
        assert pilot.publish(dict(selection, attempts=[*attempts, dict(alias, layer_sizes=[1])])) is None
        selection["attempts"] = [*attempts, alias]
        assert pilot.publish(selection)["bfs_seconds"] == times[winner]
        if peak is None:
            assert selection["production_result_source"] == "COMPLETED_UNRATED_LOCAL_PILOT"
            assert selection["speed_status"] == selection["production_performance_status"] == "UNVERIFIED"
    assert json.loads((pilot.output / "states.json").read_bytes()) == {"candidate": winner}
    assert not list(tmp_path.glob(".bfs-first-*"))


def test_warm_capacity_counts_shortcut_needs_complete_group_and_admission():
    from multigpubfs.execution_selection import _completion_reason, _RESIDENT_CAPACITY_COUNTS

    def decide(wall, hits, **admission):
        return _completion_reason("maxmemory", "current", [1, 1000000], 0.443, wall, "LAYER_COUNTS",
                                  evidence=dict(pilot_launch_mode="resident", pilot_communicator_reused_by_rank=hits,
                                                **admission))

    admission = dict(rank_geometry=[dict(world=2)] * 2, admitted_batches=[32]*2,
                     admitted_queue_capacities=[64]*2)
    for wall in (0.584, 1.001):
        assert decide(wall, [True, True]) is None
        assert decide(wall, [True, False], **admission) is None
        assert decide(wall, [True, True], **admission) == _RESIDENT_CAPACITY_COUNTS
