import json
from pathlib import Path

import pytest

import multigpubfs.api as api
from multigpubfs import GraphDefinition, open_session


@pytest.mark.parametrize("suffix", [False, True])
def test_reversal_distance_and_all_labelled_window_words(tmp_path, suffix):
    from itertools import product

    start = list(range(5))
    moves = [start[:k][::-1] + start[k:] for k in (2, 3, 4, 5, 2, 1)]
    if suffix:
        moves = [[4 - i for i in row[::-1]] for row in moves]
    graph = GraphDefinition.permutation(moves, start)

    def apply(word):
        state = start
        for label in word:
            state = [state[i] for i in moves[label]]
        return state

    target = apply([3, 2, 1, 0])
    expected = [word for length in range(6) for word in product(range(len(moves)), repeat=length)
                if apply(word) == target]
    with open_session(gpus=2, output_root=tmp_path) as session:
        result = session.solve(graph, targets=[target], preset="maxmemory", goal_mode="window",
                               direction="forward", extra_steps=1)
        assert result.report["backend"] == "analytic_reversal_window"
        assert result.report["d_min"] == len(expected[0]) == 4
        assert result.report["exact_window_word_count"] == len(expected)
        assert sorted(tuple(r["generator_ids"]) for r in result.iter_paths()) == sorted(expected)
        nearest = session.solve(graph, targets=[target], preset="maxmemory")
        assert nearest.report["backend"] == "analytic_reversal_path"
        assert nearest.report["d_min"] == 4
        assert apply(next(iter(nearest.iter_paths()))["generator_ids"]) == target


def test_shared_label_distances_match_directed_bfs_with_duplicate_labels():
    from multigpubfs.coupled_layers import compile_coupled_layers

    start = (1, 1, 2, 3, 4, 5, 6)
    moves = [(1, 2, 0, 3, 4, 5, 6), (0, 1, 2, 4, 3, 5, 6),
             (1, 0, 2, 4, 5, 3, 6), (1, 0, 2, 4, 5, 3, 6)]
    graph = GraphDefinition.permutation([list(m) for m in moves], list(start))
    plan = compile_coupled_layers(graph, lambda: None)
    frontier, seen, sizes = {start}, set(), []
    while frontier:
        rows = list(plan.iter_layer_states(len(sizes)))
        assert len(rows) == len(frontier) and set(rows) == frontier
        sizes.append(len(rows))
        seen.update(frontier)
        frontier = {tuple(row[i] for i in move) for row in frontier for move in moves} - seen
    assert tuple(sizes) == plan.layer_sizes()


@pytest.mark.parametrize("copies", [1, 2])
def test_nearest_marker_bound_and_full_word(tmp_path, copies):
    from multigpubfs.marker_path import marker_path

    start = list(range(512))
    shift = start[1:] + start[:1]
    swap = [1, 0, *start[2:]]
    start = list(range(512 // copies)) * copies
    graph = GraphDefinition.permutation([shift, swap], start)
    with open_session(gpus=2, output_root=tmp_path) as session:
        result = session.solve(graph, targets=iter([start[29:] + start[:29], start[23:] + start[:23]]),
                               preset="maxmemory", direction="forward")
        assert result.report["backend"] == "analytic_marker_path"
        assert result.status == "COMPLETE" and result.report["d_min"] == 23
        assert result.report["marker_end_position"] == (result.report["marker_start_position"] - 23) % 512
        assert list(result.iter_paths()) == [
            {"target_index": 1, "length": 23, "generator_ids": [0] * 23}]
    # No one occurrence certifies both swaps. A failed lift identifies
    # a second position whose joint lower bound is attained.
    graph = GraphDefinition.permutation([[1, 0, 2, 3], [0, 1, 3, 2]], [0, 1, 2, 3])
    proof = marker_path(graph, [(1, 0, 3, 2)], None)
    assert proof.labels == (0, 1) and proof.extra_positions == (2,)


def test_marker_window_many_labels_shared_suffixes(tmp_path):
    start = list(range(128))
    shift = start[1:] + [0]
    swap = [1, 0, *start[2:]]
    graph = GraphDefinition.permutation([shift] * 8 + [swap, swap, start], start)
    goal = start[9:] + start[:9]
    goal[0], goal[1] = goal[1], goal[0]
    with open_session(gpus=2, output_root=tmp_path) as session:
        result = session.solve(graph, targets=[goal], goal_mode="window", direction="forward",
                               extra_steps=1, max_paths=5, preset="maxmemory")
        assert result.report["backend"] == "analytic_marker_window"
        assert result.report["exact_window_word_count"] == 8**9 * 2 * (1 + 11)
        assert result.status == "INCOMPLETE" and result.report["d_min"] == 10
        assert result.report["completed_through_length"] is None
        words = {tuple(row["generator_ids"]) for row in result.iter_paths()}
        assert len(words) == 5
        assert all(len(w) == 10 and max(w[:-1]) < 8 and w[-1] in (8, 9) for w in words)


def test_marker_distance_survives_suffix_table_limit():
    from time import perf_counter
    from multigpubfs.path_search import _select_analytic_path

    start = list(range(128))
    graph = GraphDefinition.permutation([start[1:] + [0], [1, 0] + start[2:]], start)
    targets = [tuple(start[13:] + start[:13])]
    _, analytic, proof = _select_analytic_path(
        graph, "window", None, perf_counter(), tune="auto", native_requested=False,
        target_count=1, targets=targets, extra_steps=116)
    assert not analytic
    assert proof.window_distance(graph, targets)["d_min"] == 13


@pytest.mark.parametrize("direction", ["forward", "bidirectional"])
def test_marker_window_public_labelled_output(tmp_path, direction):
    from itertools import product

    start = list(range(12))
    shift = start[1:] + start[:1]
    swap = [1, 0, *start[2:]]
    moves = [shift, swap, swap, start]
    graph = GraphDefinition.permutation(moves, start)
    target = start[3:] + start[:3]
    target[0], target[1] = target[1], target[0]
    goals = [target, start[5:] + start[:5]]
    expected = []
    for length in range(6):
        for labels in product(range(4), repeat=length):
            state = start
            for label in labels:
                state = [state[i] for i in moves[label]]
            if state in goals:
                expected.append((goals.index(state), labels))
    with open_session(gpus=2, output_root=tmp_path) as session:
        def run(limit):
            return session.solve(graph, targets=iter(goals), direction=direction, goal_mode="window",
                                 extra_steps=1, max_paths=limit, preset="maxmemory")
        full = run(None)
        assert full.report["backend"] == "analytic_marker_window"
        assert full.report["d_min"] == 4 and full.report["completed_through_length"] == 5
        assert sorted((p["target_index"], tuple(p["generator_ids"])) for p in full.iter_paths()) == sorted(expected)
        partial = run(3)
        assert partial.status == "INCOMPLETE" and partial.report["completed_through_length"] == 4
        assert len(list(partial.iter_paths())) == 3


def test_joint_marker_repeated_symbols_ties_and_bad_lift():
    from multigpubfs.marker_path import marker_path

    moves = [[1, 0, 2, 3, 4, 5], [0, 1, 3, 2, 4, 5], [0, 1, 2, 3, 5, 4]]
    graph = GraphDefinition.permutation(moves, [0, 1] * 3)
    targets = [(1, 0, 0, 1, 1, 0), (1, 0, 1, 0, 0, 1)]
    proof = marker_path(graph, targets, None)
    assert proof.index == 0 and proof.labels == (0, 2)
    evidence = proof.window_distance(graph, targets)
    assert evidence["d_min"] == 2 and len(evidence["marker_start_positions"]) == 3
    assert "completed_through_length" not in evidence
    # The symbol counts match but the first pair cannot become two zeros.
    assert marker_path(graph, [(0, 0, 1, 1, 0, 1)], None) is None
    assert marker_path(graph, targets, 0) is None


@pytest.mark.parametrize(
    ("tune", "world", "overrides", "worker_statuses", "requested"),
    [
        ("auto", 2, {}, ("ACTIVE", "DORMANT"), "auto"),
        ("auto", 2, {}, ("INELIGIBLE", "WORKER_POLICY_UNAVAILABLE"), "auto"),
        ("auto", 2, {"CSR_SENDER_FILTER": "0"}, (), None),
        ("auto", 2, {"CSR_PACKET_BATCH": "0"}, (), "0"),
        ("auto", 2, {"PACKET_ROUTE_LOOKAHEAD": "1"}, (), None),
        ("auto", 2, {"CSR_GATHER": "degree"}, (), None),
        ("auto", 2, {"PACKET_RX_SLOTS": "1"}, (), None),
        ("auto", 3, {}, ("ACTIVE", "DORMANT", "INELIGIBLE"), "auto"),
        ("off", 2, {}, (), None),
    ],
)
def test_csr_adaptive_packet_public_dispatch(tmp_path, monkeypatch, tune, world, overrides,
                                             worker_statuses, requested):
    from multigpubfs.csr import CsrDataset, CsrTraversalResult

    base_env = {"MGBFS_SEGMENT_CSR_SENDER_FILTER": "device"}
    base_env.update({f"MGBFS_SEGMENT_{name}": value for name, value in overrides.items()})
    original_env = base_env.copy()
    packet_env = "MGBFS_SEGMENT_CSR_PACKET_BATCH"
    devices = tuple(range(world))
    dataset = CsrDataset.from_csr([0, 1, 2, 2], [1, 2], tmp_path / "csr", shards=world)
    monkeypatch.setattr(api.BfsSession, "_native_runtime", lambda self: ("mgbfs", base_env))
    monkeypatch.setattr(api, "_native_key_info", lambda *args: {"segmented_explicit_csr_v1": True})

    def launch(*, executable_env, commands, **kwargs):
        assert executable_env.get(packet_env) == requested
        assert set(executable_env) - set(original_env) <= {packet_env}
        assert json.loads(Path(commands[0][1]).read_text())["archive_layers"] is True
        return {}

    def collect(dataset, root, output, rank_paths, archive_layers, *, devices):
        ranks = []
        for status in worker_statuses:
            eligible = status in ("ACTIVE", "DORMANT")
            transport = {
                "tx_exchange_slots": 3,
                "rx_exchange_slots": 3,
                "csr_adjacency": {"placement": "device" if eligible else "host_file"},
                "csr_sender_filter": {"strategy": "device_layer"},
            }
            if status != "WORKER_POLICY_UNAVAILABLE":
                transport["csr_packet_batch"] = {
                    "mode": "auto", "auto_eligible": eligible,
                    "committed_batched_layers": 2 if status == "ACTIVE" else 0,
                }
            ranks.append({"segment_memory": {"packet_transport": transport}})
        return CsrTraversalResult(output, {"rank_reports": ranks or [{} for _ in devices]})

    monkeypatch.setattr(api, "launch_csr_workers", launch)
    monkeypatch.setattr(api, "collect_csr_result", collect)
    with open_session(devices=devices, tune=tune) as session:
        result = session.traverse_csr(dataset, root=0, output=tmp_path / "out", save_all_states=True)

    saved_report = json.loads((result.output / "report.json").read_text())
    selection = saved_report.get("csr_packet_batching_selection")
    assert base_env == original_env
    if worker_statuses:
        assert selection["requested_mode"] == "auto"
        assert tuple(rank["status"] for rank in selection["ranks"]) == worker_statuses
    else:
        assert selection is None


@pytest.mark.parametrize("capable, enabled", [(True, True), (False, True), (True, False)])
def test_csr_session_reuses_only_supported_workers_and_releases_for_new_mode(tmp_path, monkeypatch, capable, enabled):
    from multigpubfs.csr import CsrDataset, CsrTraversalResult

    dataset = CsrDataset.from_csr([0, 1, 2, 2], [1, 2], tmp_path / "csr", shards=2)
    env = {} if enabled else {"MGBFS_CSR_RESIDENT": "0"}
    monkeypatch.setattr(api.BfsSession, "_native_runtime", lambda self: ("mgbfs", env))
    monkeypatch.setattr(api, "_native_key_info", lambda *args: {
        "segmented_explicit_csr_v1": True, "segmented_explicit_csr_resident_v1": capable,
    })
    releases, launches = [], []
    monkeypatch.setattr(api.generic_session.Pool, "release_memory", lambda self: releases.append(True))

    def launch(**options):
        launches.append(options["resident"])
        return {"csr_resident_workers": options["resident"]}

    monkeypatch.setattr(api, "launch_csr_workers", launch)
    monkeypatch.setattr(api, "collect_csr_result", lambda dataset, root, output, *args, **kwargs:
                        CsrTraversalResult(output, {"rank_reports": [{}, {}]}))
    with open_session(devices=(0, 1), tune="off") as session:
        first = session.traverse_csr(dataset, root=0, output=tmp_path / "first")
        second = session.traverse_csr(dataset, root=1, output=tmp_path / "second")
        assert launches == [capable and enabled] * 2
        assert len(releases) == (1 if capable and enabled else 2)
        first_job = json.loads((first.output / "launch.json").read_text())
        second_job = json.loads((second.output / "launch.json").read_text())
        assert first_job["root"] != second_job["root"]
        assert first_job["packet_job_token"] != second_job["packet_job_token"]
        session._release_csr_memory()
        session._release_csr_memory()
        assert len(releases) == 2


@pytest.mark.parametrize("all_ranks_cold", [True, False])
def test_balanced_interval_arms_pin_only_uniform_worker_group(tmp_path, monkeypatch, all_ranks_cold):
    from contextlib import nullcontext

    from multigpubfs import _topspin, distributed_launch, execution_selection, gpu_memory, memory_admission
    from multigpubfs import profile_selection
    from multigpubfs.memory_admission import (
        DENSE_MIXED_INTERVAL_ARM, DENSE_MIXED_INTERVAL_CONTROL, MIXED_INTERVAL_ENV,
        TraversalArm, TraversalMemory,
    )

    graph = GraphDefinition.permutation([[1, 0, 2], [1, 2, 0]], [0, 1, 2])
    layers = graph.exact_layers(6)
    generic = TraversalMemory("segmented24", "batch", "DEFAULT_HASH", {})
    dense = TraversalMemory("permutation_bitmap", "atomic", "DENSE_CANDIDATE", {})
    capabilities = {"segmented_packet_transport_v1": True, "segmented_exact_exchange_v1": True}
    group = ("pinned",)
    pair = (DENSE_MIXED_INTERVAL_CONTROL, DENSE_MIXED_INTERVAL_ARM)
    prepared = {"current": TraversalArm(generic, "balanced")}
    for key in pair:
        prepared[key] = TraversalArm(dense, "balanced", 6)
    phases = []
    launches = []

    def inventory(warm_flags):
        return [dict(device=device, free_bytes=8 << 30, physical_free_bytes=8 << 30,
                     cold_additional_reserve_bytes=256 << 20,
                     additional_reserve_bytes=(64 if warm else 256) << 20, nccl_warmed=warm)
                for device, warm in enumerate(warm_flags)]

    def pin(_native, devices, settings, rows, *, warmed):
        assert devices == (0, 1) and settings[api._PACKET_ADDR] == "127.0.0.1:8000"
        return group if all(row["nccl_warmed"] is warmed for row in rows) else None

    def refresh(pinned, settings, _end, *, release_storage):
        assert pinned == group
        phases.append(release_storage)
        assert settings.get(MIXED_INTERVAL_ENV) == ("1" if release_storage else None)
        return inventory([release_storage] * 2)

    def launch(actual, output, *, _native_env, **options):
        if options.get("_prepare_execution_env"):
            if options["memory_backend"] == "permutation_bitmap":
                _native_env = dict(_native_env, **{api._PACKET_ADDR: "127.0.0.1:8000"})
                if options.pop("interval_fixture", False):
                    _native_env[MIXED_INTERVAL_ENV] = "1"
            return _native_env
        if "_profile_layers" in options:
            launches.append((options.get("_profile_isolated"), options.get("_resident_owner_pilot"),
                             json.loads(_native_env["_MGBFS_PROFILE_INVENTORY"])))
        output.mkdir()
        (output / "states.json").write_text(json.dumps({"current": sorted(layers[-1])}))
        return {"status": "COMPLETE", "layer_sizes": list(map(len, layers)), "graph_digest": actual.digest()}

    def choose(_graph, candidates, _preset, end, probe, **_kwargs):
        assert set(candidates) == {"current", *pair}
        for index, key in enumerate(("current", *pair)):
            probe(key, tmp_path / f"pilot-{index}", 6, end)
        return "current", {"status": "INCONCLUSIVE", "selected": "current", "attempts": []}

    from dataclasses import replace

    prepared[pair[1]] = replace(prepared[pair[1]], memory=replace(dense, launch_options={"interval_fixture": True}))
    monkeypatch.setattr(api, "native_runtime", lambda *_a, **_k: ("native", {}))
    monkeypatch.setattr(api, "run_graph", launch)
    monkeypatch.setattr(api.BfsSession, "_live_inventory", lambda *_: inventory([False, not all_ranks_cold]))
    monkeypatch.setattr(api.BfsSession, "_memory_policy", lambda *_a, **_k: (generic, capabilities))
    monkeypatch.setattr(memory_admission, "automatic_dense", lambda *_a, **_k: (dense, (6, False)))
    monkeypatch.setattr(profile_selection, "registry_source", lambda *_: None)
    monkeypatch.setattr(distributed_launch, "preflight_execution_candidates",
                        lambda _graph, _native, plan, *_a, **_k: (dict.fromkeys(plan, True), {}))
    monkeypatch.setattr(memory_admission, "compile_traversal_arms", lambda *_a, **_k: dict(prepared))
    monkeypatch.setattr(memory_admission, "ranked_dense_owner_arms", lambda *_a, **_k: ({}, None))
    monkeypatch.setattr(execution_selection, "choose_execution", choose)
    monkeypatch.setattr(_topspin, "dihedral_request", lambda *_: None)
    monkeypatch.setattr(_topspin, "rotation_execution_candidates", lambda *_: {})
    monkeypatch.setattr(gpu_memory, "sample_local_peak", lambda *_: nullcontext({}))
    monkeypatch.setattr(api.generic_session, "owner_pilot_selection", pin)
    monkeypatch.setattr(api.generic_session, "read_owner_pilot_inventory", refresh)

    with open_session(devices=(0, 1), output_root=tmp_path) as session:
        assert session.bfs(graph).bfs_completed

    assert launches[0][:2] == (True, None)
    assert phases == ([False, True] if all_ranks_cold else [])
    if all_ranks_cold:
        for launch_record, warm in zip(launches[1:], (False, True), strict=True):
            isolated, pilot, rows = launch_record
            assert not isolated and pilot.selection == group and pilot.communicator_warm is warm
            assert [row["nccl_warmed"] for row in rows] == [warm, warm]
    else:
        assert all(isolated and pilot is None for isolated, pilot, _rows in launches)


@pytest.mark.parametrize("warm", [True, False])
def test_balanced_archive_generator_pair_reuses_only_warm_ranks(tmp_path, monkeypatch, warm):
    from contextlib import nullcontext

    from multigpubfs import _topspin, distributed_launch, execution_selection, gpu_memory, profile_selection
    from multigpubfs.memory_admission import TraversalMemory

    graph = GraphDefinition.permutation([[1, 0, 2], [1, 2, 0], [1, 0, 2]], [0, 1, 2])
    layers = graph.exact_layers(6)
    sizes = list(map(len, layers))
    memory = TraversalMemory("segmented24", "atomic", "DEFAULT_HASH", {})
    capabilities = dict.fromkeys(("segmented_exact_exchange_v1", "segmented_generator_reduction_v1",
                                  "graph_save_all_states_v1", "graph_profile_state_archive_v1"), True)
    pair = ("current", "hash_generator_reduced")
    group = ("pinned",)
    launches, refreshes = [], []

    def inventory(*_args):
        return [dict(device=device, free_bytes=8 << 30, physical_free_bytes=8 << 30, nccl_warmed=warm,
                     additional_reserve_bytes=0, cold_additional_reserve_bytes=0) for device in (0, 1)]

    def pin(_native, devices, settings, rows, *, warmed):
        assert warm and warmed and devices == (0, 1) and rows == inventory()
        assert settings["MGBFS_SEGMENT_EXACT_EXCHANGE"] == "1"
        return group

    def refresh(selection, settings, _end, *, release_storage):
        assert selection == group
        assert settings.get("MGBFS_SEGMENT_REDUCE_GENERATORS") == ("1" if release_storage else None)
        refreshes.append(release_storage)
        return inventory()

    def launch(actual, output, *, _native_env, **options):
        if options.get("_prepare_execution_env"):
            return _native_env
        assert options["save_all_states"] is True
        if "_profile_layers" not in options:
            assert 0 < options["max_seconds"] <= 27 - 9
            assert options["_work_deadline"] == request_end[0]
        if "_profile_layers" in options:
            launches.append((_native_env.get("MGBFS_SEGMENT_REDUCE_GENERATORS"),
                             options["_profile_isolated"], options.get("_resident_owner_pilot")))
        output.mkdir()
        (output / "states.json").write_text(json.dumps({"current": sorted(layers[-1])}))
        return {"status": "COMPLETE", "layer_sizes": sizes, "graph_digest": actual.digest(),
                "archive_layer_committed_seconds": list(map(float, range(len(layers))))}

    request_end = []
    def choose(_graph, candidates, _preset, end, probe, **options):
        request_end.append(end)
        assert options["save_all_states"] is True and all(key in candidates for key in pair)
        for index, key in enumerate(pair):
            result = probe(key, tmp_path / f"pilot-{index}", 6, end)
            assert result["layer_committed_seconds"] == result["archive_layer_committed_seconds"]
        clock = api.time.monotonic
        monkeypatch.setattr(api.time, "monotonic", lambda: clock() + 9)
        return "current", {"status": "INCONCLUSIVE", "selected": "current", "attempts": []}

    monkeypatch.setattr(api, "native_runtime", lambda *_a, **_k: ("native", {}))
    monkeypatch.setattr(api, "run_graph", launch)
    monkeypatch.setattr(api.BfsSession, "_live_inventory", inventory)
    monkeypatch.setattr(api.BfsSession, "_memory_policy", lambda *_a, **_k: (memory, capabilities))
    monkeypatch.setattr("multigpubfs.memory_admission.automatic_dense", lambda *_a, **_k: (None, None))
    monkeypatch.setattr(profile_selection, "registry_source", lambda *_: None)
    monkeypatch.setattr(distributed_launch, "preflight_execution_candidates",
                        lambda _graph, _native, plan, *_a, **_k: (dict.fromkeys(plan, True), {}))
    monkeypatch.setattr(execution_selection, "choose_execution", choose)
    monkeypatch.setattr(_topspin, "dihedral_request", lambda *_: None)
    monkeypatch.setattr(_topspin, "rotation_execution_candidates", lambda *_: {})
    monkeypatch.setattr(gpu_memory, "sample_local_peak", lambda *_: nullcontext({}))
    monkeypatch.setattr(api.generic_session, "owner_pilot_selection", pin)
    monkeypatch.setattr(api.generic_session, "read_owner_pilot_inventory", refresh)

    with open_session(devices=(0, 1), output_root=tmp_path) as session:
        assert session.bfs(graph, save_all_states=True, max_seconds=27).bfs_completed

    assert [requested for requested, _, _ in launches] == [None, "1"]
    assert refreshes == ([False, True] if warm else [])
    for _, isolated, resident in launches:
        assert isolated is not warm
        if warm:
            assert resident.selection == group and resident.communicator_warm is True
            assert resident.save_all_states is True
        else:
            assert resident is None


def test_session_reuses_pool_and_records_graph_override(tmp_path, monkeypatch):
    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    definition = tmp_path / "definition.json"
    definition.write_text(graph.to_json(), encoding="utf-8")
    calls = []
    monkeypatch.setattr(api, "native_runtime", lambda override, **_options: ("fake-mgbfs", {}))
    monkeypatch.setattr(api, "_require_memory_backend", lambda *args: {"segmented_warp_hash_safe_v1": True})

    def launch(actual, output, **kwargs):
        calls.append((api.generic_session._active, actual.start, kwargs))
        output.mkdir()
        (output / "states.json").write_text(json.dumps({"current": [[0, 1]], "previous_small": [[1, 0]]}))
        return {"status": "COMPLETE", "layer_sizes": [1, 1], "graph_digest": actual.digest()}

    monkeypatch.setattr(api, "run_graph", launch)
    with open_session(devices=[2, 4], output_root=tmp_path, tune="off") as session:
        first = session.traverse(definition, start=[1, 0])
        second = session.bfs(graph, preset="maxmemory", save_all_states=True)
        with pytest.raises(RuntimeError, match="BFS_SESSION_ALREADY_OPEN"):
            with open_session(devices=[2]):
                pass

    assert calls[0][0] is calls[1][0] and calls[0][0] is not None
    assert api.generic_session._active is None
    assert calls[0][1] == [1, 0] and calls[0][2]["devices"] == (2, 4)
    assert calls[0][2]["segment_strategy"] == "warp"
    assert "save_all_states" not in calls[0][2]
    assert calls[1][2]["save_all_states"] is True
    assert first.bfs_completed and first.last_layer() == [[0, 1]] and first.num_vertices() == 2
    assert first.output != second.output
    assert json.loads((first.output / "graph.json").read_text())["start"] == [1, 0]
    assert second.report["session_policy"]["capacity_slowdown_status"] == "UNVERIFIED"
    assert json.loads((first.output / "report.json").read_text()) == first.report


@pytest.mark.parametrize("dense_start", [
    "admitted", "drained_refusal", "unsafe_refusal", "winner_refusal",
    "third_arm", "third_arm_unlimited", "third_arm_expired",
    "abi_incompatible", "unknown_admission", "admission_timeout",
])
def test_unavailable_orbit_abi_keeps_ranked_dense_live(tmp_path, monkeypatch, dense_start):
    from multigpubfs import _topspin, distributed_launch, execution_selection, memory_admission, profile_selection
    from multigpubfs.memory_admission import TraversalMemory
    from multigpubfs.process_control import NativeGraphAdmissionError, ProfileBudgetExpired

    # A 3-cycle keeps this fixture on the GPU selector after analytic swap detection.
    graph = GraphDefinition.permutation([[1, 0, 2], [1, 2, 0]], [0, 1, 2])
    generic = TraversalMemory("segmented24", "batch", "DEFAULT_HASH", {})
    ranked = TraversalMemory("permutation_bitmap", "atomic", "DENSE_CANDIDATE", {"bitmap_frontier": "dense"})
    inventory = [{"device": 0, "free_bytes": 8 << 30, "physical_free_bytes": 8 << 30,
                  "cold_additional_reserve_bytes": 0, "additional_reserve_bytes": 0}]
    planned = []
    launched = []
    attempted_outputs = []
    attempted_geometry = []
    attempted_seconds = []
    third_arm = dense_start.startswith("third_arm")
    max_seconds = {"third_arm": 9, "third_arm_unlimited": 0, "third_arm_expired": 9}.get(dense_start)
    clock = [100.0]
    if third_arm:
        monkeypatch.setattr(api.time, "perf_counter", lambda: clock[0])

    def graph_plan(_native, env, *_args, **_options):
        planned.append(env["backend"])
        if env["backend"] == "segmented24":
            if dense_start == "abi_incompatible":
                raise NativeGraphAdmissionError("missing batch ABI", "SEGMENT_STRATEGY_BATCH_NATIVE_ABI_MISSING")
            if dense_start == "unknown_admission":
                raise NativeGraphAdmissionError("native query produced no structured code")
            if dense_start == "admission_timeout":
                raise ProfileBudgetExpired("native plan deadline")
            raise NativeGraphAdmissionError("insufficient VRAM", "GENERIC_DISTRIBUTED_NO_CAPACITY")
        return {"plan": {"shards": 1}}

    def admit_orbit(*_args, **_options):
        raise _topspin.FrontierUnavailable("DIHEDRAL_FRONTIER_NATIVE_ABI_UNAVAILABLE")

    def launch(actual, output, *, memory_backend, **options):
        if options.get("_prepare_execution_env"):
            return {"backend": memory_backend}
        launched.append(memory_backend)
        attempted_outputs.append(output)
        attempted_geometry.append((options.get("_batch"), options["memory_preset"]))
        attempted_seconds.append(options.get("max_seconds"))
        if dense_start == "winner_refusal" and memory_backend == "segmented24":
            raise NativeGraphAdmissionError("default hash still does not fit", "GENERIC_DISTRIBUTED_NO_CAPACITY")
        output.mkdir()
        winner_refused = ((dense_start == "winner_refusal" and options.get("_batch") == 8)
                          or (third_arm and options.get("_batch") is None))
        if memory_backend == "permutation_bitmap" and (dense_start in {"drained_refusal", "unsafe_refusal"} or winner_refused):
            logs = output / "failure-evidence"
            logs.mkdir()
            (logs / "summary.json").write_text('{"phase":"allocation"}')
            error = NativeGraphAdmissionError("dense allocation refused", "DENSE_BITMAP_NO_VRAM")
            if dense_start == "drained_refusal" or winner_refused:
                error.drained_rank_output = output
            if third_arm:
                clock[0] += 9 if dense_start == "third_arm_expired" else 3
            raise error
        layers = actual.exact_layers(6)
        (output / "states.json").write_text(json.dumps({"current": sorted(layers[-1]), "previous_small": sorted(layers[-2])}))
        return {"status": "COMPLETE", "layer_sizes": list(map(len, layers)), "graph_digest": actual.digest()}

    monkeypatch.setattr(api, "native_runtime", lambda *_a, **_k: ("native", {}))
    monkeypatch.setattr(api, "run_graph", launch)
    monkeypatch.setattr(api.BfsSession, "_live_inventory", lambda *_: inventory)
    monkeypatch.setattr(api.BfsSession, "_memory_policy", lambda *_a, **_k: (generic, {}))
    monkeypatch.setattr("multigpubfs.memory_admission.automatic_dense", lambda *_a, **_k: (ranked, (1 << 30, False)))
    monkeypatch.setattr(profile_selection, "registry_source", lambda *_: None)
    monkeypatch.setattr(distributed_launch, "_execution_graph_plan", graph_plan)
    monkeypatch.setattr(_topspin, "dihedral_request", lambda *_: {"n": 2})
    monkeypatch.setattr(_topspin, "admit_frontier", admit_orbit)
    if dense_start == "winner_refusal" or third_arm:
        from dataclasses import replace

        compile_arms = memory_admission.compile_traversal_arms

        def add_challenger(*args, **kwargs):
            arms = compile_arms(*args, **kwargs)
            fallback = arms["ranked_dense"]
            memory = replace(fallback.memory, launch_options=dict(fallback.memory.launch_options, _batch=8))
            arms["ranked_dense_grouped"] = replace(fallback, memory=memory, preset="maxmemory")
            return arms

        def choose_winner(_graph, candidates, *_args, fallback, admitted_fallback, excluded, **_options):
            assert fallback == "ranked_dense" and admitted_fallback
            assert "ranked_dense_grouped" in candidates
            selected = "ranked_dense" if third_arm else "ranked_dense_grouped"
            return selected, {
                "status": "MEASURED", "selected": selected, "speed_status": "MEASURED",
                "excluded": excluded,
            }

        monkeypatch.setattr(memory_admission, "compile_traversal_arms", add_challenger)
        monkeypatch.setattr(execution_selection, "choose_execution", choose_winner)

    with open_session(devices=(0,), output_root=tmp_path, tune="auto") as session:
        if dense_start in {"unknown_admission", "admission_timeout"}:
            from multigpubfs.production_selection import NativeSelectionError

            with pytest.raises(NativeSelectionError) as error:
                session.bfs(graph, max_seconds=max_seconds)
            assert error.value.selection["excluded"]["current"]["status"] == "ADMISSION_UNVERIFIED"
            assert not launched
            return
        if dense_start in {"unsafe_refusal", "drained_refusal", "winner_refusal"} or third_arm:
            with pytest.raises(NativeGraphAdmissionError, match="dense allocation refused"):
                session.bfs(graph, max_seconds=max_seconds)
            assert launched == ["permutation_bitmap"]
            assert (attempted_outputs[0] / "failure-evidence" / "summary.json").exists()
            return
        result = session.bfs(graph, max_seconds=max_seconds)
    assert result.bfs_completed
    expected_plans = ["permutation_bitmap", "segmented24", "segmented24"]
    assert planned == expected_plans
    selection = result.report["execution_selection"]
    assert selection["selected"] == "ranked_dense"
    assert selection["status"] == "ADMISSION_ONLY_UNVERIFIED" and selection["speed_status"] == "UNVERIFIED"
    if dense_start == "abi_incompatible":
        assert launched == ["permutation_bitmap"]
        assert selection["excluded"]["current"]["status"] == "NATIVE_PLAN_INCOMPATIBLE"
        assert selection["excluded"]["current"]["native_code"] == "SEGMENT_STRATEGY_BATCH_NATIVE_ABI_MISSING"
    assert selection["excluded"]["dihedral_dense"]["reason"] == "DIHEDRAL_FRONTIER_NATIVE_ABI_UNAVAILABLE"


def test_maxmemory_considers_mapped_hash_without_other_alternatives(tmp_path, monkeypatch):
    from multigpubfs import _topspin, distributed_launch, host_memory, profile_selection
    from multigpubfs.memory_admission import TraversalMemory

    graph = GraphDefinition.permutation([[1, 0, 2], [1, 2, 0]], [0, 1, 2])
    memory = TraversalMemory("segmented24", "batch", "BOUNDED_HASH", {})
    capabilities = {"segmented_strategies_v1": {"batch": True}, "segmented_hash_series_v1": True}
    inventory = [{"device": 0, "free_bytes": 8 << 30, "physical_free_bytes": 8 << 30}]
    launched = []
    # Here only the native path is mocked. The graph has all 3! permutations,
    # so use a known exact coordinator receipt to check ordinary local lowering.
    from multigpubfs import traversal_coordinates
    def coordinates(actual, *, orbit_bounds, **options):
        orbit_bounds.update(graph_digest=actual.digest(), certified_reachable_states=6)
        return actual,None
    monkeypatch.setattr(traversal_coordinates,"compile_traversal_coordinates",coordinates)
    before=graph.to_dict()
    bound=graph.digest()+":6"

    def run_graph(actual, output, *, _native_env, **options):
        assert _native_env["MGBFS_CERTIFIED_ORBIT_BOUND"]==bound
        assert actual.to_dict()==before
        if options.get("_prepare_execution_env"):
            return _native_env
        launched.append(_native_env["MGBFS_SEGMENT_HASH_HOST_BYTES"])
        assert _native_env["MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES"] == "0"
        output.mkdir()
        layers = actual.exact_layers(6)
        (output / "states.json").write_text(json.dumps({"current": sorted(layers[-1])}))
        return {"status": "COMPLETE", "layer_sizes": list(map(len, layers)), "graph_digest": actual.digest()}

    def admit(_graph, _native, prepare, _inventory, _deadline):
        assert set(prepare) == {"current", "capacity_default", "hash_index_mapped", "hash_index_hybrid"}
        assert prepare["current"]()["MGBFS_SEGMENT_HASH_HOST_BYTES"] == "0"
        assert prepare["capacity_default"]()["MGBFS_SEGMENT_HASH_HOST_BYTES"] == "0"
        assert prepare["hash_index_mapped"]()["MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES"] == "0"
        hybrid = prepare["hash_index_hybrid"]()
        assert "MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES" not in hybrid
        assert hybrid["MGBFS_SEGMENT_HASH_HOST_BYTES"] == str(512 << 20)
        return {"current": False, "capacity_default": False, "hash_index_mapped": True, "hash_index_hybrid": False}, {}

    monkeypatch.setattr(api, "native_runtime", lambda *_a, **_k: ("native", {"MGBFS_SEGMENT_STRATEGY": "batch"}))
    monkeypatch.setattr(api.BfsSession, "_live_inventory", lambda *_: inventory)
    monkeypatch.setattr(api.BfsSession, "_memory_policy", lambda *_a, **_k: (memory, capabilities))
    monkeypatch.setattr("multigpubfs.memory_admission.automatic_dense", lambda *_a, **_k: (None, None))
    monkeypatch.setattr(api, "run_graph", run_graph)
    monkeypatch.setattr(_topspin, "dihedral_request", lambda *_: None)
    monkeypatch.setattr(_topspin, "rotation_execution_candidates", lambda *_: {})
    monkeypatch.setattr(distributed_launch, "preflight_execution_candidates", admit)
    monkeypatch.setattr(host_memory, "inventory", lambda: {"available_bytes": 8 << 30})
    monkeypatch.setattr(profile_selection, "registry_source", lambda *_: None)

    with open_session(devices=(0,), output_root=tmp_path, tune="auto") as session:
        result = session.bfs(graph, preset="maxmemory")

    assert launched == [str(512 << 20)]
    assert graph.to_dict()==before
    assert result.bfs_completed
    selection = result.report["execution_selection"]
    assert selection["selected"] == "hash_index_mapped"
    assert selection["speed_status"] == "UNVERIFIED"


def test_hash_alternate_cache_replays_live_capacity_but_refuses_queue_change(tmp_path, monkeypatch):
    # Exercise the mocked native catalog even on a radix-certifiable fixture.
    monkeypatch.setattr("multigpubfs.radix_layers.compile_radix_layers", lambda *_: None)
    from contextlib import nullcontext
    from subprocess import CompletedProcess

    from multigpubfs import _topspin, distributed_launch, execution_selection, gpu_memory, profile_selection
    from multigpubfs.memory_admission import TraversalMemory

    modulus = 1 << 13
    graph = GraphDefinition.matrix(2, 1, [([2, 0, 0, 1], modulus), ([2, 1, 0, 1], modulus)], [0, 1])
    sizes = [1, *(1 << index for index in range(13))]
    memory = TraversalMemory("segmented24", "batch", "DEFAULT_HASH", {})
    features = {"segmented_strategies_v1": {"batch": True, "warp": True},
                "segmented_warp_hash_safe_v1": True, "segmented_hash_series_v1": True}
    inventory = [dict(device=device, free_bytes=8 << 30, physical_free_bytes=8 << 30,
                      additional_reserve_bytes=0, cold_additional_reserve_bytes=0) for device in range(2)]
    pilots, launches, readmissions = [], [], []

    def native_plan():
        # A resident communicator changes auto headroom and the resulting
        # legacy capacity/cuts, without changing the Warp recipe or queues.
        phase = min(len(launches), 3)
        ranks = [dict(world=2, shards=1, batch=128, queue_capacity=8192 if phase == 3 else 4096,
                      capacity=(1 << 20) - phase * 101 - rank, state_bytes=8, elements=2,
                      history_algorithm="HASH", table_layout="SHARD_HASH_REGIONS_SHARED_OVERFLOW")
                 for rank in range(2)]
        return dict(plan=ranks[0], rank_plans=ranks, owner_cuts=[0, (1 << 31) + phase * 17, 1 << 32],
                    devices=[0, 1], world=2)

    def native_query(command, **_options):
        assert command[1] == "graph-plan" and command[4:] == ["1", "auto", "128"]
        plan = native_plan()
        readmissions.append(plan)
        return CompletedProcess(command, 0, json.dumps(plan), "")

    def admit(_graph, _native, prepare, _inventory, _deadline):
        assert prepare["hash_dedup_alternate"]()["MGBFS_SEGMENT_STRATEGY"] == "warp"
        return dict.fromkeys(prepare, True), {}

    def choose(_graph, candidates, *_args, **_options):
        assert "hash_dedup_alternate" in candidates
        pilots.append(tuple(candidates))
        ranks = native_plan()["rank_plans"]
        geometry = [{field: row[field] for field in
                     ("world", "shards", "batch", "queue_capacity", "capacity", "state_bytes")} for row in ranks]
        return "hash_dedup_alternate", dict(selected="hash_dedup_alternate", status="MEASURED",
            scope="FULL_BFS", matched_layer_sizes=sizes, selected_rank_geometry=geometry,
            selected_admitted_batches=[128, 128], attempts=[])

    def run_graph(actual, output, *, _native_env, **options):
        if options.get("_prepare_execution_env"):
            return dict(_native_env, MGBFS_SEGMENT_STRATEGY=options["segment_strategy"])
        assert options["segment_strategy"] == "warp" and options["shards"] == 1 and options["_batch"] == 128
        assert not options["autotune"]
        plan = native_plan()
        launches.append(plan)
        for row in inventory:
            row["free_bytes"] -= 32 << 20
            row["physical_free_bytes"] -= 32 << 20
        output.mkdir()
        (output / "states.json").write_text(json.dumps({"current": [[modulus // 2, 1]]}))
        return dict(plan, status="COMPLETE", reason="FRONTIER_EXHAUSTED", layer_sizes=sizes,
                    bfs_seconds=0.1, graph_digest=actual.digest(), backend="EXPERIMENTAL_SEGMENTED24",
                    segment_memory_by_rank=[dict(segment_strategy="warp", resident_codec="unpacked-soa",
                                                 admitted_batch=128) for _ in range(2)])

    monkeypatch.setattr(api, "native_runtime", lambda *_a, **_k: ("native", {}))
    monkeypatch.setattr(api, "run_graph", run_graph)
    monkeypatch.setattr(api.BfsSession, "_live_inventory", lambda *_a: inventory)
    monkeypatch.setattr(api.BfsSession, "_memory_policy", lambda *_a, **_k: (memory, features))
    monkeypatch.setattr("multigpubfs.memory_admission.automatic_dense", lambda *_a, **_k: (None, None))
    monkeypatch.setattr(_topspin, "dihedral_request", lambda *_a: None)
    monkeypatch.setattr(_topspin, "rotation_execution_candidates", lambda *_a: {})
    monkeypatch.setattr(distributed_launch, "preflight_execution_candidates", admit)
    monkeypatch.setattr(distributed_launch, "execution_geometry_arms", lambda *_a, **_k: {})
    monkeypatch.setattr(distributed_launch, "native_query", native_query)
    monkeypatch.setattr(execution_selection, "choose_execution", choose)
    monkeypatch.setattr(gpu_memory, "sample_local_peak", lambda *_a: nullcontext({}))
    monkeypatch.setattr(profile_selection, "registry_source", lambda *_a: None)

    with open_session(devices=(0, 1), output_root=tmp_path, tune="auto") as session:
        first = session.bfs(graph)
        second = session.bfs(graph)
        third = session.bfs(graph)
        fourth = session.bfs(graph)

    assert len(pilots) == 2 and len(launches) == 4 and len(readmissions) == 3
    original, replay, again, changed_queue = [result.report["execution_selection"]
                                            for result in (first, second, third, fourth)]
    assert original["cache_store"]["status"] == "STORED"
    assert replay["reused"] is True and replay["production_hash_recipe_confirmed"] is True
    assert replay["cache_decision"]["reason"] == "HASH_RECIPE_LIVE_GEOMETRY_READMITTED"
    assert replay["live_admission"]["status"] == "HASH_RECIPE_READMITTED"
    assert replay["live_admission"]["pilot_rank_geometry"] == original["selected_rank_geometry"]
    assert replay["selected_rank_geometry"][0]["capacity"] == (1 << 20) - 101
    assert replay["live_admission"]["pilot_owner_cuts"] == [0, 1 << 31, 1 << 32]
    assert replay["live_admission"]["owner_cuts"] == [0, (1 << 31) + 17, 1 << 32]
    assert replay["production_prefix_confirmed"] and replay["production_geometry_confirmed"]
    assert replay["production_performance_status"] == "UNVERIFIED_OWNER_CUTS"
    assert replay["live_admission"]["comparison_scope"] == "ORIGINAL_PILOT_ONLY"
    assert again["reused"] is True and again["production_hash_recipe_confirmed"] is True
    assert again["live_admission"]["pilot_rank_geometry"] == original["selected_rank_geometry"]
    assert again["live_admission"]["pilot_owner_cuts"] == [0, 1 << 31, 1 << 32]
    assert not changed_queue.get("reused")
    assert changed_queue["cache_decision"]["reason"] == "NATIVE_RECIPE_OR_GEOMETRY_CHANGED"
    assert changed_queue["production_prefix_confirmed"] and changed_queue["production_geometry_confirmed"]


@pytest.mark.parametrize("basis_times_out, archive_without_pilots, owner_cuts_drift", [
    (False, False, False), (True, False, False), (False, True, False), (False, False, True),
    (False, False, "cyclic-proof"),
    (False, False, "geometry-family"),
])
def test_auto_hash_geometry_compares_and_launches_hardware_challenger(
    tmp_path, monkeypatch, basis_times_out, archive_without_pilots, owner_cuts_drift,
):
    # Isolate the native geometry competition from analytical shortcuts.
    monkeypatch.setattr("multigpubfs.radix_layers.compile_radix_layers", lambda *_: None)
    from contextlib import nullcontext
    from subprocess import CompletedProcess

    from multigpubfs import _topspin, distributed_launch, gpu_memory, profile_selection
    from multigpubfs.memory_admission import TraversalMemory

    modulus = 1 << 13
    graph = GraphDefinition.matrix(2, 1, [([2, 0, 0, 1], modulus), ([2, 1, 0, 1], modulus)], [0, 1])
    sizes = [1, *(1 << index for index in range(13))]
    memory = TraversalMemory("segmented24", "batch", "DEFAULT_HASH", {})
    inventory = [dict(device=device, free_bytes=8 << 30, physical_free_bytes=8 << 30,
                      additional_reserve_bytes=0, cold_additional_reserve_bytes=0,
                      sm_count=3, threads_per_sm=512, l2_bytes=12288) for device in range(2)]
    planned, pilots, launched = [], [], []
    # Two labels per input. The simultaneous thread ceiling gives 768
    # parents and L2 holds 384 parents' worth of uncompressed children.
    alternatives = {(8, 1024), (1, 768), (4, 768), (1, 384), (2, 384)}
    winner = (4, 768)

    def native_query(command, **_options):
        assert command[1] == "graph-plan"
        shards = int(command[4])
        batch = int(command[6]) if len(command) > 6 else None
        planned.append((shards, batch))
        if basis_times_out and len(planned) == 1:
            raise RuntimeError("NATIVE_STARTUP_QUERY_TIMEOUT: standalone query child terminated by subprocess timeout")
        default_batch = 640 if owner_cuts_drift == "geometry-family" and launched else 1024
        plan = {"world": 2, "shards": shards, "batch": batch or default_batch,
                "queue_capacity": 4096, "capacity": 1 << 20, "state_bytes": 8, "elements": 2}
        admission = {"devices": [0, 1], "inventory": inventory, "plan": plan, "rank_plans": [plan, plan],
                     "owner_cuts": [0, 1 << 31, 1 << 32]}
        return CompletedProcess(command, 0, json.dumps(admission), "")

    def run_graph(actual, output, *, autotune, **options):
        assert not autotune
        if options.get("_prepare_execution_env"):
            return {"MGBFS_EXPERIMENTAL_SEGMENTED24": "1"}
        if archive_without_pilots:
            assert "_profile_layers" not in options
            assert options["save_all_states"] is True
        geometry = (options.get("shards", 1), options.get("_batch", 1024))
        (pilots if "_profile_layers" in options else launched).append(geometry)
        plan = {"world": 2, "shards": geometry[0], "batch": geometry[1],
                "queue_capacity": 4096, "capacity": 1 << 20, "state_bytes": 8, "elements": 2}
        output.mkdir()
        (output / "states.json").write_text(json.dumps({"current": [[modulus // 2, 1]]}))
        report = {"status": "COMPLETE", "reason": "FRONTIER_EXHAUSTED", "layer_sizes": sizes,
                  "bfs_seconds": 0.1 if geometry == winner else 1.0,
                  "rank_plans": [plan, plan], "graph_digest": actual.digest(), "world": 2,
                  "owner_cuts": [0, 1 << 31, 1 << 32]}
        if owner_cuts_drift == "geometry-family" and "_profile_layers" not in options:
            for row in inventory:
                row["free_bytes"] -= 128 << 20
                row["physical_free_bytes"] -= 128 << 20
        if owner_cuts_drift is True:
            cuts = [0, (1 << 31) if len(launched) <= 1 else (1 << 30), 1 << 32]
            report.update(
                world=2, owner_cuts=cuts,
                segment_memory_by_rank=[
                    dict(admitted_batch=geometry[1], admitted_owner_cuts=cuts.copy()) for _ in range(2)
                ],
            )
        if archive_without_pilots:
            report["state_archive"] = {"layer_sizes": sizes}
        return report

    monkeypatch.setattr(api, "native_runtime", lambda *_a, **_k: ("native", {}))
    monkeypatch.setattr(api, "run_graph", run_graph)
    monkeypatch.setattr(api.BfsSession, "_live_inventory", lambda *_: inventory)
    capabilities = {"graph_save_all_states_v1": True} if archive_without_pilots else {}
    monkeypatch.setattr(api.BfsSession, "_memory_policy", lambda *_a, **_k: (memory, capabilities))
    monkeypatch.setattr("multigpubfs.memory_admission.automatic_dense", lambda *_a, **_k: (None, None))
    monkeypatch.setattr(distributed_launch, "native_query", native_query)
    monkeypatch.setattr(_topspin, "dihedral_request", lambda *_: None)
    monkeypatch.setattr(_topspin, "rotation_execution_candidates", lambda *_: {})
    monkeypatch.setattr(profile_selection, "registry_source", lambda *_: None)
    monkeypatch.setattr(gpu_memory, "sample_local_peak", lambda *_: nullcontext({}))
    if owner_cuts_drift == "cyclic-proof":
        from multigpubfs import execution_selection

        original_confirm = execution_selection.confirms_execution

        def confirm(selection, report):
            confirmed = original_confirm(selection, report)
            selection["production_cyclic_phase_rank_confirmed"] = len(launched) != 2
            selection.pop("production_direct_rank_confirmed", None)
            return confirmed and selection["production_cyclic_phase_rank_confirmed"]

        monkeypatch.setattr(execution_selection, "confirms_execution", confirm)

    with open_session(devices=(0, 1), output_root=tmp_path, tune="auto") as session:
        result = session.bfs(graph, save_all_states=archive_without_pilots)
        if owner_cuts_drift == "geometry-family":
            pilot_count, query_count = len(pilots), len(planned)
            repeat = session.bfs(graph).report["execution_selection"]
            assert repeat["reused"] is True and len(pilots) == pilot_count
            assert repeat["selected"] == "hash_geometry_4_768"
            assert repeat["live_admission"]["geometry_source"] == "CACHED_EXACT_GEOMETRY"
            assert repeat["live_admission"]["status"] == "EXACT_SELECTED_PLAN_READMITTED"
            assert repeat["live_admission"]["admitted_shards"] == winner[0]
            assert repeat["live_admission"]["admitted_batch"] == winner[1]
            assert repeat["live_admission"]["admitted_owner"] == [0, 1 << 31, 1 << 32]
            assert repeat["production_geometry_confirmed"] is True
            assert winner in planned[query_count:]
            again = session.bfs(graph).report["execution_selection"]
            assert again["reused"] is True and len(pilots) == pilot_count
            assert again["live_admission"]["geometry_source"] == "CACHED_EXACT_GEOMETRY"
            assert launched == [winner, winner, winner]
            return
        if owner_cuts_drift == "cyclic-proof":
            pilot_count = len(pilots)
            drift = session.bfs(graph).report["execution_selection"]
            assert drift["reused"] and len(pilots) == pilot_count
            assert drift["production_cyclic_phase_rank_confirmed"] is False
            assert "production_direct_rank_confirmed" not in drift
            renewed = session.bfs(graph).report["execution_selection"]
            assert not renewed.get("reused") and len(pilots) > pilot_count
            assert renewed["production_cyclic_phase_rank_confirmed"] is True
            return
        if owner_cuts_drift:
            pilot_count = len(pilots)
            assert pilot_count > 0
            assert result.report["execution_selection"]["production_hash_owner_cuts_confirmed"]
            drift = session.bfs(graph).report["execution_selection"]
            assert drift["reused"] and len(pilots) == pilot_count
            assert drift["production_performance_status"] == "UNVERIFIED_OWNER_CUTS"
            renewed = session.bfs(graph).report["execution_selection"]
            assert not renewed.get("reused") and len(pilots) > pilot_count
            assert renewed["production_prefix_confirmed"] and renewed["production_hash_owner_cuts_confirmed"]
            assert renewed["selected"] == "hash_geometry_4_768"
            return
    selection = result.report["execution_selection"]
    if archive_without_pilots:
        assert planned and not pilots and launched == [(1, 1024)]
        assert result.bfs_completed and result.state_archive["layer_sizes"] == sizes
        assert selection["selected"] == "current"
        assert selection["pilot_skip_reason"] == "STATE_ARCHIVE_PILOT_UNAVAILABLE"
        assert selection["archive_performance_status"] == selection["speed_status"] == "UNVERIFIED"
        assert "pilot_result_contract" not in selection
        return
    if basis_times_out:
        assert alternatives.isdisjoint(planned) and alternatives.isdisjoint(pilots)
        assert launched == [(1, 1024)] and selection["selected"] == "current"
    else:
        assert alternatives <= set(planned) and alternatives <= set(pilots)
        assert launched == [winner] and selection["selected"] == "hash_geometry_4_768"
    assert selection["production_geometry_confirmed"] and selection["production_prefix_confirmed"]


@pytest.mark.parametrize("changed_scope", ["output-quota", "separate-quota", "startup-budget"])
def test_session_keeps_warm_arenas_until_the_pilot_scope_changes(tmp_path, monkeypatch, changed_scope):
    from contextlib import nullcontext
    from subprocess import CompletedProcess
    from multigpubfs import _topspin, distributed_launch, execution_selection, gpu_memory, host_memory, profile_selection
    from multigpubfs.memory_admission import COLD_HISTORY_ARM, TraversalMemory

    graph = GraphDefinition.permutation([[1, 0, 2], [1, 2, 0]], [0, 1, 2])
    layers = graph.exact_layers(6)
    sizes = list(map(len, layers))
    memory = TraversalMemory("segmented24", "batch", "DEFAULT_HASH", {})
    features = {
        "segmented_exact_cold_history_v1": True, "segmented_exact_exchange_v1": True,
        "segmented_strategies_v1": {"batch": True},
    }
    budget_changes = changed_scope == "startup-budget"
    separate_history_disk = changed_scope == "separate-quota"
    disk_static = 2 << 30
    free_disk = iter((disk_static,) * 3 if budget_changes else
                     (disk_static + (1 << 20), disk_static, disk_static - (1 << 20)))
    quotas, pilots, releases = [], [], []
    scratch_root = tmp_path / "scratch"
    scratch_root.mkdir()
    monkeypatch.setenv("MGBFS_GENERIC_SESSION_LOG_ROOT", str(scratch_root))
    result_root = tmp_path / "results"
    result_root.mkdir()
    selected = COLD_HISTORY_ARM if separate_history_disk else "current"
    history_directory = None
    resident = False

    def inventory(*_args):
        return [{"device": 0, "free_bytes": 8 << 30, "physical_free_bytes": (6 if resident else 8) << 30,
                 "additional_reserve_bytes": 0, "cold_additional_reserve_bytes": 0,
                 "cached_reusable_bytes": (2 << 30) if resident else 0}]

    plan = dict(world=1, shards=1, batch=128, queue_capacity=1024, capacity=1 << 20,
                state_bytes=8, elements=graph.state_elements)

    def native_query(command, **_options):
        assert command[1] == "graph-plan" and command[4:] == ["1", "auto", "128"]
        return CompletedProcess(command, 0, json.dumps(dict(
            plan=plan, rank_plans=[plan], owner_cuts=[0, 1 << 32], devices=[0],
        )), "")

    def release(_pool):
        nonlocal resident
        releases.append(resident)
        resident = False

    def admit(_graph, _native, prepare, _inventory, _deadline):
        worker_env = prepare[COLD_HISTORY_ARM]()
        assert worker_env["MGBFS_SEGMENT_HISTORY_DIRECTORY"] == str(history_directory)
        quotas.append(int(worker_env["MGBFS_SEGMENT_HISTORY_DISK_BYTES"]))
        return dict.fromkeys(prepare, True), {}

    def choose(_graph, candidates, *_args, **_kwargs):
        assert COLD_HISTORY_ARM in candidates
        prefix = budget_changes and not pilots
        pilots.append(quotas[-1])
        return selected, {"selected": selected, "status": "MEASURED",
                          "scope": "MATCHED_PREFIX" if prefix else "FULL_BFS",
                          "matched_layer_sizes": sizes[:2] if prefix else sizes, "attempts": []}

    def run_graph(actual, output, *, _native_env, **options):
        nonlocal resident
        if options.get("_prepare_execution_env"):
            return _native_env
        resident = True
        output.mkdir()
        (output / "states.json").write_text(json.dumps({"current": sorted(layers[-1])}))
        report = {"status": "COMPLETE", "layer_sizes": sizes, "graph_digest": actual.digest(),
                  "world": 1, "rank_plans": [plan], "owner_cuts": [0, 1 << 32]}
        if separate_history_disk:
            assert output.parent == result_root
            assert _native_env["MGBFS_SEGMENT_HISTORY_DIRECTORY"] == str(history_directory)
            assert int(_native_env["MGBFS_SEGMENT_HISTORY_DISK_BYTES"]) == quotas[-1]
            report.update(world=1, segment_memory_by_rank=[{
                "banks": 3, "segment_strategy": "batch", "exact_exchange": True,
                "exact_cold_history": {
                    "rows": 1, "disk_bytes": 32, "peak_disk_bytes_upper_bound": 64,
                    "ram_budget_bytes": int(_native_env["MGBFS_SEGMENT_HISTORY_RAM_BYTES"]),
                    "disk_budget_bytes": quotas[-1],
                },
            }])
        return report

    def disk_inventory(directory):
        if separate_history_disk and directory == result_root:
            return None
        assert directory == history_directory
        return {"node": "node-a", "directory": str(directory), "ram_bytes": 1 << 30,
                "disk_bytes": next(free_disk)}

    monkeypatch.setattr(api, "native_runtime", lambda *_a, **_k: ("native", {}))
    monkeypatch.setattr(api, "run_graph", run_graph)
    monkeypatch.setattr("multigpubfs.memory_admission.automatic_dense", lambda *_a, **_k: (None, None))
    monkeypatch.setattr(api.BfsSession, "_live_inventory", inventory)
    monkeypatch.setattr(api.generic_session.Pool, "release_memory", release)
    monkeypatch.setattr(api.BfsSession, "_memory_policy", lambda *_a, **_k: (memory, features))
    monkeypatch.setattr(_topspin, "dihedral_request", lambda *_: None)
    monkeypatch.setattr(_topspin, "rotation_execution_candidates", lambda *_: {})
    monkeypatch.setattr(distributed_launch, "preflight_execution_candidates", admit)
    monkeypatch.setattr(distributed_launch, "native_query", native_query)
    monkeypatch.setattr(execution_selection, "choose_execution", choose)
    monkeypatch.setattr(gpu_memory, "sample_local_peak", lambda *_: nullcontext({}))
    monkeypatch.setattr(profile_selection, "registry_source", lambda *_: None)
    monkeypatch.setattr(host_memory, "cold_history_inventory", disk_inventory)

    with open_session(devices=(0,), output_root=tmp_path, tune="auto") as session:
        history_directory = session._pool.root if separate_history_disk else result_root
        if separate_history_disk:
            assert history_directory.parent == scratch_root
        limits = (60, 60, None) if budget_changes else (None,) * 3
        results = []
        with monkeypatch.context() as warm:
            for index, limit in enumerate(limits):
                # Native execution is stubbed here. Model the same resident
                # worker identity after cold start for the two warm calls.
                if index == 1:
                    warm.setattr(session._pool, "workers", [object()])
                results.append(session.bfs(graph, output=result_root / f"run-{index}", max_seconds=limit))

    forecasts = [r.report["session_policy"].get("direct_proof_continuation") for r in results]
    assert forecasts[:2] == [None, None]
    if budget_changes:
        assert forecasts[2] is None
    else:
        assert forecasts[2]["samples"] == 1
        assert forecasts[2]["mean_seconds"] > 0
    assert quotas[:2] == [1 << 30, 1 << 30]
    if budget_changes:
        assert quotas[2] == quotas[1]
    else:
        assert quotas[2] < quotas[1]
    unselected_quota_only = changed_scope == "output-quota"
    assert pilots == ([quotas[0]] if unselected_quota_only else [quotas[0], quotas[2]])
    assert releases == ([False] if unselected_quota_only else [False, True])
    selections = [result.report["execution_selection"] for result in results]
    assert all(item["production_prefix_confirmed"] for item in selections)
    assert [item.get("reused", False) for item in selections] == [False, True, unselected_quota_only]
    if budget_changes:
        assert [item["scope"] for item in selections] == ["MATCHED_PREFIX", "MATCHED_PREFIX", "FULL_BFS"]


@pytest.mark.parametrize("changed_scope", ["disk-pressure", "candidate-admission", "geometry-drift"])
@pytest.mark.parametrize("backend", ["segmented24", "permutation_bitmap"])
def test_archive_profile_reuses_after_output_growth_but_readmits_live_capacity(
    tmp_path, monkeypatch, changed_scope, backend,
):
    # This case measures native archive admission, including its index budget.
    monkeypatch.setattr("multigpubfs.radix_layers.compile_radix_layers", lambda *_: None)
    from contextlib import nullcontext
    from subprocess import CompletedProcess
    from types import SimpleNamespace

    from multigpubfs import _topspin, distributed_launch, execution_selection, gpu_memory, host_memory, profile_selection
    from multigpubfs.host_memory import archive_finalization_reserve
    from multigpubfs.memory_admission import TraversalMemory
    from multigpubfs.traversal_receipt import write_state_archive

    modulus = 1 << 24
    graph = GraphDefinition.matrix(2, 1, [([2, 0, 0, 1], modulus), ([2, 1, 0, 1], modulus)], [0, 1])
    sizes = [1, *(1 << index for index in range(24))]
    memory = TraversalMemory(backend, "batch", "DEFAULT_HASH", {})
    features = {"graph_save_all_states_v1": True, "graph_profile_state_archive_v1": True,
                "graph_state_archive_rank_budget_v1": True, "segmented_exact_cold_history_v1": True,
                "segmented_exact_exchange_v1": True, "segmented_strategies_v1": {"batch": True}}
    inventory = [dict(device=0, free_bytes=8 << 30, physical_free_bytes=8 << 30,
                      additional_reserve_bytes=0, cold_additional_reserve_bytes=0)]
    free = 4 << 30
    pilots, admissions, launches, readmissions, cold_budgets = [], [], [], [], []

    def plan():
        drift = changed_scope == "geometry-drift" and len(launches) == 2
        return dict(world=1, shards=1, batch=128, queue_capacity=2048 if drift else 4096,
                    capacity=1 << 24, state_bytes=16, elements=2)

    def native_query(command, **_options):
        assert command[1] == "graph-plan" and command[4:] == ["1", "auto", "128"]
        current = plan()
        readmissions.append(current["queue_capacity"])
        return CompletedProcess(command, 0, json.dumps(dict(
            plan=current, rank_plans=[current], owner_cuts=[0, 1 << 32], devices=[0],
        )), "")

    def admit(_graph, _native, prepare, _inventory, _deadline):
        environments = {key: configure() for key, configure in prepare.items()}
        cold_budgets.append(int(environments["hash_cold_history"]["MGBFS_SEGMENT_HISTORY_DISK_BYTES"]))
        changed = changed_scope == "candidate-admission" and len(launches) == 2
        admissions.append(changed)
        admitted = {key: not (changed and key == "capacity_default") for key in prepare}
        excluded = {"capacity_default": {"status": "NATIVE_ADMISSION_REFUSED"}} if changed else {}
        return admitted, excluded

    def choose(_graph, candidates, *_args, **options):
        assert options["save_all_states"] is True
        refused = changed_scope == "candidate-admission" and len(launches) == 2
        assert ("capacity_default" in candidates) == (not refused)
        pressure = changed_scope == "disk-pressure" and len(launches) == 2
        selected = "current" if pressure or refused else "capacity_default"
        pilots.append(selected)
        return selected, dict(
            selected=selected, status="MEASURED", scope="MATCHED_PREFIX" if pressure else "FULL_BFS",
            excluded=options["excluded"], seconds=7.5,
            matched_layer_sizes=sizes[:2] if pressure else sizes,
            attempts=([{"candidate": "capacity_default", "capacity_stop": "STATE_ARCHIVE_DISK_BUDGET"}]
                      if pressure else []),
        )

    def run_graph(actual, output, *, _native_env, **options):
        nonlocal free
        if options.get("_prepare_execution_env"):
            return _native_env
        assert options["save_all_states"] is True
        pressure = changed_scope == "disk-pressure" and len(launches) == 2
        launched_sizes = sizes[:2] if pressure else sizes
        current = plan()
        launches.append(options["memory_preset"])
        output.mkdir()
        (output / "states.json").write_text(json.dumps({"current": []}))
        report = dict(status="INCOMPLETE" if pressure else "COMPLETE", layer_sizes=launched_sizes,
                      graph_digest=actual.digest(), world=1, rank_plans=[current],
                      owner_cuts=None if backend == "permutation_bitmap" else [0, 1 << 32])
        rows = sum(launched_sizes)
        states_bytes, index_bytes = rows * actual.state_elements * 8, len(launched_sizes) * 256
        locator = dict(
            schema=1, rank=0, world=1, graph_digest=actual.digest(), state_width=actual.state_elements,
            state_encoding="signed_int64_le_vectors", archive_status=report["status"],
            completed_through_depth=len(launched_sizes) - 1, rows=rows,
            states={"file": "states.bin", "bytes": states_bytes, "sha256": "a" * 64},
            layers={"file": "layers.jsonl", "bytes": index_bytes, "sha256": "b" * 64},
            path=str(output / "rank-0" / "states-all" / "manifest.json"),
            manifest="states-all/manifest.json", manifest_sha256="c" * 64,
        )
        # The mocked native result represents a >128 MiB archive without
        # allocating its payload; the real global locator/capacity consumer runs.
        write_state_archive(output, report, [locator])
        free -= states_bytes + index_bytes
        # NCCL/context warming changes free VRAM too; neither this nor an
        # unselected history quota changes the already admitted exact recipe.
        inventory[0]["free_bytes"] -= 256 << 20
        inventory[0]["physical_free_bytes"] -= 256 << 20
        return report

    monkeypatch.setattr(api, "native_runtime", lambda *_a, **_k: ("native", {}))
    monkeypatch.setattr(api, "run_graph", run_graph)
    monkeypatch.setattr(api.BfsSession, "_live_inventory", lambda *_a: inventory)
    monkeypatch.setattr(api.BfsSession, "_memory_policy", lambda *_a, **_k: (memory, features))
    monkeypatch.setattr("multigpubfs.memory_admission.automatic_dense", lambda *_a, **_k: (None, None))
    monkeypatch.setattr(_topspin, "dihedral_request", lambda *_a: None)
    monkeypatch.setattr(_topspin, "rotation_execution_candidates", lambda *_a: {})
    monkeypatch.setattr(distributed_launch, "preflight_execution_candidates", admit)
    monkeypatch.setattr(distributed_launch, "native_query", native_query)
    monkeypatch.setattr(execution_selection, "choose_execution", choose)
    monkeypatch.setattr(gpu_memory, "sample_local_peak", lambda *_a: nullcontext({}))
    monkeypatch.setattr(profile_selection, "registry_source", lambda *_a: None)
    monkeypatch.setattr("shutil.disk_usage", lambda _path: SimpleNamespace(free=free))
    monkeypatch.setattr(host_memory, "cold_history_inventory", lambda directory: dict(
        node="node-a", directory=str(directory), ram_bytes=1 << 30, disk_bytes=free,
    ))

    with open_session(devices=(0,), output_root=tmp_path, tune="auto") as session:
        first = session.bfs(graph, preset="maxmemory", output=tmp_path / "run-0", save_all_states=True)
        assert sum(sizes) * graph.state_elements * 8 > 128 << 20
        required = api._completed_archive_disk_bytes(graph, first.output, first.report)
        assert required == sum(sizes) * 16 + len(sizes) * 256 + archive_finalization_reserve(2)
        second = session.bfs(graph, preset="maxmemory", output=tmp_path / "run-1", save_all_states=True)
        assert second.report["execution_selection"]["reused"] is True
        assert first.report["execution_selection"]["pilot_selection_seconds_this_call"] == 7.5
        assert second.report["execution_selection"]["seconds"] == 7.5
        assert second.report["execution_selection"]["pilot_selection_seconds_this_call"] == 0
        assert second.report["execution_selection"]["archive_performance_status"] == "UNVERIFIED"
        assert second.report["execution_selection"]["live_admission"] == dict(
            status="EXACT_SELECTED_PLAN_READMITTED", pressure_changed=True, comparison_scope="ORIGINAL_PILOT_ONLY",
        )
        assert second.report["execution_selection"]["production_geometry_confirmed"] is True
        assert second.report["execution_selection"]["production_performance_status"] == "UNVERIFIED_PRESSURE"
        assert second.report["session_policy"]["capacity_slowdown_status"] == "UNVERIFIED"
        assert second.report["session_policy"]["execution_comparison_scope"] == "ORIGINAL_PILOT_ONLY"
        assert "_archive_required_disk_bytes" not in second.report["execution_selection"]
        if changed_scope == "disk-pressure":
            free = required - 1
        third = session.bfs(graph, preset="maxmemory", output=tmp_path / "run-2", save_all_states=True)
        free = 4 << 30
        fourth = session.bfs(graph, preset="maxmemory", output=tmp_path / "run-3", save_all_states=True)

    selections = [result.report["execution_selection"] for result in (first, second, third, fourth)]
    assert [item.get("reused", False) for item in selections] == (
        [False, True, False, True] if changed_scope == "candidate-admission" else [False, True, False, False]
    )
    assert cold_budgets[0] != cold_budgets[1]
    assert readmissions and readmissions[0] == 4096
    assert launches == (["maxmemory"] * 4 if changed_scope == "geometry-drift" else
                        ["maxmemory", "maxmemory", "balanced", "maxmemory"])
    if changed_scope == "disk-pressure":
        assert admissions == [False] * 4
        assert pilots == ["capacity_default", "current", "capacity_default"]
        assert not third.bfs_completed
        assert api._completed_archive_disk_bytes(graph, third.output, third.report) is None
    elif changed_scope == "candidate-admission":
        assert admissions == [False, False, True, False]
        assert pilots == ["capacity_default", "current"]
        assert third.bfs_completed
        assert selections[2]["excluded"]["capacity_default"]["status"] == "NATIVE_ADMISSION_REFUSED"
    else:
        assert pilots == ["capacity_default"] * 3
        assert 2048 in readmissions
        assert third.bfs_completed
    assert all(result.bfs_completed for result in (first, second, fourth))


def test_optional_atlas_publication_preserves_local_result(tmp_path, monkeypatch):
    from multigpubfs import atlas

    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    calls = []
    report = {"status": "COMPLETE", "layer_sizes": [1, 1]}

    def traverse(self, graph, start, preset, output, max_seconds, native_options, save_all_states):
        output.mkdir()
        (output / "report.json").write_text(json.dumps(report), encoding="utf-8")
        return api.TraversalResult(output, graph, report, {}, {})

    def publish(result, *, token, author):
        assert json.loads((result.output / "report.json").read_bytes()) == report
        calls.append((token, author))
        return atlas.Publication("case", "revision", "https://example.test/revision")

    monkeypatch.setattr(api.BfsSession, "_traverse", traverse)
    monkeypatch.setattr(atlas, "publish", publish)
    monkeypatch.setenv("HF_TOKEN", "ambient-credential")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with open_session(gpus=2) as session:
        local = session.bfs(graph, output=tmp_path / "local")
        assert local.atlas_publication is None
        with pytest.warns(RuntimeWarning, match="when connectivity returns"):
            offline = session.bfs(graph, output=tmp_path / "offline",
                                  atlas_token="explicit-token", atlas_author="Ivan")
        assert calls == []
        assert offline.atlas_publication == {"status": "PENDING", "reason": "ATLAS_UNREACHABLE"}
        assert offline.bfs_completed
        monkeypatch.delenv("HF_HUB_OFFLINE")
        online = session.bfs(graph, output=tmp_path / "online",
                             atlas_token="explicit-token", atlas_author="Ivan")

    assert calls == [("explicit-token", "Ivan")]
    assert online.atlas_publication["status"] == "PUBLISHED"
    assert "explicit-token" not in (online.output / "atlas-publication.json").read_text()
    assert json.loads((online.output / "report.json").read_bytes()) == report


def test_explicit_topspin_frontiers_use_normal_session_results(tmp_path, monkeypatch):
    from multigpubfs import _topspin, autotune

    n = 9
    base = list(range(n))
    labels = [17, -11, 100, 8, 13, 5, 6, 7, 99]
    graph = GraphDefinition.permutation([base[:4][::-1] + base[4:], base[-1:] + base[:-1],
                                         base[1:] + base[:1]], labels, name="unlabeled graph")
    calls = []
    sizes = [1, 3, 6, 12, 24, 46, 88, 168, 322, 613, 1137, 2095, 3745, 6385,
             10697, 17134, 24461, 30412, 32269, 27633, 17101, 5884, 1112, 92]

    def invoke(request, env):
        calls.append(request)
        dense = request["mode"] == "dense"
        layers = sizes[:2] if dense else sizes
        return {"layers": layers, "status": int(dense), "states": sum(layers), "wall_ns": 14,
                "frontier_peak_bytes": 420, "allocated_bytes": [52, 53], "sampled_used_bytes": [60, 61],
                "sent_bytes": 12, "sent_messages": 2, "previous_ids": None,
                "terminal_ids": None if dense else list(range(92))}

    monkeypatch.setattr(api, "native_runtime", lambda _, **_options: ("fake-mgbfs", {}))
    monkeypatch.setattr(autotune, "_dependency_identity", lambda *_: {
        "resolved_dependencies": [["libmgbfs_cuda.so", "lib-for-fake-mgbfs"]], "cuda_library_sha256": "fake-sha",
    })
    monkeypatch.setattr(_topspin, "_invoke", invoke)
    with open_session(devices=(2, 4), output_root=tmp_path) as session:
        partial = session.bfs(graph, max_seconds=1, native_options={"topspin_frontier": "dense"})
        full = session.traverse(graph, max_seconds=0, native_options={"topspin_frontier": "ring",
                                                                       "topspin_ring_capacity": 1024})
        view = graph.to_dict()
        view["start"][0] = view["start"][1]
        with pytest.raises(ValueError, match="TOPSPIN_FRONTIER_UNSUPPORTED_GRAPH"):
            session.bfs(view, native_options={"topspin_frontier": "dense"})

    assert calls == [dict(n=9, k=4, rank_layout="even_permutations", rank_domain=181440,
                          mode="dense", coordinates=tuple(base), ring_capacity=0, max_seconds=1, devices=(2, 4),
                          library="lib-for-fake-mgbfs"),
                     dict(n=9, k=4, rank_layout="even_permutations", rank_domain=181440,
                          mode="ring", coordinates=tuple(base), ring_capacity=1024, max_seconds=None, devices=(2, 4),
                          library="lib-for-fake-mgbfs")]
    assert not partial.bfs_completed and partial.layer_sizes == [1, 3] and not partial.layer_samples
    assert partial.report["reason"] == "TIME_LIMIT"
    assert full.bfs_completed and full.completed_depth == 23 and full.num_vertices() == 181440
    assert full.report["session_policy"]["memory_backend"] == "topspin_ring_frontier"
    assert labels in full.last_layer() and labels[-1:] + labels[:-1] in full.last_layer()
    assert len(full.last_layer()) == 92
    assert json.loads((full.output / "report.json").read_bytes()) == full.report


def test_session_passes_exact_public_path_query(tmp_path, monkeypatch):
    from multigpubfs.api import BfsSession
    from multigpubfs import path_search

    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    calls = []

    def solve(definition, *, output, **options):
        output.mkdir()
        calls.append((definition.start, options))
        return output

    native = ("mgbfs", {}, (0, 1), True)
    monkeypatch.setattr(BfsSession, "_native_nearest", lambda *args, **kwargs: native)
    monkeypatch.setattr(path_search, "solve", solve)
    with open_session(gpus=2, output_root=tmp_path, tune="off") as session:
        result = session.solve(graph, start=[1, 0], targets=[[0, 1]], direction="bidirectional",
                               goal_mode="window", extra_steps=3, preset="max_capacity", max_paths=2)
    assert calls[0][0] == [1, 0]
    assert calls[0][1] == {"targets": [[0, 1]], "devices": (0, 1), "direction": "bidirectional",
                           "goal_mode": "window", "extra_steps": 3, "preset": "maxmemory", "max_seconds": None,
                           "max_paths": 2, "max_output_bytes": None, "_started": None, "native": native}
    assert (result / "graph.json").is_file()


def test_native_path_discovery_error_never_dispatches_to_torch(tmp_path, monkeypatch):
    from multigpubfs import path_search

    def fail_runtime(self):
        raise OSError("native runtime unavailable")

    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    monkeypatch.setattr(api.BfsSession, "_native_runtime", fail_runtime)
    monkeypatch.setattr(path_search, "solve", lambda *a, **kw: pytest.fail("unexpected path restart"))
    with open_session(gpus=2, output_root=tmp_path, tune="off") as session:
        with pytest.raises(OSError, match="native runtime unavailable"):
            session.solve(graph, targets=[[1, 0]])
        monkeypatch.setattr(api.BfsSession, "_native_nearest", lambda *a, **kw: None)
        with pytest.raises(RuntimeError, match="NATIVE_PATH_NO_COMPATIBLE_PLAN"):
            session.solve(graph, targets=[[1, 0]], goal_mode="window")


@pytest.mark.parametrize(("bad_receipt", "error"), [
    ("nearest_missing_witness", "NATIVE_PATH_RESULT_INVALID"),
    ("nearest_wrong_endpoint", "NATIVE_PATH_WITNESS_MISMATCH"),
    ("window_missing_lineage", "NATIVE_WINDOW_CONSENSUS_MISMATCH"),
    ("window_probe_wrong_endpoint", "NATIVE_PATH_WITNESS_MISMATCH"),
    ("window_rank_disagreement", "NATIVE_WINDOW_CONSENSUS_MISMATCH"),
])
def test_local_path_receipt_failure_retires_resident_generation(tmp_path, monkeypatch, bad_receipt, error):
    from subprocess import CompletedProcess
    from types import SimpleNamespace

    from multigpubfs import generic_session, launch, nccl_preflight

    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    native = tmp_path / "native"
    native.touch()
    terminated = []
    closed = []
    wrong_endpoint = error == "NATIVE_PATH_WITNESS_MISMATCH"
    if wrong_endpoint:
        pytest.importorskip("pyarrow")
    is_window = bad_receipt.startswith("window_") and not wrong_endpoint
    stop_reason = "LINEAGE_LIMIT" if is_window else "TIME_LIMIT"
    invalid = False

    def worker(_native, _env, rank, _device, root, _kind):
        root.mkdir()
        process = SimpleNamespace(pid=rank + 1, poll=lambda: -15 if rank in terminated else None,
                                  terminate=lambda: terminated.append(rank))
        return SimpleNamespace(root=root, job=None, process=process, close=lambda: closed.append(rank))

    def launch_rank(command, _env, _log, _devices, *, _selection):
        rank = int(command[4])
        directory = Path(command[6])
        directory.mkdir()
        receipt = dict(status="INCOMPLETE", stop_reason=stop_reason)
        if is_window:
            receipt.update(graph_completed_through_depth=0, layer_rows=[int(rank == 0)],
                           lineage_peak_bytes=0, lineage_csr_bytes=0)
        else:
            receipt.update(d_min=None, target_index=None, generator_ids=[])
        if invalid:
            if bad_receipt == "window_rank_disagreement" and rank == 1:
                receipt["graph_completed_through_depth"] = 1
            elif bad_receipt == "window_missing_lineage":
                del receipt["lineage_peak_bytes"]
            elif bad_receipt == "nearest_missing_witness":
                receipt.update(status="COMPLETE", stop_reason=None, d_min=1, target_index=0)
            elif wrong_endpoint:
                receipt.update(status="COMPLETE", stop_reason=None, d_min=0, target_index=0)
        (directory / "path.json").write_text(json.dumps(receipt), encoding="utf-8")
        return SimpleNamespace(poll=lambda: 0, returncode=0, pid=rank + 1)

    config = dict(graph_digest=graph.digest(), devices=[0, 1], plan={"world": 2})
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(launch, "native_runtime", lambda _, **_options: (str(native), {}))
    monkeypatch.setattr(launch, "native_query", lambda *a, **kw: CompletedProcess([], 0, json.dumps(config), ""))
    monkeypatch.setattr(nccl_preflight, "prepare", lambda _native, _devices, env, *_: (env, None))
    monkeypatch.setattr("multigpubfs.autotune._dependency_identity", lambda *_: None)
    monkeypatch.setattr(generic_session, "Worker", worker)
    monkeypatch.setattr(generic_session, "launch", launch_rank)
    options = dict(backend="generic", devices=(0, 1), shards=1, autotune=False,
                   _native_env={}, _path_targets=[[1, 0]])
    if is_window:
        options["_path_window"] = {"max_length": 3, "disk_budget": 64}
    with generic_session.persistent_graph_workers() as pool:
        first = launch.run_graph(graph, tmp_path / "limit", **options)
        assert first["status"] == "INCOMPLETE" and first["stop_reason"] == stop_reason
        assert not pool.poisoned and pool.generation == 1 and not closed

        invalid = True
        with pytest.raises(RuntimeError, match=error):
            if wrong_endpoint:
                from multigpubfs import path_search

                path_search.solve(graph, targets=[[1, 0]], output=tmp_path / "bad",
                                  native=(str(native), {}, (0, 1), True),
                                  goal_mode="window" if bad_receipt.startswith("window_") else "nearest")
            else:
                launch.run_graph(graph, tmp_path / "bad", **options)
        assert pool.poisoned and pool.generation == 1
        assert terminated == closed == [0, 1]
        with pytest.raises(RuntimeError, match="GENERIC_SESSION_FAILED_GROUP_NO_RESTART"):
            pool.select(str(native), [0, 1], {})


def test_external_launcher_leaves_automatic_capacity_to_all_ranks(tmp_path, monkeypatch):
    from multigpubfs import distributed_launch, launch, workload_geometry

    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    output = tmp_path / "result"
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(workload_geometry, "certified_frontier_bound", lambda _: {"maximum_frontier": 9})
    monkeypatch.setattr(launch, "native_runtime", lambda _, **_options: ("native", {}))
    monkeypatch.setattr("multigpubfs.native_distribution.runtime_identity", lambda *args: {})

    def fake_external(definition, path, *, capacity, **kwargs):
        assert capacity is None and definition.digest() == graph.digest()
        Path(path).mkdir()
        return {"backend": "GENERIC_DISTRIBUTED_EXACT_ALL_VISITED"}

    monkeypatch.setattr(distributed_launch, "run_external", fake_external)
    report = launch.run_graph(graph, output, backend="generic")
    assert report["workload_geometry_bound"]["maximum_frontier"] == 9


@pytest.mark.parametrize("archive", [False, True])
def test_external_segmented_capacity_is_a_rank_cap(tmp_path, monkeypatch, archive):
    from multigpubfs import distributed_launch, launch

    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr("multigpubfs.cluster.current_cluster", lambda: object())
    monkeypatch.setattr(launch, "native_runtime", lambda _, **_options: ("native", {}))
    monkeypatch.setattr(launch, "_require_memory_backend", lambda *args: {
        "segmented_network_agreement_v1": True,
        "graph_save_all_states_v1": True,
    })
    monkeypatch.setattr("multigpubfs.native_distribution.runtime_identity", lambda *args: {})

    def run_external(definition, path, *, capacity, native_env, shards, batch, **kwargs):
        assert definition.digest() == graph.digest() and capacity is None
        assert native_env["MGBFS_SEGMENT_MAX_RANK_STATES"] == "125000"
        assert native_env["MGBFS_SEGMENT_EXTERNAL_LINK"] == "1"
        assert native_env["MGBFS_SEGMENT_QUEUE_CAP"] == "32768"
        assert native_env["MGBFS_SEGMENT_OWNER_LANES"] == "4"
        assert (shards, batch) == (4, 4096)
        assert kwargs["autotune"] is False
        assert kwargs.get("save_all_states", False) is archive
        path.mkdir()
        return {"backend": "EXPERIMENTAL_SEGMENTED24"}

    monkeypatch.setattr(distributed_launch, "run_external", run_external)
    launch.run_graph(graph, tmp_path / "result", backend="generic", memory_backend="segmented24",
                     capacity=125000, shards=4, autotune=archive, _batch=4096,
                     queue_capacity=32768, owner_lanes=4, save_all_states=archive)


@pytest.mark.parametrize("adapter,direct,invalid", [
    ("matrix", "0", None),
    ("matrix", "1", None),
    ("matrix-structural", "0", None),
    ("matrix", "0", "codec"),
    ("matrix", "1", "certificate"),
])
def test_matrix_affine_actual_launcher_accepts_materialized_and_direct_receipts(
        tmp_path, monkeypatch, adapter, direct, invalid):
    from copy import deepcopy
    from multigpubfs import distributed_launch, launch, size_profiles
    from multigpubfs.affine_coordinates import compile_matrix_coordinates
    from multigpubfs.matrix_native_bridge import _certificate, compile_matrix_structural_bridge
    from multigpubfs.memory_admission import BITMAP_AFFINE_ABI, DENSE_AFFINE_ENV

    graph = GraphDefinition.matrix(1, 1, [([2], 3)], [1])
    capabilities = dict.fromkeys((
        BITMAP_AFFINE_ABI, "bitmap_dense_matrix_structural_v1", "bitmap_dense_frontier_v1",
        "permutation_bitmap_position_orbits_v1", "segmented_network_agreement_v1",
        "segmented_packet_transport_v1",
    ), True)  # Deliberately no legacy binary matrix capability.
    env = {DENSE_AFFINE_ENV: adapter, "MGBFS_DENSE_PRODUCT_RANK": direct,
           "MGBFS_SEGMENT_PACKET_CONTROL_ADDR": "127.0.0.1:10000"}
    if adapter == "matrix-structural":
        certificate = compile_matrix_structural_bridge(graph, capabilities).certificate()
        codec = "matrix-structural-affine-v1"
    else:
        certificate = json.loads(json.dumps(_certificate(compile_matrix_coordinates(graph, precompress=False))))
        codec = "affine-coordinates-v1"
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr("multigpubfs.cluster.current_cluster", lambda: object())
    monkeypatch.setattr(launch, "native_runtime", lambda *_args, **_kwargs: ("native", env.copy()))
    monkeypatch.setattr(launch, "_require_memory_backend", lambda *_args: capabilities)
    monkeypatch.setattr("multigpubfs.native_distribution.runtime_identity", lambda *_args: {})
    monkeypatch.setattr(size_profiles, "save_online_profiles", lambda *_args: None)

    def run_external(definition, path, *, native_env, **_options):
        assert definition.digest() == graph.digest()
        assert native_env[DENSE_AFFINE_ENV] == adapter
        assert native_env["MGBFS_DENSE_PRODUCT_RANK"] == direct
        rank = dict(resident_codec="dense-ranked-v1", bitmap_coordinate_codec=codec,
                    bitmap_domain=certificate["domain"], bitmap_affine_coordinates=certificate)
        ranks = [deepcopy(rank), deepcopy(rank)]
        if invalid == "codec":
            ranks[1]["bitmap_coordinate_codec"] = "binary-matrix-affine-v1"
        elif invalid == "certificate":
            ranks[1]["bitmap_affine_coordinates"]["move_deltas"][0][0] = 0
        path.mkdir()
        return dict(backend="EXPERIMENTAL_PERMUTATION_BITMAP", segment_memory_by_rank=ranks)

    monkeypatch.setattr(distributed_launch, "run_external", run_external)
    options = dict(backend="generic", memory_backend="permutation_bitmap", bitmap_frontier="dense",
                   bitmap_pack4=False, autotune=False, shards=1, _native_env=env)
    if invalid:
        with pytest.raises(RuntimeError, match="BITMAP_AFFINE_MATRIX_RECEIPT_MISMATCH"):
            launch.run_graph(graph, tmp_path / "result", **options)
    else:
        report = launch.run_graph(graph, tmp_path / "result", **options)
        assert report["segment_memory_by_rank"][0]["bitmap_affine_coordinates"] == certificate


@pytest.mark.parametrize("adapter,direct,affine_cap,error", [
    ("matrix", "0", True, None),
    ("matrix", "1", True, None),
    ("matrix", "0", False, "BITMAP_AFFINE_NATIVE_ABI_MISSING"),
    ("cyclic", "0", True, "BITMAP_AFFINE_MATRIX_ADAPTER_MISMATCH"),
    ("0", "0", True, "BITMAP_MATRIX_REQUIRES_BINARY_DENSE_RANK_ABI"),
    ("0", "1", True, "BITMAP_MATRIX_REQUIRES_BINARY_DENSE_RANK_ABI"),
])
def test_matrix_affine_local_launcher_requires_its_own_abi(
        monkeypatch, adapter, direct, affine_cap, error):
    from multigpubfs import launch
    from multigpubfs.memory_admission import BITMAP_AFFINE_ABI, DENSE_AFFINE_ENV

    graph = GraphDefinition.matrix(1, 1, [([2], 3)], [1])
    env = {DENSE_AFFINE_ENV: adapter, "MGBFS_DENSE_PRODUCT_RANK": direct,
           "MGBFS_SEGMENT_PACKET_CONTROL_ADDR": "127.0.0.1:10000"}
    capabilities = {BITMAP_AFFINE_ABI: affine_cap, "bitmap_dense_frontier_v1": True,
                    "permutation_bitmap_position_orbits_v1": True, "segmented_packet_transport_v1": True}
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(launch, "native_runtime", lambda *_args, **_kwargs: ("native", env.copy()))
    monkeypatch.setattr(launch, "_require_memory_backend", lambda *_args: capabilities)
    options = dict(devices=(0, 1), backend="generic", memory_backend="permutation_bitmap",
                   bitmap_frontier="dense", autotune=False, _prepare_execution_env=True, _native_env=env)
    if error:
        with pytest.raises((ValueError, RuntimeError), match=error):
            launch.run_graph(graph, None, **options)
    else:
        prepared = launch.run_graph(graph, None, **options)
        assert prepared[DENSE_AFFINE_ENV] == adapter and prepared["MGBFS_DENSE_PRODUCT_RANK"] == direct


@pytest.mark.parametrize("devices,support_v2,error", [
    ((0, 1), True, "BITMAP_MIXED_INTERVAL_GENERATION_V2_GEOMETRY"),
    ((0, 1, 2, 3), False, "BITMAP_MIXED_INTERVAL_GENERATION_V2_NATIVE_ABI_MISSING"),
    ((0, 1, 2, 3), True, None),
])
def test_explicit_multi_rank_mixed_interval_generation_requires_native_v2(monkeypatch, devices, support_v2, error):
    from multigpubfs import launch
    from multigpubfs.memory_admission import (
        BITMAP_MIXED_INTERVAL_ABI, BITMAP_MIXED_INTERVAL_GENERATION_ABI,
        BITMAP_MIXED_INTERVAL_GENERATION_V2_ABI, MIXED_INTERVAL_ENV, MIXED_INTERVAL_GENERATION_ENV,
    )

    graph = GraphDefinition.permutation([[1, 2, 0, 3, 4, 5], [0, 1, 2, 4, 5, 3]], list(range(6)))
    env = {
        MIXED_INTERVAL_ENV: "1",
        MIXED_INTERVAL_GENERATION_ENV: "2",
        "MGBFS_SEGMENT_GENERATION_TRANSFER_ROWS": "auto",
    }
    capabilities = {
        BITMAP_MIXED_INTERVAL_ABI: True,
        BITMAP_MIXED_INTERVAL_GENERATION_ABI: True,
        BITMAP_MIXED_INTERVAL_GENERATION_V2_ABI: support_v2,
        "bitmap_dense_frontier_v1": True,
    }
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(launch, "native_runtime", lambda *_args, **_kwargs: ("native", env.copy()))
    monkeypatch.setattr(launch, "_require_memory_backend", lambda *_args: capabilities)
    options = dict(devices=devices, backend="generic", memory_backend="permutation_bitmap",
                   bitmap_frontier="dense", autotune=False, _prepare_execution_env=True)
    if error is None:
        prepared = launch.run_graph(graph, None, **options)
        assert all(prepared[key] == value for key, value in env.items())
    else:
        with pytest.raises((RuntimeError, ValueError), match=error):
            launch.run_graph(graph, None, **options)


def test_mixed_interval_generation_receipt_version_matches_world():
    from multigpubfs.memory_admission import mixed_interval_generation_version

    legacy = {"generation_parent_format": "dense-local-rank-u64"}
    version_2 = dict(legacy, bitmap_mixed_interval_generation_version=2)
    assert mixed_interval_generation_version([legacy] * 2) == 1
    assert mixed_interval_generation_version([version_2] * 4) == 2
    assert mixed_interval_generation_version([version_2] * 2) is None
    assert mixed_interval_generation_version([version_2] * 3 + [legacy]) is None


@pytest.mark.parametrize("pack4", [None, True, False])
@pytest.mark.parametrize("preset,transport", [
    ("balanced", None), ("maxmemory", None), ("maxmemory", "exact"), ("maxmemory", "compact"),
])
def test_explicit_session_geometry_reaches_the_normal_launcher(tmp_path, monkeypatch, pack4, preset, transport):
    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    packet_keys = ("MGBFS_SEGMENT_PACKET_RING_SLOTS", "MGBFS_SEGMENT_PACKET_RX_SLOTS")
    inherited = dict.fromkeys(packet_keys, "3" if transport == "exact" else "1") if transport else {}
    monkeypatch.setattr(api, "native_runtime", lambda _, **_options: ("native", inherited))
    monkeypatch.setattr(api, "_require_memory_backend", lambda *args: {
        "bitmap_pack4_experimental_v1": True, "segmented_packet_transport_v1": True,
        "segmented_exact_exchange_v1": True,
    })

    def run_graph(definition, output, **kwargs):
        assert definition.digest() == graph.digest()
        assert kwargs["devices"] == (0, 1)
        env = kwargs["_native_env"]
        assert env["MGBFS_SEGMENT_EXACT_EXCHANGE"] == "1"
        assert (env.get("_MGBFS_PRESET_IMPLICIT_PACKET") == "1") is (preset == "maxmemory" and transport is None)
        address = env.get("MGBFS_SEGMENT_PACKET_CONTROL_ADDR")
        if preset == "balanced" or transport == "exact":
            assert address is None
        else:
            assert address.startswith("127.0.0.1:") and int(address.split(":")[1]) > 0
        expected_slot = "3" if transport == "compact" else None
        assert all(env.get(key) == expected_slot for key in packet_keys)
        assert kwargs["autotune"] is False and kwargs["memory_preset"] == preset
        assert kwargs["memory_backend"] == "permutation_bitmap" and kwargs.get("bitmap_pack4", False) is (pack4 if pack4 is not None else preset == "maxmemory")
        assert (kwargs["shards"], kwargs["capacity"], kwargs["_batch"]) == (4, 125000, 4096)
        assert (kwargs["queue_capacity"], kwargs["owner_lanes"]) == (32768, 4)
        output.mkdir()
        (output / "states.json").write_text(json.dumps({"current": [[1, 0]], "previous_small": [[0, 1]]}))
        return {"status": "COMPLETE", "layer_sizes": [1, 1], "autotune": {
            "capacity_slowdown": {"status": "MEASURED_FULL_BFS_BOUND"},
        }}

    monkeypatch.setattr(api, "run_graph", run_graph)
    with open_session(devices=[0, 1], output_root=tmp_path) as session:
        result = session.traverse(graph, preset=preset, native_options={
            "memory_backend": "permutation_bitmap",
            **({"transport": transport} if transport is not None else {}),
            **({"packet_slots": 3} if transport == "compact" else {}),
            **({"bitmap_pack4": pack4} if pack4 is not None else {}),
            "shards": 4, "capacity": 125000, "batch": 4096,
            "queue_capacity": 32768, "owner_lanes": 4,
        })
    assert result.bfs_completed
    if preset == "balanced":
        return
    assert result.report["session_policy"]["cross_backend_slowdown_status"] == "UNVERIFIED"
    assert result.report["session_policy"]["capacity_slowdown_status"] == "UNVERIFIED"
    assert result.report["session_policy"]["same_backend_pilot_slowdown_status"] == "MEASURED_FULL_BFS_BOUND"


def test_dense_session_forces_ranked_bitmap_with_unpacked_signed_symbols(tmp_path, monkeypatch):
    graph = GraphDefinition.permutation([[1, 0, 2]], [-7, 3, -7])
    monkeypatch.setattr(api, "native_runtime", lambda _, **_options: ("native", {}))
    monkeypatch.setattr(api, "_require_memory_backend", lambda *args: {
        "bitmap_dense_frontier_v1": True,
        "bitmap_pack4_experimental_v1": True,
    })

    def run_graph(definition, output, **kwargs):
        assert definition.digest() == graph.digest()
        assert kwargs["memory_backend"] == "permutation_bitmap"
        assert kwargs["segment_strategy"] == "atomic"
        assert kwargs["bitmap_frontier"] == "dense"
        assert not kwargs.get("bitmap_pack4")
        assert not kwargs["autotune"]
        output.mkdir()
        (output / "states.json").write_text(json.dumps({"current": [[3, -7, -7]], "previous_small": [[-7, 3, -7]]}))
        return {"status": "COMPLETE", "layer_sizes": [1, 1]}

    monkeypatch.setattr(api, "run_graph", run_graph)
    with open_session(devices=[0], output_root=tmp_path) as session:
        result = session.bfs(graph, preset="maxmemory", native_options={"bitmap_frontier": "dense"})
        with pytest.raises(ValueError, match="DENSE_BITMAP_REQUIRES_ATOMIC_BITMAP"):
            session.bfs(graph, native_options={
                "bitmap_frontier": "dense", "memory_backend": "segmented24",
            })
    assert result.bfs_completed


def test_dense_owner_layout_reaches_native_preflight_per_job(tmp_path, monkeypatch):
    import os

    from multigpubfs import launch, nccl_preflight
    from multigpubfs.memory_admission import BITMAP_OWNER_LAYOUT_ENV

    graph = GraphDefinition.permutation([[1, 0, 2], [0, 2, 1]], [0, 1, 2])
    repeated = GraphDefinition.permutation([[1, 0, 2]], [0, 1, 0])
    gapped = GraphDefinition.permutation([[1, 0, 2]], [0, 2, 0])
    capabilities = dict.fromkeys((
        "bitmap_dense_frontier_v1", "bitmap_pack4_experimental_v1",
        "bitmap_dense_rank_interval_v1", "segmented_exact_exchange_v1",
        "segmented_packet_transport_v1", "bitmap_owner_immutable_v1",
    ), True)
    for module in (api, launch):
        monkeypatch.setattr(module, "native_runtime", lambda _, **_options: ("native", os.environ))
        monkeypatch.setattr(module, "_require_memory_backend", lambda *_: capabilities)
    monkeypatch.setattr(api.BfsSession, "_local_packet_address", lambda _: "127.0.0.1:10000")
    page, order, suffix = BITMAP_OWNER_LAYOUT_ENV
    for key, value in zip((page, order, suffix), ("4", "1", "3")):
        monkeypatch.setenv(key, value)

    class StopBeforeGpu(RuntimeError):
        pass

    settings = []

    def preflight(native, devices, env, output, definition):
        assert native == "native" and tuple(devices) == (0, 1)
        assert definition.digest() in (graph.digest(), repeated.digest())
        assert env["MGBFS_EXPERIMENTAL_BITMAP"] == "1"
        assert env["MGBFS_SEGMENT_PACK4"] == "1" and env["MGBFS_BITMAP_FRONTIER"] == "dense"
        assert env["MGBFS_SEGMENT_PACKET_CONTROL_ADDR"] == "127.0.0.1:10000"
        settings.append(tuple(env.get(key) for key in BITMAP_OWNER_LAYOUT_ENV))
        raise StopBeforeGpu

    monkeypatch.setattr(nccl_preflight, "prepare", preflight)
    with open_session(devices=[0, 1], output_root=tmp_path) as session:
        for layout in ("lex-rank-interval", {"suffix_length": 2}, "cyclic", None):
            options = {"bitmap_owner_layout": layout}
            if layout in ("cyclic", None):
                options.update(bitmap_frontier="dense", bitmap_pack4=True, transport="compact")
            with pytest.raises(StopBeforeGpu):
                session.bfs(graph, native_options=options)

        with pytest.raises(ValueError, match="CONTIGUOUS_MULTISET"):
            session.bfs(gapped, native_options={"bitmap_owner_layout": "lex-rank-interval"})
        with pytest.raises(RuntimeError, match="MULTISET_INTERVAL_NATIVE_ABI_MISSING"):
            session.bfs(repeated, native_options={"bitmap_owner_layout": "lex-rank-interval"})
        capabilities["bitmap_dense_multiset_rank_interval_v1"] = True
        for layout in ("lex-rank-interval", {"suffix_length": 2}):
            with pytest.raises(StopBeforeGpu):
                session.bfs(repeated, native_options={"bitmap_owner_layout": layout})
        with pytest.raises(ValueError, match="INVALID_BITMAP_OWNER_SUFFIX_LENGTH"):
            session.bfs(graph, native_options={"bitmap_owner_layout": {"suffix_length": True}})
        with pytest.raises(ValueError, match="CONFLICT: transport"):
            session.bfs(graph, native_options={"bitmap_owner_layout": "lex-rank-interval", "transport": "exact"})

        capabilities["bitmap_dense_rank_interval_v1"] = False
        with pytest.raises(RuntimeError, match="BITMAP_OWNER_INTERVAL_NATIVE_ABI_MISSING"):
            session.bfs(graph, native_options={"bitmap_owner_layout": "lex-rank-interval"})

    assert settings == [("0", None, "0"), ("0", None, "2"), ("0", None, None), ("4", "1", "3"),
                        ("0", None, "0"), ("0", None, "2")]
    assert tuple(os.environ[key] for key in BITMAP_OWNER_LAYOUT_ENV) == ("4", "1", "3")


def test_public_joint_recipe_reaches_preflight_and_execution_without_claiming_unmeasured_speed(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from multigpubfs import _topspin, distributed_launch, execution_selection, gpu_memory, memory_admission
    from multigpubfs import profile_selection

    graph = GraphDefinition.permutation([[1, 2, 0]], [0, 1, 2])
    layers = graph.exact_layers(6)
    selected = memory_admission.DENSE_DIRECT_JOINT_ARM
    generic = memory_admission.TraversalMemory("segmented24", "batch", "HASH", {})
    dense = memory_admission.TraversalMemory("permutation_bitmap", "atomic", "DENSE", {
        "bitmap_frontier": "dense", "bitmap_pack4": False, "bitmap_owner_layout": "cyclic", "transport": "compact",
    })
    features = dict.fromkeys(("bitmap_dense_product_rank_v1", "bitmap_dense_mixed_rank_v1",
                             "bitmap_dense_owner_adaptation_v1", "bitmap_dense_direct_owner_adaptation_v1",
                             "bitmap_dense_generation_transfer_v1", "segmented_packet_transport_v1"), True)
    inventory = [dict(device=rank, free_bytes=8 << 30, physical_free_bytes=8 << 30,
                      additional_reserve_bytes=0, cold_additional_reserve_bytes=0) for rank in range(2)]
    executions, preflights = [], []

    def launch(actual, output, *, _native_env, **options):
        if options.get("_prepare_execution_env"):
            return _native_env
        executions.append((_native_env, options))
        output.mkdir()
        (output / "states.json").write_text(json.dumps({"current": sorted(layers[-1])}))
        return dict(status="COMPLETE", reason="FRONTIER_EXHAUSTED", layer_sizes=list(map(len, layers)),
                    graph_digest=actual.digest())

    def preflight(_graph, _native, plans, *_args, **_options):
        settings = plans[selected]()
        assert settings["MGBFS_SEGMENT_DENSE_OWNER_ADAPT"] == "1"
        assert settings["MGBFS_SEGMENT_GENERATION_TRANSFER_ROWS"] == "auto"
        preflights.append(settings)
        return dict.fromkeys(plans, True), {}

    def choose(_graph, candidates, _preset, _end, _probe, **options):
        assert selected in candidates and memory_admission.DENSE_DIRECT_JOINT_CONTROL in candidates
        assert memory_admission.DENSE_DIRECT_OWNER_CONTROL in candidates
        assert options["dense_domains"][selected] == 6
        # This boundary test injects a consumer choice, not a physical timing
        # proof. Actual selection and bad receipt cases are tested separately.
        return selected, dict(selected=selected, status="ADMISSION_ONLY_UNVERIFIED", speed_status="UNVERIFIED")

    monkeypatch.setenv("MGBFS_DENSE_CYCLIC_PHASE", "auto")  # Reach native instead of the independent analytic answer.
    monkeypatch.setattr(api, "native_runtime", lambda *_a, **_k: ("native", {}))
    monkeypatch.setattr(api, "run_graph", launch)
    monkeypatch.setattr(api.BfsSession, "_live_inventory", lambda *_a: inventory)
    monkeypatch.setattr(api.BfsSession, "_memory_policy", lambda *_a, **_k: (generic, features))
    monkeypatch.setattr(memory_admission, "automatic_dense", lambda *_a, **_k: (dense, (6, False)))
    monkeypatch.setattr(profile_selection, "registry_source", lambda *_: None)
    monkeypatch.setattr(distributed_launch, "preflight_execution_candidates", preflight)
    monkeypatch.setattr(execution_selection, "choose_execution", choose)
    monkeypatch.setattr(_topspin, "dihedral_request", lambda *_: None)
    monkeypatch.setattr(_topspin, "rotation_execution_candidates", lambda *_: {})
    monkeypatch.setattr(gpu_memory, "sample_local_peak", lambda *_: nullcontext({}))
    with open_session(devices=(0, 1), output_root=tmp_path) as session:
        result = session.bfs(graph)
    assert preflights and len(executions) == 1
    settings, options = executions[0]
    assert settings["MGBFS_DENSE_PRODUCT_RANK"] == "1" and settings["MGBFS_DENSE_XOR_PULL"] == "0"
    assert settings["MGBFS_SEGMENT_DENSE_OWNER_ADAPT"] == "1"
    assert settings["MGBFS_SEGMENT_GENERATION_TRANSFER_ROWS"] == "auto"
    assert options["shards"] == 1 and options["bitmap_pack4"] is False
    evidence = result.report["execution_selection"]
    assert evidence["selected"] == selected and evidence["speed_status"] == "UNVERIFIED"
    assert evidence["production_adaptation_confirmed"] is False


@pytest.mark.parametrize("degree,backend", [(12, "segmented24"), (13, "permutation_bitmap")])
def test_balanced_excludes_hash_when_certified_live_rows_cannot_fit(monkeypatch, degree, backend):
    generators = [list(range(i)) + [i + 1, i] + list(range(i + 2, degree))
                  for i in range(degree - 1)]
    graph = GraphDefinition.permutation(generators, list(range(degree)))
    capabilities = {"permutation_bitmap_v1": True, "segmented_warp_hash_safe_v1": True}
    monkeypatch.setattr(api, "_require_memory_backend", lambda *args: capabilities)
    monkeypatch.setattr(api.generic_session.Pool, "inventory",
                        lambda *args: [{"free_bytes": 12_539_920_384} for _ in range(2)])
    with open_session(devices=[0, 1], tune="off") as session:
        memory, _ = session._memory_policy(graph, (0, 1), "native", {}, "balanced", {})
    assert memory.backend == backend
    if degree == 13:
        assert (memory.strategy, memory.reason) == ("atomic", "HASH_FRONTIER_EXCEEDS_AVAILABLE_VRAM")


@pytest.mark.parametrize("preset, dimensions, orbit_abi, pack4_abi, options, backend", [
    ("maxmemory", 24, True, True, {}, "permutation_bitmap"),
    ("balanced", 24, True, True, {}, "segmented24"),
    ("maxmemory", 24, True, False, {}, "segmented24"),
    ("maxmemory", 24, False, True, {}, "segmented24"),
    ("maxmemory", 24, True, True, {"bitmap_pack4": False}, "segmented24"),
    ("maxmemory", 30, False, True, {}, "segmented24"),
    ("maxmemory", 30, True, True, {}, "permutation_bitmap"),
    ("maxmemory", 30, True, True, {"bitmap_pack4": False}, "segmented24"),
    ("maxmemory", 32, True, False, {}, "segmented24"),
    ("maxmemory", 32, True, True, {}, "permutation_bitmap"),
])
def test_public_preset_admits_certified_position_orbits(
    tmp_path, monkeypatch, preset, dimensions, orbit_abi, pack4_abi, options, backend,
):
    n = 2 * dimensions
    generators = [[p ^ 1 if p // 2 == i else p for p in range(n)] for i in range(dimensions)]
    symbols = [0, 1] if dimensions == 24 else [511, -7]
    graph = GraphDefinition.permutation(generators, symbols * dimensions)
    monkeypatch.setattr(api, "native_runtime", lambda _, **_options: ("native", {}))
    monkeypatch.setattr(api, "_require_memory_backend", lambda *args: {
        "permutation_bitmap_v1": True,
        "permutation_bitmap_position_orbits_v1": orbit_abi,
        "bitmap_pack4_experimental_v1": pack4_abi,
        "bitmap_pack4_adaptive_v2": pack4_abi,
    })
    monkeypatch.setattr(api.generic_session.Pool, "inventory",
                        lambda *args: [{"free_bytes": 12 << 30, "additional_reserve_bytes": 2 << 30}] * 2)

    def launch(actual, output, **kwargs):
        assert actual.digest() == graph.digest()
        assert kwargs["memory_backend"] == backend
        assert kwargs.get("bitmap_pack4", False) == (backend == "permutation_bitmap")
        output.mkdir()
        (output / "states.json").write_text(json.dumps({"current": [graph.start]}), encoding="utf-8")
        return {"status": "INCOMPLETE", "layer_sizes": [1]}

    monkeypatch.setattr(api, "run_graph", launch)
    with open_session(devices=[0, 1], output_root=tmp_path, tune="off") as session:
        result = session.bfs(graph, preset=preset, native_options=options)
    policy = result.report["session_policy"]
    assert policy["memory_backend"] == backend
    if dimensions == 24 and backend == "permutation_bitmap":
        assert policy["selection_reason"] == "CERTIFIED_PACKED_ORBIT_FITS_CONSERVATIVE_BUDGET"


@pytest.mark.parametrize("preset, batch_abi, series_abi, unbounded, explicit, strategy", [
    ("maxmemory", True, True, False, None, "batch"),
    ("maxmemory", False, True, False, None, "warp"),
    ("maxmemory", True, False, False, None, "warp"),
    ("maxmemory", True, True, True, None, "warp"),
    ("maxmemory", True, True, False, "atomic", "atomic"),
    ("balanced", True, True, False, None, "batch"),
    ("balanced", True, True, False, "warp", "warp"),
])
def test_session_hash_strategy_respects_preset_and_capabilities(
    tmp_path, monkeypatch, preset, batch_abi, series_abi, unbounded, explicit, strategy,
):
    start = list(range(65))
    graph = GraphDefinition.permutation([[1, 0, *start[2:]]], start)
    env = {"MGBFS_SEGMENT_HASH_SERIES": "0"} if unbounded else {}
    monkeypatch.setattr(api, "native_runtime", lambda _, **_options: ("native", env))
    monkeypatch.setattr(api, "_require_memory_backend", lambda *args: {
        "permutation_bitmap_v1": True,
        "segmented_strategies_v1": {"batch": batch_abi},
        "segmented_hash_series_v1": series_abi,
        "segmented_warp_hash_safe_v1": True,
    })

    def launch(actual, output, **kwargs):
        assert actual.digest() == graph.digest()
        assert kwargs["memory_backend"] == "segmented24"
        assert kwargs["segment_strategy"] == strategy
        output.mkdir()
        (output / "states.json").write_text(json.dumps({"current": [start]}), encoding="utf-8")
        return {"status": "INCOMPLETE", "layer_sizes": [1]}

    monkeypatch.setattr(api, "run_graph", launch)
    with open_session(devices=[0, 1], output_root=tmp_path, tune="off") as session:
        result = session.bfs(graph, preset=preset, native_options={"segment_strategy": explicit} if explicit else None)
    policy = result.report["session_policy"]
    if strategy == "batch":
        assert policy["selection_reason"] == "SEGMENTED_BOUNDED_HASH"
    if preset == "maxmemory":
        assert policy["capacity_slowdown_status"] == "UNVERIFIED"


@pytest.mark.parametrize("external", [False, True])
def test_preset_switch_trims_only_on_handoff_before_native_work(tmp_path, monkeypatch, external):
    from types import SimpleNamespace
    from multigpubfs import cluster, generic_session

    graph = GraphDefinition.matrix(2, 1, [([1, 1, 0, 1], 4093), ([1, 0, 1, 1], 4093)], [1, 0])
    events = []

    def launch(_graph, output, **_options):
        output.mkdir()
        (output / "states.json").write_text(json.dumps({"current": [[1, 0]]}))
        return {"status": "INCOMPLETE", "layer_sizes": [1], "cluster_memory_backend": "segmented24"}

    def remote(_session, graph, output, _preset, _seconds, **options):
        if options.get("_release_idle_traversal"):
            events.append("release")
        events.append("prepare")
        return launch(graph, output)

    def native(*_args, **_options):
        events.append("prepare")
        return "native", {}

    if external:
        peer = SimpleNamespace(traverse=remote, _validate_session=lambda _: None)
        monkeypatch.setattr(cluster, "current_cluster", lambda: peer)
    else:
        monkeypatch.setattr(api, "native_runtime", native)
        monkeypatch.setattr(api, "_require_memory_backend", lambda *_: {"segmented_warp_hash_safe_v1": True})
        monkeypatch.setattr(api, "run_graph", launch)
        monkeypatch.setattr(generic_session.Pool, "release_traversal_memory", lambda _: events.append("release"))
        from multigpubfs import distributed_launch
        # The synthetic worker supports one admitted plan for each preset.
        # Real inventory or pilot subprocesses must not run on this fixture.
        monkeypatch.setattr(api.BfsSession, "_live_inventory", lambda *_: [{}, {}])
        monkeypatch.setattr(distributed_launch, "preflight_execution_candidates",
                            lambda *args, **opts: ({"current": preset == "balanced",
                                                   "capacity_default": preset == "maxmemory"}, {}))
    with open_session(devices=[0, 1], output_root=tmp_path) as session:
        for preset, old in (("balanced", None), ("balanced", None),
                            ("maxmemory", "balanced"), ("balanced", "maxmemory")):
            result = session.bfs(graph, preset=preset)
            assert result.report["session_policy"].get("released_idle_storage_from_preset") == old
    assert events == ["prepare", "prepare", "release", "prepare", "release", "prepare"]


@pytest.mark.parametrize("direction", ["forward", "bidirectional"])
def test_session_nearest_uses_certified_xor_word_without_cuda(tmp_path, monkeypatch, direction):
    from multigpubfs.api import BfsSession

    pytest.importorskip("pyarrow")
    monkeypatch.setattr(BfsSession, "_native_nearest", lambda *args, **kwargs: pytest.fail("native probe"))
    start = [0, 1, 2, 3, 4, 5]
    graph = GraphDefinition.permutation([
        start, [1, 0, 3, 2, 4, 5], [1, 0, 2, 3, 5, 4],
    ], start)
    unreachable = [1, 0, 2, 3, 4, 5]
    target = [0, 1, 3, 2, 5, 4]
    with open_session(gpus=2, output_root=tmp_path) as session:
        result = session.solve(graph, targets=[unreachable, target], direction=direction)
        assert result.status == "COMPLETE"
        assert result.report["backend"] == "analytic_xor"
        assert result.report["d_min"] == 2
        [path] = result.iter_paths()
        assert path == {"target_index": 1, "length": 2, "generator_ids": [1, 2]}
        stopped = session.solve(graph, targets=[target], max_paths=0)
        assert stopped.status == "INCOMPLETE"
        assert stopped.report["d_min"] == 2
        assert stopped.report["completed_through_length"] is None
        absent = session.solve(graph, targets=[unreachable])
        assert absent.status == "UNREACHABLE"
        assert list(absent.iter_paths()) == []


def test_session_nearest_uses_certified_transposition_swap_path(tmp_path, monkeypatch):
    from multigpubfs.api import BfsSession
    from multigpubfs.workload_geometry import (
        transposition_path_components, transposition_path_distance, transposition_path_witness,
    )

    pytest.importorskip("pyarrow")
    monkeypatch.setattr(BfsSession, "_native_nearest", lambda *args, **kwargs: pytest.fail("native probe"))
    graph = GraphDefinition.permutation([
        [0, 1, 2, 3, 4], [1, 0, 2, 3, 4], [0, 2, 1, 3, 4],
        [0, 1, 3, 2, 4], [0, 2, 1, 3, 4],
    ], [0, 1, 0, 1, 7])
    target = [1, 1, 0, 0, 7]
    unreachable = [1, 1, 0, 7, 0]
    paths = transposition_path_components(graph)
    for distance, layer in enumerate(graph.exact_layers(6)):
        for state in layer:
            assert transposition_path_distance(paths, graph.start, state, lambda: None) == distance
            word = transposition_path_witness(paths, graph.start, state, lambda: None)
            assert len(word) == distance
            reached = graph.start
            for generator in word:
                reached = graph.successor(reached, generator)
            assert reached == state
    with open_session(gpus=2, output_root=tmp_path) as session:
        result = session.solve(graph, targets=[unreachable, target], direction="bidirectional")
        assert result.status == "COMPLETE"
        assert result.report["backend"] == "analytic_swap_path"
        assert result.report["d_min"] == 3
        assert list(result.iter_paths()) == [
            {"target_index": 1, "length": 3, "generator_ids": [1, 3, 2]},
        ]
        assert session.solve(graph, targets=[unreachable]).status == "UNREACHABLE"
        nearer = [1, 0, 0, 1, 7]
        result = session.solve(graph, targets=[target, nearer])
        assert list(result.iter_paths()) == [
            {"target_index": 1, "length": 1, "generator_ids": [1]},
        ]


@pytest.mark.parametrize("direction", ["forward", "bidirectional"])
@pytest.mark.parametrize("identity", [False, True])
def test_analytic_xor_window_preserves_labeled_walks_and_coverage(tmp_path, monkeypatch, direction, identity):
    from itertools import product

    from multigpubfs.api import BfsSession

    pytest.importorskip("pyarrow")
    monkeypatch.setattr(BfsSession, "_native_nearest", lambda *args, **kwargs: pytest.fail("native probe"))
    start = [0, 1, 2, 3]
    first, second = [1, 0, 2, 3], [0, 1, 3, 2]
    generators = [first, first, second]
    if identity:
        generators.insert(0, start)
    graph = GraphDefinition.permutation(generators, start)
    targets = [start, first]
    expected = set()
    for length in range(4):
        for word in product(range(len(generators)), repeat=length):
            endpoint = start
            for label in word:
                endpoint = graph.successor(endpoint, label)
            if endpoint in targets:
                expected.add((targets.index(endpoint), word))

    with open_session(gpus=2, output_root=tmp_path) as session:
        result = session.solve(graph, targets=targets, goal_mode="window", extra_steps=3,
                               direction=direction, max_lineage_bytes=0)
        assert result.status == "COMPLETE"
        assert result.report["backend"] == "analytic_xor"
        assert result.report["completed_through_length"] == 3
        rows = [(row["target_index"], tuple(row["generator_ids"])) for row in result.iter_paths()]
        assert len(rows) == len(expected) and set(rows) == expected

        stopped = session.solve(graph, targets=targets, goal_mode="window", extra_steps=3,
                                direction=direction, max_paths=2)
        assert stopped.status == "INCOMPLETE"
        assert stopped.report["completed_through_length"] == 0
        assert len(list(stopped.iter_paths())) == 2


@pytest.mark.parametrize("root", [
    pytest.param([4, 4, 1, 8, 3, 2, 2], id="contiguous"),
    pytest.param([4, 1, 4, 8, 2, 3, 2], id="interleaved"),
])
def test_analytic_transposition_archive_matches_exact_layers(tmp_path, monkeypatch, root):
    moves = []
    for left in (0, 1, 2, 4, 5):
        move = list(range(len(root)))
        move[left:left + 2] = [left + 1, left]
        moves.append(move)
    graph = GraphDefinition.permutation(moves, root)
    layers = graph.exact_layers(36)
    monkeypatch.setattr(api.BfsSession, "_native_runtime", lambda *args: pytest.fail("native probe"))
    with open_session(gpus=2, output_root=tmp_path) as session:
        result = session.traverse(graph, save_all_states=True)
    assert result.report["backend"] == "analytic_transposition_paths"
    assert result.layer_sizes == list(map(len, layers))
    for depth, layer in enumerate(layers):
        assert set(result.iter_states(depth)) == set(map(tuple, layer))


def test_independent_permutation_factors_archive_the_reachable_product(tmp_path, monkeypatch):
    graph = GraphDefinition.permutation(
        [[1, 2, 0, 3, 4, 5], [0, 1, 2, 4, 5, 3]], [11, 17, 23, 3, 5, 7],
    )
    layers = graph.exact_layers(9)
    monkeypatch.setattr(api.BfsSession, "_native_runtime", lambda *args: pytest.fail("native probe"))
    with open_session(gpus=2, output_root=tmp_path) as session:
        result = session.bfs(graph, save_all_states=True)

    assert result.bfs_completed
    assert result.report["backend"] == "analytic_independent_permutation"
    assert result.report["rank_domain"] == 9
    assert result.layer_sizes == [1, 2, 3, 2, 1]
    for depth, layer in enumerate(layers):
        assert set(result.iter_states(depth)) == set(map(tuple, layer))


def _all_transpositions(width):
    from itertools import combinations

    moves = []
    for left, right in combinations(range(width), 2):
        move = list(range(width))
        move[left], move[right] = move[right], move[left]
        moves.append(move)
    return moves


def test_ternary_transpositions_dispatch_exact_archives_and_labelled_paths(tmp_path, monkeypatch):
    from itertools import product

    from multigpubfs.workload_geometry import IndependentPermutationLayers

    pytest.importorskip("pyarrow")
    root = [11, 3, 7, 11, 3, 7]
    moves = _all_transpositions(len(root))
    incomplete = GraphDefinition.permutation(moves[1:], root)
    assert IndependentPermutationLayers.compile(incomplete) is None
    assert IndependentPermutationLayers.compile_paths(incomplete) is None

    # Keep both labels of the same swap. Equal-color swaps are labelled loops.
    graph = GraphDefinition.permutation(moves + [moves[0]], root)
    oracle = graph.exact_layers(90)
    target = (3, 7, 11, 11, 3, 7)
    unreachable = (*target[:-1], 11)
    assert list(target) in oracle[2]
    expected = set()
    for length in (2, 3):
        for word in product(range(graph.generator_count), repeat=length):
            endpoint = graph.start
            for label in word:
                endpoint = graph.successor(endpoint, label)
            if tuple(endpoint) == target:
                expected.add((1, word))
    assert any(graph.generator_count - 1 in word for _, word in expected)
    assert any(len(word) == 3 for _, word in expected)

    monkeypatch.setattr(api.BfsSession, "_native_runtime", lambda *args: pytest.fail("native probe"))
    monkeypatch.setattr(api.BfsSession, "_native_nearest", lambda *args, **kwargs: pytest.fail("native path"))
    with open_session(gpus=2, output_root=tmp_path) as session:
        archive = session.traverse(graph, save_all_states=True)
        nearest = session.solve(graph, targets=[unreachable, target])
        window = session.solve(graph, targets=[unreachable, target], goal_mode="window",
                               extra_steps=1, direction="bidirectional", max_lineage_bytes=0)

    assert archive.bfs_completed and archive.report["backend"] == "analytic_independent_permutation"
    assert archive.layer_sizes == list(map(len, oracle))
    for depth, layer in enumerate(oracle):
        archived = list(archive.iter_states(depth))
        assert len(archived) == len(layer) and set(archived) == set(map(tuple, layer))
    for result in (nearest, window):
        assert result.status == "COMPLETE" and result.report["backend"] == "analytic_independent_permutation"
        assert result.report["d_min"] == 2
    [witness] = nearest.iter_paths()
    assert (witness["target_index"], tuple(witness["generator_ids"])) in expected
    assert len(witness["generator_ids"]) == 2
    rows = [(row["target_index"], tuple(row["generator_ids"])) for row in window.iter_paths()]
    assert len(rows) == len(expected) and set(rows) == expected


def test_ternary_transpositions_count_large_orbit_without_bfs(tmp_path, monkeypatch):
    from math import comb

    width = 8
    graph = GraphDefinition.permutation(_all_transpositions(3 * width), list(range(3)) * width)
    monkeypatch.setattr(api.BfsSession, "_native_runtime", lambda *args: pytest.fail("native probe"))
    with open_session(gpus=2, output_root=tmp_path) as session:
        result = session.traverse(graph)

    layers = result.layer_sizes
    assert result.bfs_completed and result.report["backend"] == "analytic_independent_permutation"
    assert sum(layers) == comb(3 * width, width) * comb(2 * width, width)
    assert tuple(layers) == graph.exact_layer_sizes(1)
    assert layers[:2] == [1, 3 * width * width]
    # Maximum distance requires every position mismatched and all residual
    # triangles oriented the same way. The two global color rotations attain it.
    assert len(layers) == 2 * width + 1 and layers[-1] == 2


def test_analytic_traverse_retains_exact_terminal_layers(tmp_path, monkeypatch):
    monkeypatch.setattr(api.BfsSession, "_native_runtime", lambda *args: pytest.fail("native probe"))
    start = [1, 0, 2, 3, 4, 5]
    graph = GraphDefinition.permutation([[1, 0, 3, 2, 4, 5], [1, 0, 2, 3, 5, 4]], start)
    layers = graph.exact_layers(4)
    with open_session(gpus=2, output_root=tmp_path) as session:
        result = session.traverse(graph)
    assert result.bfs_completed
    assert result.report["backend"] == "analytic_xor"
    assert result.layer_sizes == list(map(len, layers))
    assert {tuple(state) for state in result.last_layer()} == set(map(tuple, layers[-1]))
    assert {tuple(state) for state in result.get_layer(1)} == set(map(tuple, layers[1]))
    from multigpubfs.atlas import _traversal

    states = json.loads((result.output / "states.json").read_bytes())
    published = _traversal(result.report, states, {"start_state": start})
    assert published["observed_states"] == 4
    assert published["retained_unique_states"] == 3


def test_relation_layer_sizes_do_not_require_enumerating_the_reachable_domain(tmp_path, monkeypatch):
    from math import comb

    width = 25
    start = list(range(2 * width))
    moves = [list(range(left)) + [left + 1, left] + start[left + 2:]
             for left in range(0, len(start), 2)]
    moves.append([index ^ 1 for index in start])
    graph = GraphDefinition.permutation(moves, start)
    expected = [0] * (1 + (width + 1) // 2)
    for weight in range(width + 1):
        expected[min(weight, 1 + width - weight)] += comb(width, weight)

    monkeypatch.setattr(api.BfsSession, "_native_runtime", lambda *args: pytest.fail("native probe"))
    with open_session(gpus=2, output_root=tmp_path) as session:
        result = session.traverse(graph)

    assert result.bfs_completed and result.report["backend"] == "analytic_xor_relations"
    assert result.layer_sizes == expected and sum(expected) == 1 << width
    assert len(result.layer_samples[result.completed_depth]) == 1000
    for row in result.layer_samples[result.completed_depth]:
        weight = sum(left != row[left] for left in range(0, len(start), 2))
        assert min(weight, 1 + width - weight) == result.completed_depth


@pytest.mark.parametrize("max_seconds", [1, None])
def test_analytic_sample_timeout_keeps_certified_counts(tmp_path, monkeypatch, max_seconds):
    from multigpubfs import execution_selection
    from multigpubfs.permutation_coordinates import XorOrbit

    graph = GraphDefinition.permutation(
        [[1, 0, 3, 2, 4, 5], [1, 0, 2, 3, 5, 4]], [1, 0, 2, 3, 4, 5],
    )
    clock = [0.0]
    original = XorOrbit.iter_layer_states

    def timed(self, depth):
        for index, row in enumerate(original(self, depth)):
            if depth == 1 and index == 1:
                # Only a caller's deadline limits a certified analytic run.
                clock[0] = 2.0 if max_seconds == 1 else 111.0
            yield row

    monkeypatch.setattr(api.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(api.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(execution_selection, "monotonic", lambda: clock[0])
    monkeypatch.setattr(XorOrbit, "iter_layer_states", timed)
    with open_session(gpus=2, output_root=tmp_path) as session:
        result = session.traverse(graph, max_seconds=max_seconds)
    layers = graph.exact_layers(4)
    assert result.bfs_completed and result.layer_sizes == list(map(len, layers))
    assert set(map(tuple, result.last_layer())) == set(map(tuple, layers[-1]))
    states = json.loads((result.output / "states.json").read_bytes())
    if max_seconds == 1:
        assert result.report["terminal_sample_stop"] == "TIME_LIMIT"
        assert states["previous_small"] == []
    else:
        assert result.report.get("terminal_sample_stop") != "TIME_LIMIT"
        assert set(map(tuple, states["previous_small"])) == set(map(tuple, layers[-2]))


@pytest.mark.parametrize(("interrupted_depth", "disk_limited"), [(None, False), (1, False), (2, False), (2, True)])
def test_analytic_xor_archive_commits_only_complete_layers(tmp_path, monkeypatch, interrupted_depth, disk_limited):
    from multigpubfs.permutation_coordinates import XorOrbit

    monkeypatch.setattr(api.BfsSession, "_native_runtime", lambda *args: pytest.fail("native probe"))
    start = [1, 0, 2, 3, 4, 5]
    graph = GraphDefinition.permutation([[1, 0, 3, 2, 4, 5], [1, 0, 2, 3, 5, 4]], start)
    layers = graph.exact_layers(4)
    if disk_limited:
        from types import SimpleNamespace
        from multigpubfs import traversal_receipt

        free = iter([1 << 30] * interrupted_depth + [0])
        monkeypatch.setattr(traversal_receipt, "disk_usage", lambda _: SimpleNamespace(free=next(free)))
    elif interrupted_depth is not None:
        clock = [0.0]
        original = XorOrbit.iter_layer_states

        def timed(self, depth):
            for index, row in enumerate(original(self, depth)):
                if depth == interrupted_depth and index == (1 if depth == 1 else 0):
                    clock[0] = 2.0
                yield row

        monkeypatch.setattr(api.time, "perf_counter", lambda: clock[0])
        monkeypatch.setattr(XorOrbit, "iter_layer_states", timed)
    with open_session(gpus=2, output_root=tmp_path) as session:
        result = session.traverse(
            graph, save_all_states=True,
            max_seconds=1 if interrupted_depth and not disk_limited else None,
        )
    expected = layers[:interrupted_depth]
    assert result.bfs_completed is (interrupted_depth is None)
    assert result.layer_sizes == list(map(len, expected))
    assert result.state_archive["completed_through_depth"] == len(expected) - 1
    assert (result.output / "states-all" / "states.bin").stat().st_size == sum(map(len, expected)) * 48
    states = json.loads((result.output / "states.json").read_bytes())
    assert set(map(tuple, states["current"])) == set(map(tuple, expected[-1]))
    for depth, layer in enumerate(expected):
        assert set(result.iter_states(depth)) == set(map(tuple, layer))


@pytest.mark.parametrize(("budget_through", "extra_byte", "expected_depth"), [(0, -1, None), (1, -1, 0), (1, 0, 1)])
def test_analytic_archive_applies_explicit_disk_quota(tmp_path, monkeypatch, budget_through, extra_byte, expected_depth):
    from types import SimpleNamespace

    from multigpubfs import traversal_receipt
    from multigpubfs.host_memory import STATE_ARCHIVE_DISK_ENV, archive_finalization_reserve

    graph = GraphDefinition.permutation(
        [[1, 0, 3, 2, 4, 5], [1, 0, 2, 3, 5, 4]], [1, 0, 2, 3, 4, 5],
    )
    exact = graph.exact_layers(4)
    row_bytes = 8 * graph.state_elements
    layers = [
        {"depth": 0, "rows": 1, "byte_offset": 0, "bytes": row_bytes, "sha256": "0" * 64},
        {"depth": 1, "rows": 2, "byte_offset": row_bytes, "bytes": 2 * row_bytes, "sha256": "0" * 64},
    ]
    funded = layers[:budget_through + 1]
    index_bytes = sum(len(json.dumps(layer, separators=(",", ":"))) + 1 for layer in funded)
    reserve = archive_finalization_reserve(graph.state_elements)
    quota = reserve + sum(layer["bytes"] for layer in funded) + index_bytes + extra_byte
    monkeypatch.setenv(STATE_ARCHIVE_DISK_ENV, f"+0{quota}")
    monkeypatch.setattr(traversal_receipt, "disk_usage", lambda _: SimpleNamespace(free=1 << 30))
    monkeypatch.setattr(api.BfsSession, "_native_runtime", lambda *args: pytest.fail("native probe"))

    with open_session(gpus=2, output_root=tmp_path) as session:
        result = session.bfs(graph, save_all_states=True)

    assert result.report["backend"] == "analytic_xor"
    assert result.report["status"] == "INCOMPLETE"
    assert result.report["reason"] == "STATE_ARCHIVE_DISK_BUDGET"
    assert result.report["state_archive_disk_budget_bytes"] == quota
    assert result.archived_through_depth == expected_depth
    expected = [] if expected_depth is None else exact[:expected_depth + 1]
    assert result.layer_sizes == (list(map(len, expected)) or [1])
    if expected_depth is None:
        assert result.report["state_archive_failed_depth"] == 0
        assert result.state_archive["layer_sizes"] == [] and result.state_archive["rows"] == 0
        assert result.last_layer() == [list(graph.start)]
        with pytest.raises(IndexError, match="STATE_ARCHIVE_DEPTH_UNAVAILABLE"):
            list(result.iter_states(0))
    for depth, layer in enumerate(expected):
        assert set(result.iter_states(depth)) == set(map(tuple, layer))
    rank, = result.state_archive["ranks"]
    assert rank["states"]["bytes"] + rank["layers"]["bytes"] + reserve <= quota


def test_analytic_archive_rejects_malformed_quota_only_when_requested(tmp_path, monkeypatch):
    from multigpubfs.host_memory import STATE_ARCHIVE_DISK_ENV

    graph = GraphDefinition.permutation([[1, 0]], [1, 0])
    monkeypatch.setenv(STATE_ARCHIVE_DISK_ENV, "0")
    monkeypatch.setattr(api.BfsSession, "_native_runtime", lambda *args: pytest.fail("native probe"))
    output = tmp_path / "archive"
    with open_session(gpus=2, output_root=tmp_path) as session:
        assert session.bfs(graph).bfs_completed
        with pytest.raises(ValueError, match="STATE_ARCHIVE_DISK_BUDGET"):
            session.bfs(graph, output=output, save_all_states=True)

    assert not output.exists()


@pytest.mark.parametrize(("filename", "failed_depth"), [("states.bin", 0), ("states.bin", 2), ("layers.jsonl", 2)])
def test_analytic_archive_discards_partial_file_write(tmp_path, monkeypatch, filename, failed_depth):
    import errno

    graph = GraphDefinition.permutation(
        [[1, 0, 3, 2, 4, 5], [1, 0, 2, 3, 5, 4]], [1, 0, 2, 3, 4, 5],
    )
    expected = graph.exact_layers(4)[:failed_depth]
    original_open = Path.open
    writes = 0

    class FaultyFile:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            self.stream.__enter__()
            return self

        def __exit__(self, *args):
            return self.stream.__exit__(*args)

        def __getattr__(self, attr):
            return getattr(self.stream, attr)

        def write(self, data):
            nonlocal writes
            writes += 1
            if writes == failed_depth + 1:
                return self.stream.write(data[:1])
            if writes == failed_depth + 2:
                raise OSError(errno.ENOSPC, "injected partial layer write")
            return self.stream.write(data)

    def open_with_fault(path, mode="r", *args, **kwargs):
        stream = original_open(path, mode, *args, **kwargs)
        return FaultyFile(stream) if mode == "wb" and path.name == filename else stream

    monkeypatch.setattr(Path, "open", open_with_fault)
    with open_session(gpus=2, output_root=tmp_path) as session:
        result = session.traverse(graph, save_all_states=True)

    assert writes == failed_depth + 2
    assert result.report["reason"] == "STATE_ARCHIVE_DISK_BUDGET"
    assert result.layer_sizes == (list(map(len, expected)) or [1])
    assert result.archived_through_depth == (failed_depth - 1 if failed_depth else None)
    archive = result.output / "states-all"
    assert len((archive / "layers.jsonl").read_bytes().splitlines()) == failed_depth
    assert (archive / "states.bin").stat().st_size == sum(map(len, expected)) * 48
    for depth, layer in enumerate(expected):
        assert set(result.iter_states(depth)) == set(map(tuple, layer))


def test_analytic_archive_discards_layer_when_sync_reports_disk_full(tmp_path, monkeypatch):
    import errno
    import os

    graph = GraphDefinition.permutation(
        [[1, 0, 3, 2, 4, 5], [1, 0, 2, 3, 5, 4]], [1, 0, 2, 3, 4, 5],
    )
    failed_depth = 2
    exact = graph.exact_layers(4)
    expected = exact[:failed_depth]
    row_bytes = graph.state_elements * 8
    output = tmp_path / "archive"
    archive = output / "states-all"
    layer_index = archive / "layers.jsonl"
    fsync = os.fsync
    failed = False

    def fail_index_sync(fd):
        nonlocal failed
        if not failed and layer_index.is_file() and os.path.samestat(os.fstat(fd), layer_index.stat()):
            lines = layer_index.read_bytes().splitlines()
            if lines and json.loads(lines[-1])["depth"] == failed_depth:
                # The complete layer reached the file handles before writeback failed.
                assert (archive / "states.bin").stat().st_size == sum(map(len, exact[:failed_depth + 1])) * row_bytes
                failed = True
                raise OSError(errno.ENOSPC, "injected delayed allocation failure")
        return fsync(fd)

    monkeypatch.setattr(os, "fsync", fail_index_sync)
    monkeypatch.setattr(api.BfsSession, "_native_runtime", lambda *args: pytest.fail("native probe"))
    with open_session(gpus=2, output_root=tmp_path) as session:
        result = session.bfs(graph, output=output, save_all_states=True)

    assert failed
    assert (result.report["status"], result.report["reason"]) == ("INCOMPLETE", "STATE_ARCHIVE_DISK_BUDGET")
    assert result.archived_through_depth == failed_depth - 1
    assert result.layer_sizes == list(map(len, expected))
    assert len(layer_index.read_bytes().splitlines()) == failed_depth
    assert (archive / "states.bin").stat().st_size == sum(map(len, expected)) * row_bytes
    for depth, layer in enumerate(expected):
        assert set(result.iter_states(depth)) == set(map(tuple, layer))
    with pytest.raises(IndexError, match="STATE_ARCHIVE_DEPTH_UNAVAILABLE"):
        list(result.iter_states(failed_depth))


def test_disk_budget_receipt_distinguishes_computed_and_archived_depths():
    from multigpubfs.traversal_receipt import _archive_prefix

    report = {"status": "INCOMPLETE", "reason": "STATE_ARCHIVE_DISK_BUDGET",
              "layer_sizes": [1, 4, 6]}
    assert _archive_prefix(report, 2) == [1, 4, 6]
    report["state_archive_failed_depth"] = 2
    assert _archive_prefix(report, 1) == [1, 4]
    with pytest.raises(RuntimeError, match="STATE_ARCHIVE_TRAVERSAL_PREFIX"):
        _archive_prefix(report, 2)


def test_analytic_star_traversal_streams_exact_cycle_layers(tmp_path, monkeypatch):
    from multigpubfs.workload_geometry import StarTranspositionLayers

    start = [7, -5, 11, -13, 23, 7, 3, 8]
    generators = [list(range(len(start)))]
    for pivot, spoke in ((2, 0), (2, 1), (2, 4), (2, 6), (3, 5), (3, 7), (2, 1)):
        move = list(range(len(start)))
        move[pivot], move[spoke] = move[spoke], move[pivot]
        generators.append(move)
    graph = GraphDefinition.permutation(generators, start)
    exact = graph.exact_layers(720)
    sizes = tuple(map(len, exact))
    assert graph.exact_layer_sizes(1) == sizes
    monkeypatch.setattr(api.BfsSession, "_native_runtime", lambda *a, **k: pytest.fail("unexpected GPU probe"))

    with open_session(gpus=2, output_root=tmp_path, tune="auto") as session:
        complete = session.bfs(graph, save_all_states=True)

        clock = [0.0]
        original = StarTranspositionLayers.iter_layer_states

        def interrupt_inside_layer(self, depth):
            for index, state in enumerate(original(self, depth)):
                if depth == 2 and index == 1:
                    clock[0] = 2.0
                yield state

        monkeypatch.setattr(api.time, "perf_counter", lambda: clock[0])
        monkeypatch.setattr(StarTranspositionLayers, "iter_layer_states", interrupt_inside_layer)
        partial = session.bfs(graph, save_all_states=True, max_seconds=1)

    assert complete.bfs_completed and complete.report["backend"] == "analytic_star_transpositions"
    assert complete.report["rank_domain"] == sum(sizes) == 720
    assert complete.state_archive["completed_through_depth"] == len(sizes) - 1
    assert complete.layer_sizes == list(sizes)
    for depth, layer in enumerate(exact):
        assert set(complete.iter_states(depth)) == set(map(tuple, layer))

    assert not partial.bfs_completed and partial.report["reason"] == "TIME_LIMIT"
    assert partial.layer_sizes == list(sizes[:2])
    assert partial.state_archive["completed_through_depth"] == 1
    assert (partial.output / "states-all" / "states.bin").stat().st_size == sum(sizes[:2]) * len(start) * 8
    assert set(partial.iter_states(1)) == set(map(tuple, exact[1]))



@pytest.mark.parametrize("coordinate_kind", ["cyclic", "prime", "affine", "layout", "structural", "binary", "grouped",
                                             "sparse-prime", "colors-archive"])
def test_public_phase_catalog_passes_and_executes_the_concrete_materialized_recipe(tmp_path, monkeypatch, coordinate_kind):
    from contextlib import nullcontext

    from multigpubfs import _topspin, distributed_launch, execution_selection, gpu_memory, memory_admission
    from multigpubfs import profile_selection

    prime_span = coordinate_kind == "prime"
    layout = coordinate_kind == "layout"
    structural = coordinate_kind == "structural"
    grouped = coordinate_kind == "grouped"
    binary = coordinate_kind in ("binary", "grouped")
    sparse = coordinate_kind == "sparse-prime"
    colors_archive = coordinate_kind == "colors-archive"
    if structural:
        graph = GraphDefinition.matrix(3, 3, [([1, 1, 0, 0, 1, 0, 0, 0, 1], 2),
                                            ([1, 0, 0, 0, 1, 1, 0, 0, 1], 2)],
                                       [1, 0, 0, 0, 1, 0, 0, 0, 1])
    elif layout or binary or sparse:
        from dataclasses import replace
        from multigpubfs.affine_coordinates import AffineCoordinates
        from multigpubfs.physical_coordinates import certify_affine_basis

        moves = []
        axes = 12 if grouped else 3
        for axis in range(axes):
            matrix = [int(i == j) for i in range(axes + 1) for j in range(axes + 1)]
            matrix[(axes + 1) * axis + axes] = 1
            moves.append((matrix, 3 if sparse else 2))
        if sparse:
            # This label fixes the seed but changes a reachable coordinate.
            # The exact program must retain it, including its nonidentity M.
            reflection = [int(i == j) for i in range(4) for j in range(4)]
            reflection[0] = 2
            moves.append((reflection, 3))
        graph = GraphDefinition.matrix(axes + 1, 1, moves, [0] * axes + [1])
        original = AffineCoordinates.compile_layout

        def proposal(source, hardware, **options):
            plan = original(source, hardware, **options)
            changed = certify_affine_basis(source, ((1, 0, 0), (0, 1, 1), (0, 0, 1)))
            return replace(plan, coordinates=changed, transform=changed.transform,
                           inverse_transform=changed.inverse_transform)

        if layout:
            monkeypatch.setattr(AffineCoordinates, "compile_layout", proposal)
    elif coordinate_kind == "affine":
        graph = GraphDefinition.matrix(1, 1, [([2], 3)], [1])
    else:
        graph = (GraphDefinition.permutation([[1, 2, 0, 4, 5, 3]], list(range(6))) if prime_span else
                 GraphDefinition.permutation([[1, 2, 3, 0]], list(range(4))))
        if colors_archive:
            graph = GraphDefinition.permutation([[1, 2, 3, 0], [1, 2, 3, 0], [0, 1, 2, 3]], [3, -7, 11, 0])
    layers = graph.exact_layers(4096 if grouped else 27 if sparse else 9)
    if structural:
        codec = memory_admission.MATRIX_STRUCTURAL_COORDINATES
        features_prime = (memory_admission.BITMAP_AFFINE_ABI, codec.capability,
                          memory_admission.BITMAP_MIXED_WIDE_ABI)
        domain, certificate = 8, None
    elif binary or sparse:
        features_prime = (memory_admission.BITMAP_AFFINE_ABI, memory_admission.BITMAP_AFFINE_BINARY_ABI,
                          memory_admission.BITMAP_MIXED_WIDE_ABI)
        if sparse:
            features_prime = (memory_admission.BITMAP_AFFINE_ABI, memory_admission.BITMAP_AFFINE_SPARSE_ABI,
                              memory_admission.BITMAP_MIXED_WIDE_ABI)
        codec = next(codec for codec in memory_admission.AFFINE_COORDINATES if codec.worker_value == "matrix")
        domain, certificate = (4096 if grouped else 27 if sparse else 8), None
        if grouped:
            features_prime += ("bitmap_dense_xor_pull_v1", "bitmap_dense_xor_grouped_pull_v1")
    elif layout:
        features_prime = (memory_admission.BITMAP_AFFINE_ABI, memory_admission.BITMAP_AFFINE_LAYOUT_ABI,
                          memory_admission.BITMAP_MIXED_WIDE_ABI)
        codec = next(codec for codec in memory_admission.AFFINE_LAYOUT_COORDINATES if codec.worker_value == "matrix")
        domain, certificate = 8, None
    elif coordinate_kind == "affine":
        features_prime = (memory_admission.BITMAP_AFFINE_ABI, memory_admission.BITMAP_MIXED_WIDE_ABI)
        codec = next(codec for codec in memory_admission.AFFINE_COORDINATES if codec.worker_value == "matrix")
        domain = 3
        certificate = dict(prime=3, origin=[1], pivot_columns=[0], basis=[[1]], move_linear=[[[2]]],
                           move_deltas=[[1]], domain=3, adapter="matrix-left-gx",
                           domain_kind="invariant-affine-hull", full_reachable_orbit_certified=False)
    elif prime_span:
        features_prime = (memory_admission.BITMAP_PRIME_PHASE_ABI,)
        codec = memory_admission.PRIME_PHASE_COORDINATES
        domain = 3
        certificate = dict(prime=3, rank=1, component_indices=[0, 1], pivot_columns=[0], basis=[[1, 1]],
                           move_deltas=[[1]], domain=3, full_reachable_orbit_certified=True)
    else:
        features_prime = (memory_admission.BITMAP_MIXED_WIDE_ABI,) if colors_archive else ()
        codec, domain, certificate = memory_admission.CYCLIC_PHASE_COORDINATES, 4, None
    generic = memory_admission.TraversalMemory("segmented24", "batch", "HASH", {})
    features = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        memory_admission.BITMAP_CYCLIC_PHASE_ABI, "segmented_packet_transport_v1",
        "bitmap_dense_product_rank_v1", "bitmap_dense_mixed_rank_v1", memory_admission.DENSE_COLOR_ABI,
        *features_prime,
    ), True)
    if colors_archive:
        features.update(dict.fromkeys((memory_admission.DENSE_COLOR_ARCHIVE_ABI,
                                       "bitmap_dense_product_archive_v1", "graph_save_all_states_v1",
                                       "graph_profile_state_archive_v1"), True))
    selected = (f"{codec.candidate}_binary_pull_grouped" if grouped else
                f"{codec.candidate}_binary" if binary else
                f"{codec.candidate}_sparse" if sparse else
                f"{codec.candidate}_colors" if colors_archive else f"{codec.candidate}_materialized")
    inventory = [dict(device=rank, free_bytes=8 << 30, physical_free_bytes=8 << 30,
                      additional_reserve_bytes=0, cold_additional_reserve_bytes=0) for rank in range(2)]
    executed = []
    requests = []
    requested_recipe = {}
    prepare = memory_admission.preliminary_traversal_candidates

    def preliminary(request, load_inventory):
        prepared = prepare(request, load_inventory)
        requests.append(prepared.request)
        return prepared

    def launch(actual, output, *, _native_env, **options):
        if options.get("_prepare_execution_env"):
            return _native_env
        executed.append(_native_env)
        output.mkdir()
        (output / "states.json").write_text(json.dumps({"current": sorted(layers[-1])}))
        ranks = [dict(bitmap_domain=domain, bitmap_coordinate_codec=codec.receipt_codec,
                      bitmap_logical_owner=rank, bitmap_owner_rows=domain // 2 + (rank < domain % 2),
                      bitmap_storage_bits_per_state=2 if colors_archive else 3,
                      bitmap_storage_bytes=(8 * ((domain // 2 + (rank < domain % 2) + 31) // 32)
                                            if colors_archive else
                                            24 * ((domain // 2 + (rank < domain % 2) + 63) // 64)))
                 for rank in range(2)]
        proof = requested_recipe.get("coordinate_certificate", certificate)
        if proof is not None:
            for rank in ranks:
                rank[codec.certificate_field] = proof
        if binary or sparse or colors_archive:
            operator = memory_admission.AFFINE_SPARSE_GENERATION if sparse else memory_admission.AFFINE_BINARY_GENERATION
            for owner, rank in enumerate(ranks):
                rank.update(exact_exchange=True, resident_codec="dense-ranked-v1", bitmap_frontier="dense",
                            bitmap_owner_page=0, product_route_generators=actual.generator_count,
                            frontier_tile_index={"prefix_layout": "flat", "capacity_tiles": 0},
                            frontier_workspace_bytes=16,
                            packet_transport=dict(
                                protocol="nccl_compact_credit_v2", wire_record_bytes_per_row=4,
                                wire_state_bytes_per_row=0, destination_local_rank_bytes=4,
                                destination_rank_logical_owner=owner, tx_exchange_slots=3, rx_exchange_slots=3,
                                producer_slots=2, producer_rows=512, tx_pack_stream_separate=True,
                                rx_unpack_stream_separate=True, adjacent_rank_action=False,
                                product_rank_action=True, mixed_rank_action=sparse or colors_archive,
                                rank_prefilter_policy="off", rank_prefilter_enabled=False))
                if binary or sparse:
                    rank[operator.receipt_field] = requested_recipe["generation_operator"]["certificate"]
                if grouped:
                    rank.update(dense_pull_layers=2, dense_first_pull_depth=1, dense_pull_action="xor",
                                dense_pull_exchange="all_gather", dense_pull_peer_planes_per_rank=1,
                                dense_pull_exchange_workspace_bytes_per_rank=domain // 8,
                                dense_xor_pull_grouping=list(requested_recipe["xor_pull_grouping"]),
                                dense_xor_pull_grouped_active=True)
        report = dict(status="COMPLETE", reason="FRONTIER_EXHAUSTED", layer_sizes=list(map(len, layers)),
                      graph_digest=actual.digest(), world=2, segment_memory_by_rank=ranks)
        if colors_archive:
            from hashlib import sha256
            from types import SimpleNamespace
            from multigpubfs.traversal_receipt import write_analytic_state_archive, write_state_archive

            assert options["save_all_states"] is True
            archive_layout = memory_admission.dense_archive_layout(
                actual.state_elements, [rank["bitmap_owner_rows"] for rank in ranks])
            locators = []
            for owner, rank in enumerate(ranks):
                rank["dense_archive"] = archive_layout[owner]
                # Exercise the ordinary on-disk signed-state output contract.
                # This fake launcher makes no claim about GPU ownership/timing.
                part = [sorted(layer)[owner::2] for layer in layers]
                directory = output / f"rank-{owner}"
                directory.mkdir()
                orbit = SimpleNamespace(iter_layer_states=lambda depth, part=part: iter(part[depth]))
                locator, *_ = write_analytic_state_archive(
                    directory, actual, orbit, list(map(len, part)), None, count_complete=True, sample_limit=32)
                path = Path(locator["path"])
                manifest = json.loads(path.read_text())
                manifest.update(rank=owner, world=2)
                raw = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
                path.write_bytes(raw)
                locators.append(dict(locator, **manifest, manifest_sha256=sha256(raw).hexdigest()))
            write_state_archive(output, report, locators)
        return report

    def choose(_graph, candidates, _preset, _end, _probe, **options):
        assert requests[-1].deadline == _end
        assert requests[-1].graph.digest() == _graph.digest()
        assert requests[-1].inventory == inventory
        assert requests[-1].world == 2 and requests[-1].same_host
        assert requests[-1].output is (memory_admission.TraversalOutput.STATE_ARCHIVE if colors_archive
                                      else memory_admission.TraversalOutput.LAYER_COUNTS)
        recipes = options["dense_recipes"]
        expected_codecs = ((next(c for c in memory_admission.AFFINE_COORDINATES if c.worker_value == "matrix"), codec)
                           if layout or structural else
                           (memory_admission.CYCLIC_PHASE_COORDINATES, memory_admission.PRIME_PHASE_COORDINATES)
                           if prime_span else (codec,))
        expected = {key for key, recipe in memory_admission.DENSE_COORDINATE_RECIPES.items()
                    if recipe.coordinates in expected_codecs
                    and recipe.route_geometry == "requested"
                    and recipe.owner_layout == "cyclic"  # This inventory has no mixed-interval ABI.
                    and (recipe.operator is None or features.get(recipe.operator.capability) is True)
                    # A legacy decoder can choose delta internally, but
                    # cannot promise a particular lowering on request.
                    and (recipe.operator not in (memory_admission.AFFINE_BINARY_DELTA_GENERATION,
                                                memory_admission.AFFINE_SPARSE_DELTA_GENERATION)
                         or features.get(memory_admission.BITMAP_AFFINE_DELTA_ABI) is True)
                    and (grouped or recipe.expansion == "push")}
        assert set(recipes) == expected
        assert recipes[selected]["generation"] == ("direct" if binary or sparse or colors_archive else "materialized")
        assert recipes[codec.candidate]["generation"] == "direct"
        if certificate is not None:
            assert recipes[selected]["coordinate_certificate"] == certificate
        assert selected in candidates
        requested_recipe.update(recipes[selected])
        if sparse:
            program = requested_recipe["generation_operator"]["certificate"]
            proof = requested_recipe["coordinate_certificate"]
            assert program["mode"] == "prime-delta-rows-v1" and program["original_generators"] == 4
            assert program["prime"] == 3 and program["rank_digits"] == 3
            assert proof["move_deltas"][-1] == [0, 0, 0]
            assert proof["move_linear"][-1] == [[2, 0, 0], [0, 1, 0], [0, 0, 1]]
        decision = dict(status="ADMISSION_ONLY_UNVERIFIED", speed_status="UNVERIFIED", selected=selected)
        if grouped:
            decision["coordinate_pull_comparisons"] = {
                selected: {"control": memory_admission.DENSE_COORDINATE_PULL_CONTROLS[selected]}}
        if layout:
            # The selector's measurement policy has independent cases. This
            # fixture supplies a chosen control to exercise only public dispatch
            # and actual production receipt consumption, with no speed claim.
            decision["coordinate_layout_comparisons"] = {
                selected: {"control": memory_admission.DENSE_LAYOUT_CONTROLS[selected]}}
        return selected, decision

    # Disable the separate analytic answer path, so this observes the actual
    # public recipe -> preflight -> selector -> launch boundary.
    monkeypatch.setenv("MGBFS_DENSE_CYCLIC_PHASE", "auto")
    monkeypatch.setattr(api, "native_runtime", lambda *_a, **_k: ("native", {}))
    monkeypatch.setattr(api, "run_graph", launch)
    monkeypatch.setattr(api.BfsSession, "_live_inventory", lambda *_a: inventory)
    monkeypatch.setattr(api.BfsSession, "_memory_policy", lambda *_a, **_k: (generic, features))
    monkeypatch.setattr(memory_admission, "automatic_dense", lambda *_a, **_k: (None, None))
    monkeypatch.setattr(memory_admission, "preliminary_traversal_candidates", preliminary)
    monkeypatch.setattr(profile_selection, "registry_source", lambda *_: None)
    monkeypatch.setattr(distributed_launch, "preflight_execution_candidates",
                        lambda _g, _n, plan, *_a, **_k: (dict.fromkeys(plan, True), {}))
    monkeypatch.setattr(execution_selection, "choose_execution", choose)
    monkeypatch.setattr(_topspin, "dihedral_request", lambda *_: None)
    monkeypatch.setattr(_topspin, "rotation_execution_candidates", lambda *_: {})
    monkeypatch.setattr(gpu_memory, "sample_local_peak", lambda *_: nullcontext({}))
    with open_session(devices=(0, 1), output_root=tmp_path) as session:
        # Exercise the inherited, finite caller deadline through the real catalog.
        result = session.bfs(graph, save_all_states=colors_archive, max_seconds=30)
    assert len(executed) == 1
    assert executed[0][codec.environment] == codec.worker_value
    assert executed[0]["MGBFS_DENSE_PRODUCT_RANK"] == ("1" if binary or sparse or colors_archive else "0")
    if binary:
        assert executed[0][memory_admission.DENSE_AFFINE_BINARY_ENV] == "1"
    if sparse:
        assert executed[0][memory_admission.DENSE_AFFINE_SPARSE_ENV] == "1"
        assert sum(map(len, layers)) == domain == 27
    if grouped:
        assert executed[0]["MGBFS_DENSE_XOR_PULL_GROUPED"] == "1"
    if layout:
        assert json.loads(executed[0][memory_admission.DENSE_AFFINE_LAYOUT_ENV])["owner_axes"] == [0]
    evidence = result.report["execution_selection"]
    assert evidence["dense_plan_recipes"][selected]["generation"] == (
        "direct" if binary or sparse or colors_archive else "materialized")
    assert evidence["production_cyclic_phase_rank_confirmed"] is True
    assert evidence.get("production_direct_rank_confirmed") is (True if binary or sparse or colors_archive else None)
    assert evidence["speed_status"] == "UNVERIFIED"
    if colors_archive:
        from copy import deepcopy

        assert executed[0][memory_admission.DENSE_COLOR_BITS_ENV] == "2"
        assert evidence["requested_result_contract"] == "STATE_ARCHIVE"
        assert evidence["production_dense_color_confirmed"] is True
        assert evidence["production_archive_prefix_confirmed"] is True
        assert graph.generator_count == 3
        assert all(rank["product_route_generators"] == 3 for rank in result.report["segment_memory_by_rank"])
        for depth, layer in enumerate(layers):
            assert set(result.iter_states(depth)) == set(map(tuple, layer))
        for fault in ("missing-allocation", "wrong-scratch", "wrong-width", "missing-archive", "short-archive"):
            changed, selection = deepcopy(result.report), deepcopy(evidence)
            # An archive request must be proved even when no timed archive pilot
            # was available; it must never inherit a layer-count-only profile.
            selection.pop("pilot_result_contract", None)
            if fault == "missing-allocation":
                changed["segment_memory_by_rank"][-1].pop("dense_archive")
            elif fault == "wrong-scratch":
                changed["segment_memory_by_rank"][-1]["dense_archive"]["scratch_bytes"] -= 1
            elif fault == "wrong-width":
                changed["segment_memory_by_rank"][-1]["dense_archive"]["state_elements"] += 1
            elif fault == "missing-archive":
                changed.pop("state_archive")
            else:
                changed["state_archive"]["layer_sizes"].pop()
            assert not execution_selection.confirms_execution(selection, changed), fault
            assert selection["production_archive_prefix_confirmed"] is False
    certificate = requested_recipe.get("coordinate_certificate", certificate)
    if certificate is not None:
        from copy import deepcopy

        # Every certificate item is consumed at the production boundary, rather
        # than treating the codec marker or a declared p^r as sufficient proof.
        for field in certificate:
            changed = deepcopy(result.report)
            altered = changed["segment_memory_by_rank"][-1][codec.certificate_field]
            altered.pop(field)
            selection = deepcopy(evidence)
            assert not execution_selection.confirms_execution(selection, changed), field
            assert selection["production_cyclic_phase_rank_confirmed"] is False
        changed = deepcopy(result.report)
        changed["segment_memory_by_rank"][-1][codec.certificate_field]["prime"] = True
        assert not execution_selection.confirms_execution(deepcopy(evidence), changed)
    if sparse:
        from copy import deepcopy

        changed = deepcopy(result.report)
        changed["segment_memory_by_rank"][-1].pop(memory_admission.AFFINE_SPARSE_GENERATION.receipt_field)
        selection = deepcopy(evidence)
        assert not execution_selection.confirms_execution(selection, changed)
        assert selection["production_cyclic_phase_rank_confirmed"] is False


@pytest.mark.parametrize("analysis", ["xor-components", "xor-elimination", "path-scan", "path-histogram"])
@pytest.mark.parametrize("consumer", ["public", "prefix"])
def test_analytic_discovery_expiry_never_substitutes_a_native_plan(tmp_path, monkeypatch, analysis, consumer):
    from contextlib import nullcontext

    from multigpubfs import (execution_selection, gpu_memory, memory_admission, permutation_coordinates,
                             profile_selection, workload_geometry)

    xor = analysis.startswith("xor-")
    graph = (GraphDefinition.permutation([[1, 0, 3, 2, 4, 5], [1, 0, 2, 3, 5, 4]], list(range(6)))
             if xor else GraphDefinition.permutation(
                 [[1, 0, 2, 3], [0, 2, 1, 3], [0, 1, 3, 2]], [0, 1, 0, 2],
             ))
    baseline = memory_admission.TraversalMemory("segmented24", "batch", "EXACT_BASELINE", {})
    clock = [100.0]
    target, name = {
        "xor-components": (permutation_coordinates, "position_components"),
        "xor-elimination": (permutation_coordinates.XorOrbit, "_compile_masks"),
        "path-scan": (workload_geometry, "_transposition_geometry"),
        "path-histogram": (workload_geometry, "_interleaved_suffix_histograms"),
    }[analysis]
    original = getattr(target, name)
    entered = []

    def timed(*args, check=None, **options):
        # Enter the real helper and expire at its second inner checkpoint;
        # replacing the compiler itself would miss a dropped callback.
        assert check is not None
        entered.append(analysis)
        calls = 0

        def expire():
            nonlocal calls
            calls += 1
            if calls == 2:
                clock[0] += 111.0
            check()

        return original(*args, check=expire, **options)

    monkeypatch.setattr(target, name, staticmethod(timed) if isinstance(target, type) else timed)

    def launch(actual, output, **options):
        pytest.fail("discovery timeout must not launch a different backend")

    monkeypatch.setattr(api.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(api.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(execution_selection, "monotonic", lambda: clock[0])
    if consumer == "prefix":
        reference = execution_selection._cpu_prefix(graph, 210.0)
        assert reference == {"layer_sizes": [1], "checked_edges": 0, "stop": "TIME_LIMIT"}
    else:
        monkeypatch.setattr(api.BfsSession, "_native_runtime", lambda self: ("native", {}))
        monkeypatch.setattr(api.BfsSession, "_native_devices", lambda *_: (0,))
        monkeypatch.setattr(api.BfsSession, "_memory_policy", lambda *_a, **_k: (baseline, {}))
        monkeypatch.setattr(profile_selection, "registry_source", lambda *_: None)
        monkeypatch.setattr(gpu_memory, "sample_local_peak", lambda *_a, **_k: nullcontext({}))
        monkeypatch.setattr(memory_admission, "preliminary_traversal_candidates",
                            lambda *_a, **_k: pytest.fail("discovery deadline was renewed"))
        monkeypatch.setattr(api, "run_graph", launch)
        with open_session(devices=(0,), output_root=tmp_path) as session:
            with pytest.raises(TimeoutError, match="STARTUP_BUDGET_EXHAUSTED"):
                session.traverse(graph, max_seconds=1)
    assert entered == [analysis]
    if xor:
        assert "_xor_orbit" not in graph.__dict__  # Interrupted discovery is not a negative certificate.


@pytest.mark.parametrize("second_stop", ["shallower", "retired_preseed"])
def test_maxmemory_restarts_from_seed_and_publishes_only_the_best_committed_output(tmp_path, second_stop):
    from dataclasses import replace
    from multigpubfs.capacity_recovery import capacity_stop, local_recovery, check_overlap
    from multigpubfs.memory_admission import TraversalArm, TraversalMemory, WorkerPlan

    base = TraversalMemory("segmented24", "batch", "default", {})
    hybrid = replace(base, workers=WorkerPlan(hash_index_host_bytes="1000000"))
    arms = dict(current=TraversalArm(base, "balanced"),
                filter_only=TraversalArm(replace(base, reason="filter"), "balanced"),
                hash_index_hybrid=TraversalArm(hybrid, "maxmemory"),
                hash_index_mapped=TraversalArm(replace(hybrid, workers=replace(
                    hybrid.workers, hash_index_vram_bytes="0")), "maxmemory"))
    evidence = {"selected": "current", "status": "MEASURED", "speed_status": "VERIFIED"}
    output = tmp_path / "out"
    output.mkdir()
    (output / "states.json").write_text("original")
    stop = dict(status="INCOMPLETE", reason="RESOURCE_10", graph_digest="g", layer_sizes=[1, 8, 17],
                segment_memory_by_rank=[dict(resource_detail=dict(completed_depth=2, reason="segment_budget"))])
    assert capacity_stop(stop) == "SEGMENT_MEMORY_BUDGET"
    for native_reason, expected in {
        "descriptor_budget": "DESCRIPTOR_MEMORY_BUDGET",
        "descriptor_cuda_allocation": "DESCRIPTOR_CUDA_ALLOCATION",
        "cuda_allocation": "SEGMENT_CUDA_ALLOCATION",
        "hash_directory_budget": "DESCRIPTOR_MEMORY_BUDGET",
        "hash_directory_growth_budget": "DESCRIPTOR_MEMORY_BUDGET",
        "hash_view_budget": "DESCRIPTOR_MEMORY_BUDGET",
        "hash_directory_budget_cuda_allocation": "DESCRIPTOR_CUDA_ALLOCATION",
        "hash_directory_growth_budget_cuda_allocation": "DESCRIPTOR_CUDA_ALLOCATION",
        "hash_view_budget_cuda_allocation": "DESCRIPTOR_CUDA_ALLOCATION",
        "hash_view_cuda_allocation": None,
        "user_capacity": None,
    }.items():
        detail = dict(reason=native_reason, completed_depth=2)
        limited = dict(stop, segment_memory_by_rank=[dict(resource_detail=detail)])
        assert capacity_stop(limited) == expected
        assert capacity_stop(dict(limited, layer_sizes=[1, 8])) is None
        assert capacity_stop(dict(limited, reason="CANCELLED")) is None
    for reason in ("TIME_LIMIT", "CANCELLED", "STATE_ARCHIVE_LAYER", "STATE_ARCHIVE_DISK_BUDGET"):
        assert capacity_stop(dict(stop, reason=reason)) is None
    calls = []

    def launch(arm, target, seconds):
        calls.append(arm)
        assert (output / "states.json").read_text() == "original"
        target.mkdir()
        (target / "states.json").write_text(str(len(calls)))
        if arm == arms["hash_index_hybrid"]:
            if second_stop == "retired_preseed":
                from multigpubfs.process_control import NativeGraphAdmissionError
                failure = NativeGraphAdmissionError("live pressure changed", "SEGMENTED_NO_CAPACITY")
                failure.drained_rank_output = target.absolute()
                raise failure
            return dict(stop, layer_sizes=[1], segment_memory_by_rank=[
                dict(resource_detail=dict(completed_depth=0, reason="hash_lookup_series_limit"))])
        return dict(stop, status="COMPLETE", reason="FRONTIER_EXHAUSTED", layer_sizes=[1, 8, 17, 5])

    admissions = []

    def readmit(key, arm, quota, best):
        admissions.append(key)
        return True, None

    result, plan = local_recovery(output, stop, evidence, arms, dict.fromkeys(arms, True), launch,
                                  deadline=None, save_all_states=False, readmit=readmit)
    assert admissions == ["hash_index_hybrid", "hash_index_mapped"]
    if second_stop == "retired_preseed":
        assert result["capacity_recovery"]["attempts"][1]["status"] == "REFUSED"
    assert calls == [arms["hash_index_hybrid"], arms["hash_index_mapped"]]
    assert plan["selected"] == "hash_index_mapped" and plan["speed_status"] == "UNVERIFIED"
    assert result["capacity_recovery"]["status"] == "COMPLETE"
    assert result["capacity_recovery"]["selected"] == "hash_index_mapped"
    assert (output / "states.json").read_text() == "2"
    with pytest.raises(RuntimeError, match="PREFIX_MISMATCH"):
        check_overlap(stop, dict(stop, layer_sizes=[1, 9, 17]))


@pytest.mark.parametrize("mode", ["complete", "directory-growth", "readmission-refused", "registry-refused", "timeout"])
def test_registry_counts_replans_only_after_committed_hash_pressure(tmp_path, monkeypatch, mode):
    from multigpubfs import _topspin, distributed_launch, memory_admission, profile_selection

    graph = GraphDefinition.permutation([[1, 0, 2], [1, 2, 0]], [0, 1, 2])
    memory = memory_admission.TraversalMemory("segmented24", "batch", "HASH", {})
    recipe = profile_selection.RegistryRecipe(memory, {"MGBFS_SEGMENT_QUEUE_CAP": "512"}, {}, "maxmemory", {})
    monkeypatch.setattr(api, "native_runtime", lambda *_a, **_k: ("native", {}))
    monkeypatch.setattr(api, "_require_memory_backend", lambda *_: {})
    monkeypatch.setattr(api.BfsSession, "_memory_policy", lambda *_a, **_k: (memory, {}))
    monkeypatch.setattr(memory_admission, "automatic_dense", lambda *_a, **_k: (None, None))
    monkeypatch.setattr(_topspin, "dihedral_request", lambda *_: None)
    monkeypatch.setattr(profile_selection, "registry_source", lambda *_: {"source": "fixture"})
    monkeypatch.setattr(profile_selection, "select_registry_recipe",
                        lambda *_a, **_k: (recipe, dict(status="LIVE_ADMITTED_REGISTRY_PROFILE")))
    launched, admissions = [], []

    def inventory(*_):
        return [dict(device=0, free_bytes=(6 if launched else 8) << 30, physical_free_bytes=8 << 30,
                     cold_additional_reserve_bytes=0, additional_reserve_bytes=0)]

    def admit(_graph, _native, arms, live, _end, **options):
        admissions.append(live[0]["free_bytes"])
        if not launched:
            return {key: key == "capacity_default" for key in arms}, {}
        key = "hash_capacity_geometry"
        assert list(arms) == [key] and options["geometry_by_arm"] == {key: (2, 16)}
        arms[key]()
        return {key: mode != "readmission-refused"}, {key: {"reason": "NO_HEADROOM"}}

    def run_graph(actual, output, **options):
        if options.get("_prepare_execution_env"):
            return options["_native_env"]
        launched.append(options)
        if mode == "registry-refused":
            raise profile_selection.RegistryAdmissionRefused("RECIPE_VRAM_PRESSURE")
        output.mkdir()
        layers = actual.exact_layers(6)
        initial = len(launched) == 1
        if initial:
            assert options["_registry_recipe"] is recipe
            layers = layers[:2]
        else:
            assert options["_registry_recipe"] is None and options["autotune"] is False
            assert (options["shards"], options["_batch"], options["queue_capacity"]) == (2, 16, 128)
            assert 0 < options["max_seconds"] < 60
        (output / "states.json").write_text(json.dumps({"current": sorted(layers[-1])}))
        resource = "hash_directory_growth_budget" if mode == "directory-growth" else "segment_budget"
        return dict(graph_digest=actual.digest(), world=1, layer_sizes=list(map(len, layers)),
                    status="INCOMPLETE" if initial else "COMPLETE",
                    reason=("TIME_LIMIT" if mode == "timeout" else "RESOURCE_10") if initial else "FRONTIER_EXHAUSTED",
                    rank_plans=[dict(shards=4 if initial else 2, batch=32 if initial else 16)],
                    segment_memory_by_rank=[dict(rank=0, admitted_batch=32 if initial else 16,
                        actual_queue_capacity=256 if initial else 128, queues_allocated_bytes=32768 if initial else 8192,
                        resource_detail=dict(reason=resource, completed_depth=1) if initial else None)])

    monkeypatch.setattr(api.BfsSession, "_live_inventory", inventory)
    monkeypatch.setattr(api, "run_graph", run_graph)
    monkeypatch.setattr(distributed_launch, "preflight_execution_candidates", admit)
    with open_session(devices=(0,), output_root=tmp_path, profile_registry="fixture") as session:
        if mode == "registry-refused":
            with pytest.raises(profile_selection.RegistryAdmissionRefused, match="RECIPE_VRAM_PRESSURE"):
                session.bfs(graph, preset="maxmemory", max_seconds=60)
            assert len(launched) == 1
            return
        result = session.bfs(graph, preset="maxmemory", max_seconds=60)
    if mode == "timeout":
        assert len(launched) == 1 and "capacity_recovery" not in result.report
        return
    recovery = result.report["capacity_recovery"]
    assert admissions == [8 << 30, 6 << 30]
    assert [row["candidate"] for row in recovery["attempts"]] == ["registry_counts", "hash_capacity_geometry"]
    if mode == "directory-growth":
        assert recovery["attempts"][0]["capacity_stop"] == "DESCRIPTOR_MEMORY_BUDGET"
        assert recovery["attempts"][0]["completed_depth"] == 1
    assert result.report["session_policy"]["profile_registry"]["runtime_geometry"] == "UNVERIFIED"
    if mode == "readmission-refused":
        assert len(launched) == 1 and recovery["selected"] == "registry_counts"
        assert recovery["attempts"][1]["reason"] == "NO_HEADROOM"
    else:
        assert result.bfs_completed and result.layer_sizes == list(map(len, graph.exact_layers(6)))
        assert len(launched) == 2 and recovery["selected"] == "hash_capacity_geometry"


def test_recovery_uses_geometry_from_shallower_hash_retry(tmp_path):
    from multigpubfs.capacity_recovery import local_recovery
    from multigpubfs.memory_admission import TraversalArm, TraversalMemory

    arms = dict(current=TraversalArm(TraversalMemory("permutation_bitmap", "batch", "first", {}), "balanced"),
                hash_index_mapped=TraversalArm(TraversalMemory("segmented24", "batch", "retry", {}), "maxmemory"))
    output = tmp_path / "out"
    output.mkdir()
    first = dict(status="INCOMPLETE", reason="RESOURCE_10", world=1, graph_digest="g", layer_sizes=[1, 4, 2],
                 segment_memory_by_rank=[dict(resource_detail=dict(completed_depth=2, reason="segment_budget"))])
    admissions = []

    def readmit(key, arm, quota, best):
        admissions.append(key)
        return True, None

    def launch(arm, folder, seconds):
        folder.mkdir()
        if len(admissions) == 1:
            return dict(first, layer_sizes=[1, 4], rank_plans=[dict(shards=4, batch=128)],
                        segment_memory_by_rank=[dict(rank=0, queues_allocated_bytes=65536, admitted_batch=32,
                            actual_queue_capacity=256, resource_detail=dict(reason="segment_budget", completed_depth=1))])
        assert arm.memory.launch_options == dict(shards=2, _batch=16, queue_capacity=128)
        return dict(status="COMPLETE", world=1, graph_digest="g", layer_sizes=[1, 4, 2, 1])

    result, plan = local_recovery(output, first, {"selected": "current"}, arms, dict.fromkeys(arms, True),
                                  launch, deadline=None, save_all_states=False, generators=4, readmit=readmit)
    assert admissions == ["hash_index_mapped", "hash_capacity_geometry"]
    assert result["status"] == "COMPLETE" and plan["selected"] == admissions[-1]
    assert result["capacity_recovery"]["workspace"]["observed_on"] == admissions[0]


def test_hash_workspace_proposal_reduces_constrained_queues_without_growing_peers():
    from multigpubfs.capacity_recovery import smaller_hash_geometry
    from multigpubfs.memory_admission import TraversalArm, TraversalMemory

    arm = TraversalArm(TraversalMemory("segmented24", "batch", "HASH",
                                      {"shards": 4, "_batch": 128, "queue_capacity": 2048}),
                       "maxmemory")
    rows = [dict(rank=i, queues_allocated_bytes=65536, admitted_batch=40 - 8 * i,
                 actual_queue_capacity=512 - 256 * i) for i in range(2)]
    report = dict(world=2, status="INCOMPLETE", reason="RESOURCE_10", layer_sizes=[1, 4],
                  rank_plans=[dict(shards=4, batch=128)] * 2, segment_memory_by_rank=rows)
    rows[0]["resource_detail"] = dict(reason="segment_budget", completed_depth=1)
    smaller, proof = smaller_hash_geometry(report, arm, 4, {})
    assert proof["minimum_observed"] == dict(shards=4, batch=32, queue_capacity=256)
    assert smaller.memory.launch_options == dict(shards=2, _batch=16, queue_capacity=128)
    assert arm.memory.launch_options["queue_capacity"] == 2048
    assert smaller_hash_geometry(report, arm, 4, {"MGBFS_SEGMENT_QUEUE_CAP": "256"})[0] is None
    # Rank 1 has room but cannot shrink further. Rank 0 hit its segment
    # budget and can still release half of its queue rows.
    smaller, proof = smaller_hash_geometry(report, arm, 256, {})
    assert proof["constrained_ranks"] == [0] and proof["previous_queue_rows_by_rank"] == [512, 256]
    assert smaller.memory.launch_options == dict(shards=2, _batch=1, queue_capacity=256)
    rows[1]["resource_detail"] = rows[0]["resource_detail"]
    assert smaller_hash_geometry(report, arm, 256, {})[0] is None
    del rows[1]["resource_detail"]
    assert smaller_hash_geometry(report, arm, 257, {})[0] is None
    assert smaller_hash_geometry(dict(report, rank_plans=[]), arm, 4, {})[0] is None
    assert smaller_hash_geometry(dict(report, reason="TIME_LIMIT"), arm, 4, {})[0] is None
    rows[0]["resource_detail"]["reason"] = "hash_lookup_series_limit"
    assert smaller_hash_geometry(report, arm, 4, {})[0] is None


def test_recovery_distinguishes_bitmap_route_allocations_without_repeating_aliases():
    from dataclasses import replace
    from multigpubfs.capacity_recovery import recovery_candidates
    from multigpubfs.memory_admission import TraversalArm, TraversalMemory, WorkerPlan

    def bitmap(preset="maxmemory", **options):
        return TraversalArm(TraversalMemory("permutation_bitmap", "batch", "default", options),
                            preset, 1 << 22)

    arms = dict(original=bitmap(), alias=bitmap(), different_policy=bitmap("balanced"),
                capped=bitmap(queue_capacity=256), same_cap=bitmap(queue_capacity=256),
                batched=bitmap(_batch=512), sharded=bitmap(shards=2))
    admitted = dict.fromkeys(arms, True)
    assert recovery_candidates("original", arms, admitted, {}) == [
        "different_policy", "capped", "batched", "sharded"]
    admitted["capped"] = False
    assert recovery_candidates("original", arms, admitted, {}) == [
        "different_policy", "same_cap", "batched", "sharded"]

    def placement(**worker):
        memory = replace(arms["original"].memory, workers=WorkerPlan(**worker))
        return replace(arms["original"], memory=memory)

    variants = dict(original=arms["original"], auto=placement(dense_prefix="auto"),
                    grouped=placement(dense_prefix="grouped"), grouped_alias=placement(dense_prefix="grouped"),
                    interval=placement(dense_mixed_interval="1"), compact=bitmap(transport="compact"))
    assert recovery_candidates("original", variants, dict.fromkeys(variants, True), {}) == [
        "grouped", "interval", "compact"]


def test_series_limit_tries_a_different_lookup_before_relocating_the_same_index():
    from dataclasses import replace
    from multigpubfs.capacity_recovery import recovery_candidates
    from multigpubfs.memory_admission import TraversalArm, TraversalMemory, WorkerPlan

    base = TraversalMemory("segmented24", "batch", "default", {})
    mapped = replace(base, workers=WorkerPlan(hash_index_host_bytes="1000000"))
    arms = dict(capacity_default=TraversalArm(base, "maxmemory"),
                hash_index_mapped=TraversalArm(mapped, "maxmemory"),
                hash_dedup_alternate=TraversalArm(replace(base, strategy="warp"), "maxmemory"))
    args = "capacity_default", arms, dict.fromkeys(arms, True), {}
    assert recovery_candidates(*args, stop="HASH_SERIES_LIMIT") == [
        "hash_dedup_alternate", "hash_index_mapped"]
    assert recovery_candidates(*args, stop="SEGMENT_MEMORY_BUDGET")[0] == "hash_index_mapped"
    args[-1]["attempts"] = [dict(candidate="hash_index_mapped", external_trial=2,
                                 last_depth=15, capacity_stop="SEGMENT_MEMORY_BUDGET")]
    assert recovery_candidates(*args, stop="SEGMENT_MEMORY_BUDGET")[0] == "hash_index_mapped"


def test_local_archive_retry_reserves_existing_bytes_and_never_replaces_a_sealed_prefix_with_counts(tmp_path):
    from dataclasses import replace
    from multigpubfs.capacity_recovery import local_recovery
    from multigpubfs.host_memory import STATE_ARCHIVE_DISK_ENV, archive_finalization_reserve
    from multigpubfs.memory_admission import TraversalArm, TraversalMemory, WorkerPlan

    output = tmp_path / "original"
    output.mkdir()
    (output / "states.bin").write_bytes(b"sealed")
    base = TraversalMemory("segmented24", "batch", "base", {})
    mapped = replace(base, workers=WorkerPlan(hash_index_host_bytes="10000", hash_index_vram_bytes="0"))
    arms = dict(current=TraversalArm(base, "balanced"), hash_index_mapped=TraversalArm(mapped, "maxmemory"))
    held = [dict(states=dict(bytes=32), layers=dict(bytes=101)), dict(states=dict(bytes=64), layers=dict(bytes=102))]
    original = dict(status="INCOMPLETE", reason="RESOURCE_10", layer_sizes=[1, 2], world=2,
                    state_archive=dict(layer_sizes=[1, 2], state_width=4, rows=3, ranks=held),
                    segment_memory_by_rank=[dict(resource_detail=dict(completed_depth=1, reason="segment_budget"))])
    reserve = archive_finalization_reserve(4)
    calls = []

    def interrupted(arm, trial, remaining, *, archive_budget):
        calls.append(archive_budget)
        trial.mkdir()
        return dict(original, reason="STATE_ARCHIVE_LAYER", layer_sizes=[1, 2, 1])

    for extra, reason in [(300, "ARCHIVE_RESTART_BUDGET_UNAVAILABLE"), (3000, "ARCHIVE_RESTART_UNSEALED")]:
        result, _ = local_recovery(output, dict(original), {"selected": "current"}, arms,
                                   dict.fromkeys(arms, True), interrupted, deadline=None, save_all_states=True,
                                   archive_env={STATE_ARCHIVE_DISK_ENV: str(reserve + extra)})
        assert result["capacity_recovery"]["blocked"] == reason
        if extra == 300:
            original_attempt, rejected = result["capacity_recovery"]["attempts"]
            assert original_attempt["completed_depth"] == 1
            assert rejected == dict(candidate="hash_index_mapped", status="NOT_ADMITTED", reason=reason)
        assert result["layer_sizes"] == [1, 2]
        assert (output / "states.bin").read_bytes() == b"sealed"
    assert calls == [reserve + 3000 - 166]


def test_external_retry_charges_retained_files_once():
    from types import SimpleNamespace
    from multigpubfs.capacity_recovery import ExternalArchiveRecovery

    volumes = [dict(identity=["shared"], free=29_900_000_000, limit=None) for _ in range(2)]
    history = [dict(disk_bytes=5_555_787_663, archive_disk_bytes=2_732_157_041) for _ in volumes]
    plan = dict(archive_volumes=volumes, cold_history_budgets=history)
    arm = SimpleNamespace(memory=SimpleNamespace(workers=SimpleNamespace(cold_history=True)))
    retry = ExternalArchiveRecovery(".", 0, 56, plan, None)
    report = dict(layer_sizes=[1, 7_127_165], state_archive=dict(ranks=[
        dict(states=dict(bytes=data), layers=dict(bytes=5056)) for data in (1595991934, 1596978434)]))
    assert retry.budgets(report, volumes, arm) == [2_732_157_041] * 2
    # A lower live disk reading and a user-specified aggregate limit both bind.
    assert retry.budgets(report, [dict(v, free=13_000_000_000) for v in volumes], arm) is None
    for volume in volumes:
        volume["limit"] = 2_732_157_041
    assert retry.budgets(report, volumes, arm) is None


def test_public_memory_evidence_cannot_replace_capacity_receipt():
    from multigpubfs import compare_preset_runs

    def receipt(preset, seconds, peak):
        return dict(status="COMPLETE", reason="FRONTIER_EXHAUSTED", graph_digest="g", layer_sizes=[1, 6, 8],
                    world=2, bfs_seconds=seconds, session_policy=dict(preset=preset),
                    runtime_identity=dict(native_sha256="a", python_runtime_sha256="b", cuda_library_sha256="c"),
                    execution_selection=dict(selected="current", requested_result_contract="LAYER_COUNTS",
                                             production_prefix_confirmed=True, production_geometry_confirmed=True),
                    production_gpu_memory=dict(physical_peak_scope="NVML", physical_devices_by_rank=["A", "B"],
                                               physical_baseline_bytes_by_rank=[10, 10],
                                               physical_peak_bytes_by_rank=[peak, peak]))

    b = receipt("balanced", 1, 100)
    assert compare_preset_runs(b, receipt("maxmemory", 10, 50))["status"] == "MEASURED_MEMORY_GAIN"
    assert compare_preset_runs(b, receipt("maxmemory", 10, 51))["status"] == "MEASURED_MEMORY_GAIN"
    assert compare_preset_runs(b, receipt("maxmemory", 1, 100))["status"] == "NO_MEMORY_GAIN"
    m = receipt("maxmemory", 2, 50)
    assert compare_preset_runs(dict(b, graph_digest="other"), m)["status"] == "UNVERIFIED"
    m["production_gpu_memory"]["physical_peak_bytes_by_rank"].pop()
    assert compare_preset_runs(b, m)["status"] == "UNVERIFIED"



def test_archive_retry_redistributes_unusable_share_without_spending_retained_quota():
    from types import SimpleNamespace
    from multigpubfs.capacity_recovery import ExternalArchiveRecovery
    from multigpubfs.host_memory import archive_finalization_reserve

    reserve = archive_finalization_reserve(1)
    mb = 1 << 20
    free = 2 * reserve + 11 * mb
    cap = reserve + 11 * mb + 512
    volumes = [dict(identity=["shared"], free=free, limit=cap) for _ in range(2)]
    plan = dict(archive_volumes=volumes)
    arm = SimpleNamespace(memory=SimpleNamespace(workers=SimpleNamespace(cold_history=None)))
    retry = ExternalArchiveRecovery(".", 0, 1, plan, None)
    report = dict(layer_sizes=[1, 10 * mb // 8 - 1], state_archive=dict(ranks=[
        dict(states=dict(bytes=size * mb), layers=dict(bytes=512)) for size in (2, 8)]))
    # Equal shares leave only 5.5 + 3 MiB for 10 MiB of already proven rows.
    assert retry.budgets(report, volumes, arm) == [reserve + 8 * mb, reserve + 3 * mb]
    volumes[1]["free"] = 2 * reserve + 10 * mb - 1
    assert retry.budgets(report, volumes, arm) is None



def test_archive_retry_requires_certified_next_ball_on_local_and_external(tmp_path, monkeypatch):
    import shutil
    from types import SimpleNamespace
    from multigpubfs.capacity_recovery import ExternalArchiveRecovery, _local_archive_limit
    from multigpubfs.graph_definition import GraphDefinition
    from multigpubfs.host_memory import archive_finalization_reserve
    from multigpubfs.matrix_residue import radix_ball_floor

    # Least significant digit first, extra label, nonunit stride.
    moves = [([1, d, 0, 2], 30) for d in (0, 2, 6)]
    graph = GraphDefinition.matrix(2, 1, moves, [0, 1])
    reached = {tuple(graph.start)}
    for depth in range(1, 6):
        reached |= {tuple(graph.successor(list(x), g)) for x in reached for g in range(3)}
        assert radix_ball_floor(graph, depth) == min(15, 2**depth) <= len(reached)
    moves[1][0][2] = 1
    assert radix_ball_floor(GraphDefinition.matrix(2, 1, moves, [0, 1]), 4) == 0

    graph = GraphDefinition.matrix(2, 1, [([2, d, 0, 1], 257) for d in (0, 1)], [0, 1])
    sizes = [1, 1, 2, 4, 8, 16, 32, 64]
    report = dict(world=2, layer_sizes=sizes, state_archive=dict(
        layer_sizes=sizes, rows=128, state_width=2, ranks=[
            dict(states=dict(bytes=1024), layers=dict(bytes=512)) for _ in range(2)]))
    arm = SimpleNamespace(memory=SimpleNamespace(workers=SimpleNamespace(cold_history=None)))
    # Leave space for the eight per-rank index records as well as the
    # original 200 rows. The ninth depth still needs at least 256 rows.
    free = 2 * (archive_finalization_reserve(2) + 8 * 140) + 200 * 16
    volumes = [dict(identity=["shared"], free=free, limit=None) for _ in range(2)]
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=free))
    plan = dict(archive_volumes=volumes)
    for source in (None, graph):
        retry = ExternalArchiveRecovery(tmp_path, 0, 2, plan, None, graph=source)
        assert (retry.budgets(report, volumes, arm) is None) == (source is graph)
        assert (_local_archive_limit(tmp_path, report, arm, {}, graph=source) is None) == (source is graph)



def test_selection_clocks_preserve_user_deadlines_without_a_default_quota(monkeypatch):
    from multigpubfs import execution_selection as choice

    now = [19.]
    monkeypatch.setattr(choice, "monotonic", lambda: now[0])
    assert choice.initial_selection_deadline("auto", None) is None
    assert choice.initial_selection_deadline("auto", 0) is None
    assert choice.initial_selection_deadline("off", 1) is None
    for maximum in (1, 360, 0.5):
        end = choice.initial_selection_deadline("auto", maximum)
        assert end == now[0] + maximum
        now[0] += maximum
        assert choice.initial_selection_deadline("auto", maximum, deadline=end) == end
        assert choice.portfolio_response_deadline(end, ["current"], "balanced", {}) == end
        assert choice.selection_budget_expired(end)


def test_replay_opportunity_prices_only_measured_matched_work():
    from multigpubfs.execution_selection import _replay_opportunity

    sizes = [1, 3, 4, 4, 2]
    rows = [dict(candidate=k, layer_sizes=sizes, scope="MATCHED_PREFIX",
                 reason="PROFILE_LAYER_LIMIT", wall_seconds=w, matched_commit_blocks=[1., 2.])
            for k, w in (("base", 9.), ("other", 10.))]
    domain = {"base": sum(sizes)}
    result = _replay_opportunity(rows, domain, winner="base")
    # Only the last frontier remains. Both rates allow for the terminal barrier.
    assert result["suffix_seconds"] == [0.75, 1.]
    assert result["avoidable_seconds"] == 10.
    assert _replay_opportunity(rows, {}, winner="base") is None
    assert _replay_opportunity(rows, domain, winner="other") is None
    rows[-1]["reason"] = "PILOT_DEADLINE"
    assert _replay_opportunity(rows, domain, winner="base") is None


def test_native_launch_rechecks_same_absolute_budget(monkeypatch):
    import time
    from multigpubfs.work_limits import launch_seconds

    monkeypatch.setattr(time, "monotonic", lambda: 18.25)
    assert launch_seconds(20, 22.) == 3
    assert launch_seconds(2, 22.) == 2
    assert launch_seconds(None, None) is None
    with pytest.raises(TimeoutError, match="WORK_DEADLINE"):
        launch_seconds(20, 19.)


def test_count_only_auto_pins_compatible_capacity_subset(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from multigpubfs import gpu_memory

    monkeypatch.delenv("MGBFS_EXECUTABLE", raising=False)
    monkeypatch.setattr(api, "native_query", lambda *a, **kw: SimpleNamespace(returncode=0, stdout="3"))
    monkeypatch.setattr(api, "native_runtime", lambda *a, **kw: ("native", {}))
    monkeypatch.setattr(gpu_memory, "discover_subset", lambda requested: None)
    monkeypatch.setattr(gpu_memory, "_visible_free_bytes", lambda *a: (1, 2, 3))
    with open_session(gpus=2, tune="auto", output_root=tmp_path) as session:
        observed = []
        session._observe_local_devices = lambda selected, env: observed.append(selected)
        assert session._native_devices(*session._native_runtime()) == (1, 2)
        assert observed == [(1, 2)]
        monkeypatch.setattr(gpu_memory, "_visible_free_bytes", lambda *a: None)
        assert session._native_devices(*session._native_runtime()) == (1, 2)
    with open_session(gpus=2, output_root=tmp_path) as session:
        assert session._native_devices(*session._native_runtime()) == (0, 1)
    monkeypatch.setattr(gpu_memory, "discover_subset", lambda requested: None)
    monkeypatch.setattr(gpu_memory, "_visible_free_bytes", lambda *a: (1, 2, 3))
    with open_session(devices=(2, 0), output_root=tmp_path) as session:
        assert session._native_devices(*session._native_runtime()) == (2, 0)
    with open_session(gpus=2, tune="off", output_root=tmp_path) as session:
        assert session._native_devices(*session._native_runtime()) == (0, 1)
    with open_session(gpus=2, output_root=tmp_path) as session:
        monkeypatch.setattr(api, "native_runtime", lambda *a, **kw: ("other", {}))
        assert session._native_devices("native", {}) == (0, 1)


def test_auto_count_prefers_direct_peers_within_capacity_floor(monkeypatch, tmp_path):
    import ctypes as ct
    from types import SimpleNamespace
    from multigpubfs import gpu_memory

    class Driver:
        def cuDeviceCanAccessPeer(self, output, source, target):
            # Device handles differ from the visible ordinals.
            direct = {(10, 11), (11, 12), (12, 11), (10, 13), (13, 10)}
            ct.cast(output, ct.POINTER(ct.c_int))[0] = int((source, target) in direct)
            return 0

    def snapshot(available, env, discovery):
        discovery.update(driver=Driver(), devices=[10, 11, 12, 13])
        return (12, 10, 10, 8)

    monkeypatch.delenv("MGBFS_EXECUTABLE", raising=False)
    monkeypatch.setattr(gpu_memory, "discover_subset", lambda requested: None)
    monkeypatch.setattr(gpu_memory, "_visible_free_bytes", snapshot)
    monkeypatch.setattr(api, "native_query", lambda *a, **kw: SimpleNamespace(returncode=0, stdout="4"))
    monkeypatch.setattr(api, "native_runtime", lambda *a, **kw: ("native", {}))
    with open_session(gpus=2, output_root=tmp_path) as session:
        assert session._native_devices(*session._native_runtime()) == (1, 2)
    with open_session(devices=(3, 0), output_root=tmp_path) as session:
        assert session._native_devices(*session._native_runtime()) == (3, 0)
    monkeypatch.setattr(Driver, "cuDeviceCanAccessPeer", lambda *args: 1)
    assert gpu_memory.capacity_subset(4, 2, {}) == (0, 1)


def test_count_only_prepares_the_selected_image_before_native_discovery(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from multigpubfs import gpu_memory

    calls = []

    def runtime(executable, *, devices):
        calls.append(tuple(devices))
        if 0 in devices:
            raise RuntimeError("NATIVE_ASSET_ARCHITECTURE_UNSUPPORTED: first device")
        return "compatible", {}

    monkeypatch.delenv("MGBFS_EXECUTABLE", raising=False)
    monkeypatch.setattr(api, "native_runtime", runtime)
    monkeypatch.setattr(api, "native_query", lambda *a, **kw: SimpleNamespace(returncode=0, stdout="3"))
    monkeypatch.setattr(gpu_memory, "discover_subset", lambda requested: (1, 2))
    with open_session(gpus=2, output_root=tmp_path) as session:
        assert session._native_devices(*session._native_runtime()) == (1, 2)
    assert calls == [(1, 2)]
    with open_session(devices=(2, 1), output_root=tmp_path) as session:
        assert session._native_devices(*session._native_runtime()) == (2, 1)
    assert calls[-1] == (2, 1)

    monkeypatch.setattr(api, "native_query", lambda *a, **kw: SimpleNamespace(returncode=0, stdout="2"))
    with open_session(gpus=2, output_root=tmp_path) as session:
        with pytest.raises(ValueError, match="NATIVE_ASSET_DEVICE_NOT_VISIBLE"):
            session._native_devices(*session._native_runtime())


def test_incompatible_first_group_recovers_by_published_image(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from multigpubfs import gpu_memory, native_assets

    for name in ("CUDA_FORCE_PTX_JIT", "CUDA_FORCE_JIT", "MGBFS_EXECUTABLE"):
        monkeypatch.delenv(name, raising=False)
    manager = SimpleNamespace(index=dict(production={"80": "native", "universal": "all"},
                                         components={"all": {"build": {"architectures": [90]}}},
                                         native_metadata={}))
    hardware = dict(driver_api=12000, devices=[
        dict(logical_id=i, compute_capability=[major, 0])
        for i, major in enumerate((7, 8, 9, 8, 9))])
    pools = native_assets.AssetManager.compatible_groups(manager, hardware, 2)
    assert pools == ((1, 3), (2, 4))
    assert not native_assets.AssetManager.compatible_groups(manager, hardware, 3)
    monkeypatch.setattr(gpu_memory, "_visible_free_bytes", lambda *args: (100, 7, 9, 5, 8))
    monkeypatch.setattr(gpu_memory, "discover_subset",
                        lambda n, groups=None: gpu_memory.capacity_subset(None, n, {}, groups))
    calls = []

    def runtime(executable, *, devices):
        calls.append(tuple(devices))
        if tuple(devices) == (0, 2):
            error = native_assets.AssetError("NATIVE_ASSET_ARCHITECTURE_UNSUPPORTED: mixed")
            error.compatible_groups = pools
            raise error
        return "native", {}

    monkeypatch.setattr(api, "native_runtime", runtime)
    monkeypatch.setattr(api, "native_query", lambda *a, **kw: SimpleNamespace(returncode=0, stdout="5"))
    with open_session(gpus=2, output_root=tmp_path) as session:
        assert session._native_devices(*session._native_runtime()) == (2, 4)
    assert calls == [(0, 2), (2, 4)]
    with open_session(devices=(0, 2), output_root=tmp_path) as session:
        with pytest.raises(native_assets.AssetError, match="ARCHITECTURE_UNSUPPORTED"):
            session._native_runtime()
    assert calls[-1] == (0, 2)


def test_image_pools_share_a_directed_peer_comparison(monkeypatch):
    import ctypes as ct
    from multigpubfs import gpu_memory

    queried = []

    class Driver:
        def cuDeviceCanAccessPeer(self, output, source, target):
            queried.append((source, target))
            ct.cast(output, ct.POINTER(ct.c_int))[0] = int({source, target} == {2, 3})
            return 0

    def snapshot(available, env, discovery):
        discovery.update(driver=Driver(), devices=range(5))
        return (12, 10, 10, 10, 8)

    monkeypatch.setattr(gpu_memory, "_visible_free_bytes", snapshot)
    for pools in (((0, 1), (2, 3)), ((2, 3), (0, 1)), ((0, 1, 2), (1, 2, 3), (3, 4))):
        queried.clear()
        assert gpu_memory.capacity_subset(5, 2, {}, pools) == (2, 3)
        expected = {(i, j) for pool in pools if 4 not in pool for i in pool for j in pool if i != j}
        assert set(queried) == expected and len(queried) == len(expected)
    assert gpu_memory.capacity_subset(5, 2, {}, ((0, 0),)) is None


def test_unconstrained_auto_recovers_largest_common_image_only(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from multigpubfs import gpu_memory, native_assets

    calls = []
    pools = ((0,), (1, 3), (2, 4))

    def runtime(executable, *, devices):
        group = None if devices is None else tuple(devices)
        calls.append(group)
        if group != (2, 4):
            error = native_assets.AssetError("NATIVE_ASSET_ARCHITECTURE_UNSUPPORTED: mixed")
            error.compatible_groups = pools
            raise error
        return "compatible", {}

    monkeypatch.delenv("MGBFS_EXECUTABLE", raising=False)
    monkeypatch.setattr(api, "native_runtime", runtime)
    monkeypatch.setattr(api, "native_query", lambda *a, **kw: SimpleNamespace(returncode=0, stdout="5"))
    monkeypatch.setattr(gpu_memory, "_visible_free_bytes", lambda *args: (100, 6, 9, 5, 8))
    monkeypatch.setattr(gpu_memory, "discover_subset",
                        lambda n, groups=None: gpu_memory.capacity_subset(None, n, {}, groups))
    with open_session(output_root=tmp_path) as session:
        assert session._native_devices(*session._native_runtime()) == (2, 4)
        assert session._native_devices(*session._native_runtime()) == (2, 4)
    assert calls == [None, (2, 4), (2, 4)]
    for options in (dict(gpus=3), dict(devices=(2, 4, 0)), dict(tune="off")):
        with open_session(output_root=tmp_path, **options) as session:
            with pytest.raises(native_assets.AssetError, match="ARCHITECTURE_UNSUPPORTED"):
                session._native_runtime()


@pytest.mark.parametrize("count, placement", [(None, (2, 0)), (3, (2, 0, 1))])
def test_subgroup_refusal_restores_original_devices_and_fresh_inventory(tmp_path, monkeypatch, count, placement):
    from types import SimpleNamespace
    from multigpubfs import memory_admission, profile_selection
    from multigpubfs.process_control import NativeGraphAdmissionError

    graph = GraphDefinition.permutation([[1, 0, 2], [1, 2, 0]], [0, 1, 2])
    memory = memory_admission.TraversalMemory("segmented24", "batch", "HASH", {})
    recipe = profile_selection.RegistryRecipe(memory, {}, {}, "balanced", {})
    monkeypatch.setattr(api, "native_runtime", lambda *a, **kw: ("native", {}))
    monkeypatch.setattr(api, "native_query", lambda *a, **kw: SimpleNamespace(returncode=0, stdout="3"))
    monkeypatch.setattr(api, "_require_memory_backend", lambda *_: {})
    monkeypatch.setattr(profile_selection, "registry_source", lambda *_: {"source": "fixture"})
    snapshots = []

    def select(*args, **kwargs):
        assert kwargs["free_placement"] and kwargs["required_count"] == count
        return recipe, dict(status="LIVE_ADMITTED_REGISTRY_PROFILE", selected_local_devices=list(placement))

    def inventory(self, native, devices, env):
        snapshots.append(tuple(devices))
        return [dict(device=d, free_bytes=len(snapshots)) for d in devices]

    def refuse(graph, target, **options):
        assert options["devices"] == placement
        assert options["_registry_recipe"] is recipe
        raise NativeGraphAdmissionError("live pressure changed", "SEGMENTED_NO_CAPACITY")

    class Restored(Exception):
        pass

    def policy(self, graph, devices, native, env, preset, manual, *, load_inventory):
        assert devices == (0, 1, 2)
        assert [row["free_bytes"] for row in load_inventory()] == [2, 2, 2]
        raise Restored

    monkeypatch.setattr(profile_selection, "select_registry_recipe", select)
    monkeypatch.setattr(api.BfsSession, "_live_inventory", inventory)
    monkeypatch.setattr(api.BfsSession, "_memory_policy", policy)
    monkeypatch.setattr(api, "run_graph", refuse)
    with open_session(output_root=tmp_path, profile_registry="fixture", gpus=count) as session:
        placements = []
        session._observe_local_devices = lambda devices, env: placements.append(tuple(devices))
        with pytest.raises(Restored):
            session.bfs(graph, max_seconds=60)
    assert placements == [(0, 1, 2), placement, (0, 1, 2)]
    assert snapshots == [(0, 1, 2), (0, 1, 2)]


def test_cold_placement_combines_peer_components_before_breaking_memory_ties():
    from multigpubfs.gpu_memory import _connected_placement

    # Starting from either pair, greedy growth picks the isolated rank
    # before reaching the second pair. Include a one-way peer connection.
    links = {(1, 2), (2, 1), (3, 4)}
    pool = tuple(range(5))
    edges = {(i, j): int((i, j) in links) for i in pool for j in pool if i != j}
    assert _connected_placement((12, 10, 10, 10, 10), 4, pool, edges) == (1, 2, 3, 4)


def test_arena_placement_uses_required_bytes_instead_of_seed_floor(monkeypatch, tmp_path):
    import ctypes as ct
    import time
    from multigpubfs import gpu_memory

    class Driver:
        def cuDeviceCanAccessPeer(self, output, source, target):
            ct.cast(output, ct.POINTER(ct.c_int))[0] = int({source, target} == {1, 2})
            return 0

    monkeypatch.setattr("multigpubfs.native_assets.same_prepared_image", lambda *args: True)

    def snapshot(available, env, discovery):
        discovery.update(driver=Driver(), devices=range(3))
        return (120, 110, 90)

    monkeypatch.setattr(gpu_memory, "_visible_free_bytes", snapshot)
    assert gpu_memory.capacity_subset(3, 2, {}) == (0, 1)
    monkeypatch.setattr(gpu_memory, "discover_subset",
                        lambda count, constraints: gpu_memory.capacity_subset(3, count, {}, constraints))
    monkeypatch.setattr(api, "native_runtime", lambda *a, **kw: ("native", {}))
    with open_session(gpus=1, tune="auto", output_root=tmp_path) as session:
        def singles(required):
            return session._arena_groups("native", {}, (0,), (required,),
                                         [{"additional_reserve_bytes": 5}], time.monotonic() + 10)

        assert singles(85) == ((1,), (2,))
        assert singles(86) == ((1,),)
    with open_session(gpus=2, tune="auto", output_root=tmp_path) as session:
        def propose(first, native="native"):
            return session._arena_alternative(
                native, {}, (0, 1), dict(guarded_minimum_bytes_by_rank=[first, 100]),
                [dict(additional_reserve_bytes=5), {}], time.monotonic() + 10)

        # With no peer improvement possible, both capacity-feasible
        # replacements of a fully connected incumbent must still compete.
        assert set(session._arena_groups("native", {}, (1, 2), (85, 85), [{}, {}],
                                         time.monotonic() + 10)) == {(0, 2), (1, 0)}
        assert propose(85) == (2, 1)
        assert propose(86) is None
        assert propose(85, "incompatible") is None
        monkeypatch.setattr("multigpubfs.native_assets.same_prepared_image", lambda *args: False)
        monkeypatch.setattr(api, "native_runtime", lambda *a, **kw: pytest.fail("unexpected asset preparation"))
        assert propose(85) is None


def test_portability_reuses_retired_failure_only_for_new_revision(tmp_path, monkeypatch):
    import runpy

    script = Path(__file__).resolve().parents[1] / "benchmarks" / "portability" / "worker.py"
    monkeypatch.chdir(tmp_path)
    base = dict(accept_update=True, cases=["old"], source="base", wheel_sha256="old-wheel")
    Path("inputs.json").write_text(json.dumps(base))
    worker = runpy.run_path(str(script))
    env = worker["resume"].__globals__
    machine = dict(gpus=[{"index": 0}], topology=[], dependency_seconds=1.)
    failed = dict(status="ERROR", exit=1, observer_retired=True, source="base", wheel_sha256="old-wheel")
    worker["record"]("comparison", {"old": failed})
    worker["record"]("hardware", machine)
    monkeypatch.setitem(env, "hardware", lambda end: machine)
    monkeypatch.setitem(env, "run", lambda command, end: "123")
    with pytest.raises(ValueError, match="GPU still in use"):
        worker["reusable_base"]({"old": failed}, machine, 10)
    monkeypatch.setitem(env, "run", lambda command, end: "")
    for change in (dict(observer_retired=False), dict(supervisor_kill="timeout"),
                   dict(source="different"), dict(status="INTERRUPTED")):
        with pytest.raises(ValueError, match="unconfirmed"):
            worker["reusable_base"]({"old": dict(failed, **change)}, machine, 10)
    launched = []
    monkeypatch.setitem(env, "update_installation", lambda machine, end: None)
    monkeypatch.setitem(env, "experiment", lambda key, row, end: launched.append(key))
    worker["resume"](dict(cases=["old", "new"], case_plan={"new": {}}, seconds=10,
                          next_revision=dict(source="next", wheel_sha256="new-wheel")), 10)
    assert launched == ["new"]
    assert json.loads(Path("evidence/comparison.json").read_text())["old"] == failed
