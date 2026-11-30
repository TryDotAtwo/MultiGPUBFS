import json
from pathlib import Path

import pytest

import multigpubfs.api as api
from multigpubfs import GraphDefinition, open_session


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


def test_unavailable_orbit_abi_keeps_ranked_dense_live(tmp_path, monkeypatch):
    from multigpubfs import _topspin, distributed_launch, profile_selection
    from multigpubfs.memory_admission import TraversalMemory
    from multigpubfs.process_control import NativeGraphAdmissionError

    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    generic = TraversalMemory("segmented24", "batch", "DEFAULT_HASH", {})
    ranked = TraversalMemory("permutation_bitmap", "atomic", "DENSE_CANDIDATE", {"bitmap_frontier": "dense"})
    inventory = [{"device": 0, "free_bytes": 8 << 30, "physical_free_bytes": 8 << 30,
                  "cold_additional_reserve_bytes": 0, "additional_reserve_bytes": 0}]
    planned = []

    def graph_plan(_native, env, *_args, **_options):
        planned.append(env["backend"])
        if env["backend"] == "segmented24":
            raise NativeGraphAdmissionError("insufficient VRAM", "GENERIC_DISTRIBUTED_NO_CAPACITY")
        return {"plan": {"shards": 1}}

    def admit_orbit(*_args, **_options):
        raise _topspin.FrontierUnavailable("DIHEDRAL_FRONTIER_NATIVE_ABI_UNAVAILABLE")

    def launch(actual, output, *, memory_backend, **options):
        if options.get("_prepare_execution_env"):
            return {"backend": memory_backend}
        assert memory_backend == "permutation_bitmap"
        output.mkdir()
        (output / "states.json").write_text(json.dumps({"current": [[1, 0]], "previous_small": [[0, 1]]}))
        return {"status": "COMPLETE", "layer_sizes": [1, 1], "graph_digest": actual.digest()}

    monkeypatch.setattr(api, "native_runtime", lambda *_a, **_k: ("native", {}))
    monkeypatch.setattr(api, "run_graph", launch)
    monkeypatch.setattr(api.BfsSession, "_live_inventory", lambda *_: inventory)
    monkeypatch.setattr(api.BfsSession, "_memory_policy", lambda *_a, **_k: (generic, {}))
    monkeypatch.setattr(api.BfsSession, "_automatic_rotation_frontier", lambda *_: (None, None))
    monkeypatch.setattr(api, "automatic_dense", lambda *_a, **_k: (ranked, (1 << 30, False)))
    monkeypatch.setattr(profile_selection, "registry_source", lambda *_: None)
    monkeypatch.setattr(distributed_launch, "_execution_graph_plan", graph_plan)
    monkeypatch.setattr(_topspin, "dihedral_request", lambda *_: {"n": 2})
    monkeypatch.setattr(_topspin, "admit_frontier", admit_orbit)

    with open_session(devices=(0,), output_root=tmp_path, tune="auto") as session:
        result = session.bfs(graph)
    assert result.bfs_completed and planned == ["permutation_bitmap", "segmented24"]
    selection = result.report["execution_selection"]
    assert selection["selected"] == "ranked_dense"
    assert selection["status"] == "ADMISSION_ONLY_UNVERIFIED" and selection["speed_status"] == "UNVERIFIED"
    assert selection["excluded"]["dihedral_dense"]["reason"] == "DIHEDRAL_FRONTIER_NATIVE_ABI_UNAVAILABLE"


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
    from multigpubfs import path_search

    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    calls = []

    def solve(definition, *, output, **options):
        output.mkdir()
        calls.append((definition.start, options))
        return output

    monkeypatch.setattr(path_search, "solve", solve)
    with open_session(gpus=2, output_root=tmp_path) as session:
        result = session.solve(graph, start=[1, 0], targets=[[0, 1]], direction="bidirectional",
                               goal_mode="window", extra_steps=3, preset="max_capacity", max_paths=2)
    assert calls[0][0] == [1, 0]
    assert calls[0][1] == {"targets": [[0, 1]], "devices": (0, 1), "direction": "bidirectional",
                           "goal_mode": "window", "extra_steps": 3, "preset": "maxmemory", "max_seconds": None,
                           "max_paths": 2, "max_output_bytes": None}
    assert (result / "graph.json").is_file()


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


def test_external_segmented_capacity_is_a_rank_cap(tmp_path, monkeypatch):
    from multigpubfs import distributed_launch, launch

    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr("multigpubfs.cluster.current_cluster", lambda: object())
    monkeypatch.setattr(launch, "native_runtime", lambda _, **_options: ("native", {}))
    monkeypatch.setattr(launch, "_require_memory_backend", lambda *args: {
        "segmented_network_agreement_v1": True,
    })
    monkeypatch.setattr("multigpubfs.native_distribution.runtime_identity", lambda *args: {})

    def run_external(definition, path, *, capacity, native_env, shards, batch, **kwargs):
        assert definition.digest() == graph.digest() and capacity is None
        assert native_env["MGBFS_SEGMENT_MAX_RANK_STATES"] == "125000"
        assert native_env["MGBFS_SEGMENT_EXTERNAL_LINK"] == "1"
        assert native_env["MGBFS_SEGMENT_QUEUE_CAP"] == "32768"
        assert native_env["MGBFS_SEGMENT_OWNER_LANES"] == "4"
        assert (shards, batch) == (4, 4096)
        path.mkdir()
        return {"backend": "EXPERIMENTAL_SEGMENTED24"}

    monkeypatch.setattr(distributed_launch, "run_external", run_external)
    launch.run_graph(graph, tmp_path / "result", backend="generic", memory_backend="segmented24",
                     capacity=125000, shards=4, autotune=False, _batch=4096,
                     queue_capacity=32768, owner_lanes=4)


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
        assert native == "native" and tuple(devices) == (0, 1) and definition.digest() == graph.digest()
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

        with pytest.raises(ValueError, match="ORDINAL_PERMUTATION"):
            session.bfs(repeated, native_options={"bitmap_owner_layout": "lex-rank-interval"})
        with pytest.raises(ValueError, match="INVALID_BITMAP_OWNER_SUFFIX_LENGTH"):
            session.bfs(graph, native_options={"bitmap_owner_layout": {"suffix_length": True}})
        with pytest.raises(ValueError, match="CONFLICT: transport"):
            session.bfs(graph, native_options={"bitmap_owner_layout": "lex-rank-interval", "transport": "exact"})

        capabilities["bitmap_dense_rank_interval_v1"] = False
        with pytest.raises(RuntimeError, match="BITMAP_OWNER_INTERVAL_NATIVE_ABI_MISSING"):
            session.bfs(graph, native_options={"bitmap_owner_layout": "lex-rank-interval"})

    assert settings == [("0", None, "0"), ("0", None, "2"), ("0", None, None), ("4", "1", "3")]
    assert tuple(os.environ[key] for key in BITMAP_OWNER_LAYOUT_ENV) == ("4", "1", "3")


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
