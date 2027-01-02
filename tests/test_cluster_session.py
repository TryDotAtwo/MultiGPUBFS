import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from threading import Barrier, Thread, current_thread
from time import perf_counter

import pytest

from multigpubfs import GraphDefinition, open_session
from multigpubfs.cluster import Cluster, Placement
from multigpubfs.network_control import ControlStore
from multigpubfs.segmented_network import AgreementRelay


def _port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.mark.parametrize("shared", [True, False])
def test_csr_cluster_archive_proves_worker_writes_are_visible(tmp_path, shared):
    from concurrent.futures import ThreadPoolExecutor

    from multigpubfs._external_csr import _check_archive_mount

    port = _port()
    coordinator, worker = [ControlStore("127.0.0.1", port, rank, "csr-archive-mount", 5)
                           for rank in range(2)]
    output = tmp_path / "archive"
    worker_output = output if shared else tmp_path / "separate-filesystem" / "archive"
    deadline = perf_counter() + 5
    with ThreadPoolExecutor(max_workers=1) as executor:
        verification = executor.submit(_check_archive_mount, coordinator, "csr/", output, 2, deadline)
        try:
            if shared:
                _check_archive_mount(worker, "csr/", worker_output, 2, deadline)
                verification.result()
            else:
                with pytest.raises(RuntimeError, match="CSR_CLUSTER_ARCHIVE_NOT_SHARED rank=1"):
                    _check_archive_mount(worker, "csr/", worker_output, 2, deadline)
                assert not worker_output.exists()
                # An ordinary acknowledgement cannot replace the file written by the worker.
                worker.put("csr/archive-ready/1", True, deadline=deadline)
                with pytest.raises(RuntimeError, match="CSR_CLUSTER_ARCHIVE_NOT_SHARED rank=1"):
                    verification.result()
            assert list(output.iterdir()) == []
        finally:
            worker.close()
            coordinator.close()


def test_torchrun_and_slurm_rank_mapping(monkeypatch):
    torchrun = Placement.from_environment(dict(RANK="12", LOCAL_RANK="4", WORLD_SIZE="16",
                                                MASTER_ADDR="node01", MASTER_PORT="29500"))
    assert (torchrun.rank, torchrun.local_rank, torchrun.world) == (12, 4, 16)
    assert (torchrun.coordinator_port, torchrun.native_port, torchrun.path_port, torchrun.packet_port) == (
        29501, 29502, 29503, 29504,
    )
    monkeypatch.setattr("multigpubfs.cluster.subprocess.check_output", lambda *a, **k: "node01\nnode02\n")
    slurm = Placement.from_environment(dict(SLURM_PROCID="1", SLURM_LOCALID="0", SLURM_NTASKS="2",
                                              SLURM_JOB_ID="42", SLURM_JOB_NODELIST="node[01-02]"))
    assert (slurm.rank, slurm.local_rank, slurm.host) == (1, 0, "node01")


def test_dihedral_same_host_requires_unique_gpu_assignment_visible_to_coordinator():
    from multigpubfs.cluster import _same_host_orbit_devices

    rank_zero = {"boot": "boot-a", "pci": "pci-2", "visible": {"2": "pci-2", "5": "pci-5"}}
    peer = {"boot": "boot-a", "pci": "pci-5", "visible": {"0": "pci-5"}}
    assert _same_host_orbit_devices([rank_zero, peer]) == ((2, 5), None)
    assert _same_host_orbit_devices([rank_zero, dict(peer, boot="boot-b")]) == (
        None, "ORBIT_MULTI_NODE_TRANSPORT_UNAVAILABLE",
    )
    assert _same_host_orbit_devices([dict(rank_zero, visible={"0": "pci-2"}), peer]) == (
        None, "ORBIT_COORDINATOR_CANNOT_ADDRESS_EACH_ASSIGNED_GPU",
    )
    assert _same_host_orbit_devices([rank_zero, dict(peer, pci="pci-2")]) == (
        None, "ORBIT_COORDINATOR_CANNOT_ADDRESS_EACH_ASSIGNED_GPU",
    )


@pytest.mark.parametrize("explicit", [False, True])
def test_same_host_orbit_runs_once_when_generic_plan_does_not_fit(tmp_path, monkeypatch, explicit):
    from multigpubfs import _topspin, cluster, distributed_launch, launch, memory_admission, native_distribution
    from multigpubfs.process_control import NativeGraphAdmissionError

    visits = []
    separate_nodes = explicit
    memory = memory_admission.TraversalMemory("segmented24", "batch", "DEFAULT_HASH", {})

    def identity(device, *_):
        boot = "remote-kernel" if separate_nodes and device == 1 else "local-kernel"
        return {"boot": boot, "pci": f"gpu{device}", "visible": {0: "gpu0", 1: "gpu1"}}

    def runtime(graph, output, native, env, devices, request):
        visits.append(devices)
        if explicit:
            assert (request["mode"], request["ring_capacity"], request["max_seconds"]) == ("ring", 2048, 1)
            assert request["rank_layout"] == "even_permutations" and request["rank_domain"] == 181440
            output.mkdir()
            (output / "states.json").write_text('{"current": [], "previous_small": []}', encoding="utf-8")
            return {"status": "INCOMPLETE", "reason": "TIME_LIMIT", "layer_sizes": [1, 3],
                    "backend": "topspin_ring_frontier"}
        return {"status": "COMPLETE", "layer_sizes": [1, 1], "backend": "dihedral_dense_frontier"}

    def graph_plan(*_args, **_kwargs):
        raise NativeGraphAdmissionError("insufficient VRAM", "GENERIC_DISTRIBUTED_NO_CAPACITY")

    def run_graph(_graph, output, **settings):
        assert not explicit
        assert output is None and settings.get("_prepare_external_env")
        return {}

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(cluster, "_orbit_rank_devices", identity)
    monkeypatch.setattr(_topspin, "dihedral_request", lambda *_: {"n": 2})
    monkeypatch.setattr(_topspin, "admit_frontier", lambda _g, _n, _e, _d, request, *_a, **_k: request)
    monkeypatch.setattr(_topspin, "traverse", runtime)
    monkeypatch.setattr(native_distribution, "native_runtime", lambda *_a, **_k: ("native", {}))
    monkeypatch.setattr(launch, "_require_memory_backend",
                        lambda *_: {"segmented_network_agreement_v1": not explicit})
    monkeypatch.setattr(launch, "run_graph", run_graph)
    monkeypatch.setattr(distributed_launch, "_native_artifact_hashes", lambda *_: {"native": "bin", "cuda": "lib"})
    monkeypatch.setattr(distributed_launch, "_execution_graph_plan", graph_plan)
    monkeypatch.setattr(memory_admission, "resolve_traversal_memory", lambda *_a, **_k: memory)
    monkeypatch.setattr(memory_admission, "automatic_dense", lambda *_a, **_k: (None, None))
    monkeypatch.setattr(Cluster, "inventory", lambda _s, _n, _e, device: {
        "device": device, "free_bytes": 8 << 30, "physical_free_bytes": 8 << 30,
        "additional_reserve_bytes": 0, "cold_additional_reserve_bytes": 0,
    })

    port = _port()
    stores = [ControlStore("127.0.0.1", port, rank, "orbit-handoff", 5) for rank in range(2)]
    peers = [Cluster(Placement(rank, rank, 2, "127.0.0.1", port, port + 1, port + 2, "orbit-handoff"),
                     stores[rank], tmp_path) for rank in range(2)]
    worker = Thread(target=peers[1].serve, daemon=True)
    worker.start()
    try:
        if explicit:
            base = list(range(9))
            graph = GraphDefinition.permutation([base[:4][::-1] + base[4:], base[-1:] + base[:-1],
                                                 base[1:] + base[:1]], base)
            token = cluster._active.set(peers[0])
            try:
                with open_session(gpus=2, tune="off") as session:
                    options = {"topspin_frontier": "ring", "topspin_ring_capacity": 2048}
                    with pytest.raises(_topspin.FrontierUnavailable, match="ORBIT_MULTI_NODE_TRANSPORT_UNAVAILABLE"):
                        session.traverse(graph, output=tmp_path / "bfs", preset="maxmemory", max_seconds=1,
                                         native_options=options)
                    assert visits == []
                    separate_nodes = False
                    result = session.traverse(graph, output=tmp_path / "bfs", preset="maxmemory", max_seconds=1,
                                              native_options=options)
                assert result.layer_sizes == [1, 3] and not result.bfs_completed
                report = result.report
            finally:
                cluster._active.reset(token)
            assert report["cluster_memory_backend"] == "topspin_ring_frontier"
            assert report["session_policy"]["placement"] == "external_ranks"
            assert report["session_policy"]["selection_reason"] == "EXPLICIT_TOPSPIN_FRONTIER"
            assert "execution_selection" not in report
        else:
            graph = GraphDefinition.permutation([[1, 0]], [0, 1])
            report = peers[0].traverse(open_session(gpus=2), graph, tmp_path / "bfs", "balanced", 1)
            assert report["cluster_memory_backend"] == "dihedral_dense_frontier"
            assert report["execution_selection"]["status"] == "ADMISSION_ONLY_UNVERIFIED"
        peers[0].stop()
        worker.join(5)
        assert visits == [(0, 1)] and not worker.is_alive()
    finally:
        for store in stores:
            store.close()


def test_cluster_session_does_not_allocate_a_second_local_pool(monkeypatch):
    from multigpubfs import cluster, generic_session

    monkeypatch.setattr(cluster, "current_cluster", lambda: object())
    with open_session(gpus=2):
        assert generic_session._active is None


@pytest.mark.parametrize("mode", [
    "direct", "prime", "hash", "hash-refused", "hash-refused-no-cold", "hash-refused-short",
])
def test_singleton_cluster_prepares_and_launches_direct_rank(tmp_path, monkeypatch, mode):
    import hashlib
    from types import SimpleNamespace

    from multigpubfs import autotune, distributed_launch, generic_session, launch, memory_admission, native_distribution
    from multigpubfs.cluster import _cluster_scope
    from multigpubfs.memory_admission import (
        BITMAP_CYCLIC_PHASE_ABI, BITMAP_PRIME_PHASE_ABI, DENSE_PRIME_PHASE_ARM, DENSE_PRIME_PHASE_ENV,
        HASH_DEDUP_ALTERNATE, LOCAL_DIRECT_RANK_ABI, LOCAL_DIRECT_RANK_ARM, LOCAL_DIRECT_RANK_ENV,
    )
    from multigpubfs.process_control import NativeGraphAdmissionError

    prime_span = mode == "prime"
    hashed = mode.startswith("hash")
    refused = "refused" in mode
    selected = (HASH_DEDUP_ALTERNATE if refused else "balanced_default") if hashed else (
        DENSE_PRIME_PHASE_ARM if prime_span else LOCAL_DIRECT_RANK_ARM)
    certificate = dict(prime=3, rank=2, component_indices=[0, 1], pivot_columns=[0, 1],
                       basis=[[1, 0], [0, 1]], move_deltas=[[1, 0], [0, 1]],
                       domain=9, full_reachable_orbit_certified=True)
    graph = GraphDefinition.permutation(
        [[1, 2, 0, 3, 4, 5], [0, 1, 2, 4, 5, 3]], [0, 0, 1, 0, 0, 1],
    )
    layers = [1, 2, 3, 2, 1]
    snapshots = {"current": [[1, 0, 0, 1, 0, 0]],
                 "previous_small": [[0, 1, 0, 1, 0, 0], [1, 0, 0, 0, 1, 0]]}
    capabilities = dict.fromkeys((
        "segmented_network_agreement_v1", "segmented_exact_exchange_v1", "permutation_bitmap_v1",
        "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1", "bitmap_dense_product_rank_v1",
        "bitmap_dense_mixed_rank_v1", LOCAL_DIRECT_RANK_ABI,
        *((BITMAP_CYCLIC_PHASE_ABI, BITMAP_PRIME_PHASE_ABI) if prime_span else ()),
    ), True)
    if hashed:
        # No Dense/local-direct ABI: this is a genuine exact HASH portfolio,
        # not a coordinate arm used to unlock the singleton dispatch wrapper.
        capabilities = dict.fromkeys((
            "segmented_network_agreement_v1", "segmented_exact_exchange_v1", "segmented_hash_series_v1",
        ), True)
        capabilities["segmented_strategies_v1"] = {"batch": True, "atomic": True}
    direct_queries = []
    hash_queries = []
    requests = []
    prepare = memory_admission.preliminary_traversal_candidates

    def preliminary(request, load_inventory):
        prepared = prepare(request, load_inventory)
        if hashed:
            assert prepared.dense is None and not prepared.coordinate_arms
        requests.append(prepared.request)
        return prepared

    def assert_local_direct(env):
        assert env[LOCAL_DIRECT_RANK_ENV] == "1"
        assert env["MGBFS_DENSE_PRODUCT_RANK"] == "1"
        assert env["MGBFS_PEER_TRANSPORT"] == "auto"
        assert "MGBFS_SEGMENT_EXTERNAL_LINK" not in env
        assert "MGBFS_SEGMENT_PACKET_CONTROL_ADDR" not in env

    def native_query(command, *, env, **_):
        direct = env.get(LOCAL_DIRECT_RANK_ENV) == "1"
        if command[1] == "graph-plan":
            inventory = json.loads(Path(command[3]).read_text(encoding="utf-8"))
            assert [row["device"] for row in inventory] == [3]
        else:
            assert command[1] == "graph-info" and command[3:5] == ["3", "1"]
            if not hashed:
                assert command[3:] == ["3", "1", "auto", "8"] and direct
        if hashed:
            assert not direct
            strategy = env["MGBFS_SEGMENT_STRATEGY"]
            hash_queries.append((command[1], strategy, env["MGBFS_MEMORY_PRESET"]))
            if refused and command[1] == "graph-plan" and strategy == "batch":
                raise NativeGraphAdmissionError("baseline capacity refused", "GENERIC_DISTRIBUTED_NO_CAPACITY")
        elif direct:
            assert_local_direct(env)
            direct_queries.append((command[1], command[4:]))
        plan = dict(world=1, capacity=64, shards=1, batch=8, compact_transport=False, dense_local_direct_rank=direct)
        admitted = dict(graph_digest=graph.digest(), devices=[3], plan=plan, rank_plans=[plan], owner_cuts=[0, 1 << 32])
        return subprocess.CompletedProcess(command, 0, json.dumps(admitted), "")

    def profile(_graph, _native, environments, _preset, _fallback, _inventory, _cluster, _deadline, *,
                candidates, dense_domains, **_):
        assert requests[-1].graph.digest() == _graph.digest()
        # The unlimited request has no graph-discovery clock. Only the
        # frozen peer portfolio receives a finite response watchdog.
        from time import monotonic
        assert requests[-1].deadline is None and monotonic() < _deadline < float("inf")
        assert requests[-1].world == 1 and requests[-1].inventory[0]["device"] == 3
        assert requests[-1].output is memory_admission.TraversalOutput.LAYER_COUNTS
        if hashed:
            assert not refused  # Sole admitted alternative does not need a pilot.
            assert selected == _fallback == "balanced_default"
            assert {selected, HASH_DEDUP_ALTERNATE} <= set(candidates) and not dense_domains
            assert environments[HASH_DEDUP_ALTERNATE]["MGBFS_SEGMENT_STRATEGY"] == "atomic"
            return {"selected": selected, "evidence": {
                "status": "INCONCLUSIVE", "speed_status": "UNVERIFIED", "selected": selected,
            }}
        assert selected in candidates and "balanced_default" in candidates
        assert dense_domains[selected] == 9
        assert_local_direct(environments[selected])
        evidence = {"status": "MEASURED", "scope": "FULL_BFS", "selected": selected,
                    "matched_layer_sizes": layers}
        if prime_span:
            assert environments[selected][DENSE_PRIME_PHASE_ENV] == "1"
            recipe = _["dense_recipes"][selected]
            assert recipe["coordinate_certificate"] == certificate
            assert recipe["generation"] == "direct"
            evidence["selected_cyclic_phase_rank"] = dict(domain=9, generation="local-mixed", generators=2,
                                                          certificate=certificate)
        else:
            evidence["selected_dense_local_direct_action"] = "mixed"
        return {"selected": selected, "geometry": {"shards": 1, "batch": 8, "admission": None},
                "evidence": evidence}

    def launch_rank(command, env, _log, devices, *, _selection):
        assert command[1] == "graph-rank" and devices == [3]
        assert (env["RANK"], env["WORLD_SIZE"], env["LOCAL_RANK"]) == ("0", "1", "3")
        config = json.loads(Path(command[3]).read_text(encoding="utf-8"))
        if hashed:
            assert not config["plan"]["dense_local_direct_rank"]
            assert env["MGBFS_SEGMENT_STRATEGY"] == ("atomic" if refused else "batch")
            assert LOCAL_DIRECT_RANK_ENV not in env
        else:
            assert_local_direct(env)
            assert config["plan"]["dense_local_direct_rank"] and config["owner_cuts"] is None
        assert "packet_job_token" not in config
        output = Path(command[6])
        output.mkdir()
        raw = json.dumps(snapshots).encode()
        (output / "states.json").write_bytes(raw)
        receipt = dict(graph_digest=graph.digest(), status="COMPLETE", reason="FRONTIER_EXHAUSTED",
                       backend="EXPERIMENTAL_SEGMENTED24" if hashed else "EXPERIMENTAL_PERMUTATION_BITMAP",
                       rank=0, world=1, device=3, plan=config["plan"],
                       layer_sizes=layers, layer_seconds=[0.1] * len(layers), bfs_seconds=0.5, setup_seconds=0.01,
                       states_sha256=hashlib.sha256(raw).hexdigest(),
                       segment_memory=dict(dense_local_direct_rank=True, dense_local_direct_action="mixed",
                                           resident_codec="dense-ranked-v1", bitmap_frontier="dense",
                                           bitmap_owner_page=0, bitmap_logical_owner=0, bitmap_domain=9,
                                           bitmap_owner_rows=9, remote_records_sent=0))
        if hashed:
            receipt["segment_memory"] = dict(segment_strategy=env["MGBFS_SEGMENT_STRATEGY"],
                                              resident_codec="hash-exact-v1", remote_records_sent=0)
        if prime_span:
            assert env[DENSE_PRIME_PHASE_ENV] == "1"
            receipt["segment_memory"].update(
                bitmap_coordinate_codec="prime-phase-span-v1", bitmap_prime_phase_span=certificate,
                product_route_generators=2, bitmap_storage_bits_per_state=3, bitmap_storage_bytes=24,
            )
        (output / "report.json").write_text(json.dumps(receipt), encoding="utf-8")
        return SimpleNamespace(poll=lambda: 0, returncode=0, pid=123)

    def runtime(*_args, **_kwargs):
        return "native", {}

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    def inventory(_s, _n, _e, device):
        # Native capacity admission needs live free_bytes, while comparable
        # pilots additionally need cold physical-memory/reserve observations.
        row = dict(device=device, free_bytes=8 << 30, additional_reserve_bytes=0)
        if mode != "hash-refused-no-cold":
            row.update(physical_free_bytes=8 << 30, cold_additional_reserve_bytes=0)
        return row

    monkeypatch.setattr(Cluster, "inventory", inventory)
    monkeypatch.setattr(native_distribution, "native_runtime", runtime)
    monkeypatch.setattr(native_distribution, "runtime_identity", lambda *_: {})
    monkeypatch.setattr(launch, "native_runtime", runtime)
    monkeypatch.setattr(launch, "_require_memory_backend", lambda *_: capabilities)
    monkeypatch.setattr(launch, "native_query", native_query)
    monkeypatch.setattr(autotune, "native_query", native_query)
    monkeypatch.setattr(distributed_launch, "native_query", native_query)
    monkeypatch.setattr(distributed_launch, "profile_external_execution", profile)
    monkeypatch.setattr(memory_admission, "preliminary_traversal_candidates", preliminary)
    monkeypatch.setattr(generic_session, "launch", launch_rank)

    port = _port()
    placement = Placement(0, 3, 1, "127.0.0.1", port, port + 1, port + 2, "singleton-direct-rank")
    with _cluster_scope(placement, 5) as cluster, open_session(gpus=1) as session:
        report = cluster.traverse(session, graph, tmp_path / "bfs", "balanced",
                                  5 if mode == "hash-refused-short" else None)

    if hashed:
        assert not direct_queries and requests[-1].world == 1
        assert {strategy for command, strategy, _ in hash_queries if command == "graph-plan"} == {"batch", "atomic"}
        assert report["devices"] == [3] and report["layer_sizes"] == layers
        execution = report["execution_selection"]
        assert execution["selected"] == selected
        assert execution["status"] == ("ADMISSION_ONLY_UNVERIFIED" if refused else "INCONCLUSIVE")
        assert execution["speed_status"] == "UNVERIFIED"
        assert execution["launch_segment_strategy"] == ("atomic" if refused else "batch")
        if refused:
            assert execution["excluded"]["balanced_default"]["status"] == "NATIVE_ADMISSION_REFUSED"
        return
    assert direct_queries[-2:] == [("graph-plan", ["1", "auto", "8"]), ("graph-info", ["1", "auto", "8"])]
    if not prime_span:
        assert direct_queries == [("graph-plan", ["1", "auto"]), *direct_queries[-2:]]
    assert report["devices"] == [3] and report["layer_sizes"] == layers
    assert report["execution_selection"]["production_prefix_confirmed"] is True
    if prime_span:
        assert report["execution_selection"]["production_cyclic_phase_rank_confirmed"] is True
        assert report["execution_selection"]["production_direct_rank_confirmed"] is True
    else:
        assert report["execution_selection"]["production_dense_local_direct_action"] == "mixed"


@pytest.mark.parametrize("mode,expected_preset", [
    ("fits", "balanced"), ("weak-rank", "maxmemory"), ("different-codec", "balanced"),
    ("different-transport", "maxmemory"), ("tune-off", "maxmemory"),
    ("distinct-baselines", "balanced"), ("dense-refused", "balanced"),
    ("hash-no-pilot", "balanced"), ("hash-capacity-only", "maxmemory"),
    ("default-incompatible", "balanced"), ("default-unknown", "maxmemory"),
    ("default-timeout", "maxmemory"), ("expired-startup", "maxmemory"),
])
def test_cluster_uses_balanced_for_inconclusive_dense_only_after_live_admission(tmp_path, monkeypatch,
                                                                            mode, expected_preset):
    from multigpubfs import distributed_launch, launch, memory_admission, native_distribution, shard_policy
    from multigpubfs.process_control import NativeGraphAdmissionError, ProfileBudgetExpired

    options = {"bitmap_frontier": "dense", "bitmap_pack4": True}
    dense = memory_admission.TraversalMemory("permutation_bitmap", "atomic", "CERTIFIED_DENSE_LAYER", options)
    hash_memory = memory_admission.TraversalMemory("segmented24", "batch", "BOUNDED_HASH", {})
    ordinary_balanced = memory_admission.TraversalMemory("segmented24", "warp", "HASH_WARP", {})
    coordinator = current_thread()
    catalog_compilations = []
    preliminary = memory_admission.preliminary_traversal_candidates

    def compile_catalog(request, load_inventory):
        # A slower peer used to prune its catalog independently at its analysis
        # deadline. It must consume the coordinator's exact executable snapshot.
        assert current_thread() is coordinator
        catalog_compilations.append(request)
        return preliminary(request, load_inventory)

    monkeypatch.setattr(memory_admission, "preliminary_traversal_candidates", compile_catalog)
    classification_case = mode.startswith("default-")
    hash_only = mode.startswith("hash-")
    distinct_baselines = mode in {"distinct-baselines", "dense-refused"} or classification_case or hash_only
    preflight_candidates = distributed_launch.preflight_execution_candidates

    def resolve(_graph, preset, *_args, **_kwargs):
        if distinct_baselines:
            return ordinary_balanced if preset == "balanced" else hash_memory
        return hash_memory if mode == "different-codec" and preset == "maxmemory" else dense

    def preflight(_graph, _native, candidates, *_args, **_kwargs):
        if classification_case:
            return preflight_candidates(_graph, _native, candidates, *_args, **_kwargs)
        admitted = dict.fromkeys(candidates, True)
        if mode == "dense-refused":
            admitted["ranked_dense"] = False
        if mode == "hash-capacity-only":
            admitted["balanced_default"] = False
        return admitted, {}

    def profile(_graph, _native, envs, _preset, fallback, *_args, dense_domains, candidates, **_kwargs):
        assert not hash_only, "missing physical inventory must skip the pilot, not skip normal admission"
        if distinct_baselines:
            assert candidates[0] == "balanced_default"
            assert envs["balanced_default"]["MGBFS_SEGMENT_STRATEGY"] == "warp"
            assert envs["capacity_default"]["MGBFS_SEGMENT_STRATEGY"] == "batch"
            assert envs["ranked_dense"]["MGBFS_SEGMENT_STRATEGY"] == "atomic"
            assert dense_domains == {"ranked_dense": 1000}
            assert ("ranked_dense" in candidates) == (mode != "dense-refused")
        return {"selected": fallback, "evidence": {"status": "INCONCLUSIVE", "selected": fallback}}

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(native_distribution, "native_runtime", lambda _, **_options: ("native", {}))
    monkeypatch.setattr(launch, "_require_memory_backend", lambda *_: {
        "segmented_network_agreement_v1": True, "segmented_exact_exchange_v1": True,
    })
    monkeypatch.setattr(distributed_launch, "_native_artifact_hashes", lambda *_: {"native": "bin", "cuda": "lib"})
    monkeypatch.setattr(memory_admission, "resolve_traversal_memory", resolve)
    monkeypatch.setattr(memory_admission, "automatic_dense", lambda *_a, **_k:
                        (None, None) if mode == "different-codec" or hash_only else (dense, (1000, not classification_case)))
    monkeypatch.setattr(distributed_launch, "preflight_execution_candidates", preflight)
    monkeypatch.setattr(distributed_launch, "profile_external_execution", profile)
    monkeypatch.setattr(shard_policy, "choose_segmented_shards", lambda *_a, **_k: {"target_shards": 2})
    inventory_calls = [0, 0]
    admitted = []
    production = []
    production_tuning = []

    def inventory(self, _native, _env, rank):
        inventory_calls[rank] += 1
        live_free = 4 << 30 if mode == "weak-rank" and rank == 1 else 8 << 30
        row = {"device": rank, "free_bytes": live_free if inventory_calls[rank] > 1 else 10 << 30,
               "additional_reserve_bytes": 0, "cold_additional_reserve_bytes": 0}
        if not hash_only:
            row["physical_free_bytes"] = 9 << 30
        return row

    def plan(_native, env, _definition, _folder, rows, shards, **_kwargs):
        if classification_case:
            if env["MGBFS_SEGMENT_STRATEGY"] != "atomic":
                if mode == "default-timeout":
                    raise ProfileBudgetExpired("native plan deadline")
                code = ({"batch": "SEGMENT_STRATEGY_BATCH_NATIVE_ABI_MISSING",
                         "warp": "SEGMENT_WARP_SAFE_NATIVE_ABI_MISSING"}[env["MGBFS_SEGMENT_STRATEGY"]]
                        if mode == "default-incompatible" else None)
                raise NativeGraphAdmissionError("native plan refused", code)
            return {"plan": {"shards": shards, "batch": 64}}
        assert env["MGBFS_MEMORY_PRESET"] == "balanced"
        assert [row["free_bytes"] for row in rows] == [8 << 30, (4 if mode == "weak-rank" else 8) << 30]
        admitted.append(shards)
        return {"plan": {"shards": shards, "batch": 64}} if min(row["free_bytes"] for row in rows) >= 6 << 30 else None

    def run_graph(_graph, output, *, device, memory_preset, **options):
        if output is None:
            prepared = {"MGBFS_MEMORY_PRESET": memory_preset, "MGBFS_SEGMENT_MAX_ROWS": "4294967296",
                        "MGBFS_SEGMENT_STRATEGY": options["segment_strategy"]}
            if mode == "different-transport" and memory_preset == "maxmemory":
                prepared["MGBFS_SEGMENT_PACKET_CONTROL_ADDR"] = "127.0.0.1:1234"
            return prepared
        production.append((device, memory_preset, options.get("_external_admission")))
        production_tuning.append((options.get('autotune'), options.get('max_seconds')))
        return {"status": "COMPLETE", "layer_sizes": [1, 1]}

    monkeypatch.setattr(Cluster, "inventory", inventory)
    monkeypatch.setattr(distributed_launch, "_execution_graph_plan", plan)
    monkeypatch.setattr(launch, "run_graph", run_graph)
    port = _port()
    stores = [ControlStore("127.0.0.1", port, i, "dense-fallback", 5) for i in range(2)]
    peers = [Cluster(Placement(i, i, 2, "127.0.0.1", port, port + 1, port + 2, "dense-fallback"),
                     stores[i], tmp_path) for i in range(2)]
    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    if mode in {"expired-startup", "default-unknown", "default-timeout"}:
        from concurrent.futures import ThreadPoolExecutor
        from multigpubfs.production_selection import NativeSelectionError

        expired = mode == "expired-startup"
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                peer = pool.submit(peers[1].serve)
                with pytest.raises(TimeoutError if expired else NativeSelectionError):
                    peers[0].traverse(open_session(gpus=2), graph, tmp_path / "bfs", "maxmemory", None,
                                      _selection_deadline=0 if expired else None)
                assert peer.exception(timeout=5) is not None
            assert not production
            if expired:
                assert not admitted and not catalog_compilations
        finally:
            for store in stores:
                store.close()
        return
    worker = Thread(target=peers[1].serve, daemon=True)
    worker.start()
    try:
        report = peers[0].traverse(open_session(gpus=2, tune="off" if mode == "tune-off" else "auto"),
                                   graph, tmp_path / "bfs", "maxmemory", None)
        peers[0].stop()
        worker.join(5)
        assert not worker.is_alive()
        assert len(production) == 2 and all(preset == expected_preset for _, preset, _ in production)
        assert len(catalog_compilations) == (0 if mode == "tune-off" else 1)
        if catalog_compilations:
            assert len(catalog_compilations[0].inventory) == 2
            assert len(report["execution_selection"]["catalog_digest"]) == 64
        if mode in {"fits", "distinct-baselines"}:
            assert admitted == [1, 2]
            assert all(binding["plan"]["plan"] == {"shards": 2, "batch": 64} for _, _, binding in production)
            assert report["execution_selection"]["fallback_reason"] == "CERTIFIED_DENSE_BALANCED_LIVE_ADMITTED"
            assert report["cluster_memory_backend"] == "permutation_bitmap"
        else:
            assert admitted == ([1] if mode == "weak-rank" else [])
            assert all(binding is None for _, _, binding in production)
            if mode == "weak-rank":
                assert report["execution_selection"]["fallback_reason"] == "CERTIFIED_DENSE_BALANCED_ADMISSION_UNAVAILABLE"
            if mode == "dense-refused":
                assert report["execution_selection"]["selected"] == "balanced_default"
                assert report["cluster_memory_backend"] == "segmented24"
            if mode == "different-codec":
                selection = report["execution_selection"]
                assert selection["selected"] == "balanced_default" and selection["status"] == "INCONCLUSIVE"
                assert "fallback_reason" not in selection
                assert report["cluster_memory_backend"] == "permutation_bitmap"
            if hash_only:
                selection = report["execution_selection"]
                assert selection["selected"] == ("capacity_default" if mode == "hash-capacity-only" else "balanced_default")
                assert selection["status"] == "INCONCLUSIVE"
                assert selection["attempts"] == []
                if mode == "hash-no-pilot":
                    assert selection["candidates"] == ["balanced_default", "capacity_default"]
                    assert selection["pilot_skip_reason"] == "COLD_INVENTORY_UNAVAILABLE"
                assert selection["launch_memory_backend"] == "segmented24"
                assert selection["launch_segment_strategy"] == ("batch" if mode == "hash-capacity-only" else "warp")
            if classification_case:
                selection = report["execution_selection"]
                compatible = mode == "default-incompatible"
                assert selection["selected"] == ("ranked_dense" if compatible else "capacity_default")
                assert selection["status"] == ("ADMISSION_ONLY_UNVERIFIED" if compatible else "INCONCLUSIVE")
                exclusion = selection["excluded"]["capacity_default"]
                assert exclusion["status"] == ("NATIVE_PLAN_INCOMPATIBLE" if compatible else "ADMISSION_UNVERIFIED")
                if compatible:
                    assert selection["speed_status"] == "UNVERIFIED"
                    assert exclusion["native_code"] == "SEGMENT_STRATEGY_BATCH_NATIVE_ABI_MISSING"
    finally:
        for store in stores:
            store.close()


@pytest.mark.parametrize(("selected", "adaptive_available"), [
    ("ranked_dense", False),
    ("balanced_default", False),
    ("balanced_default", True),
])
def test_cluster_preseed_refusal_preserves_evidence_without_another_launch(
    tmp_path, monkeypatch, selected, adaptive_available,
):
    from multigpubfs import distributed_launch, launch, memory_admission, native_distribution
    from multigpubfs.process_control import NativeGraphAdmissionError
    from concurrent.futures import ThreadPoolExecutor

    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    dense = memory_admission.TraversalMemory("permutation_bitmap", "atomic", "DENSE", {"bitmap_frontier": "dense"})
    hashed = memory_admission.TraversalMemory("segmented24", "batch", "HASH", {})
    initial = dense if selected == "ranked_dense" else hashed
    fallback = "balanced_default" if selected == "ranked_dense" else "ranked_dense"
    if adaptive_available:
        fallback = memory_admission.DENSE_OWNER_CONTROL
    code = "DENSE_BITMAP_NO_VRAM" if selected == "ranked_dense" else "SEGMENTED_BATCH_ROUTE_ADMISSION"
    refused_plan = {"plan": {"shards": 2, "batch": 413}, "weighted_dense_owner_ends": [1, 2]}
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(native_distribution, "native_runtime", lambda *_a, **_k: ("native", {}))
    capabilities = {
        "segmented_network_agreement_v1": True, "segmented_exact_exchange_v1": True,
        "segmented_packet_transport_v1": adaptive_available,
        "bitmap_dense_owner_adaptation_v1": adaptive_available,
    }
    monkeypatch.setattr(launch, "_require_memory_backend", lambda *_: capabilities)
    monkeypatch.setattr(distributed_launch, "_native_artifact_hashes", lambda *_: {"native": "bin", "cuda": "lib"})
    monkeypatch.setattr(memory_admission, "resolve_traversal_memory", lambda *_a, **_k: hashed)
    monkeypatch.setattr(memory_admission, "automatic_dense", lambda *_a, **_k: (dense, (2, False)))
    def preflight(_graph, _native, candidates, *_args, **_kwargs):
        if not adaptive_available:
            return dict.fromkeys(candidates, True), {}
        admitted = {selected, memory_admission.DENSE_OWNER_ARM, fallback}
        assert admitted <= candidates.keys()
        assert _kwargs["geometry_by_arm"][memory_admission.DENSE_OWNER_ARM] == (1, None)
        assert _kwargs["geometry_by_arm"][fallback] == (1, None)
        return {key: key in admitted for key in candidates}, {}

    def profile(*_args, candidates, **_kwargs):
        if adaptive_available:
            assert candidates == [selected, fallback, memory_admission.DENSE_OWNER_ARM]
            assert _kwargs["geometry_by_arm"][fallback] == (1, None)
        return {
            "selected": selected, "geometry": {"admission": refused_plan},
            "evidence": {"status": "MEASURED", "selected": selected, "selected_admitted_batches": [413, 413],
                         "cpu_prefix": {"layer_sizes": [1, 1], "stop": "EXHAUSTED"}},
        }

    monkeypatch.setattr(distributed_launch, "preflight_execution_candidates", preflight)
    monkeypatch.setattr(distributed_launch, "readmit_external_execution", lambda *_a, **_k: refused_plan)
    monkeypatch.setattr(distributed_launch, "profile_external_execution", profile)

    launch_calls = [[], []]
    at_launch = Barrier(2)

    def inventory(_cluster, _native, _env, rank, *, timeout=60):
        assert not launch_calls[rank]
        return {"device": rank, "free_bytes": ((6 if launch_calls[rank] else 8) << 30),
                "physical_free_bytes": 8 << 30, "additional_reserve_bytes": 0, "cold_additional_reserve_bytes": 0}

    def launch_graph(_graph, output, *, device, memory_backend, **options):
        if output is None:
            return {"MGBFS_MEMORY_PRESET": options["memory_preset"], "MGBFS_SEGMENT_STRATEGY": options["segment_strategy"]}
        launch_calls[device].append(options)
        assert memory_backend == initial.backend and options["_external_admission"]["plan"] == refused_plan
        assert "_external_recover_preseed" not in options
        evidence = output / "failure-evidence" / "test.json"
        evidence.parent.mkdir(parents=True)
        evidence.write_text("refused", encoding="utf-8")
        at_launch.wait(timeout=5)
        failure = NativeGraphAdmissionError(code, code)
        failure.drained_rank_output = output.absolute()
        raise failure

    monkeypatch.setattr(Cluster, "inventory", inventory)
    monkeypatch.setattr(launch, "run_graph", launch_graph)
    port = _port()
    stores = [ControlStore("127.0.0.1", port, rank, "preseed-retry", 5) for rank in range(2)]
    peers = [Cluster(Placement(rank, rank, 2, "127.0.0.1", port, port + 1, port + 2, "preseed-retry",
                               packet_port=port + 3 if adaptive_available else None),
                     stores[rank], tmp_path) for rank in range(2)]
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            follower = pool.submit(peers[1].serve)
            with pytest.raises(NativeGraphAdmissionError, match=code):
                peers[0].traverse(open_session(gpus=2), graph, tmp_path / "bfs", "balanced", 60)
            assert isinstance(follower.exception(timeout=5), NativeGraphAdmissionError)
        assert [len(calls) for calls in launch_calls] == [1, 1]
        assert not peers[0]._execution_profiles
        evidence = tmp_path / "bfs" / "failure-evidence" / "test.json"
        assert evidence.read_text(encoding="utf-8") == "refused"
    finally:
        for store in stores:
            store.close()


def _external_rank_archive(root, graph, rank, report, *, wrong_start=False):
    """A real native-format rank archive for the four-symbol adjacent-swap test."""
    from hashlib import sha256
    from itertools import permutations
    import struct

    folder = root / f"rank-{rank}" / "states-all"
    folder.mkdir(parents=True)
    sizes = report["layer_sizes"][:report.get("state_archive_failed_depth")]
    binary = bytearray()
    index = bytearray()
    for depth, size in enumerate(sizes):
        layer = [p for p in permutations(range(4)) if sum(a > b for i, a in enumerate(p) for b in p[i+1:]) == depth]
        assert len(layer) == size
        rows = layer[rank::2]
        if wrong_start and depth == 0 and rank == 0:
            rows = [(1, 0, 2, 3)]  # A valid archive and hashes, but the wrong graph root.
        payload = b"".join(struct.pack("<4q", *row) for row in rows)
        entry = dict(depth=depth, rows=len(rows), bytes=len(payload), byte_offset=len(binary),
                     sha256=sha256(payload).hexdigest())
        index.extend((json.dumps(entry) + "\n").encode())
        binary.extend(payload)
    item = dict(schema=1, world=2, rank=rank, state_width=4, state_encoding="signed_int64_le_vectors",
                graph_digest=graph.digest(), archive_status=report["status"], completed_through_depth=len(sizes)-1 if sizes else None,
                rows=len(binary)//32)
    for field, name, data in (("states", "states.bin", binary), ("layers", "layers.jsonl", index)):
        (folder / name).write_bytes(data)
        item[field] = dict(file=name, bytes=len(data), sha256=sha256(data).hexdigest())
    path = folder / "manifest.json"
    raw = json.dumps(item).encode()
    path.write_bytes(raw)
    return dict(item, path=str(path.resolve()), manifest="states-all/manifest.json", manifest_sha256=sha256(raw).hexdigest())


@pytest.mark.parametrize("case", [
    "complete", "shallower", "refused", "native-refusal", "native-refusal-next", "balanced", "timeout", "disagree",
    "archive-complete", "archive-quota", "archive-disk-stop", "archive-disk-longer", "archive-rollback", "archive-stale-ack",
    "archive-disagree", "archive-retire-error", "next-admission-window", "counts-stale-ready",
    "archive-preseed-complete", "archive-preseed-quota", "archive-preseed-root", "archive-preseed-unsealed",
    "archive-registry", "counts-registry", "mapped-reuse", "mapped-reuse-mismatch", "preseed-mapped-reuse",
    "preseed-mapped-refused", "preseed-work-deadline",
])
def test_cluster_production_capacity_restart(tmp_path, monkeypatch, case):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from multigpubfs import distributed_launch, launch, memory_admission, native_distribution
    from multigpubfs.host_memory import STATE_ARCHIVE_DISK_ENV, archive_finalization_reserve
    from multigpubfs.traversal_receipt import iter_archived_states, write_state_archive

    graph = GraphDefinition.permutation([[1, 0, 2, 3], [0, 2, 1, 3], [0, 1, 3, 2]], [0, 1, 2, 3])
    layers = [1, 3, 5, 6, 5, 3, 1]
    preset = "balanced" if case == "balanced" else "maxmemory"
    first = "balanced_default" if preset == "balanced" else "capacity_default"
    dense = memory_admission.TraversalMemory("permutation_bitmap", "atomic", "DENSE", {"bitmap_frontier": "dense"})
    hashed = memory_admission.TraversalMemory("segmented24", "batch", "HASH", {})
    next_window = case == "next-admission-window"
    after_refusal = case == "native-refusal-next" or next_window
    if next_window:
        import time
        from types import SimpleNamespace
        from multigpubfs import cluster as cluster_module

        elapsed = [0]
        monkeypatch.setattr(cluster_module, "time", SimpleNamespace(
            monotonic=lambda: time.monotonic() + elapsed[0], sleep=time.sleep,
            perf_counter=lambda: time.perf_counter() + elapsed[0]))
    warp = memory_admission.TraversalMemory("segmented24", "warp", "HASH_WARP", {})
    replay_mismatch = case == "mapped-reuse-mismatch"
    preseed = case.startswith("preseed-")
    archive_preseed = case.startswith("archive-preseed-")
    world = 4 if preseed else 2
    initial_failures = {}
    mapped_reuse = case == "mapped-reuse" or replay_mismatch or preseed
    available = {first, "hash_index_mapped" if mapped_reuse else "ranked_dense"}
    if after_refusal:
        available.add("balanced_default")
    archive = case.startswith("archive-")
    if case.endswith("-registry"):
        from multigpubfs import profile_selection

        monkeypatch.setenv("MGBFS_PROFILE_REGISTRY", "test-only")
        monkeypatch.setattr(profile_selection, "cluster_rank_hardware", lambda *a, **k: {})

        def registry(*args, save_all_states, archive_volumes, **kwargs):
            assert save_all_states is archive
            if archive:
                assert len(archive_volumes) == 2 and all(archive_volumes)
            return (profile_selection.RegistryRecipe(hashed, {"MGBFS_SEGMENT_QUEUE_CAP": "777"}, {},
                                                      "maxmemory", {}),
                    {"status": "LIVE_ADMITTED_REGISTRY_PROFILE", "result_contract": "STATE_ARCHIVE" if archive else "LAYER_COUNTS"})

        monkeypatch.setattr(profile_selection, "select_registry_recipe", registry)
    disk_cap = archive_finalization_reserve(4) + (720 if case == "archive-quota" else 16384)
    environment = {}
    if archive:
        monkeypatch.setenv("MGBFS_ARTIFACT_ROOT", str(tmp_path))
        environment[STATE_ARCHIVE_DISK_ENV] = str(disk_cap)
    if case == "archive-preseed-quota":
        from multigpubfs.cluster import _archive_volume

        def changed_volume(directory, env):
            volume = _archive_volume(directory, env)
            if initial_failures and directory != tmp_path:
                volume["free"] = 1  # Only the remote writer loses its free space.
            return volume

        monkeypatch.setattr("multigpubfs.cluster._archive_volume", changed_volume)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(native_distribution, "native_runtime", lambda *_a, **_k: ("native", environment.copy()))
    monkeypatch.setattr(launch, "_require_memory_backend", lambda *_: {
        "segmented_network_agreement_v1": True, "segmented_exact_exchange_v1": True,
        "graph_save_all_states_v1": archive, "graph_profile_state_archive_v1": archive,
        "graph_state_archive_rank_budget_v1": archive,
        **({"segmented_hash_series_v1": True, "segmented_strategies_v1": {"batch": True}} if mapped_reuse else {}),
    })
    monkeypatch.setattr(distributed_launch, "_native_artifact_hashes", lambda *_: {"native": "bin", "cuda": "lib"})

    def resolve(_graph, arm_preset, *_args, **_kwargs):
        return warp if after_refusal and arm_preset == "balanced" else hashed

    monkeypatch.setattr(memory_admission, "resolve_traversal_memory", resolve)
    monkeypatch.setattr(memory_admission, "automatic_dense", lambda *_a, **_k: (dense, (24, False)))
    launches = [[] for _ in range(world)]
    admissions = []
    if mapped_reuse:
        from multigpubfs import host_memory
        from threading import local

        # The 2+2 case has two independent RAM budgets and repeated CUDA
        # ordinals. Keep instrumentation indexed by global rank.
        worker = local()

        def device_for_rank(peer):
            worker.rank = peer.placement.rank
            return peer.placement.local_rank

        monkeypatch.setattr(Cluster, "_local_device", device_for_rank)
        monkeypatch.setattr(host_memory, "mapped_hash_inventory", lambda: (f"node-{worker.rank // 2}", 2 << 30))
        rank_plan = dict(world=world, shards=4, batch=16, queue_capacity=64, capacity=1024,
                         state_bytes=24, history_algorithm="HASH")
        plan = dict(plan=rank_plan, rank_plans=[rank_plan] * world,
                    owner_cuts=[(i << 32) // world for i in range(world + 1)])
        pilots, readmissions, completed = [], [], [[] for _ in range(world)]

        def native_plan(_native, env, _definition, _directory, inventory, shards, batch):
            # Only the coordinator runs the live native query for all ranks.
            assert (shards, batch) == (4, 16)
            assert env["MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES"] == "0"
            readmissions.append([row["free_bytes"] for row in inventory])
            return plan

        monkeypatch.setattr(distributed_launch, "_execution_graph_plan", native_plan)

    def preflight(_graph, _native, candidates, inventory, *_args, **_kwargs):
        admissions.append([row["free_bytes"] for row in inventory])
        if len(admissions) == 1 or mapped_reuse and len(admissions) == 3:
            assert available <= candidates.keys()
            return {k: k in available for k in candidates}, {}
        if replay_mismatch and len(admissions) == 4:
            assert list(candidates) == [first]
            return {first: True}, {}
        if mapped_reuse:
            assert list(candidates) == ["hash_index_mapped"]
            if case == "preseed-mapped-refused":
                return {"hash_index_mapped": False}, {"hash_index_mapped": {"reason": "SEGMENTED_NO_CAPACITY"}}
            return {"hash_index_mapped": True}, {}
        if after_refusal and len(admissions) == 3:
            assert list(candidates) == ["balanced_default"]
            return {"balanced_default": True}, {}
        assert list(candidates) == ["ranked_dense"]
        if next_window:
            elapsed[0] += 31
            return {"ranked_dense": False}, {"ranked_dense": {"reason": "DENSE_BITMAP_NO_VRAM"}}
        return {"ranked_dense": case != "refused"}, {}

    def profile(*_args, candidates, **_kwargs):
        assert not case.endswith("-registry")
        assert set(candidates) == available
        if mapped_reuse:
            pilots.append(_args[6].placement.rank)
        return {"selected": first, "evidence": {"status": "MEASURED", "selected": first, "candidates": candidates,
                                               "cpu_prefix": {"layer_sizes": layers[:2]}}}

    def inventory(_cluster, _native, _env, rank, *, timeout=60):
        index = _cluster.placement.rank
        free = (8, 6, 5, 5)[len(launches[index])]
        if preseed:
            # The warm query fits the winner's 6-1 GiB headroom, but not
            # the refused initial configuration's 8-1 GiB.
            warm = len(launches[index]) >= 2
            return dict(device=rank, uuid=f"gpu-{index}", free_bytes=free << 30, nccl_warmed=warm,
                        physical_free_bytes=free << 30, additional_reserve_bytes=0 if warm else 1 << 30,
                        cold_additional_reserve_bytes=1 << 30)
        return {"device": rank, "free_bytes": free << 30, "physical_free_bytes": 8 << 30,
                "additional_reserve_bytes": 0, "cold_additional_reserve_bytes": 0}

    def run(_graph, output, *, device, memory_backend, **options):
        if output is None:
            env = options["_native_env"].copy() if mapped_reuse else {}
            return dict(env, MGBFS_MEMORY_PRESET=options["memory_preset"],
                        MGBFS_SEGMENT_STRATEGY=options["segment_strategy"])
        output.mkdir(parents=True)
        if mapped_reuse:
            assert device == worker.rank % 2
            device = worker.rank
        launches[device].append(options)
        if (preseed or archive_preseed) and len(launches[device]) == 1:
            from multigpubfs.process_control import NativeGraphAdmissionError

            assert options["_external_recover_preseed"] is True
            if archive_preseed:
                assert options["save_all_states"] and len(options["_external_attempt_token"]) == 32
            else:
                assert "_external_attempt_token" not in options and not options.get("save_all_states")
            (output / "failure-evidence").mkdir()
            (output / "failure-evidence" / "rank.txt").write_text(str(device))
            failure = NativeGraphAdmissionError("refused before seed", "SEGMENTED_BATCH_ROUTE_ADMISSION")
            failure.drained_rank_output = output.absolute()
            initial_failures[device] = failure
            raise failure
        (output / "states.json").write_text(memory_backend, encoding="utf-8")
        if len(launches[device]) == 1:
            assert memory_backend == hashed.backend
            detail = dict(reason="hash_lookup_series_limit", completed_depth=2, series=65, limit=64)
            if mapped_reuse:
                assert "MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES" not in options["_native_env"]
                detail = dict(reason="segment_budget", completed_depth=2)
            return dict(status="INCOMPLETE", reason="TIME_LIMIT" if case == "timeout" else "RESOURCE_10",
                        layer_sizes=layers[:3], segment_memory_by_rank=[{"resource_detail": detail}, {}],
                        **({"graph_digest": graph.digest()} if mapped_reuse else {}))
        if mapped_reuse:
            assert memory_backend == hashed.backend and options["segment_strategy"] == "batch"
            if replay_mismatch and len(launches[device]) == 4:
                # Both ranks report the same wrong tail with the right total.
                (output / "states.json").write_text("incorrect", encoding="utf-8")
                sync.wait()
                return dict(graph_digest=graph.digest(), status="COMPLETE", reason="FRONTIER_EXHAUSTED",
                            layer_sizes=layers[:3] + [5, 6, 3, 1], states_sha256="shared")
            assert options["_native_env"]["MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES"] == "0"
            assert options["_native_env"]["MGBFS_SEGMENT_HASH_HOST_BYTES"] == str(256 << 20)
            if replay_mismatch and len(launches[device]) == 3:
                assert options["_external_admission"]["plan"] == plan
                return dict(graph_digest=graph.digest(), status="INCOMPLETE", reason="LAYER_CAPACITY_LIMIT",
                            layer_sizes=layers[:3])
            result = dict(plan, graph_digest=graph.digest(), world=world, status="COMPLETE",
                          reason="FRONTIER_EXHAUSTED", layer_sizes=layers.copy(), states_sha256="shared",
                          backend="EXPERIMENTAL_SEGMENTED24", segment_strategy="batch",
                          segment_memory_by_rank=[
                              dict(rank=i, segment_strategy="batch", resident_codec="wide", admitted_batch=16,
                                   actual_queue_capacity=64, admitted_owner_cuts=plan["owner_cuts"],
                                   hash_snapshot_mapped_host_installations=i+1) for i in range(world)])
            completed[device].append(result)
            return result
        if next_window or after_refusal and len(launches[device]) == 3:
            assert (memory_backend, options["segment_strategy"]) == (warp.backend, "warp")
        else:
            assert memory_backend == dense.backend
        if len(launches[device]) == 2 and case in {"native-refusal", "native-refusal-next"}:
            from multigpubfs.process_control import NativeGraphAdmissionError

            assert options["_external_recover_preseed"] is True
            error = NativeGraphAdmissionError("live admission", "DENSE_BITMAP_NO_VRAM")
            error.drained_rank_output = output.absolute()
            raise error
        if case == "shallower":
            return dict(status="INCOMPLETE", reason="TIME_LIMIT", layer_sizes=layers[:2])
        if case in ("archive-disk-stop", "archive-disk-longer", "archive-preseed-unsealed"):
            failed = {"archive-disk-stop": 3, "archive-disk-longer": 4, "archive-preseed-unsealed": 0}[case]
            return dict(status="INCOMPLETE", reason="STATE_ARCHIVE_DISK_BUDGET", layer_sizes=layers[:failed + 1],
                        state_archive_failed_depth=failed)
        return dict(status="COMPLETE", reason="FRONTIER_EXHAUSTED", layer_sizes=layers,
                    states_sha256=str(device) if case in ("disagree", "archive-disagree") else "shared")

    sync = Barrier(2, timeout=5)
    manifests, locators, quotas = {}, {}, {}

    def export(_graph, output, *, device, **options):
        result = run(_graph, output, device=device, **options)
        if output is None:
            return result
        assert options.get("save_all_states") is True
        attempt = len(launches[device])
        quotas[attempt, device] = int(options["_native_env"][STATE_ARCHIVE_DISK_ENV])
        manifests[attempt, device] = _external_rank_archive(output, graph, device, result,
                                                            wrong_start=case == "archive-preseed-root")
        sync.wait()
        result.update(world=2, graph_digest=graph.digest())
        result.setdefault("segment_memory_by_rank", [{}, {}])
        for i, row in enumerate(result["segment_memory_by_rank"]):
            row["state_archive_disk_budget_bytes"] = quotas[attempt, i]
        if device == 0:
            locators[attempt] = write_state_archive(output, result, [manifests[attempt, i] for i in range(2)])
        sync.wait()
        result["state_archive"] = locators[attempt]
        return result

    monkeypatch.setattr(distributed_launch, "preflight_execution_candidates", preflight)
    monkeypatch.setattr(distributed_launch, "profile_external_execution", profile)
    monkeypatch.setattr(Cluster, "inventory", inventory)
    monkeypatch.setattr(launch, "run_graph", export if archive else run)
    if case == "preseed-work-deadline":
        recover = Cluster._recover_capacity

        def after_work_deadline(peer, path, prefix, report, selection, configs, admitted, started, seconds, *args, **kwargs):
            # Account for a spent work budget without sleeping in a control test.
            return recover(peer, path, prefix, report, selection, configs, admitted, started - seconds,
                           seconds, *args, **kwargs)

        monkeypatch.setattr(Cluster, "_recover_capacity", after_work_deadline)
    port = _port()
    stores = [ControlStore("127.0.0.1", port, rank, "capacity-retry", 5) for rank in range(world)]
    peers = [Cluster(Placement(rank, rank % 2, world, "127.0.0.1", port, port + 1, port + 2, "capacity-retry"),
                     stores[rank], tmp_path) for rank in range(world)]
    target = tmp_path / "bfs"
    if case == "counts-stale-ready":
        put = stores[1].put

        def stale_generation(label, value, **kwargs):
            return put(label, "previous" if label.endswith("/counts-ready/1") else value, **kwargs)

        monkeypatch.setattr(stores[1], "put", stale_generation)
    if case == "archive-stale-ack":
        put = stores[1].put

        def stale_ack(label, value, **kwargs):
            return put(label, "previous" if label.endswith("/published/ack/1") else value, **kwargs)

        monkeypatch.setattr(stores[1], "put", stale_ack)
    if case == "archive-retire-error":
        put = stores[0].put

        def fail_retire(label, value, **kwargs):
            if label.endswith("/published/retire"):
                raise OSError("injected retirement failure")
            return put(label, value, **kwargs)

        monkeypatch.setattr(stores[0], "put", fail_retire)
    if case == "archive-rollback":
        from multigpubfs import capacity_recovery
        exchange = capacity_recovery._exchange_generation

        def fail_publish(path, destination):
            if path.name == "result" and destination == target:
                raise OSError("injected archive publication failure")
            return exchange(path, destination)

        monkeypatch.setattr(capacity_recovery, "_exchange_generation", fail_publish)

    def serve(peer):
        try:
            peer.serve()
        except BaseException as error:
            peer._fail(error)
            raise

    try:
        with ThreadPoolExecutor(max_workers=world - 1) as pool:
            followers = [pool.submit(serve, peer) for peer in peers[1:]]
            try:
                session = open_session(gpus=world, tune="auto")
                report = peers[0].traverse(session, graph, target, preset, 60, save_all_states=archive)
                if mapped_reuse:
                    repeat = peers[0].traverse(session, graph, tmp_path / "repeat", preset, 60)
                peers[0].stop()
                for follower in followers:
                    follower.result(timeout=5)
            except OSError as error:
                if case == "archive-retire-error":
                    assert "injected retirement failure" in str(error)
                    assert error.capacity_attempts[-1]["stage"] == "PUBLISH"
                    assert error.capacity_best_prefix is None
                    assert len(list(iter_archived_states(target, locators[2], 3))) == layers[3]
                    return
                assert case == "archive-rollback" and "injected archive publication failure" in str(error)
                assert error.capacity_attempts[-1]["stage"] == "PUBLISH"
                assert error.capacity_best_prefix["archive_manifest_sha256"] == locators[1]["manifest_sha256"]
                assert len(list(iter_archived_states(target, locators[1], 2))) == layers[2]
                return
            except RuntimeError as error:
                if case == "archive-preseed-root":
                    assert "CLUSTER_CAPACITY_ARCHIVE_ROOT_MISMATCH" in str(error)
                    assert (target / "failure-evidence" / "rank.txt").read_text() == "0"
                    assert not (target / "state-archive.json").exists()
                    return
                if case == "archive-preseed-unsealed":
                    assert error is initial_failures[0]
                    assert error.capacity_blocked == "ARCHIVE_RESTART_UNSEALED"
                    before, trial = error.capacity_attempts
                    assert before["stage"] == "PRE_SEED" and "completed_depth" not in before
                    assert trial["reason"] == "STATE_ARCHIVE_DISK_BUDGET"
                    assert trial["archive_completed_through_depth"] is None
                    assert not (target / "state-archive.json").exists()
                    return
                if case in ("preseed-mapped-refused", "preseed-work-deadline", "archive-preseed-quota"):
                    expected = [dict(candidate=first, status="REFUSED", stage="PRE_SEED",
                                     reason="SEGMENTED_BATCH_ROUTE_ADMISSION")]
                    if case == "preseed-mapped-refused":
                        expected.append(dict(candidate="hash_index_mapped", status="NOT_ADMITTED",
                                             reason="SEGMENTED_NO_CAPACITY"))
                    blocked = "WORK_DEADLINE" if case == "preseed-work-deadline" else None
                    if case == "archive-preseed-quota":
                        blocked = "ARCHIVE_RESTART_BUDGET_UNAVAILABLE"
                        expected.append(dict(candidate="ranked_dense", status="NOT_ADMITTED", reason=blocked))
                        assert not (target / "state-archive.json").exists()
                    failures = [error, *(pending.exception(timeout=5) for pending in followers)]
                    for rank, failure in enumerate(failures):
                        assert failure is initial_failures[rank]
                        assert failure.capacity_attempts == expected
                        assert getattr(failure, "capacity_blocked", None) == blocked
                        assert len(launches[rank]) == 1
                    assert (target / "failure-evidence" / "rank.txt").read_text() == "0"
                    assert not (target / "states.json").exists()
                    return
                if replay_mismatch:
                    assert "EXECUTION_PILOT_PREFIX_MISMATCH" in str(error)
                    assert "EXECUTION_PILOT_PREFIX_MISMATCH" in str(followers[0].exception(timeout=5))
                    assert [len(calls) for calls in launches] == [4, 4]
                    assert (tmp_path / "repeat" / "states.json").read_text(encoding="utf-8") == hashed.backend
                    assert not peers[0]._execution_profiles
                    return
                if case == "counts-stale-ready":
                    assert "CLUSTER_CAPACITY_COUNTS_READY_MISMATCH" in str(error)
                    assert (target / "states.json").read_text(encoding="utf-8") == hashed.backend
                    assert error.capacity_best_prefix["layer_sizes"] == layers[:3]
                    assert error.capacity_attempts[-1]["stage"] == "PUBLISH"
                    return
                if case == "archive-stale-ack":
                    assert "CLUSTER_CAPACITY_ARCHIVE_ACK_MISMATCH" in str(error)
                    assert error.capacity_attempts[-1]["stage"] == "PUBLISH"
                    assert error.capacity_best_prefix["archive_manifest_sha256"] == locators[1]["manifest_sha256"]
                    assert len(list(iter_archived_states(target, locators[1], 2))) == layers[2]
                    return
                if case not in ("disagree", "archive-disagree"):
                    raise
                assert "CLUSTER_CAPACITY_RECOVERY_RECEIPT_MISMATCH" in str(error)
                assert (target / "states.json").read_text(encoding="utf-8") == hashed.backend
                retained, rejected = error.capacity_attempts
                assert retained["candidate"] == first and retained["completed_depth"] == 2
                assert rejected == dict(candidate="ranked_dense", status="ERROR", stage="RETRY",
                                        reason="RuntimeError")
                assert error.capacity_best_prefix["output"] == str(target)
                assert error.capacity_best_prefix["layer_sizes"] == layers[:3]
                assert error.capacity_best_prefix["candidate"] == first
                if archive:
                    best = error.capacity_best_prefix
                    assert best["archive_completed_through_depth"] == 2
                    assert best["archive_manifest_sha256"] == locators[1]["manifest_sha256"]
                    assert len(list(iter_archived_states(target, locators[1], 2))) == layers[2]
                return
        assert case not in ("disagree", "counts-stale-ready", "archive-disagree", "archive-rollback", "archive-stale-ack", "archive-retire-error", "mapped-reuse-mismatch")
        if mapped_reuse:
            initial = report["capacity_recovery"]["attempts"][0]
            if preseed:
                assert case == "preseed-mapped-reuse"
                assert initial == dict(candidate=first, status="REFUSED", stage="PRE_SEED",
                                       reason="SEGMENTED_BATCH_ROUTE_ADMISSION")
                assert (target / "failure-evidence" / "rank.txt").read_text() == "0"
                assert len({calls[1]["_external_attempt_token"] for calls in launches}) == 1
                assert admissions == [[free << 30] * world for free in (8, 6, 5)]
            else:
                assert initial["capacity_stop"] == "SEGMENT_MEMORY_BUDGET"
            assert report["execution_selection"]["cache_store"]["reason"] == "COMPLETED_RECOVERY"
            assert sorted(pilots) == list(range(world)) and readmissions == [[5 << 30] * world]
            assert len(peers[0]._execution_profiles) == 1
            assert repeat["layer_sizes"] == report["layer_sizes"] == layers
            for rank, calls in enumerate(launches):
                assert len(calls) == 3 and calls[-1]["_external_admission"]["plan"] == plan
                assert (calls[-1]["shards"], calls[-1]["_batch"], calls[-1]["autotune"]) == (4, 16, False)
                recovered, warm = completed[rank]
                assert "capacity_recovery" not in warm
                evidence = warm["execution_selection"]
                assert evidence["selected"] == recovered["capacity_recovery"]["selected"] == "hash_index_mapped"
                assert evidence["reused"] and evidence["cache_decision"]["reason"] == "RECOVERY_RECIPE_READMITTED"
                assert evidence["completed_candidate_layer_sizes"] == warm["layer_sizes"] == layers
                assert evidence["production_prefix_confirmed"] and evidence["production_recovery_confirmed"]
                assert evidence["production_geometry_confirmed"] and evidence["production_hash_owner_cuts_confirmed"]
                assert evidence["production_mapped_hash_index_installations_by_rank"] == list(range(1, world + 1))
                if preseed:
                    assert evidence["cache_pressure_change"] == "COMMUNICATOR_WARMED"
                assert evidence["speed_status"] == "UNVERIFIED" and not evidence["attempts"]
            return
        assert not peers[0]._execution_profiles
        if after_refusal:
            recovery = report["capacity_recovery"]
            assert [row["candidate"] for row in recovery["attempts"]] == [first, "ranked_dense", "balanced_default"]
            assert recovery["attempts"][0]["capacity_stop"] == "HASH_SERIES_LIMIT"
            if next_window:
                assert recovery["attempts"][1] == dict(candidate="ranked_dense", status="NOT_ADMITTED",
                                                        reason="DENSE_BITMAP_NO_VRAM")
                assert admissions == [[free << 30] * 2 for free in (8, 6, 6)]
                assert recovery["selected"] == "balanced_default"
                assert report["status"] == "COMPLETE" and report["layer_sizes"] == layers
                assert all([step["segment_strategy"] for step in group] == ["batch", "warp"] for group in launches)
                return
            assert recovery["attempts"][1] == dict(candidate="ranked_dense", status="REFUSED",
                                                    stage="PRE_SEED", reason="DENSE_BITMAP_NO_VRAM")
            assert recovery["selected"] == report["execution_selection"]["selected"] == "balanced_default"
            assert recovery["status"] == report["status"] == "COMPLETE" and report["layer_sizes"] == layers
            assert admissions == [[free << 30] * 2 for free in (8, 6, 5)]
            for group in launches:
                assert [step["segment_strategy"] for step in group] == ["batch", "atomic", "warp"]
                assert [gpu["free_bytes"] for gpu in group[2]["_external_inventory"]] == [5 << 30] * 2
            tokens = [[step["_external_attempt_token"] for step in group[1:]] for group in launches]
            assert tokens[0] == tokens[1] and tokens[0][0] != tokens[0][1]
            return
        done = case in ("complete", "archive-complete", "archive-registry", "counts-registry", "archive-preseed-complete")
        longer = case == "archive-disk-longer"
        retained_retry = done or longer
        backend = dense.backend if retained_retry else hashed.backend
        assert report["layer_sizes"] == (layers if done else layers[:5] if longer else layers[:3])
        assert report["cluster_memory_backend"] == (target / "states.json").read_text(encoding="utf-8") == backend
        assert report["execution_selection"]["selected"] == ("ranked_dense" if retained_retry else first)
        if case in ("timeout", "balanced"):
            assert "capacity_recovery" not in report and len(admissions) == 1
            assert all(len(group) == 1 for group in launches)
            return
        receipt = report["capacity_recovery"]
        if archive:
            locator = report["state_archive"]
            assert locator == locators[2 if retained_retry else 1]
            if longer:
                assert report["status"] == "INCOMPLETE" and report["reason"] == "STATE_ARCHIVE_DISK_BUDGET"
                assert receipt["completed_depth"] == 4 and receipt["archive_completed_through_depth"] == 3
            expected = layers[:4] if longer else report["layer_sizes"]
            assert locator["layer_sizes"] == expected
            for d, n in enumerate(expected):
                assert len(set(iter_archived_states(target, locator, d))) == n
            if archive_preseed:
                assert case == "archive-preseed-complete"
                refused = receipt["attempts"][0].copy()
                evidence = target.parent / refused.pop("evidence_directory")
                assert refused == dict(candidate=first, status="REFUSED", stage="PRE_SEED",
                                       reason="SEGMENTED_BATCH_ROUTE_ADMISSION")
                assert receipt["attempts"][1]["status"] == receipt["status"] == "COMPLETE"
                assert list(iter_archived_states(target, locator, 0)) == [tuple(graph.start)]
                proof = receipt["first_archive_publication"]
                assert proof["manifest_sha256"] == locator["manifest_sha256"]
                assert proof["root_rows_by_rank"] == [1, 0] and proof["completed_through_depth"] == 6
                assert proof["quota_bytes_by_rank"] == [disk_cap] * world
                assert [quotas[2, i] for i in range(world)] == [disk_cap] * world
                tokens = [[step["_external_attempt_token"] for step in group] for group in launches]
                assert tokens[0] == tokens[1] and tokens[0][0] != tokens[0][1]
                assert tokens[1][1] in locator["ranks"][1]["path"]
                assert (evidence / "failure-evidence" / "rank.txt").read_text() == "0"
                remote = Path(manifests[2, 1]["path"]).parents[4] / "worker-1"
                assert (remote / "failure-evidence" / "rank.txt").read_text() == "1"
                assert admissions == [[8 << 30] * world, [6 << 30] * world]
                return
            if case == "archive-quota":
                assert receipt["blocked"] == "ARCHIVE_RESTART_BUDGET_UNAVAILABLE"
                assert receipt["attempts"][-1] == dict(candidate="ranked_dense", status="NOT_ADMITTED",
                                                      reason=receipt["blocked"])
                assert all(len(group) == 1 for group in launches)
                return
            for i in range(2):
                held = sum(manifests[1, i][kind]["bytes"] for kind in ("states", "layers"))
                assert quotas[2, i] == disk_cap - held
            if retained_retry:
                assert launches[1][1]["_external_attempt_token"] in locator["ranks"][1]["path"]
                assert not Path(manifests[1, 1]["path"]).exists()
        assert admissions == [[8 << 30] * 2, [6 << 30] * 2]
        assert receipt["selected"] == report["execution_selection"]["selected"]
        assert receipt["completed_depth"] == len(report["layer_sizes"]) - 1
        assert receipt["attempts"][0]["capacity_stop"] == "HASH_SERIES_LIMIT"
        if case == "refused":
            assert all(len(group) == 1 for group in launches)
            return
        if case.endswith("-registry"):
            first = "registry_archive" if archive else "registry_counts"
            assert report["cluster_profile_registry"]["runtime_geometry"] == "UNVERIFIED"
            for group in launches:
                assert group[0]["_native_env"]["MGBFS_SEGMENT_QUEUE_CAP"] == "777"
                assert group[1]["_native_env"].get("MGBFS_SEGMENT_QUEUE_CAP") != "777"
        assert [row["candidate"] for row in receipt["attempts"]] == [first, "ranked_dense"]
        if case == "native-refusal":
            assert receipt["attempts"][-1]["status"] == "REFUSED"
        assert all(len(group) == 2 for group in launches)
        retries = [group[1] for group in launches]
        assert retries[0]["_external_attempt_token"] == retries[1]["_external_attempt_token"]
        assert 0 < retries[0]["max_seconds"] == retries[1]["max_seconds"] < 60
        assert all([gpu["free_bytes"] for gpu in row["_external_inventory"]] == [6 << 30] * 2 for row in retries)
        if done:
            assert report["execution_selection"]["speed_status"] == "UNVERIFIED"
    finally:
        for store in stores:
            store.close()


def test_cluster_archive_replay_uses_rank_limits_and_shared_free_space():
    from multigpubfs.cluster import _archive_replay_fits

    ranks = [dict(identity=["dev", n], free=120, limit=limit) for n, limit in enumerate((40, 60))]
    history = [dict(disk_bytes=10, archive_disk_bytes=limit) for limit in (40, 60)]
    assert _archive_replay_fits([40, 60], ranks, history)
    assert not _archive_replay_fits([40, 60], [ranks[0], dict(ranks[1], free=119)], history)
    assert not _archive_replay_fits([40, 60], [dict(ranks[0], limit=39), ranks[1]])
    assert not _archive_replay_fits([40, 60], ranks, [history[0], dict(history[1], archive_disk_bytes=59)])


def test_warmed_communicator_keeps_original_pilot_scope_for_balanced():
    from multigpubfs.api import _record_execution_scope

    policy = {"preset": "balanced"}
    evidence = dict(reused=True, scope="FULL_BFS", seconds=23.15, cache_pressure_change="COMMUNICATOR_WARMED",
                    production_archive_prefix_confirmed=True, archive_performance_status="FULL_BFS")
    _record_execution_scope(policy, {"execution_selection": evidence})
    assert policy["execution_comparison_scope"] == "ORIGINAL_PILOT_ONLY"
    assert evidence["pilot_selection_seconds_this_call"] == 0
    assert evidence["archive_performance_status"] == "UNVERIFIED"
    assert evidence["production_archive_prefix_confirmed"] is True


def test_external_cache_pressure_requires_live_headroom_on_every_rank():
    from multigpubfs.cluster import _cache_pressure_policy

    cold = (12286033920, 2 << 30, False)
    warm = (12193759232, 256 << 20, True)
    assert _cache_pressure_policy([cold] * 2, [warm] * 2, "balanced") == "COMMUNICATOR_WARMED"
    assert _cache_pressure_policy([cold] * 2, [warm] * 2, "maxmemory") == "REFUSE"
    assert _cache_pressure_policy([cold] * 2, [warm] * 2, "maxmemory", recovered=True) == "COMMUNICATOR_WARMED"
    assert _cache_pressure_policy([cold] * 2, [warm, (9 << 30, 256 << 20, True)],
                                  "maxmemory", recovered=True) == "REFUSE"
    assert _cache_pressure_policy([cold] * 2, [warm, (9 << 30, 256 << 20, True)], "balanced") == "REFUSE"
    assert _cache_pressure_policy([cold] * 2, [warm] * 2, "maxmemory", completed=True) == "COMMUNICATOR_WARMED"
    assert _cache_pressure_policy([cold] * 2, [warm, (9 << 30, 256 << 20, True)],
                                  "maxmemory", completed=True) == "REFUSE"
    assert _cache_pressure_policy([warm], [cold], "balanced") == "REFUSE"
    assert _cache_pressure_policy([cold, warm], [warm, (9 << 30, 256 << 20, True)], "balanced") == "REFUSE"
    assert _cache_pressure_policy([list(warm)], (warm,), "maxmemory") == "SAME_PRESSURE_CLASS"
    assert _cache_pressure_policy([warm], [(9 << 30, 256 << 20, True)], "maxmemory") == "READMIT_ONLY"


@pytest.mark.parametrize("live_accepts", [True, False, "repartition", "capacity", "archive"])
def test_cluster_carries_geometry_challenger_from_preflight_to_production(tmp_path, monkeypatch, live_accepts):
    from dataclasses import replace
    from multigpubfs import distributed_launch, launch, memory_admission, native_distribution
    from multigpubfs.segmented_profile import batch_profile_geometry

    coordinator = current_thread()
    graph = GraphDefinition.matrix(2, 1, [([1, 1, 0, 1], 4093), ([1, 0, 1, 1], 4093)], [1, 0])
    repartition = live_accepts == "repartition"
    archive = live_accepts == "archive"
    if archive:
        monkeypatch.setenv("MGBFS_ARTIFACT_ROOT", str(tmp_path))
    hash_replay = live_accepts in ("repartition", "capacity")
    baseline = memory_admission.TraversalMemory("segmented24", "warp", "DEFAULT_HASH", {})
    variants = {f"geometry_{shards}": (shards, batch)
                for shards, batch in [(2, 1024), (4, 512), (8, 256), (16, 128)]}
    winner = "geometry_16"
    rank_plan = dict(shards=16, batch=128, world=2, queue_capacity=1024, capacity=4096, state_bytes=16)
    if hash_replay:
        rank_plan['history_algorithm'] = 'HASH'
    admitted_plan = {"plan": rank_plan, "rank_plans": [rank_plan] * 2,
                     "owner_cuts": [0, 1 << 31, 1 << 32], "segment_rows": 4096}
    geometry = dict(shards=16, batch=128, admission=batch_profile_geometry(admitted_plan), segment_rows=4096)
    live_plan = admitted_plan
    if hash_replay:
        geometry['live_hash_owner_map'] = True
    if repartition:
        live_plan = dict(admitted_plan, owner_cuts=[0, 2147685838, 1 << 32])
    elif live_accepts == "capacity":
        live_rank = dict(rank_plan, capacity=8192)
        live_plan = dict(admitted_plan, plan=live_rank, rank_plans=[live_rank] * 2)
    original_readmit = distributed_launch.readmit_external_execution
    physical_free = 9 << 30
    observed = {"derive": [], "preflight": [], "pilot": [], "live": [], "production": {}}
    # The two elementary unipotent moves generate SL(2,F_4093)
    # and preserve the fixed third coordinate in the original chart.
    bound_key = "MGBFS_CERTIFIED_ORBIT_BOUND"
    reachable = 4093**2-1
    def check_bound(settings):
        if live_accepts is True:
            assert settings[bound_key] == f"{graph.digest()}:{reachable}"
        else:
            assert bound_key not in settings

    def derive(definition, _native, arm, env, inventory, deadline, *, scratch):
        assert current_thread() is coordinator and definition.digest() == graph.digest()
        assert arm.memory == baseline and env["MGBFS_SEGMENT_EXACT_EXCHANGE"] == "1"
        check_bound(env)
        assert [row["free_bytes"] for row in inventory] == [physical_free] * 2
        assert scratch == tmp_path
        observed["derive"].append(deadline)
        return {
            key: replace(arm, memory=replace(arm.memory, strategy='warp' if repartition and key == winner else arm.memory.strategy, launch_options={
                "shards": shards, "_batch": batch, **({"owner_lanes": 4} if key == winner else {}),
            }))
            for key, (shards, batch) in variants.items()
        }

    def preflight(_graph, _native, prepare, _inventory, deadline, *, scratch, geometry_by_arm):
        assert current_thread() is coordinator
        assert geometry_by_arm == variants and prepare[winner]()["MGBFS_SEGMENT_OWNER_LANES"] == "4"
        check_bound(prepare[winner]())
        observed["preflight"].append(deadline)
        return dict.fromkeys(prepare, True), {}

    def profile(_graph, _native, envs, _preset, fallback, _inventory, cluster, deadline,
                *, candidates, geometry_by_arm, **_):
        assert _graph.digest() == graph.digest()
        assert fallback == "balanced_default" and candidates[-4:] == list(variants)
        assert not any(row.get("pool_reusable_bytes") for row in _inventory)
        assert geometry_by_arm == variants and envs[winner]["MGBFS_SEGMENT_OWNER_LANES"] == "4"
        check_bound(envs[winner])
        observed["pilot"].append((cluster.placement.rank, deadline))
        evidence = {"status": "MEASURED", "scope": "FULL_BFS", "selected": winner,
                    "selected_rank_geometry": [rank_plan] * 2, "matched_layer_sizes": [1, 2, 3]}
        if archive and len(observed["pilot"]) > 2:
            # The winner exported every layer, but the competing plan hit its
            # disk limit before the selector could attach a capacity_stop.
            evidence["attempts"] = [dict(candidate="balanced_default", reason="STATE_ARCHIVE_DISK_BUDGET")]
        if hash_replay:
            evidence['selected_admitted_hash_owner_cuts'] = admitted_plan['owner_cuts']
            evidence['public_balanced_slowdown_status'] = 'MEASURED'
            evidence['selected_rank_geometry'] = [{key: row[key] for key in (
                'world', 'shards', 'batch', 'queue_capacity', 'capacity', 'state_bytes',
            )} for row in admitted_plan['rank_plans']]
        return {"selected": winner, "geometry": geometry, "evidence": evidence}

    def readmit(_graph, _native, env, inventory, cluster, requested_geometry):
        assert cluster.placement.rank == 0 and env["MGBFS_SEGMENT_OWNER_LANES"] == "4"
        assert requested_geometry == geometry
        check_bound(env)
        observed["live"].append([row["physical_free_bytes"] for row in inventory])
        if hash_replay:
            return original_readmit(_graph, _native, env, inventory, cluster, requested_geometry)
        return admitted_plan if live_accepts else None

    def run_graph(_graph, output, *, device, _native_env, **options):
        check_bound(_native_env)
        if output is None:
            env = _native_env.copy()
            if hash_replay:
                env['MGBFS_SEGMENT_STRATEGY'] = options['segment_strategy']
            if options.get("owner_lanes") is not None:
                env["MGBFS_SEGMENT_OWNER_LANES"] = str(options["owner_lanes"])
            return env
        observed["production"][device] = tuple(options.get(name) for name in (
            "shards", "_batch", "owner_lanes", "_external_admission", "autotune", "segment_rows",
        ))
        if hash_replay:
            assert options['segment_strategy'] == 'warp'
        if options.get("save_all_states"):
            from multigpubfs.traversal_receipt import write_state_archive

            output.mkdir(parents=True, exist_ok=True)
            result = dict(status="COMPLETE", layer_sizes=[1, 2, 3], graph_digest=graph.digest(), world=2,
                          rank_plans=live_plan["rank_plans"])
            write_state_archive(output, result, [
                dict(schema=1, rank=i, world=2, graph_digest=graph.digest(), state_width=2,
                     state_encoding="signed_int64_le_vectors", archive_status="COMPLETE",
                     completed_through_depth=2, rows=count,
                     states=dict(file="states.bin", bytes=count * 16, sha256="a" * 64),
                     layers=dict(file="layers.jsonl", bytes=384, sha256="b" * 64),
                     path=str(output / f"rank-{i}/states-all/manifest.json"),
                     manifest="states-all/manifest.json", manifest_sha256="c" * 64)
                for i, count in enumerate((2, 4))])
            return result
        return {"status": "COMPLETE", "layer_sizes": [1, 2, 3],
                "rank_plans": live_plan['rank_plans'] if options.get("_external_admission") else None,
                **({'owner_cuts': live_plan['owner_cuts'], 'segment_memory_by_rank': [
                    {'admitted_owner_cuts': live_plan['owner_cuts']}] * 2,
                    'backend': 'EXPERIMENTAL_SEGMENTED24', 'world': 2} if hash_replay else {})}

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(native_distribution, "native_runtime", lambda *_a, **_k: ("native", {}))
    history_features = {}
    if live_accepts is True:
        from multigpubfs import host_memory
        history_features = {"segmented_exact_cold_history_rank_budget_v1": True,
                            "segmented_exact_cold_history_v1": True,
                            "segmented_strategies_v1": {"batch": True, "warp": True}}
        # The unrelated disk quota changes with the second inventory. The
        # winning VRAM plan still needs live readmission on both ranks.
        monkeypatch.setattr(host_memory, "cold_history_inventory", lambda *_a, **_k: {"node": "test"})
        monkeypatch.setattr(host_memory, "cold_history_budgets", lambda rows, **_k: tuple(
            host_memory.ColdHistoryBudget(str(tmp_path), 64 << 20, physical_free) for _ in rows))
    monkeypatch.setattr(launch, "_require_memory_backend", lambda *_: {
        **history_features,
        "segmented_network_agreement_v1": True, "segmented_exact_exchange_v1": True,
        "graph_save_all_states_v1": archive, "graph_profile_state_archive_v1": archive,
        "graph_state_archive_rank_budget_v1": archive,
    })
    monkeypatch.setattr(launch, "run_graph", run_graph)
    monkeypatch.setattr(distributed_launch, "_native_artifact_hashes", lambda *_: {"native": "bin", "cuda": "lib"})
    monkeypatch.setattr(distributed_launch, "execution_geometry_arms", derive)
    monkeypatch.setattr(distributed_launch, "preflight_execution_candidates", preflight)
    monkeypatch.setattr(distributed_launch, "profile_external_execution", profile)
    monkeypatch.setattr(distributed_launch, "readmit_external_execution", readmit)
    if hash_replay:
        monkeypatch.setattr(distributed_launch, '_execution_graph_plan', lambda *_args: live_plan)
    monkeypatch.setattr(memory_admission, "resolve_traversal_memory", lambda *_a, **_k: baseline)
    monkeypatch.setattr(memory_admission, "automatic_dense", lambda *_a, **_k: (None, None))
    # Idle storage on just one rank must trigger a collective release and
    # refreshed physical inventory on a miss. A hit keeps the arena.
    idle = {1} if archive else set()
    releases = []

    def release(peer):
        releases.append(peer.placement.rank)
        idle.discard(peer.placement.rank)

    def inventory(peer, _native, _env, device, **_):
        return {
            "device": device, "free_bytes": 10 << 30, "physical_free_bytes": physical_free,
            "pool_reusable_bytes": (1 << 29) if peer.placement.rank in idle else 0,
            "additional_reserve_bytes": 0, "cold_additional_reserve_bytes": 0,
        }

    monkeypatch.setattr(Cluster, "_release_traversal_memory", release)
    monkeypatch.setattr(Cluster, "inventory", inventory)

    port = _port()
    session_id = "geometry-challenger"
    packet_port = port + 3 if live_accepts is True else None
    stores = [ControlStore("127.0.0.1", port, rank, session_id, 5) for rank in range(2)]
    peers = [Cluster(Placement(rank, rank, 2, "127.0.0.1", port, port + 1, port + 2, session_id, packet_port),
                     stores[rank], tmp_path) for rank in range(2)]
    if live_accepts is False:
        from concurrent.futures import ThreadPoolExecutor

        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                follower = pool.submit(peers[1].serve)
                with pytest.raises(RuntimeError, match="EXECUTION_LIVE_ADMISSION_REFUSED"):
                    peers[0].traverse(open_session(gpus=2), graph, tmp_path / "walk", "balanced", None)
                assert follower.exception(timeout=5) is not None
            assert not observed["production"] and not peers[0]._execution_profiles
        finally:
            for store in stores:
                store.close()
        return
    worker = Thread(target=peers[1].serve, daemon=True)
    worker.start()
    try:
        session = open_session(gpus=2)
        source, options = graph, {}
        if live_accepts is True:
            source = GraphDefinition.matrix(3, 1, [
                ([1, 1, 0, 0, 1, 0, 0, 0, 1], 4093),
                ([1, 0, 0, 1, 1, 0, 0, 0, 1], 4093)], [1, 0, 0])

            def choose(rows, features, env, cutoff, *, topology,native_plan_query):
                assert callable(native_plan_query)
                assert current_thread() is coordinator and len(rows) == 2
                assert features["segmented_network_agreement_v1"]
                assert env[bound_key]==f"{source.digest()}:{reachable}"
                return graph, tmp_path / "walk"

            options = dict(_choose_projection=choose, _orbit_bounds={"graph_digest": source.digest(), "certified_reachable_states":reachable})
        report = peers[0].traverse(session, source, tmp_path / "walk", "balanced", None,
                                   save_all_states=archive, **options)
        assert sorted(releases) == ([0, 1] if archive else [])
        releases.clear()
        if archive:
            idle.add(1)
        assert len(observed["derive"]) == 1 and observed["derive"] == observed["preflight"]
        assert sorted(rank for rank, _ in observed["pilot"]) == [0, 1]
        assert dict(observed["pilot"])[0] == observed["derive"][0]
        assert len(observed["live"]) == 1
        if hash_replay:
            binding = {'plan': live_plan, 'artifacts': {'native': 'bin', 'cuda': 'lib'}}
            evidence = report['execution_selection']
            assert evidence['selected'] == winner and evidence['launch_segment_strategy'] == 'warp'
            assert evidence['live_admission']['status'] == 'HASH_RECIPE_READMITTED'
            assert evidence['live_admission']['comparison_scope'] == 'ORIGINAL_PILOT_ONLY'
            assert evidence['live_admission']['geometry_changed'] is True
            assert evidence['live_admission']['pilot_owner_cuts'] == admitted_plan['owner_cuts']
            assert evidence['live_admission']['pilot_rank_geometry'][0]['capacity'] == 4096
            assert evidence['speed_status'] == evidence['public_balanced_slowdown_status'] == 'UNVERIFIED'
            assert evidence['production_hash_recipe_confirmed'] is True
            assert evidence['production_hash_owner_cuts_confirmed'] is True
            assert evidence['production_performance_status'] == (
                'UNVERIFIED_OWNER_CUTS' if repartition else 'UNVERIFIED_AUTO_CAPACITY')
            assert evidence['production_prefix_confirmed'] is True
            assert evidence['production_geometry_confirmed'] is True
            assert 'production_cache_owner_pin_status' not in evidence and peers[0]._execution_profiles
            assert observed['production'] == dict.fromkeys(range(2), (16, 128, 4, binding, False, 4096))

            physical_free = 6 << 30
            repeated = peers[0].traverse(session, graph, tmp_path / "repeated", "balanced", None)
            replay = repeated['execution_selection']
            assert replay['reused'] is True and replay['production_hash_recipe_confirmed'] is True
            assert replay['production_prefix_confirmed'] is True and replay['production_geometry_confirmed'] is True
            assert replay['live_admission']['pilot_owner_cuts'] == admitted_plan['owner_cuts']
            assert replay['speed_status'] == 'UNVERIFIED' and len(observed['pilot']) == 2
            assert observed['live'] == [[9 << 30] * 2, [6 << 30] * 2]
        elif live_accepts:
            binding = {"plan": admitted_plan, "artifacts": {"native": "bin", "cuda": "lib"}}
            assert report["execution_selection"]["selected"] == winner
            assert report["execution_selection"]["production_geometry_confirmed"]
            assert observed["production"] == dict.fromkeys(range(2), (16, 128, 4, binding, False, 4096))

            # Resident storage reduces physical free VRAM but the reusable
            # allocation and current plan still fit on both ranks.
            physical_free = 6 << 30
            observed["production"].clear()
            bound_options = {"_orbit_bounds": {"graph_digest": graph.digest(), "certified_reachable_states": reachable}} if live_accepts is True else {}
            repeated = peers[0].traverse(session, graph, tmp_path / "repeated", "balanced", None,
                                         save_all_states=archive, **bound_options)
            assert repeated["execution_selection"]["reused"] is True
            assert repeated["execution_selection"]["production_prefix_confirmed"] is True
            assert repeated["execution_selection"]["production_performance_status"] == "UNVERIFIED_PRESSURE"
            assert repeated["execution_selection"]["speed_status"] == "UNVERIFIED"
            assert len(observed["pilot"]) == 2
            assert observed["live"] == [[9 << 30] * 2, [6 << 30] * 2]
            assert observed["production"] == dict.fromkeys(range(2), (16, 128, 4, binding, False, 4096))

            if archive:
                assert repeated["execution_selection"]["production_archive_prefix_confirmed"]
                assert repeated["execution_selection"]["cache_decision"]["status"] == "HIT"
                assert not releases and idle == {1}
                from multigpubfs import cluster
                original_volume = cluster._archive_volume

                def pressure(directory, env):
                    return dict(original_volume(directory, env), free=1)

                monkeypatch.setattr(cluster, "_archive_volume", pressure)
                changed = peers[0].traverse(session, graph, tmp_path / "tight", "balanced", None,
                                            save_all_states=True, _release_idle_traversal=True)
                assert sorted(releases) == [0, 1] and not idle
                assert changed["execution_selection"]["cache_decision"]["reason"] == "ARCHIVE_DISK_RESERVE_REFUSED"
                assert changed["execution_selection"]["production_archive_prefix_confirmed"] is True
                assert changed["execution_selection"]["cache_store"]["reason"] == "ARCHIVE_PILOT_FAILED"
                assert not peers[0]._execution_profiles
            else:
                changed = peers[0].traverse(session, graph, tmp_path / "changed-limit", "balanced", 90, **bound_options)
            assert "reused" not in changed["execution_selection"]
            assert len(observed["pilot"]) == 4
        peers[0].stop()
        worker.join(5)
        assert not worker.is_alive()
    finally:
        for store in stores:
            store.close()


def test_external_execution_cache_pins_consensus_live_hash_owner_weights(tmp_path, monkeypatch):
    from copy import deepcopy
    from types import SimpleNamespace

    from multigpubfs import distributed_launch
    from multigpubfs.execution_selection import confirms_execution
    from multigpubfs.launch import _PACKET_ADDR
    from multigpubfs.segmented_profile import batch_profile_geometry

    graph = GraphDefinition.matrix(2, 1, [([2, 0, 0, 1], 127), ([2, 1, 0, 1], 127)], [0, 1])
    cluster = SimpleNamespace(scratch=tmp_path)
    shape = dict(world=2, shards=8, batch=128, queue_capacity=512, capacity=4096, state_bytes=16)
    shapes = [shape, dict(shape, capacity=2048)]
    rank_plans = [dict(item, history_algorithm="HASH", compact_transport=True) for item in shapes]
    planned, realized = [0, 1 << 31, 1 << 32], [0, 3 << 30, 1 << 32]
    plan = dict(plan=rank_plans[1], rank_plans=rank_plans, owner_cuts=planned)
    geometry = dict(shards=8, batch=128, admission=batch_profile_geometry(plan))
    env = {"MGBFS_SEGMENT_EXTERNAL_LINK": "1", _PACKET_ADDR: "127.0.0.1:1234"}
    evidence = dict(status="MEASURED", scope="FULL_BFS", selected="balanced_default",
                    matched_layer_sizes=[1, 2, 3], selected_rank_geometry=shapes,
                    selected_admitted_hash_owner_cuts=realized)

    def production(cuts, **extra):
        return dict(status="COMPLETE", backend="EXPERIMENTAL_SEGMENTED24", world=2,
                    layer_sizes=[1, 2, 3], owner_cuts=cuts, rank_plans=plan["rank_plans"],
                    segment_memory_by_rank=[
                        dict(admitted_owner_cuts=cuts, admitted_owner_weight_rows=weight, **extra)
                        for weight in (300, 100)
                    ])

    def cache(report, *, candidate_env=env, capable=True, measured=evidence):
        return distributed_launch.cache_external_execution_geometry(
            geometry, plan, report, measured, candidate_env, owner_pin_capable=capable,
        )

    report = production(realized)
    assert confirms_execution(evidence, report)
    cached = cache(report)
    assert cached["owner_weights"] == [300, 100] and cached["cache_owner_pin"]
    assert cached["admission"][0] == realized
    assert "owner_weights" not in geometry and plan["owner_cuts"] == planned
    assert cache(report, capable=False) is geometry
    assert cache(report, candidate_env={}) is geometry
    assert cache(dict(report, state_archive={})) is geometry
    assert cache(dict(report, rank_plans=rank_plans[::-1])) is geometry
    assert cache(report, measured=dict(evidence, selected_compact_carousel_shape={})) is geometry
    mismatched = deepcopy(report)
    mismatched["segment_memory_by_rank"][1]["admitted_owner_weight_rows"] = 101
    assert cache(mismatched) is geometry
    mismatched["segment_memory_by_rank"][1]["admitted_owner_weight_rows"] = 1 << 64
    assert cache(mismatched) is geometry

    changed_plan = dict(plan, owner_cuts=[0, 1 << 30, 1 << 32])
    monkeypatch.setattr(distributed_launch, "_execution_graph_plan", lambda *_args: changed_plan)
    assert distributed_launch.readmit_external_execution(graph, "mgbfs", env, [{}] * 2, cluster, geometry) is None
    admitted = distributed_launch.readmit_external_execution(graph, "mgbfs", env, [{}] * 2, cluster, cached)
    assert admitted["segmented_owner_weights"] == [300, 100] and admitted["owner_cuts"] == realized

    # Live pressure can change the automatic extent capacity even with the
    # same compact owner map. The pin and speed proof are separate contracts.
    pinned = dict(cached, live_hash_owner_map=True)
    replay = deepcopy(evidence)
    fresh = deepcopy(admitted)
    fresh["rank_plans"][0]["capacity"] += 128
    assert distributed_launch.bind_hash_recipe_replay(replay, pinned, fresh)
    actual = production(realized, owner_weights_pinned=True)
    actual["rank_plans"] = fresh["rank_plans"]
    assert distributed_launch.bind_hash_recipe_replay(replay, pinned, actual)
    assert confirms_execution(replay, actual)
    assert replay["speed_status"] == "UNVERIFIED"
    for changes in ({"owner_weights_pinned": False}, {"admitted_owner_weight_rows": 99},
                    {"admitted_owner_cuts": planned}):
        changed = deepcopy(actual)
        changed["segment_memory_by_rank"][1].update(changes)
        assert not distributed_launch.bind_hash_recipe_replay(replay, pinned, changed)
    actual["rank_plans"][0]["queue_capacity"] //= 2
    assert not distributed_launch.bind_hash_recipe_replay(replay, pinned, actual)

    for cuts, accepted, status in (
        (realized, True, "PIN_ACCEPTED"),
        (realized, False, "LIVE_FALLBACK_MATCHED_CUTS"),
        (planned, False, "LIVE_FALLBACK_CHANGED_CUTS"),
    ):
        output = production(cuts, owner_weights_pinned=accepted)
        assert confirms_execution(evidence, output) is (cuts == realized)
        assert distributed_launch.execution_cache_owner_pin_status(output, evidence) == status


@pytest.mark.parametrize("pin_verified", [True, False])
def test_external_capacity_recovery_replays_the_winning_trial(tmp_path, monkeypatch, pin_verified):
    from contextlib import nullcontext
    from time import monotonic, perf_counter
    from types import SimpleNamespace

    from multigpubfs import distributed_launch, execution_selection, external_pilots, gpu_memory
    from multigpubfs.launch import _pin_segmented_owner_weights
    from multigpubfs.memory_admission import COMPACT_CAROUSEL_ARM
    from multigpubfs.segmented_profile import batch_profile_geometry

    graph = GraphDefinition.matrix(2, 1, [([2, 0, 0, 1], 127), ([2, 1, 0, 1], 127)], [0, 1])
    cluster = SimpleNamespace(placement=SimpleNamespace(rank=0, world=2), sequence=1,
                              scratch=tmp_path, store=None, _local_device=lambda: 0)
    rank_plan = {"world": 2, "shards": 8, "batch": 128, "queue_capacity": 512}
    admission = {"plan": rank_plan, "rank_plans": [rank_plan] * 2, "owner_cuts": [0, 1 << 31, 1 << 32],
                 "graph_digest": graph.digest()}
    weights = [1920, 1080]
    pinned_plan = _pin_segmented_owner_weights(admission, weights)
    control = "hash_generation_control"
    depth_sizes = [1, 2, 4, 8]
    receipt = {"status": "INCOMPLETE", "reason": "PROFILE_LAYER_LIMIT", "layer_sizes": depth_sizes,
               "physical_peak_bytes_by_rank": [512, 512], "compact_hash_pin_shape": (
        {"owner_weights_pinned": True, "owner_cuts": pinned_plan["owner_cuts"]} if pin_verified else None
    )}
    inventory = [{"physical_free_bytes": 1024, "cold_additional_reserve_bytes": 0}] * 2

    def trials(_store, _rank, _world, _deadline, admit, launch, choose, **_):
        def probe(variant, cutoff):
            plan, request = admit(variant, cutoff)
            assert request["native_config"]["segment_rows"] == 135
            return plan, [launch("trial", request, cutoff)]

        return choose(perf_counter() + 10, probe)

    def select(_graph, _candidates, _preset, deadline, launch, **_):
        report = launch(control, None, 4, deadline)
        assert report["physical_work_identity"] == {
            "graph_digest": graph.digest(), "status": "INCOMPLETE", "reason": "PROFILE_LAYER_LIMIT",
            "layer_sizes": depth_sizes, "result_contract": "LAYER_COUNTS",
        }
        evidence = dict(status="CAPACITY_FALLBACK_UNVERIFIED", speed_status="UNVERIFIED", selected=control,
                        capacity_recovery={"candidate": control, "layer_sizes": depth_sizes, "complete": False})
        execution_selection._bind_selected_pilot(evidence, report)
        return control, evidence

    def plan(_native, env, _graph_path, _directory, live, shards, batch, *, raise_refusal=False):
        assert env["MGBFS_SEGMENT_MAX_ROWS"] == "135"
        assert len(live) == 2 and (shards, batch) == (8, 128)
        return admission

    def launch_trial(_store, _label, _config, _cutoff, *, env, **_):
        assert env["MGBFS_SEGMENT_MAX_ROWS"] == "135"
        return {}

    monkeypatch.setattr(external_pilots, "run_execution_trials", trials)
    monkeypatch.setattr(external_pilots, "launch_trial", launch_trial)
    monkeypatch.setattr(gpu_memory, "sample_local_peak", lambda *_: nullcontext({}))
    monkeypatch.setattr(execution_selection, "choose_execution", select)
    monkeypatch.setattr(distributed_launch, "_execution_prefix", lambda *_: receipt.copy())
    monkeypatch.setattr(distributed_launch, "compact_hash_group_geometry", lambda *_a, **_k: {
        "arms": [control, COMPACT_CAROUSEL_ARM], "shards": 8, "batch": 128,
        "owner_weights": weights, "segment_rows": 135,
    })
    monkeypatch.setattr(distributed_launch, "_execution_graph_plan", plan)
    environments = dict.fromkeys((control, COMPACT_CAROUSEL_ARM), {"MGBFS_SEGMENT_MAX_ROWS": "4294967296"})
    result = distributed_launch.profile_external_execution(
        graph, "mgbfs", environments, "balanced", "balanced_default", inventory, cluster, monotonic() + 10,
        dense_domains={}, owner_pin_capable=True,
    )
    geometry = result["geometry"]
    assert (geometry["shards"], geometry["batch"], geometry["segment_rows"]) == (8, 128, 135)
    evidence = result["evidence"]
    assert result["selected"] == control and evidence["speed_status"] == "UNVERIFIED"

    fresh = distributed_launch.readmit_external_execution(graph, "mgbfs", {}, inventory, cluster, geometry)
    if pin_verified:
        assert geometry["admission"] == batch_profile_geometry(pinned_plan)
        assert geometry["owner_weights"] == weights and fresh == dict(pinned_plan, segment_rows=135)
        rejected_rank = {"owner_weights_pinned": False, "exact_exchange": True,
                         "packet_transport": {"protocol": "nccl_compact_credit_v1"}}
        production = {"status": "INCOMPLETE", "world": 2, "layer_sizes": depth_sizes,
                      "owner_cuts": admission["owner_cuts"], "rank_plans": [rank_plan] * 2,
                      "segment_memory_by_rank": [rejected_rank] * 2}
        assert not execution_selection.confirms_execution(evidence, production)
        assert evidence["production_performance_status"] == "UNVERIFIED_GEOMETRY"
    else:
        assert evidence["capacity_recovery_replay_status"] == "PILOT_OWNER_PIN_UNVERIFIED"
        assert "owner_weights" not in geometry and geometry["admission"] is None
        assert fresh == dict(admission, segment_rows=135)


@pytest.mark.parametrize('hash_history', [False, True])
def test_external_cold_pilots_honor_compiled_launch_geometry(tmp_path, monkeypatch, hash_history):
    from time import monotonic, perf_counter
    from types import SimpleNamespace

    from multigpubfs import distributed_launch, execution_selection, external_pilots, shard_policy
    from multigpubfs.segmented_profile import _pilot_evidence

    graph = GraphDefinition.permutation([[1, 0, 2]], [0, 1, 2])
    cluster = SimpleNamespace(placement=SimpleNamespace(rank=0, world=2), sequence=1,
                              scratch=tmp_path, store=None, _local_device=lambda: 0)
    inventory = [dict(device=rank, free_bytes=1024, physical_free_bytes=1024, cold_additional_reserve_bytes=0)
                 for rank in range(2)]
    requests = []
    recipe = {"coordinate_codec": "cyclic-phase-product-v1", "generation": "materialized", "frontier_bits": 3}
    expected_recipes = {"pinned": recipe}
    peer_batch = 64

    def plan(_native, env, _definition, _directory, _inventory, shards, batch=None, **_options):
        arm = env["arm"]
        requests.append((arm, shards, batch))
        local = [dict(world=2, shards=shards, batch=rows, queue_capacity=rows * 2) for rows in (
            (batch, batch) if batch is not None else (32, peer_batch)
        )]
        # The same legacy graph-plan sizes both native backends. On
        # bitmap the HASH field and its cuts do not describe execution.
        local = [dict(row, history_algorithm='HASH') for row in local]
        if arm == "mismatch":
            local[1]["shards"] += 1
        return dict(graph_digest=graph.digest(), devices=[0, 1], plan=local[0], rank_plans=local,
                    owner_cuts=[0, 1 << 31, 1 << 32])

    def trials(_store, _rank, _world, _deadline, admit, _launch, choose, **_options):
        for arm, expected in (("auto", (8, 32)), ("pinned", (1, 32)), ("explicit", (4, 16))):
            admission, request = admit((arm, 1, False), perf_counter() + 5)
            assert (admission["plan"]["shards"], admission["plan"]["batch"]) == expected
            assert request["native_config"]["rank_plans"] == admission["rank_plans"]
            assert request["native_config"]["owner_cuts"] == (admission["owner_cuts"] if hash_history else None)
        assert admit(("mismatch", 1, False), perf_counter() + 5) is None

        def probe(variant, cutoff):
            admission, _ = admit(variant, cutoff)
            reports = [
                dict(status="COMPLETE", reason="EXHAUSTED", layer_sizes=[1, 1], layer_committed_seconds=[0, 0.5],
                     graph_digest=admission["graph_digest"], plan=rank_plan, rank=rank, world=2, device=rank,
                     backend="EXPERIMENTAL_SEGMENTED24" if hash_history else "EXPERIMENTAL_PERMUTATION_BITMAP",
                     segment_strategy="atomic", bfs_seconds=0.5,
                     segment_memory={"admitted_batch": rank_plan["batch"],
                                     **({'admitted_owner_cuts': admission['owner_cuts']} if hash_history else {})})
                for rank, rank_plan in enumerate(admission["rank_plans"])
            ]
            bad_rank = dict(reports[1], segment_memory=dict(reports[1]["segment_memory"], admitted_batch=peer_batch + 1))
            with pytest.raises(RuntimeError, match="EXTERNAL_PROFILE_RANK_GEOMETRY_MISMATCH"):
                distributed_launch._execution_prefix(admission, [reports[0], bad_rank])
            with pytest.raises(RuntimeError, match="EXTERNAL_PROFILE_RANK_GEOMETRY_MISMATCH"):
                _pilot_evidence(admission, reports, requested_batch=32)
            return admission, reports

        return choose(perf_counter() + 5, probe)

    def select(_graph, _candidates, _preset, deadline, collect, **_options):
        assert _options["dense_recipes"] == expected_recipes
        report = collect("pinned", None, 1, deadline)
        evidence = {"status": "MEASURED"}
        execution_selection._bind_selected_pilot(evidence, report)
        return "pinned", evidence

    geometry = {"pinned": (1, None), "explicit": (4, 16), "mismatch": (1, None)}
    environments = {arm: {"arm": arm, "MGBFS_SEGMENT_MAX_ROWS": "32"} for arm in ("auto", *geometry)}
    if not hash_history:
        for env in environments.values():
            env["MGBFS_EXPERIMENTAL_BITMAP"] = "1"
    monkeypatch.setattr(distributed_launch, "_execution_graph_plan", plan)
    monkeypatch.setattr(external_pilots, "run_execution_trials", trials)
    monkeypatch.setattr(execution_selection, "choose_execution", select)
    monkeypatch.setattr(shard_policy, "choose_segmented_shards", lambda *_args, **_options: {"target_shards": 8})
    admitted, excluded = distributed_launch.preflight_execution_candidates(
        graph, "mgbfs", {key: lambda env=env: env for key, env in environments.items()}, inventory,
        monotonic() + 10, scratch=tmp_path, geometry_by_arm=geometry,
    )
    assert admitted == dict.fromkeys(("auto", "pinned", "explicit"), True) | {"mismatch": None}
    assert excluded["mismatch"]["reason"] == "REQUESTED_GEOMETRY_MISMATCH"
    profile = distributed_launch.profile_external_execution(
        graph, "mgbfs", environments, "balanced", "auto", inventory, cluster, monotonic() + 10,
        dense_domains={}, dense_recipes=expected_recipes, geometry_by_arm=geometry,
    )
    preflight = [("auto", 1, None), ("pinned", 1, None), ("explicit", 4, 16), ("mismatch", 1, None)]
    assert requests == preflight + [preflight[0], ("auto", 8, None), *preflight[1:], preflight[1]]
    replay = profile["geometry"]
    assert replay["shards"] == 1 and replay["batch"] is None
    assert replay.get('live_hash_owner_map', False) is hash_history
    assert replay["bitmap"] is not hash_history
    assert replay["admission"][0] == ([0, 1 << 31, 1 << 32] if hash_history else None)
    live = distributed_launch.readmit_external_execution(
        graph, "mgbfs", environments["pinned"], inventory, cluster, replay,
    )
    assert [item["batch"] for item in live["rank_plans"]] == [32, 64]
    assert live["owner_cuts"] == replay["admission"][0]
    changed = dict(environments["pinned"], MGBFS_EXPERIMENTAL_BITMAP="1" if hash_history else "0")
    assert distributed_launch.readmit_external_execution(graph, "mgbfs", changed, inventory, cluster, replay) is None
    peer_batch = 48
    assert distributed_launch.readmit_external_execution(
        graph, "mgbfs", environments["pinned"], inventory, cluster, replay,
    ) is None


@pytest.mark.parametrize('change', ['live_cuts', 'state_bytes', 'queue_capacity', 'history_algorithm', 'owner_pin', 'path'])
def test_live_hash_owner_readmission_keeps_recipe_and_pin_guards(tmp_path, monkeypatch, change):
    from copy import deepcopy
    from types import SimpleNamespace
    from multigpubfs import distributed_launch
    from multigpubfs.segmented_profile import batch_profile_geometry

    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    # Keep the complete native rank shape from the real weighted-admission
    # refusal, including dynamic sizing fields and absent normal-path keys.
    rank = dict(world=2, shards=1, batch=524288, queue_capacity=1048576,
                capacity=134217728, device_bytes=11904876538, driver_graph_reserve_bytes=0,
                elements=2, generator_backend='cuda', generator_bytes=72,
                history_algorithm='HASH', history_layers=1, owner_lanes=0,
                parent_transport=False, sort_candidates=False, sorted_owner_bytes=0,
                state_bytes=8, table_layout='SHARD_HASH_REGIONS_SHARED_OVERFLOW',
                table_slots=536870912)
    original = dict(plan=rank, rank_plans=[rank, rank], owner_cuts=[0, 1 << 31, 1 << 32],
                    path_arena_copies=1, path_workspace_bytes=0, shared_path_queue_bytes=None)
    geometry = dict(shards=1, batch=524288, admission=batch_profile_geometry(original), live_hash_owner_map=True)
    live = deepcopy(original)
    live['owner_cuts'] = [0, 2147685838, 1 << 32]
    if change == 'owner_pin':
        geometry['owner_weights'] = [1, 3]
    elif change == 'path':
        live['path_targets'] = [[0, 1]]
    elif change != 'live_cuts':
        live['rank_plans'][0][change] = {'state_bytes': 24, 'queue_capacity': 256,
                                       'history_algorithm': 'PERMUTATION_BITMAP'}[change]
    monkeypatch.setattr(distributed_launch, '_execution_graph_plan', lambda *_args: live)
    admitted = distributed_launch.readmit_external_execution(
        graph, 'mgbfs', {}, [{}] * 2, SimpleNamespace(scratch=tmp_path), geometry,
    )
    assert admitted is live if change == 'live_cuts' else admitted is None


def test_external_rank_failure_preserves_bounded_native_cause(tmp_path):
    from types import SimpleNamespace

    from multigpubfs.distributed_launch import _native_rank_failure

    log = tmp_path / 'rank-1.log'
    log.write_bytes(b'old context\n' + b'x' * 4096 + b'\nCUDA_JOB_CAUSE\n')
    job = SimpleNamespace(returncode=1, response=None)
    error = str(_native_rank_failure('EXTERNAL_NATIVE_RANK_FAILED', 1, job, log))
    assert error.startswith('EXTERNAL_NATIVE_RANK_FAILED 1 (exit 1)')
    assert error.endswith('CUDA_JOB_CAUSE') and 'old context' not in error

    job.response = {'error': 'RANK_CAPABILITY_MISMATCH'}
    assert str(_native_rank_failure('EXTERNAL_NATIVE_RANK_FAILED', 1, job, log)).endswith(
        'RANK_CAPABILITY_MISMATCH'
    )


@pytest.mark.parametrize("override,expected", [
    ({}, "127.0.0.1:29504"),
    ({"MGBFS_SEGMENT_PACKET_CONTROL_ADDR": "192.0.2.1:41000"}, "192.0.2.1:41000"),
])
def test_cluster_segmented_window_uses_its_assigned_packet_port(tmp_path, monkeypatch, override, expected):
    from multigpubfs import launch, native_distribution

    monkeypatch.delenv("MGBFS_SEGMENT_WINDOW_V1", raising=False)
    monkeypatch.delenv("MGBFS_GENERIC_PATH_COMPACT", raising=False)
    monkeypatch.setenv("MGBFS_NATIVE_DISTRIBUTED_NEAREST", "1")
    monkeypatch.setattr(native_distribution, "native_runtime", lambda _, **_options: ("mgbfs", override))
    monkeypatch.setattr(launch, "_require_memory_backend", lambda *_: {
        "graph_path_segmented_nearest_v1": True,
        "graph_path_segmented_window_v1": True,
        "segmented_network_agreement_v1": True,
    })
    monkeypatch.setattr(Cluster, "_dispatch", lambda self, job, output: job)
    placement = Placement.from_environment({
        "RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "2",
        "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "29500",
    })
    cluster = Cluster(placement, None, tmp_path)
    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    job = cluster.solve(open_session(gpus=2), graph, tmp_path / "routes", {
        "goal_mode": "window", "targets": [[1, 0]],
    })
    assert job["compact_path_packet_address"] == expected


def test_external_planner_uses_live_communicator_reserve():
    from multigpubfs.distributed_launch import _match_resident_reserve

    warm = {"additional_reserve_bytes": 1 << 28}
    cold = {"additional_reserve_bytes": 2 << 30}
    assert _match_resident_reserve({}, [warm, warm])["MGBFS_GENERIC_VRAM_RESERVE_BYTES"] == str(1 << 28)
    with pytest.raises(RuntimeError, match="EXTERNAL_RESIDENT_RESERVE_CONSENSUS"):
        _match_resident_reserve({}, [warm, cold])


def test_coordinator_dispatches_a_sequence_of_jobs(tmp_path, monkeypatch):
    from multigpubfs import launch, native_distribution

    # The coordinator probes the forward solver before dispatching _run.
    # This CPU fixture has two ranks and no packet port.
    for key in (launch._PATH_COMPACT, launch._PATH_SEGMENTED_NEAREST, "MGBFS_NATIVE_DISTRIBUTED_NEAREST"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(native_distribution, "native_runtime", lambda executable, *, devices: ("mgbfs", {}))
    monkeypatch.setattr(launch, "_require_memory_backend", lambda *_: {"graph_path_nearest_distributed_v1": True})

    port = _port()
    stores = [ControlStore("127.0.0.1", port, rank, "test-session", 5) for rank in range(2)]
    peers = [Cluster(Placement(rank, 0, 2, "127.0.0.1", port, port+1, port+2, "test-session"),
                     stores[rank], tmp_path) for rank in range(2)]
    worker_jobs = []

    def run(self, job, output):
        if job["mode"] == "solve":
            assert job["native_nearest"] and not job["native_window"]
        if self.placement.rank != 0:
            worker_jobs.append((job["mode"], self.sequence, Path(output)))
        return self.sequence

    monkeypatch.setattr(Cluster, "_run", run)
    thread = Thread(target=peers[1].serve)
    thread.start()
    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    session = open_session(gpus=2, tune="off")
    try:
        assert peers[0].traverse(session, graph, tmp_path / "walk", "balanced", None) == 0
        with pytest.raises(ValueError, match="PATH_TARGET_SHAPE"):
            peers[0].solve(session, graph, tmp_path / "bad-path", {"targets": [[1]]})
        with pytest.raises(ValueError, match="PATH_DIRECTION"):
            peers[0].solve(session, graph, tmp_path / "bad-path", {"targets": [[1, 0]], "direction": "unknown"})
        with pytest.raises(ValueError, match="PATH_MAX_LINEAGE_BYTES"):
            peers[0].solve(session, graph, tmp_path / "bad-path", {"targets": [[1, 0]], "max_lineage_bytes": -1})
        occupied = tmp_path / "occupied"
        occupied.mkdir()
        (occupied / "keep").touch()
        with pytest.raises(FileExistsError, match="PATH_OUTPUT_NOT_EMPTY"):
            peers[0].solve(session, graph, occupied, {"targets": [[1, 0]]})
        targets = (goal for goal in [[1, 0], [1, 0]])
        assert peers[0].solve(session, graph, tmp_path / "path", {"targets": targets}) == 1
        peers[0].stop()
        thread.join(5)
        assert not thread.is_alive()
        assert [(mode, sequence) for mode, sequence, _ in worker_jobs] == [("traverse", 0), ("solve", 1)]
        assert worker_jobs[0][2] != worker_jobs[1][2]
    finally:
        for store in stores:
            store.close()


def test_caught_dispatch_error_closes_generation(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from multigpubfs import distributed_launch, launch, native_distribution

    port = _port()
    peers = [Cluster(Placement(rank, rank, 2, "127.0.0.1", port, port + 1, port + 2, "failure"),
                     ControlStore("127.0.0.1", port, rank, "failure", 2), tmp_path) for rank in range(2)]

    coordinator = current_thread()
    monkeypatch.setattr(native_distribution, "native_runtime", lambda _, **_options: ("mgbfs", {}))
    monkeypatch.setattr(launch, "_require_memory_backend", lambda *_: {
        "segmented_network_agreement_v1": True, "permutation_bitmap_v1": True,
    })
    monkeypatch.setattr(distributed_launch, "_native_artifact_hashes", lambda *_: {
        "native": "bin", "cuda": "sm80" if current_thread() is coordinator else "sm86",
    })

    def unexpected_inventory(*_):
        pytest.fail("launched a worker before checking the loaded CUDA library")

    monkeypatch.setattr(Cluster, "inventory", unexpected_inventory)

    def serve():
        try:
            peers[1].serve()
        except RuntimeError as error:
            peers[1]._fail(error)
            raise

    try:
        graph = GraphDefinition.permutation([[1, 0]], [0, 1])
        session = open_session(gpus=2)
        with ThreadPoolExecutor(1) as pool:
            worker = pool.submit(serve)
            with pytest.raises(RuntimeError, match="EXTERNAL_GRAPH_NATIVE_OR_PARAMETERS_MISMATCH"):
                peers[0].traverse(session, graph, tmp_path / "walk", "maxmemory", None)
            with pytest.raises(RuntimeError, match="DISTRIBUTED_PEER_ERROR"):
                worker.result(timeout=2)
            with pytest.raises(RuntimeError, match="CLUSTER_GENERATION_CLOSED"):
                peers[0].traverse(session, graph, tmp_path / "retry", "balanced", None)
    finally:
        peers[0].store.close()


@pytest.mark.parametrize("rank_local_budgets,control", [
    (True, None), (False, None), (True, "sparse"), (True, "packed-program"),
    (True, "prefix"), (True, "packed-matching"),
])
def test_cold_history_budget_agreement_preserves_old_workers(tmp_path, monkeypatch, rank_local_budgets,
                                                           control):
    from concurrent.futures import ThreadPoolExecutor

    from multigpubfs import affine_packed, distributed_launch, launch, memory_admission, native_distribution

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    coordinator = current_thread()
    keys = launch._COLD_HISTORY_ENV
    limits = ((str(1 << 20), str(4 << 20)), (str(2 << 20), str(8 << 20)))
    directories = tuple(str(tmp_path / f"rank-{rank}-history") for rank in range(2))
    capabilities = {
        "segmented_network_agreement_v1": True,
        "segmented_exact_cold_history_v1": True,
        "segmented_exact_cold_history_rank_budget_v1": rank_local_budgets,
        memory_admission.BITMAP_AFFINE_SPARSE_ABI: True,
        affine_packed.PACKED_AFFINE_ABI: True,
        affine_packed.PACKED_AFFINE_OUTPUT_ABI: True,
        "segmented_hash_series_v1": True,
        "segmented_strategies_v1": {"batch": True},
    }

    def runtime(*_args, **_options):
        rank = int(current_thread() is not coordinator)
        env = dict(zip(keys, (directories[rank], *limits[rank])))
        if control == "sparse":
            env[memory_admission.DENSE_AFFINE_SPARSE_ENV] = str(rank)
        if control in {"packed-program", "packed-matching"}:
            env[affine_packed.PACKED_AFFINE_ENV] = "matrix"
            env[affine_packed.PACKED_AFFINE_EXPECTED_ENV] = (
                "ab"[rank] * 64 if control == "packed-program" else "a" * 64)
        if control == "prefix":
            env["MGBFS_BITMAP_DENSE_PREFIX"] = ("flat", "grouped")[rank]
        return "native", env

    launched = {}

    def run_graph(_graph, _output, *, device, _native_env, **_options):
        assert _native_env["MGBFS_SEGMENT_EXACT_EXCHANGE"] == "1"
        if control == "packed-matching":
            assert _native_env[affine_packed.PACKED_AFFINE_ENV] == "matrix"
            assert _native_env[affine_packed.PACKED_AFFINE_EXPECTED_ENV] == "a" * 64
            assert _options["segment_strategy"] == "batch"
        launched[device] = tuple(_native_env[key] for key in keys)
        return {}

    monkeypatch.setattr(native_distribution, "native_runtime", runtime)
    monkeypatch.setattr(launch, "_require_memory_backend", lambda *_: capabilities)
    monkeypatch.setattr(launch, "run_graph", run_graph)
    monkeypatch.setattr(distributed_launch, "_native_artifact_hashes", lambda *_: {"native": "bin", "cuda": "lib"})
    if control in {"packed-program", "prefix"}:
        # Refuse the differing semantic program before any per-rank planner,
        # inventory allocation or native collective can consume it.
        def unexpected_planning(*_args, **_options):
            pytest.fail("native planning reached before semantic environment agreement")

        monkeypatch.setattr(Cluster, "inventory", unexpected_planning)
        monkeypatch.setattr(memory_admission, "resolve_traversal_memory", unexpected_planning)
    port = _port()
    session_id = "rank-local-cold-capacity"
    stores = [ControlStore("127.0.0.1", port, rank, session_id, 5) for rank in range(2)]
    peers = [Cluster(Placement(rank, rank, 2, "127.0.0.1", port, port + 1, port + 2, session_id),
                     stores[rank], tmp_path) for rank in range(2)]
    graph = GraphDefinition.matrix(2, 1, [([1, 1, 0, 1], 257)], [0, 1])
    try:
        with ThreadPoolExecutor(1) as pool:
            worker = pool.submit(peers[1].serve)
            if rank_local_budgets and control in {None, "packed-matching"}:
                report = peers[0].traverse(open_session(gpus=2), graph, tmp_path / "walk",
                                           "maxmemory", None)
                assert report["cluster_memory_backend"] == "segmented24"
                peers[0].stop()
                worker.result(timeout=5)
                assert launched == {rank: (directories[rank], *limits[rank]) for rank in range(2)}
            else:
                with pytest.raises(RuntimeError, match="CLUSTER_MEMORY_POLICY_ENV_MISMATCH"):
                    peers[0].traverse(open_session(gpus=2), graph, tmp_path / "walk",
                                      "maxmemory", None)
                with pytest.raises(RuntimeError, match="CLUSTER_MEMORY_POLICY_ENV_MISMATCH|DISTRIBUTED_PEER_ERROR"):
                    worker.result(timeout=5)
                assert not launched
    finally:
        for store in stores:
            store.close()


@pytest.mark.parametrize("case", [
    "fallback", "pilot", "missing-disk", "missing-abi", "archive", "archive-explicit", "archive-old",
    "archive-no-pilot",
    "mapped-shared-kernel", "mapped-separate-kernels", "mapped-unknown-kernel",
    "tmpfs", "tmpfs-short", "tmpfs-different-cgroup", "tmpfs-explicit-over-budget",
    "tmpfs-explicit-cgroup", "tmpfs-explicit-cgroup-unsupported", "tmpfs-grouped",
])
def test_cluster_auto_host_history_uses_the_agreed_rank_budget(tmp_path, monkeypatch, case):
    from concurrent.futures import ThreadPoolExecutor
    from hashlib import sha256

    from multigpubfs import artifact_paths, distributed_launch, host_memory, launch, memory_admission, native_distribution

    coordinator = current_thread()
    tmpfs = case.startswith("tmpfs")
    grouped = case == "tmpfs-grouped"
    admission_only = case in {"fallback", "tmpfs-short"}
    explicit_over_budget = case == "tmpfs-explicit-over-budget"
    explicit_cgroup = case in {"tmpfs-explicit-cgroup", "tmpfs-explicit-cgroup-unsupported"}
    cgroup_unsupported = case == "tmpfs-explicit-cgroup-unsupported"
    cgroup_identity = "a" * 64 if explicit_cgroup else None
    manual_tmpfs_limits = ("/dev/shm", str(3 << 20), None, None, str(9 << 20))
    arm = memory_admission.TMPFS_HISTORY_ARM if tmpfs else memory_admission.COLD_HISTORY_ARM
    paths = [tmp_path / f"rank-{rank}" for rank in range(2)]
    for path in paths:
        path.mkdir()
    archive = case in {"archive", "archive-explicit", "archive-old", "archive-no-pilot"}
    archive_without_pilots = case == "archive-no-pilot"
    explicit_archive = case == "archive-explicit"
    measured = case in {"pilot", "archive", "archive-explicit", "tmpfs", "tmpfs-grouped"}
    mapped = case.startswith("mapped-")
    mapped_quota = {"mapped-shared-kernel": 256 << 20, "mapped-separate-kernels": 512 << 20}.get(case)
    history_paths = [tmp_path, tmp_path / "state-archives" / ("b" * 32)] if archive else paths
    for path in history_paths:
        path.mkdir(parents=True, exist_ok=True)
    budgets = [host_memory.ColdHistoryBudget(
        str(path), (rank + 1) << 20, (rank + 1) << 24, (rank + 1) << 26 if archive else None,
    ) for rank, path in enumerate(history_paths)]
    if explicit_archive:
        budgets = [host_memory.ColdHistoryBudget(str(path), 32 << 20, 24 << 20, cap << 20)
                   for path, cap in zip(history_paths, (72, 8))]
    if tmpfs:
        budgets = [host_memory.ColdHistoryBudget(str(path), 4 << 20, 0, tmpfs_bytes=11 << 20)
                   for path in history_paths]
    group_manifest = None
    if grouped:
        boots = ("a" * 32, "b" * 32)
        guards = ("c" * 64, "d" * 64)
        budgets = [host_memory.ColdHistoryBudget(str(path), ram << 20, 0, tmpfs_bytes=files << 20,
                                                tmpfs_cgroup_identity=guard)
                   for path, ram, files, guard in zip(paths, (8, 4), (23, 11), guards)]
        group_manifest = json.dumps({"version": 1, "group_by_rank": [0, 1], "groups": [
            {"boot_id": boot, "device": "0:42", "cgroup_identity": budget.tmpfs_cgroup_identity,
             "ram_bytes": budget.ram_bytes, "tmpfs_bytes": budget.tmpfs_bytes}
            for boot, budget in zip(boots, budgets)
        ]}, sort_keys=True, separators=(",", ":"))
    enabled = admission_only or measured
    archive_env = host_memory.STATE_ARCHIVE_DISK_ENV
    keys = (*launch._COLD_HISTORY_ENV, archive_env, host_memory.HISTORY_TMPFS_ENV)
    prepared = {}
    production = {}

    def capability(*_):
        return {
            "segmented_network_agreement_v1": True,
            "segmented_exact_exchange_v1": True,
            "segmented_packet_transport_v1": archive_without_pilots,
            "segmented_exact_cold_history_v1": True,
            "segmented_exact_cold_history_rank_budget_v1": case != "missing-abi" or current_thread() is coordinator,
            memory_admission.COLD_HISTORY_TMPFS_ABI: tmpfs,
            memory_admission.COLD_HISTORY_TMPFS_GROUPS_ABI: grouped,
            memory_admission.COLD_HISTORY_TMPFS_CGROUP_ABI: grouped or explicit_cgroup and (
                not cgroup_unsupported or current_thread() is coordinator
            ),
            "graph_save_all_states_v1": True,
            "graph_profile_state_archive_v1": not archive_without_pilots or current_thread() is coordinator,
            "graph_state_archive_rank_budget_v1": case != "archive-old" or current_thread() is coordinator,
            "segmented_hash_series_v1": mapped,
            "segmented_strategies_v1": {"batch": True},
        }

    def observe(path, *, medium="disk"):
        if tmpfs:
            if medium == "disk":
                return None
            assert path == "/dev/shm"
            rank = int(current_thread() is not coordinator)
            if grouped:
                return {"node": boots[rank], "directory": str(paths[rank]), "ram_bytes": (128 >> rank) << 20,
                        "tmpfs_bytes": 256 << 20, "tmpfs_device": "0:42", "tmpfs_group": guards[rank],
                        "tmpfs_grouped_cgroup_identity": guards[rank]}
            return {"node": "shared-kernel", "directory": str(paths[rank]), "ram_bytes": 128 << 20,
                    "tmpfs_bytes": 256 << 20, "tmpfs_device": "0:42",
                    "tmpfs_group": "other" if rank and case == "tmpfs-different-cgroup" else "shared",
                    "tmpfs_cgroup_identity": cgroup_identity}
        if explicit_archive:
            return {"node": "shared-kernel", "directory": str(path), "ram_bytes": 256 << 20,
                    "disk_bytes": (256 if current_thread() is coordinator else 384) << 20}
        return None if mapped or (case == "missing-disk" and path == paths[1]) else {"directory": str(path)}

    def boot_id(_proc):
        if current_thread() is coordinator or case == "mapped-shared-kernel":
            return "3ca424c51f0142f99d7b79fa1166f7f8"
        if case == "mapped-separate-kernels":
            return "aa8c81d749614ae296d7ec25f0e2056b"
        return None

    def plan_budgets(observations, *, archive_state_elements=None, history_coordinate_bytes):
        assert [row["directory"] for row in observations] == [str(path) for path in history_paths]
        assert archive_state_elements == (2 if archive else None)
        assert history_coordinate_bytes == 8
        return budgets

    def expected_budget(rank):
        budget = budgets[rank]
        return (budget.directory, str(budget.ram_bytes), None if tmpfs else str(budget.disk_bytes),
                str(budget.archive_disk_bytes) if archive else None,
                str(budget.tmpfs_bytes) if tmpfs else None)

    def history_stats(budget):
        if tmpfs:
            details = {"rows": 1, "ram_budget_bytes": budget.ram_bytes, "storage_medium": "tmpfs",
                       "tmpfs_budget_bytes": budget.tmpfs_bytes, "tmpfs_page_reserve_bytes": 4096,
                       "storage_bytes": 64, "peak_storage_bytes_upper_bound": 8192}
            if grouped:
                details.update(tmpfs_swap_guard="cgroup-v2-zero-swap", tmpfs_swap_guard_verified=True,
                               tmpfs_groups_sha256=sha256(group_manifest.encode()).hexdigest(),
                               tmpfs_group_index=budgets.index(budget), tmpfs_group_ranks=1)
            return details
        return {
            "rows": 1, "ram_budget_bytes": budget.ram_bytes, "disk_budget_bytes": budget.disk_bytes,
            "disk_bytes": 64, "peak_disk_bytes_upper_bound": 128,
        }

    def run_graph(_graph, output, *, device, _native_env, **options):
        limits = tuple(_native_env.get(key) for key in keys)
        if limits[0] is not None:
            assert limits == (manual_tmpfs_limits if explicit_cgroup else expected_budget(device))
            expected_guard = guards[device] if grouped else cgroup_identity
            assert _native_env.get(host_memory.HISTORY_TMPFS_CGROUP_ENV) == expected_guard
            assert _native_env.get(host_memory.HISTORY_TMPFS_GROUPS_ENV) == group_manifest
            assert options["memory_backend"] == "segmented24"
            assert options["segment_strategy"] == "batch"
            assert _native_env["MGBFS_SEGMENT_EXACT_EXCHANGE"] == "1"
            assert launch._PACKET_ADDR not in _native_env
        if output is None:
            if limits[0] is not None:
                prepared[device] = limits
            return _native_env
        assert options.get("save_all_states", False) == archive
        if archive_without_pilots:
            assert options["autotune"] is False
            assert options["memory_preset"] == "balanced"
        production[device] = (limits, options.get("_external_admission"))
        layers = [1] * 4
        report = {"status": "COMPLETE", "layer_sizes": layers, "world": 2, "segment_memory_by_rank": [
            {"banks": 3, "segment_strategy": "batch", "exact_exchange": True,
             "exact_cold_history": history_stats(budget),
             **({"state_archive_disk_budget_bytes": budget.archive_disk_bytes} if archive else {})}
            for budget in budgets
        ] if enabled else []}
        if archive:
            report["state_archive"] = {"layer_sizes": layers}
        return report

    def admit(_graph, _native, prepare, *_args, **_kwargs):
        assert (arm in prepare) == enabled
        if archive_without_pilots:
            assert {"balanced_default", "capacity_default", "segmented_exchange_exact"} <= prepare.keys()
            return {key: key != "capacity_default" for key in prepare}, {}
        return {key: not admission_only or key == arm for key in prepare}, {}

    def profile(_graph, _native, environments, _preset, fallback, inventory, cluster, *_args, **_kwargs):
        assert not archive_without_pilots
        assert (arm in environments) == enabled
        if mapped:
            mapped_arms = {key for key in environments if key in ("hash_index_mapped", "hash_index_hybrid")}
            assert mapped_arms == (
                {"hash_index_mapped", "hash_index_hybrid"} if mapped_quota is not None else set()
            )
            for key in mapped_arms:
                assert environments[key]["MGBFS_SEGMENT_HASH_HOST_BYTES"] == str(mapped_quota)
            assert environments[fallback]["MGBFS_SEGMENT_HASH_HOST_BYTES"] == "0"
        if not measured:
            return {"selected": fallback, "evidence": {"status": "INCONCLUSIVE", "selected": fallback}}
        assert tuple(environments[arm].get(key) for key in keys) == expected_budget(cluster.placement.rank)
        assert environments[arm].get(host_memory.HISTORY_TMPFS_GROUPS_ENV) == group_manifest
        if archive:
            assert _kwargs["archive_directory"] == history_paths[cluster.placement.rank]
        return {"selected": arm, "geometry": {"shards": 2, "batch": 64, "admission": None},
                "evidence": {"status": "MEASURED", "scope": "FULL_BFS", "selected": arm,
                             "matched_layer_sizes": [1] * 4,
                             "selected_cold_history_by_rank": [
                                 dict(history_stats(budget), state_archive_disk_budget_bytes=budget.archive_disk_bytes)
                                 if archive else history_stats(budget) for budget in budgets
                             ]}}

    rank_plan = {"plan": {"shards": 2, "batch": 64}}

    def readmit(_graph, _native, env, *_args):
        assert tuple(env.get(key) for key in keys) == expected_budget(0)
        return rank_plan

    def runtime(*_args, **_kwargs):
        if explicit_over_budget:
            return "native", dict(zip(
                (keys[0], keys[1], host_memory.HISTORY_TMPFS_ENV),
                ("/dev/shm", str(4 << 20), str(12 << 20)),
            ))
        if explicit_cgroup:
            return "native", {key: value for key, value in zip(keys, manual_tmpfs_limits) if value is not None}
        if explicit_archive:
            rank = 0 if current_thread() is coordinator else 1
            return "native", {archive_env: str(budgets[rank].archive_disk_bytes)}
        return "native", {}

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(native_distribution, "native_runtime", runtime)
    monkeypatch.setattr(launch, "_require_memory_backend", capability)
    monkeypatch.setattr(launch, "run_graph", run_graph)
    monkeypatch.setattr(host_memory, "cold_history_inventory", observe)
    if not explicit_archive:
        monkeypatch.setattr(host_memory, "cold_history_budgets", plan_budgets)
    if mapped:
        monkeypatch.setattr(host_memory, "kernel_boot_id", boot_id)
        monkeypatch.setattr(host_memory, "inventory", lambda _proc=None: {"available_bytes": 2 << 30})
        monkeypatch.setattr(socket, "gethostname", lambda: (
            "container-a" if current_thread() is coordinator or case != "mapped-shared-kernel" else "container-b"
        ))
    if archive:
        monkeypatch.setattr("multigpubfs.cluster.secrets.token_hex", lambda _: "b" * 32)
        monkeypatch.setattr(artifact_paths, "artifact_path", lambda path: tmp_path / path)
    monkeypatch.setattr(distributed_launch, "_native_artifact_hashes", lambda *_: {"native": "bin", "cuda": "lib"})
    monkeypatch.setattr(distributed_launch, "preflight_execution_candidates", admit)
    monkeypatch.setattr(distributed_launch, "profile_external_execution", profile)
    monkeypatch.setattr(distributed_launch, "readmit_external_execution", readmit)
    monkeypatch.setattr(memory_admission, "automatic_dense", lambda *_a, **_k: (None, None))
    monkeypatch.setattr(Cluster, "inventory", lambda _s, _n, _e, device: {
        "device": device, "free_bytes": 8 << 30, "physical_free_bytes": 8 << 30,
        "additional_reserve_bytes": 0, "cold_additional_reserve_bytes": 0,
    })

    port = _port()
    session_id = "automatic-disk-history"
    stores = [ControlStore("127.0.0.1", port, rank, session_id, 5) for rank in range(2)]
    packet_port = port + 3 if archive_without_pilots else None
    peers = [Cluster(Placement(rank, rank, 2, "127.0.0.1", port, port + 1, port + 2, session_id,
                               packet_port=packet_port),
                     stores[rank], paths[rank]) for rank in range(2)]
    graph = GraphDefinition.matrix(2, 1, [([1, 1, 0, 1], 4)], [0, 1])
    try:
        with ThreadPoolExecutor(1) as pool:
            worker = pool.submit(peers[1].serve)
            if explicit_over_budget or cgroup_unsupported:
                reason = ("EXACT_HISTORY_TMPFS_CGROUP_NATIVE_UNAVAILABLE" if cgroup_unsupported
                          else "EXACT_HISTORY_TMPFS_EXCEEDS_SHARED_BUDGET")
                with pytest.raises(RuntimeError, match=reason):
                    peers[0].traverse(open_session(gpus=2), graph, tmp_path / "walk", "maxmemory", None)
                peers[0].stop()
                worker.result(timeout=5)
                assert not prepared and not production
                return
            report = peers[0].traverse(
                open_session(gpus=2), graph, tmp_path / "walk", "maxmemory", 5 if case == "tmpfs-short" else None,
                save_all_states=archive,
            )
            peers[0].stop()
            worker.result(timeout=5)
        if explicit_cgroup:
            assert report["status"] == "COMPLETE"
            assert not prepared
            assert production == dict.fromkeys(range(2), (manual_tmpfs_limits, None))
            return
        assert (report["execution_selection"]["selected"] == arm) == enabled
        if admission_only:
            assert report["execution_selection"]["status"] == "ADMISSION_ONLY_UNVERIFIED"
            assert report["execution_selection"]["speed_status"] == "UNVERIFIED"
        if archive_without_pilots:
            selection = report["execution_selection"]
            assert report["state_archive"]["layer_sizes"] == [1] * 4
            assert selection["selected"] == "balanced_default"
            assert selection["status"] == "ADMISSION_ONLY_UNVERIFIED"
            assert selection["pilot_skip_reason"] == "STATE_ARCHIVE_PILOT_UNAVAILABLE"
            assert selection["archive_performance_status"] == selection["speed_status"] == "UNVERIFIED"
            assert "pilot_result_contract" not in selection
        if measured:
            assert report["execution_selection"]["production_prefix_confirmed"]
            if archive:
                assert report["execution_selection"]["production_archive_prefix_confirmed"]
                assert report["execution_selection"]["archive_performance_status"] == "FULL_BFS"
        if enabled:
            binding = {"plan": rank_plan, "artifacts": {"native": "bin", "cuda": "lib"}} if measured else None
            assert prepared == {rank: expected_budget(rank) for rank in range(2)}
            assert production == {rank: (expected_budget(rank), binding) for rank in range(2)}
        else:
            assert not prepared
            assert production == dict.fromkeys(range(2), ((None,) * len(keys), None))
    finally:
        for store in stores:
            store.close()


@pytest.mark.parametrize(("boots", "hostnames", "peak_exchange", "node_source"), [
    (("a", "a"), ("worker-a", "worker-b"), 0, "KERNEL_BOOT_ID"),
    (("a", "b"), ("worker", "worker"), 0.3, "KERNEL_BOOT_ID"),
    (("a", None), ("worker", "worker"), 0.3, "ASSUME_DISTINCT_RANK_NODES"),
])
def test_cluster_dense_owner_forecast_uses_physical_nodes(tmp_path, monkeypatch, boots, hostnames,
                                                        peak_exchange, node_source):
    from multigpubfs import _topspin, distributed_launch, launch, native_distribution, owner_layout

    coordinator = current_thread()
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(socket, "gethostname", lambda: hostnames[current_thread() is not coordinator])
    monkeypatch.setattr(distributed_launch, "_owner_node_boot_id",
                        lambda: boots[current_thread() is not coordinator])
    # The three-position fixture can also generate a dihedral action.
    monkeypatch.setattr(_topspin, "dihedral_request", lambda *_: None)
    monkeypatch.setattr(native_distribution, "native_runtime", lambda *a, **k: ("native", {}))
    caps = dict.fromkeys(("segmented_network_agreement_v1", "segmented_exact_exchange_v1",
                          "segmented_packet_transport_v1", "permutation_bitmap_v1",
                          "bitmap_dense_frontier_v1", "bitmap_dense_rank_interval_v1",
                          "bitmap_pack4_experimental_v1"), True)
    monkeypatch.setattr(launch, "_require_memory_backend", lambda *_: caps)
    monkeypatch.setattr(distributed_launch, "_native_artifact_hashes", lambda *_: {"native": "bin", "cuda": "lib"})
    monkeypatch.setattr(Cluster, "inventory", lambda self, native, env, device: {"free_bytes": 1 << 30})
    monkeypatch.setattr(distributed_launch, "preflight_execution_candidates",
                        lambda graph, native, prepare, *a, **k: (dict.fromkeys(prepare, True), {}))
    monkeypatch.setattr(launch, "run_graph", lambda graph, output, *, _native_env, **opts:
                        _native_env if output is None else {"status": "COMPLETE", "layer_sizes": [1, 2, 2, 1]})

    def screen(graph, inventory, nodes, **options):
        traffic = {"generated_by_rank": [10, 10], "owner_candidates_by_rank": [9, 11],
                   "remote_pairs": [(0, 1, 6), (1, 0, 5)]}
        return None, owner_layout._score(traffic, [1, 1], nodes)

    monkeypatch.setattr(owner_layout, "rank_layout_candidates", screen)
    graph = GraphDefinition.permutation([[1, 0, 2], [0, 2, 1]], [0, 2, 1])
    port = _port()
    session_id = "dense-owner-nodes"
    stores = [ControlStore("127.0.0.1", port, rank, session_id, 5) for rank in range(2)]
    peers = [Cluster(Placement(rank, rank, 2, "127.0.0.1", port, port + 1, port + 2, session_id, port + 3),
                     stores[rank], tmp_path) for rank in range(2)]
    worker = Thread(target=peers[1].serve, daemon=True)
    worker.start()
    try:
        report = peers[0].traverse(open_session(gpus=2), graph, tmp_path / "walk", "balanced", None)
        evidence = report["execution_selection"]["owner_layout_screening"]
        assert evidence["rank_node_source"] == node_source
        assert evidence["peak_node_exchange_per_candidate"] == pytest.approx(peak_exchange)
        peers[0].stop()
        worker.join(5)
        assert not worker.is_alive()
    finally:
        for store in stores:
            store.close()


def test_cluster_memory_policy_respects_reserve_and_features_on_every_rank(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    from multigpubfs import distributed_launch, launch, native_distribution

    port = _port()
    stores = [ControlStore("127.0.0.1", port, rank, "bitmap-policy", 5) for rank in range(2)]
    peers = [Cluster(Placement(rank, rank, 2, "127.0.0.1", port, port+1, port+2, "bitmap-policy", port+3),
                     stores[rank], tmp_path) for rank in range(2)]
    capabilities = {"segmented_network_agreement_v1": True, "permutation_bitmap_v1": True,
                    "bitmap_pack4_experimental_v1": True, "bitmap_pack4_adaptive_v2": True,
                    "permutation_bitmap_position_orbits_v1": True, "segmented_exact_exchange_v1": True,
                    "segmented_packet_transport_v1": True, "segmented_hash_series_v1": True,
                    "segmented_warp_hash_safe_v1": True, "segmented_strategies_v1": {"batch": True}}
    weak_adaptive_abi = False
    weak_batch_abi = False
    explicit_transport = None
    packet_keys = ("MGBFS_SEGMENT_PACKET_RING_SLOTS", "MGBFS_SEGMENT_PACKET_RX_SLOTS")

    def features(*_):
        if current_thread() is worker:
            return dict(capabilities, bitmap_pack4_adaptive_v2=not weak_adaptive_abi,
                        segmented_strategies_v1={"batch": not weak_batch_abi})
        return capabilities

    def runtime(_, **_options):
        if explicit_transport is None:
            return "native", {}
        return "native", dict.fromkeys(packet_keys, "1" if current_thread() is worker else "3")

    monkeypatch.setattr(native_distribution, "native_runtime", runtime)
    monkeypatch.setattr(launch, "_require_memory_backend", features)
    monkeypatch.setattr(distributed_launch, "_native_artifact_hashes", lambda *_: {"native": "bin", "cuda": "lib"})

    def inventory(self, native, env, device):
        assert env["MGBFS_EXPERIMENTAL_SEGMENTED24"] == "1"
        reserve = 2 << 30 if self.sequence == 1 and self.placement.rank == 1 else 0
        return {"free_bytes": (2 if self.sequence < 3 else 5) << 30,
                "additional_reserve_bytes": reserve}

    calls = []
    transport_calls = []

    def run_graph(graph, output, *, device, memory_backend, memory_preset, _native_env, **options):
        assert _native_env["MGBFS_SEGMENT_EXACT_EXCHANGE"] == "1"
        if output is None:
            return dict(_native_env)
        if explicit_transport is not None:
            address = _native_env.get("MGBFS_SEGMENT_PACKET_CONTROL_ADDR")
            if explicit_transport == "compact":
                assert address == f"127.0.0.1:{port + 3}"
                assert all(_native_env.get(key) == "3" for key in packet_keys)
            else:
                assert address is None
                assert all(key not in _native_env for key in packet_keys)
            transport_calls.append((device, explicit_transport))
            return {"status": "INCOMPLETE", "layer_sizes": [1]}
        assert ("MGBFS_SEGMENT_PACKET_CONTROL_ADDR" in _native_env) == (memory_preset == "maxmemory")
        calls.append((device, memory_backend, options.get("bitmap_pack4"), options["segment_strategy"]))
        return {"status": "INCOMPLETE", "layer_sizes": [1]}

    monkeypatch.setattr(Cluster, "inventory", inventory)
    monkeypatch.setattr(launch, "run_graph", run_graph)
    monkeypatch.setattr(distributed_launch, "preflight_execution_candidates", lambda _g, _n, arms, *_a, **_k:
                        (dict.fromkeys(arms, True), {}))
    worker = Thread(target=peers[1].serve, daemon=True)
    worker.start()
    n = 13
    generators = [list(range(i)) + [i + 1, i] + list(range(i + 2, n)) for i in range(n - 1)]
    graph = GraphDefinition.permutation(generators, list(range(n)))
    try:
        for name, preset, expected in (
            ("fits", "maxmemory", "permutation_bitmap"),
            ("reserved", "maxmemory", "segmented24"),
            ("oversized-frontier", "balanced", "permutation_bitmap"),
        ):
            result = peers[0].traverse(open_session(gpus=2), graph, tmp_path / name, preset, None)
            assert result["cluster_memory_backend"] == expected
        n = 60
        wide = GraphDefinition.permutation(
            [[p ^ 1 if p // 2 == i else p for p in range(n)] for i in range(n // 2)],
            [-7 if p & 1 else 511 for p in range(n)],
        )
        for weak_adaptive_abi, expected in ((False, "permutation_bitmap"), (True, "segmented24")):
            weak_batch_abi = weak_adaptive_abi
            result = peers[0].traverse(open_session(gpus=2), wide, tmp_path / "wide", "maxmemory", None)
            assert result["cluster_memory_backend"] == expected
        weak_batch_abi = False
        unranked = GraphDefinition.permutation([list(range(65))], list(range(65)))
        result = peers[0].traverse(open_session(gpus=2), unranked, tmp_path / "wide-balanced", "balanced", None)
        assert result["cluster_memory_backend"] == "segmented24"
        for explicit_transport in ("compact", "exact"):
            options = {"transport": explicit_transport, "memory_backend": "segmented24"}
            if explicit_transport == "compact":
                options["packet_slots"] = 3
            peers[0].traverse(open_session(gpus=2), graph, tmp_path / explicit_transport,
                              "balanced", None, native_options=options)
        assert sorted(transport_calls) == [(0, "compact"), (0, "exact"), (1, "compact"), (1, "exact")]
        peers[0].stop()
        worker.join(5)
        assert not worker.is_alive()
        assert sorted(calls) == [(rank, backend, pack4, strategy) for rank in range(2)
                                 for backend, pack4, strategy in (
                                     ("permutation_bitmap", True, "atomic"),
                                     ("permutation_bitmap", True, "atomic"),
                                     ("permutation_bitmap", True, "atomic"),
                                     ("segmented24", None, "batch"),
                                     ("segmented24", None, "batch"),
                                     ("segmented24", None, "warp"),
                                 )]
    finally:
        for store in stores:
            store.close()


@pytest.mark.parametrize("combined", [False, True])
def test_segmented_agreement_relays_rank_local_commits(tmp_path, combined):
    port = _port()
    stores = [ControlStore("127.0.0.1", port, rank, "test-relay", 5) for rank in range(2)]
    label = "job/7/production"
    relays = [AgreementRelay(stores[rank], label, tmp_path / str(rank) / "nccl-id", rank, 2,
                            combined=combined) for rank in range(2)]
    records = [{"schema": 1, "phase": "comm-mode", "rank": rank, "world": 2,
                "descriptor": {"mode": "cold"}, "error": None} for rank in range(2)]
    try:
        for rank, relay in enumerate(relays):
            relay.root.mkdir(parents=True)
            (relay.root / f"comm-mode-rank-{rank}.json").write_text(json.dumps(records[rank]))
        relays[0].step()
        assert not (relays[0].root / "comm-mode-rank-1.json").exists()
        relays[1].step()
        relays[0].step()
        relays[1].step()
        for relay in relays:
            assert not relay.pending
            assert [json.loads((relay.root / f"comm-mode-rank-{rank}.json").read_text()) for rank in range(2)] == records
        if combined:
            key = label + "/agreement/comm-mode/"
            assert stores[0].exchange_ranks(key, records[0], ranks=2) == records
            with pytest.raises(RuntimeError, match="DISTRIBUTED_CONTROL_REJECTED_409"):
                stores[0].exchange_ranks(key, dict(records[0], error="new error"), ranks=2)
            stores[0].release_prefix("job/7/")
            assert stores[0].exchange_ranks(key, records[0], ranks=2) is None
            assert stores[0].try_get(key + "0") is None
    finally:
        for store in stores:
            store.close()


@pytest.mark.parametrize("direction", ["forward", "bidirectional"])
def test_external_native_nearest_publishes_only_on_coordinator(tmp_path, monkeypatch, direction):
    from multigpubfs import launch, native_distribution

    pytest.importorskip("pyarrow")
    monkeypatch.setattr(native_distribution, "native_runtime", lambda value, **_options: (value, {}))
    monkeypatch.setattr(launch, "_require_memory_backend", lambda *_: {"graph_path_nearest_distributed_v1": True, "graph_path_nearest_bidirectional_v1": True})
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    launched = []
    bidirectional = direction == "bidirectional"

    def run_graph(graph, output, **config):
        assert graph.start == [1]
        assert config["executable"] == "mgbfs" and config["_path_targets"] == ([(4,)] if bidirectional else [(6,), (4,)])
        assert config["_path_bidirectional"] is bidirectional
        assert config["max_seconds"] == 11 and config["autotune"] is False
        launched.append((config["device"], output))
        return dict(status="COMPLETE", stop_reason=None, d_min=2, target_index=0 if bidirectional else 1,
                    generator_ids=[0, 0], search_confirmed_through_depth=2)

    monkeypatch.setattr(launch, "run_graph", run_graph)
    graph = GraphDefinition.matrix(1, 1, [([2], 5)], [1])
    job = dict(mode="solve", executable="mgbfs", native_forward_nearest=True, graph=graph.to_dict(),
               options=dict(targets=[[6], [4], [4]], max_seconds=10.5, direction=direction))
    class SharedStore(dict):
        put = dict.__setitem__
        get = dict.__getitem__

    store = SharedStore()
    nodes = [Cluster(Placement(rank, rank, 2, "127.0.0.1", 33001, 33002, 33003, "test"), store, tmp_path)
             for rank in range(2)]
    result = nodes[0]._run(job, tmp_path / "coordinator")
    peer = tmp_path / "peer"
    assert nodes[1]._run(job, peer) is None
    assert not peer.exists()
    assert result.report["backend"] == "native_cuda_nccl"
    assert result.report["devices"] == ["rank:0", "rank:1"]
    assert result.report["search_confirmed_through_depth"] == 2
    assert result.report["targets"] == [[6], [4]]
    assert list(result.iter_paths()) == [{"target_index": 1, "length": 2, "generator_ids": [0, 0]}]
    assert [device for device, _ in launched] == [0, 1]
    assert launched[0][1] != launched[1][1]

    if bidirectional:
        empty = dict(job, options=dict(job["options"], targets=[[6], [-1]]))
        unreachable = nodes[0]._run(empty, tmp_path / "unreachable")
        assert unreachable.status == "UNREACHABLE" and not list(unreachable.iter_paths())
        assert len(launched) == 2

    def capacity_stop(*args, **kwargs):
        return dict(status="INCOMPLETE", stop_reason="CUDA_MEMORY", d_min=None,
                    target_index=None, generator_ids=[], search_confirmed_through_depth=1)

    monkeypatch.setattr(launch, "run_graph", capacity_stop)
    stopped = nodes[0]._run(job, tmp_path / "stopped")
    assert stopped.status == "INCOMPLETE"
    assert stopped.report["search_confirmed_through_depth"] == 1
    assert stopped.report["completed_through_length"] is None
    assert list(stopped.iter_paths()) == []


@pytest.mark.skipif(not os.environ.get("MGBFS_TEST_NATIVE_DISTRIBUTED_PATH_BINARY"), reason="requires two CUDA GPUs")
@pytest.mark.parametrize("direction", ["forward", "bidirectional"])
def test_torchrun_native_nearest(tmp_path, direction):
    pytest.importorskip("torch.distributed.run")
    script = tmp_path / "nearest.py"
    script.write_text(
        "from pathlib import Path\n"
        "import sys\n"
        "from multigpubfs import GraphDefinition, open_session\n"
        "graph = GraphDefinition.permutation([[1, 2, 3, 0]], [0, 1, 2, 3])\n"
        "with open_session(gpus=2, executable=sys.argv[1], tune='off') as session:\n"
        "    results = [session.solve(graph, targets=[target], direction=sys.argv[3], output=Path(sys.argv[2]) / str(i))\n"
        "               for i, target in enumerate(([2, 3, 0, 1], [7, 7, 7, 7], graph.start))]\n"
        "assert [result.status for result in results] == ['COMPLETE', 'UNREACHABLE', 'COMPLETE']\n"
        "assert all(result.report['backend'] == 'native_cuda_nccl' for result in results)\n"
        "assert list(results[0].iter_paths())[0]['generator_ids'] == [0, 0]\n"
        "assert list(results[2].iter_paths())[0]['generator_ids'] == []\n"
        "cold, warm, again = [result.report['native_workspace']['ranks'] for result in results]\n"
        "assert len(cold) == len(warm) == len(again) == 2\n"
        "assert all(a['worker_pid'] == b['worker_pid'] == c['worker_pid']\n"
        "           and a['owned_raw_complete'] and b['owned_raw_complete'] and c['owned_raw_complete']\n"
        "           and b['buffer_hits'] > 0 and c['buffer_hits'] > 0\n"
        "           and b['comm_hits'] > 0 and c['comm_hits'] > 0\n"
        "           for a, b, c in zip(cold, warm, again))\n",
        encoding="utf-8",
    )
    run = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone",
                          "--nproc-per-node=2", "-m", "multigpubfs", "cluster", str(script),
                          os.environ["MGBFS_TEST_NATIVE_DISTRIBUTED_PATH_BINARY"], str(tmp_path / "results"), direction],
                         env=dict(os.environ, MGBFS_NATIVE_DISTRIBUTED_NEAREST="1"),
                         capture_output=True, text=True, timeout=180)
    assert run.returncode == 0, run.stdout + run.stderr

@pytest.mark.parametrize("direction", ["forward", "bidirectional"])
def test_owner_csr_output(tmp_path, monkeypatch, direction):
    from concurrent.futures import ThreadPoolExecutor
    from itertools import product
    from struct import pack

    pytest.importorskip("pyarrow")
    from multigpubfs import launch, native_distribution
    from multigpubfs.path_search import _agree_window_receipts

    if os.name == "nt" and tmp_path.drive.endswith(":"):
        # The mocked native worker creates nested CSR directories under pytest's temp root.
        tmp_path = Path(f"\\\\?\\{tmp_path}")

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(native_distribution, "native_runtime", lambda _, **_options: ("native", {}))
    monkeypatch.setattr(launch, "_require_memory_backend",
                        lambda *args: {f"graph_path_window_{direction}_v1": True})

    window_outputs = {}

    def fake_launch(graph, output, *, device, _path_window, **options):
        if _path_window is None:
            return dict(status="COMPLETE", stop_reason=None, d_min=1,
                        target_index=0, generator_ids=[0])
        assert _path_window["max_length"] == 3
        window_outputs[device] = output
        root = output / f"rank-{device}"
        root.mkdir(parents=True)

        def layers(side, start, depth_limit):
            sizes = [(start + depth) % 2 == device for depth in range(depth_limit + 1)]
            for depth, owned in enumerate(sizes[1:], 1):
                folder = root / side / f"{depth}.csr"
                folder.mkdir(parents=True)
                (folder / "offsets").write_bytes(pack("<QQ", 0, 2) if owned else pack("<Q", 0))
                (folder / "edges").write_bytes(
                    pack("<QIIQII", 0, 1 - device, 0, 0, 1 - device, 1) if owned else b"")
            return list(map(int, sizes))

        if direction == "forward":
            layers("", 0, 3)
            for depth in range(4):
                (root / f"{depth}.targets").write_bytes(pack("<QQ", 0, 0) if depth % 2 == device == 1 else b"")
            receipts = [dict(layer_rows=[int(d % 2 == rank) for d in range(4)]) for rank in range(2)]
        else:
            layers("forward", 0, 1)
            layers("reverse", 1, 2)
            (root / "reverse" / "0.targets").write_bytes(pack("<QQ", 0, 0) if device == 1 else b"")
            for length in range(1, 4):
                (root / f"{length}.matches").write_bytes(
                    pack("<QQ", 0, 0) if length % 2 and length // 2 == device else b"")
            receipts = [dict(side_layer_rows=[[int(d % 2 == rank) for d in range(2)],
                                              [int((1 + d) % 2 == rank) for d in range(3)]],
                             first_cut_length=1, last_cut_length=3) for rank in range(2)]
        for receipt in receipts:
            receipt.update(status="COMPLETE", stop_reason=None, graph_completed_through_depth=3,
                           lineage_peak_bytes=256, lineage_csr_bytes=128)
        return _agree_window_receipts(receipts)

    monkeypatch.setattr(launch, "run_graph", fake_launch)
    port = _port()
    peers = []
    for rank in range(2):
        scratch = tmp_path / f"scratch-{rank}"
        scratch.mkdir()
        placement = Placement(rank, rank, 2, "127.0.0.1", port, port + 1, port + 2, "test-owner-files")
        store = ControlStore(placement.host, port, rank, placement.session_id, 5, token="owner-files")
        peers.append(Cluster(placement, store, scratch))
    graph = GraphDefinition.permutation([[1, 0], [1, 0]], [0, 1])
    session = open_session(gpus=2, executable="native", tune="off")
    options = dict(targets=[[1, 0]], direction=direction, goal_mode="window", extra_steps=2,
                   lineage_cache_bytes=32, max_seconds=0)
    try:
        with ThreadPoolExecutor(1) as pool:
            worker = pool.submit(peers[1].serve)
            try:
                overflow = peers[0].solve(session, graph, tmp_path / "overflow",
                                          dict(options, extra_steps=0xffff_ffff))
                assert overflow.status == "INCOMPLETE" and overflow.report["stop_reason"] == "LENGTH_RANGE"
                assert overflow.report["d_min"] == 1 and overflow.report["max_length"] == 1 << 32
                assert overflow.report["nearest_witness"] == {"target_index": 0, "generator_ids": [0]}
                assert overflow.report["completed_through_length"] is None
                assert list(overflow.iter_paths()) == []

                output = tmp_path / "full"
                full = peers[0].solve(session, graph, output, dict(options, lineage_dir=output))
                assert {path.parent.parent for path in window_outputs.values()} == {output.resolve()}
                assert len({path.parent for path in window_outputs.values()}) == 2
                assert all(not path.parent.exists() for path in window_outputs.values())
                assert full.report["completed_through_length"] == 3
                assert full.report["lineage_read_mode"] == "rank_owned"
                assert full.report["lineage_remote_read_bytes"] > 0
                assert full.report["lineage_cache_peak_bytes"] <= 32
                expected = {(0, labels) for length in (1, 3) for labels in product(range(2), repeat=length)}
                assert {(p["target_index"], tuple(p["generator_ids"])) for p in full.iter_paths()} == expected

                output = tmp_path / "partial"
                open_path = Path.open

                def without_shared_witness(path, mode="r", *args, **kwargs):
                    if mode == "rb" and path.name == "token" and path.parent.name.startswith(".window-placement-"):
                        raise FileNotFoundError(path)
                    return open_path(path, mode, *args, **kwargs)

                with monkeypatch.context() as unshared:
                    unshared.setattr(Path, "open", without_shared_witness)
                    partial = peers[0].solve(session, graph, output,
                                             dict(options, max_paths=4, lineage_dir=output / "csr"))
                assert window_outputs[0].parent.parent == (output / "csr").resolve()
                assert window_outputs[1].parent.parent == peers[1].scratch
                assert all(not path.parent.exists() for path in window_outputs.values())
                assert partial.report["stop_reason"] == "PATH_LIMIT"
                assert partial.report["completed_through_length"] == 2
                found = {(p["target_index"], tuple(p["generator_ids"])) for p in partial.iter_paths()}
                assert len(found) == 4 and found <= expected
            finally:
                if peers[0].failure is None:
                    peers[0].stop()
            worker.result(timeout=5)
        assert peers[0].sequence == peers[1].sequence == 4
    finally:
        peers[0].store.close()


def test_window_owner_reads_slices_without_copying_and_drains_on_deadline(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from time import perf_counter, sleep

    from multigpubfs.path_window_files import SearchStopped, WindowOwnerFiles, serve_window_files

    coordinator_root = tmp_path / "coordinator"
    owner_root = tmp_path / "owner"
    source = owner_root / "rank-1" / "1.csr"
    source.mkdir(parents=True)
    with (source / "edges").open("wb") as stream:
        stream.seek(2 << 20)
        stream.write(b"last")
    target = coordinator_root / "rank-1" / "1.csr" / "edges"
    receipt = {"ranks": [{"layer_rows": [0, 0]}] * 2}
    port = _port()
    coordinator, owner = [ControlStore("127.0.0.1", port, rank, "test-owner-slice", 3) for rank in range(2)]
    handler = coordinator.server.RequestHandlerClass
    block_request = handler.block_request
    truncated = []

    def read_with_one_early_eof(peer):
        if peer.path == "/get-block" and not truncated:
            truncated.append(True)
            peer.send_response(200)
            peer.send_header("Content-Length", "40")
            peer.end_headers()
            peer.wfile.write(b"short")
            return
        block_request(peer)

    monkeypatch.setattr(handler, "block_request", read_with_one_early_eof)
    try:
        with ThreadPoolExecutor(2) as pool:
            worker = pool.submit(serve_window_files, owner, "slices/", owner_root, 1, receipt)
            with WindowOwnerFiles(coordinator, "slices/", coordinator_root, 2, None) as files:
                assert files.size(target) == (2 << 20) + 4
                assert files.read(target, 2 << 20, 64 << 10) == b"last"
                assert files.bytes_read == 4
            worker.result(timeout=3)
            assert truncated
            assert not coordinator_root.exists()

            def delayed_owner():
                assert owner.await_value("limit/1/request/0", stop_key="limit/done") is not None
                sleep(.3)
                owner.put_block("limit/1/reply", 0, b"late")
                assert owner.await_value("limit/1/request/1", stop_key="limit/done") is None

            late = pool.submit(delayed_owner)
            with WindowOwnerFiles(coordinator, "limit/", coordinator_root, 2, perf_counter() + .2) as files:
                with pytest.raises(SearchStopped, match="TIME_LIMIT"):
                    files.read(target, 0, 8)
            late.result(timeout=3)
            coordinator.release_prefix("limit/")
    finally:
        coordinator.close()


def test_native_window_rejects_invalid_lineage_directory_before_dispatch(tmp_path, monkeypatch):
    from multigpubfs import launch, native_distribution
    from multigpubfs.cluster import Cluster

    monkeypatch.delenv("MGBFS_NATIVE_DISTRIBUTED_NEAREST", raising=False)
    monkeypatch.setattr(native_distribution, "native_runtime", lambda _, **_options: ("native", {}))
    monkeypatch.setattr(launch, "_require_memory_backend",
                        lambda *args: {"graph_path_window_forward_v1": True})
    invalid = tmp_path / "not-a-directory"
    invalid.write_bytes(b"existing file")
    placement = Placement(0, 0, 2, "127.0.0.1", 29501, 29502, 29503, "test", 29504)
    coordinator = Cluster(placement, None, tmp_path)
    session = open_session(gpus=2, tune="off")
    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    options = dict(goal_mode="window", direction="forward", preset="balanced",
                   lineage_dir=invalid, targets=[[1, 0]])
    with pytest.raises(FileExistsError):
        Cluster.solve(coordinator, session, graph, tmp_path / "output", options)


def test_cluster_analytic_xor_keeps_workers_on_the_same_command(tmp_path, monkeypatch):
    from time import sleep

    from multigpubfs.cluster import _active
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW

    pytest.importorskip("pyarrow")
    for override in ("MGBFS_NATIVE_DISTRIBUTED_NEAREST", "MGBFS_PROFILE_REGISTRY",
                     _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW):
        monkeypatch.delenv(override, raising=False)
    monkeypatch.setenv("WORLD_SIZE", "2")
    port = _port()
    stores = [ControlStore("127.0.0.1", port, rank, "analytic-session", 1) for rank in range(2)]
    peers = [Cluster(Placement(rank, 0, 2, "127.0.0.1", port, port+1, port+2, "analytic-session"),
                     stores[rank], tmp_path) for rank in range(2)]
    collective_ranks = []

    def run_collective(self, job, output):
        assert job["mode"] == "traverse" and job["native_options"] == {"memory_backend": "segmented24"}
        collective_ranks.append((self.placement.rank, self.sequence))
        if self.placement.rank == 0:
            output.mkdir()
            (output / "states.json").write_text(
                '{"current":[[1,0]],"previous_small":[[0,1]]}', encoding="utf-8",
            )
            return dict(status="COMPLETE", reason="FRONTIER_EXHAUSTED", layer_sizes=[1, 1],
                        cluster_memory_backend="segmented24")

    monkeypatch.setattr(Cluster, "_run", run_collective)
    thread = Thread(target=peers[1].serve)
    thread.start()
    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    active = _active.set(peers[0])
    try:
        sleep(1.2)  # Longer than the worker control-store outage timeout.
        assert thread.is_alive()
        with open_session(gpus=2, output_root=tmp_path) as session:
            traversal = session.traverse(graph, output=tmp_path / "bfs", save_all_states=True)
            result = session.solve(graph, targets=[[1, 0]], goal_mode="window", extra_steps=2,
                                   output=tmp_path / "analytic")
            assert traversal.report["backend"] == "analytic_xor" and traversal.bfs_completed
            assert traversal.layer_sizes == [1, 1]
            assert [list(traversal.iter_states(depth)) for depth in range(2)] == [[(0, 1)], [(1, 0)]]
            # A coordinator-only matrix proof also survives a change of
            # output contract. Neither query may advance worker sequence.
            from multigpubfs import radix_layers
            matrix = GraphDefinition.matrix(4, 1, [
                ([5, 0, -6, 1+2*b, 4*b, 4, -4*b, b*b, 3, 0, -4, 1+b, 0, 0, 0, 1], 21)
                for b in (0, 5, 5)], [0, 0, 0, 1])
            counts = session.bfs(matrix, preset="maxmemory", output=tmp_path / "clock")
            assert counts.report["backend"] == "analytic_matrix_phased_radix"
            assert sum(counts.layer_sizes) == 42
            with monkeypatch.context() as reuse:
                reuse.setattr(radix_layers, "compile_radix_layers",
                              lambda *a, **kw: pytest.fail("recompiled the same certified action"))
                clock = session.solve(matrix, targets=[matrix.successor(matrix.start, 1)],
                                      goal_mode="window", output=tmp_path / "clock-window")
                assert sorted(row["generator_ids"] for row in clock.iter_paths()) == [[1], [2]]
            assert [peer.sequence for peer in peers] == [0, 0]
            collective = session.traverse(graph, output=tmp_path / "collective",
                                          native_options={"memory_backend": "segmented24"})
            assert collective.layer_sizes == [1, 1]
        assert result.report["backend"] == "analytic_xor"
        assert result.report["completed_through_length"] == 3
        assert [row["generator_ids"] for row in result.iter_paths()] == [[0], [0, 0, 0]]
        assert sorted(collective_ranks) == [(0, 0), (1, 0)]
    finally:
        _active.reset(active)
        peers[0].stop()
        thread.join(5)
        for store in stores:
            store.close()
    assert not thread.is_alive()


@pytest.mark.parametrize("distributed_supported", [True, False])
def test_local_distributed_path_override_uses_live_native_admission(tmp_path, monkeypatch, distributed_supported):
    from multigpubfs import api, path_search
    from multigpubfs.launch import _PATH_COMPACT, _PATH_SEGMENTED_NEAREST

    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("MGBFS_NATIVE_DISTRIBUTED_NEAREST", "1")
    monkeypatch.delenv(_PATH_COMPACT, raising=False)
    monkeypatch.delenv(_PATH_SEGMENTED_NEAREST, raising=False)
    monkeypatch.setattr(api.BfsSession, "_native_runtime", lambda self: ("native", {}))
    monkeypatch.setattr(api.BfsSession, "_native_devices", lambda self, *args: (0, 1))
    monkeypatch.setattr(api, "_require_memory_backend", lambda *args: {
        "graph_path_nearest_v1": True, "graph_path_nearest_distributed_v1": distributed_supported,
    })

    def solve(_graph, *, output, **options):
        output.mkdir()
        return options

    monkeypatch.setattr(path_search, "solve", solve)
    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    with open_session(gpus=2, output_root=tmp_path) as session:
        result = session.solve(graph, targets=[[1, 0]])
    if distributed_supported:
        assert result["native"] == ("native", {}, (0, 1), True)
        assert "_analytic_xor" not in result
    else:
        assert "native" not in result
        assert result["_analytic_xor"].has_analytic_distance


def test_production_limit_uses_only_coordinator_clock_and_never_sends_zero(monkeypatch):
    from multigpubfs.cluster import _production_seconds
    import time

    class Store(dict):
        put = dict.__setitem__

    store = Store()
    monkeypatch.setattr(time, "monotonic", lambda: 21.25)
    assert _production_seconds(store, "work/", 0, 20, 30.) == 8
    assert _production_seconds(store, "work/", 1, 20, 99.) == 8
    for rank in (0, 1):
        with pytest.raises(TimeoutError, match="WORK_DEADLINE"):
            _production_seconds(store, "expired/", rank, 20, 22.)
    assert _production_seconds(store, "unlimited/", 0, None, None) is None
