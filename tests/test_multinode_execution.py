"""Cold external launch scheduling and evidence, without any CUDA processes."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from multigpubfs import distributed_launch, execution_selection, external_pilots
from multigpubfs.graph_definition import GraphDefinition
from multigpubfs.process_control import NativeGraphAdmissionError, ProfileBudgetExpired
from multigpubfs.production_selection import NativeSelectionError, require_native_selection


def test_completed_coordinate_trial_survives_a_reference_deadline_only_with_full_geometry():
    key = "ranked_dense_affine_cyclic_sparse"
    other = dict(candidate="balanced_default", reason="ProfileBudgetExpired",
                 external_trial_failure={"reason": "NATIVE_DEADLINE", "index": 0})
    proof = dict(rank_geometry=[{"batch": 256}] * 4, admitted_batches=[256] * 4,
                 admitted_queue_capacities=[8192] * 4, cyclic_phase_rank={"domain": 78125})
    sizes = [1, 2, 1]
    complete = dict(candidate=key, external_trial=0, scope="FULL_BFS", reason="FRONTIER_EXHAUSTED",
                    layer_sizes=sizes, **proof)
    selection = dict(selected=key, completed_candidate=key, completed_candidate_layer_sizes=sizes,
                     speed_status="UNVERIFIED", selected_external_trial=0, attempts=[other, complete],
                     unmeasured_baseline=dict(candidate="balanced_default", reason="PILOT_DEADLINE"),
                     **{"selected_" + name: field for name, field in proof.items()})
    eligible = execution_selection.completed_external_coordinates
    assert eligible(selection)
    assert not eligible(dict(selection, selected_external_trial=1))
    assert not eligible(dict(selection, selected_admitted_batches=[128] * 4))
    assert not eligible(dict(selection, attempts=[other, dict(complete, scope="MATCHED_PREFIX")]))
    error = dict(other, external_trial_failure={"reason": "RANK_EXIT_FAILURE"})
    assert not eligible(dict(selection, attempts=[error, complete]))


def test_cold_nodes_share_budget_between_reference_and_certified_push(tmp_path, monkeypatch):
    # All probes in this fixture cost 45 seconds. A 110-second selection
    # cannot afford a third one. A missing report never supplies speed data.
    clock = SimpleNamespace(now=100.0, monotonic=lambda: clock.now, perf_counter=lambda: clock.now)
    monkeypatch.setattr(distributed_launch, "time", clock)
    monkeypatch.setattr(execution_selection, "monotonic", clock.monotonic)
    monkeypatch.setattr(execution_selection, "_cpu_prefix", lambda *_: {"layer_sizes": [1], "stop": "LIMIT"})
    baseline = "balanced_default"
    sparse = "ranked_dense_affine_cyclic_sparse"
    candidates = (baseline, "ranked_dense_affine_cyclic", "ranked_dense_affine_cyclic_materialized",
                  "ranked_dense_affine_cyclic_colors_control", "ranked_dense_affine_cyclic_colors", sparse)
    domains = dict.fromkeys(candidates[1:], 15625)
    graph = GraphDefinition.permutation([[1, 2, 0]], [0, 1, 2])
    inventory = [dict(hostname=name, physical_free_bytes=1024, cold_additional_reserve_bytes=0)
                 for name in ("node-a", "node-b")]
    cluster = SimpleNamespace(placement=SimpleNamespace(rank=0, world=2), scratch=tmp_path,
                              store=None, sequence=1, _local_device=lambda: 0)
    calls = []

    def run_trials(_store, _rank, _world, end, _admit, _launch, choose, **_):
        def probe(variant, cutoff):
            calls.append(variant[0])
            assert clock.now + 45 <= cutoff <= end
            clock.now += 45
            raise external_pilots.ExternalTrialUnavailable("MISSING_RANK_REPORT")

        return choose(end, probe)

    monkeypatch.setattr(external_pilots, "run_execution_trials", run_trials)
    result = distributed_launch.profile_external_execution(
        graph, "native", dict.fromkeys(candidates, {}), "balanced", baseline, inventory, cluster,
        clock.now + 110, dense_domains=domains,
    )
    evidence = result["evidence"]
    assert calls == evidence["external_launch_schedule"]["candidates"] == [baseline, sparse]
    assert evidence["status"] == "INCONCLUSIVE" and result["geometry"] is None
    assert evidence["attempts"][0]["external_trial_failure"]["reason"] == "MISSING_RANK_REPORT"
    assert distributed_launch._external_launch_schedule([inventory[0]] * 2, candidates, domains, {}, None) is None
    # A long control round trip does not rule out a cheaper ranked push.
    remote = distributed_launch._external_launch_schedule(
        inventory, candidates, domains, {}, None, control_seconds=0.18, admission_candidate=baseline)
    assert remote["candidates"] == [baseline, sparse] and "admission_depth" not in remote


def test_control_cost_is_relative_to_the_live_budget_without_inferring_compute_speed():
    schedule = distributed_launch._external_launch_schedule
    inventory = [dict(hostname=h) for h in ("first", "second")]
    ref = "balanced_default"
    calls = (ref, "ranked_dense")
    def price(write, budget):
        return schedule(inventory, calls, {}, {}, None, control_seconds=write,
                        admission_candidate=ref, remaining=budget)
    assert price(.18, 110) is None
    assert price(.18, .6)["admission_depth"] == 1
    assert price(.018, .06)["admission_depth"] == 1
    assert price(.018, .6) is None
    assert price(0., .6) is None


def test_scheduled_prefix_retains_fixed_coordinate_trial_geometry(tmp_path, monkeypatch):
    import time

    baseline = "balanced_default"
    dense = "ranked_dense_affine_cyclic_sparse"
    candidates = (baseline, "ranked_dense_affine_cyclic", dense)
    inventory = [dict(hostname=name, physical_free_bytes=1024, cold_additional_reserve_bytes=0)
                 for name in ("node-a", "node-b")]
    cluster = SimpleNamespace(placement=SimpleNamespace(rank=0, world=2), scratch=tmp_path,
                              store=None, sequence=1, _local_device=lambda: 0)
    graph = GraphDefinition.permutation([[1, 2, 0]], [0, 1, 2])
    envs = {key: {} for key in candidates}
    envs[dense] = {"MGBFS_EXPERIMENTAL_BITMAP": "1"}

    def run_trials(_store, _rank, _world, end, _admit, _launch, choose, **_):
        def probe(variant, cutoff):
            bitmap = variant[0] == dense
            plan = dict(shards=1, batch=64 if bitmap else 128, queue_capacity=256)
            return dict(plan=plan, rank_plans=[plan] * 2, owner_cuts=[0, 1, 2]), dict(
                status="INCOMPLETE", backend="EXPERIMENTAL_PERMUTATION_BITMAP" if bitmap
                else "EXPERIMENTAL_SEGMENTED24")
        return choose(end, probe)

    def compare(graph, keys, preset, deadline, collect, **options):
        assert options["pull_cohort"]["candidates"] == [baseline, dense]
        rows = [dict(candidate=key, scope="MATCHED_PREFIX", layer_sizes=[1, 1],
                     external_trial=collect(key, None, 1, deadline)["external_trial"])
                for key in (baseline, dense)]
        rows[1]["fixed_domain"] = dict(scope="RESIDENT_COORDINATE_PLANES", domain=15625)
        return baseline, dict(attempts=rows, selected=baseline, status="MEASURED")

    monkeypatch.setattr(external_pilots, "run_execution_trials", run_trials)
    monkeypatch.setattr(distributed_launch, "_execution_prefix", lambda plan, report: report)
    monkeypatch.setattr(execution_selection, "_compare_execution", compare)
    result = distributed_launch.profile_external_execution(
        graph, "native", envs, "balanced", baseline, inventory, cluster, time.perf_counter() + 110,
        dense_domains=dict.fromkeys(candidates[1:], 15625))
    assert result["selected"] == dense and result["evidence"]["selected_external_trial"] == 1
    assert result["geometry"]["bitmap"] and result["geometry"]["batch"] == 64
    assert result["geometry"]["admission"][0] is None


@pytest.mark.parametrize("outcome", ["committed", "deadline", "wrong_prefix", "late"])
def test_slow_remote_control_verifies_one_real_prefix_or_refuses(tmp_path, monkeypatch, outcome):
    # The observed cold setup and first commit took about 65 + 17 s.
    # Keep the rank receipt checks real, substituting the external processes.
    clock = SimpleNamespace(now=100.0, monotonic=lambda: clock.now, perf_counter=lambda: clock.now)
    monkeypatch.setattr(distributed_launch, "time", clock)
    monkeypatch.setattr(execution_selection, "monotonic", clock.monotonic)
    graph = GraphDefinition.permutation([[1, 2, 3, 4, 5, 6, 7, 8, 0], [3, 2, 1, 0, 4, 5, 6, 7, 8]], list(range(9)))
    baseline = "balanced_default"
    envs = {baseline: {"MGBFS_EXPERIMENTAL_SEGMENTED24": "1"}, "ranked_dense": {}}
    inventory = [dict(hostname=host, physical_free_bytes=1024, cold_additional_reserve_bytes=0)
                 for host in ("node-a", "node-a", "node-b", "node-b")]
    cluster = SimpleNamespace(placement=SimpleNamespace(rank=0, world=4), scratch=tmp_path,
                              store=None, sequence=1, _local_device=lambda: 0)
    plan = dict(world=4, shards=1, batch=64, capacity=2048, queue_capacity=128, state_bytes=8,
                history_algorithm="HASH")
    cuts = [i << 30 for i in range(5)]
    admission = dict(graph_digest=graph.digest(), devices=[0, 1, 0, 1], owner_cuts=cuts, plan=plan,
                     rank_plans=[plan] * 4)
    memory = dict(admitted_batch=64, actual_queue_capacity=128, admitted_owner_cuts=cuts)
    calls = []

    def run_trials(_store, _rank, _world, end, _admit, _launch, choose, **_):
        def probe(variant, cutoff):
            calls.append(variant)
            assert clock.now + 82 <= cutoff <= end
            if outcome == "deadline":
                clock.now = cutoff
                raise external_pilots.ExternalTrialUnavailable("NATIVE_DEADLINE")
            clock.now = end + 0.01 if outcome == "late" else clock.now + 82
            sizes = [1, 3] if outcome == "wrong_prefix" else [1, 2]
            reports = [dict(rank=i, world=4, device=i % 2, graph_digest=graph.digest(), plan=plan,
                            status="INCOMPLETE", reason="PROFILE_LAYER_LIMIT", layer_sizes=sizes,
                            layer_committed_seconds=[0.0, 17.0], bfs_seconds=17.1,
                            backend="EXPERIMENTAL_SEGMENTED24", segment_strategy="warp", segment_memory=memory)
                       for i in range(4)]
            return admission, reports

        return choose(end, probe)

    monkeypatch.setattr(external_pilots, "run_execution_trials", run_trials)

    def select():
        return distributed_launch.profile_external_execution(
            graph, "native", envs, "balanced", baseline, inventory, cluster, clock.now + 110,
            # Two observed serial writes per remote rank. One launch
            # fits but the writes alone would exhaust a paired budget.
            dense_domains={}, soft_deadline_capable=True, remote_control_seconds=30.0,
        )

    if outcome == "wrong_prefix":
        with pytest.raises(RuntimeError, match="EXECUTION_PILOT_PREFIX_MISMATCH"):
            select()
        return
    result = select()
    evidence = result["evidence"]
    assert calls == [(baseline, 1, True)] and result["selected"] == baseline
    if outcome != "committed":
        assert result["geometry"] is None
        with pytest.raises(NativeSelectionError, match="NATIVE_DEADLINE|EXTERNAL_ADMISSION_PREFIX_UNVERIFIED"):
            require_native_selection(evidence, dict.fromkeys(envs, True))
        return
    require_native_selection(evidence, dict.fromkeys(envs, True))
    assert result["geometry"]["admission"]
    assert evidence["scope"] == "EXTERNAL_ADMISSION_PREFIX" and evidence["speed_status"] == "UNVERIFIED"
    assert evidence["matched_layer_sizes"] == [1, 2] and evidence["selected_external_trial"] == 0
    production = dict(world=4, rank_plans=admission["rank_plans"], segment_memory_by_rank=[memory] * 4,
                      owner_cuts=cuts, status="INCOMPLETE", reason="DEADLINE", layer_sizes=[1, 2, 3])
    assert execution_selection.confirms_execution(evidence, production)
    production["segment_memory_by_rank"][-1] = dict(memory, admitted_batch=32)
    assert not execution_selection.confirms_execution(evidence, production)


@pytest.mark.parametrize("cause", [
    "LAUNCH_BUDGET_EXHAUSTED", "RANK_NOT_READY", "ADMISSION_REFUSED", "ADMISSION_DEADLINE",
    "ADMISSION_UNAVAILABLE", "MISSING_RANK_REPORT", "NATIVE_DEADLINE",
])
def test_trial_failure_reason_reaches_coordinator_and_peer(cause):
    class Store(dict):
        def put(self, key, value, **_):
            self[key] = value

        def try_get(self, key, *, ranks, **_):
            assert ranks == 2
            if key.endswith("/ready/"):
                if cause == "RANK_NOT_READY":
                    raise TimeoutError
                return [True, True]
            assert key.endswith("/reaped/")
            return [self[key + "0"], None if cause == "MISSING_RANK_REPORT" else {
                external_pilots._UNAVAILABLE: cause,
                external_pilots._OBSERVATION: {"phase": "bfs"},
            }]

    def admit(*_):
        if cause == "ADMISSION_REFUSED":
            raise NativeGraphAdmissionError("refused", "DENSE_BITMAP_NO_VRAM")
        if cause == "ADMISSION_DEADLINE":
            raise ProfileBudgetExpired("EXECUTION_GRAPH_PLAN_QUERY_TIMEOUT")
        if cause == "ADMISSION_UNAVAILABLE":
            return None
        return {}, {}

    def choose(end, probe):
        cutoff = 0 if cause == "LAUNCH_BUDGET_EXHAUSTED" else end
        with pytest.raises((ProfileBudgetExpired, NativeGraphAdmissionError)) as failure:
            probe(("plan", 4, False), cutoff)
        assert failure.value.trial_evidence == {"reason": cause, "index": 0}
        if cause == "ADMISSION_REFUSED":
            assert failure.value.native_code == "DENSE_BITMAP_NO_VRAM"
        if cause == "NATIVE_DEADLINE":
            assert type(failure.value) is ProfileBudgetExpired
        if cause == "MISSING_RANK_REPORT":
            assert isinstance(failure.value, external_pilots.ExternalTrialUnavailable)
        return {"evidence": {"status": "INCONCLUSIVE"}}

    store = Store()
    result = external_pilots.run_execution_trials(
        store, 0, 2, None, admit, lambda *_: {"status": "COMPLETE"}, choose,
        prefix="test", max_trials=1, rank_context=True,
    )
    assert result == store["test/selection"]
    trace, = result["evidence"]["external_trials"]
    assert trace["reason"] == cause
    if cause == "NATIVE_DEADLINE":
        assert trace["ranks"][1] == {"rank": 1, "phase": "bfs", "failure": cause}
    if cause == "ADMISSION_REFUSED":
        assert trace["admission"] == "DENSE_BITMAP_NO_VRAM"


def test_reaped_child_preserves_rank_phase_without_promoting_missing_receipt(tmp_path, monkeypatch):
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(external_pilots, "unix_now", lambda: clock.now)

    def child(*_, env, **kwargs):
        Path(env["MGBFS_JOB_PHASE_PATH"]).write_text(json.dumps({
            "schema": 1, "pid": 100, "rank": 1, "device": 0, "phase": "bfs",
            "entered": {"nccl": 101, "bfs": 104, "invalid": 109}, "last_completed_layer": 7,
        }), encoding="utf-8")
        clock.now += 5
        return SimpleNamespace(pid=100, poll=lambda: 0, returncode=0)

    monkeypatch.setattr(external_pilots.subprocess, "Popen", child)
    store = SimpleNamespace(try_get=lambda *_, **kwargs: None)
    report = external_pilots.launch_trial(
        store, "trial", {"additional_reserve_bytes": 0, "graph_digest": "abc"},
        external_pilots.time.perf_counter() + 10, temporary=tmp_path, native="native", definition="graph",
        env={}, rank=1, world=2, device=0, preserve_admission_refusal=True,
    )
    assert report[external_pilots._UNAVAILABLE] == "MISSING_RANK_REPORT"
    row = report[external_pilots._OBSERVATION]
    assert row["phase_entered_seconds"] == {"nccl": 1, "bfs": 4}
    assert row["last_reported_completed_depth"] == 7 and "layer_sizes" not in report


def test_remote_opening_tracks_domain_instead_of_ranker_name():
    inventory = [{"hostname": host} for host in ("a", "b")]
    plain, product, sparse = "ranked_dense", "ranked_dense_product", "ranked_dense_affine_cyclic_sparse"
    for smallest in (plain, product, sparse):
        domains = dict.fromkeys((product, sparse, plain), 64)
        domains[smallest] = 32
        schedule = distributed_launch._external_launch_schedule(
            inventory, ("balanced_default", *domains), domains, {}, None)
        assert schedule["candidates"] == ["balanced_default", smallest]
