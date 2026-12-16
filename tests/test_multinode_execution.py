"""Cold external launch scheduling and evidence, without any CUDA processes."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from multigpubfs import distributed_launch, execution_selection, external_pilots
from multigpubfs.graph_definition import GraphDefinition
from multigpubfs.process_control import NativeGraphAdmissionError, ProfileBudgetExpired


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
