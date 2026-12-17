"""Admission and result ownership are the same for both native entry points."""

from contextlib import ExitStack
import json

import pytest

from multigpubfs.production_selection import LocalPilotResult, NativeSelectionError, require_native_selection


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


def _capacity_plans():
    from multigpubfs.memory_admission import TraversalArm, TraversalMemory, WorkerPlan

    return {
        "current": TraversalArm(TraversalMemory("segmented24", "batch", "resident", {}), "balanced"),
        "hash_index_mapped": TraversalArm(TraversalMemory(
            "segmented24", "batch", "mapped", {},
            WorkerPlan(hash_index_host_bytes="1000000", hash_index_vram_bytes="0")), "maxmemory"),
    }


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
    decision = dict(selected="current", status="INCONCLUSIVE", attempts=[pilot])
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
    assert plan["pilot_capacity_replan"] == dict(
        candidate="current", last_depth=4, reason="SEGMENT_MEMORY_BUDGET", selected="hash_index_mapped")
    assert plan["selected"] == "hash_index_hybrid"
    assert [(a["candidate"], a["completed_depth"]) for a in result["capacity_recovery"]["attempts"]] == [
        ("hash_index_mapped", 7), ("hash_index_hybrid", 9)]
