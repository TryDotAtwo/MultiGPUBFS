"""Admission and result ownership are the same for both native entry points."""

from contextlib import ExitStack
import json

import pytest

from multigpubfs.production_selection import LocalPilotResult, NativeSelectionError, require_native_selection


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


def test_only_maxmemory_can_replan_a_measured_memory_refusal():
    from multigpubfs.memory_admission import TraversalArm, TraversalMemory, WorkerPlan
    from multigpubfs.production_selection import select_native_plan

    plans = {
        "current": TraversalArm(TraversalMemory("segmented24", "batch", "resident", {}), "balanced"),
        "hash_index_mapped": TraversalArm(TraversalMemory(
            "segmented24", "batch", "mapped", {},
            WorkerPlan(hash_index_host_bytes="1000000", hash_index_vram_bytes="0")), "maxmemory"),
    }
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
