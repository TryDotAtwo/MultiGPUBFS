"""Completed capacity evidence survives session replay without becoming a timing pilot."""

from copy import deepcopy
from dataclasses import replace
import json

import pytest

from multigpubfs.capacity_recovery import (
    annotate_recovery, attempt_record, recovery_portfolio, recovery_selection,
)
from multigpubfs.graph_definition import GraphDefinition
from multigpubfs.memory_admission import TraversalArm, TraversalMemory, WorkerPlan
from multigpubfs.production_selection import select_native_plan
from multigpubfs.recovery_profile import confirm_recovery_profile, recovery_arm, recovery_profile


GRAPH = GraphDefinition.permutation([[1, 2, 0]], [0, 1, 2])
PRESSURE = ((1000, 20, True, 950), (1050, 20, True, 990))
MAPPED = "hash_index_mapped"


def _catalog():
    memory = TraversalMemory("segmented24", "batch", "base", {})
    mapped = replace(memory, workers=WorkerPlan(hash_index_host_bytes="4096", hash_index_vram_bytes="0"))
    return dict(current=TraversalArm(memory, "balanced"), hash_index_mapped=TraversalArm(mapped, "maxmemory"))


def _report(*, stopped=False, smaller=False, mapped=True):
    shards, batch, queue = (2, 8, 32) if smaller else (4, 16, 64)
    return dict(
        world=2, graph_digest=GRAPH.digest(), backend="EXPERIMENTAL_SEGMENTED24", segment_strategy="batch",
        status="INCOMPLETE" if stopped else "COMPLETE",
        reason="LAYER_CAPACITY_LIMIT" if stopped else "FRONTIER_EXHAUSTED",
        layer_sizes=[1, 1] if stopped else [1, 1, 1], owner_cuts=[0, 1 << 31, 1 << 32],
        rank_plans=[dict(world=2, capacity=256, shards=shards, batch=batch, queue_capacity=queue,
                         state_bytes=24, history_algorithm="HASH") for _ in range(2)],
        segment_memory_by_rank=[dict(rank=i, admitted_batch=batch, actual_queue_capacity=queue,
                                     queues_allocated_bytes=6144, segment_strategy="batch", resident_codec="wide",
                                     hash_snapshot_mapped_host_installations=int(mapped)) for i in range(2)],
    )


def _save(report, selection, configs, **kw):
    options = dict(preset="maxmemory", pressure=PRESSURE, save_all_states=False)
    options.update(kw)
    return recovery_profile(GRAPH, report, selection, configs, **options)


def _pilot(configs):
    selection = dict(status="INCONCLUSIVE", selected="current", candidates=list(configs),
                     attempts=[dict(candidate="current", reason="RESOURCE_10", last_depth=1,
                                    capacity_stop="SEGMENT_MEMORY_BUDGET", capacity_stop_depth=1)])
    select_native_plan(selection, dict.fromkeys(configs, True), configs, preset="maxmemory",
                       save_all_states=False)
    assert selection["selected"] == MAPPED
    return selection


def test_pilot_recovery_replays_exact_counts_without_stale_attempts_or_speed():
    configs = _catalog()
    selection = _pilot(configs)
    report = _report()
    profile = json.loads(json.dumps(_save(report, selection, configs)))
    assert recovery_arm(profile, configs, {MAPPED: True}) is configs[MAPPED]
    assert recovery_arm(profile, configs, {MAPPED: False}) is None
    assert recovery_arm(profile, dict(configs, hash_index_mapped=configs["current"]), {MAPPED: True}) is None
    warm = dict(deepcopy(profile["evidence"]), reused=True, recovery_profile=profile)
    assert warm["attempts"] == [] and warm["seconds"] == 0 and "pilot_capacity_replan" not in warm
    assert confirm_recovery_profile(warm, report)
    assert warm["production_recovery_confirmed"] and warm["speed_status"] == "UNVERIFIED"
    assert warm["production_hash_owner_cuts_confirmed"] and warm["production_geometry_confirmed"]
    from multigpubfs.api import _record_execution_scope

    policy = {"preset": "maxmemory"}
    warm["live_admission"] = {"status": "HASH_RECIPE_READMITTED", "comparison_scope": "ORIGINAL_PILOT_ONLY"}
    _record_execution_scope(policy, {"execution_selection": warm})
    assert policy["execution_comparison_scope"] == warm["live_admission"]["comparison_scope"] == "UNVERIFIED"
    assert warm["pilot_selection_seconds_this_call"] == 0
    assert _save(report, warm, configs)["evidence"] == profile["evidence"]
    assert not confirm_recovery_profile(warm, _report(stopped=True))
    assert not warm["production_recovery_confirmed"]
    with pytest.raises(RuntimeError, match="EXECUTION_PILOT_PREFIX_MISMATCH"):
        confirm_recovery_profile(warm, dict(report, layer_sizes=[1, 2]))


@pytest.mark.parametrize("key", ["hash_capacity_geometry", "hash_index_mapped_geometry"])
def test_workspace_restart_reconstructs_only_current_admitted_recipe(key):
    configs = _catalog()
    admitted = dict.fromkeys(configs, True)
    stopped = _report(stopped=True, mapped=False)
    before = dict(selected="current")
    candidates, _ = recovery_portfolio(stopped, before, configs, admitted, save_all_states=False, generators=1)
    assert key in candidates
    selected = recovery_selection(before, key, configs[key])
    report = _report(smaller=True, mapped="mapped" in key)
    attempts = [attempt_record("current", stopped), attempt_record(key, report)]
    annotate_recovery(report, attempts)["selected"] = key
    profile = json.loads(json.dumps(_save(report, selected, configs)))
    restored = recovery_arm(profile, _catalog(), admitted)
    assert restored == configs[key]
    assert recovery_arm(profile, _catalog(), dict(admitted, **{key: False})) is None
    template = profile["template"]
    assert recovery_arm(profile, _catalog(), dict(admitted, **{template["source"]: False})) is None
    template["limits"]["queue_capacity"] += 1
    assert recovery_arm(profile, _catalog(), admitted) is None


def test_reject_unproved_completion_mismatched_contract_or_partial_receipts():
    configs = _catalog()
    selection = _pilot(configs)
    report = _report()
    assert _save(report, selection, configs, preset="balanced") is None
    assert _save(report, selection, configs, save_all_states=True) is None
    assert _save(dict(report, graph_digest="different"), selection, configs) is None
    assert _save(_report(stopped=True), selection, configs) is None
    assert _save(_report(mapped=False), selection, configs) is None
    assert _save(report, dict(selection, attempts=[]), configs) is None
    report["segment_memory_by_rank"][0]["admitted_owner_cuts"] = report["owner_cuts"]
    assert _save(report, selection, configs) is None


@pytest.mark.parametrize("allowance", [6144, 8192])
def test_same_key_retry_rebuilds_only_from_live_local_budget(monkeypatch, allowance):
    from multigpubfs import host_memory
    from multigpubfs.capacity_recovery import live_snapshot_arm

    available = {"available_bytes": 8 * allowance}
    monkeypatch.setattr(host_memory, "inventory", lambda: available)
    configs = _catalog()
    configs[MAPPED] = live_snapshot_arm(configs[MAPPED], {}, 2)
    report = _report()
    for row in report["segment_memory_by_rank"]:
        row["hash_index_mapped_host_limit_bytes"] = allowance
    selection = recovery_selection({}, MAPPED, configs[MAPPED])
    attempts = [attempt_record(MAPPED, _report(stopped=True)), attempt_record(MAPPED, report)]
    attempts[0]["capacity_stop"] = "HASH_SERIES_LIMIT"
    attempts[1]["snapshot_retry_limit_bytes_per_rank"] = allowance
    receipt = annotate_recovery(report, attempts, selected=MAPPED, selected_index=1)
    profile = json.loads(json.dumps(_save(report, selection, configs)))
    admitted = {MAPPED: True}
    assert recovery_arm(profile, _catalog(), admitted) is None
    assert recovery_arm(profile, _catalog(), admitted, world=2, env={}) == configs[MAPPED]
    assert recovery_arm(profile, _catalog(), admitted, world=2,
                        env={"MGBFS_SEGMENT_HASH_HOST_BYTES": "4096"}) is None
    # More free memory must not invalidate the previously sufficient cap.
    available["available_bytes"] = 8 * 8192
    assert recovery_arm(profile, _catalog(), admitted, world=2, env={}) == configs[MAPPED]
    assert recovery_arm(profile, _catalog(), admitted, world=2, env={}, cluster_budget=allowance-1) is None
    stale = dict(profile, snapshot_limit_bytes_per_rank=allowance-1)
    assert recovery_arm(stale, _catalog(), admitted, world=2, env={}) is None
    available["available_bytes"] = 8 * (allowance-1)
    assert recovery_arm(profile, _catalog(), admitted, world=2, env={}) is None
    receipt["selected_attempt_index"] = 0
    assert _save(report, selection, configs) is None

    # A cluster must use the node-shared budget even though the local
    # process has too little RAM for both ranks on one host.
    assert recovery_arm(profile, _catalog(), admitted, world=2, env={}, cluster_budget=8192) == configs[MAPPED]
    assert recovery_arm(profile, _catalog(), admitted, world=2, env={}, cluster_budget=0) is None



def test_checkpoint_recovery_replays_only_as_a_new_full_archive(monkeypatch):
    from multigpubfs import host_memory
    from multigpubfs.capacity_recovery import live_snapshot_arm

    monkeypatch.setattr(host_memory, "inventory", lambda: dict(available_bytes=65536))
    arms = _catalog()
    arms[MAPPED] = live_snapshot_arm(arms[MAPPED], {}, 2)
    selection = recovery_selection({}, MAPPED, arms[MAPPED])
    selection["requested_result_contract"] = "STATE_ARCHIVE"
    report = _report()
    report["save_all_states"] = True
    for plan in report["rank_plans"]:
        plan["elements"] = GRAPH.state_elements
    for row in report["segment_memory_by_rank"]:
        row.update(hash_index_mapped_host_limit_bytes=8192, archive_restored_through_depth=1)
    report["state_archive"] = dict(archive_status="COMPLETE", completed_through_depth=2,
        state_encoding="signed_int64_le_vectors", graph_digest=GRAPH.digest(),
        layer_sizes=[1, 1, 1], state_width=GRAPH.state_elements)
    attempts = [attempt_record(MAPPED, _report(stopped=True)), attempt_record(MAPPED, report)]
    attempts[0].update(capacity_stop="HASH_SERIES_LIMIT", archive_completed_through_depth=1)
    attempts[1]["snapshot_retry_limit_bytes_per_rank"] = 8192
    annotate_recovery(report, attempts, selected=MAPPED, selected_index=1)
    profile = json.loads(json.dumps(_save(report, selection, arms, save_all_states=True)))
    options = dict(world=2, env={}, cluster_budget=8192)
    assert recovery_arm(profile, _catalog(), {MAPPED: True}, **options) is None
    assert recovery_arm(profile, _catalog(), {MAPPED: True}, save_all_states=True, **options) == arms[MAPPED]
    warm = dict(deepcopy(profile["evidence"]), reused=True, recovery_profile=profile)
    del report["capacity_recovery"]
    for row in report["segment_memory_by_rank"]:
        del row["archive_restored_through_depth"]
    assert confirm_recovery_profile(warm, report)
    assert warm["production_archive_prefix_confirmed"] and warm["speed_status"] == "UNVERIFIED"
    report["state_archive"]["archive_status"] = "INCOMPLETE"
    assert not confirm_recovery_profile(warm, report)
    assert not warm.get("production_archive_prefix_confirmed")
