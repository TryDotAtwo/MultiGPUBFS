"""Public completion comparisons use native outcomes, not pilot rankings."""

from types import SimpleNamespace

import pytest

from multigpubfs import compare_preset_runs


def _production(preset):
    complete = preset == "maxmemory"
    selected = "hash_index_mapped" if complete else "current"
    report = dict(
        status="COMPLETE" if complete else "INCOMPLETE",
        reason="FRONTIER_EXHAUSTED" if complete else "RESOURCE_10",
        graph_digest="graph-and-start", world=2, devices=[0, 1], states_sha256="terminal",
        bfs_seconds=77 if complete else 4, layer_sizes=[1, 7, 29, 6] if complete else [1, 7, 29],
        session_policy=dict(preset=preset, memory_backend="segmented24"),
        runtime_identity=dict(native_sha256="bin", python_runtime_sha256="python", cuda_library_sha256="cuda"),
        rank_plans=[dict(world=2, generator_backend="cuda") for _ in range(2)],
        segment_strategy="batch", segment_memory_by_rank=[dict(rank=i) for i in range(2)],
        execution_selection=dict(selected=selected, requested_result_contract="LAYER_COUNTS",
                                 status="CAPACITY_FALLBACK_UNVERIFIED" if complete else "INCONCLUSIVE",
                                 production_prefix_confirmed=False, launch_segment_strategy="batch"),
        production_gpu_memory=dict(scope="NVML", samples=10, pci_bus_ids_by_rank=["a", "b"],
                                   baseline_bytes_by_rank=[300 << 20] * 2, peak_bytes_by_rank=[750 << 20] * 2),
    )
    if complete:
        report["capacity_recovery"] = dict(
            status="COMPLETE", mode="RESTART_FROM_SEED", completed_depth=3, attempts=[
                dict(candidate="current", status="INCOMPLETE", completed_depth=2, capacity_stop="SEGMENT_MEMORY_BUDGET"),
                dict(candidate=selected, status="COMPLETE", reason="FRONTIER_EXHAUSTED", completed_depth=3, states=43),
            ])
    else:
        # Free device memory fell below reserve even though this segment
        # was smaller than the remaining logical budget.
        report["segment_memory_by_rank"][1]["resource_detail"] = dict(
            reason="segment_budget", rank=1, completed_depth=2, target_depth=3,
            requested_bytes=1564, remaining_budget_bytes=11920804,
            device_free_bytes=266600448, reserve_bytes=268435456)
    return report


def test_checkpoint_confirms_capacity_only_with_recovered_prefix_on_all_ranks():
    old, new = _production("balanced"), _production("maxmemory")
    for r in (old, new):
        r["execution_selection"]["requested_result_contract"] = "STATE_ARCHIVE"
        r["state_archive"] = dict(graph_digest=r["graph_digest"], world=2, layer_sizes=r["layer_sizes"],
                                  archive_status=r["status"], completed_through_depth=len(r["layer_sizes"]) - 1)
    rec = new["capacity_recovery"]
    rec.update(mode="ARCHIVE_CHECKPOINT", archive_restored_through_depth=2)
    rec["attempts"][0].update(archive_completed_through_depth=2, states=37)
    rec["attempts"][1]["archive_restored_through_depth"] = 2
    for row in new["segment_memory_by_rank"]:
        row["archive_restored_through_depth"] = 2
    comparison = compare_preset_runs(old, new)
    assert comparison["status"] == "CONFIRMED_CAPACITY_COMPLETION"
    assert comparison["speed_status"] == "UNVERIFIED"
    new["segment_memory_by_rank"][1]["archive_restored_through_depth"] = 1
    assert compare_preset_runs(old, new)["status"] == "UNVERIFIED"


@pytest.mark.parametrize("series_limit", [False, True])
def test_public_completion_keeps_search_limit_separate_from_vram(series_limit):
    old, new = _production("balanced"), _production("maxmemory")
    if series_limit:
        old["segment_memory_by_rank"][1]["resource_detail"] = dict(
            reason="hash_lookup_series_limit", completed_depth=2, limit=64, series=65)
        new["production_gpu_memory"]["baseline_bytes_by_rank"] = [284 << 20] * 2
    else:
        new["capacity_recovery"]["selected"] = "hash_index_mapped"
    pair = compare_preset_runs(SimpleNamespace(report=old), new)
    assert pair["status"] == "CONFIRMED_CAPACITY_COMPLETION" and pair["scope"] == "MATCHED_PREFIX"
    assert pair["matched_layer_sizes"] == [1, 7, 29]
    assert (pair["balanced_completed_depth"], pair["maxmemory_completed_depth"]) == (2, 3)
    assert pair["maxmemory_states"] == 43 and pair["selected"] == ["current", "hash_index_mapped"]
    assert pair["balanced_stop"] == ("HASH_SERIES_LIMIT" if series_limit else "SEGMENT_MEMORY_BUDGET")
    assert pair["stop_kind"] == ("HASH_LOOKUP_LIMIT" if series_limit else "VRAM_BUDGET")
    assert pair["baseline_drift_bytes_by_rank"] == [(16 << 20) if series_limit else 0] * 2
    assert pair["speed_status"] == pair["physical_peak_gain_status"] == "UNVERIFIED"
    assert not ({"native_slowdown", "slowdown_limit", "guarded_bytes_saved"} & pair.keys())


@pytest.mark.parametrize(("side", "path", "invalid"), [
    (0, ("reason",), "TIME_LIMIT"),
    (0, ("segment_memory_by_rank", 1, "resource_detail", "completed_depth"), 1),
    (0, ("segment_memory_by_rank", 1, "resource_detail", "device_free_bytes"), 300 << 20),
    (0, ("segment_memory_by_rank", 1, "resource_detail"), dict(
        reason="hash_lookup_series_limit", completed_depth=2, series=64, limit=64)),
    (1, ("layer_sizes",), [1, 6, 30, 6]),
    (1, ("graph_digest",), "other-start"),
    (1, ("runtime_identity", "cuda_library_sha256"), "other-library"),
    (1, ("production_gpu_memory", "baseline_bytes_by_rank"), [300 << 20, (300 << 20) - 1]),
    (1, ("production_gpu_memory", "pci_bus_ids_by_rank"), ["b", "a"]),
    (1, ("production_gpu_memory", "peak_bytes_by_rank"), [750 << 20]),
    (1, ("execution_selection", "requested_result_contract"), "STATE_ARCHIVE"),
    (1, ("rank_plans",), []),
    (1, ("capacity_recovery", "attempts", 1, "candidate"), "other"),
])
def test_completion_refuses_incomparable_or_unsubstantiated_pair(side, path, invalid):
    reports = _production("balanced"), _production("maxmemory")
    target = reports[side]
    for part in path[:-1]:
        target = target[part]
    target[path[-1]] = invalid
    assert compare_preset_runs(*reports) == {"status": "UNVERIFIED"}


def test_pilot_replan_exposes_stop_without_charging_it_as_a_second_production_run():
    from multigpubfs.api import _record_capacity_policy

    old, new = _production("balanced"), _production("maxmemory")
    del new["capacity_recovery"]
    pilot = dict(candidate="current", last_depth=1, reason="SEGMENT_MEMORY_BUDGET",
                 selected="hash_index_mapped")
    new["execution_selection"].update(status="CAPACITY_REPLANNED", pilot_capacity_replan=pilot)
    _record_capacity_policy(new["session_policy"], new)
    recovery = new["capacity_recovery"]
    assert recovery["mode"] == "PILOT_REPLAN" and recovery["pilot_stop"] == pilot
    assert [a["native_seconds"] for a in recovery["attempts"]] == [new["bfs_seconds"]]
    assert compare_preset_runs(old, new)["status"] == "CONFIRMED_CAPACITY_COMPLETION"
    recovery["pilot_stop"]["selected"] = "other"
    assert compare_preset_runs(old, new)["status"] != "CONFIRMED_CAPACITY_COMPLETION"


def test_completion_under_higher_background_pressure_preserves_the_stop():
    old, new = _production("balanced"), _production("maxmemory")
    new["production_gpu_memory"]["baseline_bytes_by_rank"] = [300 << 20, 400 << 20]
    result = compare_preset_runs(old, new)
    assert result["status"] == "CONFIRMED_CAPACITY_COMPLETION"
    assert result["baseline_drift_bytes_by_rank"] == [0, 100 << 20]
    assert result["physical_peak_gain_status"] == "UNVERIFIED"
