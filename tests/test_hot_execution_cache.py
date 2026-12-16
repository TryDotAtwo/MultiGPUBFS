"""The second local BFS must admit only the selected plan, then actually run it."""
from contextlib import nullcontext
import json
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from multigpubfs import GraphDefinition, open_session
from multigpubfs import api, distributed_launch, execution_selection, gpu_memory, memory_admission, profile_selection


@pytest.mark.parametrize("change", ["queue", "pressure", "device", "hint", "config", "abi"])
def test_warm_complete_rechecks_only_selected_geometry_before_catalog(tmp_path, monkeypatch, change):
    graph = GraphDefinition.matrix(2, 1, [([2, 0, 0, 1], 8192), ([2, 1, 0, 1], 8192)], [0, 1])
    sizes = [1, *(1 << n for n in range(13))]
    base = memory_admission.TraversalMemory("segmented24", "batch", "DEFAULT_HASH", {})
    caps = dict(segmented_strategies_v1={"batch": True, "warp": True},
                segmented_warp_hash_safe_v1=True, segmented_hash_series_v1=True)
    inventory = [dict(device=i, uuid=f"gpu{i}", free_bytes=8 << 30, physical_free_bytes=8 << 30,
                      additional_reserve_bytes=0, cold_additional_reserve_bytes=0) for i in range(2)]
    env, calls = {}, []
    queue = 4096
    original = memory_admission.preliminary_traversal_candidates

    def catalog(*args):
        calls.append("catalog")
        return original(*args)

    def plan():
        ranks = [dict(world=2, shards=1, batch=128, queue_capacity=queue, capacity=8192,
                      state_bytes=8, elements=2, history_algorithm="HASH",
                      table_layout="SHARD_HASH_REGIONS_SHARED_OVERFLOW") for _ in range(2)]
        return dict(plan=ranks[0], rank_plans=ranks, owner_cuts=[0, 1 << 31, 1 << 32],
                    graph_digest=graph.digest(), devices=[0, 1], world=2)

    def query(command, **options):
        assert command[1] == "graph-plan" and command[4:] == ["1", "auto", "128"]
        assert json.loads(Path(command[3]).read_text()) == inventory
        calls.append("admit-selected")
        return CompletedProcess(command, 0, json.dumps(plan()), "")

    def admit(_graph, _native, candidates, *_args, **_options):
        calls.append("admit-all")
        return dict.fromkeys(candidates, True), {}

    def choose(_graph, candidates, preset, deadline, probe, **options):
        assert "current" in candidates and len(candidates) > 1
        target = tmp_path / "probe"
        report = probe("current", target, 32, deadline)
        geometry = execution_selection._rank_geometry(report)
        return "current", dict(
            selected="current", completed_candidate="current", candidates=list(candidates),
            status="SMALL_NATIVE_COMPLETE", scope="FULL_BFS", matched_layer_sizes=sizes,
            completed_candidate_layer_sizes=sizes, completed_candidate_geometry=geometry,
            selected_rank_geometry=geometry, selected_admitted_batches=[128, 128],
            selected_admitted_queue_capacities=[queue, queue],
            attempts=[dict(candidate="current", reason="FRONTIER_EXHAUSTED", scope="FULL_BFS")],
        )

    def run(actual, output, *, _native_env, **options):
        if options.get("_prepare_execution_env"):
            return dict(_native_env, MGBFS_SEGMENT_STRATEGY=options["segment_strategy"])
        assert options["segment_strategy"] == "batch" and not options["autotune"]
        if "_profile_layers" in options:
            calls.append("pilot")
        else:
            assert options["shards"] == 1 and options["_batch"] == 128
            calls.append("production")
        output.mkdir()
        (output / "states.json").write_text(json.dumps({"current": [[4096, 1]]}))
        return dict(plan(), status="COMPLETE", reason="FRONTIER_EXHAUSTED", layer_sizes=sizes,
                    bfs_seconds=0.02, backend="EXPERIMENTAL_SEGMENTED24",
                    segment_memory_by_rank=[dict(segment_strategy="batch", resident_codec="unpacked-soa",
                                                 actual_queue_capacity=queue, admitted_batch=128) for _ in range(2)])

    monkeypatch.setattr(api, "native_runtime", lambda *_a, **_k: ("native", env))
    monkeypatch.setattr(api, "run_graph", run)
    monkeypatch.setattr(api.BfsSession, "_live_inventory", lambda *_a: inventory)
    monkeypatch.setattr(api.BfsSession, "_memory_policy", lambda *_a, **_k: (base, caps))
    monkeypatch.setattr(memory_admission, "preliminary_traversal_candidates", catalog)
    monkeypatch.setattr(memory_admission, "automatic_dense", lambda *_a, **_k: (None, None))
    monkeypatch.setattr(distributed_launch, "preflight_execution_candidates", admit)
    monkeypatch.setattr(distributed_launch, "execution_geometry_arms", lambda *_a, **_k: {})
    monkeypatch.setattr(distributed_launch, "native_query", query)
    monkeypatch.setattr(execution_selection, "choose_execution", choose)
    monkeypatch.setattr(gpu_memory, "sample_local_peak", lambda *_a: nullcontext({}))
    monkeypatch.setattr(profile_selection, "registry_source", lambda *_a: None)

    with open_session(devices=(0, 1), output_root=tmp_path) as session:
        first = session.bfs(graph).report["execution_selection"]
        assert first["production_result_source"] == "COMPLETED_LOCAL_PILOT"
        assert calls == ["catalog", "admit-all", "pilot"]
        calls.clear()
        inventory[0]["physical_free_bytes"] -= 1 << 20
        warm = session.bfs(graph).report["execution_selection"]
        assert calls == ["admit-selected", "production"]
        assert warm["reused"] and warm["production_hash_recipe_confirmed"]
        assert warm["production_prefix_confirmed"] and warm["production_geometry_confirmed"]
        assert warm["cache_decision"]["catalog_rebuilt"] is False
        assert warm["cache_pressure_change"] == "READMIT_ONLY"
        assert warm["speed_status"] == "UNVERIFIED"
        assert not any(k.startswith("_execution_cache_") for k in warm)
        calls.clear()
        if change == "queue":
            queue *= 2
        elif change == "pressure":
            for gpu in inventory:
                gpu["additional_reserve_bytes"] += 1 << 20
        elif change == "device":
            inventory[1]["uuid"] = "replacement"
        elif change == "hint":
            updated = GraphDefinition.from_dict(dict(graph.to_dict(), expected_max_unique_states=8192))
            assert updated.digest() == graph.digest()
            graph = updated
        elif change == "config":
            env["MGBFS_PROFILE_PRESSURE_NAMESPACE"] = "other"
        elif change == "abi":
            caps["segmented_graph_revision"] = 2
        changed = session.bfs(graph).report["execution_selection"]
        assert not changed.get("reused")
        assert calls == (["admit-selected"] if change == "queue" else []) + ["catalog", "admit-all", "pilot"]
        if change == "queue":
            assert changed["cache_decision"]["selected_only"]["reason"] == "NATIVE_RECIPE_OR_GEOMETRY_CHANGED"
