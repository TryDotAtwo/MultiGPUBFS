"""The second local BFS must admit only the selected plan, then actually run it."""
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
from subprocess import CompletedProcess
from types import SimpleNamespace

import pytest

from multigpubfs import GraphDefinition, open_session
from multigpubfs import api, distributed_launch, execution_selection, gpu_memory, memory_admission, profile_selection
from multigpubfs.host_memory import STATE_ARCHIVE_DISK_ENV, archive_finalization_reserve
from multigpubfs.traversal_receipt import write_analytic_state_archive, write_state_archive


def _write_archive(graph, output, report, quota):
    """A real signed-state export for the two mocked workers."""
    locators = []
    # The graph appends one binary digit. The positive integers at depth d
    # are precisely the d-bit numbers, with zero alone at the start.
    layers = [range(1)] + [range(1 << (d-1), 1 << d) for d in range(1, len(report["layer_sizes"]))]
    for owner, rank in enumerate(report["segment_memory_by_rank"]):
        directory = output / f"rank-{owner}"
        directory.mkdir()
        part = [layer[owner::2] for layer in layers]
        orbit = SimpleNamespace(iter_layer_states=lambda d, part=part: ((x, 1) for x in part[d]))
        locator, *_ = write_analytic_state_archive(
            directory, graph, orbit, list(map(len, part)), None, count_complete=True,
            sample_limit=1, disk_budget=quota)
        path = Path(locator["path"])
        manifest = dict(json.loads(path.read_text()), rank=owner, world=2)
        raw = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
        path.write_bytes(raw)
        locators.append(dict(locator, **manifest, manifest_sha256=sha256(raw).hexdigest()))
        if quota is not None:
            rank["state_archive_disk_budget_bytes"] = quota
    write_state_archive(output, report, locators)


@pytest.mark.parametrize("change", [
    "queue", "pressure", "device", "hint", "config", "abi",
    "archive-volume", "archive-free", "archive-quota", "archive-cuts", "archive-legacy",
])
def test_warm_complete_rechecks_only_selected_geometry_before_catalog(tmp_path, monkeypatch, change):
    # Drive the native cache path even though this fixture also has a closed form.
    monkeypatch.setattr("multigpubfs.radix_layers.compile_radix_layers", lambda *_: None)
    graph = GraphDefinition.matrix(2, 1, [([2, 0, 0, 1], 8192), ([2, 1, 0, 1], 8192)], [0, 1])
    sizes = [1, *(1 << n for n in range(13))]
    base = memory_admission.TraversalMemory("segmented24", "batch", "DEFAULT_HASH", {})
    caps = dict(segmented_strategies_v1={"batch": True, "warp": True},
                segmented_warp_hash_safe_v1=True, segmented_hash_series_v1=True)
    archive = change.startswith("archive-")
    if archive:
        caps.update(graph_save_all_states_v1=True, graph_profile_state_archive_v1=True,
                    graph_state_archive_rank_budget_v1=change != "archive-legacy")
    inventory = [dict(device=i, uuid=f"gpu{i}", free_bytes=8 << 30, physical_free_bytes=8 << 30,
                      additional_reserve_bytes=0, cold_additional_reserve_bytes=0) for i in range(2)]
    env, calls = {}, []
    queue = 4096
    cut = 1 << 31
    quota_limit = None
    quotas = []
    original = memory_admission.preliminary_traversal_candidates

    def catalog(*args):
        calls.append("catalog")
        return original(*args)

    def plan():
        ranks = [dict(world=2, shards=1, batch=128, queue_capacity=queue, capacity=8192,
                      state_bytes=8, elements=2, history_algorithm="HASH",
                      table_layout="SHARD_HASH_REGIONS_SHARED_OVERFLOW") for _ in range(2)]
        return dict(plan=ranks[0], rank_plans=ranks, owner_cuts=[0, cut, 1 << 32],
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
        contract = {}
        if archive:
            assert options["capture_archive"](_graph, "current", target, report)
            contract = dict(pilot_result_contract="STATE_ARCHIVE", requested_result_contract="STATE_ARCHIVE")
        return "current", dict(
            selected="current", completed_candidate="current", candidates=list(candidates),
            status="SMALL_NATIVE_COMPLETE", scope="FULL_BFS", matched_layer_sizes=sizes,
            completed_candidate_layer_sizes=sizes, completed_candidate_geometry=geometry,
            selected_rank_geometry=geometry, selected_admitted_batches=[128, 128],
            selected_admitted_queue_capacities=[queue, queue],
            attempts=[dict(candidate="current", reason="FRONTIER_EXHAUSTED", scope="FULL_BFS")],
            **contract,
        )

    def run(actual, output, *, _native_env, **options):
        if options.get("_prepare_execution_env"):
            prepared = dict(_native_env, MGBFS_SEGMENT_STRATEGY=options["segment_strategy"])
            if quota_limit is not None:
                prepared[STATE_ARCHIVE_DISK_ENV] = str(quota_limit)
            return prepared
        assert options["segment_strategy"] == "batch" and not options["autotune"]
        if "_profile_layers" in options:
            calls.append("pilot")
        else:
            assert options["shards"] == 1 and options["_batch"] == 128
            calls.append("production")
        output.mkdir()
        snapshot = json.dumps({"current": [[4096, 1]]}).encode()
        (output / "states.json").write_bytes(snapshot)
        report = dict(plan(), status="COMPLETE", reason="FRONTIER_EXHAUSTED", layer_sizes=sizes,
                      states_sha256=sha256(snapshot).hexdigest(),
                      bfs_seconds=0.02, backend="EXPERIMENTAL_SEGMENTED24",
                      segment_memory_by_rank=[dict(segment_strategy="batch", resident_codec="unpacked-soa",
                                                   actual_queue_capacity=queue, admitted_batch=128) for _ in range(2)])
        if archive:
            assert options["save_all_states"] is True
            quota = _native_env.get(STATE_ARCHIVE_DISK_ENV)
            quotas.append(None if quota is None else int(quota))
            _write_archive(actual, output, report, quotas[-1])
        return report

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
        first = session.bfs(graph, save_all_states=archive).report["execution_selection"]
        assert first["production_result_source"] == "COMPLETED_LOCAL_PILOT"
        assert calls == ["catalog", "admit-all", "pilot"]
        calls.clear()
        inventory[0]["physical_free_bytes"] -= 1 << 20
        repeated = session.bfs(graph, save_all_states=archive)
        warm = repeated.report["execution_selection"]
        if change == "archive-legacy":
            assert calls == ["catalog", "admit-all", "admit-selected", "production"]
            assert warm["reused"] and warm["production_archive_prefix_confirmed"]
            assert quotas == [None, None]
            return
        assert calls == ["admit-selected", "production"]
        assert warm["reused"] and warm["production_hash_recipe_confirmed"]
        assert warm["production_prefix_confirmed"] and warm["production_geometry_confirmed"]
        assert warm["cache_decision"]["catalog_rebuilt"] is False
        assert warm["cache_pressure_change"] == "READMIT_ONLY"
        assert warm["speed_status"] == "UNVERIFIED"
        assert not any(k.startswith("_execution_cache_") for k in warm)
        if archive:
            minimum = sum(sizes) * 16 + len(sizes) * 256 + archive_finalization_reserve(2)
            assert quotas == [None, minimum]
            assert warm["live_admission"]["archive_readmission"]["quota_bytes_per_rank"] == [minimum] * 2
            assert warm["production_archive_prefix_confirmed"]
            assert sorted(repeated.iter_states(3)) == [(i, 1) for i in range(4, 8)]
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
        elif change == "archive-volume":
            monkeypatch.setattr(api, "_archive_filesystem_identity", lambda _path: ("other-volume",))
        elif change == "archive-free":
            monkeypatch.setattr("shutil.disk_usage", lambda _path: SimpleNamespace(free=2 << 20))
        elif change == "archive-quota":
            quota_limit = minimum - 1
        elif change == "archive-cuts":
            cut += 17
        changed = session.bfs(graph, save_all_states=archive).report["execution_selection"]
        if change == "archive-cuts":
            assert calls == ["admit-selected", "production"] and quotas[-1] == minimum
            assert changed["production_hash_recipe_confirmed"] and changed["production_archive_prefix_confirmed"]
            assert changed["live_admission"]["geometry_changed"]
            assert changed["live_admission"]["owner_cuts"] == [0, cut, 1 << 32]
            assert changed["speed_status"] == "UNVERIFIED"
            return
        assert not changed.get("reused")
        assert calls == (["admit-selected"] if change in ("queue", "archive-quota") else []) + [
            "catalog", "admit-all", "pilot"]
        if change == "queue":
            assert changed["cache_decision"]["selected_only"]["reason"] == "NATIVE_RECIPE_OR_GEOMETRY_CHANGED"
        elif change in ("archive-free", "archive-quota"):
            expected = ("ARCHIVE_DISK_RESERVE_REFUSED" if change == "archive-free"
                        else "ARCHIVE_PER_RANK_RECIPE_OR_QUOTA_REFUSED")
            assert changed["cache_decision"]["selected_only"]["reason"] == expected
