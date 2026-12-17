"""Exercise the real prefix-evidence writer across a local path retry."""

import json
from types import SimpleNamespace

import pytest

from multigpubfs import generic_session, launch, nccl_preflight, path_capacity, path_search
from multigpubfs.graph_definition import GraphDefinition
from multigpubfs.process_control import NativeGraphAdmissionError


@pytest.mark.parametrize("second", ["admitted", "headroom", "transport"])
def test_window_rehearsal_before_seed_preserves_both_attempts(tmp_path, monkeypatch, second):
    graph = GraphDefinition.permutation([[0]], [7])
    output = tmp_path / "window"
    env = {"MGBFS_SEGMENT_WINDOW_V1": "1"}
    capabilities = dict(segmented_strategies_v1={"batch": True}, segmented_hash_series_v1=True)
    monkeypatch.setattr(launch, "_native_key_info", lambda *args: capabilities)
    monkeypatch.setattr(path_capacity, "mapped_hash_inventory", lambda: ("host", 128 << 20))
    monkeypatch.setattr(generic_session, "resident_path_inventory", lambda *args: None)
    # Only the transport is cached. Each graph rehearsal needs its own empty directory.
    pool = SimpleNamespace(prepare_family=lambda env: None)
    cache = {("pair", "segmented24", "other"): ({}, dict(status="VERIFIED", policy={}, reserve_bytes=256 << 20))}
    monkeypatch.setattr(generic_session, "_active", pool)
    monkeypatch.setattr(nccl_preflight, "_identity", lambda *args: "pair")
    monkeypatch.setattr(nccl_preflight, "_bound_cache", lambda active: cache)
    monkeypatch.setattr(nccl_preflight, "alternatives", lambda env: pytest.fail("unexpected transport probe"))
    calls = []

    def rehearse(attempt, *args):
        if len(calls) == 1 or second == "headroom":
            raise NativeGraphAdmissionError("prefix refused", "GENERIC_DISTRIBUTED_HEADROOM")
        if second == "transport":
            raise RuntimeError("broken communicator")
        return dict(status="COMPLETE", layer_sizes=[1])

    def run(graph, folder, **options):
        calls.append(folder)
        # As in run_graph, the communication prefix excludes the path's index limits.
        nccl_preflight.prepare("native", options["devices"], {"MGBFS_EXPERIMENTAL_SEGMENTED24": "1"},
                               folder, graph)
        assert options["_native_env"]["MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES"] == "0"
        folder.mkdir()
        rank = dict(status="COMPLETE", stop_reason=None, graph_completed_through_depth=0,
                    native_storage="SEGMENTED_LAYER_BATCH_HASH", native_exchange="COMPACT_PACKET",
                    native_state_bytes=8, lineage_peak_bytes=16, lineage_csr_bytes=0)
        return path_search._agree_window_receipts([dict(rank, layer_rows=[n]) for n in (1, 0)], max_length=0)

    monkeypatch.setattr(nccl_preflight, "_rehearse_prefix", rehearse)
    monkeypatch.setattr(launch, "run_graph", run)

    def window():
        return path_search._launch_native_path(
            graph, output, deadline=None, window_d_min=0, devices=(0, 1), executable="native",
            _native_env=env, memory_preset="maxmemory", _path_targets=[(7,)], _path_bidirectional=False,
            _path_window=dict(max_length=0, disk_budget=4096))

    if second == "transport":
        with pytest.raises(RuntimeError, match="NCCL_PREFLIGHT_NO_VERIFIED_TRANSPORT.*broken communicator"):
            window()
        assert len(calls) == 2
        return

    receipt = window()
    history = receipt["path_capacity_recovery"]
    assert history["mode"] == "REPLAN_BEFORE_SEED"
    assert calls == [output, output / "mapped-index"]
    first, retry = history["attempts"]
    assert first["native_path_admission"]["native_code"] == "GENERIC_DISTRIBUTED_HEADROOM"
    assert first["graph_completed_through_depth"] is None
    reports = [json.loads((p.with_name(p.name + "-communication-evidence") / "report.json").read_text())
               for p in calls]
    assert reports[0]["failure"]["stage"] == "BFS_PREFIX_ADMISSION"
    if second == "headroom":
        assert reports[1]["status"] == "FAILED" and history["selected_attempt"] == 0
        assert retry["native_path_admission"]["launched"] is False
        assert receipt["graph_completed_through_depth"] is None
    else:
        assert reports[1]["status"] == "VERIFIED" and history["selected_attempt"] == 1
        assert receipt["graph_completed_through_depth"] == 0
        assert path_capacity.window_root(output, receipt) == calls[1]
