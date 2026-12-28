from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
from itertools import combinations, product
import json
from math import comb
import os
from pathlib import Path
import subprocess
import time
from urllib.error import HTTPError

import pytest

from multigpubfs.graph_definition import GraphDefinition
from multigpubfs.profile_registry import (
    _path,
    export_profiles,
    hardware_key,
    local_profile_topology,
    main,
    matching_profile,
    publish_github_registry,
    read_profile_registry,
    verify_evidence,
    verify_publication,
)
from multigpubfs.profile_selection import cluster_hardware, registry_run_receipt, select_registry_recipe
from multigpubfs.traversal_receipt import merge_terminal_evidence, read_terminal_evidence, write_terminal_evidence


RUNTIME = {"native_sha256": "a" * 64, "cuda_library_sha256": "b" * 64}
TOPOLOGY_TEXT = "GPU4 GPU2\nGPU4 X PHB\nGPU2 PHB X\n"
TOPOLOGY = local_profile_topology(TOPOLOGY_TEXT, [4, 2], {})
INVENTORY = {"devices": [4, 2], "driver_versions": ["535.14", "535.14"], "inventory": [
    {"device": 2, "compute_major": 8, "compute_minor": 6, "sm_count": 28, "total_bytes": 12 << 30},
    {"device": 4, "compute_major": 9, "compute_minor": 0, "sm_count": 132, "total_bytes": 80 << 30},
]}


def _write(path, value):
    raw = json.dumps(value).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _case(path, graph, layers, *, seconds, pack4=False, full=False, compact=None, devices=INVENTORY["devices"],
          layer_sizes=None):
    path.mkdir()
    compact = layers if compact is None else compact
    digest = graph.digest()
    terminal = {"current": layers[-1], "previous_small": layers[-2]}
    plan = {"capacity": 8192, "batch": 128, "shards": 2, "state_bytes": 8 * graph.state_elements,
            "queue_capacity": 4096, "compact_transport": pack4, "history_layers": 1}
    packet = None
    if pack4:
        plan.update(compact_route_lookahead=True, compact_packet_slots=3, compact_receive_slots=3)
        packet = {"protocol": "nccl_compact_credit_v2", "wire_state_bytes_per_row": 0,
                  "wire_record_bytes_per_row": 16, "pack4_direct_owner": True,
                  "byte_direct_owner": False, "split_destination_windows": True,
                  "route_receive_progress": True, "pinned_route_metadata": True,
                  "tx_exchange_slots": 3, "rx_exchange_slots": 3}
    rows = [{"rank": i, "device": device, "segment_strategy": "atomic", "owner_lanes": 2,
             "exact_exchange": not pack4, "actual_queue_capacity": 3072 if pack4 else 4096,
             "banks": 2 if pack4 else 1, "bitmap_owner_page": 0 if pack4 else None,
             "resident_codec": "pack4-v1" if pack4 else "unpacked-soa", "configured_segment_rows": 2048,
             "compact_positions": False, "batch_hash_prefix_probe": False,
             "admitted_batch": 128 if pack4 else 64, "rows_per_bank": 512 + i,
             "peak_live_rows": 2, "packet_transport": packet} for i, device in enumerate(devices)]
    report = {
        "status": "COMPLETE", "reason": "FRONTIER_EXHAUSTED",
        "layer_sizes": [len(layer) for layer in layers] if layer_sizes is None else layer_sizes,
        "graph_digest": digest, "devices": devices, "bfs_seconds": seconds,
        "backend": "EXPERIMENTAL_PERMUTATION_BITMAP" if pack4 else "EXPERIMENTAL_SEGMENTED24",
        "states_sha256": _write(path / "states.json", {"current": compact[-1], "previous_small": compact[-2]}),
        "plan": plan, "rank_plans": [plan, dict(plan, capacity=8191)], "segment_memory_by_rank": rows,
        "size_profile_count": 0, "runtime_identity": RUNTIME, "profile_pressure_namespace": "fixed-headroom",
        "profile_peak_vram_bytes_by_rank": [11, 12] if pack4 else [16, 13],
    }
    if full:
        ranks = [{key: rows[rank::2] for key, rows in terminal.items()} for rank in range(2)]
        write_terminal_evidence(path, merge_terminal_evidence(report, ranks))
        assert read_terminal_evidence(path, report)["depth"] == len(layers) - 1
    _write(path / "report.json", report)
    return path


def test_registry_cannot_export_archive_timings_as_counts(tmp_path):
    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    layers = [[[0, 1]], [[1, 0]]]
    baseline = _case(tmp_path / "balanced", graph, layers, seconds=2)
    archive = _case(tmp_path / "archive", graph, layers, seconds=3)
    report_path = archive / "report.json"
    report = json.loads(report_path.read_bytes())
    _write(report_path, dict(report, state_archive={"archived_through_depth": 1}))

    with pytest.raises(ValueError, match="PROFILE_EVIDENCE_STATE_ARCHIVE_UNSUPPORTED"):
        export_profiles(graph.to_dict(), INVENTORY, TOPOLOGY, baseline, archive,
                        tmp_path / "catalog.json", tmp_path / "evidence")


def test_export_preserves_timing_independent_of_peak_and_transport(tmp_path):
    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    layers = [[[0, 1]], [[1, 0]]]
    baseline = _case(tmp_path / "balanced", graph, layers, seconds=1)
    candidate = _case(tmp_path / "maxmemory", graph, layers, seconds=7, pack4=True)
    catalog, evidence = tmp_path / "catalog.json", tmp_path / "evidence"
    reports = [json.loads((path / "report.json").read_bytes()) for path in (baseline, candidate)]

    def export(idle, runtime):
        for path, report, peaks, background in zip((baseline, candidate), reports, ([100, 100], [49, 45]),
                                                    ([10, 10] if idle else None, idle)):
            row = dict(report, runtime_identity=runtime, profile_peak_vram_bytes_by_rank=peaks)
            if background is not None:
                row["profile_baseline_vram_bytes_by_rank"] = background
            _write(path / "report.json", row)
        return export_profiles(graph.to_dict(), INVENTORY, TOPOLOGY, baseline, candidate, catalog, evidence)

    identity = dict(RUNTIME, nccl_library_sha256="d" * 64)
    with pytest.raises(ValueError, match="VRAM_BASELINE"):
        export([11], identity)
    for idle, runtime in ((None, identity), ([12, 10], identity), ([11, 10], RUNTIME)):
        assert export(idle, runtime)["profiles"]["max_capacity"]["bfs_seconds"] == 7
    entry = export([11, 10], identity)
    assert entry["profiles"]["max_capacity"]["baseline_vram_bytes_by_rank"] == [11, 10]
    verify_publication(catalog, evidence)


def test_registry_archive_export_and_live_replay_isolated_from_counts(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from multigpubfs.traversal_receipt import (
        completed_archive_rank_bytes, write_analytic_state_archive, write_state_archive,
    )

    graph = GraphDefinition.permutation([[1, 0, 2], [0, 2, 1]], [0, 1, 2])
    layers = graph.exact_layers(6)
    runtime = dict(RUNTIME, python_runtime_sha256="c" * 64)
    inventory = dict(devices=[4], driver_versions=["535.14"], inventory=[INVENTORY["inventory"][1]])
    layout = local_profile_topology(TOPOLOGY_TEXT, [4], {})
    catalog, evidence = tmp_path / "catalog.json", tmp_path / "evidence"

    def case(name, seconds, peak, *, archive):
        path = _case(tmp_path / name, graph, layers, seconds=seconds, devices=[4])
        report = json.loads((path / "report.json").read_bytes())
        report.update(world=1, runtime_identity=runtime, profile_peak_vram_bytes_by_rank=[peak],
                      profile_admission_by_rank=[dict(free_bytes_at_admission=2 << 30)],
                      rank_plans=[report["plan"]])
        if archive:
            rank, *_ = write_analytic_state_archive(
                path, graph, SimpleNamespace(iter_layer_states=layers.__getitem__),
                report["layer_sizes"], None, count_complete=True, sample_limit=10,
            )
            write_state_archive(path, report, [rank])
        _write(path / "report.json", report)
        return path, report

    count, _ = case("counts", 0.01, 1, archive=False)
    old = export_profiles(graph.to_dict(), inventory, layout, count, count, catalog, evidence)
    fast, report = case("fast", 1.0, 24, archive=True)
    small, _ = case("small", 2.0, 15, archive=True)
    with pytest.raises(ValueError, match="PROFILE_EVIDENCE_ARCHIVE_INCOMPLETE"):
        export_profiles(graph.to_dict(), inventory, layout, count, small, catalog, evidence, save_all_states=True)
    entry = export_profiles(graph.to_dict(), inventory, layout, fast, small, catalog, evidence, save_all_states=True)
    profiles = read_profile_registry(catalog)
    verify_publication(catalog, evidence)
    assert profiles["schema"] == 4
    assert matching_profile(profiles, graph.digest(), entry["hardware"], runtime) == old
    assert matching_profile(profiles, graph.digest(), entry["hardware"], runtime, save_all_states=True) == entry
    assert not matching_profile(profiles, graph.digest(), entry["hardware"], RUNTIME, save_all_states=True)
    assert not matching_profile(profiles, "0" * 64, entry["hardware"], runtime, save_all_states=True)
    required = completed_archive_rank_bytes(graph, fast, report)
    assert entry["archive"]["rank_bytes"]["balanced"] == required
    witness = json.loads((evidence / (entry["evidence_sha256"] + ".json")).read_bytes())
    witness["cases"]["balanced"]["archive"]["layer_sha256"][1] = "0" * 64
    with pytest.raises(ValueError, match="PROFILE_EVIDENCE_ARCHIVE_LAYER"):
        verify_evidence(json.dumps(witness).encode())

    devices = [dict(inventory["inventory"][0], free_bytes=8 << 30, additional_reserve_bytes=0)]
    volume = dict(identity=["fs"], free=required[0], limit=required[0])
    monkeypatch.setattr("multigpubfs.native_distribution.runtime_identity", lambda *_: runtime)
    monkeypatch.setattr("multigpubfs.profile_selection.query", lambda command, **kwargs: subprocess.CompletedProcess(
        command, 0, stdout=json.dumps(dict(plan=report["plan"], rank_plans=report["rank_plans"], inventory=devices)),
    ))

    def select(preset):
        return select_registry_recipe(
            {"source": str(catalog), "sha256": None}, graph, preset, "native",
            {"MGBFS_PROFILE_PRESSURE_NAMESPACE": "fixed-headroom"},
            dict(segmented24_v1=True, segmented_exact_exchange_v1=True, graph_save_all_states_v1=True,
                 graph_state_archive_rank_budget_v1=True),
            time.monotonic() + 5, hardware=lambda: (devices, [4], layout, "535.14"),
            inventory=lambda: devices, packet_address=None, catalog=profiles, save_all_states=True,
            archive_volumes=lambda: [volume],
        )

    recipe, status = select("balanced")
    assert recipe.evidence == entry["profiles"]["balanced"]
    assert registry_run_receipt(status, recipe.evidence, report, graph=graph, output=fast)["runtime_geometry"] == "MATCHED"
    assert registry_run_receipt(status, recipe.evidence, dict(report, state_archive=None),
                                graph=graph, output=fast)["runtime_geometry"] == "UNVERIFIED"
    small_recipe, small_status = select("maxmemory")
    assert small_recipe.evidence == entry["profiles"]["max_capacity"]
    assert small_status["capacity_comparison"]["baseline_bfs_seconds"] == 1.0
    for field in ("limit", "free"):
        volume[field] -= 1
        assert select("balanced")[1]["reason"] == "ARCHIVE_DISK_ADMISSION"
        volume[field] += 1
    devices[0]["free_bytes"] = (2 << 30) - 1
    assert select("balanced")[1]["status"] == "RECIPE_VRAM_PRESSURE"
    (fast / "states-all" / "states.bin").write_bytes(b"")
    with pytest.raises(ValueError, match="PROFILE_EVIDENCE_ARCHIVE_READ"):
        export_profiles(graph.to_dict(), inventory, layout, fast, small, catalog, evidence, save_all_states=True)


def test_pair_export_pin_cache_and_exact_matching(tmp_path, monkeypatch):
    graph = GraphDefinition.permutation([[1, 0, 2], [0, 2, 1]], [0, 1, 2])
    layers = [[[0, 1, 2]], [[0, 2, 1], [1, 0, 2]], [[1, 2, 0], [2, 0, 1]], [[2, 1, 0]]]
    baseline = _case(tmp_path / "balanced", graph, layers, seconds=1.0)
    capacity = _case(tmp_path / "maxmemory", graph, layers, seconds=4.0, pack4=True)
    rerun = _case(tmp_path / "maxmemory-rerun", graph, layers, seconds=3.0, pack4=True)
    catalog, evidence = tmp_path / "catalog.json", tmp_path / "evidence"

    with pytest.raises(ValueError, match="RANK_PLACEMENT"):
        export_profiles(graph.to_dict(), INVENTORY, TOPOLOGY_TEXT, baseline, capacity, catalog, evidence)

    def export(candidate):
        return export_profiles(graph.to_dict(), INVENTORY, TOPOLOGY, baseline, candidate, catalog, evidence)

    with ThreadPoolExecutor(max_workers=3) as pool:
        first, preferred, again = list(pool.map(export, (capacity, rerun, capacity)))
    assert first == again
    verify_publication(catalog, evidence)
    assert len(read_profile_registry(catalog)["entries"]) == 2
    normalized = local_profile_topology(TOPOLOGY_TEXT.replace("\n", "\r\n"), [4, 2], {})
    key = hardware_key(INVENTORY["inventory"], INVENTORY["devices"], normalized, driver_versions="535.14")
    url = "https://raw.githubusercontent.com/owner/repo/" + "a" * 40 + "/profiles.json"
    data = catalog.read_bytes()
    calls = []

    def fetch(name, *, timeout):
        calls.append((name, timeout))
        return io.BytesIO(data)

    monkeypatch.setattr("multigpubfs.profile_registry.urlopen", fetch)
    cache = tmp_path / "cache"
    with pytest.raises(ValueError, match="PIN_REQUIRED"):
        read_profile_registry(url, cache_dir=cache)
    assert calls == []
    with pytest.raises(ValueError, match="DIGEST"):
        read_profile_registry(url, sha256="f" * 64, cache_dir=cache)
    digest = hashlib.sha256(data).hexdigest()
    with pytest.raises(FileNotFoundError, match="OFFLINE_CACHE_MISS"):
        read_profile_registry(url, sha256=digest, cache_dir=cache, offline=True)
    registry = read_profile_registry(url, sha256=digest, cache_dir=cache)
    assert read_profile_registry(url, sha256=digest, cache_dir=cache, offline=True, timeout=0) == registry
    assert len(calls) == 2
    assert matching_profile(registry, graph.digest(), key, RUNTIME) == preferred
    assert matching_profile(registry, graph.digest(), key, dict(RUNTIME, native_sha256="e" * 64)) is None
    assert matching_profile(registry, graph.digest(), dict(key, driver_versions=["545.12"] * 2), RUNTIME) is None
    assert preferred["capacity_verification"] == "LOWER_PHYSICAL_PEAK"
    assert preferred["profiles"]["max_capacity"]["packet_wire"]["wire_state_bytes_per_row"] == 0
    assert preferred["profiles"]["max_capacity"]["compact_receive_slots"] == 3
    assert preferred["profiles"]["max_capacity"]["bitmap_owner_page"] == 0
    assert preferred["profiles"]["max_capacity"]["queue_capacity"] == 3072
    assert preferred["profiles"]["balanced"]["rank_geometry"][1]["admitted_batch"] == 64
    asset = {"name": f"profiles-{digest}.json", "digest": f"sha256:{digest}",
             "browser_download_url": f"https://github.com/owner/repo/releases/download/v1/profiles-{digest}.json"}
    uploads = []

    def github(command, **options):
        if command[1] == "api":
            return subprocess.CompletedProcess(command, 0, json.dumps({"assets": [asset] if uploads else []}), "")
        assert command[1:4] == ["release", "upload", "v1"] and command[-2:] == ["--repo", "owner/repo"]
        uploads.append(Path(command[4]).read_bytes())
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr("multigpubfs.profile_registry.subprocess.run", github)
    publication = {"url": asset["browser_download_url"], "sha256": digest}
    assert publish_github_registry(catalog, evidence, repo="owner/repo", release="v1") == publication
    assert publish_github_registry(catalog, evidence, repo="owner/repo", release="v1") == publication
    assert uploads == [data]
    evidence_path = evidence / (preferred["evidence_sha256"] + ".json")
    if os.name == "nt":
        evidence_path = Path(f"\\\\?\\{evidence_path}")
    evidence_path.write_bytes(evidence_path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="ENTRY_MISMATCH"):
        verify_publication(catalog, evidence)


def test_registry_rejects_mapped_hash_evidence_before_dropping_worker_state(tmp_path):
    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    layers = [[[0, 1]], [[1, 0]]]
    baseline = _case(tmp_path / "balanced", graph, layers, seconds=1.0)
    capacity = _case(tmp_path / "maxmemory", graph, layers, seconds=1.5)
    catalog, evidence_dir = tmp_path / "catalog.json", tmp_path / "evidence"
    report_path = capacity / "report.json"
    report = json.loads(report_path.read_bytes())
    for rank in report["segment_memory_by_rank"]:
        rank.update(segment_strategy="batch", hash_lookup_series_limit=64, batch_hash_prefix_probe=True)
    _write(report_path, report)

    def export():
        return export_profiles(graph.to_dict(), INVENTORY, TOPOLOGY, baseline, capacity, catalog, evidence_dir)

    entry = export()
    evidence_path = evidence_dir / (entry["evidence_sha256"] + ".json")
    witness = json.loads(_path(evidence_path).read_bytes())
    report["segment_memory_by_rank"][0]["hash_snapshot_mapped_host_installations"] = 1
    _write(report_path, report)
    with pytest.raises(ValueError, match="PROFILE_EVIDENCE_UNREPLAYABLE_WORKER_PLAN"):
        export()
    report["segment_memory_by_rank"][0].update(
        hash_snapshot_mapped_host_installations=0, hash_index_mapped_host_limit_bytes=32 << 20,
    )
    _write(report_path, report)
    with pytest.raises(ValueError, match="PROFILE_EVIDENCE_UNREPLAYABLE_WORKER_PLAN"):
        export()
    assert read_profile_registry(catalog)["entries"] == [entry]

    saved_report = witness["cases"]["max_capacity"]["report"]
    saved_report["segment_memory_by_rank"][0]["hash_snapshot_mapped_peak_bytes"] = -1
    with pytest.raises(ValueError, match="PROFILE_EVIDENCE_UNREPLAYABLE_WORKER_PLAN"):
        verify_evidence(json.dumps(witness).encode())


def test_registry_exports_full_hash_history_with_explicit_rank_geometry(tmp_path):
    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    layers = [[[0, 1]], [[1, 0]]]
    baseline = _case(tmp_path / "balanced", graph, layers, seconds=1.0)
    capacity = _case(tmp_path / "maxmemory", graph, layers, seconds=1.5)
    catalog, evidence_dir = tmp_path / "catalog.json", tmp_path / "evidence"
    report_path = capacity / "report.json"
    report = json.loads(report_path.read_bytes())
    report["execution_selection"] = {"selected": "hash_full_history"}
    for plan in (report["plan"], *report["rank_plans"]):
        plan["history_layers"] = 1
    for rank in report["segment_memory_by_rank"]:
        rank.update(segment_strategy="batch", hash_lookup_series_limit=64)
    _write(report_path, report)

    def export():
        return export_profiles(graph.to_dict(), INVENTORY, TOPOLOGY, baseline, capacity, catalog, evidence_dir)

    entry = export()
    profile = entry["profiles"]["max_capacity"]
    assert (profile["history_layers"], profile["banks"], profile["strategy"]) == (1, 1, "batch")
    verify_publication(catalog, evidence_dir)

    del report["rank_plans"][-1]["history_layers"]
    _write(report_path, report)
    with pytest.raises(ValueError, match="PROFILE_EVIDENCE_UNREPLAYABLE_WORKER_PLAN"):
        export()


@pytest.mark.parametrize("mode", ["suffix", "adjacent", "mixed", "mixed-wide", "mixed-signed", "mixed-interval"])
def test_registry_replays_measured_dense_under_its_exact_geometry(tmp_path, monkeypatch, mode):
    wide = mode == "mixed-wide"
    signed = mode == "mixed-signed"
    mixed_interval = mode == "mixed-interval"
    if wide or signed or mixed_interval:
        mode = "mixed"
    adjacent, mixed = mode == "adjacent", mode == "mixed"
    if mixed:
        width, block_size = 21, 3
        start = list(range(width))
        if mixed_interval:
            # The high digit is 4 of 6, and the rank is even. Interval and
            # cyclic ownership therefore put the start on opposite sides.
            start[:3] = [2, 0, 1]
        else:
            start[-2], start[-1] = start[-1], start[-2]
        generators, final, sizes = [], [], [1]
        for offset in range(0, width, block_size):
            final.extend(reversed(start[offset:offset + block_size]))
            for position in range(offset, offset + block_size - 1):
                move = list(range(width))
                move[position], move[position + 1] = move[position + 1], move[position]
                generators.append(move)
            following = [0] * (len(sizes) + block_size)
            for depth, count in enumerate(sizes):
                for shift, local in enumerate((1, 2, 2, 1)):
                    following[depth + shift] += count * local
            sizes = following
        if wide:
            extension = list(range(width, 48))
            start.extend(extension)
            final.extend(extension)
            for move in generators:
                move.extend(extension)
        if signed:
            symbols = [-(1 << 63), *range(-7, 0), *range(256, 268), (1 << 63) - 1]
            start = [symbols[index] for index in start]
            final = [symbols[index] for index in final]
        graph = GraphDefinition.permutation(generators, start)
        layers = [[graph.successor(final, label) for label in range(len(generators))], [final]]
        assert sum(sizes) == 6 ** 7 > 32768
    else:
        graph = GraphDefinition.permutation([[1, 0, 2], [0, 2, 1]], [0, 1, 2])
        layers, sizes = graph.exact_layers(16), None
    original = _case(tmp_path / "balanced", graph, layers, seconds=2.0, layer_sizes=sizes)
    capacity = _case(tmp_path / "maxmemory", graph, layers, seconds=4.0, pack4=not mixed, layer_sizes=sizes)
    dense = _case(tmp_path / "dense", graph, layers, seconds=1.0, pack4=True, layer_sizes=sizes)
    catalog, evidence_dir = tmp_path / "catalog.json", tmp_path / "evidence"

    def export(baseline):
        return export_profiles(graph.to_dict(), INVENTORY, TOPOLOGY, baseline, capacity, catalog, evidence_dir)

    previous = export(original)
    report_path = dense / "report.json"
    report = json.loads(report_path.read_bytes())
    suffix = None if mixed else 0 if adjacent else 1
    mode_layout = {"suffix": "suffix-interval", "adjacent": "lex-rank-interval", "mixed": "cyclic"}
    for rank in report["segment_memory_by_rank"]:
        rank.update(resident_codec="dense-ranked-v1", bitmap_frontier="dense",
                    bitmap_owner_layout="mixed-rank-interval" if mixed_interval else mode_layout[mode],
                    bitmap_owner_suffix=suffix, bitmap_xor_route=False,
                    bitmap_bytes=8, frontier_bitmap_bytes=16, frontier_workspace_bytes=2048,
                    transport_device_peak_bytes=1024,
                    frontier_tile_index={"prefix_layout": "grouped", "capacity_tiles": 1})
        rank["packet_transport"].update(adjacent_rank_action=adjacent, product_rank_action=mixed,
                                        mixed_rank_action=mixed, rank_prefilter_enabled=False)
        if adjacent or mixed:
            rank["packet_transport"].update(wire_record_bytes_per_row=4, pack4_direct_owner=False)
        if mixed:
            domain = sum(sizes)
            bitmap_bytes = ((domain // 2 + 63) // 64) * 8
            rank.update(bitmap_domain=domain, bitmap_owner_rows=domain // 2, bitmap_logical_owner=1 - rank["rank"],
                        product_route_generators=graph.generator_count, bitmap_bytes=bitmap_bytes,
                        frontier_bitmap_bytes=2 * bitmap_bytes)
            rank["packet_transport"]["destination_local_rank_bytes"] = 4
            if mixed_interval:
                rank["packet_transport"]["destination_rank_logical_owner"] = rank["bitmap_logical_owner"]
    if mixed:
        for plan in [report["plan"], *report["rank_plans"]]:
            plan["state_bytes"] = 8 if signed else 1
    _write(report_path, report)
    preferred = export(dense)
    assert read_profile_registry(catalog)["schema"] == 3
    assert previous in read_profile_registry(catalog)["entries"]
    verify_publication(catalog, evidence_dir)

    inventory = {row["device"]: row for row in INVENTORY["inventory"]}
    rows = [dict(inventory[device], free_bytes=8 << 30, additional_reserve_bytes=0)
            for device in INVENTORY["devices"]]
    settings = []

    def graph_plan(command, *, env, **_):
        settings.append(env)
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps({
            "plan": report["plan"], "rank_plans": report["rank_plans"], "inventory": rows,
        }))

    monkeypatch.setattr("multigpubfs.native_distribution.runtime_identity", lambda *_: RUNTIME)
    monkeypatch.setattr("multigpubfs.profile_selection.query", graph_plan)
    capabilities = {key: True for key in ("segmented24_v1", "permutation_bitmap_v1",
                                           "segmented_packet_transport_v1", "bitmap_dense_grouped_prefix_v1",
                                           "segmented_exact_exchange_v1")}
    if mixed:
        capabilities.update(bitmap_dense_product_rank_v1=True, bitmap_dense_mixed_rank_v1=True,
                            permutation_bitmap_position_orbits_v1=True)
    else:
        capabilities.update(bitmap_pack4_experimental_v1=True, bitmap_dense_rank_interval_v1=True)

    def select(caps, overrides=None):
        return select_registry_recipe(
            {"source": str(catalog), "sha256": None}, graph, "balanced", "test-native",
            {"MGBFS_PROFILE_PRESSURE_NAMESPACE": "fixed-headroom", **(overrides or {})}, caps,
            time.monotonic() + 5, hardware=lambda: (rows, INVENTORY["devices"], TOPOLOGY, "535.14"),
            inventory=lambda: rows, packet_address=lambda: "127.0.0.1:10100",
        )

    if signed or mixed_interval:
        legacy, _ = select(capabilities)
        assert legacy is None or "dense_product" not in legacy.evidence
        assert all(row.get("MGBFS_DENSE_PRODUCT_RANK") != "1" for row in settings)
        settings.clear()
    if wide or signed:
        capabilities["bitmap_dense_mixed_wide_states_v1"] = True
    if mixed_interval:
        capabilities["bitmap_dense_mixed_rank_interval_v1"] = True
        explicit, _ = select(capabilities, {"MGBFS_SEGMENT_DENSE_MIXED_INTERVAL": "0"})
        assert explicit is None or "dense_product" not in explicit.evidence
        settings.clear()
    recipe, receipt = select(capabilities)
    assert recipe is not None, receipt
    assert recipe.evidence == preferred["profiles"]["balanced"]
    layout = {"suffix": {"suffix_length": 1}, "adjacent": "lex-rank-interval", "mixed": "cyclic"}[mode]
    if mixed_interval:
        assert recipe.memory.launch_options["bitmap_owner_page"] == 0
        assert "bitmap_owner_layout" not in recipe.memory.launch_options
        assert recipe.evidence["dense_product"]["owner_layout"] == "mixed-rank-interval"
        assert settings[0]["MGBFS_SEGMENT_DENSE_MIXED_INTERVAL"] == "1"
    else:
        assert recipe.memory.launch_options["bitmap_owner_layout"] == layout
    assert recipe.memory.launch_options["bitmap_pack4"] is (not mixed)
    assert settings[0]["MGBFS_BITMAP_FRONTIER"] == "dense"
    assert settings[0]["MGBFS_BITMAP_DENSE_PREFIX"] == "grouped"
    assert settings[0].get("MGBFS_SEGMENT_BITMAP_OWNER_SUFFIX") == (None if mixed else str(suffix))
    assert settings[0]["MGBFS_DENSE_ADJACENT_RANK"] == str(int(adjacent))
    assert settings[0]["MGBFS_DENSE_PRODUCT_RANK"] == str(int(mixed))
    if mixed:
        assert recipe.evidence["dense_product"]["logical_owners"] == [1, 0]
        assert settings[0]["MGBFS_DENSE_XOR_PULL"] == "0"
    assert registry_run_receipt(receipt, recipe.evidence, report)["runtime_geometry"] == "MATCHED"
    if signed:
        assert recipe.evidence["state_bytes"] == 8
        report["plan"]["state_bytes"] = 1
        _write(report_path, report)
        with pytest.raises(ValueError, match="PROFILE_EVIDENCE_UNREPLAYABLE_WORKER_PLAN"):
            export(dense)
        report["plan"]["state_bytes"] = 8
    report["segment_memory_by_rank"][-1]["frontier_tile_index"]["capacity_tiles"] = 0
    assert registry_run_receipt(receipt, recipe.evidence, report)["runtime_geometry"] == "CHANGED"
    if mixed_interval:
        report["segment_memory_by_rank"][-1]["packet_transport"]["destination_rank_logical_owner"] ^= 1
    elif mixed:
        report["segment_memory_by_rank"][-1]["bitmap_owner_rows"] += 1
    else:
        report["segment_memory_by_rank"][-1]["packet_transport"]["product_rank_action"] = True
    _write(report_path, report)
    with pytest.raises(ValueError, match="PROFILE_EVIDENCE_UNREPLAYABLE_WORKER_PLAN"):
        export(dense)


def test_registry_verifies_large_coupled_xor_layers_and_full_terminal_sets(tmp_path):
    axes = 17
    start = list(range(2 * axes))

    def flipped(indices):
        state = start.copy()
        for axis in indices:
            i = 2 * axis
            state[i], state[i + 1] = state[i + 1], state[i]
        return state

    graph = GraphDefinition.permutation([flipped([bit]) for bit in range(axes)] + [flipped(range(3))], start)
    sizes = [0] * axes
    terminal = {axes - 2: [], axes - 1: []}
    for mask in range(8):
        first = [axis for axis in range(3) if mask & (1 << axis)]
        # Either flip the needed first bits, or use the three-bit move and
        # restore the others. All later bits require their individual moves.
        local_depth = min(len(first), 4 - len(first))
        for rest in range(axes - 2):
            sizes[local_depth + rest] += comb(axes - 3, rest)
        for depth, states in terminal.items():
            rest = depth - local_depth
            if 0 <= rest <= axes - 3:
                states.extend(flipped([*first, *tail]) for tail in combinations(range(3, axes), rest))
    assert sum(sizes) == 1 << axes and sum(sizes) > 32768
    layers = list(terminal.values())
    baseline = _case(tmp_path / "balanced", graph, layers, seconds=1.0, layer_sizes=sizes)
    capacity = _case(tmp_path / "maxmemory", graph, layers, seconds=2.0, layer_sizes=sizes)
    catalog, evidence_dir = tmp_path / "catalog.json", tmp_path / "evidence"

    def export():
        return export_profiles(graph.to_dict(), INVENTORY, TOPOLOGY, baseline, capacity, catalog, evidence_dir)

    export()
    verify_publication(catalog, evidence_dir)
    report_path = capacity / "report.json"
    report = json.loads(report_path.read_bytes())
    final = [*layers[-1]]
    final[-1] = final[0]
    report["states_sha256"] = _write(capacity / "states.json", {"current": final, "previous_small": layers[-2]})
    _write(report_path, report)
    with pytest.raises(ValueError, match="PROFILE_EVIDENCE_TERMINAL_SETS"):
        export()


def test_registry_verifies_large_directed_translation_layers_and_terminal_sets(tmp_path):
    modulus, axes = 37, 3
    width = axes + 1
    generators = []
    for axis in range(axes):
        matrix = [int(row == col or (row == axis and col == axes))
                  for row in range(width) for col in range(width)]
        generators.append((matrix, modulus))
    graph = GraphDefinition.matrix(width, 1, generators, [0] * axes + [1])

    diameter = axes * (modulus - 1)
    sizes = [0] * (diameter + 1)
    terminal = {diameter - 1: [], diameter: []}
    # Each coordinate requires exactly its residue's number of unit increments.
    for residues in product(range(modulus), repeat=axes):
        depth = sum(residues)
        sizes[depth] += 1
        if depth in terminal:
            terminal[depth].append([*residues, 1])
    assert sum(sizes) == modulus ** axes > 32768
    layers = list(terminal.values())
    balanced = _case(tmp_path / "balanced", graph, layers, seconds=1.0, layer_sizes=sizes)
    maxmemory = _case(tmp_path / "maxmemory", graph, layers, seconds=2.0, layer_sizes=sizes)
    catalog, evidence_dir = tmp_path / "catalog.json", tmp_path / "evidence"

    def export():
        return export_profiles(graph.to_dict(), INVENTORY, TOPOLOGY, balanced, maxmemory, catalog, evidence_dir)

    export()
    verify_publication(catalog, evidence_dir)
    report_path = maxmemory / "report.json"
    report = json.loads(report_path.read_bytes())
    report["states_sha256"] = _write(maxmemory / "states.json", {
        "current": layers[-2][:1], "previous_small": layers[-2],
    })
    _write(report_path, report)
    with pytest.raises(ValueError, match="PROFILE_EVIDENCE_TERMINAL_SETS"):
        export()


def test_private_release_import_verifies_bytes_before_caching(tmp_path, monkeypatch):
    registry = {"schema": 2, "entries": []}
    data = json.dumps(registry).encode()
    digest = hashlib.sha256(data).hexdigest()
    url = "https://github.com/owner/repo/releases/download/research%2Fv1/private%20asset.json"
    fetched = []
    asset_data = data.replace(b"2", b"1")

    def anonymous(name, *, timeout):
        assert name == url and 0 < timeout <= 5
        raise HTTPError(name, 404, "Not Found", None, None)

    def authenticated(command, *, stdin, capture_output, env, timeout, check):
        assert command[:7] == ["gh", "api", "--hostname", "github.com", "--method", "GET",
                              "repos/owner/repo/releases/tags/research%2Fv1" if not fetched
                              else "repos/owner/repo/releases/assets/42"]
        assert stdin == subprocess.DEVNULL and capture_output and check
        assert env["GH_PROMPT_DISABLED"] == "1" and 0 < timeout <= 5
        if not fetched:
            assert command[7] == "--jq" and '"private asset.json"' in command[8]
            payload = json.dumps({"id": 42, "size": len(data), "digest": f"sha256:{digest}"}).encode()
        else:
            assert command[7:] == ["-H", "Accept: application/octet-stream"]
            payload = asset_data
        fetched.append(command[6])
        return subprocess.CompletedProcess(command, 0, payload, b"")

    monkeypatch.setattr("multigpubfs.profile_registry.urlopen", anonymous)
    monkeypatch.setattr("multigpubfs.profile_registry.subprocess.run", authenticated)
    cache = tmp_path / "cache"
    with pytest.raises(ValueError, match="PROFILE_REGISTRY_DIGEST"):
        read_profile_registry(url, sha256=digest, cache_dir=cache)
    assert not cache.exists()
    asset_data = data
    fetched.clear()
    assert read_profile_registry(url, sha256=digest, cache_dir=cache) == registry
    assert len(fetched) == 2
    assert read_profile_registry(url, sha256=digest, cache_dir=cache, offline=True, timeout=0) == registry
    assert len(fetched) == 2


def test_registry_cli_prefetch_uses_explicit_download_timeout(tmp_path, monkeypatch):
    registry = {"schema": 2, "entries": []}
    data = json.dumps(registry).encode()
    digest = hashlib.sha256(data).hexdigest()
    url = "https://github.com/owner/repo/releases/download/v1/profiles.json"
    cache = tmp_path / "cache"
    output = tmp_path / "catalog.json"
    calls = []

    def download(source, deadline):
        import time

        assert source == url and 5 < deadline - time.monotonic() <= 20
        calls.append(source)
        return data

    monkeypatch.setattr("multigpubfs.profile_registry._public_catalog_bytes", download)
    arguments = ["import", url, "--sha256", digest, "--cache-dir", str(cache), "--output", str(output)]
    main(arguments + ["--timeout", "20"])
    assert json.loads(output.read_bytes()) == registry
    main(arguments + ["--offline"])
    assert calls == [url]


def test_cli_merges_verified_bundles_for_publication(tmp_path):
    from multigpubfs.cli import main as cli

    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    layers = [[[0, 1]], [[1, 0]]]
    baseline = _case(tmp_path / "b", graph, layers, seconds=1.0)
    sources = []
    entries = []
    for index, seconds in enumerate((4.0, 2.0)):
        root = tmp_path / str(index)
        root.mkdir()
        capacity = _case(root / "m", graph, layers, seconds=seconds, pack4=True)
        catalog, evidence = root / "registry.json", root / "evidence"
        sources.append(["--from", str(catalog), str(evidence)])
        entries.append(export_profiles(graph.to_dict(), INVENTORY, TOPOLOGY, baseline, capacity,
                                       catalog, evidence))

    catalog, evidence = tmp_path / "registry.json", tmp_path / "merged"
    command = ["profiles", "merge", "--registry", str(catalog), "--evidence-dir", str(evidence)]
    cli([*command, *sources[0]])
    cli([*command, *sources[1], *sources[0]])
    raw = verify_publication(catalog, evidence)
    assert json.loads(raw)["entries"] == sorted(entries, key=lambda entry: entry["evidence_sha256"])
    topology = hardware_key(INVENTORY["inventory"], INVENTORY["devices"], TOPOLOGY,
                            driver_versions=INVENTORY["driver_versions"])
    assert matching_profile(json.loads(raw), graph.digest(), topology, RUNTIME) == entries[1]

    entry = entries[1]["evidence_sha256"]
    witness = Path(sources[1][2]) / (entry + ".json")
    if os.name == "nt":
        witness = Path(f"\\\\?\\{witness}")
    witness.write_bytes(witness.read_bytes() + b" ")
    with pytest.raises(ValueError, match="ENTRY_MISMATCH"):
        cli([*command, *sources[1]])
    assert catalog.read_bytes() == raw


def test_cluster_export_matches_live_rank_topology_with_repeated_local_devices(tmp_path):
    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    layers = [[[0, 1]], [[1, 0]]]
    devices = [0, 0]
    inventory = [dict(row, device=0) for row in reversed(INVENTORY["inventory"])]
    metadata = [
        {"host": host, "topology": "GPU0\nGPU0 X", "driver": driver,
         "network": {"NCCL_NET": hashlib.sha256(b"Socket").hexdigest()}, "topology_device": 0}
        for host, driver in (("node-a", "535.14"), ("node-b", "545.12"))
    ]
    topology = {"rank_metadata": metadata}
    launch = {"graph_digest": graph.digest(), "devices": devices, "inventory": inventory}
    baseline = _case(tmp_path / "b", graph, layers, seconds=1.0, devices=devices)
    capacity = _case(tmp_path / "m", graph, layers, seconds=2.0, pack4=True, devices=devices)
    for arm in (baseline, capacity):
        report = json.loads((arm / "report.json").read_bytes())
        _write(arm / "report.json", dict(report, rank_hostnames=["node-a", "node-b"]))
        _write(arm / "launch.json", launch)

    graph_path, topology_path = tmp_path / "graph.json", tmp_path / "topology.json"
    _write(graph_path, graph.to_dict())
    _write(topology_path, topology)
    catalog, evidence = tmp_path / "catalog.json", tmp_path / "e"
    main(["export", "--graph", str(graph_path), "--inventory", str(baseline / "launch.json"),
          "--topology", str(topology_path), "--baseline", str(baseline), "--capacity", str(capacity),
          "--registry", str(catalog), "--evidence-dir", str(evidence)])
    verified = json.loads(verify_publication(catalog, evidence))
    entry = verified["entries"][0]
    assert [rank["sm"] for rank in entry["hardware"]["ranks"]] == [90, 86]
    assert entry["hardware"]["driver_versions"] == ["535.14", "545.12"]
    assert entry["capacity_verification"] == "LOWER_PHYSICAL_PEAK"
    witness = json.loads((evidence / (entry["evidence_sha256"] + ".json")).read_bytes())
    # Old evidence can still be audited. Its inferred placements must not hash as bound ones.
    witness.pop("rank_slots_version")
    for rank in witness["topology"]["rank_metadata"]:
        rank.pop("topology_device")
    legacy = verify_evidence(json.dumps(witness).encode())
    assert legacy["hardware"] != entry["hardware"]
    with pytest.raises(ValueError, match="RANK_PLACEMENT"):
        export_profiles(graph.to_dict(), launch, witness["topology"], baseline, capacity, catalog, evidence)
    # CUDA ordinals and host names are receipt data. Physical rank order determines lookup.
    renamed = [dict(rank, host=f"rack-new-{i}", topology_device=0) for i, rank in enumerate(metadata)]
    renumbered = [dict(row, device=i + 3) for i, row in enumerate(inventory)]
    rows, actual, layout, drivers = cluster_hardware(renamed, renumbered)
    assert matching_profile(verified, graph.digest(), hardware_key(
        rows, actual, layout, driver_versions=drivers, require_rank_slots=True,
    ), RUNTIME) == entry
    key = hardware_key(inventory[::-1], devices, {"rank_metadata": metadata[::-1]}, require_rank_slots=True)
    assert matching_profile(verified, graph.digest(), key, RUNTIME) is None

    def export():
        return export_profiles(graph.to_dict(), launch, topology, baseline, capacity, catalog, evidence)

    report_path = capacity / "report.json"
    report = json.loads(report_path.read_bytes())
    _write(report_path, dict(report, profile_pressure_namespace="different-headroom"))
    assert export()["capacity_verification"] == "UNVERIFIED"
    _write(report_path, dict(report, rank_hostnames=["node-b", "node-a"]))
    with pytest.raises(ValueError, match="RANK_PLACEMENT"):
        export()
    _write(report_path, report)
    _write(capacity / "launch.json", dict(launch, inventory=inventory[::-1]))
    with pytest.raises(ValueError, match="RANK_PLACEMENT"):
        export()


def test_same_host_repeated_cuda_ordinals_need_distinct_topology_slots():
    topology = "GPU0 GPU1\nGPU0 X PHB\nGPU1 PHB X\n"
    ranks = [dict(host="one-node", topology=topology, driver="535.14", network={}) for _ in range(2)]
    rows = [dict(rank, device=0) for rank in INVENTORY["inventory"]]
    assert hardware_key(rows, [0, 0], {"rank_metadata": ranks}) is None
    partial = {"rank_metadata": [ranks[0], dict(ranks[1], topology_device=1)]}
    assert hardware_key(rows, [0, 0], partial) is None
    ranked = {"rank_metadata": [dict(rank, topology_device=i) for i, rank in enumerate(ranks)]}
    key = hardware_key(rows, [0, 0], ranked)
    assert key and hardware_key(rows, [0, 0], ranked, legacy_cluster=True) is None
    rows = [dict(row, device=i) for i, row in enumerate(rows)]
    assert hardware_key(rows, [0, 1], {"rank_metadata": ranks}) == key
    assert hardware_key(rows, [0, 1], {"rank_metadata": ranks}, legacy_cluster=True) == hardware_key(
        rows, [0, 1], topology, driver_versions="535.14",
    )
    strict_key = hardware_key(rows, [0, 1], ranked, require_rank_slots=True)
    assert strict_key and strict_key != key
    assert hardware_key(rows, [0, 1], {"rank_metadata": ranks}, require_rank_slots=True) is None
    split_hosts = {"rank_metadata": [dict(rank, host=f"host-{i}") for i, rank in enumerate(ranked["rank_metadata"])]}
    assert hardware_key(rows, [0, 1], split_hosts, require_rank_slots=True) != strict_key
    assert hardware_key(rows[:1], [0], topology, driver_versions="535.14", require_rank_slots=True) == hardware_key(
        rows[:1], [0], topology, driver_versions="535.14",
    )


@pytest.mark.parametrize("modulus", [2048, 2049])
def test_full_terminal_witness_must_be_bound_when_either_layer_exceeds_sample(tmp_path, modulus):
    graph = GraphDefinition.matrix(2, 1, [([2, 0, 0, 1], modulus), ([2, 1, 0, 1], modulus)], [0, 1])
    layers = [[[0, 1]]]
    a = 1
    while a < modulus:
        layers.append([[x, 1] for x in range(a, min(2 * a, modulus))])
        a *= 2
    samples = layers[:-2] + [layers[-2] if len(layers[-2]) < 1000 else [], layers[-1][:1000]]
    sampled = _case(tmp_path / "sample", graph, layers, seconds=1.0, compact=samples)
    full = _case(tmp_path / "full", graph, layers, seconds=2.0, full=True, compact=samples)
    slower = _case(tmp_path / "too-slow", graph, layers, seconds=8.01, full=True, compact=samples)
    catalog, evidence = tmp_path / "catalog.json", tmp_path / "evidence"
    with pytest.raises(ValueError, match="TERMINAL_SETS"):
        export_profiles(graph.to_dict(), INVENTORY, TOPOLOGY, full, sampled, catalog, evidence)
    assert export_profiles(graph.to_dict(), INVENTORY, TOPOLOGY, full, slower, catalog, evidence)["capacity_verification"] == "UNVERIFIED"
    assert export_profiles(graph.to_dict(), INVENTORY, TOPOLOGY, full, full, catalog, evidence)[
        "capacity_verification"] == "UNVERIFIED"
    witness = full / "terminal_states.json"
    witness.write_bytes(witness.read_bytes() + b" ")
    with pytest.raises(ValueError, match="TERMINAL_DIGEST"):
        export_profiles(graph.to_dict(), INVENTORY, TOPOLOGY, full, full, catalog, evidence)


def test_profile_clock_includes_publication_without_mixing_legacy_times(tmp_path, monkeypatch):
    from multigpubfs.api import TraversalResult
    from multigpubfs.profile_selection import _ordered_profiles

    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    layers = [[[0, 1]], [[1, 0]]]

    def measured(name, native, wall, packed):
        path = _case(tmp_path / name, graph, layers, seconds=native, pack4=packed)
        report = json.loads((path / "report.json").read_bytes())
        return TraversalResult(path, graph, report, {}, {}, api_seconds=wall)

    baseline = measured("baseline", 1., 9., False)
    capacity = measured("capacity", 4., 5., True)
    catalog, evidence = tmp_path / "catalog.json", tmp_path / "evidence"
    topology = local_profile_topology("GPU4 GPU2 GPU7\nGPU4 X PHB PHB\nGPU2 PHB X PHB\nGPU7 PHB PHB X\n", [4, 2], {})
    entry = export_profiles(graph.to_dict(), INVENTORY, topology, baseline, capacity, catalog, evidence)
    verify_publication(catalog, evidence)
    rows, clock = _ordered_profiles([entry], "balanced")
    assert clock == "api_seconds" and rows[0][1] == "max_capacity"
    assert entry["local_slots"] == [4, 2]
    from multigpubfs.profile_selection import _local_profile_groups

    # Visible ordinals differ from physical slots. A third ordinal
    # belongs to the current allocation but not the measured subgroup.
    expanded = dict(topology, topology_devices=[2, 4, 7])
    inventory = [dict(row, device=i) for i, row in enumerate(INVENTORY["inventory"])]
    inventory.append(dict(inventory[0], device=2))

    def groups(limit):
        return _local_profile_groups({"entries": [entry]}, graph.digest(), (0, 1, 2),
                                     expanded, inventory, "535.14", limit)

    assert [row[1] for row in groups(6.)] == [(1, 0)]
    assert not groups(5.)
    # Stale fast observations cannot advance this group past a faster incumbent.
    stale = json.loads(json.dumps(entry))
    stale["evidence_sha256"] = "c" * 64
    for arm in stale["profiles"].values():
        arm["api_seconds"] = 1.
    for wrong_runtime in (True, False):
        stale["runtime"] = dict(RUNTIME, native_sha256="d" * 64) if wrong_runtime else RUNTIME
        if not wrong_runtime:
            for arm in stale["profiles"].values():
                arm["pressure_namespace"] = "other"
        assert not _local_profile_groups(
            {"entries": [entry, stale]}, graph.digest(), (0, 1, 2), expanded, inventory, "535.14", 4.,
            runtime_for=lambda verify: RUNTIME, namespace="fixed-headroom")

    assert not _local_profile_groups({"entries": [entry]}, graph.digest(), (0, 1, 2),
                                     expanded, inventory, "535.14", 6., required_count=3)
    # Rank order is free even when cardinality is fixed.
    reordered = _local_profile_groups({"entries": [entry]}, graph.digest(), (0, 1),
                                      dict(topology, topology_devices=[2, 4]),
                                      inventory[:2], "535.14", 6., required_count=2)
    assert [row[1] for row in reordered] == [(1, 0)]

    # The catalog contains no run on the entire three-device host. Verify
    # real registry matching and the exact order reaching live admission.
    from multigpubfs import profile_selection as selection
    calls = []
    monkeypatch.setattr("multigpubfs.native_distribution.runtime_identity", lambda *a, **kw: RUNTIME)
    monkeypatch.setattr(selection, "_compatible_recipe", lambda *a, **kw: (None, {}))
    monkeypatch.setattr(selection, "_live_admission_environment", lambda *a, **kw: ({}, None))

    def admit(graph, native, planning, ranks, profile, **kwargs):
        calls.append([row["device"] for row in ranks])
        return {}, None

    monkeypatch.setattr(selection, "_live_admit", admit)

    def select(free):
        return select_registry_recipe(
            {"source": str(catalog)}, graph, "balanced", "native",
            {"MGBFS_PROFILE_PRESSURE_NAMESPACE": "fixed-headroom"}, {}, time.monotonic() + 5,
            hardware=lambda: (inventory, (0, 1, 2), expanded, "535.14"),
            inventory=lambda: inventory, packet_address=None,
            catalog=json.loads(catalog.read_bytes()), free_placement=free)

    assert select(False)[0] is None and not calls
    recipe, status = select(True)
    assert recipe.evidence["api_seconds"] == 5.
    assert calls == [[1, 0]] and status["selected_local_devices"] == [1, 0]
    assert status["placement_reference"] == "NO_ADMITTED_FULL_GROUP_PROFILE"
    assert status["original_group_api_seconds"] is None

    # A compatible-image seed may omit measured slots. Check the real
    # admission path, including rank order and the explicit count contract.
    seed = dict(expanded, topology_devices=[7])
    inspected = []

    def inventory_for(group):
        inspected.append(group)
        return [inventory[i] for i in group]

    def external_group(count):
        return select_registry_recipe(
            {"source": str(catalog)}, graph, "balanced", "native",
            {"MGBFS_PROFILE_PRESSURE_NAMESPACE": "fixed-headroom"}, {}, time.monotonic() + 5,
            hardware=lambda: ([inventory[2]], (2,), seed, "535.14"),
            inventory=lambda: [inventory[2]], packet_address=None,
            catalog=json.loads(catalog.read_bytes()), free_placement=True,
            visible_slots={2: 0, 4: 1, 7: 2}, required_count=count, group_inventory=inventory_for)

    assert external_group(1)[0] is None and not inspected
    calls.clear()
    recipe, status = external_group(None)
    assert inspected == [(1, 0)] and calls == [[1, 0]]
    assert recipe.evidence["api_seconds"] == 5. and status["selected_local_devices"] == [1, 0]
    inventory[0]["sm_count"] += 1
    assert not groups(6.)
    assert _ordered_profiles([entry], "maxmemory")[1] == "bfs_seconds"
    legacy = export_profiles(graph.to_dict(), INVENTORY, TOPOLOGY, baseline.output, capacity.output,
                             catalog, evidence)
    rows, clock = _ordered_profiles([legacy, entry], "balanced")
    assert clock == "bfs_seconds" and rows[0][1] == "balanced"
    baseline.report["bfs_seconds"] = 2.
    with pytest.raises(ValueError, match="API_TIMING_MISMATCH"):
        export_profiles(graph.to_dict(), INVENTORY, TOPOLOGY, baseline, capacity, catalog, evidence)


def test_repeated_profile_clock_uses_exchangeable_records_not_the_fastest_pair():
    from multigpubfs.profile_selection import _ordered_profiles

    def entry(name, seconds, batch=10):
        return dict(evidence_sha256=name, graph_digest="graph", hardware={"ranks": [1]}, runtime={},
                    profiles=dict(balanced=dict(api_seconds=seconds, bfs_seconds=.5,
                                                rank_geometry=[dict(admitted_batch=batch)]),
                                  max_capacity=dict(api_seconds=4., bfs_seconds=1.)))

    estimates = {}
    rows, clock = _ordered_profiles([entry("a", 1.), entry("b", 11.), entry("c", 1.),
                                     entry("d", 20., batch=12)], "balanced", predictions=estimates)
    assert clock == "api_seconds" and rows[0][1] == "max_capacity"
    paired = estimates["a", "balanced"]
    assert paired["observations"] == 2 and paired["expected_seconds"] == 6.
    assert paired["mean_sd_seconds"] == pytest.approx(5/3**.5)
    assert estimates["d", "balanced"]["mean_sd_seconds"] is None

    # A placement outside the seed must not buy a live check on the
    # strength of one lucky observation or a duplicate export.
    from multigpubfs.profile_selection import _other_local_groups
    history = [entry("a", 1.), entry("b", 11.), entry("c", 1.)]
    for record in history:
        record["local_slots"] = [7]
        for profile in record["profiles"].values():
            profile["pressure_namespace"] = "ambient"
    args = ({"entries": history}, "graph", {"topology_devices": [2]}, {7: 0}, None)
    assert not _other_local_groups(*args, 3., "ambient")
    assert _other_local_groups(*args, 5., "ambient")[0][:2] == (4., (0,))

    # A legacy export forces a common native clock. Re-exporting the
    # fastest observation without API time must not give it another vote.
    mixed = [entry("fast", 2.), entry("slow", 10.), entry("legacy", 2.)]
    mixed[1]["profiles"]["balanced"]["bfs_seconds"] = 3.
    for profile in mixed[-1]["profiles"].values():
        del profile["api_seconds"]
    estimates = {}
    rows, clock = _ordered_profiles(mixed, "balanced", predictions=estimates)
    assert clock == "bfs_seconds" and rows[0][1] == "max_capacity"
    prediction = estimates["legacy", "balanced"]
    assert prediction["observations"] == 2 and prediction["expected_seconds"] == 1.75
    assert prediction["model"] == "exchangeable_bfs_bootstrap"
