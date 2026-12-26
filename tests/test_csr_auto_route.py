"""Only schedule optional endpoint splitting with the soft-fallback ABI."""

import json

import pytest

import multigpubfs.api as api
from multigpubfs import CsrDataset, open_session
from multigpubfs._external_csr import external_csr_command
from multigpubfs.csr import CsrTraversalResult, _csr_route_environment, _csr_route_policy


ROUTE = "MGBFS_SEGMENT_CSR_LOCAL_CLAIM"
PACKET = "MGBFS_SEGMENT_CSR_PACKET_BATCH"
STRICT = "segmented_compact_csr_remote_only_v1"
AUTO = "segmented_compact_csr_remote_only_auto_v1"
CAPS = {STRICT: True, AUTO: True, "segmented_explicit_csr_v1": True}


def test_csr_bulk_matches_scalar_and_rejects_cross_chunk_errors(tmp_path, monkeypatch):
    from array import array
    import multigpubfs.csr as csr
    pytest.importorskip("numpy")
    monkeypatch.setattr(csr, "_CHUNK_BYTES", 1024)
    offsets = array("q", range(8193))
    ids = array("i", reversed(range(8192)))
    reference = CsrDataset.from_csr(list(offsets), list(ids), tmp_path/"plain", shards=2)
    result = CsrDataset.from_csr(offsets, memoryview(ids), tmp_path/"fast", shards=2)
    assert reference.identity == result.identity
    offsets[4224] = 4222
    with pytest.raises(ValueError, match="CSR_INPUT_OFFSET index=4224"):
        CsrDataset.from_csr(offsets, ids, tmp_path/"bad", shards=2)
    offsets[4224] = 4224
    ids[4224] = -1
    with pytest.raises(ValueError, match="CSR_INPUT_DESTINATION index=4224"):
        CsrDataset.from_csr(offsets, ids, tmp_path/"bad", shards=2)


@pytest.mark.parametrize("world,tune,env,caps,reason", [
    (2, "auto", {}, {STRICT: True}, "REMOTE_ONLY_AUTO_ABI_UNAVAILABLE"),
    (2, "auto", {}, {AUTO: True}, "REMOTE_ONLY_AUTO_ABI_UNAVAILABLE"),
    (2, "off", {}, CAPS, "TUNING_DISABLED"),
    (3, "auto", {}, CAPS, "UNMEASURED_GEOMETRY"),
    (2, "auto", {ROUTE: "0"}, CAPS, "EXPLICIT_LOCAL_CLAIM"),
    (2, "auto", {ROUTE: "mixed_compact"}, CAPS, "EXPLICIT_LOCAL_CLAIM"),
    (2, "auto", {PACKET: "1"}, CAPS, "INCOMPATIBLE_ROUTE_OPTIONS"),
    (2, "auto", {PACKET: "auto"}, CAPS, "INCOMPATIBLE_ROUTE_OPTIONS"),
    (2, "auto", {"MGBFS_SEGMENT_CSR_ADJACENCY": "host"}, CAPS, "INCOMPATIBLE_ROUTE_OPTIONS"),
])
def test_optional_route_never_overrides_existing_settings(world, tune, env, caps, reason):
    assert _csr_route_policy(env, world, tune, caps) == reason
    assert _csr_route_environment(env, reason) is env


def test_packet_batch_for_multiple_remote_destinations_keeps_stock_route():
    env = {"MGBFS_SEGMENT_CSR_SENDER_FILTER": "device"}
    policy = _csr_route_policy(env, 3, "auto", CAPS)
    assert policy == "AUTO_PACKET_BATCH"
    assert _csr_route_environment(env, policy) == {**env, PACKET: "auto"}


@pytest.mark.parametrize("env", [
    {PACKET: "0"},
    {"MGBFS_SEGMENT_PACKET_ROUTE_LOOKAHEAD": "1"},
    {"MGBFS_SEGMENT_CSR_GATHER": "scalar"},
])
def test_remote_only_keeps_explicit_transport_and_gather_settings(env):
    policy = _csr_route_policy(env, 2, "auto", CAPS)
    assert policy == "AUTO_REMOTE_ONLY"
    assert policy != _csr_route_policy({}, 2, "auto", CAPS)
    assert _csr_route_environment(env, policy) == {**env, ROUTE: "auto"}


@pytest.mark.parametrize("windows,exercised,batching", [
    (32, True, "ACTIVE"), (7, True, "DORMANT"), (0, False, "DORMANT"),
    (None, False, "WORKER_POLICY_UNAVAILABLE"),
])
def test_public_csr_reports_device_execution_separately_from_per_rank_fallback(
    tmp_path, monkeypatch, windows, exercised, batching
):
    dataset = CsrDataset.from_csr([0, 1, 2, 2], [1, 2], tmp_path / "csr", shards=2)
    env = {}
    monkeypatch.setattr(api.BfsSession, "_native_runtime", lambda self: ("mgbfs", env))
    monkeypatch.setattr(api, "_native_key_info", lambda *args: CAPS)
    command = external_csr_command(dataset, 0, 120, 2, None, tune="auto")
    policy = _csr_route_policy(env, 2, command["tune"], CAPS)
    assert _csr_route_environment(env, policy) == {ROUTE: "auto", PACKET: "auto"}

    def launch(**kwargs):
        assert kwargs["executable_env"] == {ROUTE: "auto", PACKET: "auto"}
        return {}

    def collect(dataset, root, output, *args, **kwargs):
        device = {
            "placement": "device", "csr_local_claim": True, "csr_auto_remote_only": True,
            "device_fill": "fused_remote_only", "device_fill_symbol": "mgbfs_" + STRICT,
            "csr_mixed_route_windows": windows, "csr_local_claim_reason": "device_certified",
        }
        host = {
            "placement": "host_file", "csr_local_claim": False, "csr_auto_remote_only": True,
            "device_fill": "staged", "csr_local_claim_reason": "vram_budget",
        }
        reports = [{"segment_memory": {"packet_transport": {"csr_adjacency": row}}}
                   for row in (device, host)]
        if windows is not None:
            reports[0]["segment_memory"]["packet_transport"]["csr_packet_batch"] = dict(
                mode="auto", auto_eligible=True, committed_batched_layers=int(batching == "ACTIVE"),
                committed_remote_spans=windows, committed_packets=20 if batching == "ACTIVE" else windows,
                committed_shadow_packets=8 if batching == "ACTIVE" else windows, expired_flushes=0,
            )
        reports[1]["segment_memory"]["packet_transport"]["csr_packet_batch"] = dict(
            mode="auto", auto_eligible=False, committed_batched_layers=0,
        )
        return CsrTraversalResult(output, {"rank_reports": reports})

    monkeypatch.setattr(api, "launch_csr_workers", launch)
    monkeypatch.setattr(api, "collect_csr_result", collect)
    with open_session(devices=(0, 1)) as session:
        result = session.traverse_csr(dataset, root=0, output=tmp_path / "out")
    report = json.loads((result.output / "report.json").read_text())
    saved = report["csr_endpoint_selection"]
    assert env == {}
    assert saved["policy"] == "AUTO_REMOTE_ONLY"
    device, host = saved["ranks"]
    assert device["auto_remote_only_selected"] is True
    assert device["auto_remote_only_exercised"] is exercised
    assert host["reason"] == "vram_budget"
    assert host["auto_remote_only_selected"] is host["auto_remote_only_exercised"] is False
    assert saved["speed_status"] == "UNVERIFIED"
    device_packets, host_packets = report["csr_packet_batching_selection"]["ranks"]
    assert device_packets["status"] == batching and host_packets["status"] == "INELIGIBLE"
    assert device_packets["committed_remote_spans"] == windows
    if batching == "ACTIVE":
        assert device_packets["committed_packets"] == 20
        assert device_packets["committed_shadow_packets"] == 8


def test_session_snapshot_is_explicit_and_charges_all_shards(tmp_path):
    dataset = CsrDataset.from_csr([0, 1, 2], [1, 0], tmp_path / "csr", shards=2)
    total = sum(shard.path.stat().st_size for shard in dataset.shards)
    with pytest.raises(ValueError, match="CSR_SNAPSHOT_BUDGET"):
        dataset.session_snapshot(max_bytes=total - 1)
    frozen = dataset.session_snapshot(max_bytes=total)
    args = (0, (0, 1), 4096, 60, "a" * 32, False)
    assert frozen.identity == dataset.identity
    assert frozen.native_manifest(*args)["snapshot_max_bytes"] == total
    assert "snapshot_max_bytes" not in dataset.native_manifest(*args)


@pytest.mark.parametrize("mode,reason", [
    ("external", "CSR_SNAPSHOT_REQUIRES_LOCAL_SESSION"),
    ("disabled", "CSR_SNAPSHOT_REQUIRES_RESIDENT"),
    ("legacy", "CSR_SNAPSHOT_NATIVE_ABI_UNAVAILABLE"),
])
def test_snapshot_rejects_incompatible_launch_before_output(tmp_path, monkeypatch, mode, reason):
    import multigpubfs.cluster as cluster

    dataset = CsrDataset.from_csr([0, 1], [0], tmp_path / "csr", shards=1)
    frozen = dataset.session_snapshot(max_bytes=1024)
    env = {"MGBFS_CSR_RESIDENT": "0"} if mode == "disabled" else {}
    caps = {"segmented_explicit_csr_local_v1": True, "segmented_explicit_csr_resident_v1": True}
    monkeypatch.setattr(api.BfsSession, "_native_runtime", lambda self: ("mgbfs", env))
    monkeypatch.setattr(api, "_native_key_info", lambda *args: caps)
    output = tmp_path / "result"
    with open_session(devices=(0,), tune="off") as session:
        if mode == "external":
            monkeypatch.setattr(cluster, "current_cluster", lambda: object())
        with pytest.raises(RuntimeError, match=reason):
            session.traverse_csr(frozen, root=0, output=output)
    assert not output.exists()


def test_auto_window_needs_enough_memory_and_edges_on_both_ranks(tmp_path):
    from multigpubfs.csr import CsrShard, _csr_batch

    def dataset(edges):
        return CsrDataset(4, (CsrShard(tmp_path / "left", 0, 2, 2**23, "a" * 64),
                              CsrShard(tmp_path / "right", 2, 4, edges, "b" * 64)))

    fast = {"physical_free_bytes": 4 << 30, "additional_reserve_bytes": 2 << 30}
    limited = {"physical_free_bytes": 256 << 20, "free_bytes": 4 << 30, "additional_reserve_bytes": 256 << 20}
    large = dataset(3_000_000)
    combined = _csr_route_policy({}, 2, "auto", CAPS)
    assert _csr_batch(large, combined, lambda: [fast, fast]) == 65_536
    assert _csr_batch(dataset(4096), combined, lambda: pytest.fail("already fits")) == 4096
    assert _csr_batch(dataset(4097), combined, lambda: [fast, fast]) == 8192
    parked = {"physical_free_bytes": (1 << 30) + 24 + (16 << 20)}
    assert _csr_batch(large, combined, lambda: [parked, parked]) == 4096
    parked["additional_reserve_bytes"] = 1 << 30
    assert _csr_batch(large, combined, lambda: [parked, parked],
                      resident_batch=lambda: (32_768, (16 << 20, 16 << 20))) == 32_768
    # The measured construction already contains all mandatory scratch.
    measured = dict(physical_free_bytes=9000, additional_reserve_bytes=1000)
    for peak, expected in ((8000, 8192), (8001, 4096), (None, 4096)):
        assert _csr_batch(large, combined, lambda: [measured, measured],
                          resident_batch=lambda: (8192, (7000, peak))) == expected
    assert _csr_batch(large, combined, lambda: [fast, limited],
                      resident_batch=lambda: (32_768, (16 << 20, 16 << 20))) == 4096
    # Both shards have two vertices. Charge their full rounded planes and
    # a separate live reserve before budgeting the two-rank compact queue.
    def constrained(shard, scratch):
        return dict(physical_free_bytes=shard._byte_length + 24 + 777 + scratch,
                    additional_reserve_bytes=777)

    # Base compact plan: 240 bytes per window row plus 178 fixed bytes.
    left = constrained(large.shards[0], 240 * 8192 + 178)
    right = constrained(large.shards[1], 240 * 8192 + 177)
    assert _csr_batch(large, combined, lambda: [left, fast]) == 16_384
    assert _csr_batch(large, combined, lambda: [left, right]) == 8192
    assert _csr_batch(large, combined, lambda: [fast, constrained(large.shards[1], 240 * 4096 + 177)]) == 4096
    assert _csr_batch(large, combined, lambda: [fast, dict(right, additional_reserve_bytes=-1)]) == 4096
    assert _csr_batch(large, "AUTO_REMOTE_ONLY", lambda: [fast, fast]) == 65_536
    assert _csr_batch(large, "AUTO_REMOTE_ONLY", lambda: [fast, limited]) == 4096
    assert _csr_batch(large, "EXPLICIT_LOCAL_CLAIM", None) == 4096
    assert _csr_batch(dataset(1), "AUTO_REMOTE_ONLY", lambda: pytest.fail("unexpected probe")) == 4096
