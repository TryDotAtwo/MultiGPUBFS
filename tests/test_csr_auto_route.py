"""Only schedule optional endpoint splitting with the soft-fallback ABI."""

import json

import pytest

import multigpubfs.api as api
from multigpubfs import CsrDataset, open_session
from multigpubfs._external_csr import external_csr_command
from multigpubfs.csr import CsrTraversalResult, _csr_route_environment, _csr_route_policy


ROUTE = "MGBFS_SEGMENT_CSR_LOCAL_CLAIM"
STRICT = "segmented_compact_csr_remote_only_v1"
AUTO = "segmented_compact_csr_remote_only_auto_v1"
CAPS = {STRICT: True, AUTO: True, "segmented_explicit_csr_v1": True}


@pytest.mark.parametrize("world,tune,env,caps,reason", [
    (2, "auto", {}, {STRICT: True}, "REMOTE_ONLY_AUTO_ABI_UNAVAILABLE"),
    (2, "auto", {}, {AUTO: True}, "REMOTE_ONLY_AUTO_ABI_UNAVAILABLE"),
    (2, "off", {}, CAPS, "TUNING_DISABLED"),
    (3, "auto", {}, CAPS, "UNMEASURED_GEOMETRY"),
    (2, "auto", {ROUTE: "0"}, CAPS, "EXPLICIT_LOCAL_CLAIM"),
    (2, "auto", {ROUTE: "mixed_compact"}, CAPS, "EXPLICIT_LOCAL_CLAIM"),
    (2, "auto", {"MGBFS_SEGMENT_CSR_ADJACENCY": "host"}, CAPS, "INCOMPATIBLE_ROUTE_OPTIONS"),
])
def test_optional_route_never_overrides_existing_settings(world, tune, env, caps, reason):
    assert _csr_route_policy(env, world, tune, caps) == reason
    assert _csr_route_environment(env, reason) is env


@pytest.mark.parametrize("windows,exercised", [(7, True), (0, False), (None, False)])
def test_public_csr_reports_device_execution_separately_from_per_rank_fallback(
    tmp_path, monkeypatch, windows, exercised
):
    dataset = CsrDataset.from_csr([0, 1, 2, 2], [1, 2], tmp_path / "csr", shards=2)
    env = {}
    monkeypatch.setattr(api.BfsSession, "_native_runtime", lambda self: ("mgbfs", env))
    monkeypatch.setattr(api, "_native_key_info", lambda *args: CAPS)
    command = external_csr_command(dataset, 0, 120, 2, None, tune="auto")
    assert _csr_route_policy(env, 2, command["tune"], CAPS) == "AUTO_REMOTE_ONLY"

    def launch(**kwargs):
        assert kwargs["executable_env"] == {ROUTE: "auto"}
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
        return CsrTraversalResult(output, {"rank_reports": reports})

    monkeypatch.setattr(api, "launch_csr_workers", launch)
    monkeypatch.setattr(api, "collect_csr_result", collect)
    with open_session(devices=(0, 1)) as session:
        result = session.traverse_csr(dataset, root=0, output=tmp_path / "out")
    saved = json.loads((result.output / "report.json").read_text())["csr_endpoint_selection"]
    assert env == {}
    assert saved["policy"] == "AUTO_REMOTE_ONLY"
    device, host = saved["ranks"]
    assert device["auto_remote_only_selected"] is True
    assert device["auto_remote_only_exercised"] is exercised
    assert host["reason"] == "vram_budget"
    assert host["auto_remote_only_selected"] is host["auto_remote_only_exercised"] is False
    assert saved["speed_status"] == "UNVERIFIED"
