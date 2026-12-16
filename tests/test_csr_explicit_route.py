"""Explicit CSR route requests must survive admission or fail before launch."""

import pytest

from multigpubfs import CsrDataset, api, open_session
from multigpubfs.csr import _csr_route_policy


@pytest.mark.parametrize("tune", ["off", "auto"])
def test_single_gpu_device_sender_filter_fails_before_launch(monkeypatch, tmp_path, tune):
    graph = CsrDataset.from_csr([0, 1, 1], [1], tmp_path / "graph", shards=1)
    env = {"MGBFS_SEGMENT_CSR_SENDER_FILTER": "device"}
    monkeypatch.setattr(api.BfsSession, "_native_runtime", lambda self: ("mgbfs", env))
    monkeypatch.setattr(api, "_native_key_info", lambda *_: {"segmented_explicit_csr_local_v1": True})
    monkeypatch.setattr(api, "launch_csr_workers", lambda **_: pytest.fail("unexpected launch"))
    with open_session(devices=(0,), output_root=tmp_path, tune=tune) as session:
        with pytest.raises(ValueError, match="CSR_DEVICE_SENDER_FILTER_REQUIRES_MULTIPLE_RANKS"):
            session.traverse_csr(graph, root=0, output=tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_csr_forced_packet_geometry_and_local_defaults():
    batch = "MGBFS_SEGMENT_CSR_PACKET_BATCH"
    partition = "MGBFS_SEGMENT_CSR_PARTITION"
    with pytest.raises(ValueError, match="CSR_PACKET_BATCH_REQUIRES_MULTIPLE_RANKS"):
        _csr_route_policy({batch: "1"}, 1, "off", {})
    with pytest.raises(ValueError, match="CSR_PACKET_BATCH_OPTION"):
        _csr_route_policy({batch: "typo"}, 2, "off", {})
    for world in (1, 3):
        with pytest.raises(ValueError, match="CSR_BINARY_PARTITION_REQUIRES_TWO_RANKS"):
            _csr_route_policy({partition: "binary"}, world, "auto", {})
    assert _csr_route_policy({partition: "binary"}, 2, "off", {}) == "TUNING_DISABLED"
    local = {"MGBFS_SEGMENT_CSR_SENDER_FILTER": "1", batch: "auto"}
    assert _csr_route_policy(local, 1, "auto", {}) == "UNMEASURED_GEOMETRY"
