"""Exact legacy profile reuse through the selector's normal disk cache."""

import subprocess
from unittest.mock import patch

from multigpubfs import GraphDefinition, autotune


def graph(n, repeated=False, edge=0):
    swap = list(range(n))
    swap[edge], swap[edge+1] = swap[edge+1], swap[edge]
    root = list(range(n))
    if repeated:
        root[-1] = root[-2]
    return GraphDefinition.permutation(
        [list(range(1, n)) + [0], [n-1] + list(range(n-1)), swap], root)


def test_changed_root_action_or_rank_geometry_requires_target_selection(tmp_path, monkeypatch):
    native = tmp_path / "native"
    native.write_bytes(b"fixture")
    monkeypatch.setenv("MGBFS_PROFILE_CACHE", str(tmp_path / "cache"))
    admission = dict(devices=[0, 1], plan=dict(capacity=50000, batch=64, state_bytes=1,
                                               history_layers=3, history_algorithm="HASH"),
                     owner_cuts=[0, 1 << 31, 1 << 32])
    report = dict(layer_sizes=[1, 20000, 20000, 20000, 1], layer_seconds=[.04, 1., 1., 1.],
                  status="INCOMPLETE", reason="PROFILE_LAYER_LIMIT")
    info = subprocess.CompletedProcess([], 0, "stable", "")
    with (patch.object(autotune, "_admit", return_value=admission),
          patch.object(autotune, "_system_info", return_value=info),
          patch.object(autotune, "_dependency_identity", return_value={"fixture": True}),
          patch("multigpubfs.launch.run_graph", return_value=report) as pilot):
        def select(target):
            pilot.reset_mock()
            return autotune.choose_profile(target, [0, 1], None, 60, str(native),
                                           {"MGBFS_GENERIC_HISTORY": "hash"}, allow_specialized=False)

        source = graph(9)
        assert select(source)["measured"] and pilot.called
        assert select(source)["cache_hit"] and not pilot.called
        for target in (graph(9, repeated=True), graph(10), graph(9, edge=1)):
            result = select(target)
            assert pilot.called and not result.get("cache_hit")
            assert result["identity"]["graph"] == target.digest()
        admission["owner_cuts"] = [0, 1 << 30, 1 << 32]
        assert select(source)["measured"] and pilot.called
