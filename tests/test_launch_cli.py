import unittest,tempfile,json
from pathlib import Path
from unittest.mock import patch
from multigpubfs import GraphDefinition
from multigpubfs.cli import main
class CliContract(unittest.TestCase):
 def test_nearest_auto_direction_reaches_public_session(self):
  with patch('multigpubfs.api.open_session') as opened:
   solve=opened.return_value.__enter__.return_value.solve
   solve.return_value.report={'status':'COMPLETE'}
   self.assertEqual(main(['run','graph.json','out','--targets','[[1,0]]','--direction','auto']),0)
   self.assertEqual(solve.call_args.kwargs['direction'],'auto')
 def test_json_and_explicit_devices_preserve_contract(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'g.json';g=GraphDefinition.permutation([[1,0]],[-9,1<<40]);p.write_text(g.to_json())
   with patch('multigpubfs.cli.run_graph',return_value={'status':'COMPLETE'}) as run:
    self.assertEqual(main([str(p),str(Path(d)/'out'),'--devices','1,0','--seconds','12','--backend','generic','--no-autotune']),0)
    self.assertEqual(run.call_args.args[0].digest(),g.digest());self.assertEqual(run.call_args.kwargs['devices'],[1,0]);self.assertFalse(run.call_args.kwargs['autotune'])
 def test_memory_backend_passed_to_native_launch(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'g.json';p.write_text(GraphDefinition.permutation([[1,0]],[0,1]).to_json())
   for backend in ('legacy','segmented24','permutation_bitmap'):
    with patch('multigpubfs.cli.run_graph',return_value={'status':'COMPLETE'}) as run:
     self.assertEqual(main([str(p),str(Path(d)/backend),'--memory-backend',backend]),0)
     self.assertEqual(run.call_args.kwargs['memory_backend'],backend)
 def test_segmented_cli_forwards_custom_rows(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'g.json';p.write_text(GraphDefinition.permutation([[1,0]],[0,1]).to_json())
   with patch('multigpubfs.cli.run_graph',return_value={'status':'COMPLETE'}) as run:
    self.assertEqual(main([str(p),str(Path(d)/'out'),'--memory-backend','segmented','--segment-rows','65536']),0)
    self.assertEqual(run.call_args.kwargs['segment_rows'],65536)
    self.assertEqual(run.call_args.kwargs['memory_backend'],'segmented')
 def test_bad_definition_does_not_start_gpu(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'bad.json';p.write_text('{}')
   with patch('multigpubfs.cli.run_graph') as run:self.assertEqual(main([str(p),str(Path(d)/'out')]),1);run.assert_not_called()


def test_window_lineage_preflight_keeps_failed_cli_output_available(tmp_path, monkeypatch):
    import pytest
    from multigpubfs import launch
    from multigpubfs.api import BfsSession

    pytest.importorskip("pyarrow")
    graph = tmp_path / "graph.json"
    graph.write_text(GraphDefinition.permutation([[1, 0]], [0, 1]).to_json(), encoding="utf-8")
    output = tmp_path / "result"
    lineage = tmp_path / "lineage"
    lineage.touch()
    visited = []

    def fake_launch(graph, root, *, _path_window, **options):
        assert _path_window is None
        visited.append(root.parent.parent)
        return dict(status="UNREACHABLE", stop_reason=None, d_min=None,
                    target_index=None, generator_ids=[])

    monkeypatch.setattr(BfsSession, "_native_nearest", lambda *args, **kwargs: ("native", {}, (0, 1), True))
    monkeypatch.setattr(launch, "run_graph", fake_launch)

    def run(out, scratch):
        return main(["run", str(graph), str(out), "--gpus", "2", "--targets", "[[1,0]]",
                     "--goal-mode", "window", "--tune", "off", "--lineage-dir", str(scratch)])

    assert run(output, lineage) == 1
    assert not output.exists()
    assert visited == []

    lineage.unlink()
    assert run(output, lineage) == 0
    assert (output / "report.json").is_file()

    nested_output = tmp_path / "nested_result"
    nested_lineage = nested_output / "csr"
    assert run(nested_output, nested_lineage) == 0
    assert visited == [lineage.resolve(), nested_lineage.resolve()]
    assert (nested_output / "report.json").is_file()


def test_guarded_tmpfs_and_disk_archive_preflight(tmp_path, monkeypatch):
    import pytest
    from multigpubfs import host_memory, launch, nccl_preflight

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    env = {
        "MGBFS_SEGMENT_HISTORY_DIRECTORY": "/dev/shm",
        "MGBFS_SEGMENT_HISTORY_RAM_BYTES": "1048576",
        host_memory.HISTORY_TMPFS_ENV: "16777216",
        host_memory.HISTORY_TMPFS_CGROUP_ENV: "a" * 64,
        host_memory.STATE_ARCHIVE_DISK_ENV: "8388608",
    }
    capabilities = {
        key: True for key in (
            "segmented_exact_cold_history_v1", "segmented_exact_exchange_v1", "segmented_hash_series_v1",
            "graph_save_all_states_v1", "graph_state_archive_rank_budget_v1",
            launch.COLD_HISTORY_TMPFS_ABI, launch.COLD_HISTORY_TMPFS_CGROUP_ABI,
            launch.COLD_HISTORY_TMPFS_ARCHIVE_ABI,
        )
    }
    capabilities["segmented_strategies_v1"] = {"batch": True}
    graph = GraphDefinition.permutation([[1, 2, 0]], [0, 1, 2])
    output = tmp_path / "out"
    available = [16 << 20]

    class ReachedPreflight(Exception):
        pass

    def inventory(root):
        assert root == tmp_path
        return {"disk_bytes": available[0]} if available[0] is not None else None

    def prepare(native, devices, worker_env, path, definition):
        assert devices == (0, 1) and path == output and definition == graph
        assert host_memory.HISTORY_TMPFS_ENV not in worker_env
        raise ReachedPreflight

    monkeypatch.setattr(launch, "native_runtime", lambda *a, **k: ("mgbfs", env.copy()))
    monkeypatch.setattr(launch, "_require_memory_backend", lambda *a: capabilities)
    monkeypatch.setattr(host_memory, "admit", lambda *a, **k: {})
    monkeypatch.setattr(launch, "cold_history_inventory", inventory)
    monkeypatch.setattr(nccl_preflight, "prepare", prepare)

    def run(settings=env):
        return launch.run_graph(graph, output, devices=(0, 1), shards=1, autotune=False,
                                save_all_states=True, _native_env=settings, _batch=1)

    with pytest.raises(ReachedPreflight):
        run()
    available[0] -= 1
    with pytest.raises(ValueError, match="ARCHIVE_DISK_CAPACITY"):
        run()
    available[0] = None
    with pytest.raises(ValueError, match="ARCHIVE_REQUIRES_LOCAL_DISK"):
        run()
    with pytest.raises(ValueError, match="TMPFS_REQUIRES_LAYER_COUNTS"):
        run({k: v for k, v in env.items() if k != host_memory.HISTORY_TMPFS_CGROUP_ENV})
    with pytest.raises(ValueError, match="ARCHIVE_REQUIRES_DISK_BUDGET"):
        run(dict(env, **{host_memory.STATE_ARCHIVE_DISK_ENV: "0"}))
    with pytest.raises(ValueError, match="below the finalization reserve"):
        run(dict(env, **{host_memory.STATE_ARCHIVE_DISK_ENV: "1"}))
    capabilities.pop(launch.COLD_HISTORY_TMPFS_ARCHIVE_ABI)
    with pytest.raises(RuntimeError, match="ARCHIVE_NATIVE_UNAVAILABLE"):
        run()


if __name__=='__main__':unittest.main()
