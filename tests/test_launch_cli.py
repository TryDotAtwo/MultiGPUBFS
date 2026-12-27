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

def test_tmpfs_trial_rechecks_headroom_and_proves_only_clean_preseed_refusals(tmp_path, monkeypatch):
    import time
    from types import SimpleNamespace
    import pytest
    from multigpubfs import host_memory, launch
    from multigpubfs.process_control import NativeGraphAdmissionError

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    graph = GraphDefinition.permutation([[1, 2, 0]], [0, 1, 2])
    scratch = tmp_path / "shm"
    scratch.mkdir()
    devices = [1, 0]
    identity = "a" * 64
    env = {
        "MGBFS_SEGMENT_HISTORY_DIRECTORY": str(scratch),
        "MGBFS_SEGMENT_HISTORY_RAM_BYTES": str(1 << 20),
        host_memory.HISTORY_TMPFS_ENV: str(16 << 20),
        host_memory.HISTORY_TMPFS_CGROUP_ENV: identity,
    }
    caps = {"segmented_exact_cold_history_v1": True, "segmented_exact_exchange_v1": True,
            "segmented_hash_series_v1": True, "segmented_strategies_v1": {"batch": True},
            launch.COLD_HISTORY_TMPFS_ABI: True, launch.COLD_HISTORY_TMPFS_CGROUP_ABI: True}
    plan = dict(graph_digest=graph.digest(), devices=devices, plan={"world": len(devices)})
    # Native cgroup startup checks 4 * world * (ram + file quota + 1 MiB).
    required = 4 * len(devices) * ((1 + 16 + 1) << 20)
    live = dict(ram_bytes=required - 1, tmpfs_bytes=len(devices) * (16 << 20),
                tmpfs_page_reserve_bytes=66 * 4096, tmpfs_grouped_cgroup_identity=identity,
                tmpfs_cgroup_identity=identity)
    monkeypatch.setattr(host_memory, "cold_history_inventory", lambda *a, **k: live)
    monkeypatch.setattr(host_memory, "admit", lambda *a, **k: {})
    monkeypatch.setattr(launch, "native_runtime", lambda *a, **k: ("mgbfs", {}))
    monkeypatch.setattr(launch, "_require_memory_backend", lambda *a: caps)
    monkeypatch.setattr(launch, "native_query", lambda *a, **k: SimpleNamespace(
        returncode=0, stdout=json.dumps(plan)))
    code = "EXACT_HISTORY_TMPFS_LIMIT"
    started = []

    def spawn(command, *, env, stdout, **kwargs):
        started.append(int(command[4]))
        rank, target = int(command[4]), Path(command[6])
        target.mkdir()
        scenario = target.parent.name
        votes = Path(command[5] + ".segmented-host")
        votes.mkdir(exist_ok=True)
        # HostAgreement broadcasts rank zero's error, even if rank one
        # has another failure. The original per-rank votes disambiguate.
        local = code if rank == 0 else ("TRANSPORT_FAILURE" if scenario == "mixed" else None)
        (votes / f"configuration-rank-{rank}.json").write_text(json.dumps(
            dict(schema=1, phase="configuration", world=2, rank=rank, error=local)))
        stage = "segmented-host-configuration"
        fault = dict(phase=stage, kind="host", call="host-agreement", code=-1,
                     message=f"SEGMENTED_HOST_FAILURE phase=configuration rank=0 error={code}",
                     rank=rank, device=devices[rank], layer=None, last_completed_layer=None)
        entered = {stage: 1}
        if scenario == "late" and rank:
            entered["bfs"] = 2
        phase = dict(schema=1, rank=rank, device=devices[rank], pid=10 + rank, entered=entered, phase=stage,
                     sequence="", native_error=fault, native_last_error=fault, layer=None,
                     last_completed_layer=None, native_secondary_error_count=0)
        Path(env["MGBFS_JOB_PHASE_PATH"]).write_text(json.dumps(phase))
        stdout.write("MGBFS_NATIVE_ERROR " + json.dumps(fault) + "\n")
        stdout.flush()
        return SimpleNamespace(pid=10 + rank, returncode=1, poll=lambda: 1)

    monkeypatch.setattr(launch.subprocess, "Popen", spawn)

    def run(name):
        return launch.run_graph(graph, tmp_path / name, devices=devices, shards=1, autotune=False,
                                _native_env=env, _profile_layers=1, _profile_isolated=True,
                                _profile_deadline=time.monotonic() + 30)

    with pytest.raises(NativeGraphAdmissionError) as early:
        run("stale")
    assert early.value.native_code == code and not started and not (tmp_path / "stale").exists()
    live["ram_bytes"] += 1
    with pytest.raises(NativeGraphAdmissionError) as raced:
        run("raced")
    assert started == [0, 1] and raced.value.native_code == code
    assert raced.value.drained_rank_output == tmp_path / "raced"
    for scenario in ("mixed", "late"):
        with pytest.raises(RuntimeError, match="NATIVE_DISTRIBUTED_RANK_FAILED") as fatal:
            run(scenario)
        assert not isinstance(fatal.value, NativeGraphAdmissionError)
    assert not list(scratch.iterdir())
