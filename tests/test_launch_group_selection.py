import json
from types import SimpleNamespace
import pytest
from multigpubfs import generic_session as m


def test_collective_profile_requires_two_timed_prefixes():
    from multigpubfs.distributed_launch import _external_profile_choice as choose

    base = dict(generator_backend="cuda", shards=1, batch_fraction=1, transport="direct",
                candidate_order="hash", history_algorithm="hash", owner_lanes=0,
                layer_sizes=[1, 40, 400, 4000, 40000], layer_seconds=[1, 2, 2, 2],
                status="INCOMPLETE")
    faster = dict(base, shards=2, layer_seconds=[1, 1, 1, 1])
    assert choose([], {}, 50000) is None
    assert choose([base], {}, 50000)["status"] == "INSUFFICIENT_PREFIX_CONSERVATIVE_PROFILE"
    assert choose([base, faster], {}, 50000)["shards"] == 2
    for generator in ("cuda", "gemm"):
        other = "gemm" if generator == "cuda" else "cuda"
        result = choose([dict(base,generator_backend=other),dict(faster,generator_backend=generator)], {}, 50000)
        assert result["reserve_generator_backend"] == result["generator_backend"] == generator
    short = dict(base, layer_sizes=[1, 40], layer_seconds=[1])
    assert choose([base, short], {}, 50000)["shards"] == 1
    with pytest.raises(RuntimeError, match="EXTERNAL_PROFILE_PREFIX_MISMATCH"):
        choose([base, short, dict(faster, layer_sizes=[1, 40, 401])], {}, 50000)

def test_group_selection_validates_once_and_binds_generation(monkeypatch):
 calls=[];pool=SimpleNamespace(generation=4,workers=[],select=lambda *a:calls.append(a))
 monkeypatch.setattr(m,'_active',pool)
 selected=m.launch_group_selection('/bin/native',[0,1],{})
 assert len(calls)==1 and selected[1]==4
 pool.generation=5
 with pytest.raises(RuntimeError,match='SELECTION_CHANGED'):m.launch(['/bin/native','graph-rank','g','p','0'],{},None,[0,1],_selection=selected)

def test_group_selection_rejects_dead_worker(monkeypatch):
 worker=SimpleNamespace(process=SimpleNamespace(poll=lambda:1))
 pool=SimpleNamespace(generation=4,workers=[worker],select=lambda *a:None)
 monkeypatch.setattr(m,'_active',pool);selected=m.launch_group_selection('/bin/native',[0],{})
 with pytest.raises(RuntimeError,match='FAILED_GROUP_NO_RESTART'):m.launch(['/bin/native','graph-rank','g','p','0'],{},None,[0],_selection=selected)


def test_worker_submit_can_retry_when_job_rename_fails(monkeypatch, tmp_path):
    process = SimpleNamespace(pid=41, poll=lambda: None)
    monkeypatch.setattr(m.subprocess, "Popen", lambda *args, **kwargs: process)
    worker = m.Worker("/bin/native", {}, 0, 0, tmp_path / "worker", "generic")
    manifest = worker.root / "job-00000000.json"

    def fail_rename(source, destination):
        assert source == manifest.with_suffix(".tmp")
        assert destination == manifest
        raise OSError("job publish failed")

    try:
        with monkeypatch.context() as failure:
            failure.setattr(m.os, "replace", fail_rename)
            with pytest.raises(OSError, match="job publish failed"):
                worker.submit("inventory", [], {})
        assert worker.job is None
        assert worker.sequence == 0
        assert not manifest.exists()

        job = worker.submit("inventory", [], {})
        assert worker.job is job
        assert job.sequence == 0
        assert worker.sequence == 1
        published = json.loads(manifest.read_text())
        assert published["sequence"] == job.sequence
        assert published["command"] == "inventory"
    finally:
        worker.log.close()


def test_csr_dispatch_uses_rank_argument_and_pins_generation(monkeypatch, tmp_path):
    import io

    calls = []
    directory = tmp_path / "worker"
    directory.mkdir()
    (directory / "worker.log").write_text("previous query\n")

    def submit(command, args, env):
        calls.append((command, args, env))
        return SimpleNamespace(pid=73, sequence=4, worker=worker)

    worker = SimpleNamespace(root=directory, process=SimpleNamespace(poll=lambda: None), submit=submit)
    pool = SimpleNamespace(generation=3, workers=[worker], select=lambda *args: None)
    monkeypatch.setattr(m, "_active", pool)
    selected = m.launch_group_selection("/bin/native", [5], {})
    command = ["/bin/native", "csr-rank", "manifest", "0", "shard", "bootstrap", "out"]
    log = io.StringIO()
    job = m.launch_csr(command, {}, log, [5], selection=selected)
    assert calls == [("csr-rank", command[2:], {})]
    assert job.log_offset == len("previous query\n") and job.receipt_log is log
    assert json.loads(log.getvalue())["resident_pid"] == 73
    pool.generation += 1
    with pytest.raises(RuntimeError, match="SELECTION_CHANGED"):
        m.launch_csr(command, {}, log, [5], selection=selected)
