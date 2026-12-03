import json
from types import SimpleNamespace
import pytest
from multigpubfs import generic_session as m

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
