"""The resident worker protocol at the inventory and process-exit boundary."""

import json
from types import SimpleNamespace

import pytest

from multigpubfs import generic_session as session, open_session
from multigpubfs.cluster import Cluster


def _worker(root, rank, device, *, sequence=0):
    root.mkdir()
    worker = object.__new__(session.Worker)
    worker.rank, worker.device, worker.sequence = rank, device, sequence
    worker.root, worker.job = root, None
    worker.log = (root / "worker.log").open("w")
    process = SimpleNamespace(pid=100 + rank, returncode=None, wait=lambda **kw: 0)
    process.poll = lambda: process.returncode
    worker.process = process
    return worker


def _session_probe(tmp_path, workers):
    with open_session(gpus=len(workers), output_root=tmp_path / "out", tune="auto") as api:
        # Replace only the native spawn. Submit, receipt I/O, job polling,
        # error propagation and destruction are the production implementation.
        api._pool.workers = workers
        api._pool.select = lambda *_: None
        return api._live_inventory("native", tuple(w.device for w in workers), {})


def _activation():
    # generic_pool::activate precedes native_fault::reset and all job phases.
    return dict(rank=None, device=None, phase="preparing", call="cudaSetDevice", code=35,
                source="/private/path/crates/mgbfs-runtime/src/generic_pool.rs",
                message="PRIVATE_MARKER", call_sequence=1)


@pytest.mark.parametrize("early", [True, False], ids=["before-submit", "after-submit"])
def test_pool_activation_fault_survives_worker_exit_without_response(tmp_path, early):
    # The first rank is still pending when the other fails.
    workers = [_worker(tmp_path / "a", 0, 3), _worker(tmp_path / "b", 1, 0)]
    worker = workers[1]
    worker.log.write("MGBFS_NATIVE_ERROR " + json.dumps(_activation()) + "\n")
    worker.log.flush()
    worker.process.poll = lambda: 1 if early or worker.job is not None else None
    with pytest.raises(RuntimeError, match="GENERIC_SESSION_INVENTORY_FAILED") as raised:
        _session_probe(tmp_path, workers)
    row, = raised.value.inventory_failures
    assert row == dict(rank=1, device=0, sequence=0, exit_code=1, source="worker_log",
                       phase="pool-activation", call="cudaSetDevice", code=35,
                       native_code="GENERIC_CUDA_35",
                       reason="EXIT_BEFORE_SUBMIT" if early else "EXIT_WITHOUT_RESPONSE")
    assert worker.sequence == (0 if early else 1)
    assert "PRIVATE_MARKER" not in str(raised.value) and "/private" not in str(raised.value)


def test_exit_barrier_picks_up_already_published_negative_response(tmp_path):
    worker = _worker(tmp_path / "rank", 0, 2)
    path = worker.root / "response-00000000.json"

    def poll():
        if worker.job is None:
            return None
        if not path.exists():
            # The worker publishes between the initial open and waitpid.
            path.write_text(json.dumps(dict(schema=1, sequence=0, ok=False,
                error="GENERIC_CUDA_700 call=cudaMemGetInfo rank=0 source=PRIVATE_MARKER")))
        return 1

    worker.process.poll = poll
    with pytest.raises(RuntimeError) as raised:
        _session_probe(tmp_path, [worker])
    row, = raised.value.inventory_failures
    assert row["source"] == "response" and row["reason"] == "NEGATIVE_RESPONSE"
    assert row["call"] == "cudaMemGetInfo" and row["code"] == 700
    assert worker.job.response["ok"] is False and worker.sequence == 1
    assert "PRIVATE_MARKER" not in str(raised.value)


def test_cluster_inventory_uses_current_phase_not_previous_log(tmp_path):
    worker = _worker(tmp_path / "rank", 7, 0, sequence=3)
    worker.log.write("MGBFS_NATIVE_ERROR " + json.dumps(_activation()) + "\n")
    worker.log.flush()
    phase = dict(schema=1, sequence="3", pid=worker.process.pid, rank=7, device=0, phase="failed",
                 native_error=dict(rank=7, device=0, code=2, phase="inventory-pool-accounting",
                                   call="cudaMemPoolGetAttribute", message="PRIVATE_MARKER"))
    (worker.root / "phase-00000003.json").write_text(json.dumps(phase))
    (worker.root / "response-00000003.json").write_text(json.dumps(
        dict(schema=1, sequence=3, ok=False, error="PRIVATE_MARKER")))
    try:
        group = SimpleNamespace(_worker=lambda *_: worker)
        with pytest.raises(RuntimeError, match="CLUSTER_RESIDENT_INVENTORY_FAILED") as raised:
            Cluster.inventory(group, "native", {}, 0)
        row, = raised.value.inventory_failures
        assert row["rank"] == 7 and row["sequence"] == 3 and row["source"] == "phase"
        assert row["code"] == 2 and row["phase"] == "inventory-pool-accounting"
        assert row["call"] == "cudaMemPoolGetAttribute" and "PRIVATE_MARKER" not in str(raised.value)
    finally:
        worker.close()


def test_signal_without_new_evidence_does_not_reuse_old_fault(tmp_path):
    worker = _worker(tmp_path / "rank", 0, 1, sequence=1)
    worker.log.write("MGBFS_NATIVE_ERROR " + json.dumps(_activation()) + "\n")
    worker.log.flush()
    worker.process.poll = lambda: -9 if worker.job is not None else None
    with pytest.raises(RuntimeError) as raised:
        _session_probe(tmp_path, [worker])
    row, = raised.value.inventory_failures
    assert row["signal"] == 9 and row["source"] == "process" and "code" not in row


@pytest.mark.parametrize("result_device", [1, 0, True])
def test_receipt_binds_requested_device(tmp_path, result_device):
    worker = _worker(tmp_path / "rank", 0, 1)
    result = {"device": result_device, "free_bytes": 0}
    (worker.root / "response-00000000.json").write_text(json.dumps(
        dict(schema=1, sequence=0, ok=True, result=result)))
    if type(result_device) is int and result_device == 1:
        assert _session_probe(tmp_path, [worker]) == [result]
    else:
        with pytest.raises(RuntimeError, match="INVENTORY_DEVICE_MISMATCH"):
            _session_probe(tmp_path, [worker])
