"""Exercise cluster dispatch and rank retirement without a native process."""

import json
from pathlib import Path
from time import time
from types import SimpleNamespace

import pytest

from multigpubfs import CsrDataset, GraphDefinition
from multigpubfs import _external_csr as external
from multigpubfs.cluster import Cluster
from multigpubfs.csr import _BACKEND


@pytest.mark.parametrize("conflict", [None, "WIRE", "ROUTE_POLICY", "REPLACED_PEER", "HOST_SHARD"])
def test_external_csr_reuses_workers_with_independent_sequences_and_releases_before_solve(tmp_path, monkeypatch, conflict):
    dataset = CsrDataset.from_csr([0, 1, 2], [1, 0], tmp_path / "csr", shards=2)
    artifacts = {"native": "cli", "cuda": "library"}
    hardware = dict(device=0, physical_free_bytes=1 << 30, total_bytes=2 << 30)
    env = {external._PACKET_ADDR: "127.0.0.1:9900"}
    caps = dict.fromkeys((*external._CSR_EXTERNAL_FEATURES, "segmented_explicit_csr_resident_v1"), True)
    monkeypatch.setattr(external, "native_runtime", lambda *a, **kw: ("native", dict(env)))
    monkeypatch.setattr(external, "_native_key_info", lambda *a: caps)
    monkeypatch.setattr("multigpubfs.distributed_launch._native_artifact_hashes", lambda *a: dict(artifacts))
    records, events = {}, []
    votes = []
    choose_batch = external._csr_batch

    def observe_batch(dataset, policy, inventory, *, resident_batch):
        votes.append(resident_batch())
        return choose_batch(dataset, policy, inventory, resident_batch=resident_batch)

    monkeypatch.setattr(external, "_csr_batch", observe_batch)

    def report(rank):
        root = records[f"job/{cluster.sequence}/command"]["root"]
        return dict(schema=1, rank=rank, device=rank, world=2, vertex_count=2, edge_count=2,
                    root=root, root_owner=root, source_extent=[rank, rank + 1], backend=_BACKEND,
                    csr_dataset_identity=dataset.identity, result_contract="layer_counts", plan={},
                    status="COMPLETE", reason="FRONTIER_EXHAUSTED", layer_sizes=[1, 1],
                    visited_count=2, completed_through_depth=1, layer_committed_seconds=[0, 0.1],
                    bfs_seconds=0.2, setup_seconds=0.1, csr_resident={
                        "mandatory_construction_peak_bytes": 1000 + rank,
                        "schema": 1, "device_payload_upload_bytes": 0 if rank and conflict == "HOST_SHARD" else 24,
                    })

    def get(key, **kwargs):
        if key.endswith("/preflight/1"):
            peer = dict(records[key[:-1] + "0"], inventory=dict(hardware, device=1))
            if conflict == "WIRE":
                peer["csr_wire_plan"] = dict(peer["csr_wire_plan"], headerless=True)
            if conflict == "ROUTE_POLICY":
                peer["csr_route_policy"] = "EXPLICIT_LOCAL_CLAIM"
            if conflict == "REPLACED_PEER":
                peer["parked_generation"] = None
            return peer
        if key.endswith("/receipt/1"):
            return {"report": report(1), "worker": dict(pid=220, sequence=21 + cluster.sequence, cache={})}
        if key.endswith("/done/1"):
            return True
        return records[key]

    store = SimpleNamespace(rank=0, put=lambda key, value, **kw: records.__setitem__(key, value), get=get,
                            check_error=lambda **kw: None, release_prefix=lambda key: None,
                            report_error=lambda error, world: events.append("failure"))
    cluster = Cluster(SimpleNamespace(rank=0, world=2), store, tmp_path)
    monkeypatch.setattr(cluster, "_local_device", lambda: 0)
    monkeypatch.setattr(cluster, "inventory", lambda *a, **kw: hardware)
    session = SimpleNamespace(_devices=None, _gpus=2, _tune="auto", _executable=None, _output=lambda path: path)

    def submit(command, args, options):
        events.append(command)
        return SimpleNamespace(wait=lambda timeout: 0)

    worker = SimpleNamespace(submit=submit, process=object(), close=lambda: events.append("close"))

    def launch(command, options, log):
        assert command[1] == "csr-rank" and options["MGBFS_SEGMENT_EXTERNAL_LINK"] == "1"
        cluster.worker = worker
        index = cluster.sequence
        sequence = 6 + 2 * index  # resident workers have also handled inventory jobs
        observed = index if stale else sequence
        manifest = json.loads(Path(command[2]).read_text())
        events.append((index, manifest["root"]))
        Path(command[5]).write_bytes(bytes(128))
        (Path(command[6]) / "report.json").write_text(json.dumps(report(0)))
        phase = dict(rank=0, device=0, sequence=str(observed), phase="retiring", entered={"retiring": time()})
        polls = iter((None, 0))
        return SimpleNamespace(worker=worker, pid=120, sequence=sequence, returncode=0, poll=polls.__next__,
                               phase=lambda: phase, response={"result": {"pid": 120}, "cache": {"comm_hits": index}})

    stale = False
    monkeypatch.setattr(cluster, "launch_rank", launch)
    if conflict in ("WIRE", "ROUTE_POLICY"):
        with pytest.raises(RuntimeError, match=f"CSR_CLUSTER_{conflict}_MISMATCH rank=1"):
            cluster.traverse_csr(session, dataset, 0, tmp_path / "bad", None, False)
        assert not any(key.endswith("/agreed") for key in records)
        assert cluster.worker is None
        return
    for root in (0, 1):
        result = cluster.traverse_csr(session, dataset, root, tmp_path / str(root), None, False)
        assert result.report["csr_wire_plan"] == dict(headerless=False, tx_slots=3, rx_slots=3)
        assert result.root == root and result.layer_sizes == (1, 1)
        assert result.report["csr_resident_workers"] is True
        assert result.report["rank_worker_pids"] == [120, 220]
        assert result.report["rank_worker_sequences"] == [6 + 2 * root, 21 + root]
        assert result.report["rank_worker_cache"][0]["comm_hits"] == root
        assert any(key.startswith(f"job/{root}/csr/") and key.endswith("/nccl-id") for key in records)
    assert events == [(0, 0), (1, 1)]
    assert votes == [None, (4096, (1000, 1001)) if conflict is None else None]

    monkeypatch.setattr(cluster, "_run_external_nearest", lambda *args: events.append("solve"))
    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    cluster._dispatch({"mode": "solve", "graph": graph.to_dict(), "native_nearest": True}, tmp_path / "path")
    assert events[-2:] == ["release-memory", "solve"]

    # A stale worker phase cannot be accepted merely because its sequence
    # happens to match the store key. A failed generation cannot be retried.
    stale = True
    stopped = []
    monkeypatch.setattr(external, "_stop_rank_jobs", lambda jobs: stopped.extend(jobs))
    with pytest.raises(RuntimeError, match="CSR_EXTERNAL_PHASE_IDENTITY"):
        cluster.traverse_csr(session, dataset, 0, tmp_path / "stale", None, False)
    assert stopped == [worker.process] and events[-2:] == ["failure", "close"]
    with pytest.raises(RuntimeError, match="CLUSTER_GENERATION_CLOSED"):
        cluster.traverse_csr(session, dataset, 0, tmp_path / "closed", None, False)
