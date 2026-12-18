"""Collective lifetime of persistent workers across external selector trials."""

from concurrent.futures import ThreadPoolExecutor
import socket
from threading import Event
import time

import pytest

from multigpubfs import distributed_launch, external_pilots
from multigpubfs.network_control import ControlStore
from multigpubfs.process_control import ProfileBudgetExpired


def test_collective_planner_preserves_remote_inventory_and_retires_on_timeout(tmp_path):
    import json
    import subprocess
    from pathlib import Path
    from types import SimpleNamespace

    rows = [dict(device=0, free_bytes=n, nccl_warmed=True, additional_reserve_bytes=4096)
            for n in (4000000, 2000000)]
    calls = []

    def submit(command, args, env):
        assert command == "graph-plan"
        assert json.loads(Path(args[1]).read_text()) == rows
        assert args[2:] == ["3", "auto", "512"]
        assert env["MGBFS_GENERIC_VRAM_RESERVE_BYTES"] == "4096"
        calls.append(command)

        def wait(seconds):
            if len(calls) > 1:
                raise subprocess.TimeoutExpired("generic resident job", seconds)
            return 0

        return SimpleNamespace(wait=wait, response={"result": {"batch": 512}})

    process = SimpleNamespace(poll=lambda: None, kill=lambda: calls.append("kill"), wait=lambda **kw: 0)
    cluster = SimpleNamespace(worker=SimpleNamespace(submit=submit, process=process),
                              _close_worker=lambda: calls.append("closed"))
    trials = external_pilots.ResidentTrials(cluster, "native", rows, rows)
    assert trials.planner is None
    assert trials.commit([dict(_resident_inventory=row) for row in rows])

    def query():
        return distributed_launch._execution_graph_plan(
            "native", {}, tmp_path / "graph.json", tmp_path, trials.live, 3, 512,
            raise_refusal=True, collective_query=trials.graph_plan)

    assert query() == {"batch": 512}
    with pytest.raises(RuntimeError, match="EXTERNAL_RESIDENT_PLAN_TIMEOUT_NO_RESTART"):
        query()
    assert trials.planner is None and calls == ["graph-plan", "graph-plan", "kill", "closed"]


def test_peer_timeout_retires_both_resident_workers_before_next_launch():
    retired = "resident/trial-1/retired/"
    waiting_for_peer = Event()
    retirements = [0, 0]

    class Coordinator(ControlStore):
        def try_get(self, key, **options):
            value = super().try_get(key, **options)
            if key == retired and value is None:
                waiting_for_peer.set()
            return value

    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
    stores = [Coordinator("127.0.0.1", port, 0, "resident", 5),
              ControlStore("127.0.0.1", port, 1, "resident", 5)]
    deadline = time.monotonic() + 8

    def run(rank):
        store = stores[rank]

        class Resident:
            def commit(self, reports):
                assert rank == 0 and [r["rank"] for r in reports] == [0, 1]
                return all(external_pilots._UNAVAILABLE not in r for r in reports)

            def retire(self, cutoff):
                if rank == 1:
                    # Ensure the coordinator observes a missing ACK, even on
                    # fast hosts. No delay or assumption about thread order.
                    assert waiting_for_peer.wait(timeout=4)
                    assert store.get(retired + "0", deadline=cutoff) is True
                    assert store.try_get("resident/trial-2/launch", deadline=cutoff) is None
                retirements[rank] += 1

        def launch(label, config, cutoff):
            if config == "after":
                assert store.try_get(retired, ranks=2, deadline=cutoff) == [True, True]
                assert retirements == [1, 1]
            else:
                assert retirements == [0, 0]
            if rank == 1 and config == "timeout":
                return {"rank": rank, external_pilots._UNAVAILABLE: "NATIVE_DEADLINE"}
            report = {"rank": rank, "status": "COMPLETE"}
            sample = dict(samples=4 if rank == 0 else 1, baseline_bytes_by_rank=[120],
                          peak_bytes_by_rank=[120 + 10 * rank], scope="device NVML", pci_bus_ids_by_rank=[str(rank)])
            distributed_launch._record_trial_memory(report, sample)
            return report

        def choose(end, probe):
            assert rank == 0
            _, reports = probe(("warm", 2), end)
            assert not distributed_launch._physical_peak_fields([r["_execution_memory"] for r in reports])
            with pytest.raises(ProfileBudgetExpired) as failure:
                probe(("timeout", 2), end)
            assert failure.value.trial_evidence["reason"] == "NATIVE_DEADLINE"
            assert retirements == [1, 1]
            probe(("after", 2), end)
            return {"evidence": {}}

        return external_pilots.run_execution_trials(
            store, rank, 2, deadline, lambda arm, end: ({}, arm[0]), launch, choose,
            prefix="resident", max_trials=3, rank_context=True, resident=Resident(),
        )

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            peer = pool.submit(run, 1)
            result = run(0)
            assert result == peer.result(timeout=5)
        trials = result["evidence"]["external_trials"]
        assert [row["resident_action"] for row in trials] == ["REUSE", "RETIRED", "REUSE"]
        assert [row["nvml"] for row in trials[0]["ranks"]] == [
            dict(status="NO_INCREASE", samples=4, baseline_bytes=120, peak_bytes=120),
            dict(status="TOO_FEW_POLLS", samples=1, baseline_bytes=120, peak_bytes=130),
        ]
        assert trials[1]["ranks"][1]["failure"] == "NATIVE_DEADLINE"
        assert retirements == [1, 1]
    finally:
        for store in stores:
            store.close()
