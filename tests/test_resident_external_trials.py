"""Collective lifetime of persistent workers across external selector trials."""

from concurrent.futures import ThreadPoolExecutor
import socket
from threading import Event
import time

import pytest

from multigpubfs import external_pilots
from multigpubfs.network_control import ControlStore
from multigpubfs.process_control import ProfileBudgetExpired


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
            return {"rank": rank, "status": "COMPLETE"}

        def choose(end, probe):
            assert rank == 0
            probe(("warm", 2), end)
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
        assert trials[1]["ranks"][1]["failure"] == "NATIVE_DEADLINE"
        assert retirements == [1, 1]
    finally:
        for store in stores:
            store.close()
