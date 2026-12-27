"""Deadlines span discovery, admission and the full set of rank replies."""
from types import SimpleNamespace

import pytest

from multigpubfs import generic_session as session
from multigpubfs.process_control import ProfileBudgetExpired


def test_inventory_does_not_restart_the_clock_after_worker_selection(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(session, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    worker = SimpleNamespace(submit=lambda *_: pytest.fail("expired inventory submitted"))
    pool = SimpleNamespace(select=lambda *_: clock.__setitem__(0, 1.0), workers=[worker])
    with pytest.raises(ProfileBudgetExpired):
        session.Pool.inventory(pool, "native", (0,), {}, 1.0)


def test_query_shares_one_lease_from_device_count_through_local_planning(monkeypatch, tmp_path):
    clock = [0.0]
    monkeypatch.setattr(session, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    waits = []

    def count(*args, timeout, **kwargs):
        assert timeout == 1.0
        clock[0] += 1/4
        return "2"

    def inventory(native, devices, env, seconds):
        assert devices == [0, 1] and seconds == 3/4
        clock[0] += 1/4
        return [dict(device=i) for i in devices]

    def submit(op, *_):
        assert op == "graph-local-plan" and clock[0] < 1.0

        def wait(seconds):
            waits.append(seconds)
            clock[0] += seconds
            return 0
        return SimpleNamespace(wait=wait, response={"result": {"free_bytes": 1024, "plan": {"batch": 8}}})

    worker = SimpleNamespace(submit=submit)
    pool = SimpleNamespace(inventory=inventory, workers=[worker, worker], visible_counts={})
    monkeypatch.setattr(session, "_active", pool)
    monkeypatch.setattr(session.subprocess, "check_output", count)
    graph = tmp_path / "definition.json"
    graph.write_text('{"action":{"generators":[0]}}')
    with pytest.raises(ProfileBudgetExpired):
        session.query(["native", "graph-info", str(graph), "auto", "4"],
                      {"MGBFS_GENERIC_HISTORY": "sorted"}, 1., {})
    # Drain a ready peer immediately. Do not buy another poll interval
    # or post a new all-rank plan after the caller's lease expired.
    assert clock[0] == 1.0 and waits == [1/2, 0.]
