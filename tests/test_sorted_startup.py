"""The resident planner must send the same widths as the external CLI."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from multigpubfs import generic_session as session


def ranked_plans(monkeypatch, local):
    sent = []
    ranks = [object(), object()]
    pool = SimpleNamespace(
        workers=ranks,
        inventory=lambda native, devices, env, seconds: [{"device": d} for d in devices],
    )

    def control(active, operation, requests, env, deadline, failure):
        requests = list(requests)
        if operation == "graph-plan":
            (_, args), = requests
            inventory = json.loads(Path(args[1]).read_text())
            return [SimpleNamespace(response={"result": inventory})]
        assert operation == "graph-local-plan"
        assert [worker for worker, _ in requests] == ranks
        widths = [args[-1] for _, args in requests]
        sent.append(widths)
        return [
            SimpleNamespace(response={"result": {"free_bytes": 1024, "plan": {"batch": local(i, width)}}})
            for i, width in enumerate(widths)
        ]

    def query(*args):
        cmd = ["native", "graph-info", "graph.json", "2,0", "3", *args]
        return session.query(cmd, {"MGBFS_GENERIC_HISTORY": "sorted"}, 1.0, {})

    monkeypatch.setattr(session, "_active", pool)
    monkeypatch.setattr(session, "_control_group", control)
    return sent, query


def test_sorted_session_negotiates_auto_and_keeps_numeric_protocol(monkeypatch):
    def local(rank, width):
        return (5, 3)[rank] if width == "auto" else int(width)

    sent, query = ranked_plans(monkeypatch, local)
    result = json.loads(query().stdout)
    assert sent == [["auto", "auto"], ["3", "3"]]
    assert [item["local_sorted_plan"]["batch"] for item in result] == [3, 3]
    sent.clear()
    query("5", "4")
    assert sent == [["4", "4"], ["4", "4"]]


def test_sorted_session_reports_old_runtime_and_refuses_silent_clipping(monkeypatch):
    def old_runtime(rank, width):
        if width == "auto":
            raise RuntimeError("GENERIC_SESSION_LOCAL_PLAN_FAILED CLI_GRAPH_BATCH")
        return min(3, int(width))

    sent, query = ranked_plans(monkeypatch, old_runtime)
    with pytest.raises(RuntimeError, match="SORTED_AUTO_BATCH_REQUIRES_MATCHING_NATIVE_RUNTIME"):
        query()
    with pytest.raises(RuntimeError, match="REQUESTED_BATCH_EXCEEDS_SORTED_ADMISSION"):
        query("3", "4")
    assert sent == [["auto", "auto"], ["4", "4"]]


def test_sorted_consensus_rejects_changed_rank_width():
    def local(stage, target):
        return [{"plan": {"batch": b}} for b in ((5, 3) if stage == "initial" else (3, 2))]

    with pytest.raises(RuntimeError, match="LOCAL_SORTED_BATCH_CONSENSUS"):
        session.negotiate_sorted_plans(None, local)
