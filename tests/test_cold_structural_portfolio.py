from math import inf
from unittest.mock import patch

from multigpubfs.api import open_session
from multigpubfs.graph_definition import GraphDefinition
from multigpubfs.structural_selection import ColdStructuralPortfolio, IntervalEvidence, move_interval


def _graph(coefficient, *, n=6):
    moves = []
    for i in range(n):
        for j in range(n):
            if i != j:
                matrix = [int(a == b) for a in range(n) for b in range(n)]
                matrix[i*n+j] = coefficient
                moves.append((matrix, 3))
    return GraphDefinition.matrix(n, 1, moves, [0]*(n//2)+[1]*(n-n//2))


def _row(outcome, seconds):
    return {"outcome": outcome, "seconds": seconds}


def test_move_forward_joint_outcomes_and_censoring():
    order = ("a", "b", "c")
    assert move_interval(order, "c", {"a":_row("NO_CERTIFICATE",2),
        "b":_row("NO_CERTIFICATE",3), "c":_row("CERTIFIED",1)}, None) == (5,5)
    assert move_interval(order, "c", {"a":_row("CERTIFIED",2)}, None) == (-inf,2)
    assert move_interval(order, "c", {"c":_row("CERTIFIED",4)}, "c") == (-4,inf)
    assert move_interval(order, "c", {"c":_row("NO_CERTIFICATE",4),
        "a":_row("CERTIFIED",2)}, "c") == (-4,-4)
    assert move_interval(order, "c", {"a":_row("DEFERRED",2),
        "b":_row("NO_CERTIFICATE",3), "c":_row("CERTIFIED",1)}, None) == (-inf,inf)
    e = IntervalEvidence()
    e.add(5,5)
    e.add(-4,inf)
    assert e.estimate() == {"samples":2,"lower_mean_seconds":0.5,"upper_mean_seconds":None}
    e.add(-inf,2)
    assert e.estimate()["lower_mean_seconds"] is None


def test_cold_choice_uses_only_compatible_geometry_and_live_memory():
    model = ColdStructuralPortfolio()
    order = ("a","b","c")
    eligible = {"c"}
    a, b = _graph(1), _graph(2)
    assert a.digest() != b.digest()
    with patch("multigpubfs.structural_selection.inventory", return_value={"available_bytes":1000}):
        decision, available, _ = model.prepare(a,False,30,"balanced",order,eligible)
        assert decision is None
        rows = [dict(stage=x,**_row("CERTIFIED" if x=="c" else "NO_CERTIFICATE",1))
                for x in order]
        model.observe(order,eligible,None,available,rows)
        decision, available, estimates = model.prepare(b,False,30,"balanced",order,eligible)
        assert decision == "c" and estimates["c"]["lower_mean_seconds"] == 2
    # A lower-memory regime cannot inherit the prediction.
    with patch("multigpubfs.structural_selection.inventory", return_value={"available_bytes":900}):
        decision, _, estimates = model.prepare(b,False,30,"balanced",order,eligible)
        assert decision is None and not estimates
    # Changing shape also discards the empirical context.
    with patch("multigpubfs.structural_selection.inventory", return_value={"available_bytes":1000}):
        assert model.prepare(_graph(1,n=4),False,30,"balanced",order,eligible)[0] is None


def test_new_graph_with_compatible_structure_reorders_and_rechecks_every_layer(tmp_path):
    a, b = _graph(1), _graph(2)
    assert a.digest() != b.digest()
    # Fixed inventory isolates the evidence and ordering logic, not timings.
    with patch("multigpubfs.structural_selection.inventory", return_value={"available_bytes":1<<30}):
        with open_session(output_root=tmp_path) as session:
            first = session.traverse(a,max_seconds=30)
            second = session.traverse(b,max_seconds=30)
    for graph, result in ((a,first),(b,second)):
        assert result.bfs_completed
        assert result.layer_sizes == list(map(len,graph.exact_layers(1000)))
    assert first.layer_sizes != second.layer_sizes
    rows = second.report["session_policy"]["structural_selection_attempts"]
    assert rows[0]["outcome"] == "ORDER_CHANGED"
    assert rows[0]["chosen"] == "root_row_multiset"
    assert rows[1]["stage"] == "root_row_multiset"
    assert not rows[1]["replay_prior_winner"]
    assert rows[1]["outcome"] == "CERTIFIED"
