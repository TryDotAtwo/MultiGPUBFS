"""Structural portfolio evidence and exact-request winner replay."""
from types import SimpleNamespace
from unittest.mock import patch

from multigpubfs.api import _analytic_plan, open_session
from multigpubfs.graph_definition import GraphDefinition
from multigpubfs.process_control import ProfileBudgetExpired
from multigpubfs.structural_storage import ProofUnavailable
from multigpubfs.workload_geometry import CyclicTranslationLayers
from multigpubfs import workload_geometry


def _graph():
    n = 4
    moves = []
    for i in range(n):
        for j in range(n):
            if i != j:
                a = [int(x == y) for x in range(n) for y in range(n)]
                a[i*n+j] = 1
                moves.append((a, 3))
    return GraphDefinition.matrix(n, 1, moves, [0,0,1,1])


def _check():
    pass


def test_same_request_replays_winner_without_removing_fallback(tmp_path):
    graph = _graph()
    snapshot = graph.to_json()
    with open_session(output_root=tmp_path) as session:
        first = session.traverse(graph)
        second = session.traverse(graph)
        assert first.bfs_completed and second.bfs_completed
        assert first.layer_sizes == second.layer_sizes
        cold = first.report["session_policy"]["structural_selection_attempts"]
        warm = second.report["session_policy"]["structural_selection_attempts"]
        assert len(cold) > len(warm)
        assert cold[-2]["stage"] == warm[0]["stage"] == "root_row_multiset"
        assert cold[-2]["outcome"] == warm[0]["outcome"] == "CERTIFIED"
        assert not cold[-2]["replay_prior_winner"] and warm[0]["replay_prior_winner"]
        assert all(row["seconds"] >= 0 for row in cold + warm)
        assert warm[-1]["outcome"] == "SUMMARY"
        # The archive contract is a different request, even on same graph.
        third = session.traverse(graph, save_all_states=True)
        assert third.bfs_completed
        archive = third.report["session_policy"]["structural_selection_attempts"]
        assert not archive[0]["replay_prior_winner"]
    # Internal read-only consumers may borrow the original data;
    # public defensive-copy contract is unchanged.
    assert graph.to_json() == snapshot
    exported = graph.action
    exported["generators"][0]["matrix"][0] = 234
    assert graph.to_json() == snapshot


def test_prior_winner_refusal_does_not_exclude_other_candidates():
    graph = GraphDefinition.permutation([[1,0]],[0,1])
    session = SimpleNamespace(_analytic_winner=((graph.digest(), False), "root_row_multiset"))
    attempts = []
    plan, _ = _analytic_plan(session, graph, _check, None, None, False, attempts=attempts)
    assert tuple(plan.layer_sizes()) == (1,1)
    assert attempts[0]["stage"] == "root_row_multiset"
    assert attempts[0]["outcome"] == "NO_CERTIFICATE"
    assert attempts[-1]["outcome"] == "CERTIFIED"
    assert session._analytic_winner[1] != "root_row_multiset"


def test_candidate_deferral_is_not_portfolio_exclusion():
    graph = _graph()
    attempts = []
    with patch.object(CyclicTranslationLayers, "compile", side_effect=ProofUnavailable("local")):
        plan, _ = _analytic_plan(None, graph, _check, None, None, False, attempts=attempts)
    assert attempts[0]["outcome"] == "DEFERRED"
    assert attempts[-1]["outcome"] == "CERTIFIED"
    assert plan.domain == 80

    attempts = []
    with patch.object(CyclicTranslationLayers, "compile", side_effect=ProfileBudgetExpired("global")):
        assert _analytic_plan(None, graph, _check, None, None, False, attempts=attempts) is None
    assert len(attempts) == 1 and attempts[0]["outcome"] == "DEADLINE"


def test_finished_phase_fragment_reused_only_for_same_source():
    graph = _graph()
    calls = 0
    original = workload_geometry._matrix_translation_phases
    def observe(*args):
        nonlocal calls
        calls += 1
        return original(*args)

    with patch.object(workload_geometry, "_matrix_translation_phases", observe):
        result = _analytic_plan(None, graph, _check, None, None, False)
        assert result[0].domain == 80
    assert calls == 1

    memo = {}
    action = graph._data["action"]
    start = tuple(graph.start)
    with patch.object(workload_geometry, "_matrix_translation_phases",
                      side_effect=[ProofUnavailable("interrupted"), None]) as phase:
        try:
            workload_geometry._matrix_translation_certificate(start, action, _check, memo)
        except ProofUnavailable:
            pass
        assert not memo
        assert workload_geometry._matrix_translation_certificate(start, action, _check, memo) is None
        assert workload_geometry._matrix_translation_certificate(start, action, _check, memo) is None
        assert phase.call_count == 2
