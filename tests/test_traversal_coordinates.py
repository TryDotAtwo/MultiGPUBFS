"""Public counts and retained resource stops must use the submitted state space."""

from hashlib import sha256
import json

import pytest

from multigpubfs import host_memory
from multigpubfs.api import _traversal_result
from multigpubfs.graph_definition import GraphDefinition
from multigpubfs.launch import _receipt
from multigpubfs.traversal_coordinates import (
    compile_traversal_coordinates, restore_capacity_prefix, restore_traversal_result,
)


def test_synchronized_terminal_evidence(tmp_path):
    from multigpubfs.traversal_receipt import read_terminal_evidence, merge_terminal_evidence, write_terminal_evidence

    graph = GraphDefinition.permutation([[1, 2, 0, 4, 5, 3], [1, 0, 2, 4, 3, 5]], list(range(6)))
    native, proof = compile_traversal_coordinates(graph, preset="balanced", env={})
    assert native.state_elements == 3
    layers = native.exact_layers(6)
    report = _write_native(tmp_path, native, list(map(len, layers)), layers[-1], layers[-2])
    rows = dict(current=layers[-1], previous_small=layers[-2])
    write_terminal_evidence(tmp_path, merge_terminal_evidence(report, [rows]))
    restored = restore_traversal_result(graph, native, tmp_path, report, proof)
    actual = read_terminal_evidence(tmp_path, restored)
    assert actual["graph_digest"] == graph.digest()
    assert [sorted(actual[k]) for k in ("previous_small", "current")] == graph.exact_layers(6)[-2:]


def _graph(modulo=6, columns=(1, 2, 3)):
    return GraphDefinition.matrix(
        2, len(columns), [([2, 0, 0, 1], modulo), ([2, 1, 0, 1], modulo)],
        [0] * len(columns) + list(columns), generator_names=["double", "double + column"],
    )


def _write_native(output, native, sizes, current, previous, *, complete=True):
    states = json.dumps(dict(schema=2, state_encoding="signed_int64_vectors",
                             current=current, previous_small=previous)).encode()
    report = dict(schema=2, status="COMPLETE" if complete else "INCOMPLETE",
                  reason="FRONTIER_EXHAUSTED" if complete else "LAYER_CAPACITY_LIMIT",
                  graph_digest=native.digest(), states_sha256=sha256(states).hexdigest(),
                  layer_sizes=sizes, rank_receipts=["rank-0/report.json", "rank-1/report.json"])
    (output / "graph.json").write_text(native.to_json(), encoding="utf-8")
    (output / "states.json").write_bytes(states)
    (output / "report.json").write_text(json.dumps(report), encoding="utf-8")
    return report


@pytest.mark.parametrize("modulo, columns, kind", [
    (6, (1, 2, 3), "matrix_ring_columns"),
    (7, (1, 2, 3), "matrix_dependent_columns"),
    (6, (1, 1), "matrix_equal_columns"),
])
def test_original_graph_receipt_and_both_layers(tmp_path, modulo, columns, kind):
    graph = _graph(modulo, columns)
    native, proof = compile_traversal_coordinates(graph, preset="maxmemory", env={})
    assert native.start == [0, 1] and native.generator_names == graph.generator_names
    layers, expected = native.exact_layers(modulo), graph.exact_layers(modulo)
    receipt = _write_native(tmp_path, native, list(map(len, layers)), layers[-1], layers[-2])
    report = restore_traversal_result(graph, native, tmp_path, receipt, proof)
    assert json.loads((tmp_path / "report.json").read_bytes()) == receipt
    public = _traversal_result(graph, tmp_path, report, {"preset": "maxmemory"})
    assert public.bfs_completed and public.layer_sizes == list(map(len, expected))
    for d in (len(expected) - 1, len(expected) - 2):
        assert sorted(public.get_layer(d)) == expected[d]
    assert json.loads((tmp_path / "graph.json").read_bytes()) == graph.to_dict()
    assert _receipt(tmp_path, graph.digest()) == public.report
    evidence = public.report["native_traversal_coordinates"]
    assert evidence["kind"] == kind and evidence["result_contract"] == "LAYER_COUNTS"
    assert evidence["native_graph_sha256"] == native.digest()
    assert evidence["native_states_sha256"] == receipt["states_sha256"] != report["states_sha256"]
    assert report["rank_receipts"] == receipt["rank_receipts"]


def test_large_previous_frontier_remains_unsampled(tmp_path):
    modulo, columns = (1 << 23) + 32, list(range(1, 69))
    graph = _graph(modulo, columns)
    native, proof = compile_traversal_coordinates(graph, preset="maxmemory", env={})
    assert native.state_elements == 2 and graph.state_elements == 136
    sizes = [1] + [1 << i for i in range(23)] + [32]
    tail = range(1 << 23, modulo)
    receipt = _write_native(tmp_path, native, sizes, [[x, 1] for x in tail], [])
    report = restore_traversal_result(graph, native, tmp_path, receipt, proof)
    public = _traversal_result(graph, tmp_path, report, {"preset": "maxmemory"})
    assert public.num_vertices() == modulo
    assert public.layer_samples == {24: [[x * c % modulo for c in columns] + columns for x in tail]}


def test_retry_failure_publishes_only_the_retained_prefix(tmp_path):
    graph = _graph()
    native, proof = compile_traversal_coordinates(graph, preset="maxmemory", env={})
    receipt = _write_native(tmp_path, native, [1, 1], [[1, 1]], [native.start], complete=False)
    error = RuntimeError("next attempt failed")
    error.capacity_best_prefix = dict(candidate="current", output=str(tmp_path.absolute()),
                                      graph_digest=native.digest(), states_sha256=receipt["states_sha256"],
                                      layer_sizes=[1, 1], completed_depth=2)
    with pytest.raises(RuntimeError, match="PREFIX_MISMATCH"):
        restore_capacity_prefix(graph, native, tmp_path, error, proof)
    assert _receipt(tmp_path, native.digest()) == receipt
    error.capacity_best_prefix["completed_depth"] = 1
    restore_capacity_prefix(graph, native, tmp_path, error, proof)
    prefix, report = error.capacity_best_prefix, _receipt(tmp_path, graph.digest())
    assert prefix["candidate"] == "current" and prefix["completed_depth"] == 1
    assert prefix["graph_digest"] == graph.digest() and prefix["states_sha256"] == report["states_sha256"]
    assert prefix["native_traversal_coordinates"] == report["native_traversal_coordinates"]
    assert report["status"] == "INCOMPLETE" and report["layer_sizes"] == [1, 1]
    states = json.loads((tmp_path / "states.json").read_bytes())
    assert states["current"] == [graph.successor(graph.start, 1)] and states["previous_small"] == [graph.start]


@pytest.mark.parametrize("fault", ["checksum", "duplicate", "short", "archive", "domain"])
def test_decline_inconsistent_snapshot_before_any_replacement(tmp_path, fault):
    graph = _graph()
    native, proof = compile_traversal_coordinates(graph, preset="maxmemory", env={})
    row = {"duplicate": [0, 1], "short": [1], "domain": [6, 1]}.get(fault, [1, 1])
    receipt = _write_native(tmp_path, native, [1, 1], [row], [native.start], complete=False)
    if fault == "checksum":
        receipt["states_sha256"] = "0" * 64
    if fault == "archive":
        receipt["state_archive"] = {}
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises((RuntimeError, ValueError), match="TRAVERSAL_COORDINATES|PATH_COLUMN_LAYOUT"):
        restore_traversal_result(graph, native, tmp_path, receipt, proof)
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before


@pytest.mark.parametrize("options", [
    dict(preset="balanced"), dict(tune="off"), dict(registry=object()),
    dict(native_options={"segment_shards": 2}), dict(env={"MGBFS_DENSE_COLOR_BITS": "2"}), dict(deadline=0),
])
def test_nonautomatic_or_incompatible_contract_is_unchanged(options):
    graph = _graph()
    args = dict(preset="maxmemory", env={})
    args.update(options)
    assert compile_traversal_coordinates(graph, **args) == (graph, None)


@pytest.mark.parametrize("fault", [host_memory.HostMemoryAdmissionError, host_memory.HostDiskAdmissionError])
def test_decode_space_must_fit_original_width(monkeypatch, tmp_path, fault):
    graph = _graph()

    def reject(request, *, output):
        assert request is graph and output == tmp_path
        raise fault("publication budget exhausted")

    monkeypatch.setattr(host_memory, "admit", reject)
    assert compile_traversal_coordinates(graph, preset="maxmemory", output=tmp_path, env={}) == (graph, None)


def test_cluster_publishes_original_cohort_only_after_decode(monkeypatch, tmp_path):
    # Exercise delegated traversal and publication, not local analytic output.
    monkeypatch.setattr("multigpubfs.radix_layers.compile_radix_layers", lambda *_: None)
    from types import SimpleNamespace
    from multigpubfs import cluster, open_session
    from multigpubfs.execution_cache import coordinate_scope

    # Two public graphs lower to the same matrix. Their measurements and
    # output directories must remain distinct, even on a failed retry.
    scopes = []
    outputs = [tmp_path / "complete", tmp_path / "retained"]

    def remote(session, native, pending, preset, seconds, **options):
        assert native.start == [0, 1] and preset == "maxmemory"
        assert not outputs[len(scopes)].exists()
        scopes.append(coordinate_scope.get())
        pending.mkdir()
        if len(scopes) == 1:
            layers = native.exact_layers(6)
            report = _write_native(pending, native, list(map(len, layers)), layers[-1], layers[-2])
            return dict(report, cluster_memory_backend="segmented24")
        report = _write_native(pending, native, [1, 1], [[1, 1]], [native.start], complete=False)
        exc = RuntimeError("failed retry")
        exc.capacity_best_prefix = dict(output=str(pending), completed_depth=1, layer_sizes=[1, 1],
                                        graph_digest=native.digest(), states_sha256=report["states_sha256"])
        raise exc

    peer = SimpleNamespace(traverse=remote, _validate_session=lambda _: None)
    monkeypatch.setattr(cluster, "current_cluster", lambda: peer)
    first, second = _graph(), _graph(columns=(1, 3, 5))
    with open_session(gpus=2) as session:
        result = session.bfs(first, preset="maxmemory", output=outputs[0])
        assert result.output == outputs[0] and _receipt(outputs[0], first.digest()) == result.report
        assert coordinate_scope.get() is None
        with pytest.raises(RuntimeError, match="failed retry") as caught:
            session.bfs(second, preset="maxmemory", output=outputs[1])
    assert scopes[0] != scopes[1] and coordinate_scope.get() is None
    assert caught.value.capacity_best_prefix["output"] == str(outputs[1])
    assert _receipt(outputs[1], second.digest())["layer_sizes"] == [1, 1]
    assert json.loads((outputs[1] / "states.json").read_bytes())["current"] == [[1, 3, 5, 1, 3, 5]]
