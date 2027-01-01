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


def test_distance_formula_after_synchronization(tmp_path, monkeypatch):
    from multigpubfs.api import BfsSession, open_session

    def simultaneous_adjacent_actions(width):
        # The second copy is conjugated by a reversal. Its symbols are
        # distinct from those of the first copy.
        moves = []
        for i in range(width - 1):
            row = list(range(2 * width))
            row[i], row[i + 1] = row[i + 1], row[i]
            j = 2 * width - 1 - i
            row[j], row[j - 1] = row[j - 1], row[j]
            moves.append(row)
        return GraphDefinition.permutation(moves, list(range(2 * width)))

    def no_native(*args, **kwargs):
        pytest.fail("missed an exact layer formula on the projected action")

    monkeypatch.setattr(BfsSession, "_native_runtime", no_native)
    with open_session(output_root=tmp_path) as session:
        # This traversal cannot be verified by enumerating its vertices.
        # Inserting the next symbol contributes 0,...,k-1 new inversions.
        width = 18
        graph = simultaneous_adjacent_actions(width)
        result = session.bfs(graph)
        counts = [1]
        for k in range(1, width + 1):
            expanded = [0] * (len(counts) + k - 1)
            for i, value in enumerate(counts):
                for j in range(k):
                    expanded[i + j] += value
            counts = expanded
        assert result.bfs_completed and result.layer_sizes == counts
        assert result.api_seconds >= result.report["wall_seconds"] >= 0
        assert result.report["native_traversal_coordinates"]["native_state_elements"] == width
        assert result.report["graph_digest"] == graph.digest()
        assert result.report["devices"] == []
        assert list(result.get_layer(result.completed_depth)[0]) == (
            list(reversed(range(width))) + list(reversed(range(width, 2 * width))))

        # The archive must be compact physically and exact in public coordinates.
        small = simultaneous_adjacent_actions(4)
        archive = session.traverse(small, save_all_states=True)
        assert archive.state_archive["storage"]["state_width"] * 2 == small.state_elements
        for depth, layer in enumerate(small.exact_layers(24)):
            assert sorted(archive.iter_states(depth)) == sorted(map(tuple, layer))


def test_partial_orbit_archive_reopens_in_original_coordinates(tmp_path):
    from types import SimpleNamespace
    from multigpubfs.traversal_receipt import (
        write_analytic_state_archive, write_state_archive, iter_archived_states, _column_graph,
    )
    graph = GraphDefinition.matrix(3, 1, [([1,0,1, 1,1,0, 0,0,1], 5)], [0,0,1])
    native, proof = compile_traversal_coordinates(graph, preset="maxmemory", env={}, save_all_states=True)
    assert native.state_elements == 2
    layers = native.exact_layers(5)
    sizes = list(map(len, layers))
    rank, current, previous, limited = write_analytic_state_archive(
        tmp_path, native, SimpleNamespace(iter_layer_states=lambda d: iter(layers[d])),
        sizes, None, count_complete=True, sample_limit=1000)
    assert not limited
    report = _write_native(tmp_path, native, sizes, current, previous)
    report.update(world=1, save_all_states=True)
    report["state_archive"] = write_state_archive(tmp_path, report, [rank])
    result = restore_traversal_result(graph, native, tmp_path, report, proof, save_all_states=True)
    archive = json.loads(json.dumps(result["state_archive"]))
    for depth, rows in enumerate(graph.exact_layers(5)):
        assert list(iter_archived_states(tmp_path, archive, depth)) == list(map(tuple, rows))
    archive["coordinates"]["decoder_sha256"] = "0"*64
    with pytest.raises(RuntimeError, match="STATE_ARCHIVE_COLUMN_CERTIFICATE"):
        _column_graph(graph, archive)


def test_balanced_orbit_requires_formula_and_handles_sample_timeout():
    from multigpubfs.traversal_coordinates import _decode_samples
    graph = GraphDefinition.matrix(3, 1, [([1,0,1, 1,1,0, 0,0,1], 5)], [0,0,1])
    bounds = {}
    def lower(accept):
        return compile_traversal_coordinates(
            graph, preset="balanced", env={}, certify_projection=accept, orbit_bounds=bounds)
    assert lower(lambda candidate: False) == (graph, None)
    assert bounds == dict(graph_digest=graph.digest(), certified_reachable_states=5)
    native, proof = lower(lambda candidate: candidate.state_elements < graph.state_elements)
    assert proof is not None
    raw = json.dumps(dict(schema=2, state_encoding="signed_int64_vectors",
                          current=[], previous_small=[]))
    with pytest.raises(RuntimeError, match="SAMPLE_COUNT"):
        _decode_samples(graph, native, proof, raw, [1])
    _decode_samples(graph, native, proof, raw, [1], analytic_sample_timeout=True)


def test_session_certifies_projected_matrix_once(tmp_path, monkeypatch):
    from multigpubfs import api
    graph = GraphDefinition.matrix(3, 1, [([1,0,1, 1,1,0, 0,0,1], 5)], [0,0,1])
    certify = api._analytic_plan
    calls = []

    def after_direct_miss(session, candidate, *args, **kwargs):
        # Isolate the fallback even if another compiler solves the original.
        if candidate.digest() == graph.digest():
            return None
        calls.append(candidate.digest())
        return certify(session, candidate, *args, **kwargs)

    monkeypatch.setattr(api, "_analytic_plan", after_direct_miss)
    monkeypatch.setattr(api.BfsSession, "_native_runtime",
                        lambda *a, **kw: pytest.fail("missed projected translation"))
    with api.open_session(output_root=tmp_path) as session:
        result = session.bfs(graph)
        assert len(calls) == 1
        layers = graph.exact_layers(5)
        assert result.bfs_completed and result.layer_sizes == list(map(len, layers))
        assert result.report["graph_digest"] == graph.digest()
        assert result.report["devices"] == []
        assert list(result.get_layer(result.completed_depth)[0]) == list(layers[-1][0])


def test_large_lift_orbit_proof_without_enumeration():
    from pathlib import Path
    from runpy import run_path
    fixture = run_path(str(Path(__file__).resolve().parents[1] / "benchmarks/portability/observe.py"))
    graph, facts = fixture["lifted_flag_problem"]()
    bounds = {}
    pending = []
    native, proof = compile_traversal_coordinates(
        graph, preset="balanced", env={}, certify_projection=lambda _: False, orbit_bounds=bounds,
        deferred_projection=pending)
    assert native is graph and proof is None
    _, _, canonical, order, _ = fixture["independent_oracle"]("lifted", facts)
    assert bounds["certified_reachable_states"] == order
    from multigpubfs.traversal_coordinates import capacity_projection
    from multigpubfs import memory_admission as memory
    from multigpubfs.matrix_native_bridge import FLAG_V2
    candidate, = pending
    caps = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        "bitmap_dense_product_rank_v1", "bitmap_dense_mixed_rank_v1", memory.BITMAP_MIXED_WIDE_ABI,
        memory.LOCAL_DIRECT_RANK_ABI, memory.BITMAP_AFFINE_ABI, FLAG_V2,
    ), True)
    hull_bytes = 24 * ((candidate[1]["hull_states"] + 63) // 64)
    def admitted(free, features=caps):
        return capacity_projection(candidate, [{"free_bytes": free}], features, {}, None, False)
    assert admitted(hull_bytes - 1)
    assert not admitted(hull_bytes)
    assert not admitted(24 * ((order + 63) // 64) - 1)
    assert not admitted(hull_bytes - 1, {})
    frontier = seen = {tuple(graph.start)}
    layers = [list(frontier)]
    for _ in range(4):
        frontier = {tuple(graph.successor(list(x), k)) for x in frontier
                    for k in range(graph.generator_count)} - seen
        seen |= frontier
        layers.append(list(frontier))
    fixture["verify"]("lifted", facts, list(map(len, layers)), False, dict(enumerate(layers)))


def _exchange_graph(seed, complete):
    moves = []
    for i in range(len(seed)):
        for j in range(i):
            if complete or i % 2 != j % 2:
                move = list(range(len(seed)))
                move[i], move[j] = j, i
                moves.append(move)
    moves.append(moves[0])
    return GraphDefinition.permutation(moves, list(seed)), moves


@pytest.mark.parametrize("complete,directed", [(False, False), (True, False), (False, True)])
def test_exchange_classes_lift_every_layer(complete, directed):
    from multigpubfs.workload_geometry import IndependentPermutationLayers

    seed = (0, 1, 0, 2, 3, 1) + ((0,) if directed else ())
    graph, moves = _exchange_graph(seed, complete)
    if directed:
        # The directed cycle separates position 0 from twins 2 and 6.
        moves.append([1, 3, 2, 0, 4, 5, 6])
        graph = GraphDefinition.permutation(moves, list(seed))
    plan = IndependentPermutationLayers.compile(graph, traversal=True)
    assert not hasattr(plan, "decode_path")
    assert IndependentPermutationLayers.compile(graph) is None
    seen = frontier = {seed}
    for depth, size in enumerate(plan.layer_sizes()):
        lifted = list(plan.iter_layer_states(depth))
        assert len(lifted) == size == len(frontier)
        assert set(lifted) == frontier
        frontier = {tuple(s[i] for i in m) for s in frontier for m in moves} - seen
        seen = seen | frontier
    assert not frontier
    assert sum(map(len, plan.components[0].plan.layers)) < len(seen)


def test_exchange_classes_large_connected_orbit():
    from math import factorial
    from multigpubfs.workload_geometry import IndependentPermutationLayers

    graph, _ = _exchange_graph((0, 1) * 20 + (2, 3), False)
    plan = IndependentPermutationLayers.compile(graph, traversal=True)
    assert sum(plan.layer_sizes()) == factorial(42) // factorial(20)**2
    # Independent count of contingency tables. Fix the singleton
    # symbols, then distribute rare symbols and zeros to the first
    # large class. Its ones and the entire second class are forced.
    expected = 0
    for a in range(4):
        for b in range(4):
            left = [20, 20, 1, 1]
            left[a] -= 1
            left[b] -= 1
            for x in range(left[0]+1):
                for y in range(left[2]+1):
                    for z in range(left[3]+1):
                        expected += 0 <= 20-x-y-z <= left[1]
    assert sum(map(len, plan.components[0].plan.layers)) == expected


def test_exchange_projection_bound_respects_unbalanced_margins():
    from multigpubfs.workload_geometry import _exchange_projection_bound

    # Exact enumeration of projected histograms with uneven caps.
    from itertools import product
    for caps in ((1, 2, 5), (3, 3, 3, 1), (1, 1, 1, 1, 8)):
        counts = [0] * (sum(caps) + 1)
        for row in product(*(range(c+1) for c in caps)):
            counts[sum(row)] += 1
        for k, count in enumerate(counts):
            assert 1 <= _exchange_projection_bound((k, sum(caps)-k), caps) <= count

    # The raw group-order bound rounds to one here.
    widths = (40,) * 12
    assert _exchange_projection_bound((240, 240), widths) == (41**12 + 480) // 481


def test_exchange_table_declines_before_expansion(monkeypatch):
    from multigpubfs import workload_geometry as geometry

    # Four independent twin classes joined along a path. Binary
    # projection proves at least ceil(5**4 / 17) distinct rows.
    seed = (0, 1, 0, 1) * 4
    moves = []
    for i in range(len(seed)):
        for j in range(i):
            if abs(i % 4 - j % 4) == 1:
                move = list(range(len(seed)))
                move[i], move[j] = j, i
                moves.append((tuple(move), len(moves)))
    monkeypatch.setattr(geometry, "LocalTable", lambda *a, **kw: pytest.fail("started BFS"))
    assert geometry._ExchangeClasses.compile(seed, moves, 36, None) is None


@pytest.mark.parametrize("edges", [
    [(0, 1), (1, 2), (2, 3)],
    [(i, j) for i in range(4) for j in range(i)],
])
def test_joint_symbol_planes_preserve_words_and_layers(edges):
    from multigpubfs.workload_geometry import IndependentPermutationLayers

    seed = (0, 0, 1, 1, 1, 1, 0, 0)
    aligned = (6, 4, 7, 5)
    moves = []
    for a, b in edges:
        move = list(range(len(seed)))
        for i, j in ((a, b), (aligned[a], aligned[b])):
            move[i], move[j] = j, i
        moves.append(move)
    graph = GraphDefinition.permutation(moves, list(seed))
    plan = IndependentPermutationLayers.compile(graph, traversal=True)
    assert plan.domain == 24
    frontier = seen = {seed}
    for depth, count in enumerate(plan.layer_sizes()):
        lifted = list(plan.iter_layer_states(depth))
        assert len(lifted) == count == len(frontier)
        assert set(lifted) == frontier
        frontier = {tuple(x[i] for i in m) for x in frontier for m in moves} - seen
        seen = seen | frontier
    assert not frontier


def test_joint_symbol_planes_large_public_certificate():
    from math import factorial
    from multigpubfs.api import _analytic_plan

    width = 32
    planes = (width-1).bit_length()
    seed = [(i >> k) & 1 for k in range(planes) for i in range(width)]
    moves = []
    for i in range(width):
        for j in range(i):
            move = list(range(len(seed)))
            for base in range(0, len(seed), width):
                move[base+i], move[base+j] = base+j, base+i
            moves.append(move)
    graph = GraphDefinition.permutation(moves, seed)
    # A complete archive of 32! rows exceeds the byte offset format.
    plan, _ = _analytic_plan(None, graph, lambda: None, None, None, False)
    assert plan.domain == factorial(width)
    assert plan.layer_sizes()[1] == len(moves)
    assert set(plan.iter_layer_states(1)) == {tuple(seed[i] for i in m) for m in moves}


def _grid_actions(height, width):
    moves = []
    for i in range(height * width):
        for j in (i-1 if i % width else -1, i-width):
            if j >= 0:
                move = list(range(height * width))
                move[i], move[j] = j, i
                moves.append(tuple(move))
    return tuple(moves)


def test_global_conjugation_burnside_and_transition_orbits():
    from multigpubfs.conjugate_layers import _group, _centralizer

    group = _group(_grid_actions(3, 3), lambda: None)
    assert len(group) == 8
    assert sum(_centralizer(p) for p, _, _ in group) == 45560 * len(group)
    assert sorted({len({pi[i] for _, _, pi in group}) for i in range(12)}) == [4, 8]


def test_global_conjugation_exact_lifts_and_directed_support():
    from multigpubfs.conjugate_layers import ConjugateLayers, _group
    from multigpubfs.workload_geometry import IndependentPermutationLayers

    moves = _grid_actions(2, 3)
    seed = (43, -5, 10, 8, 15, 2)
    graph = GraphDefinition.permutation([list(m) for m in moves], list(seed))
    def check():
        pass
    check.remaining_seconds = lambda: float("inf")
    plan = IndependentPermutationLayers.compile(graph, traversal=True, check=check)
    quotient = plan.components[0].plan
    assert isinstance(quotient, ConjugateLayers)
    assert len(quotient.group) == 4
    frontier = seen = {seed}
    for depth, count in enumerate(plan.layer_sizes()):
        rows = list(plan.iter_layer_states(depth))
        assert len(rows) == count == len(frontier)
        assert set(rows) == frontier
        frontier = {tuple(x[i] for i in m) for x in frontier for m in moves} - seen
        seen = seen | frontier
    assert not frontier
    assert sum(map(len, quotient.layers)) < plan.domain
    directed = moves + ((1, 2, 0, 3, 4, 5),)
    assert len(_group(directed, check)) <= 1


def _weighted_swaps(n, modulus):
    from multigpubfs.graph_definition import wrap_i64

    ring = modulus or 1 << 64
    scales = [pow(3, i, ring) for i in range(n)]
    operators = []
    for i in range(1, n):
        order = list(range(n))
        order[i-1], order[i] = i, i-1
        matrix = [0] * (n*n)
        for a, b in enumerate(order):
            matrix[a*n+b] = wrap_i64(scales[a] * pow(scales[b], -1, ring) % ring)
        operators.append((matrix, modulus))
    start = [wrap_i64(scales[i] * v % ring) for i in range(n) for v in (i, 1)]
    return GraphDefinition.matrix(n, 2, operators, start)


@pytest.mark.parametrize("modulus", [0, 16, 35])
def test_row_coordinates_restore_signed_and_modular_layers(modulus):
    from multigpubfs.workload_geometry import MatrixRowCoordinates

    graph = _weighted_swaps(5, modulus)
    plan = MatrixRowCoordinates.compile(graph)
    frontier = seen = {tuple(graph.start)}
    for depth, size in enumerate(plan.layer_sizes()):
        rows = list(plan.iter_layer_states(depth))
        assert size == len(rows) == len(frontier)
        assert set(rows) == frontier
        frontier = {tuple(graph.successor(list(row), i)) for row in frontier
                    for i in range(graph.generator_count)} - seen
        seen = seen | frontier
    assert not frontier


def test_row_coordinates_require_cycle_consistency_and_wrap_safety():
    from multigpubfs.workload_geometry import MatrixRowCoordinates

    for weight in (2, (1 << 63) - 1):
        graph = GraphDefinition.matrix(2, 1, [([0, weight, 1, 0], 3)], [1, 2])
        assert MatrixRowCoordinates.compile(graph) is None


def test_row_coordinates_large_session(tmp_path, monkeypatch):
    from math import factorial
    from multigpubfs.api import BfsSession, open_session

    graph = _weighted_swaps(24, 101)
    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *a, **k: pytest.fail("missed row action"))
    with open_session(output_root=tmp_path) as session:
        result = session.bfs(graph)
    assert result.bfs_completed
    assert sum(result.layer_sizes) == factorial(24)
    assert result.layer_sizes[1] == 23


def _hidden_tree(n, edges, modulus=1009):
    # Mix the ordinary token representation by an involutory reflection.
    w = list(range(1, n+1))
    scale = 2 * pow(sum(i*i for i in w), -1, modulus)
    q = [[((i == j) - scale*w[i]*w[j]) % modulus for j in range(n)] for i in range(n)]
    start = [sum(a * j**k for j, a in enumerate(row)) % modulus
             for row in q for k in (1, 2)]
    ops = []
    for a, b in edges:
        u = [row[a]-row[b] for row in q]
        ops.append(([((i == j)-u[i]*u[j]) % modulus for i in range(n) for j in range(n)], modulus))
    return GraphDefinition.matrix(n, 2, ops, start)


@pytest.mark.parametrize("edges", [
    [(2, 3), (0, 1), (3, 4), (1, 2), (2, 3)],
    [(0, 2), (0, 4), (0, 1), (0, 3)],
    [(i, j) for i in range(5) for j in range(i)],
])
def test_hidden_tree_all_lifts(edges):
    from multigpubfs.tree_frame import TreeFrame

    graph = _hidden_tree(5, edges)
    plan = TreeFrame.compile(graph)
    frontier = seen = {tuple(graph.start)}
    for depth, count in enumerate(plan.layer_sizes()):
        rows = list(plan.iter_layer_states(depth))
        assert len(rows) == count == len(frontier)
        assert set(rows) == frontier
        frontier = {tuple(graph.successor(list(x), i)) for x in frontier
                    for i in range(graph.generator_count)} - seen
        seen = seen | frontier
    assert not frontier


def test_hidden_tree_public_session(tmp_path, monkeypatch):
    from math import factorial
    from multigpubfs.api import BfsSession, open_session

    graph = _hidden_tree(24, [(i-1, i) for i in range(1, 24)])
    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *a, **k: pytest.fail("missed hidden tree"))
    with open_session(output_root=tmp_path) as session:
        result = session.bfs(graph)
    assert result.bfs_completed and sum(result.layer_sizes) == factorial(24)
    assert result.layer_sizes[1] == 23


def test_hidden_tree_rejects_translation_collision():
    from multigpubfs.tree_frame import TreeFrame

    # One difference coordinate over F2 loses the common translation.
    graph = GraphDefinition.matrix(2, 1, [([1, 1, 0, 1], 2)], [0, 1])
    assert TreeFrame.compile(graph) is None


def test_hidden_complete_exchange_session(tmp_path, monkeypatch):
    from math import factorial
    from multigpubfs.api import BfsSession, open_session

    width = 24
    edges = [(i, j) for i in range(width) for j in range(i)]
    graph = _hidden_tree(width, edges)
    monkeypatch.setattr(BfsSession, "_native_runtime", lambda *a, **k: pytest.fail("missed exchange graph"))
    with open_session(output_root=tmp_path) as session:
        result = session.bfs(graph)
    assert result.bfs_completed
    assert len(result.layer_sizes) == width
    assert sum(result.layer_sizes) == factorial(width)
    assert result.layer_sizes[1] == len(edges)
    assert result.layer_sizes[-1] == factorial(width-1)


def test_hidden_cycle_rejects_invisible_residual():
    from multigpubfs.tree_frame import TreeFrame

    # Append a coordinate read by no difference covector. One edge
    # also writes its difference there. The pairings remain identical,
    # but going around the triangle leaves a nonzero residual.
    moves = []
    for a, b in [(0, 1), (1, 2), (0, 2)]:
        order = list(range(4))
        order[a], order[b] = b, a
        matrix = [int(order[i] == j) for i in range(4) for j in range(4)]
        if (a, b) == (0, 2):
            matrix[12], matrix[14] = 1, -1
        moves.append((matrix, 7))
    graph = GraphDefinition.matrix(4, 1, moves, [1, 2, 3, 0])
    assert TreeFrame.compile(graph) is None


def test_warm_continuation_prices_only_unfinished_work():
    from multigpubfs.structural_storage import ProofProgress, ProofUnavailable, WarmContinuation, timed_check

    history = WarmContinuation(("pool", "request"))
    assert history.estimate() is None
    history.observe(3.)
    history.observe(5.)
    def check():
        pass
    check.continuation = history.estimate()
    now = 0.
    measured = timed_check(check, 100., query_clock=lambda: now)
    progress = ProofProgress(measured)
    now = 1.
    progress.advance(1, 3)
    now = 6.
    # The fastest batch still predicts a win. The posterior mean
    # prices two unfinished units at six seconds against four.
    with pytest.raises(ProofUnavailable, match="WARM_CONTINUATION"):
        progress.advance(1, 2)
    assert check.continuation["deferred"][0]["expected_seconds"] == pytest.approx(6.)
    assert check.continuation["observed_range_seconds"] == [3., 5.]
    assert not history.estimate()["deferred"]


def test_warm_continuation_without_deadline_preserves_finished_proof():
    from multigpubfs.structural_storage import ProofProgress, WarmContinuation

    history = WarmContinuation("same")
    history.observe(1.)
    def check():
        pass
    check.continuation = history.estimate()
    check.progress_clock = iter([0., 20.]).__next__
    progress = ProofProgress(check)
    progress.advance(1, 0)
    assert not check.continuation["deferred"]


def test_hidden_exchange_evidence_survives_missing_layer_formula():
    from math import factorial
    from multigpubfs.api import _analytic_plan
    from multigpubfs.execution_selection import _check_graph_bounds

    # A branching asymmetric tree, neither a path nor a star.
    edges = [(0, 1), (0, 2), (2, 3), (0, 4), (4, 5), (5, 6)]
    graph = _hidden_tree(7, edges)
    def check():
        pass
    check.swap_evidence = {}
    assert _analytic_plan(None, graph, check, None, None, True) is None
    evidence = check.swap_evidence
    assert evidence == dict(certified_reachable_states=factorial(7),
                            certified_diameter_bound=21)
    _check_graph_bounds([1, len(edges)], False, evidence)
    with pytest.raises(RuntimeError, match="INCONSISTENT_PREFIX_REACHABILITY"):
        _check_graph_bounds([1, len(edges)], True, evidence)


def test_swap_evidence_requires_invariant_blocks():
    from multigpubfs.workload_geometry import record_swap_bounds

    seed = [0, 0, 1, 2, 3]
    moves = [[1, 0, 2, 3, 4], [0, 2, 1, 3, 4], [0, 1, 2, 4, 3],
             [1, 2, 0, 4, 3]]
    proof = {}
    record_swap_bounds(seed, moves, proof, lambda: None)
    assert proof == dict(certified_reachable_states=6, certified_diameter_bound=4)
    crossed = {}
    record_swap_bounds(seed, moves + [[0, 1, 3, 4, 2]], crossed, lambda: None)
    assert not crossed


def test_orbit_bound_reaches_first_screen_without_changing_rank_space(monkeypatch):
    from time import monotonic
    from multigpubfs import execution_selection as selection

    graph = GraphDefinition.permutation([[1, 0, 2], [0, 2, 1], [2, 1, 0]], [0, 0, 1])
    prefix = {"layer_sizes": [1], "stop": "TIME_LIMIT"}
    bounds = dict(graph_digest=graph.digest(), certified_reachable_states=3,
                  certified_diameter_bound=1)
    arms = ("current", "alternative", "other")
    domains = dict.fromkeys(arms, 81)
    recorded = []

    def compare(graph, keys, preset, deadline, launch, **options):
        recorded.append(options["pilot_depth"])
        assert options["reference_prefix"] == prefix
        assert options["dense_domains"] == domains
        return keys[0], dict(attempts=[], screen_plan={}, final_round_skipped="RETAINED_EXACT_COUNTS")

    monkeypatch.setattr(selection, "_compare_execution", compare)
    _, result = selection._choose_execution_rounds(
        graph, arms, "balanced", monotonic()+60, None, reference_prefix=prefix,
        orbit_bounds=bounds, dense_domains=domains)
    assert recorded == [2]
    assert result["screen_plan"]["work_ceiling"] == 3
    assert result["screen_plan"]["rank_domain_ceiling"] == 81
    assert set(prefix) == {"layer_sizes", "stop"}
    with pytest.raises(RuntimeError, match="ORBIT_BOUNDS_GRAPH_MISMATCH"):
        selection._choose_execution_rounds(
            graph, arms, "balanced", monotonic()+60, None, reference_prefix=prefix,
            orbit_bounds=dict(bounds, graph_digest="different"), dense_domains=domains)
    assert recorded == [2]
