"""Schema 2 binds the original action to an unchanged, compact rank archive."""

from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from multigpubfs.graph_definition import GraphDefinition, I64_MIN
from multigpubfs.host_memory import archive_finalization_reserve
from multigpubfs.path_coordinates import compile_path_coordinates
from multigpubfs.profile_registry import _archive_witness
from multigpubfs.traversal_receipt import (
    completed_archive_rank_bytes, iter_archived_states, wrap_projected_archive,
    write_analytic_state_archive, write_state_archive,
)


RING = GraphDefinition.matrix(2, 3, [([2, 0, 0, 1], 6), ([2, 1, 0, 1], 6)], [0, 0, 0, 1, 2, 3])


def _encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def _rewrite_locator(folder, locator):
    # Keep the surrounding digest valid when testing the inner contract.
    raw = _encode({k: v for k, v in locator.items() if k not in ("manifest", "manifest_sha256")})
    (folder / locator["manifest"]).write_bytes(raw)
    locator["manifest_sha256"] = sha256(raw).hexdigest()


def _native_run(folder, graph=RING, *, failed=None):
    if graph.action_kind == "permutation":
        from multigpubfs.synchronized_coordinates import compile_synchronized

        native, proof = compile_synchronized(graph)
    else:
        native, _, proof = compile_path_coordinates(graph, ())
    layers = native.exact_layers(256)
    sizes = list(map(len, layers))
    complete = failed is None
    report = dict(graph_digest=native.digest(), status="COMPLETE" if complete else "INCOMPLETE",
                  world=2, devices=[0, 1], layer_sizes=sizes)
    if not complete:
        report.update(reason="STATE_ARCHIVE_DISK_BUDGET", state_archive_failed_depth=failed,
                      layer_sizes=sizes[:failed+1])
        layers = layers[:failed]
    ranks = []
    for rank in (0, 1):
        out = folder / f"rank-{rank}"
        out.mkdir()
        # Reuse the standard byte/index writer. This also creates empty
        # local layers, including the zero-row rank at the root.
        local = [rows[rank::2] for rows in layers]
        receipt, *_ = write_analytic_state_archive(
            out, native, SimpleNamespace(iter_layer_states=local.__getitem__), list(map(len, local)),
            None, count_complete=complete, sample_limit=2,
        )
        path = Path(receipt["path"])
        payload = _encode(dict(json.loads(path.read_bytes()), world=2, rank=rank))
        path.write_bytes(payload)
        receipt.update(world=2, rank=rank, manifest_sha256=sha256(payload).hexdigest())
        ranks.append(receipt)
    write_state_archive(folder, report, ranks)
    return native, report, proof


def _publish(folder, graph=RING, *, failed=None):
    native, report, proof = _native_run(folder, graph, failed=failed)
    locator = folder / "state-archive.json"
    before = locator.read_bytes()
    archive, raw = wrap_projected_archive(folder, graph, native, report, proof)
    assert locator.read_bytes() == before and archive["storage"] == report["state_archive"]
    expected = "synchronized_permutation_i64_le_v1" if graph.action_kind == "permutation" else "matrix_columns_i64_le_v1"
    assert archive["schema"] == 2 and archive["state_encoding"] == expected
    assert archive["graph_digest"] == graph.digest() and archive["state_width"] == graph.state_elements
    assert archive["coordinates"] == proof and "ranks" not in archive
    assert sha256(raw).hexdigest() == archive["manifest_sha256"]
    locator.write_bytes(raw)
    (folder / "graph.json").write_text(graph.to_json(), encoding="utf-8")
    return native, dict(report, graph_digest=graph.digest(), state_archive=archive)


def test_constant_components_preserve_archive_and_reverse_roots(tmp_path):
    from multigpubfs.path_coordinates import compile_native_path_coordinates, restore_path_state

    graph = GraphDefinition.permutation(
        [[1,2,0,4,5,3,6], [0,1,2,4,3,5,6]], [0,1,2,-7,-7,-7,1 << 50])
    native, report = _publish(tmp_path, graph)
    assert native.state_elements == 3
    assert native.generator_count == 2 and native.successor(native.start, 1) == native.start
    archive = report["state_archive"]
    assert archive["coordinates"]["schema"] == 3
    for depth, rows in enumerate(graph.exact_layers(256)):
        assert sorted(iter_archived_states(tmp_path, archive, depth)) == sorted(map(tuple, rows))
    target = graph.successor(graph.start, 0)
    opts = dict(deadline=None, byte_planes=False, bidirectional=True)
    reduced, encoded, proof = compile_native_path_coordinates(graph, [target], **opts)
    assert reduced.digest() == native.digest() and restore_path_state(encoded[0], proof) == target
    bad = list(target)
    bad[4] += 1
    assert compile_native_path_coordinates(graph, [target, bad], **opts)[2] is None
    archive["coordinates"]["constant_positions"][0][1] += 1
    _rewrite_locator(tmp_path, archive)
    with pytest.raises(RuntimeError, match="STATE_ARCHIVE_COLUMN_CERTIFICATE"):
        list(iter_archived_states(tmp_path, archive, 0))


def test_covering_positions_and_legacy_block_archive(tmp_path):
    from multigpubfs.synchronized_coordinates import compile_synchronized, restore_synchronized
    from multigpubfs.path_coordinates import compile_native_path_coordinates

    # A transitive six-cycle covers a three-cycle twice. Its second
    # synchronised block has a different alphabet and uses the first.
    graph = GraphDefinition.permutation(
        [[1,2,3,4,5,0, 7,8,9,10,11,6], [1,0,2,4,3,5, 7,6,8,10,9,11]],
        [0,1,2]*2 + [-1,8,9]*2)
    native, report = _publish(tmp_path, graph)
    proof = report["state_archive"]["coordinates"]
    assert native.state_elements == 3 and proof["schema"] == 2
    for d, rows in enumerate(graph.exact_layers(256)):
        assert sorted(iter_archived_states(tmp_path, report["state_archive"], d)) == sorted(map(tuple, rows))
        for row in rows:
            for label in range(2):
                child = native.successor(list(row[:3]), label)
                assert restore_synchronized(child, proof) == list(graph.successor(list(row), label))
    bad = list(graph.start)
    bad[3], bad[4] = bad[4], bad[3]
    assert compile_native_path_coordinates(graph, [bad], deadline=None, byte_planes=False,
                                           bidirectional=True)[2] is None
    legacy, old = compile_synchronized(graph, refine=False)
    assert legacy.state_elements == 6 and old["schema"] == 1
    # A previously published six-position proof remains readable.
    import multigpubfs.synchronized_coordinates as sync
    from unittest.mock import patch
    folder = tmp_path / "legacy"
    folder.mkdir()
    with patch.object(sync, "compile_synchronized", return_value=(legacy, old)):
        _, prior = _publish(folder, graph)
    assert list(iter_archived_states(folder, prior["state_archive"], 0)) == [tuple(graph.start)]


def test_synchronized_archive_restores_labels_and_rejects_rebound_proof(tmp_path):
    graph = GraphDefinition.permutation(
        [[1, 2, 0, 4, 5, 3], [1, 0, 2, 4, 3, 5]], [1, 2, 3, -7, -7, 9])
    native, report = _publish(tmp_path, graph)
    archive = report["state_archive"]
    assert native.state_elements == 3
    for depth, rows in enumerate(graph.exact_layers(256)):
        assert sorted(iter_archived_states(tmp_path, archive, depth)) == sorted(map(tuple, rows))
    archive["coordinates"]["representative_positions"].reverse()
    _rewrite_locator(tmp_path, archive)
    with pytest.raises(RuntimeError, match="STATE_ARCHIVE_COLUMN_CERTIFICATE"):
        list(iter_archived_states(tmp_path, archive, 0))


def test_failed_capacity_retry_keeps_archived_and_computed_depths_separate(tmp_path):
    from multigpubfs.capacity_recovery import counts_retry_evidence
    from multigpubfs.traversal_coordinates import compile_traversal_coordinates, projected_output

    out = tmp_path / "public"
    native, proof = compile_traversal_coordinates(RING, preset="maxmemory", save_all_states=True, env={})
    with pytest.raises(RuntimeError, match="failed readmission") as caught:
        with projected_output(RING, native, out, proof, save_all_states=True) as (folder, _):
            folder.mkdir()
            _, retained, _ = _native_run(folder, failed=2)
            layers = native.exact_layers(256)
            raw = _encode(dict(schema=2, state_encoding="signed_int64_vectors",
                               current=layers[2], previous_small=layers[1]))
            (folder / "states.json").write_bytes(raw)
            retained["states_sha256"] = sha256(raw).hexdigest()
            (folder / "report.json").write_bytes(_encode(retained))
            with counts_retry_evidence([], "next", "first", retained, folder, stage="READMISSION"):
                raise RuntimeError("failed readmission")
    prefix = caught.value.capacity_best_prefix
    assert prefix["completed_depth"] == 2 and prefix["archive_completed_through_depth"] == 1
    assert prefix["graph_digest"] == RING.digest() and prefix["output"] == str(out)
    report = json.loads((out / "report.json").read_bytes())
    assert report["native_traversal_coordinates"]["result_contract"] == "STATE_ARCHIVE"
    assert report["state_archive"]["manifest_sha256"] == prefix["archive_manifest_sha256"]
    assert list(iter_archived_states(out, report["state_archive"], 1)) == [tuple(RING.successor(RING.start, 1))]


@pytest.mark.parametrize("graph", [
    RING,
    GraphDefinition.matrix(2, 2, [([1, 1, 0, 1], 6)], [0, 1, 1, 1]),
    GraphDefinition.matrix(2, 2, [([1, 2, 0, 1], 6)], [0, 1, 1, 2]),
    GraphDefinition.matrix(2, 3, [([1, 1, 0, 1], 5)], [1, 0, 1, 0, 1, 1]),
    GraphDefinition.matrix(2, 2, [([1, 1, 0, 1], 5)], [1, 0, 0, 1]),
    GraphDefinition.matrix(2, 4, [([1, 1, 0, 1], 5), ([1, 0, 1, 1], 5)], [1, 3, 0, 2, 0, 0, 1, 1]),
    GraphDefinition.matrix(1, 2, [([-1], 0)], [1, I64_MIN]),
    GraphDefinition.matrix(2, 2, [([0, 1, 1, 0], 6)], [1, 1, 2, 2]),
])
def test_every_public_layer_and_physical_rank_bytes_after_rename(tmp_path, graph):
    before, out = tmp_path / "pending", tmp_path / "published"
    before.mkdir()
    native, report = _publish(before, graph)
    before.rename(out)
    archive = report["state_archive"]
    assert native.state_elements < graph.state_elements
    for depth, expected in enumerate(graph.exact_layers(256)):
        assert sorted(iter_archived_states(out, archive, depth)) == list(map(tuple, expected))
    ranks = archive["storage"]["ranks"]
    assert sum(r["states"]["bytes"] for r in ranks) == 8 * native.state_elements * archive["rows"]
    assert completed_archive_rank_bytes(graph, out, report) == [
        r["states"]["bytes"] + r["layers"]["bytes"] + archive_finalization_reserve(native.state_elements)
        for r in ranks]
    with pytest.raises(ValueError, match="PROFILE_EVIDENCE_ARCHIVE_INCOMPLETE"):
        _archive_witness(out, graph, report)


@pytest.mark.parametrize("failed", [0, 2])
def test_disk_stop_keeps_only_the_sealed_prefix(tmp_path, failed):
    _, report = _publish(tmp_path, failed=failed)
    archive = report["state_archive"]
    assert archive["layer_sizes"] == report["layer_sizes"][:-1]
    assert archive["completed_through_depth"] == (failed-1 if failed else None)
    assert completed_archive_rank_bytes(RING, tmp_path, report) is None
    if failed:
        assert list(iter_archived_states(tmp_path, archive, 0)) == [tuple(RING.start)]
    with pytest.raises(IndexError, match="STATE_ARCHIVE_DEPTH_UNAVAILABLE"):
        list(iter_archived_states(tmp_path, archive, failed))


@pytest.mark.parametrize("fault", ["native_digest", "rank_order", "locator", "width"])
def test_wrap_rejects_invalid_physical_generation(tmp_path, fault):
    native, report, proof = _native_run(tmp_path)
    saved = report["state_archive"]
    if fault == "locator":
        (tmp_path / "state-archive.json").write_bytes(b"{}")
    elif fault == "native_digest":
        report["graph_digest"] = RING.digest()
    else:
        if fault == "rank_order":
            saved["ranks"].reverse()
        else:
            saved["state_width"] = RING.state_elements
        _rewrite_locator(tmp_path, saved)
    with pytest.raises(RuntimeError, match="STATE_ARCHIVE_"):
        wrap_projected_archive(tmp_path, RING, native, report, proof)


@pytest.mark.parametrize("fault", ["proof", "storage", "public", "graph", "payload"])
def test_stream_verifies_both_locators_graph_and_native_layer(tmp_path, fault):
    _, report = _publish(tmp_path)
    archive = report["state_archive"]
    if fault == "public":
        (tmp_path / archive["manifest"]).write_bytes(b"{}")
    elif fault == "graph":
        data = RING.to_dict()
        data["start"][-1] = 4
        (tmp_path / "graph.json").write_bytes(_encode(data))
    elif fault == "payload":
        binary = tmp_path / "rank-1" / "states-all" / "states.bin"
        data = bytearray(binary.read_bytes())
        data[-16] = 3  # valid residue, wrong SHA-256
        binary.write_bytes(data)
    else:
        if fault == "proof":
            archive["coordinates"]["coefficients"][0][-1] = 4
        else:
            archive["storage"]["manifest_sha256"] = "0" * 64
        _rewrite_locator(tmp_path, archive)
    with pytest.raises(RuntimeError, match="STATE_ARCHIVE_"):
        list(iter_archived_states(tmp_path, archive, 3))


def test_unequal_cover_checks_every_fibre_and_replays_without_discovery(tmp_path, monkeypatch):
    import multigpubfs.synchronized_coordinates as sync
    from multigpubfs.path_coordinates import compile_native_path_coordinates

    # A certified projection from a six-position action to a three-position
    # one. An internal fibre swap and a repeated generator remain distinct.
    rotate = [1, 2, 3, 4, 5, 0, 7, 8, 6]
    graph = GraphDefinition.permutation([rotate, [3, 1, 2, 0, 4, 5, 6, 7, 8], rotate],
                                        [0, 1, 2, 3, 4, 5, -4, -5, -6])
    native, report = _publish(tmp_path, graph)
    archive = report["state_archive"]
    proof = archive["coordinates"]
    assert proof["schema"] == 4 and native.state_elements == 6
    assert native.generator_names == graph.generator_names
    opts = dict(deadline=None, byte_planes=False, bidirectional=True)
    goal = graph.successor(graph.start, 0)
    assert compile_native_path_coordinates(graph, [goal], **opts)[0].digest() == native.digest()
    conflict = list(goal)
    conflict[3] = conflict[1]  # only a non-first preimage disagrees
    assert compile_native_path_coordinates(graph, [goal, conflict], **opts)[2] is None

    def no_discovery(*args, **kwargs):
        raise AssertionError("archive decoder repeated the search")

    monkeypatch.setattr(sync, "compile_synchronized", no_discovery)
    for depth, layer in enumerate(graph.exact_layers(256)):
        assert sorted(iter_archived_states(tmp_path, archive, depth)) == sorted(map(tuple, layer))
    # A permutation of target colours still reconstructs the seed after
    # changing its table, but does not intertwine labelled transitions.
    copy = proof["copies"][0]
    swap = {6: 7, 7: 6, 8: 8}
    copy["positions"] = [swap[i] for i in copy["positions"]]
    copy["labels"] = sorted([j, graph.start[i]] for j, i in zip(copy["sources"], copy["positions"]))
    assert sync.restore_synchronized(native.start, proof) == graph.start
    _rewrite_locator(tmp_path, archive)
    with pytest.raises(RuntimeError, match="STATE_ARCHIVE_COLUMN_CERTIFICATE"):
        list(iter_archived_states(tmp_path, archive, 0))
