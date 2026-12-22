"""Publish a checked archive pilot once, with the coordinator visible last."""

from copy import deepcopy
import errno
from hashlib import sha256
import json
import os
from pathlib import Path
import struct

from .execution_selection import _seconds, confirms_execution
from .production_selection import NativeSelectionError
from .traversal_receipt import (
    _ARCHIVE, _CHUNK_BYTES, _JSON_ENCODER, _RANK_MANIFEST, _checked_column_ranks, _digest,
    _iter_rank_index, _verify_rank_manifest,
)


def _publish_directory(source, target):
    """An existence check followed by POSIX rename could replace an empty directory."""
    if os.name == "nt":
        source.rename(target)
        return
    _rename_directory(source, target, exchange=False)


def _rename_directory(source, target, *, exchange):
    import ctypes

    rename = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    if rename is None:
        operation = "EXCHANGE" if exchange else "NOREPLACE"
        raise OSError(errno.ENOTSUP, f"ARCHIVE_ATOMIC_{operation}_UNAVAILABLE", str(target))
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    at_fdcwd, noreplace, swap = -100, 1, 2
    if rename(at_fdcwd, os.fsencode(source), at_fdcwd, os.fsencode(target), swap if exchange else noreplace):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(target))


def _check_selection(graph, selection, preset, completed):
    from .distributed_launch import _recovered_counts_trial
    from .execution_selection import _EXTERNAL_ARCHIVE_RECOVERY

    report = completed["report"]
    recovery = selection.get("final_round_skipped") == _EXTERNAL_ARCHIVE_RECOVERY
    if recovery:
        trial = _recovered_counts_trial(selection, completed, archive=True)
        if preset != "maxmemory" or trial is None:
            raise NativeSelectionError(selection, "COMPLETED_PILOT_CONTRACT_MISMATCH")
    else:
        trial = (selection.get("attempts") or [{}])[0]
    # Never infer the public preset from the native reference. Both can
    # execute balanced_default, with different reasons for ending the pilot.
    checked = deepcopy(selection)
    quota = selection.get("status") == "ARCHIVE_QUOTA_PREFIX"
    if quota:
        attempts = selection.get("attempts") or ()
        trial = attempts[0] if len(attempts) == 1 else {}
        # confirms_execution checks the quota proof against the final merged
        # receipt below. Only the fresh reference owns this private generation.
        if (selection.get("scope") != "COMMITTED_PREFIX" or selection.get("speed_status") != "UNVERIFIED"
                or trial.get("candidate") != "balanced_default" or trial.get("scope") != "COMMITTED_PREFIX"
                or type(trial.get("external_trial")) is not int or trial["external_trial"] != 0
                or trial.get("reason") != "STATE_ARCHIVE_DISK_BUDGET" or trial.get("reused_full_pilot")
                or trial.get("comparison_excluded") or trial.get("layer_sizes") != report.get("layer_sizes")
                or trial.get("last_depth") != report.get("state_archive_failed_depth")):
            raise NativeSelectionError(selection, "EXTERNAL_ARCHIVE_PILOT_QUOTA_PREFIX")
    if (preset not in ("balanced", "maxmemory") or selection.get("completed_pilot_preset") != preset
            or (not quota and selection.get("status") != "SMALL_NATIVE_COMPLETE") or selection.get("reused")
            or (not recovery and (selection.get("selected") != "balanced_default"
                                  or type(selection.get("selected_external_trial")) is not int
                                  or selection["selected_external_trial"] != 0))
            or selection.get("pilot_result_contract") != "STATE_ARCHIVE"
            or selection.get("requested_result_contract") != "STATE_ARCHIVE"
            or not selection.get("selected_rank_geometry")
            or len(selection["selected_rank_geometry"]) != report.get("world")
            or report.get("graph_digest") != graph.digest() or not _digest(report.get("states_sha256"))
            or report.get("terminal_states_sha256") is not None
            or not confirms_execution(checked, report)
            or checked.get("production_geometry_confirmed") is not True
            or checked.get("production_archive_prefix_confirmed") is not True
            or trial.get("native_seconds") != _seconds(report.get("bfs_seconds"))
            or trial.get("rank_geometry") != selection["selected_rank_geometry"]):
        raise NativeSelectionError(selection, "COMPLETED_PILOT_CONTRACT_MISMATCH")


def _verify_local(graph, rank, output, staging, report):
    """Check the public locator against this rank's still-private immutable files."""
    archive = report.get("state_archive")
    world = report.get("world")
    if (type(world) is not int or not 2 <= world <= 128 or type(rank) is not int or not 0 <= rank < world
            or not isinstance(archive, dict) or archive.get("schema") != 1 or archive.get("manifest") != _ARCHIVE
            or archive.get("world") != world or archive.get("graph_digest") != report["graph_digest"]
            or archive.get("state_encoding") != "signed_int64_le_vectors"
            or archive.get("state_width") != graph.state_elements or report["layer_sizes"][0] != 1):
        raise RuntimeError("EXTERNAL_ARCHIVE_PILOT_SCOPE")
    # Physical rank manifests can cover one fewer layer than the terminal
    # sample on a quota stop. Validate the precise boundary before any rename.
    _checked_column_ranks(staging, archive, report)
    if (archive["ranks"][0]["path"] != f"rank-0/{_RANK_MANIFEST}"
            or any(not Path(item["path"]).is_absolute() for item in archive["ranks"][1:])):
        raise RuntimeError("EXTERNAL_ARCHIVE_PILOT_SCOPE")
    manifest = {k: v for k, v in archive.items() if k not in ("manifest", "manifest_sha256")}
    raw = _JSON_ENCODER.encode(manifest).encode()
    locator = staging / _ARCHIVE
    if (sha256(raw).hexdigest() != archive.get("manifest_sha256")
            or rank == 0 and (locator.is_symlink() or locator.read_bytes() != raw)):
        raise RuntimeError("EXTERNAL_ARCHIVE_PILOT_MANIFEST")
    item = archive["ranks"][rank]
    relative = Path(f"rank-{rank}") / _RANK_MANIFEST
    path = staging / relative
    if (rank and Path(item["path"]) != output / relative) or path.resolve() != path:
        raise RuntimeError("EXTERNAL_ARCHIVE_PILOT_LOCATION")
    _verify_rank_manifest(path, item)
    for part in ("states", "layers"):
        file = path.parent / item[part]["file"]
        if file.is_symlink() or file.stat().st_size != item[part]["bytes"]:
            raise RuntimeError("EXTERNAL_ARCHIVE_PILOT_PAYLOAD")
    empty = item["completed_through_depth"] is None
    if empty and (item["layers"]["bytes"] or item["layers"]["sha256"] != sha256(b"").hexdigest()):
        raise RuntimeError("EXTERNAL_ARCHIVE_PILOT_EMPTY_INDEX")
    rows = []
    digest = sha256()
    with (path.parent / item["states"]["file"]).open("rb") as data:
        for entry in (() if empty else _iter_rank_index(path, item)):
            if entry["depth"] == 0:
                expected = struct.pack(f"<{graph.state_elements}q", *graph.start) if entry["rows"] else b""
                if entry["rows"] > 1 or sha256(expected).hexdigest() != entry["sha256"]:
                    raise RuntimeError("EXTERNAL_ARCHIVE_PILOT_ROOT")
            rows.append(entry["rows"])
            remaining = entry["bytes"]
            layer = sha256()
            while remaining:
                chunk = data.read(min(remaining, _CHUNK_BYTES))
                if not chunk:
                    raise RuntimeError("EXTERNAL_ARCHIVE_PILOT_TRUNCATED")
                digest.update(chunk)
                layer.update(chunk)
                remaining -= len(chunk)
            if layer.hexdigest() != entry["sha256"]:
                raise RuntimeError("EXTERNAL_ARCHIVE_PILOT_LAYER_DIGEST")
        if data.read(1) or digest.hexdigest() != item["states"]["sha256"]:
            raise RuntimeError("EXTERNAL_ARCHIVE_PILOT_PAYLOAD")
    return rows


def _write_new(path, data):
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def publish_external_archive(graph, output, selection, completed, *, rank, preset, store, prefix):
    """A worker ACK certifies the final location of its checked files."""
    report = completed["report"]
    _check_selection(graph, selection, preset, completed)
    output = Path(output)
    output = output.parent.resolve() / output.name
    staging = Path(completed["staging"])
    if staging.is_symlink():
        raise RuntimeError("EXTERNAL_ARCHIVE_PILOT_LOCATION")
    staging = staging.resolve(strict=True)
    rows = _verify_local(graph, rank, output, staging, report)
    key = prefix + "external-archive-pilot/"
    # Bind the vote to one request, full locator, terminal samples and rank geometry.
    witness = [prefix, preset, report["state_archive"]["manifest_sha256"],
               report["states_sha256"], selection["selected_rank_geometry"],
               selection["selected"], selection["selected_external_trial"]]
    quota = selection["status"] == "ARCHIVE_QUOTA_PREFIX"
    if quota:
        witness.extend([selection["archive_quota_prefix"], report["layer_sizes"]])
    identity = sha256(_JSON_ENCODER.encode(witness).encode()).hexdigest()
    if rank:
        _publish_directory(staging, output)
        store.put(key + str(rank), dict(rank=rank, identity=identity, rows=rows))
    else:
        raw = completed["states_json"].encode()
        if sha256(raw).hexdigest() != report["states_sha256"]:
            raise NativeSelectionError(selection, "COMPLETED_PILOT_COUNTS_INVALID")
        for peer in range(1, report["world"]):
            ack = store.get(key + str(peer))
            if (not isinstance(ack, dict) or ack.get("identity") != identity
                    or type(ack.get("rank")) is not int or ack["rank"] != peer
                    or not isinstance(ack.get("rows"), list) or len(ack["rows"]) != len(rows)
                    or any(type(n) is not int or n < 0 for n in ack["rows"])):
                raise RuntimeError("EXTERNAL_ARCHIVE_PILOT_ACK_MISMATCH")
            rows = [a + b for a, b in zip(rows, ack["rows"], strict=True)]
        if rows != report["state_archive"]["layer_sizes"]:
            raise RuntimeError("EXTERNAL_ARCHIVE_PILOT_LAYER_COUNTS")
        _write_new(staging / "states.json", raw)
        _write_new(staging / "report.json", json.dumps(report, indent=2).encode())
        _publish_directory(staging, output)
    source = "QUOTA_LIMITED_EXTERNAL_ARCHIVE_PILOT" if quota else "COMPLETED_EXTERNAL_ARCHIVE_PILOT"
    selection.update(production_result_source=source,
                     speed_status="UNVERIFIED", production_performance_status="UNVERIFIED")
    return report
