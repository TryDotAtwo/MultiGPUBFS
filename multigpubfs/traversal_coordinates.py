"""Lossless matrix columns for native counts traversals and retained prefixes."""

from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from . import host_memory
from .execution_cache import coordinate_scope
from .graph_definition import I64_MAX, I64_MIN
from .memory_admission import explicit_frontier_environment
from .path_coordinates import compile_path_coordinates, restore_path_state


def compile_traversal_coordinates(graph, *, preset, save_all_states=False, tune="auto",
                                  native_options=None, env=None, registry=None, deadline=None,
                                  output=None):
    """Lower before device planning. The coordinator alone publishes decoded rows."""
    env = os.environ if env is None else env
    if (preset != "maxmemory" or save_all_states or tune != "auto" or native_options
            or registry is not None or "MGBFS_PROFILE_REGISTRY" in env
            or explicit_frontier_environment(env)
            or any(k.startswith("MGBFS_DENSE_") for k in env)
            or "MGBFS_PROFILE_TERMINAL_EVIDENCE_DEPTH" in env
            or deadline is not None and monotonic() >= deadline
            or graph.action["kind"] != "matrix"):
        return graph, None
    native, _, proof = compile_path_coordinates(graph, (), deadline=deadline)
    if proof is None or deadline is not None and monotonic() >= deadline:
        return graph, None
    if output is not None:
        # The workers transfer compact vectors. Only the coordinator needs
        # space for the original-width public snapshots and graph definition.
        try:
            host_memory.admit(graph, output=output)
        except (host_memory.HostMemoryAdmissionError, host_memory.HostDiskAdmissionError):
            return graph, None
        if deadline is not None and monotonic() >= deadline:
            return graph, None
    return native, proof


def _decode_samples(original, native, proof, raw, sizes):
    snapshot = json.loads(raw)
    if (not isinstance(snapshot, dict) or snapshot.get("schema") != 2
            or snapshot.get("state_encoding") != "signed_int64_vectors"
            or any(snapshot.get(k, 1000) != 1000 for k in ("current_sample_limit", "current_sample_global_limit"))
            or not isinstance(sizes, (list, tuple)) or not sizes or sizes[0] != 1
            or any(type(size) is not int or size < 1 for size in sizes)):
        raise RuntimeError("TRAVERSAL_COORDINATES_SNAPSHOT")
    previous = sizes[-2] if len(sizes) > 1 and sizes[-2] < 1000 else 0
    width = proof["original_columns"]
    columns = proof["representative_columns"]
    seed, original_seed = native.start, original.start
    seen = set()
    for field, expected, depth in (("current", min(1000, sizes[-1]), len(sizes) - 1),
                                   ("previous_small", previous, len(sizes) - 2)):
        rows = snapshot.get(field)
        if not isinstance(rows, list) or len(rows) != expected:
            raise RuntimeError("TRAVERSAL_COORDINATES_SAMPLE_COUNT")
        decoded = []
        for row in rows:
            if (not isinstance(row, list) or len(row) != native.state_elements
                    or any(type(x) is not int or not I64_MIN <= x <= I64_MAX for x in row)
                    or tuple(row) in seen):
                raise RuntimeError("TRAVERSAL_COORDINATES_SAMPLE")
            seen.add(tuple(row))
            full = restore_path_state(row, proof)
            if (len(full) != original.state_elements
                    or [full[i + j] for i in range(0, len(full), width) for j in columns] != row
                    or depth == 0 and full != original_seed
                    or depth > 0 and row == seed):
                raise RuntimeError("TRAVERSAL_COORDINATES_ROUND_TRIP")
            decoded.append(full)
        snapshot[field] = decoded
    return json.dumps(snapshot, separators=(",", ":")).encode()


def _replace_files(output, payloads):
    """Stage every byte first. On a rename error restore the prior generation."""
    with TemporaryDirectory(prefix=".columns-", dir=output) as temp:
        staging = Path(temp)
        for name, data in payloads.items():
            (staging / name).write_bytes(data)
        changed = []
        try:
            for name in payloads:
                dest, previous = output / name, staging / (name + ".previous")
                if dest.exists():
                    dest.rename(previous)
                changed.append((dest, previous))
                (staging / name).replace(dest)
        except BaseException:
            for dest, previous in reversed(changed):
                if previous.exists():
                    previous.replace(dest)
                else:
                    dest.unlink(missing_ok=True)
            raise


def _restore(original, native, output, report, proof, *, persist_report):
    original_digest, native_digest = original.digest(), native.digest()
    original_action, native_action = original.action, native.action
    columns = proof.get("representative_columns")
    if (proof.get("original_graph_sha256") != original_digest or proof.get("native_graph_sha256") != native_digest
            or proof.get("original_state_elements") != original.state_elements
            or proof.get("native_state_elements") != native.state_elements
            or proof.get("rows") != original_action["rows"]
            or proof.get("original_columns") != original_action["cols"]
            or proof.get("native_columns") != native_action["cols"]
            or not isinstance(columns, list) or len(columns) != native_action["cols"]
            or any(type(c) is not int or not 0 <= c < original_action["cols"] for c in columns)
            or len(set(columns)) != len(columns)
            or native.state_elements >= original.state_elements
            or native_action != dict(original_action, cols=proof["native_columns"])
            or native.generator_names != original.generator_names
            or restore_path_state(native.start, proof) != original.start):
        raise RuntimeError("TRAVERSAL_COORDINATES_IDENTITY")
    if (report.get("graph_digest") != native_digest or report.get("status") not in ("COMPLETE", "INCOMPLETE")
            or report.get("state_archive") is not None or report.get("save_all_states")
            or report.get("terminal_states_sha256") is not None or report.get("path_targets") is not None
            or report.get("path_window") is not None or (output / "state-archive.json").exists()):
        raise RuntimeError("TRAVERSAL_COORDINATES_CONTRACT")
    graph_file = output / "graph.json"
    if graph_file.exists() and json.loads(graph_file.read_bytes()) not in (native.to_dict(), original.to_dict()):
        raise RuntimeError("TRAVERSAL_COORDINATES_GRAPH_FILE")
    raw = (output / "states.json").read_bytes()
    if sha256(raw).hexdigest() != report.get("states_sha256"):
        raise RuntimeError("TRAVERSAL_COORDINATES_CHECKSUM")
    states = _decode_samples(original, native, proof, raw, report.get("layer_sizes"))
    # Rank receipts, admission, pilot observations and capacity profiles keep
    # their native identities. Only the merged public artifact is expanded.
    evidence = dict(proof, native_states_sha256=report["states_sha256"], result_contract="LAYER_COUNTS")
    restored = dict(report, graph_digest=original_digest, states_sha256=sha256(states).hexdigest(),
                    native_traversal_coordinates=evidence)
    files = {"graph.json": original.to_json().encode(), "states.json": states}
    if persist_report:
        files["report.json"] = json.dumps(restored, separators=(",", ":")).encode()
    _replace_files(output, files)
    return restored


def restore_traversal_counts(original, native, output, report, coordinates):
    """The normal session finalizer writes the resulting report exactly once."""
    if coordinates is None:
        return report
    return _restore(original, native, Path(output), report, coordinates, persist_report=False)


def restore_capacity_prefix(original, native, output, error, coordinates):
    """A failed retry bypasses session finalization. Publish only the retained run."""
    prefix = getattr(error, "capacity_best_prefix", None)
    if coordinates is None or prefix is None:
        return
    output = Path(output).absolute()
    if prefix.get("output") != str(output) or prefix.get("graph_digest") != native.digest():
        raise RuntimeError("TRAVERSAL_COORDINATES_PREFIX_IDENTITY")
    report = json.loads((output / "report.json").read_bytes())
    sizes = report.get("layer_sizes")
    if (report.get("status") != "INCOMPLETE" or not sizes or sizes != prefix.get("layer_sizes")
            or len(sizes) - 1 != prefix.get("completed_depth")
            or report.get("states_sha256") != prefix.get("states_sha256")):
        raise RuntimeError("TRAVERSAL_COORDINATES_PREFIX_MISMATCH")
    restored = _restore(original, native, output, report, coordinates, persist_report=True)
    error.capacity_best_prefix = dict(
        prefix, graph_digest=restored["graph_digest"], states_sha256=restored["states_sha256"],
        native_traversal_coordinates=restored["native_traversal_coordinates"],
    )


@contextmanager
def projected_output(original, native, output, proof):
    """Publish only original-coordinate snapshots, including retained stops."""
    output.parent.mkdir(parents=True, exist_ok=True)
    token = coordinate_scope.set((proof["schema"], proof["kind"], proof["original_graph_sha256"]))
    try:
        with TemporaryDirectory(prefix=".mgbfs-counts-", dir=output.parent) as root:
            pending = Path(root) / "result"

            def publish():
                if output.exists():
                    raise FileExistsError(output)
                pending.rename(output)

            try:
                yield pending
            except Exception as error:
                if getattr(error, "capacity_best_prefix", None) is not None:
                    try:
                        restore_capacity_prefix(original, native, pending, error, proof)
                        publish()
                        error.capacity_best_prefix["output"] = str(output)
                    except Exception as cause:
                        error.capacity_best_prefix = None
                        error.capacity_prefix_restore_error = str(cause)
                raise
            else:
                publish()
    finally:
        coordinate_scope.reset(token)
