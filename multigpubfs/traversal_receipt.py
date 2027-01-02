"""Validate and merge exact traversal results from local or external ranks."""

from contextlib import nullcontext
import errno
import hashlib
import json
import os
from pathlib import Path
from shutil import disk_usage
import struct
import tempfile


_ARCHIVE = "state-archive.json"
_RANK_MANIFEST = "states-all/manifest.json"
_STATE_ENCODING = "signed_int64_le_vectors"
_COLUMN_ENCODING = "matrix_columns_i64_le_v1"
_ORBIT_ENCODING = "unitriangular_orbit_i64_le_v1"
_ROOT_MODULE_ENCODING = "matrix_root_module_i64_le_v1"
_SCHREIER_ENCODING = "schreier_product_i64_le_v1"
_SYNC_ENCODING = "synchronized_permutation_i64_le_v1"
_RANK_FILES = {"states": "states.bin", "layers": "layers.jsonl"}
_STATUSES = ("COMPLETE", "INCOMPLETE")
_CHUNK_BYTES = 128 * 1024
_JSON_ENCODER = json.JSONEncoder(sort_keys=True, separators=(",", ":"))


def _digest(value):
    return (isinstance(value, str) and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def _count(value):
    return type(value) is int and 0 <= value < 1 << 64


def _rank_manifest_fields(descriptor):
    return {key: value for key, value in descriptor.items()
            if key not in ("manifest", "manifest_sha256", "path", "hostname")}


def _validate_rank_archive(rank):
    if (not isinstance(rank, dict) or type(rank.get("schema")) is not int or rank["schema"] != 1
            or rank.get("manifest") != _RANK_MANIFEST or not _digest(rank.get("manifest_sha256"))
            or not isinstance(rank.get("path"), str) or not rank["path"]
            or ("hostname" in rank and (not isinstance(rank["hostname"], str) or not rank["hostname"]))
            or rank.get("state_encoding") != _STATE_ENCODING
            or not isinstance(rank.get("graph_digest"), str) or not rank["graph_digest"]
            or not _count(rank.get("rank")) or not _count(rank.get("world"))
            or not 0 <= rank["rank"] < rank["world"] <= 128
            or not _count(rank.get("state_width")) or not 1 <= rank["state_width"] < 1 << 32
            or rank.get("archive_status") not in _STATUSES
            or not _count(rank.get("rows"))
            or "completed_through_depth" not in rank
            or (rank["completed_through_depth"] is not None and not _count(rank["completed_through_depth"]))):
        raise RuntimeError("STATE_ARCHIVE_RANK_MANIFEST_IDENTITY")
    for key, filename in _RANK_FILES.items():
        part = rank.get(key)
        if (not isinstance(part, dict) or part.get("file") != filename
                or not _count(part.get("bytes")) or not _digest(part.get("sha256"))):
            raise RuntimeError("STATE_ARCHIVE_RANK_PAYLOAD_METADATA")
    if rank["states"]["bytes"] != rank["rows"] * rank["state_width"] * 8:
        raise RuntimeError("STATE_ARCHIVE_RANK_BYTE_COUNT")
    if rank["completed_through_depth"] is None and (rank["rows"] or rank["layers"]["bytes"]):
        raise RuntimeError("STATE_ARCHIVE_EMPTY_PREFIX_PAYLOAD")


def _verify_rank_manifest(path, rank):
    if path.name != "manifest.json":
        raise RuntimeError("STATE_ARCHIVE_RANK_MANIFEST_NAME")
    with path.open("rb") as stream:
        raw = stream.read(16_385)
    if len(raw) > 16_384 or hashlib.sha256(raw).hexdigest() != rank["manifest_sha256"]:
        raise RuntimeError("STATE_ARCHIVE_RANK_MANIFEST_DIGEST")
    if json.loads(raw) != _rank_manifest_fields(rank):
        raise RuntimeError("STATE_ARCHIVE_RANK_MANIFEST_CONTENT")


def read_rank_state_archive(rank_output, native_report, *, disk_budget=None):
    """Bind a native rank archive to the fixed manifest before exchanging receipts."""
    path = Path(rank_output).resolve() / _RANK_MANIFEST
    native = native_report.get("state_archive")
    if not isinstance(native, dict):
        raise RuntimeError("STATE_ARCHIVE_RANK_RECEIPT_MISSING")
    rank = dict(native, path=str(path))
    _validate_rank_archive(rank)
    for field in ("rank", "world", "graph_digest"):
        if rank[field] != native_report[field]:
            raise RuntimeError("STATE_ARCHIVE_RANK_RECEIPT_SCOPE")
    plan = native_report.get("plan", {})
    width = plan.get("elements", rank["state_width"])
    resident = plan.get("resident_state")
    if resident is not None:
        from .affine_packed import validate_certificate, reduced_route_labels, wide_key_geometry, PACKED_SEPARATE_PAYLOAD

        certificate = native_report.get("segment_memory", {}).get("affine_packed")
        if not validate_certificate(certificate):
            raise RuntimeError("STATE_ARCHIVE_RANK_RECEIPT_WIDTH")
        source_width, key_bytes = certificate.get("original_elements"), certificate.get("key_bytes")
        expected = dict(codec="affine-packed-v1", source_elements=source_width,
                        key_bytes=key_bytes, program_digest=certificate["program_digest"])
        if isinstance(resident,dict) and "route_labels" in resident:
            labels=resident["route_labels"]
            if (not isinstance(labels,list) or any(type(v) is not int for v in labels)
                    or labels!=reduced_route_labels(certificate["move_linear"],certificate["move_deltas"])
                    or len(labels)==len(certificate["original_generators"])):
                raise RuntimeError("STATE_ARCHIVE_RANK_RECEIPT_WIDTH")
            expected["route_labels"]=labels
        execution=native_report.get("segment_memory",{}).get("affine_packed_execution")
        if (not _count(source_width) or not 1 <= source_width < 1 << 32
                or not _count(key_bytes) or not (1<=key_bytes<=24 or wide_key_geometry(certificate)
                    and isinstance(execution,dict) and execution.get("route_payload")==PACKED_SEPARATE_PAYLOAD
                    and type(execution.get("route_payload_bytes")) is int and execution["route_payload_bytes"]==key_bytes
                    and execution.get("program_digest")==certificate["program_digest"])
                or type(plan.get("elements")) is not int or plan["elements"] != key_bytes
                or type(plan.get("state_bytes")) is not int or plan["state_bytes"] != 1
                or not isinstance(resident, dict)
                or any(type(resident.get(field)) is not int for field in ("source_elements", "key_bytes"))
                or resident != expected
                or certificate.get("source_graph_digest") != native_report["graph_digest"]):
            raise RuntimeError("STATE_ARCHIVE_RANK_RECEIPT_WIDTH")
        # Resident bytes address the exact hash key; archives always contain
        # decoded original signed-i64 states, as declared by the same program.
        width = source_width
    if type(width) is not int or width != rank["state_width"]:
        raise RuntimeError("STATE_ARCHIVE_RANK_RECEIPT_WIDTH")
    if rank["archive_status"] != native_report["status"]:
        raise RuntimeError("STATE_ARCHIVE_RANK_RECEIPT_STATUS")
    if disk_budget is not None:
        from .host_memory import archive_finalization_reserve

        budget = int(disk_budget)
        observed = native_report.get("segment_memory", {}).get("state_archive_disk_budget_bytes")
        used = rank["states"]["bytes"] + rank["layers"]["bytes"] + archive_finalization_reserve(rank["state_width"])
        if type(observed) is not int or observed != budget or used > budget:
            raise RuntimeError("STATE_ARCHIVE_RANK_DISK_BUDGET_MISMATCH")
    _verify_rank_manifest(path, rank)
    return rank


def _archive_prefix(report, archived_depth):
    sizes = report.get("layer_sizes")
    if (not isinstance(sizes, list) or not sizes or any(not _count(size) for size in sizes)
            or report.get("status") not in _STATUSES):
        raise RuntimeError("STATE_ARCHIVE_TRAVERSAL_SCOPE")
    end = len(sizes)
    failed_depth = report.get("state_archive_failed_depth")
    if failed_depth is not None:
        if (report["status"] != "INCOMPLETE" or report.get("reason") != "STATE_ARCHIVE_DISK_BUDGET"
                or not _count(failed_depth) or failed_depth != end - 1):
            raise RuntimeError("STATE_ARCHIVE_TRAVERSAL_PREFIX")
        end = failed_depth
    elif report["status"] == "INCOMPLETE" and report.get("reason") == "STATE_ARCHIVE_LAYER":
        end -= 1
    if archived_depth != (end - 1 if end else None):
        raise RuntimeError("STATE_ARCHIVE_TRAVERSAL_PREFIX")
    return sizes[:end]


def _agreed_archive_failed_depth(reports):
    depth = reports[0].get("state_archive_failed_depth")
    for report in reports:
        other = report.get("state_archive_failed_depth")
        if other != depth or (other is not None and not _count(other)):
            raise RuntimeError("STATE_ARCHIVE_FAILED_DEPTH_RANK_MISMATCH")
    return depth


def write_analytic_state_archive(output, graph, orbit, sizes, deadline, *,
                                 count_complete, sample_limit, disk_budget=None):
    """Stream complete layers using the same index and locator as native ranks."""
    from time import perf_counter

    from .host_memory import archive_finalization_reserve

    manifest_path = output / _RANK_MANIFEST
    manifest_path.parent.mkdir()
    codec = struct.Struct(f"<{graph.state_elements}q")
    # Some product codecs can emit the archive's exact int64 wire format
    # directly. Keep one commit, deadline and disk-budget path for both.
    factory = getattr(orbit, "packed_archive_reader", None)
    packed = factory() if factory is not None else None
    blocks = getattr(orbit, "archive_blocks", None)
    state_hash = hashlib.sha256()
    index_hash = hashlib.sha256()
    committed = rows = index_bytes = 0
    disk_limited = False
    # Leave room for both terminal samples and the archive/report metadata.
    metadata_reserve = archive_finalization_reserve(graph.state_elements)
    previous_small, current = [], []
    def write_all(stream, data):
        remaining = memoryview(data)
        while remaining:
            written = stream.write(remaining)
            if not written:
                raise OSError(errno.EIO, "STATE_ARCHIVE_SHORT_WRITE")
            remaining = remaining[written:]

    with (manifest_path.parent / _RANK_FILES["states"]).open("wb", buffering=0) as states, (
        manifest_path.parent / _RANK_FILES["layers"]
    ).open("wb", buffering=0) as index:
        for depth, expected in enumerate(sizes):
            offset = rows * codec.size
            entry = {"depth": depth, "rows": expected, "byte_offset": offset,
                     "bytes": expected * codec.size, "sha256": ""}
            # The remaining bytes are the 64 ASCII hex digits and newline.
            next_index_bytes = len(_JSON_ENCODER.encode(entry)) + 65
            next_layer_bytes = entry["bytes"] + next_index_bytes + metadata_reserve
            free_bytes = disk_usage(manifest_path.parent).free
            if ((disk_budget is not None and offset + index_bytes + next_layer_bytes > disk_budget)
                    or free_bytes < next_layer_bytes):
                if depth == 0 and free_bytes < metadata_reserve:
                    raise OSError("STATE_ARCHIVE_DISK_BUDGET")
                disk_limited = True
                break
            layer_hash = hashlib.sha256()
            pending_hash = state_hash.copy()
            count = 0
            sample = []
            chunk = bytearray()
            line = None

            def flush_chunk():
                if chunk:
                    write_all(states, chunk)
                    layer_hash.update(chunk)
                    pending_hash.update(chunk)
                    chunk.clear()

            try:
                source = (blocks(depth) if blocks is not None else
                          packed(depth) if packed is not None else orbit.iter_layer_states(depth))
                for state in source:
                    if count == expected:
                        raise RuntimeError("ANALYTIC_STATE_ARCHIVE_LAYER_COUNT")
                    if depth and deadline is not None and perf_counter() >= deadline:
                        break
                    block = state if blocks is not None or packed is not None else codec.pack(*state)
                    rows_in_block, tail = divmod(len(block), codec.size)
                    if tail or not rows_in_block or (blocks is None and rows_in_block != 1):
                        raise RuntimeError("ANALYTIC_STATE_ARCHIVE_ROW_WIDTH")
                    if count + rows_in_block > expected:
                        raise RuntimeError("ANALYTIC_STATE_ARCHIVE_LAYER_COUNT")
                    if count < sample_limit:
                        if blocks is None:
                            sample.append(list(codec.unpack(block) if packed is not None else state))
                        else:
                            sample.extend(list(codec.unpack_from(block, i*codec.size))
                                          for i in range(min(rows_in_block, sample_limit-count)))
                    chunk.extend(block)
                    if len(chunk) >= _CHUNK_BYTES:
                        flush_chunk()
                    count += rows_in_block
                else:
                    if count != expected:
                        raise RuntimeError("ANALYTIC_STATE_ARCHIVE_LAYER_COUNT")
                    flush_chunk()
                    entry["sha256"] = layer_hash.hexdigest()
                    line = (_JSON_ENCODER.encode(entry) + "\n").encode("utf-8")
                    write_all(index, line)
                    # Delayed allocation can report a disk or quota error here,
                    # after both writes succeeded. Accept only durable layers.
                    os.fsync(states.fileno())
                    os.fsync(index.fileno())
            except OSError as error:
                if error.errno not in {errno.ENOSPC, errno.EDQUOT}:
                    raise
                disk_limited = True
            if disk_limited or line is None:
                states.truncate(offset)
                index.truncate(index_bytes)
                os.fsync(states.fileno())
                os.fsync(index.fileno())
                break
            index_hash.update(line)
            index_bytes += len(line)
            rows += count
            committed += 1
            previous_small = current if len(current) < sample_limit else []
            current = sample
            state_hash = pending_hash
    manifest = {
        "schema": 1, "rank": 0, "world": 1,
        "graph_digest": graph.digest(), "state_width": graph.state_elements,
        "state_encoding": _STATE_ENCODING,
        "archive_status": "COMPLETE" if count_complete and committed == len(sizes) else "INCOMPLETE",
        "completed_through_depth": committed - 1 if committed else None, "rows": rows,
        "states": {"file": _RANK_FILES["states"], "bytes": rows * codec.size,
                   "sha256": state_hash.hexdigest()},
        "layers": {"file": _RANK_FILES["layers"], "bytes": index_bytes,
                   "sha256": index_hash.hexdigest()},
    }
    raw = _JSON_ENCODER.encode(manifest).encode("utf-8")
    temporary = manifest_path.with_suffix(".tmp")
    with temporary.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(manifest_path)
    receipt = dict(manifest, manifest=_RANK_MANIFEST, path=str(manifest_path.resolve()),
                   manifest_sha256=hashlib.sha256(raw).hexdigest())
    return receipt, current, previous_small, disk_limited


def _agreed_archive_rank(aggregate_report, rank_archives):
    world = aggregate_report.get("world")
    if not _count(world) or not 1 <= world <= 128 or len(rank_archives) != world:
        raise RuntimeError("STATE_ARCHIVE_WORLD_MISMATCH")
    for rank in rank_archives:
        _validate_rank_archive(rank)
    first = rank_archives[0]
    fields = ("state_width", "state_encoding", "completed_through_depth", "archive_status")
    for rank, item in enumerate(rank_archives):
        if (item["rank"] != rank or item["world"] != world
                or item["graph_digest"] != aggregate_report.get("graph_digest")
                or item["archive_status"] != aggregate_report.get("status")
                or any(item[key] != first[key] for key in fields)):
            raise RuntimeError("STATE_ARCHIVE_RANK_CONSENSUS")
        location = Path(item["path"])
        if not location.is_absolute():
            raise RuntimeError("STATE_ARCHIVE_RANK_LOCATION")
    return first


def validate_state_archive_prefix(aggregate_report, rank_archives):
    """Check that rank manifests cover the traversal's committed prefix."""
    first = _agreed_archive_rank(aggregate_report, rank_archives)
    sizes = _archive_prefix(aggregate_report, first["completed_through_depth"])
    rows = sum(sizes)
    if sum(item["rows"] for item in rank_archives) != rows:
        raise RuntimeError("STATE_ARCHIVE_TOTAL_ROW_COUNT")
    return sizes


def completed_archive_rank_bytes(graph, output, report):
    """Footprint of each checked, complete rank export, including writer reserve."""
    from .host_memory import archive_finalization_reserve

    archive = report.get("state_archive")
    if (report.get("status") != "COMPLETE" or not isinstance(archive, dict)
            or archive.get("archive_status") != "COMPLETE"
            or archive.get("state_width") != graph.state_elements
            or archive.get("layer_sizes") != report.get("layer_sizes")):
        return None
    try:
        output = Path(output)
        # Workers already checked their manifests. Absolute remote paths
        # must never be opened or resolved against the coordinator's mounts.
        if archive.get("schema") == 2:
            if report.get("graph_digest") != graph.digest() or report.get("world") != archive.get("world"):
                return None
            manifest = _verified_locator(output, archive)
            graph = _column_graph(graph, manifest)
            archive = manifest["storage"]
            native_report = dict(report, graph_digest=graph.digest(), state_archive=archive)
            ranks = _checked_column_ranks(output, archive, native_report)
        else:
            ranks = _physical_ranks(output, archive)
            if (validate_state_archive_prefix(report, ranks) != archive["layer_sizes"]
                    or any(row["state_width"] != graph.state_elements for row in ranks)):
                return None
        return [row["states"]["bytes"] + row["layers"]["bytes"]
                + archive_finalization_reserve(graph.state_elements) for row in ranks]
    except (KeyError, TypeError, ValueError, RuntimeError, OSError):
        return None


def write_state_archive(output, aggregate_report, rank_archives):
    """Publish a compact global locator for already verified rank manifests."""
    output = Path(output).resolve()
    sizes = validate_state_archive_prefix(aggregate_report, rank_archives)
    world = aggregate_report["world"]
    first = rank_archives[0]
    fields = ("state_width", "state_encoding", "completed_through_depth", "archive_status")
    ranks = []
    for item in rank_archives:
        location = Path(item["path"])
        relative = location.relative_to(output).as_posix() if location.is_relative_to(output) else str(location)
        ranks.append(dict(item, path=relative))
    manifest = {"schema": 1, "world": world, "graph_digest": first["graph_digest"],
                **{field: first[field] for field in fields},
                "layer_sizes": sizes, "rows": sum(sizes), "ranks": ranks}
    digest = hashlib.sha256()
    stream = tempfile.NamedTemporaryFile(dir=output, prefix=f".{_ARCHIVE}.", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            for piece in _JSON_ENCODER.iterencode(manifest):
                block = piece.encode("utf-8")
                stream.write(block)
                digest.update(block)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(output / _ARCHIVE)
    finally:
        temporary.unlink(missing_ok=True)
    aggregate_report["state_archive"] = dict(
        manifest, manifest=_ARCHIVE, manifest_sha256=digest.hexdigest())
    return aggregate_report["state_archive"]


def _iter_rank_index(path, rank):
    """Consume to exhaustion before publishing anything. Final checks bind the entire index."""
    index_meta = rank["layers"]
    stride = rank["state_width"] * 8
    digest = hashlib.sha256()
    index_bytes = row_offset = 0
    with (path.parent / index_meta["file"]).open("rb") as stream:
        for expected in range(rank["completed_through_depth"] + 1):
            line = stream.readline(1025)
            index_bytes += len(line)
            if len(line) > 1024 or not line.endswith(b"\n") or index_bytes > index_meta["bytes"]:
                raise RuntimeError("STATE_ARCHIVE_LAYER_INDEX_SIZE")
            entry = json.loads(line)
            if (not isinstance(entry, dict) or not _count(entry.get("depth")) or entry["depth"] != expected
                    or not _count(entry.get("rows")) or not _count(entry.get("byte_offset"))
                    or entry["byte_offset"] != row_offset * stride or not _count(entry.get("bytes"))
                    or entry["bytes"] != entry["rows"] * stride or not _digest(entry.get("sha256"))):
                raise RuntimeError("STATE_ARCHIVE_LAYER_INDEX_METADATA")
            row_offset += entry["rows"]
            if row_offset > rank["rows"]:
                raise RuntimeError("STATE_ARCHIVE_LAYER_INDEX_ROW_COUNT")
            digest.update(line)
            yield entry
        if stream.read(1) or row_offset != rank["rows"] or index_bytes != index_meta["bytes"]:
            raise RuntimeError("STATE_ARCHIVE_LAYER_INDEX_COVERAGE")
    if digest.hexdigest() != index_meta["sha256"]:
        raise RuntimeError("STATE_ARCHIVE_LAYER_INDEX_DIGEST")


def _read_rank_layer(path, rank, depth):
    selected = None
    for entry in _iter_rank_index(path, rank):
        if entry["depth"] == depth:
            selected = entry
    if selected is None:
        raise RuntimeError("STATE_ARCHIVE_LAYER_INDEX_MISSING_DEPTH")
    return selected


def _rank_location(output, location):
    path = Path(location)
    if path.is_absolute():
        return path
    if ".." in path.parts or path.drive or path.root:
        raise FileNotFoundError(location)
    return output / path


def _unavailable(rank):
    return FileNotFoundError(
        f"STATE_ARCHIVE_RANK_UNAVAILABLE rank={rank['rank']} "
        f"host={rank.get('hostname', 'local')} manifest={rank['path']}")


def _verified_locator(output, state_archive):
    """Bind a public locator to disk or an embedded native locator to its digest."""
    if not isinstance(state_archive, dict) or state_archive.get("manifest") != _ARCHIVE:
        raise RuntimeError("STATE_ARCHIVE_MANIFEST_IDENTITY")
    manifest = {key: value for key, value in state_archive.items() if key not in ("manifest", "manifest_sha256")}
    manifest_hash = hashlib.sha256()
    # For schema 2 the old schema 1 locator is embedded intact. Only the
    # outer locator occupies state-archive.json in the published directory.
    source = nullcontext() if output is None else (output / _ARCHIVE).open("rb")
    with source as stream:
        for piece in _JSON_ENCODER.iterencode(manifest):
            block = piece.encode("utf-8")
            if stream is not None and stream.read(len(block)) != block:
                raise RuntimeError("STATE_ARCHIVE_MANIFEST_DIGEST")
            manifest_hash.update(block)
        if stream is not None and stream.read(1):
            raise RuntimeError("STATE_ARCHIVE_MANIFEST_DIGEST")
    if manifest_hash.hexdigest() != state_archive.get("manifest_sha256"):
        raise RuntimeError("STATE_ARCHIVE_MANIFEST_DIGEST")
    return manifest


def _restore_orbit_plan(original, supplied):
    from .physical_coordinates import compile_projected_orbit_graph
    from .traversal_coordinates import _OrbitProof

    if isinstance(supplied, _OrbitProof):
        plan = supplied.plan
    else:
        sync = supplied.get("synchronized") if isinstance(supplied, dict) else None
        source = original
        if sync is not None:
            from .synchronized_coordinates import verified_synchronized_graph
            source = verified_synchronized_graph(original, sync)
            if source is None:
                raise RuntimeError("STATE_ARCHIVE_COLUMN_CERTIFICATE")
        plan = compile_projected_orbit_graph(source)
        if plan is not None and sync is not None:
            plan = plan.compose_synchronized(sync)
    if plan is None or plan.source_digest != original.digest():
        raise RuntimeError("STATE_ARCHIVE_COLUMN_CERTIFICATE")
    return plan


def _column_graph(original, manifest, *, decoders=None):
    """Certify the decoder once per layer, independent of the number of rows."""
    if manifest.get("state_encoding") == _ORBIT_ENCODING:
        from .traversal_coordinates import _OrbitProof
        plan = _restore_orbit_plan(original, manifest.get("coordinates"))
        native, proof, encoding = plan.graph, _OrbitProof(plan), _ORBIT_ENCODING
        if decoders is not None:
            decoders.append(lambda row: tuple(plan.decode(row)))
    elif manifest.get("state_encoding") == _SCHREIER_ENCODING:
        from .traversal_coordinates import _SchreierProof
        from .schreier_digits import restore_schreier_product_graph
        supplied=manifest.get("coordinates")
        plan=(supplied.plan if isinstance(supplied,_SchreierProof)
              else restore_schreier_product_graph(original,supplied))
        if plan is None or plan.source_digest!=original.digest():
            raise RuntimeError("STATE_ARCHIVE_COLUMN_CERTIFICATE")
        native,proof,encoding=plan.graph,_SchreierProof(plan),_SCHREIER_ENCODING
        if decoders is not None:decoders.append(lambda row:tuple(plan.decode(row)))
    elif manifest.get("state_encoding") == _ROOT_MODULE_ENCODING:
        from .root_module_coordinates import restore_root_module_graph
        from .affine_module_coordinates import restore_affine_module_graph
        from .tied_matrix_rows import restore_tied_matrix_graph
        from .finite_domain_coordinates import restore_finite_domain_graph
        from .rooted_crt_coordinates import restore_rooted_crt_graph
        from .rooted_flat_module import restore_rooted_flat_module
        from .permutation_binary_hull import restore_permutation_binary_hull
        from .traversal_coordinates import _ModuleProof

        supplied = manifest.get("coordinates")
        kind = supplied.get("kind") if isinstance(supplied, dict) else None
        restore = {"matrix-affine-module-v1":restore_affine_module_graph,
                   "matrix-tied-rows-v1":restore_tied_matrix_graph,
                   "matrix-finite-domain-v1":restore_finite_domain_graph,
                   "matrix-rooted-crt-v1":restore_rooted_crt_graph,
                   "matrix-rooted-flat-module-v1":restore_rooted_flat_module,
                   "permutation-rooted-binary-span-v1":restore_permutation_binary_hull,
                   "matrix-root-module-v1":restore_root_module_graph}.get(kind)
        plan = restore(original, supplied) if restore is not None else None
        if plan is None:
            raise RuntimeError("STATE_ARCHIVE_COLUMN_CERTIFICATE")
        native, proof, encoding = plan.graph, _ModuleProof(plan), _ROOT_MODULE_ENCODING
        if decoders is not None:
            decoders.append(lambda row: tuple(plan.decode(row)))
    elif original.action_kind == "permutation":
        from .synchronized_coordinates import verified_synchronized_graph

        # The locator carries the projection that actually wrote these bytes.
        # Validate that action directly, independent of current search policy.
        proof = manifest.get("coordinates")
        native = verified_synchronized_graph(original, proof)
        if native is None:
            raise RuntimeError("STATE_ARCHIVE_COLUMN_CERTIFICATE")
        encoding = _SYNC_ENCODING
    else:
        from .path_coordinates import compile_path_coordinates

        coordinates = manifest.get("coordinates")
        kind = coordinates.get("kind") if isinstance(coordinates, dict) else None
        affine = kind == "matrix_affine_columns"
        native, _, proof = compile_path_coordinates(
            original, (), omit_fixed=affine or kind in ("matrix_fixed_columns", "matrix_fixed_basis"),
            combine_fixed=affine or kind == "matrix_fixed_basis", affine_columns=affine)
        encoding = _COLUMN_ENCODING
    if (proof is None or type(manifest.get("schema")) is not int or manifest["schema"] != 2
            or manifest.get("state_encoding") != encoding or "ranks" in manifest
            or manifest.get("graph_digest") != original.digest()
            or not _count(manifest.get("state_width")) or manifest["state_width"] != original.state_elements
            or _JSON_ENCODER.encode(proof) != _JSON_ENCODER.encode(manifest.get("coordinates"))):
        raise RuntimeError("STATE_ARCHIVE_COLUMN_CERTIFICATE")
    storage = manifest.get("storage")
    _verified_locator(None, storage)
    fields = ("world", "archive_status", "rows", "completed_through_depth", "layer_sizes")
    if (type(storage.get("schema")) is not int or storage["schema"] != 1
            or storage.get("state_encoding") != _STATE_ENCODING
            or storage.get("graph_digest") != native.digest()
            or not _count(storage.get("state_width")) or storage["state_width"] != native.state_elements
            or not isinstance(storage.get("ranks"), list)
            or any(k not in manifest or k not in storage or _JSON_ENCODER.encode(manifest[k])
                   != _JSON_ENCODER.encode(storage[k]) for k in fields)):
        raise RuntimeError("STATE_ARCHIVE_COLUMN_STORAGE")
    return native


def _physical_ranks(output, storage):
    # Absolute remote locations stay opaque on the coordinator. Relative
    # paths are resolved only under the current (possibly renamed) output.
    return [dict(row, path=str(_rank_location(output, row["path"]).absolute())) for row in storage["ranks"]]


def _checked_column_ranks(output, storage, report=None):
    ranks = _physical_ranks(output, storage)
    scope = report if report is not None else dict(
        world=storage["world"], graph_digest=storage["graph_digest"], status=storage["archive_status"])
    first = _agreed_archive_rank(scope, ranks)
    sizes = storage["layer_sizes"]
    if (not isinstance(sizes, list) or any(not _count(n) or not n for n in sizes)
            or (sizes and sizes[0] != 1) or (not sizes and storage["archive_status"] != "INCOMPLETE")
            or not _count(storage["world"]) or storage["world"] != first["world"]
            or storage["archive_status"] != first["archive_status"]
            or storage["graph_digest"] != first["graph_digest"]
            or not _count(storage["rows"]) or sum(sizes) != storage["rows"]
            or sum(item["rows"] for item in ranks) != storage["rows"]
            or storage["state_width"] != first["state_width"]
            or storage["completed_through_depth"] is not None and not _count(storage["completed_through_depth"])
            or storage["completed_through_depth"] != first["completed_through_depth"]
            or storage["completed_through_depth"] != (len(sizes) - 1 if sizes else None)
            or report is not None and _archive_prefix(report, storage["completed_through_depth"]) != sizes):
        raise RuntimeError("STATE_ARCHIVE_COLUMN_PREFIX")
    return ranks


def wrap_projected_archive(output, original, native, report, proof):
    """Build a public locator without modifying any file or the native receipt."""
    output = Path(output).resolve()
    storage = report.get("state_archive")
    _verified_locator(output, storage)
    encoding = (_ORBIT_ENCODING if proof.get("kind") == "unitriangular-orbit-v1" else
                _SCHREIER_ENCODING if proof.get("kind") in ("schreier-product-v1","schreier-product-v2","schreier-product-v3","schreier-product-v4","schreier-product-v5","root-function-product-v1","localized-product-v1","triangular-product-v1","separable-dependency-v1","separable-dependency-v2","multi-separable-dependency-v1") else
                _ROOT_MODULE_ENCODING if proof.get("kind") in ("matrix-root-module-v1", "matrix-affine-module-v1", "matrix-tied-rows-v1","matrix-finite-domain-v1","matrix-rooted-crt-v1","matrix-rooted-flat-module-v1","permutation-rooted-binary-span-v1") else
                _SYNC_ENCODING if original.action_kind == "permutation" else _COLUMN_ENCODING)
    manifest = dict(schema=2, graph_digest=original.digest(), state_width=original.state_elements,
                    state_encoding=encoding, coordinates=proof, storage=storage)
    for field in ("world", "archive_status", "rows", "completed_through_depth", "layer_sizes"):
        manifest[field] = storage.get(field)
    projected = _column_graph(original, manifest)
    if projected.to_dict() != native.to_dict() or report.get("graph_digest") != native.digest():
        raise RuntimeError("STATE_ARCHIVE_COLUMN_GRAPH")
    _checked_column_ranks(output, storage, report)
    for row in storage["ranks"]:
        if not Path(row["path"]).is_absolute():
            _verify_rank_manifest(_rank_location(output, row["path"]), row)
    raw = _JSON_ENCODER.encode(manifest).encode("utf-8")
    return dict(json.loads(raw), manifest=_ARCHIVE, manifest_sha256=hashlib.sha256(raw).hexdigest()), raw


def _column_decoder(proof):
    """Lower the certified column map once, keeping one physical row live."""
    from .graph_definition import wrap_i64

    if proof["kind"] == "synchronized_permutation":
        from .synchronized_coordinates import restore_synchronized

        return lambda row: tuple(restore_synchronized(row, proof))

    if proof["kind"] == "matrix_affine_columns":
        base = _column_decoder(dict(proof, kind="matrix_ring_columns"))
        offset, modulus = tuple(proof["offset"]), proof["modulo"]
        if modulus:
            return lambda row: tuple((x+k) % modulus for x, k in zip(base(row), offset, strict=True))
        return lambda row: tuple(wrap_i64(x+k) for x, k in zip(base(row), offset, strict=True))
    if proof["kind"] == "matrix_fixed_basis":
        insert = _column_decoder(proof["insert_constants"])
        expand = _column_decoder(proof["expand_basis"])
        return lambda row: expand(insert(row))
    width = proof["native_columns"]
    if proof["kind"] == "matrix_fixed_columns":
        constants = proof["fixed_columns"]
        layout = tuple((i * width + j, None) if j >= 0 else (None, constants[-1-j][i])
                       for i in range(proof["rows"]) for j in proof["column_map"])
        return lambda row: tuple(row[j] if j is not None else x for j, x in layout)
    if proof["kind"] == "matrix_equal_columns":
        indices = tuple(i * width + j for i in range(proof["rows"]) for j in proof["column_map"])
        return lambda row: tuple(row[i] for i in indices)

    modulo = proof["prime"] if proof["kind"] == "matrix_dependent_columns" else proof["modulo"]
    coefficients = proof["coefficients"]
    if width == 1:
        factors = tuple(coefficients[0])

        def expand(row):
            if not modulo:
                return tuple(wrap_i64(x * c) for x in row for c in factors)
            if any(x < 0 or x >= modulo for x in row):
                raise RuntimeError("STATE_ARCHIVE_COLUMN_DOMAIN")
            return tuple(x * c % modulo for x in row for c in factors)
    else:
        terms = tuple(tuple((i, c) for i, c in enumerate(column) if c)
                      for column in zip(*coefficients, strict=True))
        bases = range(0, proof["native_state_elements"], width)

        def expand(row):
            if modulo and any(x < 0 or x >= modulo for x in row):
                raise RuntimeError("STATE_ARCHIVE_COLUMN_DOMAIN")
            values = (sum(row[base+i] * c for i, c in column) for base in bases for column in terms)
            return tuple(v % modulo for v in values) if modulo else tuple(map(wrap_i64, values))
    return expand


def iter_archived_states(output, state_archive, depth):
    """Stream exact signed tuples. Each rank's selected payload digest is checked on exhaustion."""
    if state_archive is None:
        raise RuntimeError("STATE_ARCHIVE_NOT_SAVED")
    if not _count(depth):
        raise ValueError("STATE_ARCHIVE_INVALID_DEPTH")
    output, manifest, decoder, seed = _archive_context(output, state_archive)
    last = manifest["completed_through_depth"]
    if last is None or depth > last:
        raise IndexError(f"STATE_ARCHIVE_DEPTH_UNAVAILABLE depth={depth} completed_through_depth={last}")

    layers = []
    for rank, binary, path in _archive_sources(output, manifest):
        try:
            layers.append((rank, binary, _read_rank_layer(path, rank, depth)))
        except FileNotFoundError as error:
            raise _unavailable(rank) from error
    yield from _layer_rows(manifest, depth, layers, decoder, seed)


def _archive_context(output, state_archive):
    seed = None
    output = Path(output).resolve()
    manifest = _verified_locator(output, state_archive)
    decoder = None
    if manifest.get("schema") == 2:
        from .graph_definition import GraphDefinition

        original = GraphDefinition.from_dict(json.loads((output / "graph.json").read_bytes()))
        decoders = []
        native = _column_graph(original, manifest, decoders=decoders)
        decoder = decoders[0] if decoders else _column_decoder(manifest["coordinates"])
        manifest = manifest["storage"]
        _checked_column_ranks(output, manifest)
        seed = tuple(native.start)
    elif manifest.get("schema") != 1 or manifest.get("state_encoding") != _STATE_ENCODING:
        raise RuntimeError("STATE_ARCHIVE_MANIFEST_IDENTITY")
    return output, manifest, decoder, seed


def _archive_sources(output, manifest):
    for rank in manifest["ranks"]:
        try:
            path = _rank_location(output, rank["path"])
            _verify_rank_manifest(path, rank)
            binary = path.parent / rank["states"]["file"]
            if binary.stat().st_size != rank["states"]["bytes"]:
                raise RuntimeError("STATE_ARCHIVE_STATE_PAYLOAD_SIZE")
        except FileNotFoundError as error:
            raise _unavailable(rank) from error
        yield rank, binary, path


def _summarize_archive(output, state_archive, summarize):
    """Keep one index cursor per rank. Only return after every final digest check."""
    from contextlib import ExitStack, closing

    output, manifest, decoder, seed = _archive_context(output, state_archive)
    summaries = []
    with ExitStack() as stack:
        sources = list(_archive_sources(output, manifest))
        indices = [stack.enter_context(closing(_iter_rank_index(path, rank)))
                   for rank, _, path in sources]
        for depth, *entries in zip(range(len(manifest["layer_sizes"])), *indices, strict=True):
            layers = [(rank, binary, entry)
                      for (rank, binary, _), entry in zip(sources, entries, strict=True)]
            rows = _layer_rows(manifest, depth, layers, decoder, seed)
            summaries.append(summarize(depth, rows))
            if next(rows, None) is not None:
                raise RuntimeError("STATE_ARCHIVE_INCOMPLETE_CONSUMER")
    return summaries


def _layer_rows(manifest, depth, layers, decoder, seed):
    if sum(item["rows"] for _, _, item in layers) != manifest["layer_sizes"][depth]:
        raise RuntimeError("STATE_ARCHIVE_GLOBAL_LAYER_ROW_COUNT")

    record = struct.Struct(f"<{manifest['state_width']}q")
    chunk_bytes = max(1, _CHUNK_BYTES // record.size) * record.size
    for rank, binary, layer in layers:
        digest = hashlib.sha256()
        try:
            with binary.open("rb") as stream:
                stream.seek(layer["byte_offset"])
                remaining = layer["bytes"]
                while remaining:
                    amount = min(remaining, chunk_bytes)
                    block = stream.read(amount)
                    if len(block) != amount:
                        raise RuntimeError("STATE_ARCHIVE_LAYER_PAYLOAD_TRUNCATED")
                    digest.update(block)
                    if decoder is None:
                        yield from record.iter_unpack(block)
                    else:
                        for row in record.iter_unpack(block):
                            if (row == seed) != (depth == 0):
                                raise RuntimeError("STATE_ARCHIVE_COLUMN_ROOT")
                            yield decoder(row)
                    remaining -= amount
        except FileNotFoundError as error:
            raise _unavailable(rank) from error
        if digest.hexdigest() != layer["sha256"]:
            raise RuntimeError("STATE_ARCHIVE_LAYER_PAYLOAD_DIGEST")


def read_terminal_evidence(directory, report):
    digest = report.get("terminal_states_sha256")
    if digest is None:
        return None
    with (directory / "terminal_states.json").open("rb") as stream:
        raw = stream.read((1 << 20) + 1)
    if len(raw) > 1 << 20 or hashlib.sha256(raw).hexdigest() != digest:
        raise RuntimeError("TERMINAL_EVIDENCE_DIGEST_MISMATCH")
    value = json.loads(raw)
    if (value.get("schema") != 1 or value.get("graph_digest") != report["graph_digest"]
            or value.get("depth") != len(report["layer_sizes"]) - 1):
        raise RuntimeError("TERMINAL_EVIDENCE_IDENTITY_MISMATCH")
    return value


def merge_terminal_evidence(report, rank_evidence):
    if all(part is None for part in rank_evidence):
        return None
    if (any(part is None for part in rank_evidence) or report["status"] != "COMPLETE"
            or report["reason"] != "FRONTIER_EXHAUSTED"):
        raise RuntimeError("TERMINAL_EVIDENCE_RANK_CONSENSUS_MISMATCH")
    sizes = report["layer_sizes"]
    value = {"schema": 1, "graph_digest": report["graph_digest"], "depth": len(sizes) - 1}
    for field, length in (("current", sizes[-1]), ("previous_small", sizes[-2] if len(sizes) > 1 else 0)):
        rows = [row for part in rank_evidence for row in part[field]]
        if len(rows) != length or len({tuple(row) for row in rows}) != length:
            raise RuntimeError("TERMINAL_EVIDENCE_LAYER_COVERAGE_MISMATCH")
        value[field] = rows
    text = json.dumps(value, separators=(",", ":"))
    report["terminal_states_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return text


def write_terminal_evidence(directory, text):
    if text is not None:
        temporary = directory / "terminal_states.json.tmp"
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(directory / "terminal_states.json")


def archive_commit_timestamps(reports, layer_count):
    return _rank_elapsed_envelope(reports, layer_count, "archive_layer_committed_seconds")


def _rank_elapsed_envelope(reports, layer_count, field):
    """Maximum cumulative elapsed time, with each rank using its own origin.

    This is not a synchronized host timestamp. The slowest rank may change
    between commits. Summing per-layer maxima would double count stalls.
    """
    series = [report.get(field) for report in reports]
    if not series or any(not isinstance(row, list) or len(row) != layer_count for row in series):
        return None
    from math import isfinite

    if any(any(type(value) not in (float, int) or value < 0 or not isfinite(value) for value in row)
           or any(a > b for a, b in zip(row, row[1:])) for row in series):
        return None
    return [max(values) for values in zip(*series)]


def merge_rank_traversal(reports, snapshots, config, *, error_prefix, segmented, bitmap,
                         sample_limit_field=False, require_admitted_cuts=False):
    devices = config["devices"]
    world = len(devices)
    plans = config["rank_plans"]
    if world == 0 or len(reports) != world or len(snapshots) != world or len(plans) != world:
        raise RuntimeError(f"{error_prefix}_RANK_GEOMETRY_MISMATCH")

    first = reports[0]
    seconds = first["layer_seconds"]
    for rank, (report, device, plan) in enumerate(zip(reports, devices, plans)):
        if (report["rank"] != rank or report["world"] != world
                or report["device"] != device or report["plan"] != plan):
            raise RuntimeError(f"{error_prefix}_RANK_GEOMETRY_MISMATCH")
        if (any(report[key] != first[key] for key in ("status", "reason", "layer_sizes"))
                or len(report["layer_seconds"]) != len(seconds)):
            raise RuntimeError(f"{error_prefix}_LAYER_CONSENSUS_MISMATCH")
    _agreed_archive_failed_depth(reports)

    current = [row for snapshot in snapshots for row in snapshot["current"]]
    previous = [row for snapshot in snapshots for row in snapshot["previous_small"]]
    if len(current) > 1000 or len(previous) >= 1000:
        raise RuntimeError(f"{error_prefix}_RETENTION_BOUND")
    states = {
        "schema": 2, "state_encoding": "signed_int64_vectors",
        "current": current, "previous_small": previous,
    }
    if sample_limit_field:
        states["current_sample_limit"] = 1000

    result = dict(first)
    result.pop("rank")
    result.pop("device")
    result.update(
        devices=devices,
        rank_plans=plans,
        owner_cuts=config.get("owner_cuts"),
        layer_seconds=[max(values) for values in zip(*(part["layer_seconds"] for part in reports))],
        bfs_seconds=max(part["bfs_seconds"] for part in reports),
        setup_seconds=max(part["setup_seconds"] for part in reports),
        states_sha256=hashlib.sha256(json.dumps(states).encode()).hexdigest(),
    )
    # Never pass rank zero's private clock to the joint selector. Incomplete
    # timing disables pace inference but does not invalidate exact counts.
    result.pop("layer_committed_seconds", None)
    elapsed = _rank_elapsed_envelope(reports, len(first["layer_sizes"]), "layer_committed_seconds")
    if elapsed and all(r["layer_committed_seconds"][-1] <= r["bfs_seconds"] for r in reports):
        result["layer_committed_seconds"] = elapsed
    archive_times = archive_commit_timestamps(reports, len(first["layer_sizes"]))
    if archive_times is None:
        result.pop("archive_layer_committed_seconds", None)
    else:
        result["archive_layer_committed_seconds"] = archive_times
    if segmented:
        memory = [dict(part["segment_memory"], rank=i, device=devices[i])
                  for i, part in enumerate(reports)]
        result["segment_memory_by_rank"] = memory
        result["segment_memory_scope"] = "rank 0 in segment_memory; see segment_memory_by_rank for all devices"
        if not bitmap:
            cuts = [part.get("admitted_owner_cuts") for part in memory]
            if require_admitted_cuts or any(value is not None for value in cuts):
                active = cuts[0]
                if (not isinstance(active, list) or len(active) != world + 1
                        or any(value != active for value in cuts)):
                    raise RuntimeError(f"{error_prefix}_SEGMENTED_OWNER_CUTS_MISMATCH")
                result["planned_owner_cuts"] = result["owner_cuts"]
                result["owner_cuts"] = active
    return result, states
