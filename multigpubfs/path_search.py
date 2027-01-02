"""Exact nearest paths and bounded labeled walks on one or more local CUDA GPUs."""

from collections import Counter, deque
from contextlib import nullcontext, suppress
from dataclasses import dataclass
import errno
from functools import lru_cache
from hashlib import sha256
import json
import math
import operator
from pathlib import Path
import subprocess
from struct import Struct
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter

from .graph_definition import GraphDefinition, I64_MAX, _flatten, _normalize_graph
from .path_gpu import GpuLayers, Layer, SearchStopped as _Stopped, inverse_action
from .path_lineage import DiskLineage, DiskLinks, _Blocks
from .path_network import DistributedLayers, connect
from .specialized import match_lrx


_NATIVE_WINDOW_MAX_LENGTH = 0xffff_ffff
_PATH_ROW_GROUPS_PER_PART = 1024


def _path_part_names(count):
    for index in range(count):
        yield f"path-parts/part-{index:012d}.parquet"


@dataclass(frozen=True)
class PathSearchResult:
    graph: GraphDefinition
    output: Path
    report: dict

    @property
    def status(self):
        return self.report["status"]

    def iter_paths(self):
        """Yield records with target_index, length and forward generator_ids."""
        if "path_parts" in self.report:
            files = _path_part_names(self.report["path_parts"])
        elif "path_file" in self.report:
            files = (self.report["path_file"],)
        else:
            return
        import pyarrow.parquet as pq

        for file in files:
            with pq.ParquetFile(self.output / file) as reader:
                for batch in reader.iter_batches(batch_size=1024):
                    yield from batch.to_pylist()

    def verify_paths(self, cayley_graph):
        """Replay saved words with CayleyPy and return the number checked."""
        if not callable(getattr(cayley_graph, "apply_path", None)):
            raise TypeError("PATH_VERIFICATION_REQUIRES_CAYLEYPY_GRAPH")
        if _normalize_graph(cayley_graph, self.graph.start).digest() != self.graph.digest():
            raise ValueError("PATH_VERIFICATION_GRAPH_MISMATCH")
        targets = self.report["targets"]
        count = 0
        for path in self.iter_paths():
            actual = _flatten(cayley_graph.apply_path(self.graph.start, path["generator_ids"]))
            if actual != list(targets[path["target_index"]]):
                raise RuntimeError(f"PATH_VERIFICATION_TARGET_MISMATCH at saved row {count}")
            count += 1
        return count


def _cuda_devices(torch, devices):
    if not torch.version.cuda or getattr(torch.version, "hip", None) or not torch.cuda.is_available():
        raise RuntimeError("PATH_SEARCH_REQUIRES_NVIDIA_CUDA")
    count = torch.cuda.device_count()
    if devices is None:
        devices = range(count)
    elif isinstance(devices, int):
        devices = (devices,)
    elif isinstance(devices, str):
        try:
            devices = tuple(int(item) for item in devices.split(","))
        except ValueError:
            raise ValueError("PATH_CUDA_DEVICES") from None
    try:
        ids = tuple(devices)
    except TypeError:
        raise ValueError("PATH_CUDA_DEVICES") from None
    if not ids or any(type(rank) is not int or not 0 <= rank < count for rank in ids):
        raise ValueError("PATH_CUDA_DEVICES")
    if len(set(ids)) != len(ids):
        raise ValueError("PATH_CUDA_DEVICES")
    return tuple(torch.device("cuda", rank) for rank in ids)


def _nonnegative(value, error, maximum=None):
    if isinstance(value, bool):
        raise ValueError(error)
    try:
        value = operator.index(value)
    except TypeError:
        raise ValueError(error) from None
    if value < 0 or (maximum is not None and value > maximum):
        raise ValueError(error)
    return value


def _deadline(max_seconds, started):
    if max_seconds is None:
        return None
    if isinstance(max_seconds, bool) or not isinstance(max_seconds, (int, float)):
        raise ValueError("PATH_MAX_SECONDS")
    try:
        valid = math.isfinite(max_seconds) and max_seconds >= 0
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("PATH_MAX_SECONDS")
    return started + max_seconds if max_seconds else None


def _graph_and_targets(graph, start, targets):
    graph = _normalize_graph(graph, start)
    try:
        states = list(dict.fromkeys(tuple(_flatten(target)) for target in targets))
    except TypeError:
        raise ValueError("PATH_TARGETS_REQUIRED") from None
    if not states:
        raise ValueError("PATH_TARGETS_REQUIRED")
    if any(len(state) != graph.state_elements for state in states):
        raise ValueError("PATH_TARGET_SHAPE")
    return graph, states


def _auto_nearest_direction(graph, targets, goal_mode):
    """Compare the first two complete distance increments before choosing a direction."""
    if goal_mode != "nearest":
        raise ValueError("PATH_AUTO_DIRECTION_REQUIRES_NEAREST")
    goals = set(map(tuple, targets))
    evidence = dict(requested="auto", selected="forward", target_count=len(goals),
                    method="MATCHED_RADIUS_WORK_V1", inspected_generators=0, distinct_neighbors=0)
    start = tuple(graph.start)
    if start in goals:
        return dict(evidence, reason="START_IS_TARGET")
    degree = graph.generator_count
    # Deduplicate only for counting parent states. The exact BFS retains
    # all submitted labels, including duplicates and loops, in both arms.
    neighbors = {}
    for label in range(degree):
        child = tuple(graph.successor(list(start), label))
        if child != start:
            neighbors[child] = None
    evidence.update(inspected_generators=degree, distinct_neighbors=len(neighbors))
    if not goals.isdisjoint(neighbors):
        return dict(evidence, reason="DIRECT_TARGET")
    if not neighbors:
        return dict(evidence, reason="NO_NEW_NEIGHBORS")
    try:
        reverse = inverse_action(graph)
    except ValueError as error:
        if str(error) != "PATH_MATRIX_REVERSE_UNSUPPORTED":
            raise
        return dict(evidence, reason="REVERSE_ACTION_UNCERTIFIED")
    roots = {tuple(t) for _, t in _active_path_targets(graph, targets, "bidirectional")}
    # After the common forward root, another forward layer expands F
    # parents. A reverse layer expands T target roots. Both cover radius
    # two. Each parent emits the same number of labelled edges.
    evidence.update(forward_labelled_edges=degree * len(neighbors), reverse_labelled_edges=degree * len(roots))
    if not roots or len(roots) >= len(neighbors):
        return dict(evidence, reason="NO_REVERSE_WORK_REDUCTION")
    backward = GraphDefinition.from_dict(dict(graph.to_dict(), action=reverse))
    ball = roots.copy()
    for target in roots:
        for label in range(degree):
            ball.add(tuple(backward.successor(list(target), label)))
    # Charge the *whole* reverse arena, including roots even when a
    # meeting state also lives in the forward arena. A lower bound on the
    # second forward layer suffices. Stop as soon as the comparison is proved.
    second = set()
    for parent in neighbors:
        for label in range(degree):
            child = tuple(graph.successor(list(parent), label))
            if child != start and child not in neighbors:
                second.add(child)
            if len(second) >= len(ball):
                # These are row counts for a common radius, not a forecast
                # of wall time, full depth, or the physical two-arena peak.
                return dict(evidence, selected="bidirectional", reverse_ball_rows=len(ball),
                            forward_second_rows_lower=len(second),
                            reason=("REVERSIBLE_BRANCHING_SINGLE_TARGET" if len(roots) == 1
                                    else "REVERSIBLE_BRANCHING_TARGET_SET"))
    return dict(evidence, reverse_ball_rows=len(ball), forward_second_rows_lower=len(second),
                reason="REVERSE_BALL_REQUIRES_MORE_ROWS")


def _active_path_targets(graph, targets, direction):
    """Keep report IDs while selecting roots in the exact reverse domain."""
    action = graph.action
    if direction == "bidirectional" and action["kind"] == "matrix":
        modulus = action["generators"][0]["modulo"]
        if modulus:
            # An admitted start and all forward successors are canonical.
            return [(i, state) for i, state in enumerate(targets)
                    if all(0 <= value < modulus for value in state)]
    return list(enumerate(targets))


def _native_path_inputs(graph, states, active, *, preset="balanced", bidirectional=False, deadline=None, allow_binary_hull=True):
    """Keep the public order and target IDs while lowering the native problem."""
    from .path_coordinates import compile_native_path_coordinates

    # Path deadlines use perf_counter, the coordinate budget uses monotonic.
    budget_end = None if deadline is None else monotonic() + max(0.0, deadline - perf_counter())
    native_graph, native_states, evidence = compile_native_path_coordinates(
        graph, states, byte_planes=preset in ("maxmemory", "max_capacity"),
        bidirectional=bidirectional, deadline=budget_end, allow_binary_hull=allow_binary_hull)
    return native_graph, [native_states[index] for index, _ in active], evidence


def _empty_native_path_receipt(stop_reason=None):
    return dict(status="UNREACHABLE" if stop_reason is None else "INCOMPLETE",
                stop_reason=stop_reason, d_min=None, target_index=None, generator_ids=[])


_PATH_MEMORY_REFUSALS = frozenset((
    "NATIVE_PATH_WORKSPACE_HEADROOM", "GENERIC_DISTRIBUTED_HEADROOM",
    "GENERIC_DISTRIBUTED_NO_CAPACITY", "GENERIC_VRAM_HEADROOM", "GENERIC_VRAM_CAPACITY",
))


def _path_memory_refusal(error):
    # Only structured graph-plan failures before launch. Empty bounds, invalid
    # geometry, rank failures and teardown errors must remain errors.
    return (error.native_code in _PATH_MEMORY_REFUSALS
            and error.retained_rank_output is None and error.drained_rank_output is None)


def _window_after_nearest(window, distance):
    """The window phase follows an existing nearest proof for this request."""
    return (isinstance(window, dict) and type(distance) is int
            and 0 <= distance <= window["max_length"] and window.get("min_length", distance) == distance)


def _path_preflight_stop(code, world, window, *, reason="CUDA_MEMORY"):
    """A refused phase has no committed layers, including the seed layer."""
    if window is None:
        receipt = _empty_native_path_receipt(reason)
        receipt["search_confirmed_through_depth"] = None
    else:
        # Empty file lists for the owner service. No peer has created a CSR.
        rank = dict(status="INCOMPLETE", stop_reason=reason, graph_completed_through_depth=None,
                    lineage_peak_bytes=0, lineage_csr_bytes=0)
        if "min_length" in window:
            rank.update(side_layer_rows=[[], []], first_cut_length=window["min_length"], last_cut_length=None)
        else:
            rank["layer_rows"] = []
        receipt = _agree_window_receipts([dict(rank) for _ in range(world)])
    receipt["native_path_admission"] = dict(
        phase="nearest" if window is None else "window", launched=False, native_code=code)
    return receipt


def _launch_native_path(graph, output, *, deadline, window_d_min=None, **options):
    from .generic_session import resident_path_inventory
    from .host_memory import HostDiskAdmissionError, HostMemoryAdmissionError
    from .launch import _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW, run_graph
    from .path_capacity import (
        DRAINED_PATH_CODES, drained_path_refusal, preselect_path_index, recover_path,
    )
    from .process_control import NativeGraphAdmissionError

    world = len(options["devices"])

    def run(folder, request, *, retain_proof=False):
        try:
            return run_graph(graph, folder, **request)
        except (HostDiskAdmissionError, HostMemoryAdmissionError) as error:
            # The first window reservation follows the completed nearest
            # proof. A replay can also have a previous CSR to preserve.
            if not retain_proof or Path(folder).exists():
                raise
            return _path_preflight_stop(error.code, world, request.get("_path_window"), reason=error.code)
        except NativeGraphAdmissionError as error:
            # A launched path needs its own unanimous retirement proof.
            # Generic cleanup or an empty rank directory alone is insufficient.
            window = request.get("_path_window")
            mode = _PATH_SEGMENTED_NEAREST if window is None else _PATH_SEGMENTED_WINDOW
            if (request["memory_preset"] == "maxmemory" and request.get("capacity") is None
                    and world > 1 and request["_native_env"].get(mode) == "1"
                    and error.native_code in DRAINED_PATH_CODES and error.retained_rank_output is None
                    and error.drained_rank_output == Path(folder).absolute()
                    and getattr(error, "drained_path_devices", None) == tuple(request["devices"])):
                return drained_path_refusal(error.native_code, world, window)
            if not _path_memory_refusal(error) or (
                    request["memory_preset"] == "maxmemory" and Path(folder).exists()):
                raise
            return _path_preflight_stop(error.native_code, world, request.get("_path_window"))

    keep_nearest = _window_after_nearest(options.get("_path_window"), window_d_min)
    if options["memory_preset"] != "maxmemory" or options.get("capacity") is not None:
        return run(output, options, retain_proof=keep_nearest)

    def remaining():
        return None if deadline is None else int(deadline - perf_counter())

    env = options["_native_env"]
    initial = None
    seconds = remaining()
    if (world > 1 and (seconds is None or seconds > 0)
            and (env.get(_PATH_SEGMENTED_NEAREST) == "1" or env.get(_PATH_SEGMENTED_WINDOW) == "1")):
        inventory = resident_path_inventory(options["executable"], options["devices"], env,
                                            30 if seconds is None else min(30, seconds))
        if inventory is not None:
            initial = preselect_path_index(
                inventory, native=options["executable"], env=env, world=world,
                bidirectional=options["_path_bidirectional"], remaining=remaining, generator_count=graph.generator_count,
                state_elements=graph.state_elements, graph=graph,
            )
            seconds = remaining()
            if seconds is not None and seconds <= 0:
                return _path_preflight_stop("WORK_DEADLINE", world, options.get("_path_window"), reason="TIME_LIMIT")
            options = dict(options, max_seconds=seconds)
    first_env = env if initial is None else dict(env, **initial["env"])
    first_started = perf_counter()
    first = run(output, dict(options, _native_env=first_env, _path_deadline=deadline),
                retain_proof=keep_nearest)
    first_phase_seconds = perf_counter() - first_started

    def replay(folder, plan):
        seconds = remaining()
        if seconds is not None and seconds <= 0:
            return None
        request = dict(options, _native_env=dict(options["_native_env"], **plan["env"]),
                       max_seconds=seconds, _path_deadline=deadline)
        if plan["window"] is not None:
            request["_path_window"] = plan["window"]
        return run(folder, request, retain_proof=True)

    return recover_path(
        first, first_phase_seconds=first_phase_seconds,
        native=options["executable"], env=options["_native_env"], output=output,
        window=options.get("_path_window"), world=world, bidirectional=options["_path_bidirectional"],
        target_count=len(options["_path_targets"]), generator_count=graph.generator_count,
        remaining=remaining, launch=replay, window_d_min=window_d_min, initial=initial,
    )


def _walks(history, rank, row, check, *, root_counts=None):
    """Walk predecessors iteratively, yielding root coordinates and edge labels."""
    stack = []
    edges = []
    depth = len(history) - 1
    while True:
        check()
        if not depth:
            if root_counts is not None and not (0 <= rank < len(root_counts) and 0 <= row < root_counts[rank]):
                raise RuntimeError("NATIVE_WINDOW_ROOT_BOUNDS")
            yield rank, row, tuple(edges)
        else:
            links = history[depth].links
            if root_counts is not None and not 0 <= rank < len(links):
                raise RuntimeError("NATIVE_WINDOW_PARENT_RANK")
            parents = links[rank]
            begin, end = parents.bounds(row)
            if begin != end:
                stack.append([depth, begin, end, parents])
                edges.append(None)
        while stack and stack[-1][1] == stack[-1][2]:
            stack.pop()
            edges.pop()
        if not stack:
            return
        parent_depth, index, _, parents = stack[-1]
        stack[-1][1] += 1
        rank, row, edges[-1] = parents.parent(index)
        depth = parent_depth - 1


def _nearest(gpu, roots, goals, direction, keep_links, store):
    histories = [[roots], [goals]]
    visited = [roots.states, goals.states]
    depths = [0, 0]
    while True:
        gpu.checkpoint()
        left, right = histories[0][-1], histories[1][-1]
        match = gpu.match_nearest(left, right)
        if match is not None:
            return sum(depths), (match, histories) if keep_links else None
        if not left.size or not right.size:
            return None, None
        side = 0
        # Every completed expansion increases the covered distance by one.
        if direction == "bidirectional" and (right.size, depths[1]) < (left.size, depths[0]):
            side = 1
        previous = histories[side][-1]
        lineage = (store, f"n{side}", depths[side] + 1) if keep_links else None
        layer, visited[side] = gpu.advance(
            previous, visited[side], reverse=bool(side), lineage=lineage,
        )
        depths[side] += 1
        if keep_links:
            # A prior layer is needed only for its lineage after expansion.
            histories[side][-1] = Layer([], previous.links)
            histories[side].append(layer)
        else:
            histories[side][-1] = layer


def _witness(gpu, match, histories, goal_ids):
    rank, left_at, right_at = match
    _, _, prefix = next(_walks(histories[0], rank, left_at, gpu.check))
    goal_rank, goal_at, suffix = next(_walks(histories[1], rank, right_at, gpu.check))
    yield goal_ids[goal_rank][goal_at], prefix[::-1] + suffix


def _joined_paths(gpu, matches, forward, reverse, goal_ids):
    for rank, left_at, right_at in matches:
        for _, _, prefix in _walks(forward, rank, left_at, gpu.check):
            forward_labels = prefix[::-1]
            for goal_rank, goal_at, suffix in _walks(reverse, rank, right_at, gpu.check):
                yield goal_ids[goal_rank][goal_at], forward_labels + suffix


def _window(gpu, roots, goals, goal_ids, direction, distance, limit, add, progress, store):
    forward = [roots]
    reverse = [goals]
    for length in range(distance, limit + 1):
        gpu.checkpoint()
        prefix_depth = length if direction == "forward" else length // 2
        suffix_depth = length - prefix_depth
        while len(forward) <= prefix_depth:
            layer, _ = gpu.advance(forward[-1], lineage=(store, "w0", len(forward)))
            forward[-1] = Layer([], forward[-1].links)
            forward.append(layer)
        while len(reverse) <= suffix_depth:
            layer, _ = gpu.advance(reverse[-1], reverse=True, lineage=(store, "w1", len(reverse)))
            reverse[-1] = Layer([], reverse[-1].links)
            reverse.append(layer)
        for matches in gpu.match_batches(forward[-1], reverse[-1]):
            gpu.write_paths(_joined_paths(gpu, matches, forward, reverse, goal_ids), add)
        progress["completed_through_length"] = length


def _file_hash(path):
    value = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.digest()


class _ParquetPaths:
    def __init__(self, output, max_paths, max_bytes, check, arrow, pq, *, separate_lengths=False):
        self.output = output
        self.max_paths = max_paths
        self.max_bytes = max_bytes
        self.separate_lengths = separate_lengths
        self.check = check
        self.arrow = arrow
        self.pq = pq
        self.schema = arrow.schema([
            ("target_index", arrow.int64()),
            ("length", arrow.int64()),
            ("generator_ids", arrow.list_(arrow.int32())),
        ])
        self.staged = output / ".paths.parquet.tmp"
        self.staged_parts = output / ".path-parts.tmp"
        self.pending = []
        self.pending_bytes = 0
        self.counts = Counter()
        self.total = 0
        self.part_counts = Counter()
        self.part_count = 0
        self.path_bytes = 0
        self.parts_hash = sha256()
        self.first_part_hash = None
        self.output_limited = False
        self.dropped_from_length = None
        self.writer = None
        try:
            self._open_part()
        except OSError as error:
            self._discard_if_disk_full(error)

    def _open_part(self):
        self.writer = self.pq.ParquetWriter(
            self.staged, self.schema, compression="zstd", write_statistics=False,
        )
        self.staged_bytes = self.staged.stat().st_size
        self.row_groups = 0

    def require_space(self, length):
        """Apply the same logical row admission before or during enumeration."""
        self.check()
        if self.output_limited:
            raise _Stopped("OUTPUT_LIMIT")
        if self.max_paths is not None and self.total >= self.max_paths:
            raise _Stopped("PATH_LIMIT")
        # Admission allows for uncompressed row data and per-row-group metadata.
        # The actual completed file is checked again before it becomes visible.
        size = 32 + 8 * length
        if self.max_bytes is not None:
            estimated = self.path_bytes + self.staged_bytes + 768 + 384 * self.row_groups
            if (self.separate_lengths and self.pending
                    and estimated + self.pending_bytes + size > self.max_bytes):
                # In maxmemory a long shared prefix can compress to a tiny
                # fraction of the pending Python rows. Charge the flushed
                # group before refusing more words of the same length.
                # flush may also seal a part, resetting its footer reserve.
                self.flush()
                estimated = self.path_bytes + self.staged_bytes + 768 + 384 * self.row_groups
            if estimated + self.pending_bytes + size > self.max_bytes:
                raise _Stopped("OUTPUT_LIMIT")
        return size

    def add(self, target, generators):
        length = len(generators)
        # Window output is ordered by length. A flushed row group still
        # needs its footer, so seal the preceding nonempty length before
        # a disk failure on this one can invalidate its words.
        if self.separate_lengths and self.part_counts and length not in self.part_counts:
            self.flush()
            if self.writer is not None and not self._commit_part():
                raise _Stopped("OUTPUT_LIMIT")
        size = self.require_space(length)
        self.pending.append({
            "target_index": target,
            "length": length,
            "generator_ids": generators,
        })
        self.pending_bytes += size
        self.counts[length] += 1
        self.part_counts[length] += 1
        self.total += 1
        if len(self.pending) >= 256 or self.pending_bytes >= 1 << 20:
            self.flush()

    def flush(self):
        if self.pending:
            try:
                if self.writer is None:
                    self._open_part()
                self.writer.write_table(self.arrow.Table.from_pylist(self.pending, schema=self.schema))
            except OSError as error:
                self._discard_if_disk_full(error)
                raise _Stopped("OUTPUT_LIMIT") from error
            self.pending.clear()
            self.pending_bytes = 0
            self.row_groups += 1
            if self.max_bytes is not None:
                self.staged_bytes = self.staged.stat().st_size
            if self.row_groups >= _PATH_ROW_GROUPS_PER_PART and not self._commit_part():
                raise _Stopped("OUTPUT_LIMIT")

    def _commit_part(self):
        try:
            self.writer.close()
            self.writer = None
            size = self.staged.stat().st_size
            fits = self.max_bytes is None or self.path_bytes + size <= self.max_bytes
            if fits:
                digest = _file_hash(self.staged)
                if not self.part_count:
                    self.staged_parts.mkdir()
                self.staged.replace(self.staged_parts / f"part-{self.part_count:012d}.parquet")
        except OSError as error:
            self._discard_if_disk_full(error)
            return False
        if not fits:
            self._discard_part()
            return False
        if not self.part_count:
            self.first_part_hash = digest
        self.parts_hash.update(digest)
        self.part_count += 1
        self.path_bytes += size
        self.part_counts.clear()
        self.row_groups = 0
        self.staged_bytes = 0
        return True

    def _discard_if_disk_full(self, error):
        if (error.errno not in (errno.ENOSPC, getattr(errno, "EDQUOT", -1))
                and getattr(error, "winerror", None) != 112):
            raise error
        self._discard_part()

    def _discard_part(self):
        # Rows from a file without a successfully committed footer are not
        # part of the retained prefix, even when write_table returned.
        self.output_limited = True
        first_lost = min(self.part_counts, default=None)
        if first_lost is not None:
            self.dropped_from_length = first_lost
        self.total -= self.part_counts.total()
        self.counts -= self.part_counts
        self.part_counts.clear()
        self.pending.clear()
        self.pending_bytes = 0
        writer, self.writer = self.writer, None
        if writer is not None:
            with suppress(OSError):
                writer.close()
            del writer
        self.staged.unlink(missing_ok=True)

    def finish(self):
        try:
            self.flush()
        except _Stopped:
            # The failed part is gone and the previous parts are still closed.
            pass
        if self.writer is not None:
            self._commit_part()
        if self.part_count == 0:
            if self.staged_parts.exists():
                self.staged_parts.rmdir()
            return None
        if self.part_count == 1:
            final = self.output / "paths.parquet"
            (self.staged_parts / "part-000000000000.parquet").replace(final)
            self.staged_parts.rmdir()
            return dict(path_file=final.name, path_bytes=self.path_bytes,
                        path_sha256=self.first_part_hash.hex())
        self.staged_parts.replace(self.output / "path-parts")
        return dict(path_parts=self.part_count, path_bytes=self.path_bytes,
                    path_sha256=self.parts_hash.hexdigest())

    def abort(self):
        if self.writer is not None:
            with suppress(OSError):
                self.writer.close()
        self.staged.unlink(missing_ok=True)
        # If the filesystem also refuses publication, leave earlier parts
        # available for recovery.
        if not self.output_limited and self.staged_parts.exists():
            for part in self.staged_parts.iterdir():
                part.unlink()
            self.staged_parts.rmdir()


def _empty_output_dir(output):
    output.mkdir(parents=True, exist_ok=True)
    if next(output.iterdir(), None) is not None:
        raise FileExistsError(f"PATH_OUTPUT_NOT_EMPTY: {output}")


def _reserve_output(output, graph, *, lineage=None):
    # An external scratch error must leave the requested result path reusable.
    nested = lineage is not None and lineage.is_relative_to(output)
    if lineage is not None and not nested:
        lineage.mkdir(parents=True, exist_ok=True)
    _empty_output_dir(output)
    with (output / "graph.json").open("x", encoding="utf-8") as stream:
        stream.write(graph.to_json() + "\n")
    if nested:
        lineage.mkdir(parents=True, exist_ok=True)


def _run(gpu, graph, targets, direction, goal_mode, extra, add, report, store):
    gpu.checkpoint()
    roots, _ = gpu.seed([graph.start], [0])
    ids, selected = zip(*targets) if targets else ((), ())
    goals, goal_ids = gpu.seed(selected, ids)
    distance, witness = _nearest(gpu, roots, goals, direction, goal_mode == "nearest", store)
    report["d_min"] = distance
    if distance is None:
        report["status"] = "UNREACHABLE"
    elif goal_mode == "nearest":
        report["max_length"] = distance
        gpu.write_paths(_witness(gpu, *witness, goal_ids), add)
        report["completed_through_length"] = distance
    else:
        if distance + extra > I64_MAX:
            raise _Stopped("LENGTH_RANGE")
        report["max_length"] = distance + extra
        _window(gpu, roots, goals, goal_ids, direction, distance, distance + extra, add, report, store)


def _run_native_nearest(native, graph, targets, output, deadline, check, add, report, *, bidirectional):
    from .distributed_launch import _with_local_path_peak
    from .gpu_memory import sample_local_peak

    executable, environment, device, *options = native
    check()
    native_graph, native_targets, coordinates = _native_path_inputs(
        graph, report["targets"], targets, preset=report["preset"],
        bidirectional=bidirectional, deadline=deadline)
    if coordinates is not None:
        report["native_path_coordinates"] = coordinates
    with TemporaryDirectory(prefix=".pq-", dir=output) as directory:
        query = Path(directory) / "query.json"
        request = {
            "graph": native_graph.to_dict(),
            "targets": native_targets,
            "device": device,
            "max_seconds": None if deadline is None else max(0.0, deadline - perf_counter()),
        }
        with query.open("x", encoding="utf-8") as stream:
            json.dump(request, stream)
        check()
        result = None
        if isinstance(device, tuple):
            from math import ceil

            result = _launch_native_path(
                native_graph, Path(directory) / "ranks", deadline=deadline, devices=device, executable=executable,
                backend="generic", autotune=False, shards=1, _native_env=environment,
                max_seconds=None if deadline is None else max(1, ceil(deadline - perf_counter())),
                _path_targets=native_targets, _path_bidirectional=bidirectional,
                memory_preset=report["preset"],
            )
        elif options and options[0]:
            from .generic_session import resident_nearest

            with sample_local_peak((device,), environment) as sample:
                result = resident_nearest(executable, environment, device, query, deadline)
            if result is not None:
                result = _with_local_path_peak(result, sample, 1)
        if result is not None:
            from .generic_session import nearest_receipt_generation

            with nearest_receipt_generation(distributed=isinstance(device, tuple)):
                _record_native_nearest(result, graph, targets, check, add, report)
            return
        with sample_local_peak((device,), environment) as sample:
            child = subprocess.run(
                [executable, "graph-path-nearest", str(query)], env=environment,
                capture_output=True, text=True,
            )
        if child.returncode:
            raise RuntimeError("NATIVE_PATH_SEARCH_FAILED: " + child.stderr[-4000:])
        try:
            result = json.loads(child.stdout)
        except ValueError as error:
            raise RuntimeError("NATIVE_PATH_RESULT_INVALID") from error
    _record_native_nearest(_with_local_path_peak(result, sample, 1), graph, targets, check, add, report)


class _NativeNearestReceiptError(RuntimeError):
    """A nearest worker supplied an invalid receipt or witness."""


def _validate_native_nearest_receipt(result, target_count, generator_count):
    try:
        status = result["status"]
        distance = result["d_min"]
        reason = result["stop_reason"]
        target = result["target_index"]
        labels = result["generator_ids"]
        checked_depth = result.get("search_confirmed_through_depth")
    except (TypeError, ValueError, KeyError) as error:
        raise _NativeNearestReceiptError("NATIVE_PATH_RESULT_INVALID") from error
    valid_distance = distance is None or type(distance) is int and 0 <= distance <= I64_MAX
    if not valid_distance or not isinstance(labels, list):
        raise _NativeNearestReceiptError("NATIVE_PATH_RESULT_INVALID")
    if checked_depth is not None and (type(checked_depth) is not int or not 0 <= checked_depth <= I64_MAX
                                      or distance is not None and checked_depth != distance):
        raise _NativeNearestReceiptError("NATIVE_PATH_RESULT_INVALID")
    if status == "COMPLETE":
        if (reason is not None or distance is None or type(target) is not int or not 0 <= target < target_count
                or len(labels) != distance
                or any(type(label) is not int or not 0 <= label < generator_count for label in labels)):
            raise _NativeNearestReceiptError("NATIVE_PATH_RESULT_INVALID")
    elif (target is not None or labels
          or status == "UNREACHABLE" and (distance is not None or reason is not None)
          or status == "INCOMPLETE" and reason not in ("TIME_LIMIT", "CANCELLED", "CUDA_MEMORY", "LINEAGE_DISK_FULL", "DEPTH_LIMIT")
          or status not in ("UNREACHABLE", "INCOMPLETE")):
        raise _NativeNearestReceiptError("NATIVE_PATH_RESULT_INVALID")
    return status, distance, reason, target, labels, checked_depth


def _request_stop_reason(receipt):
    """Keep the best generation's evidence separate from the final interruption."""
    history = receipt.get("path_capacity_recovery") or {}
    if receipt["status"] == "INCOMPLETE" and history:
        attempts = history.get("attempts") or ()
        last = attempts[-1].get("stop_reason") if attempts else None
        if last in ("CANCELLED", "TIME_LIMIT"):
            return last
        if history.get("blocked") == "WORK_DEADLINE":
            return "TIME_LIMIT"
    return receipt["stop_reason"]


def _record_native_nearest(result, graph, targets, check, add, report):
    status, distance, _, target, labels, checked_depth = _validate_native_nearest_receipt(
        result, len(targets), graph.generator_count)
    report.update(status=status, stop_reason=_request_stop_reason(result), d_min=distance, max_length=distance)
    if "native_path_coordinates" in result:
        report["native_path_coordinates"] = result["native_path_coordinates"]
    if "native_path_coordinate_agreement" in result:
        report["native_path_coordinate_agreement"] = result["native_path_coordinate_agreement"]
    if "path_packet_plan" in result:
        report.setdefault("path_packet_plans", {})["nearest"] = result["path_packet_plan"]
    if "path_capacity_recovery" in result:
        report.setdefault("path_capacity_recovery", {})["nearest"] = result["path_capacity_recovery"]
    if "native_path_admission" in result:
        report["native_path_admission"] = result["native_path_admission"]
    if result.get("production_gpu_memory"):
        if report["goal_mode"] == "window":
            # Nearest and lineage are separate jobs. Their peaks need not overlap.
            report.setdefault("production_gpu_memory_by_phase", {})["nearest"] = result["production_gpu_memory"]
        else:
            report["production_gpu_memory"] = result["production_gpu_memory"]
    if "search_confirmed_through_depth" in result:
        report["search_confirmed_through_depth"] = checked_depth
    workspace = result.get("native_workspace", result.get("workspace"))
    if workspace is not None:
        report["native_workspace"] = workspace
    if result.get("native_storage") == "SEGMENTED_BATCH_HASH":
        report["native_storage"] = result["native_storage"]
        if report["goal_mode"] == "nearest":
            report["lineage_storage"] = "native_segmented_parents"
        for field in ("native_exchange", "native_state_bytes", "native_search_depths"):
            if field in result:
                report[field] = result[field]
    if status == "COMPLETE":
        # Validate the single native witness against the exact submitted graph
        # before adding its row to the artifact.
        endpoint = graph.start
        for label in labels:
            if add is not None:
                check()
            endpoint = graph.successor(endpoint, label)
        target, state = targets[target]
        if tuple(endpoint) != state:
            raise _NativeNearestReceiptError("NATIVE_PATH_WITNESS_MISMATCH")
        if add is None:
            report["nearest_witness"] = {"target_index": target, "generator_ids": labels}
        else:
            add(target, labels)
            report["completed_through_length"] = distance


def _agree_window_receipts(replies, *, bidirectional=None, max_length=None):
    if not replies:
        raise RuntimeError("NATIVE_WINDOW_CONSENSUS_MISMATCH")
    if bidirectional is None:
        bidirectional = "side_layer_rows" in replies[0]
    fields = ("status", "stop_reason", "graph_completed_through_depth")
    if bidirectional:
        fields += ("first_cut_length", "last_cut_length")
    first = replies[0]
    mode_fields = ("native_storage", "native_exchange", "native_state_bytes")
    fields += tuple(key for key in mode_fields if any(key in reply for reply in replies))

    def nonnegative(value):
        return type(value) is int and value >= 0

    def shape(reply):
        if bidirectional != ("side_layer_rows" in reply):
            raise ValueError
        if any(not nonnegative(reply[key]) for key in ("lineage_peak_bytes", "lineage_csr_bytes")):
            raise ValueError
        layers = reply["side_layer_rows"] if bidirectional else (reply["layer_rows"],)
        if len(layers) != (2 if bidirectional else 1):
            raise ValueError
        if any(not nonnegative(count) for side in layers for count in side):
            raise ValueError
        return tuple(map(len, layers))

    try:
        sizes = shape(first)
        status, reason = first["status"], first["stop_reason"]
        if not (status == "COMPLETE" and reason is None
                or status == "INCOMPLETE" and isinstance(reason, str) and reason):
            raise ValueError
        if any(any(reply[key] != first[key] for key in fields) or shape(reply) != sizes
               for reply in replies[1:]):
            raise ValueError
        confirmed = first["graph_completed_through_depth"]
        if confirmed is not None and not nonnegative(confirmed):
            raise ValueError
        # Exhaustion may leave a shorter layer table, but a complete receipt
        # certifies the requested length even when the remaining lengths are empty.
        if max_length is not None and (
            status == "COMPLETE" and confirmed != max_length
            or confirmed is not None and confirmed > max_length
        ):
            raise ValueError
        if bidirectional:
            earliest, last = first["first_cut_length"], first["last_cut_length"]
            if not nonnegative(earliest):
                raise ValueError
            # Only a completed run can certify an empty tail by exhaustion.
            # A stopped run needs a published join for each claimed length.
            if status == "INCOMPLETE" and confirmed is not None and confirmed >= earliest and last != confirmed:
                raise ValueError
            if last is not None and (
                not nonnegative(last) or confirmed is None or not earliest <= last <= confirmed
                or sizes[0] <= last // 2 or sizes[1] <= (last + 1) // 2
            ):
                raise ValueError
        elif status == "INCOMPLETE" and confirmed is not None and sizes[0] <= confirmed:
            raise ValueError
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError("NATIVE_WINDOW_CONSENSUS_MISMATCH") from error
    return {"ranks": replies, **{key: first[key] for key in fields}}


_TERMINAL = Struct("<QQ")


def _native_terminal_rows(path, cache):
    rows, remainder = divmod(cache.size(path), _TERMINAL.size)
    if remainder:
        raise ValueError("NATIVE_WINDOW_TERMINAL_SIZE")
    for row in range(rows):
        yield cache.unpack(path, row, _TERMINAL)


def _read_native_forward_window(root, receipt, distance, limit, target_ids, check, add, report, flush, cache):
    rank_receipts = receipt["ranks"]
    history = [Layer([], [])]
    rank_dirs = [root / f"rank-{rank}" for rank in range(len(rank_receipts))]
    sizes = [item["layer_rows"] for item in rank_receipts]
    roots = [rank_sizes[0] if rank_sizes else 0 for rank_sizes in sizes]
    confirmed = receipt["graph_completed_through_depth"]
    report["lineage_peak_bytes"] = sum(item["lineage_peak_bytes"] for item in rank_receipts)
    report["lineage_committed_csr_bytes"] = sum(item["lineage_csr_bytes"] for item in rank_receipts)
    report["native_process_peak_rss_bytes_by_rank"] = [
        item.get("native_process_peak_rss_bytes") for item in rank_receipts
    ]
    report["status"] = receipt["status"]
    report["stop_reason"] = _request_stop_reason(receipt)
    if confirmed is None:
        return
    for depth in range(min(confirmed, limit) + 1):
        check()
        present = depth < len(sizes[0])
        if depth and present:
            links = [DiskLinks.from_native_owner(folder / f"{depth}.csr", cache, rank_sizes[depth])
                     for folder, rank_sizes in zip(rank_dirs, sizes, strict=True)]
            history.append(Layer([], links))
        if depth < distance:
            continue
        if present:
            for rank, folder in enumerate(rank_dirs):
                for target_id, row in _native_terminal_rows(folder / f"{depth}.targets", cache):
                    if target_id >= len(target_ids) or row >= sizes[rank][depth]:
                        raise RuntimeError("NATIVE_WINDOW_TERMINAL_BOUNDS")
                    for _, _, labels in _walks(history, rank, row, check, root_counts=roots):
                        add(target_ids[target_id], labels[::-1])
        if flush is not None:
            flush()
        report["completed_through_length"] = depth


def _read_native_bidirectional_window(root, receipt, distance, limit, target_ids, check, add, report, flush, cache):
    rank_receipts = receipt["ranks"]
    rank_dirs = [root / f"rank-{rank}" for rank in range(len(rank_receipts))]
    sizes = [item["side_layer_rows"] for item in rank_receipts]
    roots = [[rank_sizes[side][0] if rank_sizes[side] else 0 for rank_sizes in sizes] for side in range(2)]
    histories = [[Layer([], [])], [Layer([], [])]]
    confirmed = receipt["graph_completed_through_depth"]
    report["status"], report["stop_reason"] = receipt["status"], _request_stop_reason(receipt)
    report["lineage_peak_bytes"] = sum(item["lineage_peak_bytes"] for item in rank_receipts)
    report["lineage_committed_csr_bytes"] = sum(item["lineage_csr_bytes"] for item in rank_receipts)
    report["native_process_peak_rss_bytes_by_rank"] = [
        item.get("native_process_peak_rss_bytes") for item in rank_receipts
    ]
    if confirmed is None:
        return
    if receipt["first_cut_length"] != distance:
        raise RuntimeError("NATIVE_WINDOW_CUT_IDENTITY")
    for length in range(distance, min(limit, confirmed) + 1):
        check()
        if receipt["last_cut_length"] is not None and length <= receipt["last_cut_length"]:
            depths = length // 2, (length + 1) // 2
            for side, name in enumerate(("forward", "reverse")):
                history = histories[side]
                while len(history) <= depths[side]:
                    depth = len(history)
                    links = [DiskLinks.from_native_owner(folder / name / f"{depth}.csr", cache,
                                                         rank_sizes[side][depth])
                             for folder, rank_sizes in zip(rank_dirs, sizes, strict=True)]
                    history.append(Layer([], links))
            for rank, folder in enumerate(rank_dirs):
                for left, right in _native_terminal_rows(folder / f"{length}.matches", cache):
                    if left >= sizes[rank][0][depths[0]] or right >= sizes[rank][1][depths[1]]:
                        raise RuntimeError("NATIVE_WINDOW_JOIN_BOUNDS")
                    for _, _, prefix in _walks(histories[0], rank, left, check, root_counts=roots[0]):
                        for owner, row, suffix in _walks(histories[1], rank, right, check, root_counts=roots[1]):
                            target, root_row = cache.unpack(
                                rank_dirs[owner] / "reverse" / "0.targets", row, _TERMINAL)
                            if target >= len(target_ids) or root_row != row:
                                raise RuntimeError("NATIVE_WINDOW_ROOT_BOUNDS")
                            add(target_ids[target], prefix[::-1] + suffix)
        if flush is not None:
            flush()
        report["completed_through_length"] = length


def _read_native_window(root, receipt, distance, limit, target_ids, check, add, report, *,
                        flush=None, owner_files=None):
    if "path_packet_plan" in receipt:
        report.setdefault("path_packet_plans", {})["window"] = receipt["path_packet_plan"]
    if "path_capacity_recovery" in receipt:
        from .path_capacity import window_root

        report.setdefault("path_capacity_recovery", {})["window"] = receipt["path_capacity_recovery"]
        root = window_root(root, receipt)
        if owner_files is not None:
            owner_files.root = root
    reader = (_read_native_bidirectional_window if report["direction"] == "bidirectional"
              else _read_native_forward_window)
    if "native_workspace" in receipt:
        report["native_window_workspace"] = receipt["native_workspace"]
    if "native_path_admission" in receipt:
        report["native_path_admission"] = receipt["native_path_admission"]
    if receipt.get("production_gpu_memory"):
        report.setdefault("production_gpu_memory_by_phase", {})["window"] = receipt["production_gpu_memory"]
    for key in ("native_storage", "native_exchange", "native_state_bytes"):
        if key in receipt:
            report[key.replace("native_", "native_window_", 1)] = receipt[key]
    if receipt.get("native_storage") == "SEGMENTED_LAYER_BATCH_HASH":
        layer_key = "side_layer_rows" if report["direction"] == "bidirectional" else "layer_rows"
        report["native_window_layer_rows_by_rank"] = [item[layer_key] for item in receipt["ranks"]]
    if any("lineage_io" in item for item in receipt["ranks"]):
        report["native_window_lineage_io_by_rank"] = [item.get("lineage_io") for item in receipt["ranks"]]
    available = receipt["graph_completed_through_depth"]
    report["window_graph_completed_through_length"] = receipt.get("native_graph_completed_through_depth", available)
    report["window_lineage_available_through_length"] = available
    cache = _Blocks(report["lineage_cache_bytes"], open_files=8, owner_files=owner_files)
    try:
        reader(root, receipt, distance, limit, target_ids, check, add, report, flush, cache)
    finally:
        report["lineage_cache_peak_bytes"] = cache.peak
        cache.close()
        if owner_files is not None:
            report.update(lineage_read_mode="rank_owned", lineage_remote_reads=owner_files.requests,
                          lineage_remote_read_bytes=owner_files.bytes_read)


def _record_window_distance(nearest, graph, targets, check, report, marker_distance):
    if marker_distance is not None:
        report.update(marker_distance)
    else:
        _record_native_nearest(nearest, graph, targets, check, None, report)


def _run_native_window(native, graph, targets, directory, deadline, check, add, report, flush,
                       marker_distance=None):
    from math import ceil
    from .generic_session import nearest_receipt_generation
    from .launch import _window_shards

    executable, environment, devices, *_ = native
    bidirectional = report["direction"] == "bidirectional"
    target_ids = tuple(index for index, _ in targets)
    native_graph, native_targets, coordinates = _native_path_inputs(
        graph, report["targets"], targets, preset=report["preset"],
        bidirectional=bidirectional, deadline=deadline)
    if coordinates is not None:
        report["native_path_coordinates"] = coordinates

    def launch(root, config=None, *, window_d_min=None):
        check()
        return _launch_native_path(
            native_graph, root, deadline=deadline, devices=devices, executable=executable, backend="generic",
            autotune=False, shards=_window_shards(environment), _native_env=environment, _path_targets=native_targets,
            _path_window=config, _path_bidirectional=bidirectional, window_d_min=window_d_min,
            memory_preset=report["preset"],
            max_seconds=None if deadline is None else max(1, ceil(deadline - perf_counter())),
        )

    with TemporaryDirectory(prefix=".pw-", dir=directory) as temporary:
        root = Path(temporary)
        nearest = marker_distance or launch(root / "nearest")
        with nearest_receipt_generation(distributed=True):
            _record_window_distance(nearest, graph, targets, check, report, marker_distance)
        distance = report["d_min"]
        if distance is not None:
            report["max_length"] = distance + report["k"]
        if report["status"] != "COMPLETE":
            return
        limit = report["max_length"]
        if limit > _NATIVE_WINDOW_MAX_LENGTH:
            report.update(status="INCOMPLETE", stop_reason="LENGTH_RANGE")
            return
        budget = report["max_lineage_bytes"]
        if budget is None:
            budget = (1 << 64) - 1
        report["lineage_rank_budget_bytes"] = budget // len(devices)
        config = {"max_length": limit, "disk_budget": budget // len(devices)}
        if bidirectional:
            config["min_length"] = distance
        result = launch(root / "window", config, window_d_min=distance)
        _read_native_window(root / "window", result, distance, limit, target_ids, check, add, report, flush=flush)


def _path_options(
    *, direction="forward", goal_mode="nearest", extra_steps=0, preset="balanced",
    max_paths=None, max_output_bytes=None, max_lineage_bytes=None, lineage_cache_bytes=8 << 20,
):
    extra = _nonnegative(extra_steps, "PATH_EXTRA_STEPS", I64_MAX)
    if max_paths is not None:
        max_paths = _nonnegative(max_paths, "PATH_MAX_PATHS")
    if max_output_bytes is not None:
        max_output_bytes = _nonnegative(max_output_bytes, "PATH_MAX_OUTPUT_BYTES")
    if max_lineage_bytes is not None:
        max_lineage_bytes = _nonnegative(max_lineage_bytes, "PATH_MAX_LINEAGE_BYTES")
    lineage_cache_bytes = _nonnegative(lineage_cache_bytes, "PATH_LINEAGE_CACHE_BYTES")
    if direction not in ("forward", "bidirectional"):
        raise ValueError("PATH_DIRECTION")
    if goal_mode not in ("nearest", "window"):
        raise ValueError("PATH_GOAL_MODE")
    if goal_mode == "nearest" and extra:
        raise ValueError("PATH_EXTRA_STEPS_REQUIRE_WINDOW")
    if preset == "max_capacity":
        preset = "maxmemory"
    if preset not in ("balanced", "maxmemory"):
        raise ValueError("PATH_PRESET")
    return extra, preset, max_paths, max_output_bytes, max_lineage_bytes, lineage_cache_bytes


def _select_analytic_path(graph, mode, max_seconds, started, *, tune, native_requested, target_count=None,
                          targets=None, extra_steps=0, session=None, direction="forward",output_bounded=False):
    if tune != "auto" or native_requested or mode not in ("nearest", "window"):
        return None, {}, None
    distance_proof = None
    deadline = _deadline(max_seconds, started)
    if deadline is not None and perf_counter() >= deadline:
        return deadline, {"_selection_timed_out": True}, None
    deferred_clock = []
    fitting_probe=None;normal_probe=None;matrix_hull=None;matrix_probed=False;normal_attempted=False;modular_chart=None;modular_attempted=False
    if graph.action_kind=="matrix" and mode in ("nearest","window") and targets:
        def normal_probe(check):
            nonlocal matrix_hull,matrix_probed,normal_attempted,modular_chart,modular_attempted
            matrix_probed=True
            q=graph._data["action"]["generators"][0]["modulo"]
            if q>2:
                from .modular_affine_chart import compile_modular_affine_chart
                from .modular_affine_normal_nearest import compile_modular_normal_nearest,modular_shared_group_bound
                modular_chart=compile_modular_affine_chart(graph,check)
                if modular_chart is None:return None
                bound=modular_shared_group_bound(modular_chart,check)
                if bound is None:return None
                indexed=_active_path_targets(graph,targets,direction)
                if mode=="nearest":
                    modular_attempted=True
                    witness=compile_modular_normal_nearest(modular_chart,indexed,check)
                else:
                    from .modular_affine_normal_window import compile_modular_normal_window,padding_order
                    period=padding_order(modular_chart,check)
                    if period is None or bound["macro_upper"]*period>=modular_chart.lower_bound:return None
                    bound=dict(bound,window_macro_upper=bound["macro_upper"]*period)
                    modular_attempted=True
                    witness=compile_modular_normal_window(modular_chart,indexed,operator.index(extra_steps),check)
                if witness is not None:witness.facts["modular_normal_shared_group"]=bound
                return witness
            from .binary_matrix_hull import compile_binary_matrix_hull
            from .binary_affine_order import single_matrix_shared_bound,shared_affine_group_bound
            from .binary_affine_normal_nearest import compile_binary_normal_nearest
            matrix_probed=True
            matrix_hull=compile_binary_matrix_hull(graph,check)
            if matrix_hull is None:return None
            macro_bound=single_matrix_shared_bound(matrix_hull,check);group_bound=None
            if macro_bound is None:
                group_bound=shared_affine_group_bound(matrix_hull,check)
                if group_bound is None:return None
                macro_bound=group_bound["macro_upper"]
            normal_attempted=True
            indexed=_active_path_targets(graph,targets,direction)
            if mode=="nearest":
                witness=compile_binary_normal_nearest(matrix_hull,indexed,check)
            else:
                from .binary_affine_normal_window import compile_binary_normal_window
                witness=compile_binary_normal_window(matrix_hull,indexed,operator.index(extra_steps),check,
                                                     output_bounded=output_bounded)
            if witness is not None:
                witness.facts["normal_form_shared_macro_upper"]=macro_bound
                if group_bound is not None:witness.facts["normal_form_shared_group"]=group_bound
                witness.facts["binary_matrix_hull"]=matrix_hull.evidence()
            return witness
    if graph.action_kind=="matrix" and mode=="window" and targets:
        def fitting_probe(check):
            from .fitting_shared_paths import compile_fitting_shared_paths
            return compile_fitting_shared_paths(graph,_active_path_targets(graph,targets,direction),check,
                extra=operator.index(extra_steps),require_hidden=True,require_private=True,
                output_bounded=output_bounded,require_group_gain=True)
    options = analytic_path_options(graph, mode, deadline=deadline, target_count=target_count,
                                    session=session, deferred_clock=deferred_clock,fitting_probe=fitting_probe,normal_probe=normal_probe)
    if not options and targets and (deadline is None or perf_counter()<deadline):
        from .commuting_nearest import compile_commuting_nearest
        from .structural_storage import timed_check
        def check():
            if deadline is not None and perf_counter()>=deadline:
                raise _Stopped("TIME_LIMIT")
        try:
            indexed=_active_path_targets(graph,targets,direction)
            checked=timed_check(check,deadline,query_clock=perf_counter)
            witness=None;binary_chart=None;binary_attempted=False
            if graph.action_kind=="permutation":
                from .permutation_binary_hull import compile_permutation_binary_hull,raw_path_geometry_dominates
                from .permutation_binary_paths import compile_binary_hull_path
                binary_chart=compile_permutation_binary_hull(graph,check=checked)
                if binary_chart is not None and raw_path_geometry_dominates(binary_chart,graph):
                    binary_attempted=True
                    projected=compile_binary_hull_path(binary_chart,indexed,mode,max_seconds,started,
                        extra_steps=extra_steps,direction=direction,output_bounded=output_bounded,source_graph=graph,check=checked)
                    if projected:return deadline,projected,None
            if normal_probe is not None and not matrix_probed:
                witness=normal_probe(checked)
            if graph.action_kind=="matrix" and witness is None:
                # Hidden invariant factors with private closures can
                # avoid a much larger physical synchronized catalogue.
                from .fitting_shared_paths import compile_fitting_shared_paths
                witness=compile_fitting_shared_paths(graph,indexed,checked,
                    extra=None if mode=="nearest" else operator.index(extra_steps),
                    require_hidden=True,require_private=True,output_bounded=output_bounded)
            if witness is None:
                if mode=="nearest":
                    witness=compile_commuting_nearest(graph,indexed,checked)
                else:
                    from .commuting_window import compile_commuting_window
                    witness=compile_commuting_window(graph,indexed,operator.index(extra_steps),checked)
            if witness is None and graph.action_kind=="matrix":
                # The early proof's structural priority was conditional,
                # never an exclusion of other exact invariant coordinates.
                witness=compile_fitting_shared_paths(graph,indexed,checked,
                    extra=None if mode=="nearest" else operator.index(extra_steps),
                    require_hidden=False,output_bounded=output_bounded)
            if witness is None and matrix_hull is not None and not normal_attempted:
                if mode=="nearest":
                    from .binary_affine_normal_nearest import compile_binary_normal_nearest
                    witness=compile_binary_normal_nearest(matrix_hull,indexed,checked)
                else:
                    from .binary_affine_normal_window import compile_binary_normal_window
                    witness=compile_binary_normal_window(matrix_hull,indexed,operator.index(extra_steps),checked,
                                                         output_bounded=output_bounded)
                if witness is not None:witness.facts["binary_matrix_hull"]=matrix_hull.evidence()
            if witness is None and modular_chart is not None and not modular_attempted:
                if mode=="nearest":
                    from .modular_affine_normal_nearest import compile_modular_normal_nearest
                    witness=compile_modular_normal_nearest(modular_chart,indexed,checked)
                else:
                    from .modular_affine_normal_window import compile_modular_normal_window
                    witness=compile_modular_normal_window(modular_chart,indexed,operator.index(extra_steps),checked)
            if witness is not None:
                options={"_analytic_product":witness}
            elif binary_chart is not None and not binary_attempted:
                projected=compile_binary_hull_path(binary_chart,indexed,mode,max_seconds,started,
                    extra_steps=extra_steps,direction=direction,output_bounded=output_bounded,source_graph=graph,check=checked)
                if projected:return deadline,projected,None
        except _Stopped:
            return deadline, {"_selection_timed_out":True}, None
    if not options and deferred_clock:
        # A physical product proof has now had its chance. The pending
        # hidden clock is not excluded; resume its exact proof before
        # dropping to the general portfolio.
        from .radix_layers import session_radix_layers

        def check():
            if deadline is not None and perf_counter() >= deadline:
                raise _Stopped("TIME_LIMIT")
        try:
            product = session_radix_layers(graph, check, session, resume_clock=deferred_clock)
            if product is not None:
                options = {"_analytic_product": product}
        except _Stopped:
            return deadline, {"_selection_timed_out": True}, None
    if not options and targets:
        from .path_invariants import outside_path_domain

        def check():
            if deadline is not None and perf_counter() >= deadline:
                raise _Stopped("TIME_LIMIT")

        try:
            exclusion = outside_path_domain(graph, targets, check)
            check()
        except _Stopped:
            return deadline, {"_selection_timed_out": True}, None
        if exclusion is not None:
            options = {"_domain_exclusion": exclusion}
    if not options and targets and (deadline is None or perf_counter() < deadline):
        from .marker_path import marker_path, marker_window

        end = perf_counter() + 0.1
        if deadline is not None:
            end = min(end, deadline)
        from .reversal_path import reversal_paths
        reversal = reversal_paths(graph, targets, operator.index(extra_steps) if mode == "window" else None, end)
        if reversal is not None:
            return deadline, {"_analytic_product": reversal}, None
        witness = marker_path(graph, targets, end)
        if witness is not None and mode == "window":
            # A refused suffix table does not invalidate the exact distance.
            distance_proof = witness
            witness = marker_window(graph, targets, witness, operator.index(extra_steps), end)
        if witness is not None:
            options = {"_analytic_product": witness}
    if not options and deadline is not None and perf_counter() >= deadline:
        options = {"_selection_timed_out": True}
    return deadline, options, None if options else distance_proof


def analytic_path_options(graph, mode, *, deadline=None, target_count=None, session=None, deferred_clock=None,
                          fitting_probe=None,normal_probe=None):
    from .permutation_coordinates import StarTranspositionPaths, XorOrbit
    from .workload_geometry import (
        CyclicTranslationLayers, IndependentPermutationLayers, MatrixBlockProductLayers, MatrixTranslationProductLayers,
        XorGeneratorRelations, transposition_path_components,
    )

    orbit = graph.xor_orbit()
    if orbit is not None and orbit.has_analytic_distance:
        return {"_analytic_xor": orbit}
    if mode not in {"nearest", "window"}:
        return {}
    def check():
        if deadline is not None and perf_counter() >= deadline:
            raise _Stopped("TIME_LIMIT")

    from .structural_storage import timed_check

    check = timed_check(check, deadline, query_clock=perf_counter)
    try:
        check()
        paths = transposition_path_components(graph, check=check)
        if paths is not None:
            return {"_analytic_swap": paths}
        stars = StarTranspositionPaths.compile(graph, check)
        if stars is not None:
            return {"_analytic_stars": stars}
        if orbit is not None:
            relations = XorGeneratorRelations.compile(orbit, check)
            if relations is not None:
                return {"_analytic_xor": relations}
        deadline_check = check if deadline is not None else None
        product = IndependentPermutationLayers.compile_paths(
            graph, check=deadline_check, nearest_targets=target_count if mode == "nearest" else None,
            window_targets=target_count if mode == "window" else None,
        )
        phase_memo={}
        if product is None:
            product = CyclicTranslationLayers.compile(graph, check=deadline_check,_phase_memo=phase_memo)
        check()
        if product is None:
            binary = XorOrbit.compile_binary_matrix(graph, check=deadline_check)
            if binary is not None:
                xor_plan = (binary if binary.has_analytic_distance else
                            XorGeneratorRelations.compile(binary, check))
                check()
                if xor_plan is not None:
                    return {"_analytic_xor": xor_plan}
            product = MatrixTranslationProductLayers.compile(graph, check=deadline_check,_phase_memo=phase_memo)
            if product is None:
                from .cyclic_module_translation import CyclicModuleTranslationLayers
                product = CyclicModuleTranslationLayers.compile(graph,check=deadline_check,_phase_memo=phase_memo)
            if product is None:
                from .additive_translation_product import AdditiveTranslationProductLayers
                product = AdditiveTranslationProductLayers.compile(graph,check=deadline_check,_phase_memo=phase_memo)
            if product is None and normal_probe is not None:
                product=normal_probe(check)
            if product is None:
                from .radix_layers import session_radix_layers

                product = session_radix_layers(graph, check, session, deferred_clock=deferred_clock)
            if product is None and fitting_probe is not None:
                product=fitting_probe(check)
            if product is None:
                product = MatrixBlockProductLayers.compile(graph, check=deadline_check)
            if product is None:
                from .affine_product import compile_affine_phase_product

                product = compile_affine_phase_product(graph, check=deadline_check)
            check()
    except _Stopped:
        return {"_selection_timed_out": True}
    return {"_analytic_product": product} if product is not None else {}


def _prepare_analytic_path_output(distance, report, writer):
    report["d_min"] = distance
    maximum = distance + report["k"]
    if maximum > I64_MAX:
        raise _Stopped("LENGTH_RANGE")
    report["max_length"] = maximum
    # Once the exact shortest distance is known, at least one row must
    # exist at this length. Test its admission before building any word.
    writer.require_space(distance)


def _run_analytic_swap(paths, graph, targets, check, report, writer):
    from .workload_geometry import transposition_path_distance, transposition_path_witness

    start = graph.start
    best = None
    window = report["goal_mode"] == "window"
    reachable = []
    for index, target in targets:
        check()
        distance = transposition_path_distance(paths, start, target, check)
        if distance is None:
            continue
        if best is None or (distance, index) < best[:2]:
            best = distance, index, target
        if window:
            reachable.append((distance, index, target))
    if best is None:
        report["status"] = "UNREACHABLE"
        return
    distance, index, target = best
    _prepare_analytic_path_output(distance, report, writer)
    if window:
        _write_swap_window(paths, graph, reachable, check, writer.add, report, writer.flush)
        return
    word = transposition_path_witness(paths, start, target, check)
    if word is None or len(word) != distance:
        raise RuntimeError("ANALYTIC_SWAP_DISTANCE_MISMATCH")
    writer.add(index, word)
    report["completed_through_length"] = distance


def _run_analytic_stars(stars, targets, check, report, writer):
    window = report["goal_mode"] == "window"
    reachable = []
    best = None
    for index, target in targets:
        relative = stars.project(target, check)
        if relative is None:
            continue
        distance = stars.distance(relative, check)
        if best is None or (distance, index) < best[:2]:
            best = distance, index, relative
        if window:
            reachable.append((distance, index, relative))
    if best is None:
        check()
        report["status"] = "UNREACHABLE"
        return

    distance, index, relative = best
    _prepare_analytic_path_output(distance, report, writer)
    if not window:
        word = tuple(stars.shortest_word(relative, check))
        if len(word) != distance or any(destination != position for position, destination in enumerate(relative)):
            raise RuntimeError("ANALYTIC_STAR_WITNESS_MISMATCH")
        writer.add(index, word)
        report["completed_through_length"] = distance
        return

    reachable.sort(key=lambda item: item[:2])
    parity = None not in stars.moves
    for length in range(distance, report["max_length"] + 1):
        check()
        for suffix, index, relative in reachable:
            if suffix > length:
                break
            if not parity or (length - suffix) % 2 == 0:
                _write_star_words(stars, relative, suffix, index, length, parity, check, writer.add)
        writer.flush()
        report["completed_through_length"] = length


def _write_star_words(stars, relative, distance, index, length, parity, check, add):
    if length == 0:
        add(index, ())
        return
    word = []
    frames = [(iter(enumerate(stars.moves)), distance)]
    while frames:
        check()
        choices, distance = frames[-1]
        choice = next(choices, None)
        if choice is None:
            frames.pop()
            if word:
                move = stars.moves[word.pop()]
                if move is not None:
                    pivot, spoke = move
                    relative[pivot], relative[spoke] = relative[spoke], relative[pivot]
            continue
        label, move = choice
        child_distance = distance if move is None else distance + stars.swap_delta(relative, *move)
        remaining = length - len(frames)
        if child_distance > remaining or (parity and (remaining - child_distance) % 2):
            continue
        if remaining == 0:
            add(index, (*word, label))
            continue
        if move is not None:
            pivot, spoke = move
            relative[pivot], relative[spoke] = relative[spoke], relative[pivot]
        word.append(label)
        frames.append((iter(enumerate(stars.moves)), child_distance))


def _run_analytic_product(product, graph, targets, check, report, writer):
    check()
    receipt=getattr(product,"binary_hull_receipt",None)
    if receipt is not None:report["binary_permutation_hull"]=receipt
    receipt=getattr(product,"regular_abelian_projected_receipt",None)
    if receipt is not None:report["regular_abelian_projected_path"]=receipt
    counted_windows=("analytic_commuting_separator_window","analytic_commuting_split_window",
                     "analytic_rectangular_word_window","analytic_component_quotient_window","analytic_symbolic_product_window",
                     "analytic_reversible_tuple_stabilizer_window")
    optional_counted_windows=("analytic_fitting_shared_window","analytic_binary_affine_normal_window","analytic_modular_affine_normal_window","analytic_regular_abelian_window")
    if product.backend in ("analytic_marker_window", "analytic_reversal_window",
                           *optional_counted_windows,*counted_windows):
        proof = product.proof
        witness=proof.nearest(targets, check)
        if witness is None:
            if product.backend in ("analytic_binary_affine_normal_window","analytic_modular_affine_normal_window"):report.update(product.evidence())
            report.update(proof.evidence(),status="UNREACHABLE",distance_backend=proof.backend)
            if product.backend in (*counted_windows,*optional_counted_windows):
                report["exact_window_word_count"]=0
            return
        distance, _, _, _ = witness
        if product.backend in (*counted_windows,*optional_counted_windows):
            report.update(product.evidence())
        report.update(proof.evidence(), projected_word_count=product.count,
                      distance_backend=proof.backend)
        if product.exact_count is not None:
            report["exact_window_word_count"] = product.exact_count
        _prepare_analytic_path_output(distance, report, writer)
        ids = {target: index for index, target in targets}
        exact_lengths=({row["length"]:row["count"] for row in product.facts["commuting_window_lengths"]}
                       if (product.backend in counted_windows or
                           product.backend in optional_counted_windows and product.exact_count is not None)
                       else None)
        for length in range(distance, report["max_length"] + 1):
            check()
            emitted=0
            if (product.backend in optional_counted_windows and exact_lengths is not None
                    and not exact_lengths.get(length)):
                report["completed_through_length"]=length
                continue
            if exact_lengths is not None and exact_lengths.get(length):
                writer.require_space(length)
            for word, terminal in product.candidates(length, check):
                emitted+=1
                if terminal is not None:
                    writer.add(terminal, word)
                    continue
                state = graph.start
                for label in word:
                    check()
                    state = graph.successor(state, label)
                index = ids.get(tuple(state))
                if index is not None:
                    writer.add(index, word)
            if exact_lengths is not None and emitted!=exact_lengths.get(length,0):
                raise RuntimeError("COMMUTING_WINDOW_OUTPUT_COUNT")
            writer.flush()
            report["completed_through_length"] = length
        return
    if product.backend in ("analytic_marker_path", "analytic_reversal_path", "analytic_fitting_shared_path", "analytic_binary_affine_normal_nearest", "analytic_modular_affine_normal_nearest", "analytic_regular_abelian_nearest", "analytic_commuting_separator_path", "analytic_commuting_split_path", "analytic_rectangular_reverse_path", "analytic_component_quotient_path", "analytic_symbolic_product_path", "analytic_reversible_tuple_stabilizer_path"):
        report.update(product.evidence())
    if report["goal_mode"] == "window":
        projected = sorted(product.path_targets(targets, check), key=lambda item: item[:2])
        if not projected:
            report["status"] = "UNREACHABLE"
            return
        _prepare_analytic_path_output(projected[0][0], report, writer)
        _write_product_window(product, projected, check, report, writer)
        return
    witness = product.nearest(targets, check)
    if witness is None:
        report["status"] = "UNREACHABLE"
        return
    distance, index, target, labels = witness
    _prepare_analytic_path_output(distance, report, writer)
    endpoint = graph.start
    word = []
    for label in labels:
        check()
        endpoint = graph.successor(endpoint, label)
        word.append(label)
    if len(word) != distance or tuple(endpoint) != target:
        raise RuntimeError("ANALYTIC_PRODUCT_WITNESS_MISMATCH")
    writer.add(index, word)
    report["completed_through_length"] = distance


def _write_product_window(product, targets, check, report, writer):
    if product.backend in ("analytic_matrix_radix", "analytic_matrix_scaled_digits", "analytic_matrix_phased_radix"):
        for length in range(report["d_min"], report["max_length"] + 1):
            check()
            if product.backend == "analytic_matrix_radix":
                writer.require_space(length)
            for distance, index, _, value in targets:
                if distance > length:
                    break
                if product.backend in ("analytic_matrix_scaled_digits", "analytic_matrix_phased_radix"):
                    if not product.accepts_length(distance, length):
                        continue
                    writer.require_space(length)
                for word in product.words(value, length, check):
                    writer.add(index, word)
            writer.flush()
            report["completed_through_length"] = length
        return

    exact_lengths=None
    if getattr(product,"regular_abelian_projected_receipt",None) is not None:
        from .independent_window_counts import count_independent_product_windows
        result=count_independent_product_windows(product,targets,report["max_length"],check)
        if result is not None:
            hist,work=result
            exact_lengths={d:hist[d] for d in range(report["d_min"],report["max_length"]+1)}
            report.update(exact_window_word_count=sum(exact_lengths.values()),
                          commuting_window_lengths=[dict(length=d,count=v) for d,v in exact_lengths.items()],
                          independent_window_count_work=work)
    @lru_cache(maxsize=16)
    def reverse_distances(component, target):
        return product.window_reverse_distances(component, target, check)

    initial = product.window_start()
    period = 1 if None in product.moves_by_label else 0
    for length in range(report["d_min"], report["max_length"] + 1):
        check()
        if exact_lengths is not None:
            if not exact_lengths[length]:
                report["completed_through_length"]=length
                continue
            writer.require_space(length)
        for distance, index, _, target in targets:
            if distance > length:
                break
            if length == 0:
                writer.add(index, ())
                continue
            if period and (length - distance) % period:
                continue
            prepared = tuple(reverse_distances(i, coordinate) for i, coordinate in enumerate(target))
            if not period:
                # Each local word has its own length residue; interleaving
                # adds their lengths, so this gcd is a necessary condition.
                period = math.gcd(*(local for _, local in prepared))
                if (length - distance) % period:
                    continue
            tables = tuple(table for table, _ in prepared)
            _write_product_words(product, initial, tables, distance, index, length, check, writer.add)
        writer.flush()
        if exact_lengths is not None and writer.counts[length]!=exact_lengths[length]:
            raise RuntimeError("INDEPENDENT_WINDOW_OUTPUT_COUNT")
        report["completed_through_length"] = length


def _write_product_words(product, initial, tables, distance, index, length, check, add):
    # Each original label changes at most one coordinate. The exact
    # directed suffix distance is the sum of the coordinate distances.
    states = list(initial)
    moves = product.moves_by_label
    frames = [(iter(enumerate(moves)), distance, None)]
    word = []
    while frames:
        check()
        choices, distance, restore = frames[-1]
        choice = next(choices, None)
        if choice is None:
            frames.pop()
            if restore is not None:
                axis, previous = restore
                states[axis] = previous
            if word:
                word.pop()
            continue
        label, move = choice
        next_distance = distance
        if move is not None:
            axis, action = move
            previous = states[axis]
            child = product.window_step(previous, action)
            try:
                child_distance = tables[axis][child]
            except KeyError:
                # A directed block can leave this target's reverse component.
                continue
            next_distance += child_distance - tables[axis][previous]
        remaining = length - len(frames)
        if next_distance > remaining:
            continue
        if remaining == 0:
            add(index, (*word, label))
            continue
        undo = None
        if move is not None:
            states[axis] = child
            undo = axis, previous
        word.append(label)
        frames.append((iter(enumerate(moves)), next_distance, undo))


def _write_swap_window(paths, graph, targets, check, add, report, flush):
    # Keep every generator ID, including repeated transpositions and identities.
    # Orient each edge along its position path for the inversion update.
    start = graph.start
    edges = {frozenset((a, b)): (a, b) for path, _ in paths for a, b in zip(path, path[1:])}
    moves = []
    for generator in graph.action["generators"]:
        check()
        changed = frozenset(position for position, source in enumerate(generator) if position != source)
        moves.append(edges[changed] if changed else None)

    projected = []
    for distance, index, target in targets:
        order = [0] * graph.state_elements
        for path, _ in paths:
            wanted = {}
            for slot, position in enumerate(path):
                check()
                wanted.setdefault(target[position], deque()).append(slot)
            for position in path:
                check()
                order[position] = wanted[start[position]].popleft()
        projected.append((distance, index, order))

    flips_parity = None not in moves and all(
        len({start[position] for position in path}) == len(path) for path, _ in paths
    )
    for length in range(report["d_min"], report["max_length"] + 1):
        check()
        candidates = [item for item in projected if item[0] <= length
                      and (not flips_parity or item[0] % 2 == length % 2)]
        if candidates:
            _write_swap_words(start, moves, candidates, length, check, add)
        flush()
        report["completed_through_length"] = length


def _write_swap_words(start, moves, targets, length, check, add):
    if length == 0:
        add(targets[0][1], ())
        return
    # Tokens of an equal symbol retain their path order. Swapping unequal
    # adjacent tokens changes exactly one inversion relative to each target.
    # The same swap undoes the update, so a frame needs no copy of the state
    # or of the target distances.
    tokens = list(range(len(start)))
    distances = [distance for distance, _, _ in targets]

    def swap(edge):
        if edge is None:
            return
        a, b = edge
        left, right = tokens[a], tokens[b]
        if start[left] == start[right]:
            return
        tokens[a], tokens[b] = right, left
        for i, (_, _, order) in enumerate(targets):
            distances[i] += 1 if order[left] < order[right] else -1

    frames = [iter(enumerate(moves))]
    word = []
    while frames:
        check()
        move = next(frames[-1], None)
        if move is None:
            frames.pop()
            if word:
                swap(moves[word.pop()])
            continue
        label, edge = move
        swap(edge)
        remaining = length - len(frames)
        if remaining:
            if min(distances) <= remaining:
                word.append(label)
                frames.append(iter(enumerate(moves)))
                continue
        elif 0 in distances:
            add(targets[distances.index(0)][1], (*word, label))
        swap(edge)


def _run_analytic_xor(orbit, graph, targets, check, report, writer):
    receipt=getattr(orbit,"binary_hull_receipt",None)
    if receipt is not None:report["binary_permutation_hull"]=receipt
    ranks = {}
    check()
    for index, state in targets:
        check()
        try:
            rank = orbit.encode(state)
        except ValueError:
            # The validated state is outside the certified reachable orbit.
            continue
        ranks[rank] = index, state
    if not ranks:
        report["status"] = "UNREACHABLE"
        return
    distance, index, rank, state = min(
        (orbit.distance(rank), index, rank, state) for rank, (index, state) in ranks.items()
    )
    _prepare_analytic_path_output(distance, report, writer)
    if report["goal_mode"] == "window":
        for length in range(distance, report["max_length"] + 1):
            _write_xor_words(orbit, ranks, length, check, writer.add)
            writer.flush()
            report["completed_through_length"] = length
        return
    labels = orbit.shortest_word(rank)
    endpoint = graph.start
    for label in labels:
        check()
        endpoint = graph.successor(endpoint, label)
    if len(labels) != distance or tuple(endpoint) != state:
        raise RuntimeError("ANALYTIC_XOR_WITNESS_MISMATCH")
    writer.add(index, labels)
    report["completed_through_length"] = distance


def _write_xor_words(orbit, targets, length, check, add):
    # XOR translation preserves the certified distance. Prune only when
    # every target is farther than the number of steps still available.
    # One frame per prefix keeps memory bounded by the word length.
    check()
    # If every move flips rank parity, a walk of this length can reach
    # only targets of that parity. Identity labels disable this shortcut.
    if all(mask.bit_count() & 1 for mask in orbit.masks):
        targets = {rank: target for rank, target in targets.items()
                   if (rank.bit_count() & 1) == (length & 1)}
        if not targets:
            return
    if length == 0:
        if 0 in targets:
            add(targets[0][0], ())
        return
    frames = [(0, iter(enumerate(orbit.masks)))]
    word = []
    while frames:
        check()
        rank, moves = frames[-1]
        move = next(moves, None)
        if move is None:
            frames.pop()
            if word:
                word.pop()
            continue
        label, mask = move
        child = rank ^ mask
        remaining = length - len(frames)
        if remaining == 0:
            if child in targets:
                add(targets[child][0], (*word, label))
        elif any(orbit.distance(child ^ target) <= remaining for target in targets):
            word.append(label)
            frames.append((child, iter(enumerate(orbit.masks))))


def solve(
    graph, *, start=None, targets, direction="forward", goal_mode="nearest", extra_steps=0,
    preset="balanced", devices=None, output, max_seconds=None, max_paths=None,
    max_output_bytes=None, distributed=None, lineage_dir=None, max_lineage_bytes=None,
    lineage_cache_bytes=8 << 20, native=None, _native_receipt=None, _started=None, _native_window_data=None,
    _native_window_files=None, _output_reserved=False, _analytic_xor=None, _analytic_swap=False,
    _analytic_product=None, _analytic_stars=None, _selection_timed_out=False, _marker_distance=None,
    _domain_exclusion=None, _direction_selection=None,
):
    """Search exact states with NVIDIA CUDA and write a streamed path artifact.

    Targets are an iterable of states. Duplicate states share the ID of their
    first occurrence in the deduplicated list in the report. For window
    searches, each distinct generator sequence ending at a target is included
    once if its length is at most the minimum distance plus extra_steps.
    With explicit distributed rank options, every rank participates and only
    rank zero returns the result and writes the output.
    Lineage is kept in temporary indexed files under lineage_dir or output.
    The lineage byte limit includes temporary sort runs and final indices.
    """
    started = perf_counter() if _started is None else _started
    deadline = _deadline(max_seconds, started)
    if direction == "auto":
        graph, targets = _graph_and_targets(graph, start, targets)
        start = None
        _direction_selection = _auto_nearest_direction(graph, targets, goal_mode)
        direction = _direction_selection["selected"]
    extra, preset, max_paths, max_output_bytes, max_lineage_bytes, lineage_cache_bytes = _path_options(
        direction=direction, goal_mode=goal_mode, extra_steps=extra_steps, preset=preset,
        max_paths=max_paths, max_output_bytes=max_output_bytes, max_lineage_bytes=max_lineage_bytes,
        lineage_cache_bytes=lineage_cache_bytes,
    )
    native_path = native is not None or _native_receipt is not None or _native_window_data is not None
    native_window = (native is not None or _native_window_data is not None) and goal_mode == "window"
    if native_path and (distributed is not None or goal_mode != "nearest" and not native_window):
        raise ValueError("NATIVE_PATH_REQUIRES_NEAREST")
    graph, states = _graph_and_targets(graph, start, targets)
    action = graph.action
    analytic_backend = (
        getattr(_analytic_xor, "backend", "analytic_xor") if _analytic_xor is not None else
        "analytic_swap_path" if _analytic_swap else
        "analytic_star_transpositions" if _analytic_stars is not None else
        _analytic_product.backend if _analytic_product is not None else
        "analytic_domain_exclusion" if _domain_exclusion is not None else
        "execution_selection" if _selection_timed_out else None
    )
    # Analytic solvers use the certified start orbit directly. In particular,
    # a binary action can be invertible on that orbit but singular outside it.
    reverse = inverse_action(graph) if direction == "bidirectional" and analytic_backend is None else None
    active_targets = _active_path_targets(graph, states, direction)
    try:
        import pyarrow as arrow
        import pyarrow.parquet as pq
    except ImportError as error:
        raise RuntimeError("PATH_SEARCH_REQUIRES_PYARROW") from error
    torch = None
    if analytic_backend is not None:
        devices = ()
    elif not native_path:
        try:
            import torch
        except ImportError as error:
            raise RuntimeError("PATH_SEARCH_REQUIRES_CUDA_TORCH") from error
        devices = _cuda_devices(torch, devices)
    elif native is not None:
        ordinals = native[2] if isinstance(native[2], tuple) else (native[2],)
        devices = tuple(f"cuda:{ordinal}" for ordinal in ordinals)

    def check():
        if deadline is not None and perf_counter() >= deadline:
            raise _Stopped("TIME_LIMIT")

    output = Path(output).resolve()
    window_lineage = (Path(lineage_dir).resolve()
                      if native is not None and native_window and active_targets and lineage_dir is not None
                      else None)
    graph_name = graph.to_dict()["name"]
    lrx = match_lrx(graph)
    report = {
        "schema": 1,
        "mode": "paths",
        "goal_mode": goal_mode,
        "direction": direction,
        "preset": preset,
        "backend": analytic_backend or (
                    "native_cuda_nccl" if _native_receipt is not None or _native_window_data is not None or native is not None and isinstance(native[2], tuple) else
                    "native_cuda" if native is not None else
                    "torch_cuda" if distributed is None else "torch_cuda_nccl"),
        "devices": [str(device) for device in devices],
        "graph_family": "LRX" if lrx else (graph_name or action["kind"]),
        "graph_sha256": graph.digest(),
        "generators_sha256": sha256(json.dumps(action, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "start_state": graph.start,
        "targets": states,
        "k": extra,
        "d_min": None,
        "max_length": None,
        "completed_through_length": None,
        "status": "COMPLETE",
        "stop_reason": None,
        "max_seconds": max_seconds,
        "max_paths": max_paths,
        "max_output_bytes": max_output_bytes,
        "lineage_storage": ("none" if analytic_backend is not None else
                            "native_predecessor_scan" if native_path and not native_window else "disk_csr"),
        "max_lineage_bytes": max_lineage_bytes,
        "lineage_cache_bytes": lineage_cache_bytes,
        "lineage_cache_peak_bytes": 0,
        "lineage_committed_csr_bytes": 0,
        "lineage_peak_bytes": 0,
    }
    if _direction_selection is not None:
        if _direction_selection["selected"] != direction:
            raise RuntimeError("PATH_DIRECTION_PLAN_MISMATCH")
        report["direction_selection"] = _direction_selection
    if native_path and preset == "maxmemory":
        report["capacity_slowdown_status"] = "UNVERIFIED"
    if action["kind"] == "permutation":
        report["n"] = graph.state_elements
    if lrx:
        report["r"] = lrx["r"]
    def prepare_writer():
        if not _output_reserved:
            _reserve_output(output, graph, lineage=window_lineage)
        return _ParquetPaths(output, max_paths, max_output_bytes, check, arrow, pq,
                             separate_lengths=goal_mode == "window" and preset == "maxmemory")

    def prepare_lineage():
        return DiskLineage(lineage_dir if lineage_dir is not None else output, max_lineage_bytes, lineage_cache_bytes)

    context = nullcontext() if distributed is None else connect(torch, devices, distributed, check)
    inference = torch.no_grad() if torch is not None else nullcontext()
    resource_errors = (_Stopped, torch.OutOfMemoryError) if torch is not None else (_Stopped,)
    with context as network, inference:
        if network is None:
            writer = prepare_writer()
        else:
            signature = {key: value for key, value in report.items() if key != "devices"}
            network.verify_identity(sha256(json.dumps(signature, sort_keys=True).encode()).digest())
            writer = network.step(prepare_writer if network.is_root else None, deadline=False)
            report["world_size"] = network.world
            report["process_group"] = "persistent" if distributed.get("persistent", False) else "per_query"
        batch_records = 65536 if preset == "balanced" else 8192
        add = writer.add if writer is not None else None
        store = None
        try:
            try:
                if _selection_timed_out:
                    raise _Stopped("TIME_LIMIT")
                elif _domain_exclusion is not None:
                    check()
                    report.update(status="UNREACHABLE", domain_exclusion=_domain_exclusion)
                elif _analytic_xor is not None:
                    _run_analytic_xor(_analytic_xor, graph, active_targets, check, report, writer)
                elif _analytic_swap:
                    _run_analytic_swap(_analytic_swap, graph, active_targets, check, report, writer)
                elif _analytic_stars is not None:
                    _run_analytic_stars(_analytic_stars, active_targets, check, report, writer)
                elif _analytic_product is not None:
                    _run_analytic_product(_analytic_product, graph, active_targets, check, report, writer)
                elif _native_receipt is not None:
                    _record_native_nearest(_native_receipt, graph, active_targets, check, add, report)
                elif _native_window_data is not None:
                    nearest, receipt, root, window_stop_reason = _native_window_data
                    _record_window_distance(nearest, graph, active_targets, check, report, _marker_distance)
                    distance = report["d_min"]
                    if distance is not None:
                        report["max_length"] = distance + extra
                    if receipt is not None:
                        target_ids = tuple(index for index, _ in active_targets)
                        _read_native_window(root, receipt, distance, distance + extra, target_ids,
                                            check, add, report, flush=writer.flush,
                                            owner_files=_native_window_files)
                    elif window_stop_reason is not None:
                        report.update(status="INCOMPLETE", stop_reason=window_stop_reason)
                elif not active_targets:
                    check()
                    report["status"] = "UNREACHABLE"
                elif native_window:
                    _run_native_window(native, graph, active_targets, window_lineage or output,
                                       deadline, check, add, report, writer.flush, _marker_distance)
                elif native is not None:
                    _run_native_nearest(native, graph, active_targets, output, deadline, check, add, report,
                                        bidirectional=direction == "bidirectional")
                else:
                    if network is None:
                        check()
                        store = prepare_lineage()
                        gpu = GpuLayers(torch, devices, graph, reverse, batch_records, check)
                    else:
                        store = network.step(prepare_lineage if network.is_root else None)
                        gpu = network.step(lambda: DistributedLayers(network, graph, reverse, batch_records))
                    _run(gpu, graph, active_targets, direction, goal_mode, extra, add, report, store)
            except resource_errors as error:
                reason = str(error) if isinstance(error, _Stopped) else "CUDA_MEMORY"
                report.update(status="INCOMPLETE", stop_reason=reason)
            finally:
                if store is not None:
                    report["lineage_peak_bytes"] = store.peak_bytes
                    report["lineage_committed_csr_bytes"] = store.csr_bytes
                    report["lineage_cache_peak_bytes"] = store.cache.peak
                    store.close()
            if network is None:
                artifact = writer.finish()
            else:
                artifact = network.step(writer.finish if writer is not None else None, deadline=False)
        except BaseException:
            if writer is not None:
                writer.abort()
            raise
    if writer is None:
        return None
    if artifact is not None:
        report.update(artifact)
    if writer.output_limited:
        report.update(status="INCOMPLETE", stop_reason="OUTPUT_LIMIT")
        completed = report["completed_through_length"]
        dropped = writer.dropped_from_length
        if artifact is None:
            report["completed_through_length"] = None
        elif completed is not None and dropped is not None and dropped <= completed:
            prefix = dropped - 1
            report["completed_through_length"] = prefix if prefix >= report["d_min"] else None
    report["counts"] = [{"length": length, "count": count} for length, count in sorted(writer.counts.items())]
    report["path_count"] = writer.total
    if (report["backend"]=="analytic_fitting_shared_window" and report["status"]=="COMPLETE"
            and "exact_window_word_count" not in report):
        # The optional pre-count may have declined, but a complete
        # verified artifact itself is an exact histogram. Never do this
        # for a resource-limited prefix.
        report["shared_window_count_before_output"]=report.get("shared_window_count_status")
        report["shared_window_count_status"]="EXACT_FROM_COMPLETE_OUTPUT"
        report["commuting_window_lengths"]=list(report["counts"])
        report["exact_window_word_count"]=writer.total
    report["elapsed_seconds"] = perf_counter() - started
    # JSON round-trip keeps the immediate result identical to the saved report.
    report = json.loads(json.dumps(report))
    staged = output / ".report.json.tmp"
    staged.write_text(json.dumps(report, sort_keys=True, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    staged.replace(output / "report.json")
    return PathSearchResult(graph, output, report)
