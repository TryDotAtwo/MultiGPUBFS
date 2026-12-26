"""Explicit outgoing CSR datasets and exact unsigned vertex IDs."""

from contextlib import ExitStack
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import accumulate
import json
from math import isfinite
from operator import index
import os
from pathlib import Path
from stat import S_ISREG
from struct import Struct
from string import hexdigits
from typing import Iterator


_U32_MAX = (1 << 32) - 1
_U64_MAX = (1 << 64) - 1
_HEADER = Struct("<8sQQQQ")
_WORD = Struct("<Q")
_MAGIC = b"MGCSR1\0\0"
_DATASET_DOMAIN = b"mgbfs-csr-dataset-v1\0"
_BACKEND = "EXPERIMENTAL_EXPLICIT_CSR_RANK_PUSH"
_RANK_REPORT = "report.json"
_ARCHIVE_FILE = "frontiers.u64le"
_ARCHIVE_FORMAT = "csr-frontier-u64le-v1"
_CHUNK_BYTES = 1 << 20
_CSR_BATCH = 4096
_PACKET_BATCH_ENV = "MGBFS_SEGMENT_CSR_PACKET_BATCH"
_LOCAL_CLAIM_ENV = "MGBFS_SEGMENT_CSR_LOCAL_CLAIM"
_REMOTE_ONLY_ABI = "segmented_compact_csr_remote_only_v1"
_REMOTE_ONLY_AUTO_ABI = "segmented_compact_csr_remote_only_auto_v1"
_REMOTE_ONLY_BATCH = "AUTO_REMOTE_ONLY_WITH_PACKET_BATCH"
_REMOTE_ONLY_POLICIES = ("AUTO_REMOTE_ONLY", _REMOTE_ONLY_BATCH)


def _uint(value, maximum=_U64_MAX):
    return type(value) is int and 0 <= value <= maximum


def _adaptive_packet_environment(env, world):
    # Keep the measured device-filter recipe independent of other transport arms.
    if (
        world < 2 or _PACKET_BATCH_ENV in env
        or env.get("MGBFS_SEGMENT_CSR_SENDER_FILTER") != "device"
        or env.get("MGBFS_SEGMENT_CSR_ADJACENCY", "auto") not in ("auto", "device")
        or env.get("MGBFS_SEGMENT_CSR_GATHER", "scalar") != "scalar"
        or env.get("MGBFS_SEGMENT_CSR_PARTITION", "stock") != "stock"
        or env.get("MGBFS_SEGMENT_PACKET_ROUTE_LOOKAHEAD", "0") != "0"
        or env.get("MGBFS_SEGMENT_PACKET_RING_SLOTS", "3") != "3"
        or env.get("MGBFS_SEGMENT_PACKET_RX_SLOTS", "3") != "3"
    ):
        return None
    return {**env, _PACKET_BATCH_ENV: "auto"}


def _csr_wire(env, world):
    """Normalize the transport settings consumed by both CSR launchers."""
    headerless = env.get("MGBFS_SEGMENT_CSR_HEADERLESS", "0")
    if headerless not in ("0", "1"):
        raise ValueError("CSR_HEADERLESS_OPTION")
    tx = env.get("MGBFS_SEGMENT_PACKET_RING_SLOTS", "3")
    rx = env.get("MGBFS_SEGMENT_PACKET_RX_SLOTS", "3")
    if world > 1 and (tx, rx) not in (("1", "1"), ("3", "1"), ("3", "3")):
        raise ValueError("CSR_PACKET_SLOT_GEOMETRY")
    if headerless == "1" and (world < 2 or (tx, rx) != ("3", "3")):
        raise ValueError("CSR_HEADERLESS_REQUIRES_RANKED_TX3_RX3")
    return dict(headerless=headerless == "1", tx_slots=int(tx) if world > 1 else 0,
                rx_slots=int(rx) if world > 1 else 0)


def _csr_route_policy(env, world, tune, capabilities):
    """Agree the policy before launch. Each rank admits its own adjacency."""
    # Older local workers silently turn the device sender filter off, and
    # local rank transport has no TX carousel. Validate forced settings even
    # with tuning disabled. The host tile filter has a usable local path.
    if world == 1 and env.get("MGBFS_SEGMENT_CSR_SENDER_FILTER") == "device":
        raise ValueError("CSR_DEVICE_SENDER_FILTER_REQUIRES_MULTIPLE_RANKS")
    batch = env.get(_PACKET_BATCH_ENV, "0")
    if batch not in ("0", "1", "auto"):
        raise ValueError("CSR_PACKET_BATCH_OPTION")
    if world == 1 and batch == "1":
        raise ValueError("CSR_PACKET_BATCH_REQUIRES_MULTIPLE_RANKS")
    if world != 2 and env.get("MGBFS_SEGMENT_CSR_PARTITION") == "binary":
        raise ValueError("CSR_BINARY_PARTITION_REQUIRES_TWO_RANKS")
    if tune != "auto":
        return "TUNING_DISABLED"
    if world < 2:
        return "UNMEASURED_GEOMETRY"
    if _LOCAL_CLAIM_ENV in env:
        return "EXPLICIT_LOCAL_CLAIM"
    if _adaptive_packet_environment(env, world) is not None:
        return "AUTO_PACKET_BATCH"
    # The remaining route uses a single remote endpoint. The stock
    # partition above supports independent destinations on each rank.
    if world != 2:
        return "UNMEASURED_GEOMETRY"
    compatible = {
        "CSR_SENDER_FILTER": "0", "CSR_GATHER": "scalar", "CSR_FILL": "staged",
        "CSR_PARTITION": "stock", "CSR_HEADERLESS": "0", "CSR_PACKET_BATCH": "0",
        "PACKET_RING_SLOTS": "3", "PACKET_RX_SLOTS": "3",
    }
    if (env.get("MGBFS_SEGMENT_CSR_ADJACENCY", "auto") not in ("auto", "device")
            or any(env.get("MGBFS_SEGMENT_" + key, value) != value for key, value in compatible.items())):
        return "INCOMPATIBLE_ROUTE_OPTIONS"
    # The first ABI alone is strict on a failed device upload. Do not enable
    # it for an ordinary call, even if a static capacity estimate looks good.
    if any(capabilities.get(key) is not True for key in (_REMOTE_ONLY_ABI, _REMOTE_ONLY_AUTO_ABI)):
        return "REMOTE_ONLY_AUTO_ABI_UNAVAILABLE"
    # Agree both choices together across ranks, including an explicit batch=0.
    # A forced gather (even scalar) disables native automatic endpoint splitting.
    # The device producer observes actual remote spans before enabling batching.
    if (_PACKET_BATCH_ENV not in env and "MGBFS_SEGMENT_CSR_GATHER" not in env
            and env.get("MGBFS_SEGMENT_PACKET_ROUTE_LOOKAHEAD", "0") == "0"):
        return _REMOTE_ONLY_BATCH
    return "AUTO_REMOTE_ONLY"


def _csr_compact_plan_bytes(window):
    """Base Plan::explicit_csr estimate, one peer and one shard per rank.

    Mirrors generic_distributed_memory.rs with_storage_layout and
    transport_queue_bytes for one TX/RX slot. The native arena separately
    admits optional pipeline slots, route scratch and actual allocations.
    """
    batch = 2 * window
    arena = batch * (8 + 8 + 8)  # state, gather, row metadata
    tables = 2 * batch * 8  # power-of-two batch
    packet = window * (32 + 8)  # record and vertex
    exchange = 2 * (packet + 8)
    producer = 2 * packet + 2 * 4 + 8
    return arena + tables + exchange + producer + 2 * 4 + 98 + 2 * 20


def _csr_batch(dataset, policy, inventory, *, resident_batch=None):
    """Choose one bounded packet window across the ordered rank inventory.

    The stock two-rank compact queue holds half the batch. Use the larger
    windows only when all shards have enough edge work and free physical
    VRAM. The native constructor still admits the actual live working set.
    """
    if policy not in _REMOTE_ONLY_POLICIES or len(dataset.shards) != 2 or inventory is None:
        return _CSR_BATCH
    edges = min(shard.edge_count for shard in dataset.shards)
    if edges <= _CSR_BATCH:
        return _CSR_BATCH
    # The compact queue is half a batch. A larger batch cannot reduce
    # the number of chunks once all edges fit in one. Round up to the
    # first whole batch that can do so, within the existing window cap.
    window = min(32768, 1 << ((edges - 1).bit_length() - 1))
    rows = inventory()
    # Inventory already excludes the immutable GPU adjacency of a live
    # generation. Do not charge it twice or enlarge its admitted window.
    previous = resident_batch() if resident_batch is not None else None
    if previous is not None:
        batch, peaks = previous
        # Same generation, graph, route and batch only. The native
        # construction peak already includes planes and packet scratch.
        # csr_snapshot_fits checks the same sum again after pool trimming.
        if len(rows) != len(dataset.shards) or len(peaks) != len(rows):
            return _CSR_BATCH
        for row, peak in zip(rows, peaks, strict=True):
            free = row.get("physical_free_bytes")
            reserve = row.get("additional_reserve_bytes")
            if (not _uint(peak) or not peak or not _uint(free) or not _uint(reserve)
                    or free < peak + reserve):
                return _CSR_BATCH
        return batch
    if len(rows) != 2:
        return _CSR_BATCH
    for row, shard in zip(rows, dataset.shards, strict=True):
        free = row.get("physical_free_bytes")
        vertices = shard.source_end - shard.source_begin
        planes = 24 * ((vertices + 63) // 64)
        reserve = row.get("additional_reserve_bytes")
        if not _uint(free) or not _uint(reserve):
            return _CSR_BATCH
        # Bound the same power-of-two window on every rank. A rank that
        # misses the edge-derived target may still fit a smaller full window.
        upload = shard._byte_length
        available = free - upload - planes - reserve
        while window > _CSR_BATCH // 2 and available < _csr_compact_plan_bytes(window):
            window //= 2
        if window <= _CSR_BATCH // 2:
            return _CSR_BATCH
    return 2 * window


def _csr_route_environment(env, policy):
    if policy in _REMOTE_ONLY_POLICIES:
        env = {**env, _LOCAL_CLAIM_ENV: "auto"}
    if policy in ("AUTO_PACKET_BATCH", _REMOTE_ONLY_BATCH):
        env = {**env, _PACKET_BATCH_ENV: "auto"}
    return env


def _record_csr_route(result, policy):
    if policy in ("AUTO_PACKET_BATCH", _REMOTE_ONLY_BATCH):
        result.report["csr_packet_batching_selection"] = _adaptive_packet_receipt(result.rank_reports)
    # Endpoint and packet eligibility can differ on each device. Keep the
    # endpoint receipt independent of the stream of actual batched sends.
    if policy == _REMOTE_ONLY_BATCH:
        policy = "AUTO_REMOTE_ONLY"
    ranks = []
    for rank, report in enumerate(result.rank_reports):
        packet = report.get("segment_memory", {}).get("packet_transport") or {}
        adjacency = packet.get("csr_adjacency") or {}
        eligible = adjacency.get("csr_auto_remote_only") is True
        selected = (adjacency.get("device_fill") == "fused_remote_only"
                    and adjacency.get("device_fill_symbol") == "mgbfs_" + _REMOTE_ONLY_ABI
                    and adjacency.get("csr_local_claim") is True)
        windows = adjacency.get("csr_mixed_route_windows")
        auto = policy == "AUTO_REMOTE_ONLY" and eligible and selected
        direct_edges = adjacency.get("csr_local_direct_edges")
        shard_edges = adjacency.get("csr_shard_edges")
        local = (policy == "AUTO_REMOTE_ONLY" and eligible
                 and adjacency.get("device_fill") == "direct_local"
                 and adjacency.get("device_fill_symbol") == "mgbfs_csr_claim_local_v1"
                 and adjacency.get("csr_local_claim_scope") == "entire_shard"
                 and adjacency.get("csr_local_claim") is True
                 and _uint(shard_edges) and shard_edges > 0
                 and shard_edges == adjacency.get("csr_shard_local_edges"))
        ranks.append({
            "rank": rank, "placement": adjacency.get("placement"), "fill": adjacency.get("device_fill"),
            "reason": adjacency.get("csr_local_claim_reason"), "shard_edges": adjacency.get("csr_shard_edges"),
            "shard_local_edges": adjacency.get("csr_shard_local_edges"),
            "direct_local_edges": direct_edges,
            "auto_local_shard_selected": local,
            "auto_local_shard_exercised": local and _uint(direct_edges) and direct_edges > 0,
            "mixed_route_windows": windows,
            "allocated_window_edges": adjacency.get("csr_allocated_window_edges"),
            "auto_remote_only_selected": auto,
            "auto_remote_only_exercised": auto and _uint(windows) and windows > 0,
        })
    result.report["csr_endpoint_selection"] = {
        "policy": policy, "speed_status": "UNVERIFIED", "ranks": ranks,
    }


def _adaptive_packet_receipt(rank_reports):
    ranks = []
    for rank, report in enumerate(rank_reports):
        packet = report.get("segment_memory", {}).get("packet_transport") or {}
        batching = packet.get("csr_packet_batch") or {}
        adjacency = packet.get("csr_adjacency") or {}
        sender_filter = packet.get("csr_sender_filter") or {}
        layers = batching.get("committed_batched_layers")
        eligible = batching.get("auto_eligible")
        if batching.get("mode") != "auto" or type(eligible) is not bool or not _uint(layers):
            status = "WORKER_POLICY_UNAVAILABLE"
        elif not eligible:
            status = "INELIGIBLE"
        else:
            status = "ACTIVE" if layers else "DORMANT"
        ranks.append({
            "rank": rank,
            "status": status,
            "mode": batching.get("mode"),
            "committed_batched_layers": layers,
            "first_batched_source_depth": batching.get("first_batched_source_depth"),
            "committed_remote_spans": batching.get("committed_remote_spans"),
            "committed_packets": batching.get("committed_packets"),
            "committed_shadow_packets": batching.get("committed_shadow_packets"),
            "expired_flushes": batching.get("expired_flushes"),
            "peak_staging_micros": batching.get("peak_staging_micros"),
            "adjacency": adjacency.get("placement"),
            "adjacency_reason": adjacency.get("reason"),
            "sender_filter": sender_filter.get("strategy"),
            "tx_slots": packet.get("tx_exchange_slots"),
            "rx_slots": packet.get("rx_exchange_slots"),
        })
    return {"requested_mode": "auto", "ranks": ranks}


def _hex(value, length):
    return isinstance(value, str) and len(value) == length and all(c in hexdigits for c in value)


def _shard_bytes(begin, end, edges):
    return _HEADER.size + _WORD.size * (end - begin + 1 + edges)


def _csr_integer(value, lower, upper, error, position=None):
    if type(value) is not int:
        try:
            # Some array scalar types expose an integer index for boolean values.
            if isinstance(value, bool) or getattr(getattr(value, "dtype", None), "kind", None) == "b":
                raise TypeError
            value = index(value)
        except TypeError as cause:
            where = "" if position is None else f" index={position}"
            raise ValueError(f"{error}{where}") from cause
    if not lower <= value <= upper:
        where = "" if position is None else f" index={position}"
        raise ValueError(f"{error}{where}")
    return value


def _local_offsets(offsets, begin, end, first, last):
    yield 0
    previous = first
    for row in range(begin + 1, end):
        previous = _csr_integer(offsets[row], previous, last, "CSR_INPUT_OFFSET", row)
        yield previous - first
    yield last - first


def _write_words(stream, digest, words, scratch):
    position = 0
    for value in words:
        _WORD.pack_into(scratch, position, value)
        position += _WORD.size
        if position == len(scratch):
            stream.write(scratch)
            digest.update(scratch)
            position = 0
    if position:
        tail = scratch[:position]
        stream.write(tail)
        digest.update(tail)


def _write_integer_buffer(stream, digest, sequence, begin, end, upper, scratch, *, base=None):
    """Write contiguous integer arrays in bounded chunks, preserving error indices."""
    if end - begin < 4096:
        return False
    try:
        view = memoryview(sequence)
    except TypeError:
        return False
    if view.ndim != 1 or not view.c_contiguous or view.format not in tuple("bBhHiIlLqQ"):
        return False
    try:
        import numpy as np
    except ImportError:
        return False
    source = np.asarray(view)
    words = np.frombuffer(scratch, dtype="<u8")
    previous = base
    for start in range(begin, end, len(words)):
        values = source[start:min(end, start + len(words))]
        # Copy once. Signed negatives convert to large unsigned values;
        # check the original sign too, including at the u64 boundary.
        out = words[:len(values)]
        out[:] = values
        bad = out > upper
        if source.dtype.kind == "i":
            bad |= values < 0
        if base is not None:
            bad[0] |= out[0] < np.uint64(previous)
            bad[1:] |= out[1:] < out[:-1]
            previous = int(out[-1])
            out -= np.uint64(base)
        if bad.any():
            error = "CSR_INPUT_OFFSET" if base is not None else "CSR_INPUT_DESTINATION"
            raise ValueError(f"{error} index={start + int(bad.argmax())}")
        block = scratch[:out.nbytes]
        stream.write(block)
        digest.update(block)
    return True


@dataclass(frozen=True)
class CsrShard:
    """One immutable MGCSR1 file and the contiguous vertex interval it owns."""

    path: Path
    source_begin: int
    source_end: int
    edge_count: int
    sha256: str

    def __post_init__(self):
        if (not _uint(self.source_begin) or not _uint(self.source_end)
                or self.source_begin >= self.source_end or not _uint(self.edge_count)):
            raise ValueError("CSR_SHARD_BOUNDS")
        if self._byte_length > _U64_MAX:
            raise ValueError("CSR_SHARD_LENGTH")
        if not _hex(self.sha256, 64):
            raise ValueError("CSR_SHARD_SHA256")
        if self.path == "":
            raise ValueError("CSR_SHARD_PATH")
        object.__setattr__(self, "path", Path(self.path).resolve())
        object.__setattr__(self, "sha256", self.sha256.lower())

    @property
    def _byte_length(self):
        return _shard_bytes(self.source_begin, self.source_end, self.edge_count)

    def _check_local_header(self, vertex_count):
        # The native rank verifies the SHA-256, offsets and destinations in
        # one streaming pass and retains that same opened input.
        if not self.path.is_file():
            raise ValueError(f"CSR_SHARD_FILE path={self.path}")
        with self.path.open("rb") as stream:
            info = os.fstat(stream.fileno())
            if not S_ISREG(info.st_mode) or info.st_size != self._byte_length:
                raise ValueError(f"CSR_SHARD_LENGTH path={self.path}")
            header = _HEADER.pack(
                _MAGIC, vertex_count, self.source_begin, self.source_end, self.edge_count,
            )
            if stream.read(_HEADER.size) != header:
                raise ValueError(f"CSR_SHARD_HEADER path={self.path}")


@dataclass(frozen=True)
class CsrDataset:
    """A directed graph sharded by source ID, in physical rank order."""

    vertex_count: int
    shards: tuple[CsrShard, ...]
    edge_count: int = field(init=False)
    identity: str = field(init=False)
    _snapshot_max_bytes: int | None = field(default=None, init=False, repr=False)

    def session_snapshot(self, *, max_bytes):
        """Request one sealed Linux memfd per local resident worker.

        The bound covers the sum of MGCSR file lengths, not page rounding,
        scratch or GPU storage. Reserve that much additional host RAM.
        First access copies and fully verifies the files. Subsequent calls
        with the same ordered dataset and cap use those immutable bytes,
        even if source contents change. Keep files and headers available
        for local preflight and reconstruction after eviction. Replacing
        the dataset, releasing workers or closing the session drops the copy.
        """
        if not _uint(max_bytes) or max_bytes < sum(s._byte_length for s in self.shards):
            raise ValueError("CSR_SNAPSHOT_BUDGET")
        frozen = CsrDataset(self.vertex_count, self.shards)
        object.__setattr__(frozen, "_snapshot_max_bytes", max_bytes)
        return frozen

    def __post_init__(self):
        if not _uint(self.vertex_count) or self.vertex_count == 0:
            raise ValueError("CSR_DATASET_BOUNDS")
        shards = tuple(self.shards)
        if not shards or len(shards) > 128 or any(not isinstance(shard, CsrShard) for shard in shards):
            raise ValueError("CSR_DATASET_SHARDS")

        digest = sha256(_DATASET_DOMAIN)
        digest.update(_WORD.pack(self.vertex_count))
        end = edge_count = 0
        for shard in shards:
            if shard.source_begin != end or shard.source_end > self.vertex_count:
                raise ValueError("CSR_DATASET_OWNERS")
            end = shard.source_end
            edge_count += shard.edge_count
            digest.update(_WORD.pack(end))
            digest.update(_WORD.pack(shard.edge_count))
            digest.update(bytes.fromhex(shard.sha256))
        if end != self.vertex_count:
            raise ValueError("CSR_DATASET_OWNERS")
        if edge_count > _U64_MAX:
            raise ValueError("CSR_DATASET_EDGE_COUNT")
        object.__setattr__(self, "shards", shards)
        object.__setattr__(self, "edge_count", edge_count)
        object.__setattr__(self, "identity", digest.hexdigest())

    @classmethod
    def from_files(cls, paths):
        """Describe existing MGCSR1 files in rank order by hashing them once."""
        paths = tuple(Path(path).resolve() for path in paths)
        if not 1 <= len(paths) <= 128:
            raise ValueError("CSR_DATASET_SHARDS")

        def describe(path):
            if not path.is_file():
                raise ValueError(f"CSR_SHARD_FILE path={path}")
            with path.open("rb") as stream:
                info = os.fstat(stream.fileno())
                header = stream.read(_HEADER.size)
                if not S_ISREG(info.st_mode) or len(header) != _HEADER.size:
                    raise ValueError(f"CSR_SHARD_HEADER path={path}")
                magic, domain, begin, end, edges = _HEADER.unpack(header)
                if magic != _MAGIC or not begin < end <= domain:
                    raise ValueError(f"CSR_SHARD_HEADER path={path}")
                length = _shard_bytes(begin, end, edges)
                if length > _U64_MAX or info.st_size != length:
                    raise ValueError(f"CSR_SHARD_LENGTH path={path}")
                digest = sha256(header)
                total = len(header)
                while block := stream.read(_CHUNK_BYTES):
                    total += len(block)
                    if total > length:
                        raise ValueError(f"CSR_SHARD_LENGTH path={path}")
                    digest.update(block)
                if total != length:
                    raise ValueError(f"CSR_SHARD_LENGTH path={path}")
            return domain, CsrShard(path, begin, end, edges, digest.hexdigest())

        # Independent descriptors and hash streams. Consume results in rank
        # order so that completion order cannot change ownership or identity.
        with ExitStack() as stack:
            workers = min(8, len(paths), os.cpu_count() or 1)
            if workers > 1 and any(p.is_file() and p.stat().st_size >= 64 << 20 for p in paths):
                from concurrent.futures import ThreadPoolExecutor
                pool = stack.enter_context(ThreadPoolExecutor(max_workers=workers))
                rows = pool.map(describe, paths)
            else:
                rows = map(describe, paths)
            vertex_count = None
            shards = []
            for rank, (domain, shard) in enumerate(rows):
                if vertex_count is not None and domain != vertex_count:
                    raise ValueError(f"CSR_SHARD_HEADER path={shard.path}")
                if (shard.source_begin != (shards[-1].source_end if shards else 0)
                        or (rank == len(paths) - 1 and shard.source_end != domain)):
                    raise ValueError("CSR_DATASET_OWNERS")
                vertex_count = domain
                shards.append(shard)
        return cls(vertex_count, tuple(shards))

    @classmethod
    def from_csr(cls, offsets, destinations, directory, *, shards):
        """Write ordinary outgoing CSR arrays as rank-local MGCSR1 files.

        Inputs must be stable, sized, indexable sequences of integers. The
        partition balances vertex counts across nonempty contiguous intervals.
        The directory must not exist. Its parent must already exist.
        """
        vertex_count = len(offsets) - 1
        if not 1 <= vertex_count <= _U64_MAX:
            raise ValueError("CSR_DATASET_BOUNDS")
        edge_count = len(destinations)
        rank_count = _csr_integer(shards, 1, min(vertex_count, 128), "CSR_DATASET_SHARDS")
        first = _csr_integer(offsets[0], 0, 0, "CSR_INPUT_OFFSET", 0)
        terminal = _csr_integer(
            offsets[vertex_count], edge_count, edge_count, "CSR_INPUT_OFFSET", vertex_count,
        )
        width, remainder = divmod(vertex_count, rank_count)
        directory = Path(directory).absolute()
        written = []
        begin = 0
        scratch = memoryview(bytearray(_CHUNK_BYTES))
        with ExitStack() as rollback:
            directory.mkdir()
            rollback.callback(directory.rmdir)
            for rank in range(rank_count):
                end = begin + width + (rank < remainder)
                # The end offset is needed for the header. Each boundary is
                # read once and carried to the next shard as its start offset.
                last = terminal if end == vertex_count else _csr_integer(
                    offsets[end], first, terminal, "CSR_INPUT_OFFSET", end,
                )
                local_edges = last - first
                length = _shard_bytes(begin, end, local_edges)
                if length > _U64_MAX:
                    raise ValueError("CSR_SHARD_LENGTH")
                path = directory / f"rank-{rank}.mgcsr"
                header = _HEADER.pack(_MAGIC, vertex_count, begin, end, local_edges)
                digest = sha256(header)
                with path.open("xb") as stream:
                    rollback.callback(path.unlink, missing_ok=True)
                    stream.write(header)
                    if not _write_integer_buffer(stream, digest, offsets, begin, end+1, last, scratch, base=first):
                        _write_words(stream, digest, _local_offsets(offsets, begin, end, first, last), scratch)
                    if not _write_integer_buffer(stream, digest, destinations, first, last, vertex_count-1, scratch):
                        ids = (
                            _csr_integer(destinations[edge], 0, vertex_count - 1, "CSR_INPUT_DESTINATION", edge)
                            for edge in range(first, last)
                        )
                        _write_words(stream, digest, ids, scratch)
                    stream.flush()
                    if os.fstat(stream.fileno()).st_size != length:
                        raise ValueError(f"CSR_SHARD_LENGTH path={path}")
                written.append(CsrShard(path, begin, end, local_edges, digest.hexdigest()))
                begin, first = end, last
            dataset = cls(vertex_count, tuple(written))
            rollback.pop_all()
        return dataset

    def _root_owner(self, root):
        if not _uint(root) or root >= self.vertex_count:
            raise ValueError("CSR_ROOT_RANGE")
        return next(rank for rank, shard in enumerate(self.shards) if root < shard.source_end)

    def native_manifest(self, root, devices, batch, max_seconds, packet_job_token, archive_layers):
        """Prepare the common native manifest after a cheap local file check."""
        manifest = self._native_manifest(root, devices, batch, max_seconds, packet_job_token, archive_layers)
        for shard in self.shards:
            shard._check_local_header(self.vertex_count)
        return manifest

    def _native_manifest(self, root, devices, batch, max_seconds, packet_job_token, archive_layers):
        self._root_owner(root)
        devices = tuple(devices)
        if (len(devices) != len(self.shards) or not 1 <= len(devices) <= 128
                or any(not _uint(device, _U32_MAX) for device in devices)):
            raise ValueError("CSR_MANIFEST_GEOMETRY")
        if not _uint(batch, _U32_MAX) or batch == 0:
            raise ValueError("CSR_MANIFEST_BATCH")
        if max_seconds is None:
            max_seconds = 0
        if not _uint(max_seconds):
            raise ValueError("INVALID_MAX_SECONDS")
        if not _hex(packet_job_token, 32):
            raise ValueError("SEGMENT_PACKET_JOB_TOKEN_INVALID")
        if type(archive_layers) is not bool:
            raise ValueError("CSR_MANIFEST_ARCHIVE_LAYERS")

        return {
            "schema": 1,
            "vertex_count": self.vertex_count,
            "root": root,
            "devices": list(devices),
            "batch": batch,
            "max_seconds": max_seconds,
            "packet_job_token": packet_job_token.lower(),
            "assets": [
                {"source_begin": shard.source_begin, "source_end": shard.source_end,
                 "edge_count": shard.edge_count, "sha256": shard.sha256}
                for shard in self.shards
            ],
            "archive_layers": archive_layers,
            **({"snapshot_max_bytes": self._snapshot_max_bytes} if self._snapshot_max_bytes is not None else {}),
        }


@dataclass(frozen=True)
class CsrTraversalResult:
    """A committed BFS result with optional immutable rank-local frontier files."""

    output: Path
    report: dict

    def _write_report(self):
        temporary = self.output / ".report.json.tmp"
        temporary.write_text(json.dumps(self.report, indent=2), encoding="utf-8")
        temporary.replace(self.output / _RANK_REPORT)

    @property
    def status(self):
        return self.report["status"]

    @property
    def reason(self):
        return self.report["reason"]

    @property
    def root(self):
        return self.report["root"]

    @property
    def layer_sizes(self):
        return tuple(self.report["layer_sizes"])

    @property
    def visited_count(self):
        return self.report["visited_count"]

    @property
    def completed_through_depth(self):
        return self.report["completed_through_depth"]

    @property
    def archive_through_depth(self):
        return self.report["archive_through_depth"]

    @property
    def backend(self):
        return self.report["backend"]

    @property
    def rank_reports(self):
        return tuple(self.report["rank_reports"])

    @property
    def bfs_seconds(self):
        return self.report["bfs_seconds"]

    @property
    def setup_seconds(self):
        return self.report["setup_seconds"]

    @property
    def layer_committed_seconds(self):
        return tuple(self.report["layer_committed_seconds"])

    def iter_ids(self, depth: int) -> Iterator[int]:
        """Yield exact IDs at depth from each rank in rank order.

        Each immutable file's SHA-256 comes from the native writer. Iteration
        checks the byte length and checks each decoded ID against its owner
        interval. It reads only the requested layer.
        """
        if not _uint(depth):
            raise ValueError("CSR_ARCHIVE_INVALID_DEPTH")
        if self.report["result_contract"] != "layer_counts_and_rank_frontiers":
            raise RuntimeError("CSR_ARCHIVE_NOT_SAVED")
        last = self.archive_through_depth
        if last is None or depth > last:
            raise IndexError(f"CSR_ARCHIVE_DEPTH_UNAVAILABLE depth={depth} completed_through_depth={last}")
        for receipt, rank in zip(self.report["rank_receipts"], self.rank_reports, strict=True):
            metadata = rank["frontier_archive"]
            offsets = receipt["frontier_byte_offsets"]
            begin, end = rank["source_extent"]
            directory = _under_output(self.output, self.output / Path(receipt["report"]).parent)
            path = _rank_file(directory, _ARCHIVE_FILE)
            with path.open("rb") as stream:
                _check_archive_size(stream, metadata["byte_length"], rank["rank"])
                stream.seek(offsets[depth])
                remaining = offsets[depth + 1] - offsets[depth]
                while remaining:
                    size = min(remaining, _CHUNK_BYTES)
                    block = stream.read(size)
                    if len(block) != size:
                        raise RuntimeError(f"CSR_ARCHIVE_SHORT_READ rank={rank['rank']} depth={depth}")
                    for (vertex,) in _WORD.iter_unpack(block):
                        if not begin <= vertex < end:
                            raise RuntimeError(f"CSR_ARCHIVE_VERTEX_OWNER rank={rank['rank']} depth={depth}")
                        yield vertex
                    remaining -= size
                _check_archive_size(stream, metadata["byte_length"], rank["rank"])


def _under_output(output, path):
    resolved = path.resolve()
    if resolved == output or not resolved.is_relative_to(output):
        raise RuntimeError("CSR_RANK_OUTPUT_LOCATION")
    return resolved


def _rank_file(directory, name):
    path = directory / name
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"CSR_RANK_FILE path={path}")
    return path


def _seconds(value):
    return type(value) in (int, float) and 0 <= value <= _U64_MAX and isfinite(value)


def _check_archive_size(stream, expected, rank):
    info = os.fstat(stream.fileno())
    if not S_ISREG(info.st_mode) or info.st_size != expected:
        raise RuntimeError(f"CSR_ARCHIVE_SIZE rank={rank} expected={expected} actual={info.st_size}")


def _validate_archive(directory, report, layer_sizes, owner):
    rank = report["rank"]
    metadata = report.get("frontier_archive")
    if (not isinstance(metadata, dict) or metadata.get("format") != _ARCHIVE_FORMAT
            or metadata.get("file") != _ARCHIVE_FILE or not _hex(metadata.get("sha256"), 64)):
        raise RuntimeError(f"CSR_ARCHIVE_METADATA rank={rank}")
    rows = metadata.get("rows_by_depth")
    byte_length = metadata.get("byte_length")
    last = metadata.get("completed_through_depth")
    expected_layers = len(layer_sizes) - (report["reason"] == "CSR_FRONTIER_ARCHIVE_WRITE")
    if (not isinstance(rows, list) or len(rows) != expected_layers
            or any(not _uint(n) or n > layer_sizes[depth] for depth, n in enumerate(rows))
            or (rows and (not _uint(last) or last != len(rows) - 1 or rows[0] != int(rank == owner)))
            or (not rows and last is not None)):
        raise RuntimeError(f"CSR_ARCHIVE_LAYER_METADATA rank={rank}")
    offsets = [count * _WORD.size for count in accumulate(rows, initial=0)]
    begin, end = report["source_extent"]
    if not _uint(byte_length) or byte_length != offsets[-1] or byte_length > (end - begin) * _WORD.size:
        raise RuntimeError(f"CSR_ARCHIVE_LAYER_METADATA rank={rank}")
    path = _rank_file(directory, _ARCHIVE_FILE)
    with path.open("rb") as stream:
        _check_archive_size(stream, byte_length, rank)
    return rows, offsets


def collect_csr_result(dataset, root, output, rank_paths, archive_layers, *, devices=None):
    """Merge finalized rank receipts without transferring or rehashing payloads."""
    owner = dataset._root_owner(root)
    output = Path(output).resolve()
    rank_paths = tuple(map(Path, rank_paths))
    world = len(dataset.shards)
    devices = None if devices is None else tuple(devices)
    if (len(rank_paths) != world or type(archive_layers) is not bool
            or (devices is not None and (len(devices) != world
                                         or any(not _uint(device, _U32_MAX) for device in devices)))):
        raise RuntimeError("CSR_RANK_GEOMETRY")
    contract = "layer_counts_and_rank_frontiers" if archive_layers else "layer_counts"
    reports, receipts, local_rows = [], [], []
    used_directories = set()
    expected = {
        "schema": 1, "world": world, "vertex_count": dataset.vertex_count,
        "edge_count": dataset.edge_count, "root": root, "root_owner": owner,
    }
    agreed = ("status", "reason", "layer_sizes", "visited_count", "completed_through_depth", "plan")
    for rank, (path, shard) in enumerate(zip(rank_paths, dataset.shards)):
        directory = _under_output(output, path.parent if path.name == _RANK_REPORT else path)
        if directory in used_directories:
            raise RuntimeError("CSR_RANK_OUTPUT_DUPLICATE")
        used_directories.add(directory)
        path = _rank_file(directory, _RANK_REPORT)
        with path.open("rb") as stream:
            report = json.load(stream)
        extent = [shard.source_begin, shard.source_end]
        if (not isinstance(report, dict)
                or any(not _uint(report.get(key)) or report[key] != value for key, value in expected.items())
                or not _uint(report.get("rank")) or report["rank"] != rank
                or not _uint(report.get("device"), _U32_MAX)
                or (devices is not None and report["device"] != devices[rank])
                or not isinstance(report.get("source_extent"), list)
                or any(not _uint(end) for end in report["source_extent"])
                or report["source_extent"] != extent
                or report.get("csr_dataset_identity") != dataset.identity
                or report.get("backend") != _BACKEND
                or report.get("result_contract") != contract):
            raise RuntimeError(f"CSR_RANK_IDENTITY rank={rank}")
        if (dataset._snapshot_max_bytes is not None
                and (report.get("csr_setup") or {}).get("sealed_snapshot") is not True):
            raise RuntimeError(f"CSR_SNAPSHOT_NOT_CONFIRMED rank={rank}")

        layers = report.get("layer_sizes")
        visited = report.get("visited_count")
        completed = report.get("completed_through_depth")
        status = report.get("status")
        reason = report.get("reason")
        if (not isinstance(layers, list) or not layers or layers[0] != 1
                or any(not _uint(size) or size == 0 for size in layers)
                or not _uint(visited) or visited != sum(layers) or visited > dataset.vertex_count
                or not _uint(completed) or completed != len(layers) - 1
                or status not in ("COMPLETE", "INCOMPLETE")
                or not isinstance(reason, str) or not reason
                or (status == "COMPLETE") != (reason == "FRONTIER_EXHAUSTED")
                or not isinstance(report.get("plan"), dict)
                or (reports and any(report[key] != reports[0][key] for key in agreed))):
            raise RuntimeError(f"CSR_RANK_LAYER_CONSENSUS rank={rank}")
        times = report.get("layer_committed_seconds")
        bfs_seconds = report.get("bfs_seconds")
        if (not isinstance(times, list) or len(times) != len(layers)
                or any(not _seconds(t) for t in times)
                or any(t1 > t2 for t1, t2 in zip(times, times[1:]))
                or not _seconds(bfs_seconds) or bfs_seconds < times[-1]
                or not _seconds(report.get("setup_seconds"))):
            raise RuntimeError(f"CSR_RANK_TIMINGS rank={rank}")

        receipt = {"rank": rank, "report": path.relative_to(output).as_posix()}
        if archive_layers:
            rows, offsets = _validate_archive(directory, report, layers, owner)
            local_rows.append(rows)
            receipt["frontier_archive"] = (directory / _ARCHIVE_FILE).relative_to(output).as_posix()
            receipt["frontier_byte_offsets"] = offsets
        elif "frontier_archive" in report or reason == "CSR_FRONTIER_ARCHIVE_WRITE":
            raise RuntimeError(f"CSR_ARCHIVE_UNEXPECTED rank={rank}")
        reports.append(report)
        receipts.append(receipt)

    first = reports[0]
    archive_through_depth = None
    if archive_layers:
        for depth, rows in enumerate(zip(*local_rows)):
            if sum(rows) != first["layer_sizes"][depth]:
                raise RuntimeError(f"CSR_ARCHIVE_GLOBAL_LAYER_ROWS depth={depth}")
            archive_through_depth = depth
    report = {
        **expected,
        **{key: first[key] for key in agreed},
        "backend": _BACKEND,
        "result_contract": contract,
        "csr_dataset_identity": dataset.identity,
        "archive_through_depth": archive_through_depth,
        "devices": [rank["device"] for rank in reports],
        "rank_reports": reports,
        "rank_receipts": receipts,
        "bfs_seconds": max(rank["bfs_seconds"] for rank in reports),
        "setup_seconds": max(rank["setup_seconds"] for rank in reports),
        "layer_committed_seconds": [
            max(values) for values in zip(*(rank["layer_committed_seconds"] for rank in reports))
        ],
    }
    return CsrTraversalResult(output, report)
