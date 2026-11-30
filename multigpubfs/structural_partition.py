"""Forecast graph-agnostic owner and storage choices from matched layer evidence."""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from math import isfinite
from types import MappingProxyType
from typing import Literal


PartId = tuple[int, ...]
EvidenceKind = Literal["measured", "certified_upper_bound", "estimated"]
StorageKind = Literal["dense", "paged", "sparse", "exact-hash"]
PayloadStage = Literal["pre_dedup_useful", "transport"]
_EVIDENCE_KINDS = ("measured", "certified_upper_bound", "estimated")
_STORAGE_KINDS = ("dense", "paged", "sparse", "exact-hash")


@dataclass(frozen=True)
class PartLoad:
    peak_bytes: int
    work: int


@dataclass(frozen=True)
class Transfer:
    src: PartId
    dst: PartId
    bytes: int


@dataclass(frozen=True)
class LayerEvidence:
    depth: int
    loads: Mapping[PartId, PartLoad]
    candidate_count: int
    transfers: tuple[Transfer, ...] = ()
    omitted_parts_are_zero: bool = False


@dataclass(frozen=True)
class Candidate:
    name: str
    workload_id: str
    provenance: EvidenceKind
    parts: tuple[PartId, ...]
    layers: tuple[LayerEvidence, ...]
    fixed_owners: Mapping[PartId, int] | None = None
    storage: StorageKind = "exact-hash"
    memory_evidence: EvidenceKind | None = None
    payload_stage: PayloadStage = "pre_dedup_useful"


@dataclass(frozen=True)
class Rank:
    rank: int
    node: str
    memory_bytes: int
    work_per_second: float
    fixed_bytes: int = 0


@dataclass(frozen=True)
class Topology:
    ranks: tuple[Rank, ...]
    gpu_link_bytes_per_second: float
    inter_node_bytes_per_second: float
    node_link_rates: Mapping[str, tuple[float, float]] | None = None


@dataclass(frozen=True)
class NodeTraffic:
    node: str
    sent_bytes: int
    received_bytes: int


@dataclass(frozen=True)
class RankPeak:
    rank: int
    depth: int
    bytes: int
    budget_bytes: int


@dataclass(frozen=True)
class LayerEstimate:
    depth: int
    estimated_seconds: float
    slowest_rank: int
    slowest_rank_seconds: float
    slowest_node_seconds: float
    cross_rank_bytes: int
    cross_node_bytes: int
    node_traffic: tuple[NodeTraffic, ...]
    work_by_rank: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class Evaluation:
    name: str
    storage: StorageKind
    provenance: EvidenceKind
    memory_evidence: EvidenceKind
    owners: Mapping[PartId, int] | None = None
    layers: tuple[LayerEstimate, ...] = ()
    rank_peaks: tuple[RankPeak, ...] = ()
    rejection: str | None = None

    @property
    def estimated_seconds(self) -> float | None:
        if self.rejection is not None:
            return None
        return sum(row.estimated_seconds for row in self.layers)


@dataclass(frozen=True)
class Selection:
    workload_id: str
    depths: tuple[int, ...]
    candidate_counts: tuple[int, ...]
    payload_stage: PayloadStage
    baseline: Evaluation
    ranked: tuple[Evaluation, ...]
    rejected: tuple[Evaluation, ...]

    @property
    def best(self) -> Evaluation | None:
        return self.ranked[0] if self.ranked else None


def _natural(value: int) -> bool:
    return type(value) is int and value >= 0


def _positive_finite(value: float) -> bool:
    try:
        return type(value) in (int, float) and value > 0 and isfinite(value)
    except OverflowError:
        return False


def _part_id(part: PartId) -> bool:
    return isinstance(part, tuple) and all(type(component) is int for component in part)


def _validate_topology(topology: Topology) -> dict[int, Rank]:
    if not _positive_finite(topology.gpu_link_bytes_per_second):
        raise ValueError("GPU link bandwidth must be positive and finite")
    if not _positive_finite(topology.inter_node_bytes_per_second):
        raise ValueError("inter-node bandwidth must be positive and finite")
    ranks = {}
    for rank in topology.ranks:
        if not _natural(rank.rank) or rank.rank in ranks or not isinstance(rank.node, str) or not rank.node:
            raise ValueError("rank IDs must be unique nonnegative integers with a node name")
        if (not _natural(rank.memory_bytes) or rank.memory_bytes == 0
                or not _natural(rank.fixed_bytes) or rank.fixed_bytes > rank.memory_bytes):
            raise ValueError(f"invalid memory budget for rank {rank.rank}")
        if not _positive_finite(rank.work_per_second):
            raise ValueError(f"work rate of rank {rank.rank} must be positive and finite")
        ranks[rank.rank] = rank
    if not ranks:
        raise ValueError("at least one rank is required")
    if topology.node_link_rates is not None:
        nodes = {rank.node for rank in ranks.values()}
        for node, rates in topology.node_link_rates.items():
            if node not in nodes or len(rates) != 2 or not all(_positive_finite(rate) for rate in rates):
                raise ValueError("node send and receive rates must be positive and finite")
    return dict(sorted(ranks.items()))


def _coverage(candidate: Candidate) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if not isinstance(candidate.workload_id, str) or not candidate.workload_id:
        raise ValueError("workload_id is required")
    depths = tuple(layer.depth for layer in candidate.layers)
    if (not depths or not all(_natural(depth) for depth in depths)
            or any(left >= right for left, right in zip(depths, depths[1:]))):
        raise ValueError("layer depths must be strictly increasing nonnegative integers")
    counts = tuple(layer.candidate_count for layer in candidate.layers)
    if not all(_natural(count) for count in counts):
        raise ValueError("logical candidate counts are required for every layer")
    return depths, counts


def _index(candidate: Candidate):
    if candidate.provenance not in _EVIDENCE_KINDS:
        raise ValueError("invalid evidence provenance")
    if candidate.memory_evidence is not None and candidate.memory_evidence not in _EVIDENCE_KINDS:
        raise ValueError("invalid memory evidence")
    if candidate.storage not in _STORAGE_KINDS:
        raise ValueError("invalid storage kind")
    if not candidate.parts or not all(_part_id(part) for part in candidate.parts):
        raise ValueError("parts must be integer tuples")
    known = set(candidate.parts)
    if len(known) != len(candidate.parts):
        raise ValueError("duplicate virtual part")
    loads = {part: [] for part in candidate.parts}
    neighbors = {part: defaultdict(int) for part in candidate.parts}
    for layer in candidate.layers:
        if type(layer.omitted_parts_are_zero) is not bool:
            raise ValueError("invalid sparse coverage flag")
        for part, load in layer.loads.items():
            if not _part_id(part) or part not in known:
                raise ValueError(f"unknown virtual part in layer {layer.depth}: {part!r}")
            if not isinstance(load, PartLoad) or not _natural(load.peak_bytes) or not _natural(load.work):
                raise ValueError(f"invalid peak bytes or work at layer {layer.depth}, part {part!r}")
            loads[part].append((layer.depth, load))
        if not layer.omitted_parts_are_zero and len(layer.loads) != len(known):
            raise ValueError(f"missing load evidence at layer {layer.depth}")
        for transfer in layer.transfers:
            if (not _part_id(transfer.src) or not _part_id(transfer.dst)
                    or transfer.src not in known or transfer.dst not in known):
                raise ValueError(f"unknown virtual part in transfer at layer {layer.depth}")
            if not _natural(transfer.bytes):
                raise ValueError(f"invalid payload size at layer {layer.depth}")
            if transfer.src != transfer.dst and transfer.bytes:
                neighbors[transfer.src][transfer.dst] += transfer.bytes
                neighbors[transfer.dst][transfer.src] += transfer.bytes
    missing = next((part for part, evidence in loads.items() if not evidence), None)
    if missing is not None:
        raise ValueError(f"missing load evidence for virtual part {missing!r}")
    return loads, neighbors


@dataclass
class _Usage:
    bytes_per_depth: dict[int, int] = field(default_factory=dict)
    work_by_depth: dict[int, int] = field(default_factory=dict)
    peak_work: int = 0

    def fits(self, loads: list[tuple[int, PartLoad]], budget: int) -> bool:
        return all(self.bytes_per_depth.get(depth, 0) + value.peak_bytes <= budget for depth, value in loads)

    def peak_added_fraction(self, loads: list[tuple[int, PartLoad]], budget: int) -> float:
        return max((self.bytes_per_depth.get(depth, 0) + value.peak_bytes) / max(1, budget)
                   for depth, value in loads)

    def peak_with(self, loads: list[tuple[int, PartLoad]]) -> int:
        return max(self.peak_work, max(self.work_by_depth.get(depth, 0) + load.work for depth, load in loads))

    def add(self, loads: list[tuple[int, PartLoad]]) -> None:
        for depth, load in loads:
            if load.peak_bytes:
                self.bytes_per_depth[depth] = self.bytes_per_depth.get(depth, 0) + load.peak_bytes
            if load.work:
                work = self.work_by_depth.get(depth, 0) + load.work
                self.work_by_depth[depth] = work
                self.peak_work = max(self.peak_work, work)


def _node_link(topology: Topology, node: str) -> tuple[float, float]:
    default = (topology.inter_node_bytes_per_second, topology.inter_node_bytes_per_second)
    return topology.node_link_rates.get(node, default) if topology.node_link_rates is not None else default


def _group(candidate: Candidate, ranks: dict[int, Rank], topology: Topology, loads, neighbors):
    if candidate.fixed_owners is not None:
        fixed = dict(candidate.fixed_owners)
        if (any(not _part_id(part) for part in fixed) or fixed.keys() != loads.keys()
                or any(not _natural(owner) or owner not in ranks for owner in fixed.values())):
            raise ValueError("fixed owner map must cover every virtual part with an available rank")
        return fixed

    devices_by_node = defaultdict(list)
    capacity = {}
    for rank, spec in ranks.items():
        devices_by_node[spec.node].append(rank)
        capacity[rank] = spec.memory_bytes - spec.fixed_bytes
    node_capacity = {node: sum(capacity[rank] for rank in devices) for node, devices in devices_by_node.items()}
    node_rates = {node: sum(ranks[rank].work_per_second for rank in devices)
                  for node, devices in devices_by_node.items()}
    if not all(_positive_finite(rate) for rate in node_rates.values()):
        raise ValueError("aggregate node work rate must be finite")
    gpu_usage = {rank: _Usage() for rank in ranks}
    node_usage = {node: _Usage() for node in devices_by_node}
    owners = {}

    def priority(part):
        profile = loads[part]
        return (-max(load.peak_bytes for _, load in profile), -max(load.work for _, load in profile),
                -sum(neighbors[part].values()), part)

    for part in sorted(loads, key=priority):
        profile = loads[part]
        rank_affinity = defaultdict(int)
        node_affinity = defaultdict(int)
        for other, weight in neighbors[part].items():
            if other in owners:
                owner = owners[other]
                rank_affinity[owner] += weight
                node_affinity[ranks[owner].node] += weight
        known_traffic = sum(node_affinity.values())
        choices = []
        for node, devices in devices_by_node.items():
            node_load = node_usage[node]
            if not node_load.fits(profile, node_capacity[node]):
                continue
            node_seconds = (node_load.peak_with(profile) / node_rates[node]
                            + (known_traffic - node_affinity[node]) / min(_node_link(topology, node)))
            for rank in devices:
                rank_load = gpu_usage[rank]
                if not rank_load.fits(profile, capacity[rank]):
                    continue
                gpu_link_seconds = (known_traffic - rank_affinity[rank]) / topology.gpu_link_bytes_per_second
                rank_seconds = rank_load.peak_with(profile) / ranks[rank].work_per_second + gpu_link_seconds
                added_peak = (rank_load.peak_with(profile) - rank_load.peak_work) / ranks[rank].work_per_second
                choices.append((node_seconds, rank_seconds, added_peak,
                                rank_load.peak_added_fraction(profile, capacity[rank]), node, rank))
        if not choices:
            raise ValueError(f"no budget-fitting greedy placement for virtual part {part!r}")
        *_, node, rank = min(choices)
        owners[part] = rank
        gpu_usage[rank].add(profile)
        node_usage[node].add(profile)
    return owners


def _evaluate_layers(candidate: Candidate, owners: dict[PartId, int], ranks: dict[int, Rank], topology: Topology):
    peaks = {rank: RankPeak(rank, candidate.layers[0].depth, spec.fixed_bytes, spec.memory_bytes)
             for rank, spec in ranks.items()}
    estimates = []
    for layer in candidate.layers:
        live = {rank: spec.fixed_bytes for rank, spec in ranks.items()}
        work = defaultdict(int)
        for part, load in layer.loads.items():
            rank = owners[part]
            live[rank] += load.peak_bytes
            work[rank] += load.work
        for rank, used in live.items():
            if used > ranks[rank].memory_bytes:
                raise ValueError(f"layer {layer.depth} needs {used} bytes on rank {rank}, budget {ranks[rank].memory_bytes}")
            if used > peaks[rank].bytes:
                peaks[rank] = RankPeak(rank, layer.depth, used, ranks[rank].memory_bytes)

        rank_sent, rank_received = defaultdict(int), defaultdict(int)
        node_sent, node_received = defaultdict(int), defaultdict(int)
        remote_bytes = 0
        for transfer in layer.transfers:
            source, target = owners[transfer.src], owners[transfer.dst]
            if source == target or not transfer.bytes:
                continue
            remote_bytes += transfer.bytes
            rank_sent[source] += transfer.bytes
            rank_received[target] += transfer.bytes
            source_node, target_node = ranks[source].node, ranks[target].node
            if source_node != target_node:
                node_sent[source_node] += transfer.bytes
                node_received[target_node] += transfer.bytes
        rank_seconds = {
            rank: work[rank] / spec.work_per_second
                  + max(rank_sent[rank], rank_received[rank]) / topology.gpu_link_bytes_per_second
            for rank, spec in ranks.items()
        }
        slowest_rank = max(ranks, key=rank_seconds.__getitem__)
        node_traffic = tuple(NodeTraffic(node, node_sent[node], node_received[node])
                             for node in sorted(node_sent.keys() | node_received.keys()))
        link_seconds = 0.0
        for flow in node_traffic:
            tx, rx = _node_link(topology, flow.node)
            link_seconds = max(link_seconds, flow.sent_bytes / tx, flow.received_bytes / rx)
        critical = max(rank_seconds[slowest_rank], link_seconds)
        estimates.append(LayerEstimate(layer.depth, critical, slowest_rank, rank_seconds[slowest_rank], link_seconds,
                                       remote_bytes, sum(node_sent.values()), node_traffic,
                                       tuple((rank, work[rank]) for rank in ranks)))
    return tuple(estimates), tuple(peaks.values())


def _evaluate(candidate: Candidate, baseline: Candidate, coverage: tuple[tuple[int, ...], tuple[int, ...]],
              ranks: dict[int, Rank], topology: Topology) -> Evaluation:
    memory_evidence = candidate.provenance if candidate.memory_evidence is None else candidate.memory_evidence
    try:
        if candidate.workload_id != baseline.workload_id or _coverage(candidate) != coverage:
            raise ValueError("candidate workload, layer depths or candidate counts differ from the hash baseline")
        if candidate.payload_stage not in ("pre_dedup_useful", "transport") or candidate.payload_stage != baseline.payload_stage:
            raise ValueError("candidate payload stage differs from the hash baseline")
        loads, neighbors = _index(candidate)
        owners = _group(candidate, ranks, topology, loads, neighbors)
        layers, peaks = _evaluate_layers(candidate, owners, ranks, topology)
        if not isfinite(sum(layer.estimated_seconds for layer in layers)):
            raise ValueError("estimated duration is not finite")
    except (ValueError, OverflowError) as error:
        return Evaluation(candidate.name, candidate.storage, candidate.provenance, memory_evidence, rejection=str(error))
    return Evaluation(candidate.name, candidate.storage, candidate.provenance, memory_evidence,
                      MappingProxyType(owners), layers, peaks)


def select_partition(baseline: Candidate, candidates: Iterable[Candidate], topology: Topology) -> Selection:
    """Return an offline forecast for matched evidence, including all refusals."""
    ranks = _validate_topology(topology)
    coverage = _coverage(baseline)
    if baseline.fixed_owners is None or baseline.storage != "exact-hash":
        raise ValueError("the hash baseline requires its actual fixed owner map")
    candidates = (baseline, *candidates)
    names = tuple(candidate.name for candidate in candidates)
    if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
        raise ValueError("candidate names must be unique nonempty strings")
    results = tuple(_evaluate(candidate, baseline, coverage, ranks, topology) for candidate in candidates)
    admitted = [item for item in results if item.rejection is None]
    admitted.sort(key=lambda item: (
        item.estimated_seconds, sum(layer.cross_node_bytes for layer in item.layers),
        max(peak.bytes / peak.budget_bytes for peak in item.rank_peaks), item.name != baseline.name, item.name))
    return Selection(baseline.workload_id, *coverage, baseline.payload_stage, results[0], tuple(admitted),
                     tuple(item for item in results if item.rejection is not None))
