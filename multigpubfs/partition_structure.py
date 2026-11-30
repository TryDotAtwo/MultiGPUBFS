"""Conservative action supports and shared evidence for structural ownership."""

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import chain

from .graph_definition import GraphDefinition
from .structural_partition import Candidate, LayerEvidence, PartId, PartLoad, StorageKind, Transfer


Project = Callable[[Sequence[int]], PartId]


def generator_write_support(graph: GraphDefinition) -> tuple[frozenset[int], ...]:
    """Bound changed coordinates of each generator on the reachable domain."""
    action = graph.action
    generators = action["generators"]
    if action["kind"] == "permutation":
        return tuple(frozenset(i for i, source in enumerate(g) if i != source) for g in generators)

    rows, cols = action["rows"], action["cols"]
    moduli = {g["modulo"] for g in generators}
    modulus = next(iter(moduli)) if len(moduli) == 1 else 0
    canonical = modulus != 0 and all(0 <= value < modulus for value in graph.start)
    support = []
    for generator in generators:
        if generator["modulo"] and not canonical:
            support.append(frozenset(range(rows * cols)))
            continue
        matrix = generator["matrix"]
        changed_rows = [row for row in range(rows) if any(
            matrix[row * rows + col] != int(row == col) for col in range(rows))]
        support.append(frozenset(row * cols + col for row in changed_rows for col in range(cols)))
    return tuple(support)


@dataclass(frozen=True)
class CoordinateProjection:
    """An ordered coordinate key. The key locates an owner, not a vertex."""

    coordinates: tuple[int, ...]

    def __post_init__(self):
        if (any(type(index) is not int or index < 0 for index in self.coordinates)
                or len(set(self.coordinates)) != len(self.coordinates)):
            raise ValueError("Projection coordinates must be distinct nonnegative integers")

    def __call__(self, state: Sequence[int]) -> PartId:
        return tuple(state[index] for index in self.coordinates)

    def changing_generators(self, graph: GraphDefinition) -> tuple[int, ...]:
        if any(index >= graph.state_elements for index in self.coordinates):
            raise ValueError("Projection coordinate falls outside the graph")
        reads = frozenset(self.coordinates)
        return tuple(label for label, writes in enumerate(generator_write_support(graph))
                     if not reads.isdisjoint(writes))

    def virtual_cut_upper_bound(self, graph: GraphDefinition, generator_weights: Sequence[int]) -> int:
        """Weight each generator at most once, through the union of supports."""
        if (len(generator_weights) != graph.generator_count
                or any(type(weight) is not int or weight < 0 for weight in generator_weights)):
            raise ValueError("Expected a nonnegative weight for each generator")
        return sum(generator_weights[label] for label in self.changing_generators(graph))


@dataclass(frozen=True)
class RefinedProjection:
    """Split selected virtual parts by an additional key."""

    base: Project
    refinement: Project
    split_parts: frozenset[PartId]

    def __call__(self, state: Sequence[int]) -> PartId:
        key = self.base(state)
        extra = self.refinement(state) if key in self.split_parts else ()
        return (len(key), *key, *extra)


@dataclass(frozen=True)
class CandidateTransition:
    source: Sequence[int]
    destination: Sequence[int]
    candidates: int
    useful_bytes: int


def _validate_transition(transition: CandidateTransition) -> None:
    if (type(transition.candidates) is not int or transition.candidates < 1
            or type(transition.useful_bytes) is not int or transition.useful_bytes < 0):
        raise ValueError("Invalid candidate count or byte weight")


@dataclass
class ProjectedLayer:
    candidate_work_by_part: Counter[PartId]
    bytes_by_crossing: Counter[tuple[PartId, PartId]]

    @property
    def virtual_cut_bytes(self) -> int:
        return sum(self.bytes_by_crossing.values())

    def _add(self, transition: CandidateTransition, source: PartId, destination: PartId) -> None:
        self.candidate_work_by_part[source] += transition.candidates
        if source != destination and transition.useful_bytes:
            self.bytes_by_crossing[source, destination] += transition.useful_bytes

    def evidence(self, depth: int, peak_bytes_by_part: Mapping[PartId, int]) -> LayerEvidence:
        """Combine one candidate stream with separately accounted storage."""
        traffic_parts = {part for pair in self.bytes_by_crossing for part in pair}
        if any(part not in peak_bytes_by_part for part in traffic_parts.union(self.candidate_work_by_part)):
            raise ValueError("Every observed part needs explicit storage evidence")
        loads = {part: PartLoad(peak, self.candidate_work_by_part.get(part, 0))
                 for part, peak in peak_bytes_by_part.items()}
        transfers = tuple(Transfer(source, destination, weight)
                          for (source, destination), weight in self.bytes_by_crossing.items())
        return LayerEvidence(depth, loads, sum(self.candidate_work_by_part.values()), transfers)


def project_candidate_layer(transitions: Iterable[CandidateTransition],
                            projections: Sequence[Project]) -> tuple[ProjectedLayer, ...]:
    """Accumulate candidate work and traffic for every map from one input stream.

    The counters cover the supplied layer or sample. Weights describe candidates
    before transport deduplication and framing. A transition that changes several
    coordinates of the same key contributes once to that key's cut.
    """
    layers = tuple(ProjectedLayer(Counter(), Counter()) for _ in projections)
    for transition in transitions:
        _validate_transition(transition)
        for project, layer in zip(projections, layers):
            layer._add(transition, project(transition.source), project(transition.destination))
    return layers


@dataclass(frozen=True)
class ResidentSample:
    state: Sequence[int]
    peak_bytes: int


@dataclass(frozen=True)
class StructureSample:
    depth: int
    resident: Iterable[ResidentSample]
    transitions: Iterable[CandidateTransition]


@dataclass(frozen=True)
class ProjectionProposal:
    projection: CoordinateProjection | RefinedProjection
    parts: tuple[PartId, ...]
    layers: tuple[LayerEvidence, ...]
    peak_part_bytes: int
    peak_part_work: int
    virtual_cut_bytes: int
    incremental_cut_bytes: int

    def as_candidate(self, name: str, workload_id: str, *, storage: StorageKind = "exact-hash") -> Candidate:
        """Supply a sampled candidate to the topology selector alongside its control."""
        return Candidate(name, workload_id, "estimated", self.parts, self.layers,
                         storage=storage, memory_evidence="estimated")


def _freeze_samples(samples: Sequence[StructureSample], features: tuple[int, ...],
                    max_rows: int) -> tuple[StructureSample, ...]:
    if len(samples) > max_rows:
        raise ValueError("Too many representative layers for the sample limit")
    remaining = max_rows
    previous_depth = -1
    width = None
    largest_coordinate = max(features)

    def snapshot(state: Sequence[int]) -> tuple[int, ...]:
        nonlocal width
        row = tuple(state)
        if width is None:
            width = len(row)
        if len(row) != width or len(row) <= largest_coordinate:
            raise ValueError("Sample states must share a width that contains every feature")
        if any(type(row[coordinate]) is not int for coordinate in features):
            raise ValueError("Sample coordinates must be integers")
        return row

    frozen = []
    for layer in samples:
        if type(layer.depth) is not int or layer.depth <= previous_depth:
            raise ValueError("Representative depths must be strictly increasing nonnegative integers")
        previous_depth = layer.depth
        resident = []
        transitions = []
        for row in chain(layer.resident, layer.transitions):
            if remaining == 0:
                raise ValueError("Sample row limit exceeded")
            remaining -= 1
            if isinstance(row, ResidentSample):
                if type(row.peak_bytes) is not int or row.peak_bytes < 0:
                    raise ValueError("Resident sample bytes must be a nonnegative integer")
                resident.append(ResidentSample(snapshot(row.state), row.peak_bytes))
            else:
                _validate_transition(row)
                transitions.append(CandidateTransition(snapshot(row.source), snapshot(row.destination),
                                                       row.candidates, row.useful_bytes))
        frozen.append(StructureSample(layer.depth, tuple(resident), tuple(transitions)))
    return tuple(frozen)


@dataclass
class _PartSample:
    resident: list[ResidentSample] = field(default_factory=list)
    outgoing: list[tuple[CandidateTransition, bool]] = field(default_factory=list)
    peak_bytes: int = 0
    work: int = 0


def _project_samples(samples: Sequence[StructureSample], project: Project
                     ) -> tuple[dict[PartId, list[_PartSample]], tuple[LayerEvidence, ...]]:
    parts: dict[PartId, list[_PartSample]] = {}
    layers = []
    for sample in samples:
        current: dict[PartId, _PartSample] = {}

        def owner(part: PartId) -> _PartSample:
            if part not in current:
                row = current[part] = _PartSample()
                parts.setdefault(part, []).append(row)
            return current[part]

        for row in sample.resident:
            part = owner(project(row.state))
            part.resident.append(row)
            part.peak_bytes += row.peak_bytes
        projected = ProjectedLayer(Counter(), Counter())
        for row in sample.transitions:
            source, destination = project(row.source), project(row.destination)
            local = source == destination
            part = owner(source)
            part.outgoing.append((row, local))
            part.work += row.candidates
            if not local:
                owner(destination)
            projected._add(row, source, destination)
        evidence = projected.evidence(sample.depth, {key: row.peak_bytes for key, row in current.items()})
        layers.append(replace(evidence, omitted_parts_are_zero=True))
    return parts, tuple(layers)


@dataclass(frozen=True)
class _PartBudget:
    bytes: int
    work: int | None

    def score(self, loads: Iterable[tuple[int, int]]) -> tuple[int, int, int, int]:
        # Compare the two capacity fractions with a common integer denominator.
        byte_scale = self.work or 1
        work_scale = self.bytes if self.work is not None else 0
        limit = self.bytes * byte_scale
        peak = excess = peak_work = 0
        for byte_count, work in loads:
            scaled_bytes, scaled_work = byte_count * byte_scale, work * work_scale
            peak = max(peak, scaled_bytes, scaled_work)
            excess += max(0, scaled_bytes - limit) + max(0, scaled_work - limit)
            peak_work = max(peak_work, work)
        return max(0, peak - limit), excess, peak, peak_work


def _split_part(samples: list[_PartSample], coordinate: int, budget: _PartBudget
                ) -> tuple[tuple[int, int, int, int], int]:
    cut = 0
    loads = []
    for sample in samples:
        resident: Counter[int] = Counter()
        work: Counter[int] = Counter()
        for row in sample.resident:
            resident[row.state[coordinate]] += row.peak_bytes
        for row, local in sample.outgoing:
            source = row.source[coordinate]
            work[source] += row.candidates
            if local and source != row.destination[coordinate]:
                cut += row.useful_bytes
        loads.extend((resident[value], work[value]) for value in resident.keys() | work.keys())
    return budget.score(loads), cut


def _choose_split(parts: Mapping[PartId, list[_PartSample]], features: Sequence[int],
                  budget: _PartBudget, *, seed: bool) -> tuple[PartId, int] | None:
    profiles = [(budget.score((row.peak_bytes, row.work) for row in samples), part, samples)
                for part, samples in parts.items()]
    for before, part, samples in sorted(profiles, key=lambda profile: (profile[0], profile[1]), reverse=True):
        if not seed and before[0] == 0:
            break
        best = None
        for coordinate in features:
            after, cut = _split_part(samples, coordinate, budget)
            if before[0]:
                if after[:2] >= before[:2]:
                    continue
                rank = (*after[:2], cut, *after[2:], coordinate)
            else:
                if after[2:] >= before[2:]:
                    continue
                rank = (*after[2:], cut, coordinate)
            if best is None or rank < best:
                best = rank
        if best is not None:
            return part, best[-1]
    return None


def propose_coordinate_projections(
    samples: Sequence[StructureSample],
    features: Sequence[int],
    *,
    target_part_bytes: int,
    target_part_work: int | None = None,
    max_proposals: int = 3,
    max_sample_rows: int = 64_000,
) -> tuple[ProjectionProposal, ...]:
    """Propose a small sequence of increasingly refined virtual owner keys.

    Resident rows describe simultaneous, possibly weighted storage within each
    representative layer. Candidate rows independently weight generated work
    and directed useful payload before deduplication. Every trial sees the same
    bounded sample. Estimated evidence describes only that sample and cannot
    establish true VRAM requirements or a complete set of reachable parts.

    Start with one coordinate, then split only the most overloaded eligible
    part. A split charges newly crossing transitions whose endpoints previously
    shared a part. Parts unchanged by every useful split remain intact.
    """
    feature_ids = CoordinateProjection(tuple(features)).coordinates
    if (type(target_part_bytes) is not int or target_part_bytes <= 0
            or (target_part_work is not None and (type(target_part_work) is not int or target_part_work <= 0))
            or type(max_proposals) is not int or max_proposals < 0
            or type(max_sample_rows) is not int or max_sample_rows <= 0):
        raise ValueError("Invalid part budget or proposal/sample limit")
    if not feature_ids or not max_proposals:
        return ()

    frozen = _freeze_samples(samples, feature_ids, max_sample_rows)
    budget = _PartBudget(target_part_bytes, target_part_work)
    project = CoordinateProjection(())
    parts, _ = _project_samples(frozen, project)
    proposals = []
    previous_cut = 0
    for _ in range(max_proposals):
        selection = _choose_split(parts, feature_ids, budget, seed=not proposals)
        if selection is None:
            break
        part, coordinate = selection
        feature = CoordinateProjection((coordinate,))
        project = RefinedProjection(project, feature, frozenset({part})) if proposals else feature
        parts, layers = _project_samples(frozen, project)
        loads = [load for layer in layers for load in layer.loads.values()]
        cut = sum(transfer.bytes for layer in layers for transfer in layer.transfers)
        proposals.append(ProjectionProposal(project, tuple(sorted(parts)), layers,
                                           max(load.peak_bytes for load in loads), max(load.work for load in loads),
                                           cut, cut - previous_cut))
        previous_cut = cut
    return tuple(proposals)
