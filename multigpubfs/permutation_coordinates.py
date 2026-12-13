"""Exact finite permutation coordinates and binary translation orbits."""

from collections import Counter
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from itertools import combinations
from math import comb, isqrt


def position_components(elements, generators, *, check=None):
    if check is not None:
        check()
    parent = list(range(elements))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for move in generators:
        for target, source in enumerate(move):
            if check is not None and target % 256 == 0:
                check()
            parent[root(target)] = root(source)
    components = {}
    for position in range(elements):
        if check is not None and position % 256 == 0:
            check()
        components.setdefault(root(position), []).append(position)
    return tuple(tuple(group) for group in components.values())


def multiset_domain(counts, *, check=None):
    used = 0
    ways = 1
    for count in counts:
        if check is not None:
            check()
        ways *= comb(used + count, count)
        used += count
    return ways


def _inverse_sources(sources, *, check=None):
    inverse = [0] * len(sources)
    for target, source in enumerate(sources):
        if check is not None and target % 256 == 0:
            check()
        inverse[source] = target
    return tuple(inverse)


@dataclass(frozen=True)
class StarTranspositionPaths:
    """Exact distances on disjoint stars with distinct tokens within each star."""

    start: tuple
    stars: tuple
    moves: tuple

    @classmethod
    def compile(cls, graph, check):
        if graph.action["kind"] != "permutation" or graph.state_elements * graph.generator_count > 262_144:
            return None
        start = tuple(graph.start)
        neighbors = [{} for _ in start]
        edges = []
        for label, move in enumerate(graph.action["generators"]):
            check()
            changed = [position for position, source in enumerate(move) if position != source]
            if changed and len(changed) != 2:
                return None
            edges.append(tuple(changed) if changed else None)
            if changed:
                a, b = changed
                neighbors[a].setdefault(b, label)
                neighbors[b].setdefault(a, label)

        stars = []
        pivots = {}
        for position in range(len(start)):
            check()
            if position in pivots:
                continue
            component = [position]
            seen = {position}
            for node in component:
                for other in neighbors[node]:
                    if other not in seen:
                        seen.add(other)
                        component.append(other)
            pivot = max(component, key=lambda node: (len(neighbors[node]), -node))
            labels = neighbors[pivot]
            if (len(labels) != len(component) - 1
                    or any(len(neighbors[spoke]) != 1 for spoke in labels)
                    or len({start[node] for node in component}) != len(component)):
                return None
            stars.append((pivot, labels))
            pivots.update(dict.fromkeys(component, pivot))
        if not any(len(labels) >= 3 for _, labels in stars):
            return None  # The path certificate already handles this graph.

        moves = []
        for edge in edges:
            if edge is None:
                moves.append(None)
                continue
            left, right = edge
            moves.append((left, right) if pivots[left] == left else (right, left))
        return cls(start, tuple(stars), tuple(moves))

    def project(self, target, check):
        """Map each token's current position to its destination in this target."""
        relative = [0] * len(self.start)
        for pivot, labels in self.stars:
            check()
            positions = (pivot, *labels)
            destinations = {target[position]: position for position in positions}
            for position in positions:
                destination = destinations.get(self.start[position])
                if destination is None:
                    return None
                relative[position] = destination
        return relative

    def distance(self, relative, check):
        seen = bytearray(len(relative))
        distance = 0
        for pivot, labels in self.stars:
            for position in (pivot, *labels):
                check()
                if seen[position]:
                    continue
                current, size = position, 0
                while not seen[current]:
                    seen[current] = 1
                    size += 1
                    current = relative[current]
                if size > 1:
                    distance += size - 1 if position == pivot else size + 1
        return distance

    def shortest_word(self, relative, check):
        for pivot, labels in self.stars:
            for spoke, label in labels.items():
                check()
                if relative[pivot] == pivot and relative[spoke] != spoke:
                    relative[pivot], relative[spoke] = relative[spoke], relative[pivot]
                    yield label
                while relative[pivot] != pivot:
                    check()
                    destination = relative[pivot]
                    relative[pivot], relative[destination] = relative[destination], destination
                    yield labels[destination]

    @staticmethod
    def swap_delta(relative, pivot, spoke):
        # A pivot swap merges two cycles or splits the pivot cycle. Its
        # cost decreases on merging a nontrivial outer cycle or splitting
        # off a singleton, and increases in the other two cases.
        current = relative[pivot]
        if current == spoke:
            return -1
        if relative[spoke] == spoke:
            return 1
        while current != pivot and current != spoke:
            current = relative[current]
        return 1 if current == spoke else -1


@dataclass(frozen=True)
class _Component:
    positions: tuple
    symbols: tuple
    counts: tuple
    radix: int
    weight: int

    def encode(self, values):
        frequencies = dict(zip(self.symbols, self.counts))
        ways = self.radix
        rank = 0
        for left, value in zip(range(len(self.positions), 0, -1), values, strict=True):
            if frequencies.get(value, 0) == 0:
                raise ValueError("STATE_OUTSIDE_COORDINATE_DOMAIN")
            rank += sum(ways * frequencies[symbol] // left for symbol in self.symbols if symbol < value)
            ways = ways * frequencies[value] // left
            frequencies[value] -= 1
        return rank

    def decode(self, rank):
        frequencies = list(self.counts)
        ways = self.radix
        output = []
        for left in range(len(self.positions), 0, -1):
            for index, count in enumerate(frequencies):
                branch = ways * count // left
                if rank < branch:
                    output.append(self.symbols[index])
                    frequencies[index] -= 1
                    ways = branch
                    break
                rank -= branch
        return output


@dataclass(frozen=True)
class _CyclicComponent:
    """Exact rotations of a seed, indexed by its least distinct period."""

    positions: tuple
    seed: tuple
    radix: int
    weight: int

    def encode(self, values):
        values = tuple(values)
        if len(values) == len(self.seed):
            for phase in range(self.radix):
                if all(value == self.seed[(index + phase) % len(self.seed)]
                       for index, value in enumerate(values)):
                    return phase
        raise ValueError("STATE_OUTSIDE_COORDINATE_DOMAIN")

    def decode(self, rank):
        if type(rank) is not int or not 0 <= rank < self.radix:
            raise ValueError("RANK_OUTSIDE_COORDINATE_DOMAIN")
        return [self.seed[(index + rank) % len(self.seed)] for index in range(len(self.seed))]


def _cyclic_component(block, start, generators, multiset_radix, *, allow_equal=False, check=None):
    # Reuse the deterministic order certificate used by the analytical compiler.
    # Finding an order alone is insufficient: every original action must be a
    # uniform shift in it, including actions coupled to other components.
    from .workload_geometry import _recover_cyclic_order

    if check is not None:
        check()
    order = _recover_cyclic_order(block, generators, check)
    if order is None:
        return None
    order = tuple(order)
    index = {position: digit for digit, position in enumerate(order)}
    width = len(order)
    for move in generators:
        if check is not None:
            check()
        shift = index[move[order[0]]]
        if any(move[position] != order[(digit + shift) % width]
               for digit, position in enumerate(order)):
            return None
    seed = tuple(start[position] for position in order)
    for period in range(1, width + 1):
        if check is not None:
            check()
        if all(value == seed[(digit + period) % width] for digit, value in enumerate(seed)):
            break
    use_phase = period < multiset_radix or allow_equal and 1 < period == multiset_radix
    return _CyclicComponent(order, seed, period, 0) if use_phase else None


@dataclass(frozen=True)
class PermutationCoordinates:
    """A bijection on the independent component multisets, with exact steps."""

    elements: int
    domain: int
    components: tuple[_Component | _CyclicComponent, ...]
    moves: tuple
    inverse_moves: tuple

    @classmethod
    def compile(cls, graph, *, cyclic_phases=False, include_equal_cyclic=False, check=None):
        if check is not None:
            check()
        action = graph.action
        if action["kind"] != "permutation":
            raise ValueError("PERMUTATION_COORDINATES_REQUIRED")
        generators = action["generators"]
        start = graph.start
        blocks = position_components(graph.state_elements, generators, check=check)
        descriptors = []
        for block in blocks:
            if check is not None:
                check()
            descriptors.append(tuple(sorted(Counter(start[i] for i in block).items())))
        domains = [multiset_domain((count for _, count in desc), check=check) for desc in descriptors]
        weight = 1
        reversed_components = []
        for block, desc, radix in zip(reversed(blocks), reversed(descriptors), reversed(domains)):
            if check is not None:
                check()
            cyclic = (_cyclic_component(block, start, generators, radix,
                                        allow_equal=include_equal_cyclic, check=check)
                      if cyclic_phases else None)
            if cyclic is None:
                symbols, counts = zip(*desc)
                component = _Component(block, symbols, counts, radix, weight)
            else:
                radix = cyclic.radix
                component = _CyclicComponent(cyclic.positions, cyclic.seed, radix, weight)
            reversed_components.append(component)
            weight *= radix
        components = tuple(reversed(reversed_components))
        local_indices = tuple({position: index for index, position in enumerate(component.positions)}
                              for component in components)
        compiled_moves = []
        for move in generators:
            if check is not None:
                check()
            compiled_moves.append(tuple(
                (component, tuple(local[move[position]] for position in component.positions))
                for component, local in zip(components, local_indices)
                if any(move[position] != position for position in component.positions)
            ))
        compiled_moves = tuple(compiled_moves)
        inverse_moves = tuple(
            tuple((component, _inverse_sources(sources, check=check)) for component, sources in move)
            for move in compiled_moves
        )
        if check is not None:
            check()
        return cls(graph.state_elements, weight, components, compiled_moves, inverse_moves)

    @property
    def has_cyclic_phases(self):
        return any(isinstance(component, _CyclicComponent) for component in self.components)

    def rank_transition_words(self, limit=8192):
        """Count native program words without materializing any digit tables."""
        words = len(self.moves) + 1
        tables = set()
        for move in self.moves:
            for component, sources in move:
                if component.radix == 1:
                    continue
                words += 3
                # Match the native table identity: cyclic moves depend on the
                # exact period and local sources, not the signed seed labels.
                shape = ((0x80000000, component.radix) if isinstance(component, _CyclicComponent)
                         else component.counts)
                key = (shape, sources)
                if key not in tables:
                    tables.add(key)
                    words += component.radix
                if words > limit:
                    return None
        return words if words <= limit else None

    def encode(self, state):
        if len(state) != self.elements:
            raise ValueError("STATE_OUTSIDE_COORDINATE_DOMAIN")
        return sum(component.encode(state[i] for i in component.positions) * component.weight
                   for component in self.components)

    def _check_rank(self, rank):
        if not 0 <= rank < self.domain:
            raise ValueError("RANK_OUTSIDE_COORDINATE_DOMAIN")

    def decode(self, rank):
        self._check_rank(rank)
        state = [None] * self.elements
        for component in self.components:
            values = component.decode(rank // component.weight % component.radix)
            for position, value in zip(component.positions, values):
                state[position] = value
        return tuple(state)

    def step(self, rank, generator_id):
        return self._apply(rank, generator_id, self.moves)

    def predecessor(self, rank, generator_id):
        """Find the source of the original labeled edge ending at rank."""
        return self._apply(rank, generator_id, self.inverse_moves)

    def predecessor_owner_peers(self, world):
        """Certify reciprocal peer offsets for cyclic ownership on the full rank domain."""
        if not 1 <= world <= 128:
            return None
        # Match the native mixed-predecessor certificate's digit work limit.
        remaining_digits = 262_144
        mask = (1 << world) - 1
        peers = 0
        for move in self.inverse_moves:
            deltas = 1
            for component, sources in move:
                stride = component.weight % world
                if not stride or component.radix == 1:
                    continue
                remaining_digits -= component.radix
                if remaining_digits < 0:
                    return None
                shifts = 0
                for digit in range(component.radix):
                    state = component.decode(digit)
                    replacement = component.encode(state[i] for i in sources)
                    shifts |= 1 << ((replacement - digit) * stride % world)
                # Every digit combination exists in the closed product domain.
                # Circularly shift the bitset to add each possible residue.
                combined = 0
                while shifts:
                    shift = (shifts & -shifts).bit_length() - 1
                    combined |= ((deltas << shift) | (deltas >> (world - shift))) & mask
                    shifts &= shifts - 1
                deltas = combined
            peers |= deltas
        return tuple(delta for delta in range(1, world)
                     if peers & ((1 << delta) | (1 << (world - delta))))

    def _apply(self, rank, generator_id, program):
        self._check_rank(rank)
        if not 0 <= generator_id < len(program):
            raise ValueError("UNKNOWN_GENERATOR")
        target = rank
        for component, sources in program[generator_id]:
            old = rank // component.weight % component.radix
            values = component.decode(old)
            new = component.encode(values[i] for i in sources)
            target += (new - old) * component.weight
        return target

@dataclass(frozen=True)
class PrimePhaseCoordinates:
    """The exact reachable span of certified translations over one prime field.

    This is a coordinate certificate, not a shortest-distance formula. Every
    original generator translates all nontrivial components by a constant
    vector. Its positive powers include its inverse, so their row span is
    exactly reachable, rather than only a closed superset of the orbit.
    """

    coordinates: PermutationCoordinates
    prime: int
    component_indices: tuple[int, ...]
    pivot_columns: tuple[int, ...]
    basis: tuple[tuple[int, ...], ...]
    move_deltas: tuple[tuple[int, ...], ...]
    domain: int

    @classmethod
    def compile(cls, graph, *, check=None):
        # Match the currently executable physical component codec. A rejected
        # certificate leaves the ordinary exact coordinates available.
        if (graph.action["kind"] != "permutation" or not 2 <= graph.state_elements <= 64
                or graph.state_elements * graph.generator_count > 262_144):
            return None
        if check is not None:
            check()
        coordinates = PermutationCoordinates.compile(
            graph, cyclic_phases=True, include_equal_cyclic=True, check=check,
        )
        active = tuple(i for i, component in enumerate(coordinates.components) if component.radix > 1)
        if not active or any(not isinstance(coordinates.components[i], _CyclicComponent) for i in active):
            return None
        prime = coordinates.components[active[0]].radix
        if (prime <= 2 or any(prime % divisor == 0 for divisor in range(2, isqrt(prime) + 1))
                or any(coordinates.components[i].radix != prime for i in active)):
            return None

        columns = {coordinates.components[i].positions: column for column, i in enumerate(active)}
        vectors = []
        for move in coordinates.moves:
            if check is not None:
                check()
            vector = [0] * len(active)
            for component, sources in move:
                if component.radix > 1:
                    # The cyclic compiler certifies a uniform physical shift
                    # of the seed; reducing it by its least period is exact.
                    vector[columns[component.positions]] = sources[0] % prime
            vectors.append(tuple(vector))

        rows = [list(vector) for vector in vectors if any(vector)]
        pivots = []
        for column in range(len(active)):
            if check is not None:
                check()
            pivot = next((i for i in range(len(pivots), len(rows)) if rows[i][column]), None)
            if pivot is None:
                continue
            at = len(pivots)
            rows[at], rows[pivot] = rows[pivot], rows[at]
            inverse = pow(rows[at][column], -1, prime)
            rows[at] = [value * inverse % prime for value in rows[at]]
            for i, row in enumerate(rows):
                if i != at and row[column]:
                    coefficient = row[column]
                    rows[i] = [(value - coefficient * basis_value) % prime
                               for value, basis_value in zip(row, rows[at])]
            pivots.append(column)
        basis = tuple(tuple(row) for row in rows[:len(pivots)])
        deltas = tuple(tuple(vector[column] for column in pivots) for vector in vectors)
        return cls(coordinates, prime, active, tuple(pivots), basis, deltas, prime ** len(basis))

    def _digits(self, rank):
        if type(rank) is not int or not 0 <= rank < self.domain:
            raise ValueError("RANK_OUTSIDE_PRIME_PHASE_SPAN")
        digits = []
        for _ in self.basis:
            rank, digit = divmod(rank, self.prime)
            digits.append(digit)
        return digits

    def encode(self, state):
        ambient = self.coordinates.encode(state)
        phases = tuple(ambient // self.coordinates.components[i].weight % self.prime
                       for i in self.component_indices)
        digits = tuple(phases[column] for column in self.pivot_columns)
        if any(sum(digit * row[column] for digit, row in zip(digits, self.basis)) % self.prime != phase
               for column, phase in enumerate(phases)):
            raise ValueError("STATE_OUTSIDE_PRIME_PHASE_SPAN")
        return sum(digit * self.prime ** i for i, digit in enumerate(digits))

    def decode(self, rank):
        digits = self._digits(rank)
        ambient = sum(
            (sum(digit * row[column] for digit, row in zip(digits, self.basis)) % self.prime)
            * self.coordinates.components[index].weight
            for column, index in enumerate(self.component_indices)
        )
        return self.coordinates.decode(ambient)

    def _step(self, rank, generator_id, direction):
        digits = self._digits(rank)
        if type(generator_id) is not int or not 0 <= generator_id < len(self.move_deltas):
            raise ValueError("UNKNOWN_GENERATOR")
        return sum((digit + direction * delta) % self.prime * self.prime ** i
                   for i, (digit, delta) in enumerate(zip(digits, self.move_deltas[generator_id])))

    def step(self, rank, generator_id):
        return self._step(rank, generator_id, 1)

    def predecessor(self, rank, generator_id):
        return self._step(rank, generator_id, -1)


@dataclass(frozen=True)
class _XorPairBlock:
    parts: tuple[tuple[int, ...], ...]
    part_masks: tuple[int, ...]
    axes: int
    rank_axes: int
    anchor: int | None
    sizes: tuple[int, ...]

    def distance(self, ambient):
        counts = [(ambient & mask).bit_count() for mask in self.part_masks]
        total = sum(counts)
        if self.anchor is not None and total % 2:
            counts[self.anchor] += 1
            total += 1
        return max(total // 2, max(counts))

    def word_masks(self, ambient):
        use_anchor = self.anchor is not None and (ambient & self.axes).bit_count() % 2
        chosen = [[node for node in part if (node & ambient) or (node == 0 and use_anchor)]
                  for part in self.parts]
        active = [(-len(part), i) for i, part in enumerate(chosen) if part]
        heapify(active)
        # Pair the largest two parts. If none is a majority, this preserves
        # that condition on the remainder. Otherwise only the excess of the
        # majority survives, and pairs there cost two original edges.
        while len(active) >= 2:
            _, left = heappop(active)
            _, right = heappop(active)
            yield chosen[left].pop() ^ chosen[right].pop()
            for part in (left, right):
                if chosen[part]:
                    heappush(active, (-len(chosen[part]), part))
        if active:
            _, part = active[0]
            relay_part = 1 if part == 0 else 0
            relay = self.parts[relay_part][0]
            while chosen[part]:
                yield chosen[part].pop() ^ relay
                yield chosen[part].pop() ^ relay

    def iter_masks(self, depth):
        caps = [min(len(part), depth) for part in self.parts]
        suffix_capacity = [0] * (len(caps) + 1)
        suffix_reaches_max = [False] * (len(caps) + 1)
        for i in range(len(caps) - 1, -1, -1):
            suffix_capacity[i] = caps[i] + suffix_capacity[i + 1]
            suffix_reaches_max[i] = caps[i] == depth or suffix_reaches_max[i + 1]

        def choose(index, left, needs_max, mask):
            if index == len(caps):
                yield mask
                return
            minimum = max(0, left - suffix_capacity[index + 1])
            for count in range(minimum, min(left, caps[index]) + 1):
                remaining = left - count
                still_needs_max = needs_max and count < depth
                if still_needs_max and (remaining < depth or not suffix_reaches_max[index + 1]):
                    continue
                for subset in combinations(self.parts[index], count):
                    yield from choose(index + 1, remaining, still_needs_max, mask | sum(subset))

        # The distance is max(total/2, max(part_count)). Enumerate only
        # even totals whose cap and saturation can realize this depth.
        for total in range(0, min(2 * depth, suffix_capacity[0]) + 1, 2):
            needs_max = total < 2 * depth
            if not needs_max or (total >= depth and suffix_reaches_max[0]):
                yield from choose(0, total, needs_max, 0)


def _xor_support_groups(dimensions, masks, check=None):
    groups = [1 << bit for bit in range(dimensions)]
    for mask in masks:
        if check is not None:
            check()
        touched = [group for group in groups if group & mask]
        if len(touched) > 1:
            groups = [group for group in groups if not group & mask] + [sum(touched)]
    return sorted(groups)


def _multipartite_pair_blocks(original_masks, rank_masks, dimensions, *, check=None):
    moves = {rank: mask for rank, mask in zip(rank_masks, original_masks) if rank}
    ambient_axes = 0
    for mask in moves.values():
        if check is not None:
            check()
        if mask.bit_count() > 2:
            return ()
        ambient_axes |= mask
    # Bound analysis and the depth of each layer enumerator.
    if not moves or ambient_axes.bit_count() > 128:
        return ()

    # A retained pair basis is a forest of original edges, with unit moves
    # attached to vertex 0. Nonbasis edges tie together the basis edges on
    # their fundamental cycles. The resulting disjoint rank supports make
    # distances additive even when the ambient graphs share a cut vertex.
    groups = _xor_support_groups(dimensions, moves, check)
    owner = {1 << axis: group for group in groups for axis in range(dimensions)
             if group & (1 << axis)}
    edges = {group: [] for group in groups}
    for rank, mask in moves.items():
        edges[owner[rank & -rank]].append(mask)

    blocks = []
    work = 250_000
    for rank_axes, component in edges.items():
        if check is not None:
            check()
        adjacent = {}
        for mask in component:
            left = mask & -mask
            right = mask ^ left
            adjacent.setdefault(left, set()).add(right)
            adjacent.setdefault(right, set()).add(left)
        if len(adjacent) - 1 != rank_axes.bit_count():
            return ()
        every = set(adjacent)
        unplaced = every.copy()
        parts = []
        while unplaced:
            part = every - adjacent[min(unplaced)]
            other = every - part
            if not part <= unplaced or any(adjacent[vertex] != other for vertex in part):
                return ()
            parts.append(tuple(sorted(part)))
            unplaced.difference_update(part)
        if len(parts) < 2:
            return ()

        counts = {(0, 0): 1}
        for part in parts:
            if check is not None:
                check()
            work -= len(counts) * (len(part) + 1)
            if work < 0:
                return ()
            choices = [comb(len(part), n) for n in range(len(part) + 1)]
            following = Counter()
            for (total, maximum), ways in counts.items():
                for weight, variants in enumerate(choices):
                    following[total + weight, max(maximum, weight)] += ways * variants
            counts = following
        diameter = max(len(every) // 2, max(map(len, parts)))
        sizes = [0] * (diameter + 1)
        for (total, maximum), ways in counts.items():
            if total % 2 == 0:
                sizes[max(total // 2, maximum)] += ways
        part_masks = tuple(map(sum, parts))
        anchor = 0 if 0 in adjacent else None  # The least vertex makes this the first part.
        blocks.append(_XorPairBlock(tuple(parts), part_masks, sum(part_masks), rank_axes, anchor, tuple(sizes)))
    return tuple(blocks)


def _xor_layer_masks(depth, diameters, local_masks):
    suffix = [0] * (len(diameters) + 1)
    for i in range(len(diameters) - 1, -1, -1):
        suffix[i] = suffix[i + 1] + diameters[i]

    def choices(index, remaining, prefix):
        lower = max(0, remaining - suffix[index + 1])
        for distance in range(lower, min(remaining, diameters[index]) + 1):
            for mask in local_masks(index, distance):
                # Ambient factors may both toggle their shared cut vertex.
                yield remaining - distance, prefix ^ mask

    if not 0 <= depth <= suffix[0]:
        return
    if not diameters:
        yield 0
        return
    stack = [choices(0, depth, 0)]
    while stack:
        entry = next(stack[-1], None)
        if entry is None:
            stack.pop()
        elif len(stack) == len(diameters):
            yield entry[1]
        else:
            stack.append(choices(len(stack), *entry))


@dataclass(frozen=True)
class _XorHammingLayers:
    axes: int
    distances: tuple[int, ...]
    parents: tuple[tuple[int, int] | None, ...]
    weights: tuple[tuple[int, ...], ...]
    sizes: tuple[int, ...]

    @classmethod
    def compile_blocks(cls, width, masks, basis, check):
        if not 1 <= width <= 256:
            return ()
        nonzero = set(masks) - {0}
        groups = _xor_support_groups(width, nonzero, check)
        owner = {1 << bit: group for group in groups for bit in range(width) if group & (1 << bit)}
        dimensions = Counter(owner[mask & -mask] for mask in basis)
        weights = {group: Counter() for group in groups if dimensions[group]}
        for mask in nonzero:
            weights[owner[mask & -mask]][mask.bit_count()] += 1
        # Preserve the existing single-relation plan when it covers every
        # block. These factors can still participate in a mixed product.
        if all(set(counts) == {1, group.bit_count()} for group, counts in weights.items()):
            return ()

        blocks = []
        for group, counts in weights.items():
            block = cls.compile(group, counts, 1 << dimensions[group], check)
            if block is None:
                return ()
            blocks.append(block)
        return tuple(blocks)

    @classmethod
    def compile(cls, axes, counts, domain, check):
        width = axes.bit_count()
        if not counts or any(count != comb(width, weight) for weight, count in counts.items()):
            return None
        move_weights = sorted(counts)
        distances = [0] + [-1] * width
        parents = [None] * (width + 1)
        layers = [[0]]
        # A complete weight class is invariant under every permutation of the
        # active bits. Every legal overlap is possible from every mask of the
        # source weight, so shortest distances in this quotient lift exactly.
        while True:
            if check is not None:
                check()
            following = []
            for weight in layers[-1]:
                for step in move_weights:
                    lower = max(0, weight + step - width)
                    upper = min(weight, step)
                    for overlap in range(lower, upper + 1):
                        child = weight + step - 2 * overlap
                        if distances[child] < 0:
                            distances[child] = len(layers)
                            parents[child] = weight, step
                            following.append(child)
            if not following:
                break
            layers.append(following)
        sizes = tuple(sum(comb(width, weight) for weight in layer) for layer in layers)
        if sum(sizes) != domain:
            return None
        return cls(axes, tuple(distances), tuple(parents), tuple(map(tuple, layers)), sizes)

    def iter_masks(self, depth):
        if 0 <= depth < len(self.weights):
            bits = tuple(1 << bit for bit in range(self.axes.bit_length()) if self.axes & (1 << bit))
            for weight in self.weights[depth]:
                for subset in combinations(bits, weight):
                    yield sum(subset)

    def word_masks(self, ambient):
        while ambient:
            weight = ambient.bit_count()
            parent, step = self.parents[weight]
            overlap = (weight + step - parent) // 2
            mask = 0
            for pool, take in ((ambient, overlap), (self.axes ^ ambient, step - overlap)):
                for _ in range(take):
                    low = pool & -pool
                    mask |= low
                    pool ^= low
            # XOR moves commute. The masks on the walk back to zero also
            # reach the original target when applied from zero in this order.
            ambient ^= mask
            yield mask


@dataclass(frozen=True)
class _BinaryMatrixCoordinates:
    start: tuple[int, ...]
    positions: tuple[int, ...]
    fixed: tuple[tuple[int, int], ...]

    @property
    def domain(self):
        return 1 << len(self.positions)

    def encode(self, state):
        if (len(state) != len(self.start) or any(state[index] != value for index, value in self.fixed)
                or any(state[index] not in (0, 1) for index in self.positions)):
            raise ValueError("STATE_OUTSIDE_BINARY_TRANSLATION_DOMAIN")
        return sum(state[index] << bit for bit, index in enumerate(self.positions))

    def decode(self, mask):
        state = list(self.start)
        for bit, index in enumerate(self.positions):
            state[index] = (mask >> bit) & 1
        return tuple(state)


_BINARY_MATRIX_NATIVE_SCAN_WORK = 1 << 18
BINARY_MATRIX_RANK_MAX_WIDTH = 256


def _binary_matrix_affine_shifts(action, start, scan_work, check=None):
    """Return the labeled seed deltas and descending pivot rows of their affine span."""
    rows, columns = action["rows"], action["cols"]
    generators = action["generators"]
    if (len(start) * rows * len(generators) > scan_work
            or any(value not in (0, 1) for value in start)
            or any(move["modulo"] != 2 for move in generators)):
        return None

    origin = sum(value << i for i, value in enumerate(start))
    input_rows = tuple(1 << (row * columns) for row in range(rows))
    constraints = set()
    shifts = []
    pivots = {}
    for move in generators:
        if check is not None:
            check()
        matrix = move["matrix"]
        delta = 0
        for row in range(rows):
            # Parity survives wrap-i64 arithmetic. Each form is one output
            # bit of (A - I) on the flattened matrix, with columns independent.
            coefficients = matrix[row * rows:(row + 1) * rows]
            difference = input_rows[row] ^ sum(
                source for source, coefficient in zip(input_rows, coefficients) if coefficient & 1
            )
            if difference:
                for col in range(columns):
                    form = difference << col
                    constraints.add(form)
                    delta |= ((form & origin).bit_count() & 1) << (row * columns + col)
        shifts.append(delta)
        while delta:
            pivot = delta.bit_length() - 1
            if pivot not in pivots:
                pivots[pivot] = delta
                break
            delta ^= pivots[pivot]

    # Annihilating a basis means every action fixes every span direction.
    # Therefore at origin + v its effect is exactly xor with its seed delta.
    for direction in pivots.values():
        if check is not None:
            check()
        if any((form & direction).bit_count() & 1 for form in constraints):
            return None
    return tuple(shifts), tuple(row for _, row in sorted(pivots.items(), reverse=True))


def _binary_matrix_native_certificate(graph):
    action = graph.action
    if action["kind"] != "matrix" or not 1 <= graph.state_elements <= BINARY_MATRIX_RANK_MAX_WIDTH:
        return None
    certificate = _binary_matrix_affine_shifts(action, graph.start, _BINARY_MATRIX_NATIVE_SCAN_WORK)
    if certificate is None or len(certificate[1]) >= 64:
        return None
    return certificate


def binary_matrix_rank_domain(graph):
    """Size of the affine orbit supported by the native binary rank codec."""
    certificate = _binary_matrix_native_certificate(graph)
    return None if certificate is None else 1 << len(certificate[1])


def binary_matrix_traversal_shifts(graph):
    """Generator shifts on a certified native binary affine orbit."""
    certificate = _binary_matrix_native_certificate(graph)
    return None if certificate is None else certificate[0]


def binary_matrix_rank_moves(graph, domain):
    """Generator deltas in native binary matrix rank coordinates."""
    certificate = _binary_matrix_native_certificate(graph)
    if certificate is None:
        return None
    shifts, basis = certificate
    if 1 << len(basis) != domain:
        return None
    # BinaryMatrixRank encodes a coefficient of the highest pivot as bit
    # zero. The low bits determine the peers of a cyclic power-of-two map.
    elimination = tuple((1 << (row.bit_length() - 1), row, 1 << index)
                        for index, row in enumerate(basis))
    return tuple(XorOrbit._reduce(shift, elimination) for shift in shifts)


@dataclass(frozen=True)
class XorOrbit:
    """Exact coordinates of a reachable affine orbit with XOR actions."""

    coordinates: PermutationCoordinates | _BinaryMatrixCoordinates
    origin: int
    basis: tuple
    masks: tuple
    maximum_weight: int | None
    elimination: tuple
    distance_blocks: tuple = ()
    pair_blocks: tuple[_XorPairBlock, ...] = ()
    hamming_layers: tuple[_XorHammingLayers, ...] = ()

    @classmethod
    def compile(cls, graph, *, check=None):
        if check is not None:
            check()
        if graph.action["kind"] != "permutation":
            return None
        coordinates = PermutationCoordinates.compile(graph, check=check)
        if any(len(c.positions) != 2 for c in coordinates.components if c.radix != 1):
            return None
        original_masks = []
        for move in coordinates.moves:
            if check is not None:
                check()
            original_masks.append(sum(c.weight for c, _ in move if c.radix == 2))
        return cls._compile_masks(coordinates, coordinates.encode(graph.start), tuple(original_masks), check=check)

    @classmethod
    def compile_binary_matrix(cls, graph, *, check=None):
        from .workload_geometry import _INDEPENDENT_MAX_WIDTH, _INDEPENDENT_SCAN_WORK

        width = graph.state_elements
        action = graph.action
        if action["kind"] != "matrix" or width > _INDEPENDENT_MAX_WIDTH:
            return None
        start = tuple(graph.start)
        scan_work = _BINARY_MATRIX_NATIVE_SCAN_WORK if width <= 64 else _INDEPENDENT_SCAN_WORK
        certificate = _binary_matrix_affine_shifts(action, start, scan_work, check)
        if certificate is None:
            return None
        shifts, _ = certificate
        active = 0
        for shift in shifts:
            active |= shift
        positions = tuple(index for index in range(width) if active >> index & 1)
        fixed = tuple((index, value) for index, value in enumerate(start) if not (active >> index & 1))
        coordinates = _BinaryMatrixCoordinates(start, positions, fixed)
        masks = tuple(sum(((shift >> index) & 1) << bit for bit, index in enumerate(positions))
                      for shift in shifts)
        return cls._compile_masks(coordinates, coordinates.encode(start), masks, check=check)

    @classmethod
    def _compile_masks(cls, coordinates, origin, original_masks, *, check=None):
        # Retain actual generators as basis vectors so independent moves
        # become single-bit moves even if elimination changes their rows.
        rows = {}
        basis = []
        for mask in original_masks:
            if check is not None:
                check()
            remainder, coefficients = mask, 0
            for pivot, (row, combination) in sorted(rows.items(), reverse=True):
                if remainder & (1 << pivot):
                    remainder ^= row
                    coefficients ^= combination
            if remainder:
                rows[remainder.bit_length() - 1] = (remainder, coefficients ^ (1 << len(basis)))
                basis.append(mask)

        dimensions = len(basis)
        elimination = tuple((1 << pivot, row, combination)
                            for pivot, (row, combination) in sorted(rows.items(), reverse=True))

        def complete_weights(masks):
            nonzero = set(masks) - {0}
            weight = max((m.bit_count() for m in nonzero), default=0)
            return weight if sum(comb(dimensions, w) for w in range(1, weight + 1)) == len(nonzero) else None

        # Prefer original axes if they certify a closed-form distance.
        if dimensions == coordinates.domain.bit_length() - 1:
            maximum_weight = complete_weights(original_masks)
            if maximum_weight is not None:
                return cls(coordinates, origin, tuple(1 << i for i in range(dimensions)),
                           original_masks, maximum_weight, ())
        masks = tuple(cls._reduce(mask, elimination) for mask in original_masks)
        candidates = [(tuple(basis), masks, elimination)]
        if dimensions == coordinates.domain.bit_length() - 1:
            candidates.insert(0, (tuple(1 << i for i in range(dimensions)), original_masks, ()))
        for candidate_basis, candidate_masks, candidate_elimination in candidates:
            if check is not None:
                check()
            blocks = cls._distance_blocks(dimensions, candidate_masks, check=check)
            if blocks:
                return cls(coordinates, origin, candidate_basis, candidate_masks,
                           complete_weights(candidate_masks), candidate_elimination, blocks)
        pair_blocks = _multipartite_pair_blocks(original_masks, masks, dimensions, check=check)
        hamming_layers = () if pair_blocks else _XorHammingLayers.compile_blocks(
            coordinates.domain.bit_length() - 1, original_masks, basis, check,
        )
        return cls(coordinates, origin, tuple(basis), masks, None, elimination,
                   pair_blocks=pair_blocks, hamming_layers=hamming_layers)

    @staticmethod
    def _distance_blocks(dimensions, masks, *, check=None):
        # Supports in distinct components never share a move. Within a
        # component certify that every mask of weight 1 through k exists.
        nonzero = set(masks) - {0}
        blocks = []
        for group in _xor_support_groups(dimensions, nonzero, check):
            moves = [mask for mask in nonzero if mask & group]
            maximum = max((mask.bit_count() for mask in moves), default=0)
            width = group.bit_count()
            if not maximum or len(moves) != sum(comb(width, w) for w in range(1, maximum + 1)):
                return ()
            blocks.append((group, maximum))
        return tuple(blocks)

    @property
    def has_analytic_distance(self):
        return (self.maximum_weight is not None
                or bool(self.distance_blocks or self.pair_blocks or self.hamming_layers))

    def _blocks(self):
        if not self.has_analytic_distance:
            raise ValueError("XOR_DISTANCE_FORMULA_UNAVAILABLE")
        return self.distance_blocks or (((self.domain - 1, self.maximum_weight),) if self.maximum_weight else ())

    @staticmethod
    def _reduce(mask, elimination):
        if not elimination:
            return mask
        rank = 0
        for pivot, row, combination in elimination:
            if mask & pivot:
                mask ^= row
                rank ^= combination
        if mask:
            raise ValueError("STATE_OUTSIDE_XOR_ORBIT")
        return rank

    def encode(self, state):
        difference = self.coordinates.encode(state) ^ self.origin
        rank = self._reduce(difference, self.elimination)
        if rank >= self.domain:
            raise ValueError("STATE_OUTSIDE_XOR_ORBIT")
        return rank

    def step(self, rank, generator_id):
        if not 0 <= rank < self.domain:
            raise ValueError("RANK_OUTSIDE_XOR_ORBIT")
        if not 0 <= generator_id < len(self.masks):
            raise ValueError("UNKNOWN_GENERATOR")
        return rank ^ self.masks[generator_id]

    predecessor = step

    @property
    def domain(self):
        return 1 << len(self.basis)

    def _ambient_mask(self, rank):
        mask = 0
        while rank:
            low = rank & -rank
            mask ^= self.basis[low.bit_length() - 1]
            rank ^= low
        return mask

    def decode(self, rank):
        if not 0 <= rank < self.domain:
            raise ValueError("RANK_OUTSIDE_XOR_ORBIT")
        return self.coordinates.decode(self.origin ^ self._ambient_mask(rank))

    def distance(self, rank):
        if not 0 <= rank < self.domain:
            raise ValueError("RANK_OUTSIDE_XOR_ORBIT")
        if self.pair_blocks:
            return sum(block.distance(self._ambient_mask(rank & block.rank_axes)) for block in self.pair_blocks)
        if self.hamming_layers:
            ambient = self._ambient_mask(rank)
            return sum(block.distances[(ambient & block.axes).bit_count()] for block in self.hamming_layers)
        return sum(((rank & group).bit_count() + k - 1) // k for group, k in self._blocks())

    def shortest_word(self, rank):
        """Return original generator IDs for a certified minimum-length word."""
        self.distance(rank)
        generator_by_mask = {}
        for index, mask in enumerate(self.masks):
            generator_by_mask.setdefault(mask, index)
        if self.pair_blocks:
            return tuple(generator_by_mask[self._reduce(mask, self.elimination)]
                         for block in self.pair_blocks
                         for mask in block.word_masks(self._ambient_mask(rank & block.rank_axes)))
        if self.hamming_layers:
            ambient = self._ambient_mask(rank)
            return tuple(generator_by_mask[self._reduce(mask, self.elimination)]
                         for block in self.hamming_layers
                         for mask in block.word_masks(ambient & block.axes))
        word = []
        for group, k in self._blocks():
            remaining = rank & group
            while remaining:
                mask = 0
                for _ in range(k):
                    if not remaining:
                        break
                    low = remaining & -remaining
                    mask |= low
                    remaining ^= low
                word.append(generator_by_mask[mask])
        return tuple(word)

    def layer_sizes(self):
        counts = [1]
        ambient_blocks = self.hamming_layers or self.pair_blocks
        if ambient_blocks:
            for block in ambient_blocks:
                following = [0] * (len(counts) + len(block.sizes) - 1)
                for depth, ways in enumerate(counts):
                    for local, number in enumerate(block.sizes, depth):
                        following[local] += ways * number
                counts = following
            return tuple(counts)
        for group, k in self._blocks():
            width = group.bit_count()
            following = [0] * (len(counts) + (width + k - 1) // k)
            for weight in range(width + 1):
                depth = (weight + k - 1) // k
                n = comb(width, weight)
                for prefix, count in enumerate(counts):
                    following[prefix + depth] += count * n
            counts = following
        return tuple(counts)

    def count_layers(self, maximum_states):
        """Count exact layers, using compressed traversal when no formula applies."""
        if type(maximum_states) is not int or maximum_states < 1:
            raise ValueError("ORACLE_CAPACITY")
        if self.has_analytic_distance:
            return self.layer_sizes()
        if self.domain > maximum_states:
            raise ValueError("ORACLE_CAPACITY")
        masks = tuple(sorted(set(self.masks) - {0}))
        unseen = set(range(1, self.domain))
        frontier = {0}
        counts = []
        while frontier:
            counts.append(len(frontier))
            if not unseen:
                break
            # XOR edges are reversible. Compare upper bounds on probes
            # before choosing whether to expand or to inspect unseen ranks.
            if len(unseen) < len(frontier):
                following = {v for v in unseen if any(v ^ mask in frontier for mask in masks)}
            else:
                following = {u ^ mask for u in frontier for mask in masks if u ^ mask in unseen}
            unseen.difference_update(following)
            frontier = following
        return tuple(counts)

    def iter_layer_states(self, depth):
        """Enumerate only the requested distance layer in certified coordinates."""
        ambient_blocks = self.hamming_layers or self.pair_blocks
        if ambient_blocks:
            diameters = [len(block.sizes) - 1 for block in ambient_blocks]

            def ambient_masks(block, distance):
                return ambient_blocks[block].iter_masks(distance)

            for mask in _xor_layer_masks(depth, diameters, ambient_masks):
                yield self.coordinates.decode(self.origin ^ mask)
            return

        blocks = [(tuple(1 << bit for bit in range(len(self.basis)) if group & (1 << bit)), k)
                  for group, k in self._blocks()]
        diameters = [(len(bits) + k - 1) // k for bits, k in blocks]

        def weight_masks(block, distance):
            bits, k = blocks[block]
            first = (distance - 1) * k + 1 if distance else 0
            for weight in range(first, min(distance * k, len(bits)) + 1):
                for subset in combinations(bits, weight):
                    yield sum(subset)

        for rank in _xor_layer_masks(depth, diameters, weight_masks):
            yield self.decode(rank)

    def iter_ranked_states(self):
        """Yield (distance, state) without a frontier or visited set."""
        for rank in range(self.domain):
            yield self.distance(rank), self.decode(rank)
