"""Discover finite permutation blocks without changing the BFS alphabet."""

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from math import factorial, gcd, prod

from .graph_definition import GraphDefinition


# The loaded CUDA library reports which of these codecs it supports.
_MAX_DEGREE = 17
_MAX_OFF_ORBIT_MOVES = 16
_MAX_COMPOSED_CYCLE_ROWS = 32


@dataclass(frozen=True, slots=True)
class DihedralOrbit:
    coordinates: tuple[int, ...]
    moves: tuple[tuple[int, ...], ...]
    anchor_reflection: int
    local_generators: int
    full_domain: bool
    rank_domain: int
    start_tokens: tuple[int, ...] | None = None
    labels: tuple[int, ...] | None = None

    @property
    def allocated_rank_domain(self):
        return self.rank_domain if self.local_generators < len(self.moves) else 2 * len(self.coordinates)

    @property
    def reachable_states(self):
        """Exact work domain when the induced block action is dihedral."""
        if self.full_domain:
            return self.rank_domain
        n = len(self.coordinates)
        # Conjugating each transposition by the certified cycle gives
        # every translate. Connected edges generate all permutations
        # independently within each residue class.
        stride = n
        for move in self.moves:
            support = [i for i, j in enumerate(move) if i != j]
            if len(support) == 2:
                stride = gcd(stride, support[1] - support[0])
        # The cycle and reflection attain every dihedral image of the
        # class histograms. Require that no other generator escapes them.
        for move in self.moves:
            quotient = tuple(j % stride for j in move[:stride])
            if not _is_dihedral_move(quotient) or any(
                    j % stride != quotient[i % stride] for i, j in enumerate(move)):
                return None
        tokens = self.start_tokens or tuple(range(n))
        blocks = tuple(tuple(sorted(tokens[i::stride])) for i in range(stride))
        images = {tuple(blocks[(origin + step * i) % stride] for i in range(stride))
                  for origin in range(stride) for step in (1, -1)}
        return len(images) * prod(factorial(len(block)) // prod(
            factorial(c) for c in Counter(block).values()) for block in blocks)


def _product_cycle(left, right, *, anchor=0):
    """Number positions by successive applications of the product left∘right."""
    order = []
    position = anchor
    for _ in left:
        order.append(position)
        position = left[right[position]]
    if position == anchor and len(set(order)) == len(left):
        return tuple(order)
    return None


def _composed_cycle(moves, anchor):
    # A nonidentity move commuting with a full cycle is a power of that
    # cycle and has no fixed points. Bound the search over possible pairs.
    rows = sorted({tuple(move) for move in moves
                   if all(source != position for position, source in enumerate(move))})
    for left, right in combinations(rows[:_MAX_COMPOSED_CYCLE_ROWS], 2):
        if all(left[right[i]] == right[left[i]] for i in range(len(left))):
            if (order := _product_cycle(left, right, anchor=anchor)) is not None:
                return order
    return None


@dataclass(frozen=True, slots=True)
class CyclicOrbit:
    coordinates: tuple[int, ...]
    labels: tuple[int, ...]
    start_tokens: tuple[int, ...]
    tail_counts: tuple[int, ...]
    orbit_count: int
    even_domain: bool

    @property
    def multiset(self):
        return len(self.labels) != len(self.coordinates)

    @property
    def rank_domain(self):
        return len(self.coordinates) * self.orbit_count

    def describe(self):
        descriptor = {"codec": "cyclic-anchored-v1", "coordinates": list(self.coordinates),
                      "phases_per_orbit": len(self.coordinates), "orbit_count": self.orbit_count,
                      "even_domain": self.even_domain}
        if self.multiset:
            descriptor.update(codec="cyclic-anchored-multiset-v1", tail_counts=list(self.tail_counts))
        return descriptor


def discover_cyclic_orbit(graph: GraphDefinition, *, allow_composed=True) -> CyclicOrbit | None:
    """Certify an exact allocation domain, which may contain unreachable states.

    A singleton in every state uniquely determines its phase under the full
    cycle. After rotating the singleton to column zero, the remaining symbols
    can be ranked by their multiset. For distinct tokens only, an odd cycle
    width and exclusively even moves allow the usual parity half-domain.

    A commuting pair can supply the coordinates even when neither member has
    full order. Their product is only used to number positions.
    """
    action = graph.action
    degree = graph.state_elements
    if action["kind"] != "permutation" or degree < 3:
        return None
    start = graph.start
    counts = Counter(start)
    anchor = next((i for i, label in enumerate(start) if counts[label] == 1), None)
    if anchor is None:
        return None
    positions = tuple(range(degree))
    moves = action["generators"]
    coordinates = next((order for move in sorted(moves)
                        if (order := _product_cycle(move, positions, anchor=anchor)) is not None), None)
    if coordinates is None and allow_composed:
        coordinates = _composed_cycle(moves, anchor)
    if coordinates is None:
        return None
    labels = tuple(dict.fromkeys(start[i] for i in coordinates))
    token_of = {label: token for token, label in enumerate(labels)}
    start_tokens = tuple(token_of[start[i]] for i in coordinates)
    even = degree % 2 == 1 and len(labels) == degree and all(
        sum(move[i] > move[j] for i in positions for j in range(i + 1, degree)) % 2 == 0
        for move in moves
    )
    tail_counts = tuple(counts[label] for label in labels[1:])
    rings = factorial(degree - 1) // prod(map(factorial, tail_counts))
    return CyclicOrbit(coordinates, labels, start_tokens, tail_counts, rings // 2 if even else rings, even)


def _is_dihedral_move(row):
    degree = len(row)
    return any(all(source == (row[0] + step * i) % degree for i, source in enumerate(row))
               for step in (1, -1))


def discover_dihedral_orbit(graph: GraphDefinition) -> DihedralOrbit | None:
    """Find a native-sized free dihedral action on the active labels.

    If two original involutions have product r of full order n on positions,
    either involution conjugates r to r⁻¹. In coordinates ordered by r, the
    block-preserving moves are precisely rotations and reflections. The
    block has 2*n separate states, each with its own BFS bit and depth.
    A supplied full cycle and a reflection also generate the block. For odd
    degrees, two singleton labels certify a free action even with repeats:
    no nonidentity rotation has a fixed position and a reflection fixes only one.
    In even degree a reflection can fix two opposite positions. A third
    singleton certifies freeness and chooses the orientation in that case.

    A transposition at separation k gives all cyclic translates of that
    edge by conjugation. Such transpositions generate the whole symmetric
    group when the gcd of their separations and n is one. A failed
    certificate leaves the ambient factorial rank unchanged.

    The composite r determines numbering only. The returned rows contain
    exactly the original nonidentity actions, with equal rows coalesced.
    This is a contract for unlabelled traversal.
    """
    action = graph.action
    if action["kind"] != "permutation":
        return None
    identity = tuple(range(graph.state_elements))
    moves = sorted(set(map(tuple, action["generators"])) - {identity})
    active = tuple(index for index in identity if any(move[index] != index for move in moves))
    degree = len(active)
    if not 3 <= degree <= _MAX_DEGREE or len(moves) > 2 * degree - 1 + _MAX_OFF_ORBIT_MOVES:
        return None
    start = graph.start
    counts = Counter(start[index] for index in active)
    repeated = len(counts) != degree
    # A reflection can fix two opposite points on an even cycle. A third
    # singleton breaks that stabilizer, so all orbits have exactly 2*n states.
    anchors_needed = 2 + int(degree % 2 == 0)
    if repeated and sum(count == 1 for count in counts.values()) < anchors_needed:
        return None

    active_index = {position: index for index, position in enumerate(active)}
    rows = tuple(tuple(active_index[move[position]] for position in active) for move in moves)
    involutions = tuple(row for row in rows if all(row[source] == index for index, source in enumerate(row)))
    supports = (tuple(i for i, source in enumerate(row) if i != source) for row in rows)
    transpositions = tuple(support for support in supports if len(support) == 2)
    orders = {}
    for left, right in combinations(involutions, 2):
        if (order := _product_cycle(left, right)) is not None:
            orders.setdefault(order, left)
    identity = tuple(range(degree))
    for cycle in rows:
        if (order := _product_cycle(cycle, identity)) is not None:
            orders.setdefault(order, None)

    best = None
    full_domain = False
    for order, anchor_move in orders.items():
        position = {source: index for index, source in enumerate(order)}
        normalized = tuple(tuple(position[row[source]] for source in order) for row in rows)
        if anchor_move is None:
            reflections = (row[0] for row in normalized
                           if all(source == (row[0] - i) % degree for i, source in enumerate(row)))
            anchor = next(reflections, None)
            if anchor is None:
                continue
        else:
            anchor = position[anchor_move[0]]
        separation_gcd = gcd(degree, *(position[b] - position[a] for a, b in transpositions))
        full_domain |= separation_gcd == 1
        local = sum(map(_is_dihedral_move, normalized))
        if len(rows) - local > _MAX_OFF_ORBIT_MOVES:
            continue
        if best is None or local > best[0]:
            best = local, order, normalized, anchor

    if best is None:
        return None
    local, order, normalized, anchor = best
    coordinates = tuple(active[index] for index in order)
    if not repeated:
        return DihedralOrbit(coordinates, normalized, anchor, local, full_domain, factorial(degree))

    # The first tokens are singleton anchors. Number the remaining symbols
    # by first occurrence so ordinal assignment does not depend on label scale.
    distinct = tuple(dict.fromkeys(start[index] for index in coordinates))
    anchors = tuple(label for label in distinct if counts[label] == 1)[:anchors_needed]
    labels = anchors + tuple(label for label in distinct if label not in anchors)
    token_of = {label: token for token, label in enumerate(labels)}
    start_tokens = tuple(token_of[start[index]] for index in coordinates)
    domain = factorial(degree)
    for count in counts.values():
        domain //= factorial(count)
    return DihedralOrbit(coordinates, normalized, anchor, local, full_domain, domain, start_tokens, labels)


def decode_dihedral_multiset_id(identifier, labels, start_tokens):
    """Invert the CUDA ring/phase ID into its exact state in cycle coordinates."""
    degree = len(start_tokens)
    counts = [0] * len(labels)
    for token in start_tokens:
        if token >= 2:
            counts[token] += 1
    suffix_count = factorial(degree - 2)
    for count in counts:
        suffix_count //= factorial(count)
    ring, phase = divmod(identifier, 2 * degree)
    distance, suffix_rank = divmod(ring, suffix_count)
    distance += 1
    anchor, direction = phase % degree, (-1 if phase >= degree else 1)
    remaining = degree - 2
    third = None
    if 2 * distance == degree:
        # Only half of the last distance block exists. The third singleton
        # lies strictly between the first two in the canonical direction.
        suffix_count //= remaining
        third, suffix_rank = divmod(suffix_rank, suffix_count)
        third += 1
        counts[2] -= 1
        remaining -= 1
    canonical = [labels[0]]
    for position in range(1, degree):
        if position == distance:
            canonical.append(labels[1])
            continue
        if position == third:
            canonical.append(labels[2])
            continue
        for token, count in enumerate(counts):
            if not count:
                continue
            block = suffix_count * count // remaining
            if suffix_rank < block:
                canonical.append(labels[token])
                counts[token] -= 1
                remaining -= 1
                suffix_count = block
                break
            suffix_rank -= block
    return tuple(canonical[(direction * (position - anchor)) % degree] for position in range(degree))
