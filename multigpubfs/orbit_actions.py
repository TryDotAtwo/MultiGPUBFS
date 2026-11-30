"""Discover finite permutation blocks without changing the BFS alphabet."""

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from math import factorial, gcd

from .graph_definition import GraphDefinition


# The loaded CUDA library reports which of these codecs it supports.
_MAX_DEGREE = 17
_MAX_OFF_ORBIT_MOVES = 16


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


def _product_cycle(left, right):
    """Number positions by successive applications of the product left∘right."""
    order = []
    position = 0
    for _ in left:
        order.append(position)
        position = left[right[position]]
    if position == 0 and len(set(order)) == len(left):
        return tuple(order)
    return None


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
    if repeated and (degree % 2 == 0 or sum(count == 1 for count in counts.values()) < 2):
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

    # The first two tokens are singleton anchors. Number the remaining symbols
    # by first occurrence so ordinal assignment does not depend on label scale.
    distinct = tuple(dict.fromkeys(start[index] for index in coordinates))
    anchors = tuple(label for label in distinct if counts[label] == 1)[:2]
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
    canonical = [labels[0]]
    for position in range(1, degree):
        if position == distance:
            canonical.append(labels[1])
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
