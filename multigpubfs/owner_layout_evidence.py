"""Bounded structural routing evidence for the compiled bitmap owner layouts."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from math import factorial, gcd, isfinite, prod
from random import Random
from time import monotonic

from .adjacent_layer_sampling import AdjacentLayerSampler
from .graph_definition import GraphDefinition
from .memory_admission import BitmapOwnerLayout, bitmap_owner_interval_kind
from .permutation_coordinates import multiset_domain, position_components


_MAX_CANDIDATES = 65_536
_PREFIX_LAYERS = 8
_DEFAULT_SECONDS = 0.25
_PROJECTED_CANDIDATE_BYTES = 16
_FACTORIALS = tuple(map(factorial, range(17)))
RELATIVE_ORDER = "relative-order-high-pair"


def _certified_adjacent_swaps(degree, generators):
    """Match the native order codec's complete adjacent-swap certificate."""
    pairs = set()
    for generator in generators:
        moved = tuple(i for i, source in enumerate(generator) if i != source)
        if len(moved) != 2 or moved[1] != moved[0] + 1:
            return False
        pairs.add(moved[0])
    return len(pairs) == degree - 1


def has_relative_order_certificate(graph):
    degree = graph.state_elements
    return (2 <= degree <= 16
            and graph.action["kind"] == "permutation" and sorted(graph.start) == list(range(degree))
            and _certified_adjacent_swaps(degree, graph.action["generators"]))


def _permutation_rank(state, positions, available):
    rank = 0
    remaining = len(positions)
    for position in positions:
        bit = 1 << state[position]
        rank = rank * remaining + (available & (bit - 1)).bit_count()
        available ^= bit
        remaining -= 1
    return rank


def _multiset_rank(state, positions, multiplicities, radix):
    counts = list(multiplicities)
    remaining = len(positions)
    rank, ways = 0, radix
    for position in positions:
        symbol = state[position]
        rank += ways * sum(counts[:symbol]) // remaining
        ways = ways * counts[symbol] // remaining
        counts[symbol] -= 1
        remaining -= 1
    return rank


def _rank_component(start, positions, alphabet, *, ordinal):
    if ordinal:
        return positions, sum(1 << start[position] for position in positions), factorial(len(positions))
    counts = Counter(start[position] for position in positions)
    multiplicities = tuple(counts[symbol] for symbol in range(alphabet))
    return positions, multiplicities, multiset_domain(multiplicities)


def _balanced_interval_owner(rank, domain, world):
    rows, larger = divmod(domain, world)
    boundary = larger * (rows + 1)
    if rank < boundary:
        return rank // (rows + 1)
    return larger + (rank - boundary) // rows


def _separable_differences(matrix, shift, q, world, check):
    """Push independent digits through partial monomial affine maps."""
    from .affine_owner_coordinates import _floor_sum

    places = [pow(q, i, world) for i in range(len(matrix))]
    outputs = {}
    constant = 0
    for i, row in enumerate(matrix):
        if not places[i]:
            continue
        inputs = [j for j, a in enumerate(row) if a]
        if not inputs:
            constant += places[i] * shift[i]
        elif len(inputs) == 1 and inputs[0] not in outputs:
            outputs[inputs[0]] = i
        else:
            return None

    residues = {constant % world: 1}
    for j, src in enumerate(places):
        i = outputs.get(j)
        dst, a, b = (places[i], matrix[i][j], shift[i]) if i is not None else (0, 0, 0)
        # x=r+world*t. Only the quotient floor((a*x+b)/q) mod
        # period affects the wrapped output rank. Count each quotient
        # class by differencing floors, even when q and world share factors.
        period = world // gcd(world, dst*q)
        counts = Counter()
        for r in range(min(q, world)):
            if check:
                check()
            n = (q-1-r)//world + 1
            offset = a*r+b
            base = dst*offset - src*r
            if period == 1 or a == 1 and not b:
                counts[base % world] += n
                continue
            previous = _floor_sum(n, q*period, a*world, offset)
            for k in range(period):
                current = _floor_sum(n, q*period, a*world, offset-(k+1)*q)
                if previous != current:
                    counts[(base-dst*q*k) % world] += previous-current
                previous = current
        combined = Counter()
        for before, count in residues.items():
            if check:
                check()
            for delta, weight in counts.items():
                combined[(before+delta) % world] += count*weight
        residues = combined
    return residues


def _cyclic_differences(matrix, shift, linear, q, world, check):
    """Full-box multiplicities of (rank(child)-rank(parent)) mod world.

    Condition on every input digit whose own rank summand can change.
    Other digits cancel from the difference. If their linear map onto
    dependent outputs is surjective, those outputs are jointly uniform,
    independently of the conditioned digits. Unit pivots suffice even
    without assuming a prime radix. Return None when the proof fails.
    """
    places = [pow(q, i, world) for i in range(len(matrix))]
    active = {i for i, weight in enumerate(places) if weight and (linear[i] or shift[i])}
    free = [j for j in range(len(matrix)) if j not in active]
    dependent = [i for i in sorted(active) if linear[i]]
    if len(dependent) > len(free):
        return None
    basis = {}
    for i in dependent:
        if check:
            check()
        row = [matrix[i][j] for j in free]
        for pivot, v in basis.items():
            if row[pivot]:
                row = [(a-row[pivot]*b) % q for a, b in zip(row, v)]
        k = next((j for j, x in enumerate(row) if gcd(x, q) == 1), None)
        if k is None:
            return None
        inverse = pow(row[k], -1, q)
        basis[k] = [(x*inverse) % q for x in row]

    # Count the free fibers once. An independent output consumes one
    # factor q of multiplicity. Never iterate over a large field.
    residues = {0: q ** (len(free)-len(dependent))}
    def add(distribution):
        updated = Counter()
        for before, count in residues.items():
            if check:
                check()
            for delta, weight in distribution:
                updated[(before + delta) % world] += count * weight
        return updated

    for i in sorted(active):
        place = places[i]
        if linear[i]:
            period = world // gcd(world, place)
            count, extra = divmod(q, period)
            for direction in (-1, 1):
                residues = add([(direction * place * j, count + (j < extra))
                                for j in range(min(q, period))])
        else:
            change = shift[i]
            residues = add(((place * change, q-change), (place * (change-q), change)))
    return residues


def affine_owner_bounds(certificate, world, *, rank_nodes=None, check=None):
    """Bound logical crossings over one expansion of the certified address space.

    The interval upper bound also holds on a reachable subset. The cyclic
    lower bound only applies to the full box. A positive gap justifies
    comparing the two layouts, not promoting an unmeasured plan.
    """
    # The direct mixed-owner ABI admits 2..128 logical ranks.
    if not isinstance(certificate, dict) or type(world) is not int or not 2 <= world <= 128:
        return None
    q, domain = certificate.get("prime"), certificate.get("domain")
    maps, shifts = certificate.get("move_linear"), certificate.get("move_deltas")
    if (type(q) is not int or q < 2 or type(domain) is not int or not world <= domain < 1 << 64
            or not isinstance(maps, (tuple, list)) or not isinstance(shifts, (tuple, list))
            or not shifts or len(maps) != len(shifts) or not isinstance(shifts[0], (tuple, list))):
        return None
    digits = len(shifts[0])
    if not 0 < digits <= domain.bit_length() or q ** digits != domain:
        return None
    identity = [tuple(int(i == j) for j in range(digits)) for i in range(digits)]
    rows, extra = divmod(domain, world)
    cuts = [j * rows + min(j, extra) for j in range(1, world)]
    topology = (tuple(rank_nodes) if rank_nodes is not None and len(rank_nodes) == world
                and None not in rank_nodes else ())
    remote = bool(topology and len(set(topology)) > 1)
    from .affine_interval_measure import _node_runs
    same_node = {}
    cyclic_lower = cyclic_upper = node_lower = interval_upper = 0
    for matrix, delta in zip(maps, shifts, strict=True):
        if check:
            check()
        if (not isinstance(delta, (tuple, list)) or not isinstance(matrix, (tuple, list))
                or len(delta) != digits or len(matrix) != digits
                or any(not isinstance(row, (tuple, list)) or len(row) != digits
                       or any(type(c) is not int or not 0 <= c < q for c in row) for row in matrix)
                or any(type(c) is not int or not 0 <= c < q for c in delta)):
            return None
        linear = [tuple(row) != unit for row, unit in zip(matrix, identity)]
        changed = [i for i in range(digits) if linear[i] or delta[i]]
        if not changed:
            continue

        # Unchanged leading digits keep the child inside the parent's
        # aligned bin. Otherwise translate the highest digit first, moving
        # at most the shift length across each cut on the circle. A further
        # low-digit change matters only inside a split high-digit bin.
        top = changed[-1]
        if top < digits - 1:
            width, shifted, residual = q ** (top + 1), 0, True
        elif linear[top]:
            width, shifted, residual = domain, domain, False
        else:
            width = domain // q
            shifted = world * min(delta[top], q - delta[top]) * width
            residual = len(changed) > 1
        split = len({cut // width for cut in cuts if cut % width}) if residual else 0
        interval_upper += min(domain, shifted + split * width)

        residues = _cyclic_differences(matrix, delta, linear, q, world, check)
        if residues is None:
            residues = _separable_differences(matrix, delta, q, world, check)
        if residues is None:
            cyclic_upper += domain
            continue
        cyclic_upper += domain - residues.get(0, 0)
        for displacement, count in residues.items():
            if not displacement:
                continue
            cyclic_lower += count
            if remote:
                # No more than the source rows in same-node owner pairs
                # can avoid the network at this displacement.
                if displacement not in same_node:
                    same_node[displacement] = sum(
                        rows + (src < extra) for src, node in enumerate(topology)
                        if node == topology[(src + displacement) % world])
                node_lower += max(0, count - same_node[displacement])
    return dict(scope="FULL_COORDINATE_DOMAIN", domain=domain, world=world,
                labelled_arcs=domain * len(maps), cyclic_crossings_lower=cyclic_lower, cyclic_crossings_upper=cyclic_upper,
                interval_crossings_upper=interval_upper, cyclic_node_crossings_lower=node_lower if remote else None,
                **({"rank_runs": _node_runs(topology, world)} if remote else {}),
                topology_checked=bool(topology), qualifies=interval_upper < cyclic_lower
                and (not remote or interval_upper <= node_lower))


def mixed_interval_available(coordinates, graph: GraphDefinition, world: int, *, rank_nodes=None,
                             check=None) -> bool:
    """Changing the owner map is legal independently of the predicted gain.

    For domain <= world, both maps give rank i to logical owner i.
    Topology affects timing and the physical remap, never codec legality.
    The caller checks the hardware ABI and admits both sides separately.
    """
    if check is not None:
        check()
    return (type(world) is int and 2 <= world <= 128 and coordinates.domain > world
            and graph.generator_count > 0)


@dataclass(frozen=True)
class _Layout:
    name: str
    option: BitmapOwnerLayout | str
    world: int
    components: tuple
    domain: int
    seed_owner: int

    @classmethod
    def build(cls, name, option, world, components, start):
        domain = prod(radix for _, _, radix in components)
        layout = cls(name, option, world, components, domain, 0)
        return cls(name, option, world, components, domain, layout.logical_owner(start))

    def logical_owner(self, state):
        if self.name == RELATIVE_ORDER:
            return int(state.index(len(state) - 1) < state.index(len(state) - 2))
        rank = 0
        for positions, symbols, radix in self.components:
            digit = (_permutation_rank(state, positions, symbols) if isinstance(symbols, int)
                     else _multiset_rank(state, positions, symbols, radix))
            rank = rank * radix + digit
        if self.name == "cyclic":
            return rank % self.world
        return _balanced_interval_owner(rank, self.domain, self.world)

    def _physical(self, logical):
        if logical == self.seed_owner:
            return 0
        return self.seed_owner if logical == 0 else logical

    def owner(self, state):
        return self._physical(self.logical_owner(state))

    def owner_rows(self):
        rows, larger = divmod(self.domain, self.world)
        physical = [0] * self.world
        for logical in range(self.world):
            physical[self._physical(logical)] = rows + (logical < larger)
        return physical


class _Traffic:
    def __init__(self, world):
        self.generated = [0] * world
        self.destination = [0] * world
        self.remote = Counter()

    def record(self, source, destination):
        self.generated[source] += 1
        self.destination[destination] += 1
        if source != destination:
            self.remote[source, destination] += 1

    def add(self, other):
        for rank, (generated, destination) in enumerate(zip(other.generated, other.destination)):
            self.generated[rank] += generated
            self.destination[rank] += destination
        self.remote.update(other.remote)

    def receipt(self):
        return {
            "generated_by_rank": self.generated,
            "owner_candidates_by_rank": self.destination,
            "remote_pairs": [(source, destination, count)
                             for (source, destination), count in sorted(self.remote.items())],
        }


def _split_prefixes(cut, multiplicities, domain):
    """Emit the prefixes whose rank intervals contain cut strictly inside.

    Lexicographic children have size W*m_s/r for multiplicity m_s among
    r remaining positions and W completions. A nonzero residual at rank
    cut means that cut-1 shares this prefix. Its first rank keys the block
    uniquely at this depth, even when several owners share a block.
    """
    counts = list(multiplicities)
    remaining = sum(counts)
    offset = cut
    while offset:
        for symbol, count in enumerate(counts):
            width = domain * count // remaining
            if offset < width:
                break
            offset -= width
        counts[symbol] -= 1
        remaining -= 1
        domain = width
        yield symbol, cut - offset, offset > 0


def _interval_bounds(layout, first_moved, orbit_at, inventories, upper, nodes, deadline):
    positions, symbols, domain = layout.components[0]
    multiplicities = (1,) * len(positions) if isinstance(symbols, int) else symbols
    rows, tail = divmod(domain, layout.world)
    # A move fixes the prefix ending just before its first moved coordinate.
    # Only blocks straddling a cut can contain a crossing. Preserve all label
    # multiplicities, but count a split block only once per depth.
    split = {depth: {} for depth in first_moved}
    for owner in range(1, min(layout.world, domain)):
        if monotonic() >= deadline:
            return None
        cut = owner * rows + min(owner, tail)
        remote = nodes[layout._physical(owner - 1)] != nodes[layout._physical(owner)]
        if 0 in split:
            split[0][0] = (upper, remote or split[0].get(0, (0, False))[1])
        counts = [list(row) for row in inventories]
        remaining = list(map(sum, counts))
        completions = upper
        for depth, (symbol, first, inside) in enumerate(_split_prefixes(cut, multiplicities, domain), 1):
            if not inside:
                break
            orbit = orbit_at[positions[depth - 1]]
            # Count only assignments respecting the seed multiset of each
            # invariant position orbit. A subgroup may reach fewer states.
            completions = completions * counts[orbit][symbol] // remaining[orbit]
            if not completions:
                break
            counts[orbit][symbol] -= 1
            remaining[orbit] -= 1
            if depth in split:
                previous = split[depth].get(first)
                split[depth][first] = (completions, remote or bool(previous and previous[1]))
    rank_cap = node_cap = local = 0
    for depth, labels in first_moved.items():
        parents = split[depth].values()
        rank_cap += labels * sum(size for size, _ in parents)
        node_cap += labels * sum(size for size, external in parents if external)
        if not split[depth]:
            local += labels
    return {"reachable_states_upper_bound": upper,
            "provably_rank_local_generators": local,
            "cross_rank_candidates_upper_bound": rank_cap,
            "cross_node_candidates_upper_bound": node_cap}


def _support_bounds(generators, layouts, orbits, nodes, deadline):
    """Bound crossing inside the coordinate-orbit envelope for each layout."""
    degree = len(generators[0])
    orbit_at = [0] * degree
    inventories = []
    for index, (positions, mask, _) in enumerate(orbits):
        inventories.append(tuple((mask >> i) & 1 for i in range(degree)) if isinstance(mask, int) else mask)
        for coordinate in positions:
            orbit_at[coordinate] = index
    support = [sum(1 << i for i, source in enumerate(generator) if i != source)
               for generator in generators]
    reachable_upper = prod(radix for _, _, radix in orbits)
    relative_eligible = layouts[-1].name == RELATIVE_ORDER
    bounds = {}
    for layout in layouts:
        if monotonic() >= deadline:
            break
        if layout.name == RELATIVE_ORDER:
            # For each adjacent swap, the two marked labels must occupy its
            # endpoints. Either order is possible and the other labels are free.
            crossings = 2 * _FACTORIALS[degree - 2] * len(generators)
            bounds[layout.name] = {"reachable_states_upper_bound": reachable_upper,
                                   "provably_rank_local_generators": 0,
                                   "cross_rank_candidates_upper_bound": crossings,
                                   "cross_node_candidates_upper_bound": crossings if nodes[0] != nodes[1] else 0,
                                   "crossing_count_exact": True}
            continue
        if layout.name == "cyclic":
            if relative_eligible:
                # The radix-two Lehmer digit is the parity bit of the lex rank.
                # Swapping the last two coordinates always flips their order.
                # At the preceding swap it flips iff the last label lies between
                # the other two, which holds for two of the six triple orders.
                last = 3 << (degree - 2)
                earlier = support.count(3 << (degree - 3)) if degree >= 3 else 0
                cap = support.count(last) * reachable_upper + earlier * (reachable_upper // 3)
                local = len(support) - support.count(last) - earlier
            else:
                cap = sum(mask != 0 for mask in support) * reachable_upper
                local = support.count(0)
            bounds[layout.name] = {"reachable_states_upper_bound": reachable_upper,
                                   "provably_rank_local_generators": local,
                                   "cross_rank_candidates_upper_bound": cap,
                                   "cross_node_candidates_upper_bound": cap if len(set(nodes)) > 1 else 0}
            if relative_eligible:
                bounds[layout.name]["crossing_count_exact"] = True
            continue
        positions = layout.components[0][0]
        first_moved = Counter(next((i for i, coordinate in enumerate(positions) if mask & (1 << coordinate)), degree)
                              for mask in support)
        summary = _interval_bounds(layout, first_moved, orbit_at, inventories, reachable_upper, nodes, deadline)
        if summary is None:
            break
        bounds[layout.name] = summary
    return bounds


def _sample_rank_domains(start, generators, layouts, sample_seed, budget, deadline):
    cyclic, *intervals = layouts
    domains = [("cyclic", cyclic.components, layouts)]
    if cyclic.domain != intervals[0].domain:
        domains.append(("full", intervals[0].components, intervals))
    spent = 0
    result = []
    for domain_index, (name, components, compatible) in enumerate(domains):
        rng = Random(sample_seed ^ (0xC605_E203_F109_D59D + domain_index))
        totals = [_Traffic(cyclic.world) for _ in compatible]
        sampled = 0
        limit = min(32, budget // (len(domains) * len(generators)))
        for _ in range(limit):
            if monotonic() >= deadline:
                break
            state = list(start)
            for positions, _, _ in components:
                symbols = [start[position] for position in positions]
                rng.shuffle(symbols)
                for position, symbol in zip(positions, symbols):
                    state[position] = symbol
            source = [layout.owner(state) for layout in compatible]
            destinations = []
            for generator in generators:
                if monotonic() >= deadline:
                    break
                child = tuple(state[position] for position in generator)
                destinations.append([layout.owner(child) for layout in compatible])
            spent += len(destinations)
            if len(destinations) != len(generators):
                break
            sampled += 1
            for destination in destinations:
                for traffic, left, right in zip(totals, source, destination):
                    traffic.record(left, right)
        result.append({
            "domain": name, "allocatable_rows": prod(radix for _, _, radix in components),
            "sampled_parents": sampled, "candidates": sampled * len(generators),
            "layouts": {layout.name: traffic.receipt() for layout, traffic in zip(compatible, totals)},
        })
    return result, spent


def _owner_layouts(graph, world, generators, kind, cyclic_position_orbits, relative_order):
    """Enumerate the complete Pack4 interval ABI, separately from any diagnostics."""
    start = tuple(graph.start)
    degree = len(start)
    alphabet = len(set(start))
    ordinal = kind == "ordinal"
    full = _rank_component(start, tuple(range(degree)), alphabet, ordinal=ordinal)
    orbits = tuple(_rank_component(start, positions, alphabet, ordinal=ordinal)
                   for positions in position_components(degree, generators))
    cyclic_parts = orbits if cyclic_position_orbits else (full,)
    layouts = [
        _Layout.build("cyclic", "cyclic", world, cyclic_parts, start),
        _Layout.build("lex-rank-interval", "lex-rank-interval", world, (full,), start),
    ]
    for suffix in range(1, degree + 1):
        positions = tuple(range(degree - 1, degree - suffix - 1, -1)) + tuple(range(degree - suffix))
        layouts.append(_Layout.build(f"suffix-{suffix}", {"suffix_length": suffix}, world,
                                     ((positions, full[1], full[2]),), start))
    if ordinal and relative_order and world == 2 and _certified_adjacent_swaps(degree, generators):
        layouts.append(_Layout.build(RELATIVE_ORDER, RELATIVE_ORDER, world, (full,), start))

    return layouts, orbits


def owner_catalogue(graph, nodes, *, deadline, cyclic_position_orbits, relative_order, multiset_interval):
    world = len(nodes)
    kind = bitmap_owner_interval_kind(graph)
    if kind is None or kind == "multiset" and not multiset_interval:
        return (), {}
    generators = graph.action["generators"]
    if not generators or monotonic() >= deadline:
        return (), {}
    layouts, orbits = _owner_layouts(graph, world, generators, kind, cyclic_position_orbits, relative_order)
    return layouts, _support_bounds(generators, layouts, orbits, nodes, deadline)


def collect_owner_layout_evidence(
    graph: GraphDefinition,
    world: int,
    *,
    deadline: float | None = None,
    max_candidates: int = 16_384,
    cyclic_position_orbits: bool = True,
    relative_order: bool = False,
    multiset_interval: bool = False,
    nodes=None,
) -> dict:
    """Project one exact prefix and a separately seeded random-walk holdout.

    Only an entire expansion of a BFS depth contributes exact evidence.
    Holdout work is raw generated candidates before deduplication and padding.
    Independent rank-domain draws are uniform over allocatable coordinates.
    The projected size is a Pack4 compact record, including its ID and
    excluding shard headers, framing and padding.
    Neither holdout nor prefix says anything about memory or work at an
    unobserved depth. Owner rows are exact for the advertised native rank domain.
    """
    started = monotonic()
    if type(world) is not int or not 2 <= world <= 128:
        raise ValueError("OWNER_EVIDENCE_WORLD")
    if nodes is not None and len(nodes) != world:
        raise ValueError("OWNER_EVIDENCE_NODE_COUNT")
    if type(max_candidates) is not int or not 1 <= max_candidates <= _MAX_CANDIDATES:
        raise ValueError("OWNER_EVIDENCE_CANDIDATE_BUDGET")
    if deadline is None:
        deadline = started + _DEFAULT_SECONDS
    elif not isfinite(deadline):
        raise ValueError("OWNER_EVIDENCE_DEADLINE")

    if deadline <= started:
        return {"status": "NO_EVIDENCE", "reason": "TIME_LIMIT"}
    kind = bitmap_owner_interval_kind(graph)
    if kind is None or kind == "multiset" and not multiset_interval:
        return {"status": "UNSUPPORTED", "reason": "ORDINAL_PERMUTATION_REQUIRED"}
    start = tuple(graph.start)
    degree = len(start)
    ordinal = kind == "ordinal"
    generators = tuple(sorted(map(tuple, graph.action["generators"])))
    sample_seed = int.from_bytes(sha256(bytes([degree]) + b"".join(map(bytes, generators))).digest(), "big")
    layouts, orbits = _owner_layouts(graph, world, generators, kind, cyclic_position_orbits, relative_order)
    now = monotonic()
    support_bounds = (_support_bounds(generators, layouts, orbits, range(world) if nodes is None else nodes,
                                      min(deadline, now + min(0.035, (deadline - now) / 8)))
                      if ordinal else {})

    owners = {}

    def locate(state):
        if state not in owners:
            owners[state] = tuple(layout.owner(state) for layout in layouts)
        return owners[state]

    def expand(state, projection, stop_at, discovered=None):
        if monotonic() >= stop_at:
            return 0, False
        source_ranks = locate(state)
        operations = 0
        for generator in generators:
            if monotonic() >= stop_at:
                return operations, False
            child = tuple(state[index] for index in generator)
            destination_ranks = locate(child)
            for traffic, source, destination in zip(projection, source_ranks, destination_ranks):
                traffic.record(source, destination)
            if discovered is not None and child not in seen:
                discovered.add(child)
            operations += 1
        return operations, True

    # Reserve independent work and clock budgets for the holdout.
    prefix_budget = max_candidates // 2
    prefix_deadline = started + (deadline - started) * 0.55
    prefix_totals = [_Traffic(world) for _ in layouts]
    prefix_layers = []
    sizes = [1]
    seen = {start}
    frontier = [start]
    prefix_ops = 0
    stop = "LAYER_LIMIT"
    for depth in range(_PREFIX_LAYERS):
        if monotonic() >= prefix_deadline:
            stop = "TIME_LIMIT"
            break
        if prefix_ops + len(frontier) * len(generators) > prefix_budget:
            stop = "CANDIDATE_LIMIT"
            break
        per_layout = [_Traffic(world) for _ in layouts]
        next_frontier = set()
        for state in frontier:
            operations, complete = expand(state, per_layout, prefix_deadline, next_frontier)
            prefix_ops += operations
            if not complete:
                break
        if not complete:
            stop = "TIME_LIMIT"
            break
        next_counts = [[0] * world for _ in layouts]
        for state in next_frontier:
            for owner, counts in zip(locate(state), next_counts):
                counts[owner] += 1
        prefix_layers.append({
            "depth": depth, "candidates": len(frontier) * len(generators),
            "next_unique": len(next_frontier),
            "layouts": {
                layout.name: dict(traffic.receipt(), next_unique_by_rank=counts)
                for layout, traffic, counts in zip(layouts, per_layout, next_counts)
            },
        })
        for total, traffic in zip(prefix_totals, per_layout):
            total.add(traffic)
        if not next_frontier:
            stop = "GRAPH_EXHAUSTED"
            break
        seen.update(next_frontier)
        frontier = sorted(next_frontier)
        sizes.append(len(frontier))
    prefix = {"layer_sizes": sizes, "layers": prefix_layers, "complete": stop == "GRAPH_EXHAUSTED",
              "stop_reason": stop}

    graph_digest = graph.digest()
    now = monotonic()
    rank_samples, rank_ops = _sample_rank_domains(
        start, generators, layouts, sample_seed, max_candidates // 16,
        min(deadline, now + min(0.02, (deadline - now) / 8)),
    )
    heavy_layers = []
    heavy_ops = 0
    if not prefix["complete"] and deadline > monotonic():
        exact_layers = AdjacentLayerSampler.certify(graph)
        if exact_layers is not None:
            counts = exact_layers.layer_sizes
            peak = max(counts)
            heavy = [depth for depth, size in enumerate(counts)
                     if size * 5 >= peak * 4 and depth >= len(sizes)]
            if heavy:
                sample_depths = sorted({heavy[0], max(heavy, key=counts.__getitem__), heavy[-1]})
                parents = min(48, max_candidates // (5 * len(sample_depths) * len(generators)))
                now = monotonic()
                heavy_deadline = now + min(0.065, max(0., deadline - now) / 3)
                for depth in sample_depths:
                    draw_count = min(counts[depth], parents)
                    if draw_count < 16 or monotonic() >= heavy_deadline:
                        break
                    projection = [_Traffic(world) for _ in layouts]
                    for state in exact_layers.iter_sample(depth, draw_count, seed=sample_seed ^ depth):
                        operations, complete = expand(state, projection, heavy_deadline)
                        heavy_ops += operations
                        if not complete:
                            break
                    else:
                        heavy_layers.append({
                            "depth": depth, "layer_size": counts[depth], "sampled_sources": draw_count,
                            "layouts": {layout.name: traffic.receipt()
                                        for layout, traffic in zip(layouts, projection)},
                        })
    walks_by_length = {bounds: [_Traffic(world) for _ in layouts]
                       for bounds in ((12, 31), (32, 55), (56, 80))}
    stratum_sources = dict.fromkeys(walks_by_length, 0)
    walk_totals = [_Traffic(world) for _ in layouts]
    walk_sources = set()
    walk_attempts = explored = samples = 0
    holdout_budget = max_candidates - prefix_ops - rank_ops - heavy_ops
    rng = Random(sample_seed ^ 0x8A5B_7916_46DD_3485)
    holdout_stop = "GRAPH_EXHAUSTED" if prefix["complete"] else "WALK_LIMIT"
    # Independently restarted forward walks. Sample multiple spaced sources
    # from each restart. A source already covered by the prefix is skipped.
    while not prefix["complete"] and walk_attempts < 128:
        if monotonic() >= deadline:
            holdout_stop = "TIME_LIMIT"
            break
        warmup = rng.randrange(12, 65)
        if explored + warmup + len(generators) > holdout_budget:
            holdout_stop = "CANDIDATE_LIMIT"
            break
        walk_attempts += 1
        state = start
        for offset in range(warmup + 17):
            if monotonic() >= deadline:
                holdout_stop = "TIME_LIMIT"
                break
            if explored >= holdout_budget:
                holdout_stop = "CANDIDATE_LIMIT"
                break
            generator = generators[rng.randrange(len(generators))]
            state = tuple(state[index] for index in generator)
            explored += 1
            if (offset >= warmup - 1 and (offset - warmup + 1) % 4 == 0
                    and state not in seen and state not in walk_sources):
                if explored + len(generators) > holdout_budget:
                    holdout_stop = "CANDIDATE_LIMIT"
                    break
                per_sample = [_Traffic(world) for _ in layouts]
                operations, complete = expand(state, per_sample, deadline)
                explored += operations
                if not complete:
                    holdout_stop = "TIME_LIMIT"
                    break
                steps = offset + 1
                bounds = next(bounds for bounds in walks_by_length if bounds[0] <= steps <= bounds[1])
                for total, stratum, traffic in zip(walk_totals, walks_by_length[bounds], per_sample):
                    total.add(traffic)
                    stratum.add(traffic)
                samples += 1
                stratum_sources[bounds] += 1
                walk_sources.add(state)
        if holdout_stop != "WALK_LIMIT":
            break
    holdout = {
        "candidates": samples * len(generators), "walks": walk_attempts, "sampled_sources": samples,
        "distinct_sources": len(walk_sources), "stop_reason": holdout_stop,
        "layouts": {layout.name: traffic.receipt() for layout, traffic in zip(layouts, walk_totals)},
        "by_walk_length": [{"steps": list(bounds), "candidates": sum(totals[0].generated),
                            "distinct_sources": stratum_sources[bounds],
                            "layouts": {layout.name: traffic.receipt() for layout, traffic in zip(layouts, totals)}}
                           for bounds, totals in walks_by_length.items()],
    }
    return {
        "status": "COLLECTED" if prefix_layers or samples else "NO_EVIDENCE",
        "graph_digest": graph_digest, "evidence_version": 3,
        "candidates_evaluated": prefix_ops + rank_ops + heavy_ops + explored,
        "projected_candidate_bytes": _PROJECTED_CANDIDATE_BYTES,
        "prefix": prefix,
        "holdout": holdout,
        "exact_layer_samples": heavy_layers,
        "rank_domain_samples": rank_samples,
        "support_bounds": support_bounds,
        "layouts": {
            layout.name: {
                "option": layout.option, "domain": layout.domain,
                "owner_rows_by_rank": layout.owner_rows(),
                "root_logical_owner": layout.seed_owner,
                "prefix": prefix_traffic.receipt(), "holdout": holdout_traffic.receipt(),
            }
            for layout, prefix_traffic, holdout_traffic in zip(layouts, prefix_totals, walk_totals)
        },
    }
