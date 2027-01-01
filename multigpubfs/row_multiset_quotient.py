"""Exact root-fixing row symmetries for permutation and physical matrix actions."""
from collections import Counter
from dataclasses import dataclass
from math import factorial, prod
from sys import maxsize
from time import perf_counter

from .graph_definition import GraphDefinition, wrap_i64
from .permutation_coordinates import multiset_domain
from .structural_storage import LocalTable, ProofStorage, ProofUnavailable, optional_proof
from .symmetric_cycle_quotient import _blocks as _permutation_normalizer_blocks
from .operator_stabilizer import AnchorMaps, StabilizerDispatch


def _root_groups(rows):
    buckets = {}
    for i, row in enumerate(rows):
        buckets.setdefault(row, []).append(i)
    return tuple(tuple(row) for row in buckets.values())


def _matrix_blocks(root, actions, n, check, *, capture=True):
    """Generate swap-normalizing classes, preserving full physical operators."""
    support = tuple(dict.fromkeys(actions))
    # The root must be fixed. A similarity by a row swap must preserve each
    # operator's modulus and its diagonal plus incoming/outgoing weights.
    groups = _root_groups(root)
    storage = ProofStorage(check)
    buckets = {}
    for group in groups:
        if check:
            check()
        if len(group) == 1:
            buckets[(group, ())] = list(group)
            continue
        for i in group:
            storage.refresh()
            profile = Counter()
            for mod, matrix in support:
                if check:
                    check()
                signature = (mod, matrix[i*n+i],
                             tuple(sorted(matrix[i*n+j] for j in range(n) if j != i)),
                             tuple(sorted(matrix[j*n+i] for j in range(n) if j != i)))
                if signature not in profile:
                    storage.retain(storage.tuple_bytes(4) + 2*storage.tuple_bytes(n-1)
                                   + 2*storage.pointer)
                profile[signature] += 1
            buckets.setdefault((group, frozenset(profile.items())), []).append(i)

    verifier = AnchorMaps(support,n,"matrix",check,capture=capture)

    blocks = []
    for bucket in buckets.values():
        local = []
        for i in bucket:
            for part in local:
                if verifier.verify(part[0], i):
                    part.append(i)
                    break
            else:
                local.append([i])
        blocks.extend(local)
    blocks = tuple(tuple(row) for row in blocks)
    return blocks, verifier.finish(blocks)


def _permutation_blocks(root, moves, check, *, capture=True):
    return _permutation_normalizer_blocks(moves,check,root=root,capture=capture)


def _canonical(rows, blocks):
    result = list(rows)
    for block in blocks:
        for i, row in zip(block, sorted(rows[i] for i in block)):
            result[i] = row
    return tuple(result)


def _multiplicity(rows, blocks, check):
    return prod(multiset_domain(Counter(rows[i] for i in block).values(), check=check)
                for block in blocks)


def _lifts(rows, blocks):
    """Stream the distinct permutations of each row multiset."""
    state = list(rows)
    while True:
        yield tuple(v for row in state for v in row)
        for block in blocks:
            values = [state[i] for i in block]
            i = len(values)-2
            while i >= 0 and values[i] >= values[i+1]:
                i -= 1
            if i >= 0:
                j = len(values)-1
                while values[j] <= values[i]:
                    j -= 1
                values[i], values[j] = values[j], values[i]
            values[i+1:] = reversed(values[i+1:])
            for p, value in zip(block, values):
                state[p] = value
            if i >= 0:
                break
        else:
            return


def _bounded_power(base, exponent, limit):
    """Return the exact power if it is at most limit, else a sentinel."""
    result = 1
    while exponent:
        if exponent & 1:
            result *= base
            if result > limit:
                return limit+1
        exponent >>= 1
        if exponent:
            base = min(limit+1, base*base)
    return result


def _quotient_upper(alphabet, blocks, limit, check):
    """A safe upper bound, truncated only for the capacity decision."""
    count = 1
    for block in blocks:
        if check:
            check()
        width = len(block)
        if alphabet > limit:
            return limit+1
        # Evaluate binomial progressively, to avoid huge intermediate integers.
        ways = 1
        for k in range(1, width+1):
            if check:
                check()
            ways = ways*(alphabet+k-1)//k
            if ways > limit//count:
                return limit+1
        count *= ways
    return count


@dataclass(frozen=True)
class RowMultisetLayers:
    blocks: tuple
    layers: tuple
    sizes: tuple
    operator_applications: int = 0
    operator_direct_equivalent: int = 0
    operator_grouping_seconds: float = 0.0
    operator_map_count: int = 0
    operator_decisions: tuple = ()

    backend = "analytic_root_row_multiset"

    @property
    def domain(self):
        return sum(self.sizes)

    def layer_sizes(self):
        return self.sizes

    def iter_layer_states(self, depth):
        if 0 <= depth < len(self.layers):
            for representative in self.layers[depth]:
                yield from _lifts(representative, self.blocks)

    @classmethod
    @optional_proof
    def compile(cls, graph, check, *, limit=None, reachable_lower=1, operator_orbits=True):
        tick = check if check is not None else lambda: None
        action = graph._data["action"]
        n = action["degree"] if action["kind"] == "permutation" else action["rows"]
        width = 1 if action["kind"] == "permutation" else action["cols"]
        start = tuple(graph.start)
        root = tuple(start[i*width:(i+1)*width] for i in range(n))
        if len(set(root)) == n:
            return None
        storage = ProofStorage(check)
        # Every representative requires at least the outer tuple slots.
        bound = maxsize//max(1, storage.tuple_bytes(n))
        if storage.remaining is not None:
            bound = min(bound, storage.remaining//storage.tuple_bytes(n))
        limit = min(bound, limit) if limit is not None else bound
        if limit < 1:
            return None
        if action["kind"] == "permutation":
            moves = tuple(dict.fromkeys(tuple(m) for m in action["generators"]))
            blocks, stabilizer = _permutation_blocks(root, moves, tick,capture=operator_orbits)
            alphabet = len(set(root))

            def successors(rows, labels):
                for label in labels:
                    tick()
                    yield tuple(rows[i] for i in moves[label])

        else:
            moves = tuple(dict.fromkeys((g["modulo"], tuple(g["matrix"]))
                                        for g in action["generators"]))
            blocks, stabilizer = _matrix_blocks(root, moves, n, tick,capture=operator_orbits)
            # For a nonzero modulus every post-transition entry belongs to
            # [0, max(modulus)). Any start-only row outside is also allowed.
            # Modulo zero uses the complete signed-64 state space.
            if any(mod == 0 for mod, _ in moves):
                alphabet = _bounded_power(1 << 64, width, limit)
            else:
                maximum = max(mod for mod, _ in moves)
                alphabet = _bounded_power(maximum, width, limit)
                if alphabet <= limit:
                    alphabet += sum(any(v < 0 or v >= maximum for v in row)
                                    for row in set(root))


        group_order = prod(factorial(len(block)) for block in blocks)
        if group_order == 1:
            return None
        lower = (reachable_lower-1)//group_order + 1
        if lower > limit:
            return None
        upper = _quotient_upper(alphabet, blocks, limit, tick)
        # No unbounded speculative host traversal in a cold unlimited call.
        # A fitting proved finite upper bound is different from an unknown
        # orbit; the latter needs the caller lease or measured continuation.
        if (upper > limit and getattr(check, "remaining_seconds", None) is None
                and getattr(check, "continuation", None) is None):
            return None
        if action["kind"] == "matrix":
            storage.refresh()
            programs = []
            for mod, matrix in moves:
                tick()
                # Omitting zero summands preserves the exact signed wrapping
                # and modulus semantics even for mixed or composite moduli.
                if 0 in matrix:
                    row_counts = tuple(sum(bool(matrix[i*n+j]) for j in range(n))
                                       for i in range(n))
                    required = (storage.tuple_bytes(n)
                                + sum(storage.tuple_bytes(c) + c*storage.tuple_bytes(2)
                                      for c in row_counts))
                    try:
                        storage.retain(required)
                    except ProofUnavailable:
                        # A failed sparse admission does not exclude dense
                        # generation or the independently proved quotient.
                        programs.append((mod, None, matrix))
                        continue
                    sparse = tuple(tuple((j, matrix[i*n+j]) for j in range(n)
                                         if matrix[i*n+j]) for i in range(n))
                    programs.append((mod, sparse, None))
                else:
                    programs.append((mod, None, matrix))

            def successors(rows, labels):
                state = None
                for label in labels:
                    tick()
                    mod,sparse,matrix = programs[label]
                    if sparse is None:
                        if state is None:
                            state = tuple(v for row in rows for v in row)
                        result = GraphDefinition._multiply(matrix, state, n, width, mod)
                        yield tuple(tuple(result[i*width:(i+1)*width]) for i in range(n))
                    else:
                        def entry(terms, c):
                            value = wrap_i64(sum(weight*rows[j][c] for j, weight in terms))
                            return value % mod if mod else value

                        yield tuple(tuple(entry(terms, c) for c in range(width))
                                    for terms in sparse)

        table = LocalTable(check, total=lower)
        table.storage.fits(lower*table.storage.tuple_bytes(n))
        seed = _canonical(root, blocks)
        layers, sizes, seen = [(seed,)], [], {seed}
        try:
            dispatch = StabilizerDispatch(stabilizer,check) if stabilizer is not None else None
        except (ProofUnavailable,MemoryError):
            dispatch = None
        applications = direct_equivalent = 0
        while True:
            following, count = [], 0
            for rows in layers[-1]:
                tick()
                count += _multiplicity(rows, blocks, tick)
                labels = dispatch.choose(rows) if dispatch is not None else range(len(moves))
                direct_equivalent += len(moves)
                applications += len(labels)
                entered = perf_counter() if dispatch is not None else None
                for child in successors(rows,labels):
                    key = _canonical(child, blocks)
                    if key not in seen:
                        if len(seen) >= limit:
                            raise ProofUnavailable("ROW_MULTISET_TABLE_FULL")
                        table.add(key, *key)
                        seen.add(key)
                        following.append(key)
                if dispatch is not None:
                    dispatch.observe(len(labels),perf_counter()-entered)
            sizes.append(count)
            table.advance(seen, len(layers[-1]))
            if not following:
                break
            layers.append(tuple(following))
        if sum(sizes) < reachable_lower:
            raise RuntimeError("ROW_MULTISET_ORBIT_MISMATCH")
        return cls(blocks,tuple(layers),tuple(sizes),applications,direct_equivalent,
                   dispatch.group_seconds if dispatch is not None else 0.0,
                   len(stabilizer.anchor_maps) if stabilizer is not None else 0,
                   tuple(sorted(dispatch.decisions.items())) if dispatch is not None else ())
