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
    block_cosets: object = None
    coset_active_from: int | None = None
    coset_receipt: dict | None = None

    backend = "analytic_root_row_multiset"

    @property
    def domain(self):
        return sum(self.sizes)

    def layer_sizes(self):
        return self.sizes

    def iter_layer_states(self, depth):
        if 0 <= depth < len(self.layers):
            for representative in self.layers[depth]:
                if self.block_cosets is not None and depth >= self.coset_active_from:
                    yield from self.block_cosets.lifts(representative)
                else:
                    yield from _lifts(representative, self.blocks)

    @classmethod
    @optional_proof
    def compile(cls, graph, check, *, limit=None, reachable_lower=1, operator_orbits=True, block_extensions=True, coset_operator_orbits=True):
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
        extension=None
        active_from=None
        coset_receipt={"decision":"disabled" if not block_extensions else "no_certificate"}
        if block_extensions:
            from .block_normalizer_extension import discover_block_cosets
            began=perf_counter()
            try:
                extension=discover_block_cosets(root,blocks,moves,action["kind"],check)
            except (ProofUnavailable,MemoryError):
                coset_receipt["decision"]="discovery_deferred"
            coset_receipt["discovery_seconds"]=perf_counter()-began
        if extension is not None:
            coset_receipt.update(order=extension.order,full=extension.full,
                                 search_tested=extension.tested,decision="pending")
        if lower > limit:
            # Capacity is a separate objective from runtime. A larger
            # proved group weakens the necessary representative lower
            # bound; it does not prove the entire traversal fits.
            if extension is None:
                return None
            lower=(reachable_lower-1)//(group_order*extension.order)+1
            if lower>limit:
                return None
            active_from=0
            coset_receipt["decision"]="capacity"

        upper = _quotient_upper(alphabet, blocks, limit, tick)
        if upper>limit and extension is not None and (action["kind"]=="permutation" or alphabet<=limit):
            # A truncated power sentinel is not an actual alphabet size.
            extended_upper=extension.ambient_upper(alphabet,limit,tick)
            coset_receipt["extended_ambient_upper"]=extended_upper
            if extended_upper<=limit:
                active_from=0
                lower=(reachable_lower-1)//(group_order*extension.order)+1
                upper=extended_upper
                coset_receipt["decision"]="capacity"
                coset_receipt["activated_depth"]=0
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
        if active_from == 0:
            seed=extension.canonical(seed,tick)[0]
        layers, sizes, seen = [(seed,)], [], {seed}
        try:
            dispatch = StabilizerDispatch(stabilizer,check) if stabilizer is not None else None
        except (ProofUnavailable,MemoryError):
            dispatch = None
        applications = direct_equivalent = 0
        coset_dispatch=None
        coset_attempted=False
        extra_rate=None
        factors={seed:1} if active_from is not None else {}
        while True:
            if active_from is not None and operator_orbits and coset_operator_orbits and not coset_attempted:
                coset_attempted=True
                if extension.label_maps is not None:
                    from .coset_stabilizer import CosetStabilizerDispatch
                    try:
                        coset_dispatch=CosetStabilizerDispatch(extension,stabilizer,len(moves),check,dispatch)
                    except (ProofUnavailable,MemoryError):
                        coset_receipt["operator_grouping"]="resource_deferred"
            following, count = [], 0
            following_factors={}
            layer_started=perf_counter()
            before_applications=applications
            for rows in layers[-1]:
                tick()
                multiplicity=_multiplicity(rows, blocks, tick)
                if active_from is not None:
                    multiplicity*=factors[rows]
                count += multiplicity
                labels = dispatch.choose(rows) if dispatch is not None else range(len(moves))
                if coset_dispatch is not None:
                    labels=coset_dispatch.choose(rows,labels)
                direct_equivalent += len(moves)
                applications += len(labels)
                entered = perf_counter() if dispatch is not None or coset_dispatch is not None else None
                for child in successors(rows,labels):
                    key = _canonical(child, blocks)
                    factor=1
                    if active_from is not None:
                        key,factor=extension.canonical(key,tick)
                    if key not in seen:
                        if len(seen) >= limit:
                            raise ProofUnavailable("ROW_MULTISET_TABLE_FULL")
                        table.add(key, *key)
                        seen.add(key)
                        following.append(key)
                        if active_from is not None:
                            following_factors[key]=factor
                if entered is not None:
                    elapsed=perf_counter()-entered
                    if dispatch is not None:
                        dispatch.observe(len(labels),elapsed)
                    if coset_dispatch is not None:
                        coset_dispatch.observe(len(labels),elapsed)
            sizes.append(count)
            table.advance(seen, len(layers[-1]))
            if not following:
                break
            if extension is not None and active_from is None:
                # Conditional price estimate at an actual completed layer:
                # one expansion batch per source representative. The next
                # layer can eliminate no more than floor((1-1/|L|)*N)
                # of its K representatives, so avoid repeatedly sampling
                # when even that benefit cannot pay observed conversion.
                elapsed=perf_counter()-layer_started
                per_rep=elapsed/len(layers[-1])
                labels_per_rep=(applications-before_applications)/len(layers[-1])
                nnext=len(following)
                upper_saved=nnext-(nnext+extension.order-1)//extension.order
                prior=len(seen)-nnext
                if upper_saved and (extra_rate is None or
                        upper_saved*per_rep>extra_rate*(prior+nnext)):
                    started=perf_counter()
                    try:
                        table.storage.refresh()
                        table.storage.fits(nnext*(table.storage.tuple_bytes(n)+n*table.storage.tuple_bytes(width)))
                        trial={key:extension.canonical(key,tick) for key in following}
                        extra=perf_counter()-started
                        extra_rate=extra/nnext
                        merged_factors=dict(trial.values())
                        merged=tuple(merged_factors)
                        saved=nnext-len(merged)
                        # The completed probe is sunk. Account for old
                        # visited-key conversion and added canonicalization
                        # on the next expansion, using observed prices only.
                        base_price=nnext*per_rep
                        new_price=(len(merged)*(per_rep+labels_per_rep*extra_rate)
                                   +prior*extra_rate)
                        coset_receipt.update(decision="price_deferred",base_frontier=nnext,
                                             extended_frontier=len(merged),probe_seconds=extra,
                                             observed_rep_seconds=per_rep,
                                             estimated_base_seconds=base_price,
                                             estimated_extension_seconds=new_price)
                        if saved and new_price<base_price:
                            # Need both old and new seen sets during the
                            # atomic conversion; no mutation of the old set
                            # before complete verification of the new keys.
                            table.storage.refresh()
                            table.storage.fits(len(seen)*(table.storage.tuple_bytes(n)
                                               +sum(table.storage.tuple_bytes(width) for _ in range(n))))
                            new_seen=set()
                            for key in seen:
                                tick()
                                new_seen.add(trial[key][0] if key in trial else extension.canonical(key,tick)[0])
                            merged_list=list(merged)
                            new_table=LocalTable(check,total=0)
                            new_table.done=len(new_seen)-len(merged_list)
                            seen,following,table=new_seen,merged_list,new_table
                            following_factors=merged_factors
                            active_from=len(layers)
                            coset_receipt["decision"]="observed_price"
                            coset_receipt["activated_depth"]=active_from
                    except (ProofUnavailable,MemoryError):
                        coset_receipt["decision"]="conversion_deferred"
                else:
                    coset_receipt["decision"]="price_deferred"
            layers.append(tuple(following))
            factors=following_factors
        if coset_dispatch is not None:
            coset_receipt["operator_grouping"]=coset_dispatch.receipt()
        elif extension is not None:
            coset_receipt.setdefault("operator_grouping","not_admitted" if operator_orbits and coset_operator_orbits else "disabled")
        if sum(sizes) < reachable_lower:
            raise RuntimeError("ROW_MULTISET_ORBIT_MISMATCH")
        return cls(blocks,tuple(layers),tuple(sizes),applications,direct_equivalent,
                   dispatch.group_seconds if dispatch is not None else 0.0,
                   len(stabilizer.anchor_maps) if stabilizer is not None else 0,
                   tuple(sorted(dispatch.decisions.items())) if dispatch is not None else (),
                   extension if active_from is not None else None,active_from,coset_receipt)
