"""Exact root-stabilizing conjugation for permutation actions."""

from collections import Counter
from dataclasses import dataclass
from math import factorial, prod

from .structural_storage import LocalTable, ProofStorage, ProofUnavailable, optional_proof


def _group(moves, tick):
    """Find all automorphisms when refinement distinguishes an anchored arc.

    If fixing one ordered adjacency gives discrete colors, at most one
    automorphism maps it to each possible image. Enumerate those images,
    never permutations of the remaining vertices. Verify full operators:
    aggregate incidence alone loses direction and generator boundaries.
    """
    ids = range(len(moves[0]))
    adjacency = [Counter() for _ in ids]
    labels = {m: i for i, m in enumerate(moves)}
    for m in moves:
        tick()
        for i, j in enumerate(m):
            if i != j:
                adjacency[i][j] += 1

    def refine(arc):
        colors = tuple(1 if i == arc[0] else 2 if i == arc[1] else 0 for i in ids)
        while True:
            tick()
            rows = [(colors[i], tuple(sorted((colors[j], w) for j, w in adjacency[i].items())))
                    for i in ids]
            palette = {key: k for k, key in enumerate(sorted(set(rows)))}
            updated = tuple(palette[key] for key in rows)
            if len(palette) == len(ids):
                return updated
            if updated == colors:
                return None
            colors = updated

    arcs = [(i, j) for i in ids for j in adjacency[i]]
    def signature(arc):
        i, j = arc
        return len(adjacency[i]), len(adjacency[j]), adjacency[i][j]

    frequencies = Counter(map(signature, arcs))
    for anchor in sorted(arcs, key=lambda a: frequencies[signature(a)]):
        if frequencies[signature(anchor)] == 1:
            continue
        left = refine(anchor)
        if left is not None:
            break
    else:
        return ()
    storage = ProofStorage(tick)
    group = []
    for arc in arcs:
        if signature(arc) != signature(anchor):
            continue
        right = left if arc == anchor else refine(arc)
        if right is None:
            continue
        index = dict(zip(right, ids))
        p = tuple(index[c] for c in left)
        inv = [None] * len(p)
        for i, j in enumerate(p):
            inv[j] = i
        pi = []
        for m in moves:
            tick()
            image = tuple(p[m[i]] for i in inv)
            if image not in labels:
                break
            pi.append(labels[image])
        else:
            storage.retain(2*storage.tuple_bytes(len(p)) + storage.tuple_bytes(len(pi)))
            group.append((p, tuple(inv), tuple(pi)))
    return tuple(group)


def _centralizer(p):
    # A commuting permutation permutes equal cycles and rotates each one.
    lengths, seen = Counter(), set()
    for i in range(len(p)):
        if i in seen:
            continue
        size = 0
        while i not in seen:
            seen.add(i)
            size += 1
            i = p[i]
        lengths[size] += 1
    return prod(k**m * factorial(m) for k, m in lengths.items())


def _image(state, p, inv):
    return tuple(p[state[i]] for i in inv)


@dataclass(frozen=True)
class ConjugateLayers:
    seed: tuple
    group: tuple
    layers: tuple
    sizes: tuple
    symbol_actions: tuple

    def layer_sizes(self):
        return self.sizes

    def iter_layer_states(self, depth):
        if 0 <= depth < len(self.layers):
            for state in self.layers[depth]:
                for row in sorted({_image(state, q, inv)
                                   for (_, inv, _), q in zip(self.group, self.symbol_actions)}):
                    yield tuple(self.seed[j] for j in row)

    @classmethod
    @optional_proof
    def compile(cls, seed, moves, limit, check):
        from .permutation_coordinates import multiset_domain, position_components

        tick = check if check is not None else lambda: None
        if limit < 1 or not moves:
            return None
        n = len(seed)
        if n < 2:
            return None

        # Normalize symbols by their first position. A position automorphism
        # is root-compatible exactly when it preserves this equality relation,
        # not necessarily the individual symbol names. The induced label
        # renaming then compensates the position permutation at the root.
        representative = {}
        root = tuple(representative.setdefault(x, i) for i, x in enumerate(seed))

        swaps = []
        for m in moves:
            tick()
            if sum(i != j for i, j in enumerate(m)) == 2:
                swaps.append(m)
        # Connected transpositions certify the full multiset orbit. Without
        # that hypothesis, only a lower bound follows from swap components.
        # Neither the quotient nor the distance proof requires a full domain.
        blocks = tuple(position_components(n, swaps, check=tick))
        reachable_lower = prod(multiset_domain(Counter(seed[i] for i in block).values(), check=tick)
                               for block in blocks)
        domain_upper = multiset_domain(Counter(seed).values(), check=tick)
        full_domain = reachable_lower == domain_upper

        # The current group finder certifies a discrete anchored arc, so
        # each valid automorphism is determined by its image of that arc.
        lower = (reachable_lower-1) // (n*(n-1)) + 1
        storage = ProofStorage(check)
        position_group = ()
        # This lower bound applies only to the explicit anchored-arc
        # group. A compact normalizing subgroup may be much larger.
        if lower <= limit:
            try:
                storage.fits(lower * storage.tuple_bytes(n))
                position_group = _group(moves, tick)
            except ProofUnavailable:
                position_group = ()
        if not position_group:
            if len(representative) == n:
                from .symmetric_cycle_quotient import SymmetricCycleLayers

                return SymmetricCycleLayers.compile(seed, moves, limit, check, reachable_lower)
            from .graph_definition import GraphDefinition
            from .row_multiset_quotient import RowMultisetLayers

            # This candidate is not limited by a discrete-arc group size or
            # the presence of transpositions in the original action set.
            graph = GraphDefinition.permutation([list(m) for m in moves], list(seed))
            return RowMultisetLayers.compile(graph, check, limit=limit,
                                             reachable_lower=reachable_lower)
        storage.refresh()
        compatible, symbol_actions = [], []
        for p, inv, pi in position_group:
            tick()
            q = tuple(root[p[i]] for i in range(n))
            if all(q[root[i]] == root[p[i]] for i in range(n)):
                storage.retain(storage.tuple_bytes(n) + 2*storage.pointer)
                compatible.append((p, inv, pi))
                symbol_actions.append(q)
        group, symbol_actions = tuple(compatible), tuple(symbol_actions)
        if len(group) < 2:
            return None

        # Orbit-stabilizer gives a lower bound even if the orbit is unknown.
        # For the distinct, full symmetric domain Burnside gives exact size.
        lower = (reachable_lower-1) // len(group) + 1
        total = (sum(_centralizer(p) for p, _, _ in group) // len(group)
                 if full_domain and len(representative) == n else None)
        if lower > limit or total is not None and total > limit:
            return None
        table = LocalTable(check, total=total if total is not None else lower)
        table.storage.fits((total if total is not None else lower) * storage.tuple_bytes(n))
        layers, sizes, seen = [(root,)], [], {root}
        while True:
            following, count = [], 0
            for state in layers[-1]:
                tick()
                stabilizer = [pi for (_, inv, pi), q in zip(group, symbol_actions)
                              if _image(state, q, inv) == state]
                count += len(group) // len(stabilizer)
                covered = set()
                for i, m in enumerate(moves):
                    if i in covered:
                        continue
                    tick()
                    covered.update(pi[i] for pi in stabilizer)
                    child = tuple(state[j] for j in m)
                    child = min(_image(child, q, inv)
                                for (_, inv, _), q in zip(group, symbol_actions))
                    if child not in seen:
                        if len(seen) >= limit:
                            raise ProofUnavailable("CONJUGATE_QUOTIENT_TABLE_FULL")
                        table.add(child)
                        seen.add(child)
                        following.append(child)
            sizes.append(count)
            table.advance(seen, len(layers[-1]))
            if not following:
                break
            layers.append(tuple(following))
        # The exact reachability certificate is completion of quotient BFS,
        # not equality with the possibly much larger ambient multiset domain.
        if (total is not None and len(seen) != total
                or not reachable_lower <= sum(sizes) <= domain_upper
                or full_domain and sum(sizes) != domain_upper):
            raise RuntimeError("CONJUGATE_ORBIT_MISMATCH")
        return cls(seed, group, tuple(layers), tuple(sizes), symbol_actions)
