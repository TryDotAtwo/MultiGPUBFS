"""Exact conjugation on permutations with a regular action on rooted arcs."""

from collections import Counter
from dataclasses import dataclass
from math import factorial, prod

from .structural_storage import LocalTable, ProofStorage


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

    def layer_sizes(self):
        return self.sizes

    def iter_layer_states(self, depth):
        if 0 <= depth < len(self.layers):
            for state in self.layers[depth]:
                for row in sorted({_image(state, p, inv) for p, inv, _ in self.group}):
                    yield tuple(self.seed[j] for j in row)

    @classmethod
    def compile(cls, seed, moves, limit, check):
        from .permutation_coordinates import position_components

        tick = check if check is not None else lambda: None
        if len(set(seed)) != len(seed):
            return None
        swaps = []
        for m in moves:
            tick()
            if sum(i != j for i, j in enumerate(m)) == 2:
                swaps.append(m)
        # This hypothesis gives the full symmetric domain for Burnside.
        if not swaps or len(tuple(position_components(len(seed), swaps, check=tick))) != 1:
            return None
        n = len(seed)
        domain = factorial(n)
        # The image of the distinguished arc fixes the automorphism.
        lower = (domain-1) // (n*(n-1)) + 1
        if lower > limit:
            return None
        storage = ProofStorage(check)
        storage.fits(lower * storage.tuple_bytes(n))
        group = _group(moves, tick)
        if len(group) < 2:
            return None
        total = sum(_centralizer(p) for p, _, _ in group) // len(group)
        if total > limit:
            return None
        table = LocalTable(check, total=total)
        table.storage.fits(total * storage.tuple_bytes(n))
        root = tuple(range(n))
        layers, sizes, seen = [(root,)], [], {root}
        while True:
            following, count = [], 0
            for state in layers[-1]:
                tick()
                stabilizer = [pi for p, inv, pi in group if _image(state, p, inv) == state]
                count += len(group) // len(stabilizer)
                covered = set()
                for i, m in enumerate(moves):
                    if i in covered:
                        continue
                    tick()
                    covered.update(pi[i] for pi in stabilizer)
                    child = tuple(state[j] for j in m)
                    child = min(_image(child, p, inv) for p, inv, _ in group)
                    if child not in seen:
                        table.add(child)
                        seen.add(child)
                        following.append(child)
            sizes.append(count)
            table.advance(seen, len(layers[-1]))
            if not following:
                break
            layers.append(tuple(following))
        if len(seen) != total or sum(sizes) != domain:
            raise RuntimeError("CONJUGATE_ORBIT_MISMATCH")
        return cls(seed, group, tuple(layers), tuple(sizes))
