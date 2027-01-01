"""Recover hidden graph swaps from a simultaneous rank-one factorization."""

from collections import Counter
from dataclasses import dataclass
from math import gcd

from .graph_definition import GraphDefinition, I64_MAX, wrap_i64
from .structural_storage import optional_proof


@dataclass(frozen=True)
class TreeFrame:
    plan: object
    seed: tuple
    vectors: tuple
    parents: tuple
    tokens: tuple
    alphabet: tuple
    modulus: int

    backend = "analytic_matrix_tree_frame"

    @property
    def domain(self):
        return self.plan.domain

    def layer_sizes(self):
        return self.plan.layer_sizes()

    def iter_layer_states(self, depth):
        cols = len(self.alphabet[0])
        for row in self.plan.iter_layer_states(depth):
            result = list(self.seed)
            # A permutation preserves each column sum. Route its zero-sum
            # change up the tree; each edge flow multiplies one basis vector.
            delta = [[a-b for a, b in zip(self.alphabet[x], self.alphabet[y])]
                     for x, y in zip(row, self.tokens)]
            for e in reversed(range(len(self.parents))):
                for k, amount in enumerate(delta[e+1]):
                    delta[self.parents[e]][k] += amount
                    for i, v in enumerate(self.vectors[e]):
                        result[i*cols+k] += v * amount
            yield tuple(x % self.modulus if self.modulus else wrap_i64(x) for x in result)

    @classmethod
    @optional_proof
    def compile(cls, graph, *, check=None, evidence=None):
        from .workload_geometry import (IndependentPermutationLayers, StarTranspositionLayers,
                                        TranspositionPathLayers)

        action = graph._data["action"]
        if action["kind"] != "matrix":
            return None
        tick = check if check is not None else lambda: None
        n, cols = action["rows"], action["cols"]
        gens = action["generators"]
        mod = gens[0]["modulo"]
        ring = mod or 1 << 64
        seed = tuple(graph.start)
        if mod and any(not 0 <= x < mod for x in seed):
            return None
        # D_i = I - M_i = u_i v_i. A unit pivot suffices over any
        # supported ring. Failure is not a rank test over a field.
        labels, us, vs = [], [], []
        ids = {}
        for gen in gens:
            tick()
            if gen["modulo"] != mod:
                return None
            matrix = gen["matrix"]
            rows = []
            for i in range(n):
                tick()
                row = matrix[i*n:(i+1)*n]
                if mod and (1 << 64) % mod and sum(map(abs, row))*(mod-1) > I64_MAX:
                    return None
                rows.append(tuple(((i == j) - x) % ring for j, x in enumerate(row)))
            pivot = next(((i, j) for i, row in enumerate(rows) for j, x in enumerate(row)
                          if x and gcd(x, ring) == 1), None)
            if pivot is None:
                if any(any(row) for row in rows):
                    return None
                labels.append(None)
                continue
            i, j = pivot
            inv = pow(rows[i][j], -1, ring)
            u = tuple(row[j] for row in rows)
            v = tuple(x * inv % ring for x in rows[i])
            for a, row in zip(u, rows):
                tick()
                if any(a*b % ring != x for b, x in zip(v, row)):
                    return None
            key = u, v
            if key not in ids:
                ids[key] = len(us)
                us.append(u)
                vs.append(v)
            labels.append(ids[key])
        edges = len(us)
        if not edges:
            return None
        # A tree on r vertices has incidence Gram rank at least r-2
        # after reduction modulo any prime divisor of the ring. The
        # ambient dimension therefore bounds r, even with extra edges.
        if edges > (n+2)*(n+1)//2:
            return None

        def dot(a, b):
            return sum(x*y for x, y in zip(a, b)) % ring

        def neighbors(i):
            return {j for j, u in enumerate(us) if j != i and dot(vs[i], u)}

        # Incident edges have unit pairing. Three pairwise adjacent
        # edges have cyclic pairing product +1 for a star and -1 for
        # a triangle, independent of all rank-one pivot scalings.
        # This proposes incidences only. In characteristic two they
        # may be ambiguous; the full intertwining test below governs.
        first = neighbors(0)
        star = {0}
        if first:
            j = min(first)
            star.add(j)
            a = dot(vs[0], us[j])
            for k in first - {j}:
                tick()
                if a * dot(vs[j], us[k]) * dot(vs[k], us[0]) % ring == 1:
                    star.add(k)
        stars = [frozenset(star)]
        vertices = {stars[0]: 0}
        endpoints = [[] for _ in us]
        for i in star:
            endpoints[i].append(0)
        parents, order = [], []
        for parent, current in enumerate(stars):
            for i in sorted(current):
                tick()
                if len(endpoints[i]) == 2:
                    continue
                adjacent = neighbors(i)
                if not current - {i} <= adjacent:
                    return None
                other = frozenset((adjacent - current) | {i})
                if other in vertices or len(stars) >= n+2:
                    return None
                child = len(stars)
                vertices[other] = child
                stars.append(other)
                order.append(i)
                parents.append(parent)
                for j in other:
                    endpoints[j].append(child)
                    if len(endpoints[j]) > 2:
                        return None
        if any(len(pair) != 2 for pair in endpoints):
            return None

        # Orient the spanning tree from each parent to its child.
        # With incidence B, normalize tree factors so V U = B^T B.
        # The columns of B span every zero-sum change of tokens.
        vectors, potentials = [], [(0,) * cols]
        origin = (0,) * n
        points = [origin]
        reference = {}
        for e, i in enumerate(order):
            tick()
            parent = parents[e]
            if e == 0:
                scale = 1
            else:
                other = reference[parent]
                sign = 1 if parents[other] == parent else -1
                scale = sign * dot(vs[i], vectors[other]) % ring
                if gcd(scale, ring) != 1:
                    return None
            reference.setdefault(parent, e)
            reference[e+1] = e
            u = tuple(x*scale % ring for x in us[i])
            vectors.append(u)
            points.append(tuple((a+b) % ring for a, b in zip(points[parent], u)))
            inv = pow(scale, -1, ring)
            potentials.append(tuple((potentials[parent][k] + inv*dot(vs[i], seed[k::cols])) % ring
                                    for k in range(cols)))

        # Certify all generators on the original seed and every direction
        # of the affine frame. Pairings alone cannot rule out a nonzero
        # residual component around a cycle in the common kernel of V.
        for i, (a, b) in enumerate(endpoints):
            tick()
            difference = tuple((y-x) % ring for x, y in zip(points[a], points[b]))
            pivot = next(k for k, x in enumerate(us[i]) if gcd(x, ring) == 1)
            scale = difference[pivot] * pow(us[i][pivot], -1, ring) % ring
            if gcd(scale, ring) != 1 or any(
                    x*scale % ring != y for x, y in zip(us[i], difference)):
                return None
            for e, u in enumerate(vectors):
                parent, child = parents[e], e+1
                pairing = (int(child == b) - int(child == a)
                           - int(parent == b) + int(parent == a))
                if dot(vs[i], u) != scale * pairing % ring:
                    return None
            for k in range(cols):
                if dot(vs[i], seed[k::cols]) != scale * (potentials[b][k]-potentials[a][k]) % ring:
                    return None
        # Applying the normalized tree covectors recovers all edge
        # differences. Equal decoded rows can only differ by a constant
        # translation of the whole alphabet.
        if gcd(len(stars), ring) != 1:
            counts = Counter(potentials)
            for shift, multiplicity in counts.items():
                tick()
                if any(shift) and multiplicity == counts[potentials[0]] and all(
                        counts[tuple((a+b) % ring for a, b in zip(x, shift))] == count
                        for x, count in counts.items()):
                    return None
        codes = {}
        tokens = tuple(codes.setdefault(x, len(codes)) for x in potentials)
        moves = []
        for label in labels:
            tick()
            move = list(range(len(stars)))
            if label is not None:
                a, b = endpoints[label]
                move[a], move[b] = b, a
            moves.append(move)
        if evidence is not None:
            from .workload_geometry import record_swap_bounds
            record_swap_bounds(tokens, moves, evidence, tick)
        reduced = GraphDefinition.permutation(moves, list(tokens))
        for compiler in (TranspositionPathLayers, StarTranspositionLayers, IndependentPermutationLayers):
            tick()
            plan = (compiler.compile(reduced, check=check, traversal=True)
                    if compiler is IndependentPermutationLayers else compiler.compile(reduced, check=check))
            if plan is not None:
                return cls(plan, seed, tuple(vectors), tuple(parents),
                           tokens, tuple(codes), mod)
        return None
