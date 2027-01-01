"""Recover hidden tree swaps from a simultaneous rank-one factorization."""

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
    signs: tuple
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
                        result[i*cols+k] += self.signs[e] * v * amount
            yield tuple(x % self.modulus if self.modulus else wrap_i64(x) for x in result)

    @classmethod
    @optional_proof
    def compile(cls, graph, *, check=None):
        from .workload_geometry import (IndependentPermutationLayers, StarTranspositionLayers,
                                        TranspositionPathLayers)

        action = graph.action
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
        # The tree incidence Gram matrix has rank
        # at least edges-1 (kernel consists of constant potentials
        # in the zero-sum space). Thus more cannot fit in n dimensions.
        if edges > n + 1:
            return None
        def dot(a, b):
            return sum(x*y for x, y in zip(a, b)) % ring

        links = []
        for i, v in enumerate(vs):
            tick()
            if dot(v, us[i]) != 2 % ring:
                return None
            links.append({j: a for j, u in enumerate(us) if i != j and (a := dot(v, u))})
        # A leaf edge has a clique as its open neighborhood. Grow away
        # from that leaf, then verify the entire inferred incidence.
        root = next((i for i, row in enumerate(links)
                     if all(row.keys() - {j} <= links[j].keys() for j in row)), None)
        if root is None:
            return None
        order, indices, scales = [root], {root: 0}, [1]
        parents, signs = [0], [1]
        incident = [{root}, {root}]
        for e, i in enumerate(order):
            tick()
            for j, a in links[i].items():
                if j in indices:
                    continue
                if a * links[j].get(i, 0) % ring != 1:
                    return None
                indices[j] = len(order)
                order.append(j)
                scales.append(scales[e] * links[j][i] % ring)
                parents.append(e+1)
                signs.append(-signs[e])
                incident[e+1].add(j)
                incident.append({j})
        if len(order) != edges:
            return None
        vectors, potentials = [], [(0,) * cols]
        for e, i in enumerate(order):
            tick()
            neighbors = (incident[parents[e]] | incident[e+1]) - {i}
            if links[i].keys() != neighbors or any(
                    links[i][j]*scales[indices[j]] % ring != scales[e] for j in neighbors):
                return None
            vectors.append(tuple(x*scales[e] % ring for x in us[i]))
            inv = pow(scales[e], -1, ring)
            potentials.append(tuple((potentials[parents[e]][k] +
                                     signs[e]*inv*dot(vs[i], seed[k::cols])) % ring
                                    for k in range(cols)))
        # With B the signed vertex-edge incidence, VU = B^T B and
        # V seed = B^T potentials. Therefore each original step changes
        # the decoded state by exactly the flow of its token swap.
        # Applying V recovers all edge differences. Equal decoded rows
        # can only differ by a constant translation of the whole alphabet.
        if gcd(edges+1, ring) != 1:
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
            move = list(range(edges+1))
            if label is not None:
                e = indices[label]
                a, b = parents[e], e+1
                move[a], move[b] = b, a
            moves.append(move)
        reduced = GraphDefinition.permutation(moves, list(tokens))
        for compiler in (TranspositionPathLayers, StarTranspositionLayers, IndependentPermutationLayers):
            tick()
            plan = (compiler.compile(reduced, check=check, traversal=True)
                    if compiler is IndependentPermutationLayers else compiler.compile(reduced, check=check))
            if plan is not None:
                return cls(plan, seed, tuple(vectors), tuple(parents), tuple(signs),
                           tokens, tuple(codes), mod)
        return None
