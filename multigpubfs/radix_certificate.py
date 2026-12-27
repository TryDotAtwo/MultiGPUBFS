"""Finite proofs of a linear action on words, including composite alphabets."""

from collections import defaultdict, deque
from dataclasses import dataclass
from math import gcd

from .graph_definition import GraphDefinition
from .structural_storage import ProofStorage


class Span:
    """Incremental span in (Z/q)^n. Never divide by a nonunit.

    A unit pivot gives a cheap reduction. An unresolved nonunit needs
    a modular membership test. Every retained nonunit strictly enlarges
    the subgroup and every pivot removes one coordinate from later rows.
    """

    def __init__(self, q, storage):
        self.q, self.storage = q, storage
        self.pivots, self.generators = {}, []

    def insert(self, vector):
        q, storage = self.q, self.storage
        storage.check()
        for i, row in self.pivots.items():
            if vector[i]:
                scale = vector[i]
                vector = tuple((a - scale*b) % q for a, b in zip(vector, row, strict=True))
        if not any(vector):
            return False
        pivot = next((i for i, a in enumerate(vector) if gcd(a, q) == 1), None)
        if pivot is None:
            if self.generators:
                from .radix_layers import _modular_solution

                def equations():
                    for i, value in enumerate(vector):
                        yield [row[i] for row in self.generators], value

                n = len(self.generators)
                storage.fits(n*n*storage.pointer)
                if _modular_solution(equations, n, q, storage.check, storage=storage) is not None:
                    return False
        else:
            scale = pow(vector[pivot], -1, q)
            vector = tuple(a*scale % q for a in vector)
            self.pivots[pivot] = vector
        storage.retain(storage.tuple_bytes(len(vector)))
        self.generators.append(vector)
        return True


@dataclass(frozen=True)
class DigitDecoder:
    origin: tuple
    matrices: tuple
    rows: int
    modulus: int
    witnesses: tuple = ()

    def decode(self, value):
        if value < 0:
            raise ValueError("NEGATIVE_RADIX_INDEX")
        digits = []
        while value:
            value, digit = divmod(value, len(self.matrices))
            digits.append(digit)
        state = self.origin
        for d in reversed(digits):
            state = GraphDefinition._multiply(self.matrices[d], state, self.rows,
                                              len(state) // self.rows, self.modulus)
        return tuple(state)


def prove_period(graph, plan, check):
    """Prove f(z+P)=f(z) for all z without enumerating the P-index orbit.

    For z=b*s+d and c+d=b*c'+d', the pair (f(z), f(z+c)) comes from
    (f(s), f(s+c')) by the two digit maps. After k digits the only possible
    carries are floor(P/b**k) and ceil(P/b**k). Close their joint spans
    starting with z=0. Homogeneous coordinates certify affine predicates
    including the projection, repeated labels, identities and resets.
    """
    from .radix_layers import _project

    q, period, labels = plan.modulus, plan.domain, plan.labels
    b = len(labels)
    action, origin = graph._data["action"], plan.differences[0]
    storage = ProofStorage(check)
    storage.retain(b * storage.tuple_bytes(action["rows"]**2))
    matrices = tuple(tuple(action["generators"][g]["matrix"]) for g in labels)
    decoder = DigitDecoder(origin, matrices, action["rows"], q)
    base = _project(plan.projection, origin, q)
    step = _project(plan.projection, plan.differences[1], q)
    reverse = defaultdict(list)
    carries = {period: Span(q, storage)}
    queue = deque([period])
    while queue:
        c = queue.popleft()
        for digit in range(b):
            storage.retain(storage.tuple_bytes(3))
            parent, shifted = divmod(c + digit, b)
            reverse[parent].append((c, digit, shifted))
            if parent not in carries:
                carries[parent] = Span(q, storage)
                queue.append(parent)

    def insert(carry, left, right):
        if carry == period and left != right:
            return False
        if carries[carry].insert((*left, *right, 1)):
            storage.fits(storage.tuple_bytes(3) + 2*storage.tuple_bytes(len(left)))
            queue.append((carry, left, right))
        return True

    for c in carries:
        if not insert(c, origin, decoder.decode(c)):
            return None
    witnesses = []
    resets = []
    for g, d in plan.resets:
        storage.retain(storage.tuple_bytes(2) + storage.tuple_bytes(len(origin)))
        resets.append((g, decoder.decode(d)))
    while queue:
        c, left, right = queue.popleft()
        row = list(left)
        if c == 0:
            storage.retain(storage.tuple_bytes(len(left)))
            witnesses.append(left)
            value = (_project(plan.projection, left, q) - base) % q
            for digit, aliases in enumerate(plan.digit_labels):
                check()
                image = graph.successor(row, labels[digit])
                if (_project(plan.projection, image, q) - base - b*value - digit*step) % q:
                    return None
                for g in aliases:
                    check()
                    if g != labels[digit] and graph.successor(row, g) != image:
                        return None
            for g in plan.idle:
                check()
                if graph.successor(row, g) != row:
                    return None
            for g, state in resets:
                check()
                if tuple(graph.successor(row, g)) != state:
                    return None
        for target, digit, shifted in reverse[c]:
            check()
            x = tuple(graph.successor(row, labels[digit]))
            y = tuple(graph.successor(list(right), labels[shifted]))
            if not insert(target, x, y):
                return None
    return DigitDecoder(origin, matrices, action["rows"], q, tuple(witnesses))
