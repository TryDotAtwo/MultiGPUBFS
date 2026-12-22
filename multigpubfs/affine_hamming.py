"""Distance certificates for graphs containing every single-axis move."""
from dataclasses import dataclass
from itertools import combinations, product
from math import comb
from struct import Struct

from .affine_coordinates import AffineBudgetExceeded, AffineCoordinates, _Budget, _identity
from .matrix_coordinates import _inverse, _product, _rref, _transpose


@dataclass(frozen=True)
class _HammingLayers:
    """Counts and original rows only. Conditional edges still matter to paths."""

    coordinates: AffineCoordinates
    axes: tuple
    backend = "analytic_affine_hamming"

    @property
    def domain(self):
        return self.coordinates.domain

    def layer_sizes(self):
        n, p = len(self.axes), self.coordinates.prime
        return tuple(comb(n, d) * (p - 1) ** d for d in range(n + 1))

    def packed_archive_reader(self):
        # The matrix adapter already proved that every original scalar is
        # a bit. XOR of the int64 encodings is exactly addition in GF(2).
        c = self.coordinates
        if c.prime != 2 or c.adapter_kind != "matrix-left-gx":
            return None
        fmt = Struct(f"<{len(c.origin)}q")
        start = int.from_bytes(fmt.pack(*c.origin), "little")
        columns = tuple(int.from_bytes(fmt.pack(*v), "little") for v in self.axes)

        def rows(depth):
            for active in combinations(columns, depth):
                value = start
                for vector in active:
                    value ^= vector
                yield value.to_bytes(fmt.size, "little")

        return rows

    def iter_layer_states(self, depth):
        if not 0 <= depth <= len(self.axes):
            return
        c = self.coordinates
        for active in combinations(self.axes, depth):
            for digits in product(range(1, c.prime), repeat=depth):
                ambient = list(c.origin)
                for digit, column in zip(digits, active):
                    for i, value in enumerate(column):
                        ambient[i] = (ambient[i] + digit * value) % c.prime
                yield tuple(c._decode_state(tuple(ambient)))


def _direction(vector, p):
    for a in vector:
        if a:
            if a == 1:
                return vector, 1
            inverse = pow(a, -1, p)
            return tuple(x * inverse % p for x in vector), a
    return None, 0


def certify_hamming(codec, check, max_work):
    """Certify the distance from the seed even when moves depend on other digits.

    Seed images supply every nonzero displacement on each of n independent
    lines. Every step must increase support in this basis
    by at most one. It may permute, merge, or erase many nonzero digits.
    Matching predecessors certify attainability by induction on support.
    No claim about which words are optimal.
    """
    n, p = len(codec.basis), codec.prime
    if n < 2 or codec.full_orbit or n * (p - 1) > len(codec.M):
        return None
    budget = _Budget(max_work, None, check)
    try:
        return _certify(codec, n, p, budget)
    except AffineBudgetExceeded:
        return None


def _unit_growth(matrix, bias, budget):
    """Exact test for wt(Ax+b) <= wt(x)+1 for all x over the field.

    If b is nonzero it occupies the one free output slot. Each column
    can supply at most one other slot. Otherwise columns have size <=2
    and all pairs must intersect. The first pair contributes two slots,
    subsequent columns at most one each. Violations have witnesses of
    weight 0, 1 or 2 (two disjoint pairs cannot cancel).
    """
    budget.charge(2 * len(bias) ** 2 + len(bias))
    fixed = {i for i, value in enumerate(bias) if value}
    if len(fixed) > 1:
        return False
    pairs = []
    for column in zip(*matrix):
        support = {i for i, value in enumerate(column) if value} | fixed
        if len(support) > 2:
            return False
        if not fixed and len(support) == 2:
            if any(support.isdisjoint(other) for other in pairs):
                return False
            pairs.append(support)
    return True


def _certify(codec, n, p, budget):
    unit = _identity(n)
    lines = {}
    for matrix, offset in zip(codec.M, codec.c):
        budget.charge(n * (n + 1))
        if any(offset):
            axis, scalar = _direction(offset, p)
            lines.setdefault(axis, set()).add(scalar)
            if len(lines) > n:
                return None
    if len(lines) != n or any(len(values) != p - 1 for values in lines.values()):
        return None
    basis = unit if all(axis in lines for axis in unit) else _transpose(tuple(lines))
    if len(_rref(basis, n, p, budget)[1]) != n:
        return None
    inverse = None
    missing = {offset for matrix, offset in zip(codec.M, codec.c) if any(offset) and matrix != unit}
    missing.difference_update(offset for matrix, offset in zip(codec.M, codec.c) if matrix == unit)
    indices = {axis: i for i, axis in enumerate(_transpose(basis))}
    for matrix, offset in zip(codec.M, codec.c):
        budget.charge(n * (n + 1))
        if matrix == unit:
            continue
        # Keep the cheap single-line certificate on sparse conditional
        # moves. Only conjugate when that proof fails.
        direction, _ = _direction(offset, p)
        for j, column in enumerate(zip(*matrix)):
            delta = tuple((x - int(j == i)) % p for i, x in enumerate(column))
            axis, _ = _direction(delta, p)
            if axis is not None:
                if axis not in lines or direction is not None and axis != direction:
                    break
                direction = axis
        else:
            if offset not in missing:
                continue
        if basis == unit:
            action, bias = matrix, offset
        else:
            if inverse is None:
                inverse = _inverse(basis, p, budget)
            action = _product(inverse, _product(matrix, basis, p, budget), p, budget)
            bias = _product(inverse, _transpose((offset,)), p, budget)
            bias = tuple(row[0] for row in bias)
        if not _unit_growth(action, bias, budget):
            return None
        if offset in missing:
            # For a target y with y[i] = bias[i], produce y-bias by
            # selecting one distinct input column per remaining active
            # digit. Each column is a nonzero multiple of just that axis.
            # The predecessor has exactly wt(y)-1 nonzeros, even when
            # this generator is singular or the graph is directed.
            budget.charge(n * n)
            covered = {indices[_direction(offset, p)[0]]}
            for column in zip(*action):
                support = [j for j, value in enumerate(column) if value]
                if len(support) == 1:
                    covered.add(support[0])
            if len(covered) == n:
                missing.remove(offset)
    if missing:
        return None
    axes = _transpose(_product(codec.B, basis, p, budget))
    return _HammingLayers(codec, axes)
