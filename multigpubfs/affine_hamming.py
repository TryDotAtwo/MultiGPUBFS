"""Distance certificates for graphs containing every single-axis move."""
from dataclasses import dataclass
from itertools import combinations, product
from math import comb
from struct import Struct

from .affine_coordinates import AffineBudgetExceeded, AffineCoordinates, _Budget, _identity
from .matrix_coordinates import _product, _rref, _transpose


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

    Unconditional translations supply every nonzero displacement on each
    of n independent lines. Every actual displacement c + (M-I)z must be
    contained in a single such line, including when c vanishes. Hence any
    word changes at most one digit per step, and the translations attain
    the number of nonzero digits. No claim about which words are optimal.
    """
    n, p = len(codec.basis), codec.prime
    if n < 2 or codec.full_orbit or n * (p - 1) >= len(codec.M):
        return None
    budget = _Budget(max_work, None, check)
    try:
        return _certify(codec, n, p, budget)
    except AffineBudgetExceeded:
        return None


def _certify(codec, n, p, budget):
    unit = _identity(n)
    lines = {}
    for matrix, offset in zip(codec.M, codec.c):
        budget.charge(n * (n + 1))
        if matrix == unit and any(offset):
            axis, scalar = _direction(offset, p)
            lines.setdefault(axis, set()).add(scalar)
    if len(lines) != n or any(len(values) != p - 1 for values in lines.values()):
        return None
    basis = _transpose(tuple(lines))
    if len(_rref(basis, n, p, budget)[1]) != n:
        return None
    for matrix, offset in zip(codec.M, codec.c):
        budget.charge(n * (n + 1))
        if matrix == unit:
            continue
        direction, _ = _direction(offset, p)
        for j, column in enumerate(zip(*matrix)):
            delta = tuple((x - int(j == i)) % p for i, x in enumerate(column))
            axis, _ = _direction(delta, p)
            if axis is not None:
                if axis not in lines or direction is not None and axis != direction:
                    return None
                direction = axis
    axes = _transpose(_product(codec.B, basis, p, budget))
    return _HammingLayers(codec, axes)
