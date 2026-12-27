"""Certified two-level GF(2) coordinates of an existing affine hull.

Vectors are little-endian bit sets in the same order as AffineCoordinates.
The origin has rank zero.  No enumeration or reachability estimate is used.
"""

from dataclasses import dataclass
from time import monotonic, perf_counter

from .affine_coordinates import AffineBudgetExceeded, _Budget


def _indices(bits):
    while bits:
        low = bits & -bits
        yield low.bit_length() - 1
        bits ^= low


def _combine(columns, bits):
    result = 0
    for i in _indices(bits):
        result ^= columns[i]
    return result


def _apply(rows, bits):
    return sum(((row & bits).bit_count() & 1) << i for i, row in enumerate(rows))


def _check(bits, width):
    if type(bits) is not int or not 0 <= bits < 1 << width:
        raise ValueError("CENTRAL_COORDINATE_RANGE")


@dataclass(frozen=True)
class CentralExtension:
    """x = Q support + Z phase,  g(x) = (support ^ a, phase ^ b ^ L support).

    All generator-indexed tuples retain loops, duplicates and input order.
    axes are the generator indices whose *actual translations* form Q.
    conflicts is available only for independent involutive axes modulo a
    one-dimensional center after discarding exact duplicates and identities.
    """

    labels: tuple
    linear_rows: tuple[tuple[int, ...], ...]
    biases: tuple[int, ...]
    center_basis: tuple[int, ...]
    quotient_basis: tuple[int, ...]
    axes: tuple[int, ...]
    projections: tuple[int, ...]
    shifts: tuple[int, ...]
    rows: tuple[tuple[int, ...], ...]
    conflicts: tuple[int, ...] | None
    _inverse_columns: tuple[int, ...]

    @property
    def dimension(self):
        return len(self._inverse_columns)

    @property
    def center_dimension(self):
        return len(self.center_basis)

    @property
    def quotient_dimension(self):
        return len(self.quotient_basis)

    def split(self, rank):
        _check(rank, self.dimension)
        code = _combine(self._inverse_columns, rank)
        return code >> self.center_dimension, code & ((1 << self.center_dimension) - 1)

    def join(self, support, phase):
        _check(support, self.quotient_dimension)
        _check(phase, self.center_dimension)
        return _combine(self.quotient_basis, support) ^ _combine(self.center_basis, phase)

    def step(self, support, phase, generator):
        _check(support, self.quotient_dimension)
        _check(phase, self.center_dimension)
        if type(generator) is not int or not 0 <= generator < len(self.labels):
            raise ValueError("UNKNOWN_GENERATOR")
        return (support ^ self.projections[generator],
                phase ^ self.shifts[generator] ^ _apply(self.rows[generator], support))

    def rank_for(self, support, alternate):
        """Rank after ascending axes, optionally toggling the central bit.

        An alternate rank need not be reachable if every axis commutes.
        """
        if self.conflicts is None:
            raise ValueError("CENTRAL_INDEPENDENT_INVOLUTIONS_REQUIRED")
        _check(support, self.quotient_dimension)
        _check(alternate, 1)
        phase = alternate
        for i in _indices(support):
            g = self.axes[i]
            earlier = support & ((1 << i) - 1)
            phase ^= self.shifts[g] ^ ((self.rows[g][0] & earlier).bit_count() & 1)
        return self.join(support, phase)


def _compile(coords, budget):
    width = len(coords.basis)
    if not width or coords.domain != 1 << width:
        return None
    # Each pivot stores a residual plus its expression in the original
    # independent columns. Earlier pivot rows never change.
    pivots = {}

    def reduce_column(vector):
        code = 0
        while vector:
            pair = pivots.get(vector.bit_length() - 1)
            if pair is None:
                break
            vector ^= pair[0]
            code ^= pair[1]
        return vector, code

    def insert(column):
        vector, code = reduce_column(column)
        if not vector:
            return False
        pivots[vector.bit_length() - 1] = (vector, code ^ (1 << len(pivots)))
        return True

    linear, biases, center = [], [], []
    identity = tuple(1 << i for i in range(width))
    for matrix, bias in zip(coords.move_linear, coords.move_deltas, strict=True):
        budget.charge(width * (width + 1))
        packed = tuple(sum(bit << j for j, bit in enumerate(row)) for row in matrix)
        linear.append(packed)
        biases.append(sum(bit << j for j, bit in enumerate(bias)))
        columns = [0] * width
        for i, row in enumerate(packed):
            for j in _indices(row ^ identity[i]):
                columns[j] |= 1 << i
        for column in columns:
            if column and insert(column):
                center.append(column)
    z = len(center)
    if not z or z == width:
        return None

    # The input hull is minimal. All bias images together must span its
    # quotient because every M acts as identity modulo sum im(M-I).
    axes = tuple(g for g, bias in enumerate(biases) if insert(bias))
    quotient = tuple(biases[g] for g in axes)
    if len(pivots) != width:
        return None
    budget.charge(width * width)
    inverse = tuple(reduce_column(e)[1] for e in identity)
    projections, shifts, rows = [], [], []
    distinct = set()
    for matrix, bias in zip(linear, biases):
        budget.charge(width * width)
        if any(_apply(matrix, c) != c for c in center):
            return None
        code = _combine(inverse, bias)
        projections.append(code >> z)
        shifts.append(code & ((1 << z) - 1))
        action = [0] * z
        for j, column in enumerate(quotient):
            image = _combine(inverse, _apply(matrix, column) ^ column)
            if image >> z:
                return None
            for i in _indices(image):
                action[i] |= 1 << j
        rows.append(tuple(action))
        if bias or matrix != identity:
            distinct.add((matrix, bias))

    conflicts = None
    if z == 1 and len(distinct) == len(axes):
        forms = tuple(rows[g][0] for g in axes)
        if all(not (row >> i & 1) for i, row in enumerate(forms)):
            conflicts = tuple(row ^ sum(((other >> i) & 1) << j for j, other in enumerate(forms))
                              for i, row in enumerate(forms))
    budget.charge()
    return CentralExtension(tuple(coords.labels), tuple(linear), tuple(biases), tuple(center), quotient,
                            axes, tuple(projections), tuple(shifts), tuple(rows), conflicts, inverse)


def compile_central_extension(coords, *, deadline=None):
    """Return a closed decomposition within the central traversal's perf_counter deadline."""
    if coords is None or coords.prime != 2:
        return None
    end = None if deadline is None else monotonic() + (deadline - perf_counter())
    try:
        # Both passes run over the supplied affine matrices. Each pivot
        # increases rank. No additional operation quota defines the group.
        return _compile(coords, _Budget(None, end, None))
    except AffineBudgetExceeded:
        return None
