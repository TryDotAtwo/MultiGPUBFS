"""Central extensions of certified affine actions over odd prime fields."""

from dataclasses import dataclass
from time import monotonic, perf_counter

from .affine_coordinates import AffineBudgetExceeded, AffineCoordinates, _Budget, _check_map_storage, _prime


def _digits(rank, width, p):
    if type(rank) is not int or not 0 <= rank < p ** width:
        raise ValueError("CENTRAL_COORDINATE_RANGE")
    digits = []
    for _ in range(width):
        rank, digit = divmod(rank, p)
        digits.append(digit)
    return tuple(digits)


def _pack(digits, p):
    return sum((digit % p) * p**i for i, digit in enumerate(digits))


def _apply(rows, vector, p):
    return tuple(sum(a*b for a, b in zip(row, vector, strict=True)) % p for row in rows)


class _Span:
    """Incremental elimination with coefficients in the original column basis."""

    def __init__(self, width, prime, budget):
        self.width, self.p, self.budget = width, prime, budget
        self.columns = []
        self.pivots = {}

    def reduce(self, column):
        self.budget.charge(self.width)
        v, code = list(column), [0] * self.width
        for pivot, (row, coefficients) in self.pivots.items():
            scale = v[pivot]
            if scale:
                self.budget.charge(2 * self.width)
                for j in range(self.width):
                    v[j] = (v[j] - scale * row[j]) % self.p
                    code[j] = (code[j] + scale * coefficients[j]) % self.p
        return v, code

    def insert(self, column):
        v, code = self.reduce(column)
        pivot = next((i for i, digit in enumerate(v) if digit), None)
        if pivot is None:
            return False
        scale = pow(v[pivot], -1, self.p)
        code[len(self.columns)] = -1
        self.pivots[pivot] = (tuple(scale*x % self.p for x in v),
                              tuple(-scale*x % self.p for x in code))
        self.columns.append(tuple(column))
        return True


@dataclass(frozen=True)
class PrimeCentralExtension:
    """Action on (q,z) is (q + a_g, z + b_g + L_g q) modulo p.

    Rank digits are little-endian. Generator indices follow the original
    action, including loops, dependent projections and duplicate labels.
    """

    prime: int
    labels: tuple
    center_basis: tuple
    quotient_basis: tuple
    axes: tuple
    projections: tuple
    shifts: tuple
    rows: tuple
    commutator_rank: int
    _inverse: tuple
    _updates: tuple

    @property
    def dimension(self):
        return len(self._inverse)

    @property
    def center_dimension(self):
        return len(self.center_basis)

    @property
    def quotient_dimension(self):
        return len(self.quotient_basis)

    @property
    def center_generated(self):
        return self.commutator_rank == self.center_dimension

    @property
    def full_orbit(self):
        # Sufficient only. Dependencies can yield additional central translations.
        return self.center_generated

    def split(self, rank):
        code = _apply(self._inverse, _digits(rank, self.dimension, self.prime), self.prime)
        z = self.center_dimension
        return _pack(code[z:], self.prime), _pack(code[:z], self.prime)

    def join(self, quotient, phase):
        p = self.prime
        code = _digits(phase, self.center_dimension, p) + _digits(quotient, self.quotient_dimension, p)
        return _pack(_apply(zip(*(self.center_basis + self.quotient_basis)), code, p), p)

    def _validate_generator(self, generator):
        if type(generator) is not int or not 0 <= generator < len(self.labels):
            raise ValueError("UNKNOWN_GENERATOR")

    def step(self, quotient, phase, generator):
        self._validate_generator(generator)
        p = self.prime
        q = _digits(quotient, self.quotient_dimension, p)
        z = _digits(phase, self.center_dimension, p)
        image = _apply(self.rows[generator], q, p)
        return (_pack((x+a for x, a in zip(q, self.projections[generator])), p),
                _pack((y+b+t for y, b, t in zip(z, self.shifts[generator], image)), p))

    def child_rank(self, rank, generator):
        """Apply only changed digits to the original rank. Read every source from rank."""
        self._validate_generator(generator)
        p = self.prime
        if type(rank) is not int or not 0 <= rank < p ** self.dimension:
            raise ValueError("CENTRAL_COORDINATE_RANGE")
        child = rank
        for place, bias, terms in self._updates[generator]:
            old = rank // place % p
            delta = bias + sum(a * (rank // source % p) for source, a in terms)
            child += ((old + delta) % p - old) * place
        return child


def _compile(coords, budget):
    p, n = coords.prime, len(coords.basis)
    _prime(p, budget)
    span = _Span(n, p, budget)
    places = tuple(p**i for i in range(n))
    _check_map_storage(n, len(coords.labels), budget)
    differences, updates = [], []
    for matrix, bias in zip(coords.move_linear, coords.move_deltas, strict=True):
        budget.charge(n*n)
        delta = tuple(tuple((x - (i == j)) % p for j, x in enumerate(row))
                      for i, row in enumerate(matrix))
        differences.append(delta)
        updates.append(tuple((places[i], bias[i], tuple((places[j], a) for j, a in enumerate(row) if a))
                             for i, row in enumerate(delta) if bias[i] or any(row)))
        for column in zip(*delta):
            if any(column):
                span.insert(column)
    center = tuple(span.columns)
    z = len(center)
    if not 0 < z < n:
        return None
    axes = tuple(i for i, bias in enumerate(coords.move_deltas) if span.insert(bias))
    if len(span.columns) != n:
        return None
    quotient = tuple(span.columns[z:])
    unit = tuple(tuple(int(i == j) for j in range(n)) for i in range(n))
    inverse = tuple(zip(*(span.reduce(e)[1] for e in unit)))
    projections, shifts, rows = [], [], []
    for delta, bias in zip(differences, coords.move_deltas):
        budget.charge(n**3)
        if any(any(_apply(delta, c, p)) for c in center):
            return None
        _, code = span.reduce(bias)
        projections.append(tuple(code[z:]))
        shifts.append(tuple(code[:z]))
        columns = []
        for q in quotient:
            _, image = span.reduce(_apply(delta, q, p))
            if any(image[z:]):
                return None
            columns.append(image[:z])
        rows.append(tuple(zip(*columns)))

    # gh and hg differ by this constant. Each action has order dividing p
    # (p odd, D^2=0), so inverses are positive words. Independent constants
    # spanning Z and the verified quotient basis suffice for full reachability.
    commutators = _Span(z, p, budget)
    # B(g,h) = L_g a_h - L_h a_g is alternating and bilinear in (a,L).
    # Each label is a combination of quotient axes plus a vector with a=0.
    # Two such residuals pair to zero. All commutators therefore lie in
    # the span of label-axis pairs, including labels with dependent a.
    for g, left in enumerate(rows):
        for j, h in enumerate(axes):
            if g == h:
                continue
            budget.charge(z*(1+n-z))
            right = _apply(rows[h], projections[g], p)
            commutators.insert(tuple((row[j]-value) % p for row, value in zip(left, right)))
            if len(commutators.columns) == z:
                break
        if len(commutators.columns) == z:
            break
    budget.charge()
    return PrimeCentralExtension(p, coords.labels, center, quotient, axes, tuple(projections), tuple(shifts),
                                 tuple(rows), len(commutators.columns), inverse, tuple(updates))


def compile_prime_central_extension(coords, *, deadline=None):
    """Compile an odd-prime plan within the central traversal's perf_counter deadline."""
    if not isinstance(coords, AffineCoordinates) or coords.prime <= 2 or not coords.basis:
        return None
    end = None if deadline is None else monotonic() + (deadline - perf_counter())
    try:
        return _compile(coords, _Budget(None, end, None))
    except AffineBudgetExceeded:
        return None
    except ValueError as exc:
        if str(exc) != "AFFINE_PRIME_REQUIRED":
            raise
        return None
