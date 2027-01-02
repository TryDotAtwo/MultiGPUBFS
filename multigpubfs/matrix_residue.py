"""Exact coordinate boxes for left matrix actions over Z/qZ with composite q."""

from collections import deque
from dataclasses import dataclass
from math import gcd, isqrt

from .affine_coordinates import _Budget, _vector
from .graph_definition import GraphDefinition, I64_MAX


def radix_ball_floor(graph, depth):
    """Prove a lower bound on distinct states at distance at most depth.

    For a row e, write eG = b*e + r_G. If r_G H = r_G for every
    generator H in the chosen subset, then r_G X is constant on its orbit. A column with
    offsets a + h*{0,...,b-1} therefore projects length-d words to
    C_d + h*{0,...,b**d-1} mod q, for a common C_d. This certifies
    coverage even for a nonunit h. It does not certify injectivity of
    the projection, or the number of vertices at exactly depth d.
    """
    if not isinstance(graph, GraphDefinition) or graph.action_kind != "matrix" or depth < 1:
        return 0
    action = graph._data["action"]
    moves = action["generators"]
    n, cols, b = action["rows"], action["cols"], len(moves)
    if b < 2 or b*b*n*n*(n + cols) > 250_000 or n*cols*b**4 > 500_000:
        return 0
    q = moves[0]["modulo"]
    if q < 2 or any(g["modulo"] != q for g in moves):
        return 0
    start = graph.start
    if any(not 0 <= x < q for x in start):
        return 0
    matrices = [g["matrix"] for g in moves]
    # The actual action wraps signed i64 before applying the modulus.
    if any(sum(map(abs, m[i:i+n])) * (q-1) > I64_MAX
           for m in matrices for i in range(0, n*n, n)):
        return 0
    # A subset of labels already gives a lower bound for the full graph.
    # Keep the all-label proof first, including projections whose multiplier
    # is not the visible diagonal entry. Then try disjoint diagonal groups.
    # Within a group allow duplicate offsets and extra digits. No BFS edge
    # is dropped by the executor.
    maximum = min(q, b ** min(depth, q.bit_length()))
    best = 0
    # Also try least-significant digit first. For eG=e+r_G and
    # r_G H=base*r_G on the chosen alphabet, step t adds
    # base**t * r_G X0. The same progression proof applies in either order.
    # Diagonal entries only propose bases. Certify every residual below.
    scales = {}
    for m in matrices:
        for base in {m[j*n+j] % q for j in range(n)}:
            if 2 <= base <= b:
                scales.setdefault(base, []).append(m)
    # Keep the additional probe within one all-label pass.
    remaining = b*b
    reverse = []
    for base, group in sorted(scales.items(), reverse=True):
        if base <= len(group) and len(group)**2 <= remaining:
            reverse.append((base, group))
            remaining -= len(group)**2
    for i in range(n):
        groups = {}
        for m in matrices:
            base = m[i*n+i] % q
            if 2 <= base <= b:
                groups.setdefault(base, []).append(m)
        candidates = [(b, matrices)]
        candidates.extend((base, group) for base, group in groups.items()
                          if len(group) >= base and (base != b or len(group) != b))
        candidates = [(base, group, base, 1) for base, group in candidates]
        candidates.extend((base, group, 1, base) for base, group in reverse
                          if all(m[i*n+i] % q == 1 for m in group))
        for base, group, multiplier, scale in candidates:
            words = min(q, base ** min(depth, q.bit_length()))
            if words <= best:
                continue
            residuals = [tuple((m[i*n+j] - multiplier*(j == i)) % q for j in range(n)) for m in group]
            if any(sum(r[k]*m[k*n+j] for k in range(n)) % q != (scale*r[j]) % q
                   for r in residuals for m in group for j in range(n)):
                continue
            for col in range(cols):
                offsets = {sum(r[k]*start[k*cols+col] for k in range(n)) % q for r in residuals}
                if len(offsets) < base:
                    continue
                for a in offsets:
                    for second in offsets:
                        h = (second-a) % q
                        period = q // gcd(h, q)
                        if period >= base and period > best and all(
                                (a+h*j) % q in offsets for j in range(2, base)):
                            best = min(words, period)
                            if best == maximum:
                                return best
                            if best == words:
                                break
                    if best == words:
                        break
                if best == words:
                    break
    return best


@dataclass(frozen=True)
class MatrixResidueCoordinates:
    """Free entries of X - X0, in row-major order and least significant first.

    Every digit tuple decodes into the closed box. Reachability inside that
    box still requires a traversal. No coefficient is presumed invertible.
    """

    modulus: int
    origin: tuple
    labels: tuple
    pivot_columns: tuple
    basis: tuple
    move_linear: tuple
    move_deltas: tuple
    domain: int
    adapter_kind = "matrix-residue"
    domain_kind = "closed-modular-box"
    full_orbit = False

    def certificate(self):
        return {
            "adapter": self.adapter_kind,
            "domain_kind": self.domain_kind,
            "modulus": self.modulus,
            "origin": list(self.origin),
            "pivot_columns": list(self.pivot_columns),
            "basis": [list(row) for row in self.basis],
            "move_linear": [[list(row) for row in matrix] for matrix in self.move_linear],
            "move_deltas": [list(delta) for delta in self.move_deltas],
            "domain": self.domain,
            "full_reachable_orbit_certified": self.full_orbit,
        }

    @property
    def rank_bits(self):
        return (self.domain - 1).bit_length()

    def encode_digits(self, state):
        x = _vector(state, len(self.origin), self.modulus)
        digits = tuple((x[i] - self.origin[i]) % self.modulus for i in self.pivot_columns)
        if self.decode_digits(digits) != x:
            raise ValueError("STATE_OUTSIDE_MATRIX_RESIDUE_BOX")
        return digits

    def decode_digits(self, digits):
        digits = _vector(digits, len(self.pivot_columns), self.modulus)
        x = list(self.origin)
        for i, z in zip(self.pivot_columns, digits):
            x[i] = (x[i] + z) % self.modulus
        return tuple(x)

    def rank(self, digits):
        digits = _vector(digits, len(self.pivot_columns), self.modulus)
        value = 0
        for digit in reversed(digits):
            value = value * self.modulus + digit
        return value

    def digits(self, rank):
        if type(rank) is not int or not 0 <= rank < self.domain:
            raise ValueError("RANK_OUTSIDE_MATRIX_RESIDUE_BOX")
        digits = []
        for _ in self.pivot_columns:
            rank, digit = divmod(rank, self.modulus)
            digits.append(digit)
        return tuple(digits)

    def encode(self, state):
        return self.rank(self.encode_digits(state))

    def decode(self, rank):
        return self.decode_digits(self.digits(rank))

    def step_digits(self, digits, generator):
        if type(generator) is not int or not 0 <= generator < len(self.labels):
            raise ValueError("UNKNOWN_GENERATOR")
        digits = _vector(digits, len(self.pivot_columns), self.modulus)
        return tuple((bias + sum(a * z for a, z in zip(row, digits))) % self.modulus
                     for row, bias in zip(self.move_linear[generator], self.move_deltas[generator]))

    def step(self, rank, generator):
        return self.rank(self.step_digits(self.digits(rank), generator))


class MatrixResidueSpan(MatrixResidueCoordinates):
    """A free invariant submodule with projection onto the ordered pivots."""

    adapter_kind = "matrix-residue-span"
    domain_kind = "closed-free-submodule"

    def decode_digits(self, digits):
        z = _vector(digits, len(self.pivot_columns), self.modulus)
        return tuple((base + sum(d * row[j] for d, row in zip(z, self.basis))) % self.modulus
                     for j, base in enumerate(self.origin))


def _free_span(q, origin, names, moves, biases, n, m, variable_count, budget):
    """Close seed displacements under left multiplication, dividing only by units.

    A nonzero residual without a unit cannot be projected by this method.
    It is never discarded as dependent. The independent box stays available.
    """
    width = len(origin)
    basis, pivots = [], []

    def subtract(v, row, a):
        return tuple((x - a * y) % q for x, y in zip(v, row))

    def insert(v):
        budget.charge(width * (len(basis) + 1))
        for i, row in zip(pivots, basis):
            if v[i]:
                v = subtract(v, row, v[i])
        if not any(v):
            return True
        pivot = next((i for i, x in enumerate(v) if gcd(x, q) == 1), None)
        r = len(basis) + 1
        if (pivot is None or r >= variable_count or q**r >= 1 << 64
                or 4 + len(moves) * r * (r + 1) > 8192):
            return False
        inv = pow(v[pivot], -1, q)
        basis.append(tuple(x * inv % q for x in v))
        pivots.append(pivot)
        return True

    def image(g, v):
        budget.charge(width * n)
        a = g["matrix"]
        return tuple(sum(a[i*n+k] * v[k*m+j] for k in range(n)) % q
                     for i in range(n) for j in range(m))

    if variable_count < 2 or not all(insert(v) for v in biases):
        return None
    # Each queued vector is immutable until closure. Left multiplication is
    # linear, so checking this generating set suffices for every next step.
    head = 0
    while head < len(basis):
        row = basis[head]
        head += 1
        for g in moves:
            if not insert(image(g, row)):
                return None

    r = len(basis)
    if not r:
        return None
    budget.charge(width * r * r)
    for j in reversed(range(r)):
        for i in range(j):
            basis[i] = subtract(basis[i], basis[j], basis[i][pivots[j]])
    # The device decoder reads physical pivots in increasing order. Only
    # permute the reduced pairs together, before projecting any generator.
    pivots, basis = zip(*sorted(zip(pivots, basis)))
    if any(row[col] != int(i == j) for i, row in enumerate(basis) for j, col in enumerate(pivots)):
        raise ValueError("MATRIX_RESIDUE_PIVOT_INVERSE")

    def project(v):
        budget.charge(width * r)
        digits = tuple(v[i] for i in pivots)
        # Check both lifted seed deltas and lifted columns of each reduced
        # operator in the original coordinates, including every omitted row.
        if any(sum(d * row[j] for d, row in zip(digits, basis)) % q != x for j, x in enumerate(v)):
            raise ValueError("MATRIX_RESIDUE_SUBMODULE_NOT_CLOSED")
        return digits

    offsets = tuple(project(v) for v in biases)
    maps = tuple(tuple(zip(*(project(image(g, row)) for row in basis))) for g in moves)
    budget.charge()
    return MatrixResidueSpan(q, origin, tuple(names), tuple(pivots), tuple(basis), maps, offsets, q**r)


def compile_matrix_residue(graph, *, deadline=None, check=None, span=False, packed=False,
                           packed_extended=False, maximum_work=None):
    """Return a checked native-sized coordinate plan or None for unsupported inputs.

    Work or deadline exhaustion raises AffineBudgetExceeded before publishing
    any partial closure. The original label order includes duplicates and
    generators fixing the start.
    """
    budget = _Budget(maximum_work, deadline, check)
    budget.charge()
    extended=bool(packed and packed_extended and not span)
    if not isinstance(graph, GraphDefinition) or not 1 <= graph.state_elements <= (256 if extended else 64):
        return None
    # Read the validated action in place. GraphDefinition.action deep-copies
    # every generator before even the first budget check. No reference to the
    # input matrices escapes compilation.
    action = graph._data["action"]
    if action["kind"] != "matrix":
        return None
    moves = action["generators"]
    q = moves[0]["modulo"]
    origin = tuple(graph.start)
    if not 2 <= q < 1 << 31 or any(not 0 <= v < q for v in origin):
        return None
    if not extended:
        for divisor in range(2, isqrt(q) + 1):
            budget.charge()
            if q % divisor == 0:
                break
        else:
            return None

    n, m = action["rows"], action["cols"]
    width = n * m
    # G acts identically on each column. Store row dependencies once, but
    # propagate free entries separately in each physical column of X.
    dependents = [set() for _ in range(n)]
    variable = set()
    displacements = []
    for move in moves:
        if move["modulo"] != q:
            return None
        budget.charge(n * n + n * width + width)
        matrix = move["matrix"]
        delta = []
        for i in range(n):
            row = matrix[i*n:(i+1)*n]
            # Prove the actual wrap_i64 dot product cannot overflow on any
            # canonical input before doing reduction in Z/qZ.
            if not (extended and q&(q-1)==0) and sum(map(abs, row)) * (q - 1) > I64_MAX:
                return None
            for k, a in enumerate(row):
                if a % q:
                    dependents[k].add(i)
            for j in range(m):
                pos = i*m + j
                value = sum(a * origin[k*m+j] for k, a in enumerate(row))
                delta.append((value - origin[pos]) % q)
                if delta[-1]:
                    variable.add(pos)
        displacements.append(delta)

    # Outside this fixed point, both G X0 - X0 and every column of G
    # fed by a free entry vanish. Thus all omitted entries stay constant.
    pending = deque(variable)
    while pending:
        k, j = divmod(pending.popleft(), m)
        budget.charge(1 + len(dependents[k]))
        for i in dependents[k]:
            pos = i*m + j
            if pos not in variable:
                variable.add(pos)
                pending.append(pos)
    pivots = tuple(sorted(variable))
    r = len(pivots)
    if span:
        return _free_span(q, origin, graph.generator_names, moves, displacements, n, m, r, budget)
    domain = q**r
    # Native AffineRank stores the size itself in u64. Its tagged transition
    # program has four header words and one bias and square map per label.
    if (not packed and (r >= 64 or domain >= 1 << 64)) or (not extended and
            4 + len(moves) * r * (r + 1) > 8192):
        return None
    if extended:
        from .affine_coordinates import _check_map_storage
        _check_map_storage(r,len(moves),budget)
    budget.charge(width * r + len(moves) * (1 + r + r*r))
    basis = tuple(tuple(int(j == pos) for j in range(width)) for pos in pivots)
    linear, biases = [], []
    for move, delta in zip(moves, displacements):
        budget.charge()
        matrix = move["matrix"]
        linear.append(tuple(tuple(matrix[(i//m)*n + k//m] % q if i % m == k % m else 0
                                  for k in pivots) for i in pivots))
        biases.append(tuple(delta[i] for i in pivots))
    plan = MatrixResidueCoordinates(q, origin, tuple(graph.generator_names), pivots, basis,
                                    tuple(linear), tuple(biases), domain)
    budget.charge()
    return plan

@dataclass(frozen=True)
class QuadraticProjection(MatrixResidueCoordinates):
    """One residue digit with an exact polynomial decoder over Z/qZ."""

    curvature: tuple
    adapter_kind = "matrix-quadratic"
    domain_kind = "closed-quadratic-curve"

    def certificate(self):
        return dict(super().certificate(), curvature=list(self.curvature))

    def decode_digits(self, digits):
        z, = _vector(digits, 1, self.modulus)
        return tuple((o + a*z + b*z*(z-1)) % self.modulus
                     for o, a, b in zip(self.origin, self.basis[0], self.curvature))


def compile_quadratic_projection(graph, *, deadline=None, check=None, unit_steps=True, maximum_work=None):
    """Probe for a digit, then certify closure for every residue and original label."""
    budget = _Budget(maximum_work, deadline, check)
    budget.charge()
    if (not isinstance(graph, GraphDefinition) or graph.action_kind != "matrix"
            or not 2 <= graph.state_elements <= 64 or 4 + 2*graph.generator_count > 8192):
        return None
    action = graph._data["action"]
    moves, n = action["generators"], action["rows"]
    q, origin = moves[0]["modulo"], tuple(graph.start)
    if not 3 <= q < 1 << 31 or any(not 0 <= x < q for x in origin):
        return None
    width = len(origin)
    for move in moves:
        budget.charge(n*n)
        matrix = move["matrix"]
        if move["modulo"] != q or any(
                sum(map(abs, matrix[i:i+n]))*(q-1) > I64_MAX for i in range(0, n*n, n)):
            return None

    def images(state):
        for g in range(len(moves)):
            budget.charge(width*(n+2))
            yield tuple(graph.successor(list(state), g))

    # Only search for witnesses. Missing samples never rule out reachability.
    samples = {origin: None}
    pending = deque([origin])
    while pending and len(samples) < 32:
        for child in images(pending.popleft()):
            if child not in samples:
                samples[child] = None
                pending.append(child)
                if len(samples) == 32:
                    break
    seed_images = tuple(images(origin))
    # Preserve the original pivot choice on every previously admitted graph.
    for trial in range(width * (2 if unit_steps else 1)):
        pivot = trial % width
        budget.charge(len(samples)*width)
        by_digit = {(x[pivot]-origin[pivot]) % q: x for x in samples}
        if len(by_digit) != len(samples):
            continue
        step = 1
        if trial >= width:
            budget.charge(64 * len(samples))
            step = next((h for h in sorted(by_digit) if h > 1 and (2*h) % q in by_digit
                         and gcd(h, q) == 1), None)
        if step not in by_digit or (2*step) % q not in by_digit:
            continue
        inv = pow(step, -1, q)
        first, second = by_digit[step], by_digit[(2*step) % q]
        slope = tuple((x-o) % q for x, o in zip(first, origin))
        diff = tuple((y-o-2*a) % q for y, o, a in zip(second, origin, slope))
        # Solve 2b = diff mod q. For even q either lift gives the same
        # function because z(z-1) is even. Never invert a nonunit.
        if q % 2 == 0 and any(d % 2 for d in diff):
            continue
        curve = tuple((d + (d % 2)*q)//2 for d in diff)
        # Samples determine a*t+b*t*(t-1) in t=z/step. Convert back
        # to the raw pivot digit z so the existing rank and GPU ABI apply.
        slope = tuple((a + b*(inv-1))*inv % q for a, b in zip(slope, curve))
        curve = tuple(b*inv*inv % q for b in curve)
        offsets, maps = [], []
        for x, y, t in zip(seed_images, images(first), images(second)):
            bias = (x[pivot]-origin[pivot]) % q
            factor = (y[pivot]-x[pivot])*inv % q
            # G decode(z) and decode(factor*z + bias) are polynomials
            # of degree <= 2. Matching 0,1,2 makes all finite differences
            # vanish, including over rings with zero divisors.
            budget.charge(3*width)
            if any((o+a*z+b*z*(z-1)-v) % q
                   for j, values in enumerate((x, y, t))
                   for z in (bias+factor*step*j,)
                   for o, a, b, v in zip(origin, slope, curve, values)):
                break
            maps.append(((factor,),))
            offsets.append((bias,))
        else:
            return QuadraticProjection(q, origin, tuple(graph.generator_names), (pivot,),
                                       (slope,), tuple(maps), tuple(offsets), q, curve)
    return None
