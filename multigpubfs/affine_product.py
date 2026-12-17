"""Find independent directed factors in certified affine representations."""

from dataclasses import dataclass
from struct import Struct

from .affine_coordinates import (
    AffineBudgetExceeded, AffineCoordinates, _Budget, _identity, _matvec,
    compile_cyclic_phase_coordinates, compile_matrix_coordinates,
)
from .graph_definition import I64_MAX
from .matrix_coordinates import _inverse, _product, _rref, _transpose
from . import workload_geometry as geometry


@dataclass(frozen=True)
class _ProjectedProduct(geometry.MatrixBlockProductLayers):
    """The block solver operates on q. Public states remain the original X."""

    coordinates: AffineCoordinates
    projection: tuple
    lift: tuple

    def packed_archive_reader(self):
        """Return a bounded original-row encoder for enumerated factors.

        Fold each factor's contribution into an integer with one 64-bit lane
        per original coordinate. The writer only consumes little-endian
        signed int64 rows. Counts and path queries need no packing tables.
        """
        factors = self.components
        width, p = len(self.lift), self.modulus
        if not all(isinstance(f, geometry._EnumeratedMatrixBlock) for f in factors):
            return None
        if sum(len(f.distances) for f in factors) * width > geometry._INDEPENDENT_LOCAL_ELEMENTS:
            return None
        # Independent local rows are already bounded by the factor compiler.
        # Cache their physical deltas lazily, never the Cartesian product.
        codec = Struct(f"<{width}q")
        origin = int.from_bytes(codec.pack(*(x for x, _ in self.lift)), "little")
        encoders = []
        for factor in factors:
            indices = {j: i for i, j in enumerate(factor.positions)}
            terms = tuple((64 * row, tuple((indices[j], a) for j, a in coeffs if j in indices))
                          for row, (_, coeffs) in enumerate(self.lift))
            encoders.append(({}, tuple((shift, coeffs) for shift, coeffs in terms if coeffs)))

        # A residue fits in 63 bits. Given two residues, t=x+y and
        # t+2**63-p are both in [0,2**64). In the latter value the high
        # bit is set exactly when t>=p. Subtraction never borrows between
        # lanes. This also works for primes very close to 2**63.
        ones = ((1 << (64 * width)) - 1) // ((1 << 64) - 1)
        high = ones << 63
        bias = high - ones * p
        suffix = [0] * (len(factors) + 1)
        for i in reversed(range(len(factors))):
            suffix[i] = suffix[i+1] + len(factors[i].layers) - 1

        def visit(index, remaining, base):
            layers = factors[index].layers
            cache, terms = encoders[index]
            for d in range(max(0, remaining - suffix[index+1]), min(remaining+1, len(layers))):
                for local in layers[d]:
                    delta = cache.get(local)
                    if delta is None:
                        delta = sum((sum(a * local[j] for j, a in coeffs) % p) << shift
                                    for shift, coeffs in terms)
                        cache[local] = delta
                    total = base + delta
                    row = total - (((total + bias) & high) >> 63) * p
                    if index+1 == len(factors):
                        yield row.to_bytes(codec.size, "little")
                    else:
                        yield from visit(index+1, remaining-d, row)

        return lambda depth: visit(0, depth, origin)

    def iter_layer_states(self, depth):
        for q in super().iter_layer_states(depth):
            # X = origin + B D q. Decode only rows requested by the caller.
            yield tuple((value + sum(a * q[j] for j, a in terms)) % self.modulus
                        for value, terms in self.lift)

    def _path_targets(self, targets, depths, check):
        for index, target in targets:
            check()
            try:
                z = self.coordinates.encode_digits(target)
            except ValueError:
                # A target outside the proved hull cannot be reached.
                continue
            q = tuple(sum(a * b for a, b in zip(row, z)) % self.modulus for row in self.projection)
            # The extra homogeneous coordinate is fixed to one in every move.
            for distance, _, _, local in super()._path_targets(((index, q + (1,)),), depths, check):
                yield distance, index, target, local


@dataclass(frozen=True)
class _PhaseProduct(_ProjectedProduct):
    backend = "analytic_affine_phase_product"

    def packed_archive_reader(self):
        # The lift produces phase numbers. They are not the archive's
        # original signed symbols, even if the two widths happen to agree.
        return None

    def iter_layer_states(self, depth):
        # The parent has already applied origin + B D q in ambient phase
        # space. Restore the full repeated words and fixed coordinates.
        for phases in super().iter_layer_states(depth):
            yield self.coordinates._decode_state(phases)


def _change_of_basis(codec, budget):
    """Select independent directions from each label's possible displacements.

    On the centered hull z -> M_g z + c_g every displacement lies in
    U_g = span(c_g, columns(M_g - I)). These spaces span the hull because
    each reachable difference is a sum of displacements. If independent
    groups have disjoint summands, this column selection respects them.
    The support check below certifies the split even for singular actions.
    """
    p, n = codec.prime, len(codec.basis)
    budget.charge(len(codec.M) * n * (n + 1))
    vectors = []
    for matrix, shift in zip(codec.M, codec.c):
        if any(shift):
            vectors.append(shift)
        for j, column in enumerate(zip(*matrix)):
            delta = tuple((a - int(i == j)) % p for i, a in enumerate(column))
            if any(delta):
                vectors.append(delta)
    if len(vectors) < n:
        return None
    _, pivots = _rref(_transpose(vectors), len(vectors), p, budget)
    if len(pivots) != n:
        return None
    basis = _transpose([vectors[i] for i in pivots])
    projection = _inverse(basis, p, budget)
    if _product(projection, basis, p, budget) != _identity(n):
        return None
    return basis, projection


def _compile(codec, check, product_type=_ProjectedProduct):
    p, n = codec.prime, len(codec.basis)
    if n < 2 or n + 1 > geometry._INDEPENDENT_MAX_WIDTH:
        return None
    budget = _Budget(geometry._INDEPENDENT_SCAN_WORK, None, check)
    change = _change_of_basis(codec, budget)
    if change is None:
        return None
    basis, projection = change
    updates, supports = [], []
    for matrix, shift in zip(codec.M, codec.c):
        # z = D q, Q D = I. Compute every label, including seed-fixing
        # actions and aliases needed by window queries.
        linear = _product(projection, _product(matrix, basis, p, budget), p, budget)
        bias = _matvec(projection, shift, p, budget)
        changed, support = [], set()
        for i, (row, constant) in enumerate(zip(linear, bias)):
            terms = tuple((j, value) for j, value in enumerate(row) if value)
            if terms == ((i, 1),) and not constant:
                continue
            # The shared block interpreter uses wrap_i64 before reduction.
            # Its evaluations of the transformed rows must stay exact as well.
            if (p - 1) * sum(row) + constant > I64_MAX:
                return None
            support.add(i)
            support.update(j for j, _ in terms)
            changed.append((i, terms + (((n, constant),) if constant else ())))
        updates.append(tuple(changed))
        supports.append(sorted(support))

    # Every changed row and every variable it reads are in a single
    # component per label. Other components are fixed. Therefore arbitrary
    # local words can be concatenated, and projecting any word gives the
    # reverse distance bound. Only reachable local states contribute.
    groups = [(block, labels) for block, labels in geometry._move_support_groups(n, supports, check) if labels]
    if len(groups) < 2 or sum(len(block) for block, _ in groups) != n:
        return None
    lift = tuple((value, tuple((j, a) for j, a in enumerate(row) if a))
                 for value, row in zip(codec.origin, _product(codec.B, basis, p, budget)))
    blocks = geometry.MatrixBlockProductLayers._compile_blocks(
        (0,) * n + (1,), n + 1, 1, p, {n}, updates, groups, check,
    )
    if blocks is None:
        return None
    return product_type(blocks.start, blocks.components, blocks.moves_by_label, blocks.sizes, blocks.domain,
                        p, codec, projection, lift)


def _factor_or_count(codec, check, product_type, traversal):
    if codec is None:
        return None
    if traversal:
        from .affine_hamming import certify_hamming

        hamming = certify_hamming(codec, check, geometry._INDEPENDENT_SCAN_WORK)
        if hamming is not None:
            return hamming
    return _compile(codec, check, product_type)


def compile_affine_product(graph, check, *, traversal=False):
    """Try one bounded basis on a coupled matrix action. Never enumerate the hull."""
    if graph.generator_count < 2:
        return None
    try:
        # The uncompressed adapter proves physical X = origin + B z, including
        # the original signed-int64 matrix arithmetic. No scalar p**n ID is used.
        codec = compile_matrix_coordinates(graph, precompress=False, check=check,
                                           maximum_dimension=geometry._INDEPENDENT_MAX_WIDTH)
        return _factor_or_count(codec, check, _ProjectedProduct, traversal)
    except AffineBudgetExceeded:
        return None


def compile_affine_phase_product(graph, check=None, *, traversal=False):
    """Factor fully certified actions on cyclic words of a common prime period."""
    width, labels = graph.state_elements, graph.generator_count
    # Each variable phase occupies at least two physical positions. Bound
    # the adapter's dense local maps before any of them can be materialized.
    if (width < 4 or width > geometry._INDEPENDENT_MAX_WIDTH or labels < 2
            or (width // 2) ** 2 * labels > geometry._INDEPENDENT_SCAN_WORK):
        return None
    check = check if check is not None else lambda: None
    check()
    try:
        codec = compile_cyclic_phase_coordinates(graph, check=check, maximum_dimension=geometry._INDEPENDENT_MAX_WIDTH)
        if codec is None or codec.local_verification != "COMPLETE":
            return None
        return _factor_or_count(codec, check, _PhaseProduct, traversal)
    except AffineBudgetExceeded:
        return None
