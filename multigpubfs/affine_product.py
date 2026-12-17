"""Find independent directed factors hidden by the physical matrix coordinates."""

from dataclasses import dataclass

from .affine_coordinates import AffineBudgetExceeded, AffineCoordinates, _Budget, _identity, _matvec, compile_matrix_coordinates
from .graph_definition import I64_MAX
from .matrix_coordinates import _inverse, _product, _rref, _transpose
from . import workload_geometry as geometry


@dataclass(frozen=True)
class _ProjectedProduct(geometry.MatrixBlockProductLayers):
    """The block solver operates on q. Public states remain the original X."""

    coordinates: AffineCoordinates
    projection: tuple
    lift: tuple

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


def _compile(codec, check):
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
    return _ProjectedProduct(blocks.start, blocks.components, blocks.moves_by_label, blocks.sizes, blocks.domain,
                             p, codec, projection, lift)


def compile_affine_product(graph, check):
    """Try one bounded basis on a coupled matrix action. Never enumerate the hull."""
    if graph.generator_count < 2:
        return None
    try:
        # The uncompressed adapter proves physical X = origin + B z, including
        # the original signed-int64 matrix arithmetic. No scalar p**n ID is used.
        codec = compile_matrix_coordinates(graph, precompress=False, check=check,
                                           maximum_dimension=geometry._INDEPENDENT_MAX_WIDTH)
        return None if codec is None else _compile(codec, check)
    except AffineBudgetExceeded:
        return None
