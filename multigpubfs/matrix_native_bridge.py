"""Exact host bridge to the capability-gated native structural matrix codec.

This is a portfolio input, not a selector or a performance certificate. Native
live admission and the complete returned coordinate proof remain authoritative.
"""

from dataclasses import dataclass
import json

from .affine_coordinates import AffineBudgetExceeded, _Budget, _identity, compile_matrix_coordinates
from .matrix_coordinates import MAX_AUX_WORDS, _product, compile_structural_matrix_coordinates


CAPABILITY = "bitmap_dense_matrix_structural_v1"
FLAG_V2 = "bitmap_matrix_structure_flag_v2"
ENVIRONMENT = "MGBFS_DENSE_AFFINE_COORDINATES"
MODE = "matrix-structural"
CODEC = "matrix-structural-affine-v1"


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _certificate(coordinates):
    return {"prime": coordinates.prime, "origin": coordinates.origin,
            "pivot_columns": coordinates.pivot_columns, "basis": coordinates.basis,
            "move_linear": coordinates.move_linear, "move_deltas": coordinates.move_deltas,
            "domain": coordinates.domain, "adapter": coordinates.adapter_kind,
            "domain_kind": "invariant-affine-hull",
            "full_reachable_orbit_certified": coordinates.full_orbit}


def _sparse(matrix):
    return tuple(tuple((column, value) for column, value in enumerate(row) if value)
                 for row in matrix)


def _csr(rows):
    offsets = [0]
    for row in rows:
        offsets.append(offsets[-1] + len(row))
    return (*offsets, *(value for row in rows for pair in row for value in pair))


@dataclass(frozen=True)
class MatrixStructuralBridge:
    """Immutable proposed native recipe with a separately callable control.

    Metadata bytes exclude the unchanged domain-sized bitmaps, runtime reserve,
    allocator/context and transport. They are a floor, never a physical peak.
    A matching certificate proves the representation, not a speed improvement.
    """

    coordinates: object
    canonical: object
    certificate_json: str
    canonical_certificate_json: str | None
    device_metadata: tuple
    canonical_from_structural: tuple
    structural_from_canonical: tuple
    graph_digest: str
    canonical_exclusion: str | None = None
    capability: str = CAPABILITY
    native_mode: str = MODE
    native_codec: str = CODEC
    canonical_native_mode: str = "matrix"
    native_admission_required: bool = True
    selection_evidence: str = "COMPARABLE_MEASURED_WORK_REQUIRED"

    @property
    def metadata_floor_bytes(self):
        # Native kind3 has one i64 symbol plus its actual u32 descriptor.
        return 8 + 4 * len(self.device_metadata)

    @property
    def transition_program_bytes(self):
        rank = len(self.coordinates.basis)
        words = 4 + len(self.coordinates.labels) * (rank + rank * rank)
        return 8 * words if words <= 8192 else None

    def certificate(self):
        return json.loads(self.certificate_json)

    def canonical_certificate(self):
        return None if self.canonical_certificate_json is None else json.loads(self.canonical_certificate_json)

    def native_environment(self, environment):
        """Compile an explicit recipe without silently replacing an override."""
        result = dict(environment)
        if ENVIRONMENT in result and result[ENVIRONMENT] != MODE:
            raise ValueError("MATRIX_STRUCTURAL_EXPLICIT_OVERRIDE")
        if result.get("MGBFS_DENSE_AFFINE_LAYOUT", "0") not in ("", "0"):
            raise ValueError("MATRIX_STRUCTURAL_LAYOUT_NOT_BOUND")
        result[ENVIRONMENT] = MODE
        return result

    def validate_native_certificate(self, certificate):
        """Bind the actual kind3 receipt; missing/mismatched proof is a refusal."""
        if _json(certificate) != self.certificate_json:
            raise ValueError("MATRIX_STRUCTURAL_NATIVE_CERTIFICATE_MISMATCH")
        return True

    def canonical_rank(self, rank):
        if self.canonical is None:
            raise ValueError("MATRIX_STRUCTURAL_CANONICAL_CONTROL_UNAVAILABLE")
        return self.canonical.encode(self.coordinates.decode(rank))

    def structural_rank(self, rank):
        if self.canonical is None:
            raise ValueError("MATRIX_STRUCTURAL_CANONICAL_CONTROL_UNAVAILABLE")
        return self.coordinates.encode(self.canonical.decode(rank))


def compile_matrix_structural_bridge(graph, capabilities, *, deadline=None, check=None,
                                     maximum_work=None, require_dense_domain=True, _canonical=None):
    """Compile a finite-prime matrix proposal matching native kind3 ordering.

    Missing capability or unsupported original arithmetic returns None. Dense
    callers keep the scalar-domain guard; packed HASH reuses the same proof
    without requiring a scalar rank or the old Dense output kernel. Global
    budget failure publishes no partial model. V2 is deterministic up to
    complete certification or refusal. Only old executors have the fixed
    search window that determined their wire descriptors.
    """
    if (capabilities.get(CAPABILITY) is not True and (require_dense_domain
            or capabilities.get("segmented_affine_packed_structural_v1") is not True)):
        return None
    if require_dense_domain and graph.state_elements > 256:
        raise ValueError("MATRIX_STRUCTURAL_NATIVE_PHYSICAL_WIDTH_LIMIT")
    legacy = capabilities.get(FLAG_V2) is not True
    # Only the historical preparation probe determines the v1 descriptor.
    # Replaying an accepted descriptor does not spend a second worker budget.
    limits = {"maximum_work": maximum_work, "deadline": deadline, "check": check}
    coordinates = compile_structural_matrix_coordinates(graph, _native_probe=legacy, **limits)
    if coordinates is None:
        return None
    canonical_exclusion = None
    try:
        # The portfolio may already have paid for this exact plain
        # control in the same request. Its conjugacy is rechecked below.
        canonical = (_canonical if _canonical is not None else
                     compile_matrix_coordinates(graph, precompress=False, **limits))
    except AffineBudgetExceeded as error:
        # A larger control model's algebra limit must not exclude an exact
        # compressed model. A shared deadline/cancellation still stops both.
        if str(error) not in ("AFFINE_COMPILE_WORK_LIMIT", "AFFINE_MAP_STORAGE_UNAVAILABLE"):
            raise
        canonical, canonical_exclusion = None, str(error)
    except ValueError as error:
        # The plain control retains its original physical dimension bound;
        # an independently certified compressed HASH model need not share it.
        if str(error) != "AFFINE_DIMENSION_LIMIT":
            raise
        canonical, canonical_exclusion = None, str(error)
    if canonical is None and canonical_exclusion is None:
        raise ValueError("MATRIX_STRUCTURAL_CANONICAL_ARITHMETIC_MISMATCH")
    if ((canonical is not None and coordinates.domain != canonical.domain)
            or require_dense_domain and (coordinates.rank_bits > 64
                or coordinates.domain > (1 << 64) - 1 or len(coordinates.basis) > 63)):
        raise ValueError("MATRIX_STRUCTURAL_NATIVE_DOMAIN_LIMIT")
    budget = _Budget(maximum_work, deadline, check)
    model, p = coordinates.matrix_structure, coordinates.prime
    n, columns, selected = model.rows, model.columns, model.independent_columns
    k, m, width = len(selected), len(coordinates.origin), len(graph.start)
    projection = []
    for index in model.variable_entries:
        row = [0] * width
        budget.charge(n * k)
        for source in range(n):
            for column, physical in enumerate(selected):
                row[source * columns + physical] = (
                    model.inverse_basis[index // k][source] * model.right_change[column][index % k]) % p
        projection.append(tuple(row))
    projection = tuple(projection)
    folded = _product(model.right_inverse, model.column_coefficients, p, budget) if k else ()
    budget.charge(width * m)
    reconstruction = tuple(tuple((model.basis_change[row][index // k] * folded[index % k][column]) % p
                                 for index in model.variable_entries)
                           for row in range(n) for column in range(columns))
    constant = tuple((value - sum(a * b for a, b in zip(row, coordinates.origin))) % p
                     for value, row in zip(graph.start, reconstruction))
    # Exact inverse and every original labeled action on the full ambient model.
    if m and _product(projection, reconstruction, p, budget) != _identity(m):
        raise ValueError("MATRIX_STRUCTURAL_PHYSICAL_INVERSE_PROOF")
    if any(sum(a * b for a, b in zip(row, constant)) % p for row in projection):
        raise ValueError("MATRIX_STRUCTURAL_PHYSICAL_ORIGIN_PROOF")
    budget.charge(width * m)
    d = _sparse(reconstruction)
    for generator, linear, translation in zip(graph.action["generators"], coordinates.linear_maps,
                                               coordinates.translations):
        budget.charge(n * n + width * (m + 1))
        rows = _sparse(tuple(generator["matrix"][i:i+n] for i in range(0, n*n, n)))
        for target in range(width):
            row, column = divmod(target, columns)
            # Prove G(Dz+c) = D(Lz+t)+c coefficient by coefficient.
            # Accumulate both sides, including outputs whose D row is empty.
            budget.charge(len(rows[row]) + len(d[target]) * (m + 1))
            delta = [0] * m
            bias = -constant[target]
            for source, a in rows[row]:
                physical = source * columns + column
                bias += a * constant[physical]
                budget.charge(len(d[physical]))
                for digit, b in d[physical]:
                    delta[digit] += a * b
            for source, a in d[target]:
                bias -= a * translation[source]
                for digit, b in enumerate(linear[source]):
                    delta[digit] -= a * b
            if bias % p or any(value % p for value in delta):
                raise ValueError("MATRIX_STRUCTURAL_PHYSICAL_ACTION_PROOF")
    e = _sparse(projection)
    auxiliary = (1, width, sum(map(len, e)), sum(map(len, d)), *constant, *_csr(e), *_csr(d))
    if len(auxiliary) > MAX_AUX_WORDS:
        raise ValueError("MATRIX_STRUCTURAL_NATIVE_METADATA_LIMIT")
    r = len(coordinates.basis)
    metadata = (p, m, r, 3, width, 6 + m + r + r * m, *coordinates.origin,
                *coordinates.pivot_columns, *(v for row in coordinates.basis for v in row), *auxiliary)
    structural = {
        "schema": 1, "rows": n, "columns": columns, "independent_columns": selected,
        "column_coefficients": model.column_coefficients, "basis_change": model.basis_change,
        "inverse_basis": model.inverse_basis, "right_change": model.right_change,
        "right_inverse": model.right_inverse, "variable_entries": model.variable_entries,
        "constant_entries": model.constant_entries, "kind": model.kind, "basis_search": model.basis_search,
        "physical_elements": width, "precompressed_elements": model.precompressed_elements,
        "ambient_elements": m, "physical_codec": "sparse-exact-affine-v1",
        "physical_projection": e, "physical_reconstruction": d, "physical_constant": constant,
        "physical_metadata_words": len(auxiliary), "physical_action_certified": True,
    }
    certificate = dict(_certificate(coordinates), matrix_structure=structural,
                       device_metadata_words=len(metadata))
    # Both coordinate systems cover the identical physical invariant hull. The
    # explicit digit maps also specify the control relation without enumerating it.
    forward = backward = ()
    if coordinates.decode_digits((0,) * r) != tuple(graph.start):
        raise ValueError("MATRIX_STRUCTURAL_CONTROL_ORIGIN_PROOF")
    if canonical is not None:
        forward = _product(_product(canonical.P, reconstruction, p, budget), coordinates.B, p, budget)
        backward = _product(_product(coordinates.P, projection, p, budget), canonical.B, p, budget)
        if r and (_product(forward, backward, p, budget) != _identity(r)
                  or _product(backward, forward, p, budget) != _identity(r)):
            raise ValueError("MATRIX_STRUCTURAL_CONTROL_HULL_PROOF")
        if canonical.decode_digits((0,) * len(canonical.basis)) != tuple(graph.start):
            raise ValueError("MATRIX_STRUCTURAL_CONTROL_ORIGIN_PROOF")
        for old_map, old_delta, new_map, new_delta in zip(canonical.M, canonical.c, coordinates.M, coordinates.c):
            if (_product(old_map, forward, p, budget) != _product(forward, new_map, p, budget)
                    or tuple(sum(a * b for a, b in zip(row, new_delta)) % p for row in forward) != old_delta):
                raise ValueError("MATRIX_STRUCTURAL_CONTROL_ACTION_PROOF")
    return MatrixStructuralBridge(coordinates, canonical, _json(certificate),
                                  None if canonical is None else _json(_certificate(canonical)),
                                  tuple(metadata), forward, backward, graph.digest(), canonical_exclusion)
