"""Bounded exact coordinate transforms and explicitly modeled physical layouts.

AffineCoordinates.compile_layout() constructs a checked change of coordinates.
The shared traversal catalog can lower compatible proposals through the native
layout ABI. Cost estimates remain models; native admission and comparable
execution evidence are required before automatic performance selection.
"""

from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite

from .affine_coordinates import AffineBudgetExceeded, AffineCoordinates, _Budget, _binary_pack, _identity, _vector
from .matrix_coordinates import _inverse, _product


def _apply(matrix, vector, prime):
    return tuple(sum(a * b for a, b in zip(row, vector)) % prime for row in matrix)


@dataclass(frozen=True)
class AffineBasisCoordinates:
    """A proved reversible change u=Qz, with the original physical codec."""

    source: object
    transform: tuple
    inverse_transform: tuple
    B: tuple
    P: tuple
    M: tuple
    c: tuple
    certificate_status: str = "COMPLETE"

    @property
    def prime(self):
        return self.source.prime

    @property
    def domain(self):
        return self.source.domain

    @property
    def labels(self):
        return self.source.labels

    @property
    def full_orbit(self):
        return self.source.full_orbit

    def encode_digits(self, state):
        return _apply(self.transform, self.source.encode_digits(state), self.prime)

    def decode_digits(self, digits):
        digits = _vector(digits, len(self.transform), self.prime)
        return self.source.decode_digits(_apply(self.inverse_transform, digits, self.prime))

    def encode(self, state):
        return self.source.rank(self.encode_digits(state))

    def decode(self, rank):
        return self.decode_digits(self.source.digits(rank))

    def step_digits(self, digits, generator):
        digits = _vector(digits, len(self.transform), self.prime)
        if type(generator) is not int or not 0 <= generator < len(self.labels):
            raise ValueError("UNKNOWN_GENERATOR")
        return tuple((value + offset) % self.prime
                     for value, offset in zip(_apply(self.M[generator], digits, self.prime), self.c[generator]))

    def step(self, rank, generator):
        return self.source.rank(self.step_digits(self.source.digits(rank), generator))


def _binary_translation_deltas(source, transform, basis, budget):
    """Prove every physical action on the transformed hull, including its origin.

    Pack each row of [B' | o] into one integer. Since Q I Q^-1 = I,
    L_g [B' | o] + [0 | t_g] must equal [B' | o + B' (Q c_g)].
    The ambient L_g can be nonidentity even for a pure translation on the hull.
    """
    rank, ambient = len(transform), len(source.origin)
    words = (rank + 1 + 63) // 64
    rows = tuple(_binary_pack(row, budget) | (value << rank)
                 for row, value in zip(basis, _vector(source.origin, ambient, 2), strict=True))
    deltas = []
    for linear, translation, delta in zip(source.linear_maps, source.translations, source.c, strict=True):
        # Scalar validation and Q c, then at most one packed XOR per coefficient.
        budget.charge(rank * rank + ambient * ambient * (1 + words) + ambient * words)
        changed = _apply(transform, _vector(delta, rank, 2), 2)
        mask = _binary_pack(changed, budget)
        for row, offset, target in zip(linear, _vector(translation, ambient, 2), rows, strict=True):
            image = offset << rank
            for index, coefficient in enumerate(_vector(row, ambient, 2)):
                if coefficient:
                    image ^= rows[index]
            if image != target ^ (((target & mask).bit_count() & 1) << rank):
                raise ValueError("AFFINE_BASIS_ACTION_PROOF")
        deltas.append(changed)
    return tuple(deltas)


def certify_affine_basis(source, transform, *, maximum_work=2_000_000, deadline=None, check=None, _budget=None):
    """Verify Q inverse and transformed PB/Bc/BM against the original model."""
    budget = _budget or _Budget(maximum_work, deadline, check)
    width, prime = len(source.basis), source.prime
    if not isinstance(transform, (tuple, list)) or len(transform) != width:
        raise ValueError("AFFINE_BASIS_TRANSFORM_SHAPE")
    transform = tuple(_vector(row, width, prime) for row in transform)
    inverse = _inverse(transform, prime, budget)
    basis = _product(source.B, inverse, prime, budget)
    projection = _product(transform, source.P, prime, budget)
    identity = _identity(width)
    if _product(projection, basis, prime, budget) != identity:
        raise ValueError("AFFINE_BASIS_LEFT_INVERSE_PROOF")
    if not source.labels or any(len(values) != len(source.labels) for values in (
            source.M, source.c, source.linear_maps, source.translations)):
        raise ValueError("AFFINE_GENERATOR_SHAPE")
    if prime == 2 and all(matrix == identity for matrix in source.M):
        budget.charge(len(source.labels) * width * width)
        deltas = _binary_translation_deltas(source, transform, basis, budget)
        budget.charge()
        return AffineBasisCoordinates(source, transform, inverse, basis, projection, source.M, deltas)
    maps = tuple(_product(_product(transform, matrix, prime, budget), inverse, prime, budget)
                 for matrix in source.M)
    deltas = tuple(_apply(transform, delta, prime) for delta in source.c)
    for linear, translation, matrix, delta in zip(source.linear_maps, source.translations, maps, deltas):
        image = _apply(linear, source.origin, prime)
        displacement = tuple((value + offset - origin) % prime
                             for value, offset, origin in zip(image, translation, source.origin))
        budget.charge(len(source.origin) ** 2 + len(source.origin) * width)
        if (_apply(basis, delta, prime) != displacement
                or _product(basis, matrix, prime, budget) != _product(linear, basis, prime, budget)):
            raise ValueError("AFFINE_BASIS_ACTION_PROOF")
    budget.charge()
    return AffineBasisCoordinates(source, transform, inverse, basis, projection, maps, deltas)


@dataclass(frozen=True)
class AffineLayoutHardware:
    """Explicit nested factors and relative cost coefficients, not measurements.

    Local axes are ordered by existing rank position after removing owner axes.
    Low ``word_bits`` select a bit in a word; the next ``lane_bits`` select a
    word in a tile. Remaining local axes select tiles. Owner axes stay fixed.
    """

    owner_axes: tuple = ()
    word_bits: int = 6
    # A grouped Pull warp reads 32 words. The independent active index uses
    # eight-word tiles and has no bearing on the source grouping here.
    lane_bits: int = 5
    tile_load_cost: float = 1.0
    word_load_cost: float = 0.1
    bit_shuffle_cost: float = 0.01
    lane_shuffle_cost: float = 0.02
    network_byte_cost: float = 0.1
    peer_group_cost: float = 0.1
    wire_bytes: int = 8
    hardware_key: str = "UNMEASURED_RELATIVE_MODEL"

    def axes(self, width):
        if (not isinstance(self.owner_axes, tuple) or len(set(self.owner_axes)) != len(self.owner_axes)
                or any(type(axis) is not int or not 0 <= axis < width for axis in self.owner_axes)
                or type(self.word_bits) is not int or not 0 <= self.word_bits <= 6
                or type(self.lane_bits) is not int or not 0 <= self.lane_bits <= 5
                or type(self.wire_bytes) is not int or self.wire_bytes < 1
                or not isinstance(self.hardware_key, str) or not self.hardware_key):
            raise ValueError("AFFINE_LAYOUT_HARDWARE")
        costs = (self.tile_load_cost, self.word_load_cost, self.bit_shuffle_cost,
                 self.lane_shuffle_cost, self.network_byte_cost, self.peer_group_cost)
        if any(type(value) not in (int, float) or not isfinite(value) or value < 0 for value in costs):
            raise ValueError("AFFINE_LAYOUT_COST")
        local = tuple(axis for axis in range(width) if axis not in self.owner_axes)
        word = local[:self.word_bits]
        lanes = local[len(word):len(word) + self.lane_bits]
        tiles = local[len(word) + len(lanes):]
        return local, word, lanes, tiles


def _project(mask, axes):
    return sum(((mask >> axis) & 1) << index for index, axis in enumerate(axes))


@dataclass(frozen=True)
class GeneratorSourceClass:
    generator: int
    owner_delta: int
    tile_delta: int
    lane_delta: int
    bit_mask: int


@dataclass(frozen=True)
class AffineLayoutCost:
    """Weighted model work; even ``network_bytes`` is a forecast, not a counter."""

    total: float
    weighted_source_tiles: float
    weighted_source_words: float
    bit_permutation_work: float
    lane_permutation_work: float
    network_bytes: float
    weighted_peer_groups: float
    distinct_source_tiles: int
    distinct_source_words: int
    routes: tuple
    evidence: str = "COST_MODEL_ONLY"
    scope: str = "shared output-tile traversal; supplied relative generator weights"


def _cost(masks, weights, hardware, axes, budget):
    _, words, lanes, tiles = axes
    budget.charge(len(masks) * (1 + len(words) + len(lanes) + len(tiles) + len(hardware.owner_axes)))
    routes, tile_groups, word_groups, peers = [], {}, {}, {}
    bit_work = lane_work = network = 0.0
    for generator, (mask, weight) in enumerate(zip(masks, weights)):
        owner = _project(mask, hardware.owner_axes)
        tile, lane, bit = _project(mask, tiles), _project(mask, lanes), _project(mask, words)
        routes.append(GeneratorSourceClass(generator, owner, tile, lane, bit))
        tile_key, word_key = (owner, tile), (owner, tile, lane)
        tile_groups[tile_key] = max(weight, tile_groups.get(tile_key, 0.0))
        word_groups[word_key] = max(weight, word_groups.get(word_key, 0.0))
        bit_work += weight * bit.bit_count()
        lane_work += weight * lane.bit_count()
        if owner:
            network += weight * hardware.wire_bytes
            peers[owner] = max(weight, peers.get(owner, 0.0))
    tile_work, word_work, peer_work = sum(tile_groups.values()), sum(word_groups.values()), sum(peers.values())
    total = (tile_work * hardware.tile_load_cost + word_work * hardware.word_load_cost
             + bit_work * hardware.bit_shuffle_cost + lane_work * hardware.lane_shuffle_cost
             + network * hardware.network_byte_cost + peer_work * hardware.peer_group_cost)
    if not isfinite(total):
        raise ValueError("AFFINE_LAYOUT_COST_RANGE")
    return AffineLayoutCost(total, tile_work, word_work, bit_work, lane_work, network, peer_work,
                            len(tile_groups), len(word_groups), tuple(routes))


def _changed_masks(rows, masks, budget):
    budget.charge(len(rows) * len(masks))
    return tuple(sum(((row & mask).bit_count() & 1) << bit for bit, row in enumerate(rows)) for mask in masks)


def _annihilator(differences, local, budget):
    rows = {}
    for difference in differences:
        residual = _project(difference, local)
        for pivot, row in sorted(rows.items()):
            if residual >> pivot & 1:
                residual ^= row
        if residual:
            pivot = (residual & -residual).bit_length() - 1
            for old_pivot, row in tuple(rows.items()):
                if row >> pivot & 1:
                    rows[old_pivot] = row ^ residual
            rows[pivot] = residual
    budget.charge(len(differences) * max(1, len(local)) + len(local) ** 2)
    vectors = []
    for free in range(len(local)):
        if free not in rows:
            vector = 1 << free
            for pivot, row in rows.items():
                if row >> free & 1:
                    vector |= 1 << pivot
            vectors.append(sum(((vector >> index) & 1) << axis for index, axis in enumerate(local)))
    return tuple(vectors)


def _heavy_differences(masks, weights, owner_axes):
    heavy = sorted(range(len(masks)), key=lambda index: (-weights[index], index))[:16]
    pairs = [(min(weights[left], weights[right]), left, right, masks[left] ^ masks[right])
             for at, left in enumerate(heavy) for right in heavy[at + 1:]
             if masks[left] != masks[right]
             and _project(masks[left], owner_axes) == _project(masks[right], owner_axes)]
    return tuple(sorted(pairs, key=lambda row: (-row[0], row[1], row[2])))


def _proposals(canonical, masks, weights, hardware, axes, budget, maximum_row_weight):
    local, words, lanes, tiles = axes
    priority = (*tiles, *lanes, *words)
    differences = []
    for _, _, _, difference in _heavy_differences(masks, weights, hardware.owner_axes):
        if difference in differences:
            continue
        differences.append(difference)
        vectors = _annihilator(differences, local, budget)
        for target in priority:
            # Replacing one identity row is reversible exactly when its own
            # bit is one. Sparse annihilators coalesce heavy source classes.
            choices = [vector for vector in vectors if vector >> target & 1]
            if choices:
                vector = min(choices, key=lambda row: (row.bit_count(), row))
                if vector != canonical[target] and vector.bit_count() <= maximum_row_weight:
                    rows = list(canonical)
                    rows[target] = vector
                    yield tuple(rows)
        if len(differences) >= min(16, len(local)):
            break
    for target in priority:
        for source in local:
            if source != target:
                rows = list(canonical)
                rows[target] ^= rows[source]
                yield tuple(rows)
        for source in local:
            if source > target:
                rows = list(canonical)
                rows[target], rows[source] = rows[source], rows[target]
                yield tuple(rows)


@dataclass(frozen=True)
class AffineProgramCost:
    """Exact descriptor length predicted by the native generation ABI."""

    total: int
    mode: str


@dataclass(frozen=True)
class AffineLayoutPlan:
    coordinates: object
    transform: tuple
    inverse_transform: tuple
    owner_axes: tuple
    word_axes: tuple
    lane_axes: tuple
    tile_axes: tuple
    baseline_cost: AffineLayoutCost | AffineProgramCost
    selected_cost: AffineLayoutCost | AffineProgramCost
    candidate_count: int
    search_stop_reason: str
    hardware_key: str
    execution_status: str = "HOST_CERTIFICATE_ONLY"
    native_lowering: str = "PENDING_EXPLICIT_LAYOUT_ABI"
    measured_speed_status: str = "UNVERIFIED"

    def native_request(self, canonical_certificate, *, cyclic_owner_world=None, deadline=None, check=None):
        """Bind an explicit layout to the current native canonical hull ABI.

        Native must independently recompute this digest and prove Q/ownership.
        Producing a request changes neither execution nor speed status. The
        factored matrix host codec has no matching physical native ABI yet.
        """
        changed = self.coordinates
        source = changed.source if isinstance(changed, AffineBasisCoordinates) else changed
        if (not isinstance(source, AffineCoordinates)
                or source.adapter_kind not in ("matrix-left-gx", "cyclic-complete-local-tables", "permutation-symbols")
                or source.matrix_structure is not None):
            raise ValueError("AFFINE_LAYOUT_NATIVE_SOURCE_UNAVAILABLE")
        width = len(source.basis)
        if not 1 <= width <= 63 or not 1 < source.domain < 1 << 64:
            raise ValueError("AFFINE_LAYOUT_NATIVE_DOMAIN")
        expected = dict(
            prime=source.prime, origin=list(source.origin), pivot_columns=list(source.pivot_columns),
            basis=[list(row) for row in source.basis],
            move_linear=[[list(row) for row in matrix] for matrix in source.move_linear],
            move_deltas=[list(row) for row in source.move_deltas], domain=source.domain,
            adapter=source.adapter_kind, domain_kind="invariant-affine-hull",
            full_reachable_orbit_certified=source.full_orbit,
        )

        def encode(value):
            return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)

        try:
            certificate = encode(canonical_certificate)
        except (TypeError, ValueError) as error:
            raise ValueError("AFFINE_LAYOUT_CANONICAL_BINDING") from error
        # Comparing serialized types also rejects True in place of integer1.
        if type(canonical_certificate) is not dict or certificate != encode(expected):
            raise ValueError("AFFINE_LAYOUT_CANONICAL_BINDING")
        proved = certify_affine_basis(source, self.transform, maximum_work=8_000_000, deadline=deadline, check=check)
        inverse = tuple(_vector(row, width, source.prime) for row in self.inverse_transform)
        if inverse != proved.inverse_transform:
            raise ValueError("AFFINE_LAYOUT_INVERSE_PROOF")
        if (changed.B, changed.P, changed.M, changed.c) != (proved.B, proved.P, proved.M, proved.c):
            raise ValueError("AFFINE_LAYOUT_SELECTED_COORDINATES_PROOF")
        owners = self.owner_axes
        if (not isinstance(owners, tuple) or len(set(owners)) != len(owners)
                or any(type(axis) is not int or not 0 <= axis < width for axis in owners)):
            raise ValueError("AFFINE_LAYOUT_OWNER_PROOF")
        identity = _identity(width)
        for axis, row in enumerate(proved.transform):
            if ((axis in owners and row != identity[axis])
                    or axis not in owners and any(row[owner] for owner in owners)):
                raise ValueError("AFFINE_LAYOUT_OWNER_PROOF")
        ownership = _layout_ownership(owners, cyclic_owner_world)
        request = encode(dict(
            **ownership, prime=source.prime, r=width, transform=proved.transform,
            inverse_transform=proved.inverse_transform, owner_axes=owners,
            canonical_digest=sha256(certificate.encode("ascii")).hexdigest(),
        ))
        if len(request.encode("ascii")) > 24 << 10:
            raise ValueError("AFFINE_LAYOUT_NATIVE_REQUEST_LIMIT")
        return request


def _layout_ownership(axes, cyclic_owner_world):
    if cyclic_owner_world is None:
        return {"schema": 1}
    if type(cyclic_owner_world) is not int or not 2 <= cyclic_owner_world <= 128 or axes:
        raise ValueError("AFFINE_LAYOUT_OWNER_PROOF")
    return dict(schema=2, owner_mode="cyclic_rank", owner_world=cyclic_owner_world)


def native_layout_certificate(canonical, changed, request, world):
    """Build the expected native proof at both planning and receipt verification.

    V1 keeps the original owner digits. V2 reassigns the *transformed* rank
    by remainder and quotient, so the same Q need not preserve an owner.
    """
    def encode(value):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)

    width, prime = len(canonical["basis"]), canonical["prime"]
    if type(world) is not int or not 1 <= world <= 128:
        raise ValueError("AFFINE_LAYOUT_OWNER_PROOF")
    if request.get("schema") == 2:
        axes = []
        ownership = _layout_ownership(axes, world)
        status = "NATIVE_CYCLIC_LAYOUT_V2"
    else:
        axes, remaining = [], world
        while remaining > 1 and remaining % prime == 0:
            axes.append(len(axes))
            remaining //= prime
        if remaining != 1 or len(axes) > width:
            raise ValueError("AFFINE_LAYOUT_OWNER_PROOF")
        identity = _identity(width)
        for i, row in enumerate(changed.transform):
            if (i in axes and row != identity[i]) or (i not in axes and any(row[:len(axes)])):
                raise ValueError("AFFINE_LAYOUT_OWNER_PROOF")
        ownership = _layout_ownership(axes, None)
        status = "NATIVE_EXPLICIT_LAYOUT_V1"
    binding = dict(
        **ownership, transform=[list(row) for row in changed.transform],
        inverse_transform=[list(row) for row in changed.inverse_transform], owner_axes=axes,
        canonical_digest=sha256(encode(canonical).encode("ascii")).hexdigest(),
    )
    if encode(request) != encode(dict(binding, prime=prime, r=width)):
        raise ValueError("AFFINE_LAYOUT_CANONICAL_BINDING")
    proof = dict(
        **binding, convention="u=Qz", projection=[list(row) for row in changed.P],
        canonical=canonical, execution_status=status, measured_speed_status="UNVERIFIED",
        source_group_cost_evidence="COST_MODEL_ONLY",
    )
    return dict(
        canonical,
        basis=[[row[axis] for row in changed.B] for axis in range(width)],
        move_linear=[[list(row) for row in matrix] for matrix in changed.M],
        move_deltas=[list(row) for row in changed.c], layout=proof,
    )


def compile_delta_layout(source, hardware, *, program, maximum_work=4_000_000, deadline=None, check=None):
    """Compress the row program of u' = Q M Q^-1 u + Q c.

    For D = M-I, every changed direction is in the image of D. A basis
    containing its image basis makes a rank-one action write one local row.
    Keep the owner digits fixed, including for moves crossing owner boundaries.
    Project *all* columns, since a local change can depend on an owner digit.
    """
    width, prime = len(source.basis), source.prime
    if not isinstance(hardware, AffineLayoutHardware):
        raise ValueError("AFFINE_LAYOUT_HARDWARE")
    local, words, lanes, tiles = hardware.axes(width)
    identity = _identity(width)
    active = sum(move != identity for move in source.M)
    if not active or len(local) < 2:
        raise ValueError("NO_NONIDENTITY_MODEL_PROPOSAL")
    # Match the native layout validator's independent arithmetic budget.
    native_work = width ** 2 * (2 * width * (1 + active) + len(source.origin) + len(source.M))
    if native_work > 2_000_000:
        raise AffineBudgetExceeded("BITMAP_AFFINE_LAYOUT_WORK_LIMIT")
    budget = _Budget(maximum_work, deadline, check)

    def cost(coordinates):
        budget.charge(width * width * len(source.M))
        value = program(dict(prime=prime, basis=tuple(zip(*coordinates.B)),
                             move_linear=coordinates.M, move_deltas=coordinates.c))
        if value is None:
            raise ValueError("AFFINE_LAYOUT_DELTA_PROGRAM_UNAVAILABLE")
        return AffineProgramCost(value["program_words"], value["mode"])

    baseline = cost(source)
    # Count one vote per direction per label. Repeated columns of a single
    # rank-one generator all span the same line, even over an odd field.
    votes = {}
    for matrix, bias in zip(source.M, source.c, strict=True):
        budget.charge(width * (width + 1))
        directions = {}
        for j in range(width + int(prime != 2)):
            # A binary bias costs one whole mask in every basis.
            vector = (tuple((matrix[i][j] - int(i == j)) % prime for i in local)
                      if j < width else tuple(bias[i] for i in local))
            leading = next((v for v in vector if v), None)
            if leading is not None:
                scale = pow(leading, -1, prime)
                directions[tuple(v * scale % prime for v in vector)] = None
        for ray in directions:
            votes[ray] = votes.get(ray, 0) + 1
    # Complete the chosen original columns by unit vectors at nonpivots.
    # The reduced residuals are only for testing independence. Using them
    # as the basis would destroy the original generators' sparse images.
    columns, echelon = list(identity), {}
    for ray in sorted(votes, key=votes.get, reverse=True):
        budget.charge(len(local) * (1 + len(echelon)))
        row = ray
        for axis in sorted(echelon):
            if row[axis]:
                scale = row[axis]
                row = tuple((a - scale * b) % prime for a, b in zip(row, echelon[axis]))
        pivot = next((i for i, value in enumerate(row) if value), None)
        if pivot is None:
            continue
        scale = pow(row[pivot], -1, prime)
        echelon[pivot] = tuple(value * scale % prime for value in row)
        column = [0] * width
        for axis, value in zip(local, ray):
            column[axis] = value
        columns[local[pivot]] = tuple(column)
        if len(echelon) == len(local):
            break
    if tuple(columns) == identity:
        raise ValueError("NO_NONIDENTITY_MODEL_PROPOSAL")
    transform = _inverse(tuple(zip(*columns)), prime, budget)
    changed = certify_affine_basis(source, transform, _budget=budget)
    proposed = cost(changed)
    if proposed.total >= baseline.total:
        raise ValueError("AFFINE_LAYOUT_NO_SMALLER_DELTA_PROGRAM")
    return AffineLayoutPlan(changed, transform, changed.inverse_transform, hardware.owner_axes,
                            words, lanes, tiles, baseline, proposed, 2, "IMAGE_BASIS", hardware.hardware_key)


def compile_affine_layout(source, hardware, *, generator_weights=None, maximum_candidates=128,
                          beam_width=4, rounds=2, maximum_row_weight=4, maximum_work=1_000_000,
                          deadline=None, check=None):
    """Choose an exact host layout using an explicit, unmeasured cost model.

    All labels participate in exact routes even with zero forecast weight.
    Returning the best *certified* candidate on search exhaustion is safe;
    no native execution or performance certificate is produced.
    """
    width = len(source.basis)
    identity = _identity(width)
    if source.prime != 2 or any(matrix != identity for matrix in source.M):
        raise ValueError("AFFINE_LAYOUT_BINARY_TRANSLATIONS_REQUIRED")
    if not isinstance(hardware, AffineLayoutHardware):
        raise ValueError("AFFINE_LAYOUT_HARDWARE")
    for value in (maximum_candidates, beam_width, rounds, maximum_row_weight):
        if type(value) is not int or value < 1:
            raise ValueError("AFFINE_LAYOUT_SEARCH_BUDGET")
    axes = hardware.axes(width)
    weights = (1.0,) * len(source.labels) if generator_weights is None else tuple(generator_weights)
    if (len(weights) != len(source.labels)
            or any(type(weight) not in (int, float) or not isfinite(weight) or weight < 0 for weight in weights)
            or not isfinite(sum(weights))):
        raise ValueError("AFFINE_LAYOUT_GENERATOR_WEIGHTS")
    budget = _Budget(maximum_work, deadline, check)
    canonical = tuple(1 << bit for bit in range(width))
    masks = tuple(sum(value << bit for bit, value in enumerate(delta)) for delta in source.c)
    baseline = _cost(masks, weights, hardware, axes, budget)
    best = (baseline.total, sum(row.bit_count() for row in canonical), canonical, baseline)
    beam, seen, count, reason = [best], {canonical}, 1, "SEARCH_COMPLETE"
    try:
        for turn in range(rounds):
            candidates = []
            for entry in beam:
                parent = entry[2]
                proposals = (_proposals(canonical, masks, weights, hardware, axes, budget, maximum_row_weight) if turn == 0 else
                             (tuple(row ^ parent[source] if index == target else row for index, row in enumerate(parent))
                              for target in axes[0] for source in axes[0] if source != target))
                for rows in proposals:
                    if rows in seen or any(row.bit_count() > maximum_row_weight for row in rows):
                        continue
                    if count >= maximum_candidates:
                        reason = "CANDIDATE_LIMIT"
                        break
                    seen.add(rows)
                    changed = _changed_masks(rows, masks, budget)
                    cost = _cost(changed, weights, hardware, axes, budget)
                    count += 1
                    candidate = (cost.total, sum(row.bit_count() for row in rows), rows, cost)
                    candidates.append(candidate)
                    if candidate[:3] < best[:3]:
                        best = candidate
                if reason == "CANDIDATE_LIMIT":
                    break
            if reason == "CANDIDATE_LIMIT":
                break
            beam = sorted([*beam, *candidates], key=lambda row: row[:3])[:beam_width]
    except AffineBudgetExceeded as error:
        reason = str(error)
    selected, selected_cost, inverse = source, best[3], identity
    transform = tuple(tuple((row >> bit) & 1 for bit in range(width)) for row in best[2])
    if best[2] != canonical:
        try:
            selected = certify_affine_basis(source, transform, _budget=budget)
        except AffineBudgetExceeded as error:
            # Only the canonical source certificate survives an unfinished
            # transform proof. Never return unverified searched coordinates.
            reason = "TRANSFORM_PROOF_" + str(error)
            selected_cost, transform = baseline, _identity(width)
        else:
            inverse = selected.inverse_transform
    owner_mask = sum(1 << axis for axis in hardware.owner_axes)
    for axis, row in enumerate(transform):
        row_mask = sum(value << bit for bit, value in enumerate(row))
        if ((axis in hardware.owner_axes and row_mask != 1 << axis)
                or (axis not in hardware.owner_axes and row_mask & owner_mask)):
            raise ValueError("AFFINE_LAYOUT_OWNER_PROOF")
    return AffineLayoutPlan(selected, transform, inverse, hardware.owner_axes, axes[1], axes[2], axes[3],
                            baseline, selected_cost, count, reason, hardware.hardware_key)
