"""Bounded exact coordinate transforms and explicitly modeled physical layouts.

AffineCoordinates.compile_layout() constructs a checked change of coordinates.
The shared traversal catalog can lower compatible proposals through the native
layout ABI. Cost estimates remain models; native admission and comparable
execution evidence are required before automatic performance selection.
"""

from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
import json
from math import isfinite

from .affine_coordinates import AffineBudgetExceeded, AffineCoordinates, _Budget, _LeftMap, _PermutationMap, _binary_pack, _identity, _vector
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
        gather = type(linear) is _PermutationMap
        terms = len(linear.rows) if type(linear) is _LeftMap else ambient
        budget.charge(rank * rank + ambient * words + (ambient if gather else ambient * terms * (1 + words)))
        changed = _apply(transform, _vector(delta, rank, 2), 2)
        mask = _binary_pack(changed, budget)
        offsets = _vector(translation, ambient, 2)
        if gather:
            for index, offset, target in zip(linear.sources, offsets, rows, strict=True):
                if rows[index] ^ (offset << rank) != target ^ (((target & mask).bit_count() & 1) << rank):
                    raise ValueError("AFFINE_BASIS_ACTION_PROOF")
            deltas.append(changed)
            continue
        if len(linear) != ambient:
            raise ValueError("AFFINE_BASIS_ACTION_PROOF")
        for i, (offset, target) in enumerate(zip(offsets, rows, strict=True)):
            image = offset << rank
            entries = (linear.terms(i) if type(linear) is _LeftMap else
                       enumerate(_vector(linear[i], ambient, 2)))
            for index, coefficient in entries:
                if coefficient:
                    image ^= rows[index]
            if image != target ^ (((target & mask).bit_count() & 1) << rank):
                raise ValueError("AFFINE_BASIS_ACTION_PROOF")
        deltas.append(changed)
    return tuple(deltas)


def certify_affine_basis(source, transform, *, maximum_work=None, deadline=None, check=None, _budget=None):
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
        if type(linear) is _PermutationMap:
            budget.charge(len(source.origin) * (1 + width))
            image = linear.gather(source.origin)
            moved_basis = linear.gather(basis)
        elif type(linear) is _LeftMap:
            image = linear.apply(source.origin, prime, budget)
            budget.charge(len(linear) * len(linear.rows) * width)
            moved_basis = tuple(tuple(sum(a * basis[k][j] for k, a in linear.terms(i)) % prime
                                      for j in range(width)) for i in range(len(linear)))
        else:
            budget.charge(len(source.origin) ** 2)
            image = _apply(linear, source.origin, prime)
            moved_basis = _product(linear, basis, prime, budget)
        displacement = tuple((value + offset - origin) % prime
                             for value, offset, origin in zip(image, translation, source.origin))
        budget.charge(len(source.origin) * width)
        if (_apply(basis, delta, prime) != displacement
                or _product(basis, matrix, prime, budget) != moved_basis):
            raise ValueError("AFFINE_BASIS_ACTION_PROOF")
    budget.charge()
    return AffineBasisCoordinates(source, transform, inverse, basis, projection, maps, deltas)


@dataclass(frozen=True)
class AffineLayoutHardware:
    """Physical group sizes with optional caller-defined operation prices.

    Local axes are ordered by existing rank position after removing owner axes.
    Low ``word_bits`` select a bit in a word; the next ``lane_bits`` select a
    word in a tile. Remaining local axes select tiles. Owner axes stay fixed.
    """

    owner_axes: tuple = ()
    word_bits: int = 6
    # A grouped Pull warp reads 32 words. The independent active index uses
    # eight-word tiles and has no bearing on the source grouping here.
    lane_bits: int = 5
    tile_load_cost: float | None = None
    word_load_cost: float | None = None
    bit_shuffle_cost: float | None = None
    lane_shuffle_cost: float | None = None
    network_byte_cost: float | None = None
    peer_group_cost: float | None = None
    wire_bytes: int = 8
    hardware_key: str = "UNPRICED"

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
        if any(type(value) not in (int, float) or not isfinite(value) or value < 0 for value in costs if value is not None):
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

    total: float | None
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
    components = (tile_work, word_work, bit_work, lane_work, network, peer_work)
    prices = (hardware.tile_load_cost, hardware.word_load_cost, hardware.bit_shuffle_cost,
              hardware.lane_shuffle_cost, hardware.network_byte_cost, hardware.peer_group_cost)
    total = None
    if any(price is not None for price in prices):
        total = sum(value * price for value, price in zip(components, prices, strict=True) if price is not None)
        if not isfinite(total):
            raise ValueError("AFFINE_LAYOUT_COST_RANGE")
    return AffineLayoutCost(total, tile_work, word_work, bit_work, lane_work, network, peer_work,
                            len(tile_groups), len(word_groups), tuple(routes),
                            evidence="COST_MODEL_ONLY" if total is not None else "STRUCTURAL_COUNTS")


def _changed_masks(rows, masks, budget):
    budget.charge(len(rows) * len(masks))
    return tuple(sum(((row & mask).bit_count() & 1) << bit for bit, row in enumerate(rows)) for mask in masks)


def _difference_flag(masks, weights, owners, budget):
    """Weighted independent witnesses of source reuse, without a pair table.

    At any weight threshold, two masks of one owner are both present iff
    each has a path to the heaviest mask in the threshold star. Their
    difference is the XOR of the two spokes. The star thus has exactly
    the rank of *all* above-threshold pairs, including ties. Maximum-weight
    independent prefixes in this linear matroid give witnesses for every
    level of the flag. They need not minimize the total number of groups.
    """
    groups = {}
    for mask, weight in zip(masks, weights, strict=True):
        entries = groups.setdefault(mask & owners, {})
        entries[mask] = max(entries.get(mask, weight), weight)
    scores = {}
    for entries in groups.values():
        budget.charge(len(entries))
        center = min(entries, key=lambda m: (-entries[m], m))
        for mask, weight in entries.items():
            if mask != center:
                diff = mask ^ center
                scores[diff] = max(scores.get(diff, weight), weight)
    return scores


def _move_flag(masks, weights, owners, budget):
    """Maximize the weight of independent labeled displacements on low axes."""
    from math import fsum

    entries = {}
    for mask, weight in zip(masks, weights, strict=True):
        local = mask & ~owners
        if local:
            entries.setdefault(local, []).append(weight)
    budget.charge(len(masks))
    return {mask: fsum(values) for mask, values in entries.items()}


def _binary_flag_transform(width, targets, scores, budget):
    """Map an independent flag to the requested physical bit order.

    Use the original directions as columns. Residuals decide independence
    only. Complete a partial basis with unit vectors, and leave fixed axes
    unchanged. There is no restriction on the support of an inverse row.
    """
    pivots, chosen = {}, []
    local_mask = sum(1 << axis for axis in targets)
    if not targets or not scores:
        return _identity(width)
    for direction in sorted(scores, key=lambda d: (-scores[d], d)):
        budget.charge(1 + len(pivots))
        residual = direction & local_mask
        while residual:
            bit = residual & -residual
            if bit not in pivots:
                pivots[bit] = residual
                chosen.append(direction & local_mask)
                break
            residual ^= pivots[bit]
        if len(chosen) == len(targets):
            break
    chosen.extend(1 << bit for bit in targets if 1 << bit not in pivots)
    columns = [1 << bit for bit in range(width)]
    for axis, mask in zip(targets, chosen, strict=True):
        columns[axis] = mask
    inverse = tuple(tuple((col >> bit) & 1 for col in columns) for bit in range(width))
    return _inverse(inverse, 2, budget)


def _translation_proposals(masks, weights, hardware, axes, budget, strategy, owner_count):
    local, words, lanes, tiles = axes
    owner_mask = sum(1 << axis for axis in hardware.owner_axes)
    if strategy == "owner":
        # A V2 cyclic rank uses the low digits as its physical owner only
        # for world == 2**owner_count. Take the maximum-weight independent
        # local flag first, then complete with the remaining owner digits.
        if hardware.owner_axes or type(owner_count) is not int or not 0 < owner_count < len(local):
            raise ValueError("AFFINE_LAYOUT_OWNER_PROOF")
        targets = local[owner_count:] + local[:owner_count]
        yield "owner", _binary_flag_transform(len(local), targets, _move_flag(masks, weights, 0, budget), budget)
        return
    if strategy not in ("sources", "moves", "all"):
        raise ValueError("AFFINE_LAYOUT_STRATEGY")
    width = len(local) + len(hardware.owner_axes)
    if strategy in ("sources", "all"):
        scores = _difference_flag(masks, weights, owner_mask, budget)
        yield "sources", _binary_flag_transform(width, words + lanes + tiles, scores, budget)
    if strategy in ("moves", "all"):
        scores = _move_flag(masks, weights, owner_mask, budget)
        yield "moves", _binary_flag_transform(width, local, scores, budget)


@dataclass(frozen=True)
class AffineProgramCost:
    """Exact descriptor length predicted by the native generation ABI."""

    total: int
    mode: str


@dataclass(frozen=True)
class AffineOwnerCost:
    """Logical crossings over one expansion of the full coordinate box."""

    total: int
    exact: bool
    guaranteed_local_labels: int


@dataclass(frozen=True)
class AffineLayoutPlan:
    coordinates: object
    transform: tuple
    inverse_transform: tuple
    owner_axes: tuple
    word_axes: tuple
    lane_axes: tuple
    tile_axes: tuple
    baseline_cost: AffineLayoutCost | AffineProgramCost | AffineOwnerCost
    selected_cost: AffineLayoutCost | AffineProgramCost | AffineOwnerCost
    candidate_count: int
    search_stop_reason: str
    hardware_key: str
    execution_status: str = "HOST_CERTIFICATE_ONLY"
    native_lowering: str = "PENDING_EXPLICIT_LAYOUT_ABI"
    measured_speed_status: str = "UNVERIFIED"

    def native_request(self, canonical_certificate, *, cyclic_owner_world=None, interval_owner_world=None,
                       deadline=None, check=None, matrix_bridge=None):
        """Bind an explicit layout to the current native canonical hull ABI.

        Native must independently recompute this digest and prove Q/ownership.
        A factored matrix also needs its proved physical projection and
        reconstruction. Bind those to the same canonical source via the bridge.
        """
        changed = self.coordinates
        source = changed.source if isinstance(changed, AffineBasisCoordinates) else changed
        if not isinstance(source, AffineCoordinates):
            raise ValueError("AFFINE_LAYOUT_NATIVE_SOURCE_UNAVAILABLE")
        if matrix_bridge is None:
            if (source.adapter_kind not in ("matrix-left-gx", "cyclic-complete-local-tables", "permutation-symbols")
                    or source.matrix_structure is not None):
                raise ValueError("AFFINE_LAYOUT_NATIVE_SOURCE_UNAVAILABLE")
        elif (matrix_bridge.coordinates is not source or source.adapter_kind != "matrix-structural"
              or source.matrix_structure is None):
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

        if matrix_bridge is not None:
            physical = matrix_bridge.certificate()
            expected.update(matrix_structure=physical["matrix_structure"],
                            device_metadata_words=len(matrix_bridge.device_metadata))
        try:
            certificate = encode(canonical_certificate)
        except (TypeError, ValueError) as error:
            raise ValueError("AFFINE_LAYOUT_CANONICAL_BINDING") from error
        # Comparing serialized types also rejects True in place of integer1.
        if type(canonical_certificate) is not dict or certificate != encode(expected):
            raise ValueError("AFFINE_LAYOUT_CANONICAL_BINDING")
        proved = certify_affine_basis(source, self.transform, deadline=deadline, check=check)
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
        ownership = _layout_ownership(owners, cyclic_owner_world, interval_owner_world)
        request = encode(dict(
            **ownership, prime=source.prime, r=width, transform=proved.transform,
            inverse_transform=proved.inverse_transform, owner_axes=owners,
            canonical_digest=sha256(certificate.encode("ascii")).hexdigest(),
        ))
        if len(request.encode("ascii")) > 24 << 10:
            raise ValueError("AFFINE_LAYOUT_NATIVE_REQUEST_LIMIT")
        return request


def _layout_ownership(axes, cyclic_owner_world, interval_owner_world=None):
    if interval_owner_world is not None:
        if (cyclic_owner_world is not None or axes or type(interval_owner_world) is not int
                or not 2 <= interval_owner_world <= 128):
            raise ValueError("AFFINE_LAYOUT_OWNER_PROOF")
        return dict(schema=3, owner_mode="interval_rank", owner_world=interval_owner_world)
    if cyclic_owner_world is None:
        return {"schema": 1}
    if type(cyclic_owner_world) is not int or not 2 <= cyclic_owner_world <= 128 or axes:
        raise ValueError("AFFINE_LAYOUT_OWNER_PROOF")
    return dict(schema=2, owner_mode="cyclic_rank", owner_world=cyclic_owner_world)


def native_layout_certificate(canonical, changed, request, world):
    """Build the expected native proof at both planning and receipt verification.

    V1 keeps the original owner digits. V2 reassigns the *transformed* rank
    by remainder and quotient. V3 uses balanced contiguous intervals in
    the transformed rank. In both cases Q can change the owner.
    """
    def encode(value):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)

    width, prime = len(canonical["basis"]), canonical["prime"]
    if type(world) is not int or not 1 <= world <= 128:
        raise ValueError("AFFINE_LAYOUT_OWNER_PROOF")
    if request.get("schema") == 3:
        axes = []
        ownership = _layout_ownership(axes, None, world)
        status = "NATIVE_INTERVAL_LAYOUT_V3"
    elif request.get("schema") == 2:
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


def verifies_layout_program(certificate, request_digest, world, adapter):
    """Replay the exact algebra when there is no canonical kernel to measure.

    The native worker binds the canonical hull to the physical graph. Rebuild
    its complete expected transformed receipt, including the inverse, basis,
    projection, every original label, and ownership. No sampled edges.
    """
    from types import SimpleNamespace
    from .affine_coordinates import _prime

    def encode(value):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)

    try:
        proof = certificate["layout"]
        canonical = proof["canonical"]
        names = {"matrix": "matrix-left-gx", "matrix-structural": "matrix-structural",
                 "cyclic": "cyclic-complete-local-tables", "permutation": "permutation-symbols"}
        if canonical["adapter"] != names[adapter] or "layout" in canonical:
            return False
        budget = _Budget(None, None, None)
        prime = _prime(canonical["prime"], budget)
        width, ambient = len(canonical["basis"]), len(canonical["origin"])
        if (not 1 <= width <= 63 or len(certificate["basis"]) != width
                or type(canonical["domain"]) is not int or canonical["domain"] != prime ** width):
            return False
        ownership = _layout_ownership(proof["owner_axes"], world if proof["schema"] == 2 else None,
                                      world if proof["schema"] == 3 else None)
        request = dict(ownership,
                       prime=prime, r=width, transform=proof["transform"], inverse_transform=proof["inverse_transform"],
                       owner_axes=proof["owner_axes"], canonical_digest=proof["canonical_digest"])
        if sha256(encode(request).encode("ascii")).hexdigest() != request_digest:
            return False
        q = tuple(_vector(row, width, prime) for row in proof["transform"])
        if len(q) != width:
            return False
        inverse = _inverse(q, prime, budget)
        _vector(canonical["origin"], ambient, prime)
        basis = tuple(zip(*(_vector(row, ambient, prime) for row in canonical["basis"])))
        pivots = canonical["pivot_columns"]
        if (len(pivots) != width or any(type(i) is not int or not 0 <= i < ambient for i in pivots)
                or tuple(basis[i] for i in pivots) != _identity(width)):
            return False
        projection = tuple(tuple(int(i == j) for j in range(ambient)) for i in pivots)
        identity = _identity(width)
        # The program descriptions already validate field entries and shapes.
        def transform(matrix):
            rows = tuple(map(tuple, matrix))
            if rows == identity:
                return identity
            return _product(_product(q, rows, prime, budget), inverse, prime, budget)

        changed = SimpleNamespace(
            transform=q, inverse_transform=inverse,
            B=_product(basis, inverse, prime, budget), P=_product(q, projection, prime, budget),
            M=tuple(transform(matrix) for matrix in canonical["move_linear"]),
            c=tuple(_apply(q, delta, prime) for delta in canonical["move_deltas"]),
        )
        expected = native_layout_certificate(canonical, changed, request, world)
        if adapter == "matrix-structural":
            expected["device_metadata_words"] += width * width
        return encode(expected) == encode(certificate)
    except (KeyError, TypeError, ValueError, IndexError):
        return False


def legacy_layout_work(source):
    """Exact pre-resource-ABI AffineRank::with_layout cost, including its identity shortcut."""
    width = len(source.basis)
    identity = _identity(width)
    active = sum(move != identity for move in source.M)
    return width ** 2 * (2 * width * (1 + active) + len(source.origin) + len(source.M))


@dataclass(frozen=True)
class TriangularOrbitCodec:
    """Projection onto translation pivots of a certified partial orbit."""

    prime: int
    transform: tuple
    inverse: tuple
    witnesses: tuple
    maps: tuple
    shifts: tuple

    @cached_property
    def projected_actions(self):
        """Prove P M = A P separately for every labelled map.

        A nonzero coefficient on an omitted digit requires the lift
        fallback unless another proof establishes its elimination.
        """
        axes = tuple(i for i, _ in self.witnesses)
        omitted = set(range(len(self.transform))).difference(axes)
        return tuple(
            None if any(matrix[i][j] for i in axes for j in omitted)
            else (tuple(tuple(matrix[i][j] for j in axes) for i in axes),
                  tuple(shift[i] for i in axes))
            for matrix, shift in zip(self.maps, self.shifts, strict=True))

    @property
    def domain(self):
        return self.prime ** len(self.witnesses)

    def _project(self, y):
        return sum(y[axis] * self.prime ** i for i, (axis, _) in enumerate(self.witnesses))

    @cached_property
    def complete_axes(self):
        # A full set of pivots makes projection a permutation even if the
        # triangular flag differs from the original coordinate ordering.
        axes = tuple(i for i, _ in self.witnesses)
        if len(axes) != len(self.transform):
            return None
        if sorted(axes) != list(range(len(axes))):
            raise ValueError("INVALID_ORBIT_PIVOTS")
        return axes

    def unproject(self, digits):
        axes = self.complete_axes
        if axes is None:
            raise ValueError("INCOMPLETE_ORBIT_PIVOTS")
        y = [0] * len(axes)
        for axis, digit in zip(axes, digits, strict=True):
            y[axis] = digit
        return tuple(y)

    def _lift(self, rank):
        if type(rank) is not int or not 0 <= rank < self.domain:
            raise ValueError("ORBIT_RANK_OUT_OF_RANGE")
        p = self.prime
        if self.complete_axes is not None:
            digits = []
            for _ in self.complete_axes:
                rank, digit = divmod(rank, p)
                digits.append(digit)
            return self.unproject(digits)
        prefix = _identity(len(self.transform) + 1)
        budget = _Budget(None, None, None)
        for axis, word in self.witnesses:
            rank, digit = divmod(rank, p)
            # Later factors fix all earlier digits of zero. The current
            # factor adds its pivot, unchanged by the unit diagonal of
            # the prefix. Solve one field equation, without enumeration.
            exponent = (digit - prefix[axis][-1]) * pow(word[axis][-1], -1, p) % p
            while exponent:
                if exponent & 1:
                    prefix = _product(prefix, word, p, budget)
                exponent >>= 1
                if exponent:
                    word = _product(word, word, p, budget)
        return tuple(row[-1] for row in prefix[:-1])

    def encode(self, digits):
        x = _vector(digits, len(self.transform), self.prime)
        y = _apply(self.transform, x, self.prime)
        rank = self._project(y)
        if self.complete_axes is None and self._lift(rank) != y:
            raise ValueError("OUTSIDE_CERTIFIED_ORBIT")
        return rank

    def decode(self, rank):
        return _apply(self.inverse, self._lift(rank), self.prime)

    def step(self, rank, generator):
        if type(generator) is not int or not 0 <= generator < len(self.maps):
            raise ValueError("UNKNOWN_GENERATOR")
        action = self.projected_actions[generator]
        if action is not None:
            if type(rank) is not int or not 0 <= rank < self.domain:
                raise ValueError("ORBIT_RANK_OUT_OF_RANGE")
            matrix, bias = action
            digits = []
            for _ in self.witnesses:
                rank, x = divmod(rank, self.prime)
                digits.append(x)
            image = _apply(matrix, digits, self.prime)
            return sum(((x+b) % self.prime) * self.prime ** i
                       for i, (x, b) in enumerate(zip(image, bias, strict=True)))
        y = _apply(self.maps[generator], self._lift(rank), self.prime)
        return self._project(tuple((a+b) % self.prime for a, b in zip(y, self.shifts[generator])))


def _invariant_pivot_chart(codec, order, budget):
    """Find a closed quotient while preserving the orbit digit decoder."""
    if all(action is not None for action in codec.projected_actions):
        return codec
    # First try the cheaper triangular shear. Keep a successful certificate
    # even if a different choice of free variables would not extend.
    direct = _pivot_shear(codec, order, budget, triangular=True)
    if direct is not None:
        return direct

    # The displacement columns of the stabilizer witnesses have distinct
    # leading pivots. Complete them with omitted unit columns. In this frame
    # every witness sends zero to exactly its own unit vector. A pivot row
    # may now absorb ANY omitted digit without changing any witness shift.
    n, p = len(order), codec.prime
    columns = list(_identity(n))
    for i, word in codec.witnesses:
        columns[i] = tuple(row[-1] for row in word[:-1])
    inv = tuple(zip(*columns))
    q = _inverse(inv, p, budget)
    frame = _conjugate_chart(codec, q, inv, budget)
    return _pivot_shear(frame, order, budget, triangular=False) or codec


def _pivot_shear(codec, order, budget, *, triangular):
    """Require each pivot row times (M_g-I) to lie in the span of
    earlier projection rows. Their pivot columns form the identity.
    Failure to extend one prefix does not exclude other projections.
    """
    p, n = codec.prime, len(order)
    axes = {i for i, _ in codec.witnesses}
    identity = _identity(n)
    rows = list(identity)
    omitted = [] if triangular else [j for j in order if j not in axes]
    fixed = []
    for i in order:
        if i not in axes:
            if triangular:
                omitted.append(i)
            continue
        system = {}
        # In the general frame also eliminate the current and later
        # pivot columns. Otherwise a closed projection could still break
        # the unit diagonal required by the sequential lift.
        constraints = omitted if triangular else [j for j in order if j not in fixed]
        for matrix in codec.maps:
            # For each constrained column j, residual of row k is
            # M[k,j] - I[k,j] - sum_h M[k,h] P[h,j].
            for j in constraints:
                budget.charge((len(omitted)+1)*(len(fixed)+1))
                def coefficient(k):
                    return (matrix[k][j] - int(k == j)
                            - sum(matrix[k][h]*rows[h][j] for h in fixed)) % p
                eq = [coefficient(k) for k in omitted] + [(-coefficient(i)) % p]
                for col in range(len(omitted)):
                    if not eq[col]:
                        continue
                    budget.charge(len(eq))
                    if col not in system:
                        inv = pow(eq[col], -1, p)
                        system[col] = tuple(x*inv % p for x in eq)
                        break
                    factor = eq[col]
                    eq = [(a-factor*b) % p for a, b in zip(eq, system[col])]
                else:
                    if eq[-1]:
                        return None
        row = list(identity[i])
        for col in sorted(system, reverse=True):
            eq = system[col]
            row[omitted[col]] = (eq[-1] - sum(a*row[k] for a, k in zip(eq, omitted))) % p
        rows[i] = tuple(row)
        fixed.append(i)

    # Q=I+C with C supported only on pivot x nonpivot, hence C^2=0.
    q = tuple(rows)
    inv = tuple(tuple((2*a-b) % p for a, b in zip(unit, row))
                for unit, row in zip(identity, q))
    result = _conjugate_chart(codec, q, inv, budget)
    # Verify the induced action and the witness shifts in the final chart.
    # Products and inverses of lower unitriangular maps preserve this flag.
    for action in result.projected_actions:
        if action is None:
            return None
        for j, row in enumerate(action[0]):
            if row[j] != 1 or any(row[j+1:]):
                return None
    for j, (axis, word) in enumerate(result.witnesses):
        if not word[axis][-1] or any(word[k][-1] for k in fixed[:j]):
            return None
    return result


def _conjugate_chart(codec, q, inv, budget):
    n, p = len(q), codec.prime
    def mul(a, b):
        return _product(a, b, p, budget)

    def homogeneous(m):
        return tuple((*row, 0) for row in m) + ((0,)*n + (1,),)

    left, right = homogeneous(q), homogeneous(inv)
    return TriangularOrbitCodec(
        p, mul(q, codec.transform), mul(codec.inverse, inv),
        tuple((i, mul(mul(left, word), right)) for i, word in codec.witnesses),
        tuple(mul(mul(q, m), inv) for m in codec.maps),
        tuple(_apply(q, c, p) for c in codec.shifts))


def compile_partial_orbit(certificate, *, deadline=None, check=None):
    """Return a compact digit codec only when strict compression is proved."""
    output = []
    triangular_orbit_size(certificate, deadline=deadline, check=check, _codecs=output)
    return output[0] if output else None


def triangular_orbit_size(certificate, *, deadline=None, check=None, _codecs=None, _include_full=False):
    """Exact zero-orbit size for a certified simultaneously unitriangular action.

    In triangular order the stabilizer of the zero suffix translates
    its next digit. A nonzero translation reaches the whole prime field.
    Finding such a word for every suffix proves transitivity inductively.
    Otherwise close the stabilizer chain before reporting a smaller orbit.
    """
    if not isinstance(certificate, dict) or certificate.get("domain_kind") != "invariant-affine-hull":
        return None
    p = certificate["prime"]
    maps, shifts = certificate["move_linear"], certificate["move_deltas"]
    if not shifts or len(shifts) != len(maps):
        return None
    n = len(shifts[0])
    if not n or certificate["domain"] != p ** n:
        return None
    if certificate.get("full_reachable_orbit_certified") is True:
        return certificate["domain"]
    budget = _Budget(None, deadline, check)
    # Prefer the cheap permutation proof when the flag is visible.
    # A dependency cycle in this basis does not rule out a common flag.
    def visible_order():
        needed = [set() for _ in range(n)]
        for matrix in maps:
            budget.charge(n*n)
            for i, row in enumerate(matrix):
                if row[i] != 1:
                    return None
                needed[i].update(j for j, x in enumerate(row) if x and j != i)
        order = []
        while len(order) < n:
            budget.charge(n*n)
            layer = [i for i in range(n) if i not in order and not needed[i].difference(order)]
            if not layer:
                return None
            order.extend(layer)
        return order

    change = inverse = None
    order = visible_order()
    if order is None:
        from types import SimpleNamespace

        action = SimpleNamespace(prime=p, M=maps, basis=range(n))
        try:
            change = _common_unitriangular(action, range(n), budget)
        except ValueError as error:
            if str(error) != "NO_COMMON_LOCAL_UNITRIANGULAR_FLAG":
                raise
            return None
        inverse = _inverse(change, p, budget)
        # y=Qx fixes zero. Each labelled affine generator becomes
        # (Q M Q^-1, Q c), preserving every word and orbit cardinality.
        maps = tuple(_product(_product(change, m, p, budget), inverse, p, budget) for m in maps)
        budget.charge(len(shifts)*n*n)
        shifts = tuple(_apply(change, c, p) for c in shifts)
        order = visible_order()
        if order is None:
            return None

    def mul(a, b):
        return _product(a, b, p, budget)

    def prepend(base, power, word):
        while power:
            if power & 1:
                word = mul(base, word)
            power >>= 1
            if power:
                base = mul(base, base)
        return word

    words = {}
    queue = []
    def insert(word):
        for axis in order:
            x = word[axis][-1]
            if not x:
                continue
            if axis not in words:
                words[axis] = word
                queue.append(word)
                return
            # Left-compose by positive powers of an existing witness.
            # Both words fix the previous zero digits.
            base = words[axis]
            power = (-x * pow(base[axis][-1], -1, p)) % p
            word = prepend(base, power, word)

    def generators():
        for m, c in zip(maps, shifts, strict=True):
            budget.charge(n*n)
            yield tuple(tuple(row) + (x,) for row, x in zip(m, c, strict=True)) + ((0,)*n + (1,),)

    def full():
        if _include_full and _codecs is not None:
            _codecs.append(TriangularOrbitCodec(
                p, change or _identity(n), inverse or _identity(n),
                tuple((i, words[i]) for i in order),
                tuple(tuple(map(tuple, m)) for m in maps), tuple(map(tuple, shifts))))
        return certificate["domain"]

    for g in generators():
        insert(g)
        if len(words) == n:
            return full()
    # At most n successful insertions. Commute each new pivot with
    # each generator. Finite invertible actions have positive-word inverses.
    for h in queue:
        # A p-th power fixes its pivot but can move a later digit.
        # (I+N)^p = I+N^p, and N^(n+1) = 0 on homogeneous coordinates.
        if p <= n:
            insert(prepend(h, p-1, h))
            if len(words) == n:
                return full()
        for g in generators():
            gh, hg = mul(g, h), mul(h, g)
            if gh != hg:
                insert(mul(gh, _inverse(hg, p, budget)))
                if len(words) == n:
                    return full()
    # Missing translation pivots give only a lower bound so far.
    # Complete a subgroup chain for the homogeneous matrices. In
    # (constant, *order) coordinates they are lower unitriangular.
    # Read strict entries by column, then down the column. Once earlier
    # columns vanish below the diagonal, left row additions preserve
    # them. The next entry therefore adds on the prefix stabilizer.
    axes = (n, *order)
    positions = [(row, col) for j, col in enumerate(axes) for row in axes[j+1:]]
    pivots = {}
    pending = []

    def strip(word):
        budget.charge(len(positions))
        for row, col in positions:
            x = word[row][col]
            if not x:
                continue
            key = row, col
            if key not in pivots:
                pivots[key] = word
                pending.append(word)
                return
            base = pivots[key]
            word = prepend(base, (-x * pow(base[row][col], -1, p)) % p, word)

    for g in generators():
        strip(g)
    # Process every pair once, including pivots inserted during closure.
    # A pivot's p-th power and its commutator with any later pivot
    # start strictly after it. Successful stripping expresses each as
    # a product in that tail. Thus by descending induction each pivot
    # normalizes the finite tail and extends it by exactly p cosets.
    for index, h in enumerate(pending):
        if p <= n:
            strip(prepend(h, p-1, h))
        for j in range(index):
            g = pending[j]
            gh, hg = mul(g, h), mul(h, g)
            if gh != hg:
                strip(mul(gh, _inverse(hg, p, budget)))
    # The tail after the constant column fixes zero, and no nonzero
    # leading exponent in that column can fix it. Orbit-stabilizer
    # cancels every linear pivot. No traversal distance is inferred.
    size = p ** sum(col == n for _, col in pivots)
    if _codecs is not None and (_include_full or size < certificate["domain"]):
        if change is None:
            change = inverse = _identity(n)
        witnesses = tuple((i, pivots[i, n]) for i in order if (i, n) in pivots)
        codec = TriangularOrbitCodec(
            p, change, inverse, witnesses,
            tuple(tuple(map(tuple, m)) for m in maps), tuple(map(tuple, shifts)))
        _codecs.append(_invariant_pivot_chart(codec, order, budget))
    return size


def _common_unitriangular(source, local, budget, *, quotient_digits=0, block_form=False, transpose=False):
    """Find a common upper unitriangular basis of the local linear blocks.

    V[0] is the local space. V[k+1] = sum_g (M_g - I) V[k] descends.
    A simultaneous strict upper form for the differences forces this
    chain to reach zero. Conversely, ordering a basis deepest first
    makes every difference strictly upper triangular. No commutativity
    is required. Bias and owner couplings are transformed in full later.

    For a quotient, take shallow layers first instead. Each difference
    sends a vector strictly deeper, so every prefix of these coordinates
    evolves independently of the suffix. Stop once the requested prefix
    is available, even if a nonzero stable subspace remains.

    In block form keep that stable space W first. Every common
    unitriangular quotient kills W: a product of enough differences
    vanishes on the quotient, while their images still span W.
    Thus V/W is maximal. The action on W is unrestricted.
    """
    p, n = source.prime, len(local)
    space = dict(enumerate(_identity(n)))
    # Pivots of a subspace are a subset of the containing space's
    # pivots. Keep each pivot's deepest representative, in O(n^2) space.
    columns = []
    stable = 0
    while space:
        reduced = {}
        for matrix in source.M:
            budget.charge(n * n)
            delta = tuple(tuple((matrix[i][j] - int(i == j)) % p for j in local) for i in local)
            if transpose:
                delta = tuple(zip(*delta))
            if not any(map(any, delta)):
                continue
            for vector in space.values():
                budget.charge(n * (n + len(reduced)))
                row = _apply(delta, vector, p)
                for pivot, basis in reduced.items():
                    if row[pivot]:
                        row = tuple((a - row[pivot] * b) % p for a, b in zip(row, basis))
                k = next((i for i, x in enumerate(row) if x), None)
                if k is None:
                    continue
                if len(reduced) + 1 == len(space):
                    if not block_form or quotient_digits or not columns:
                        raise ValueError("NO_COMMON_LOCAL_UNITRIANGULAR_FLAG")
                    # Equal dimensions plus containment prove equality.
                    # Use the canonical RREF already computed for space.
                    stable = len(space)
                    columns[:0] = [space[k] for k in sorted(space)]
                    break
                budget.charge(n * (1 + len(reduced)))
                scale = pow(row[k], -1, p)
                row = tuple(x * scale % p for x in row)
                for pivot, basis in reduced.items():
                    if basis[k]:
                        reduced[pivot] = tuple((a - basis[k] * b) % p for a, b in zip(basis, row))
                reduced[k] = row
            if stable:
                break
        if stable:
            break
        layer = [space[k] for k in sorted(space.keys() - reduced.keys())]
        if quotient_digits:
            columns.extend(layer)
            if len(columns) >= quotient_digits:
                columns.extend(reduced[k] for k in sorted(reduced))
                break
        else:
            columns[:0] = layer
        space = reduced
    width = len(source.basis)
    full = list(_identity(width))
    for axis, vector in zip(local, columns, strict=True):
        column = [0] * width
        for i, x in zip(local, vector, strict=True):
            column[i] = x
        full[axis] = tuple(column)
    # The columns stored as rows already give Q^-T for the dual
    # action. Avoid two cancelling matrix inversions.
    change = tuple(full) if transpose else _inverse(tuple(zip(*full)), p, budget)
    return (change, stable) if block_form else change


def compile_delta_layout(source, hardware, *, program, maximum_work=None, deadline=None, check=None,
                         strategy="image"):
    """Compress the row program of u' = Q M Q^-1 u + Q c.

    For D = M-I, every changed direction is in the image of D. A basis
    containing its image basis makes a rank-one action write one local row.
    Keep the owner digits fixed, including for moves crossing owner boundaries.
    Project *all* columns, since a local change can depend on an owner digit.
    In the sparse prime decoder, the bias also contributes one pair per
    nonzero digit, including over GF(2). The bias objective incorporates
    these directions. The dual objective instead uses independent rows of D
    as covectors. None of these ordering objectives ranks GPU time.
    """
    if strategy not in ("image", "bias", "dual", "flag", "dual_flag"):
        raise ValueError("AFFINE_LAYOUT_STRATEGY")
    width, prime = len(source.basis), source.prime
    if not isinstance(hardware, AffineLayoutHardware):
        raise ValueError("AFFINE_LAYOUT_HARDWARE")
    local, words, lanes, tiles = hardware.axes(width)
    identity = _identity(width)
    active = sum(move != identity for move in source.M)
    include_bias = strategy == "bias" or prime != 2 and strategy == "image"
    if (not active and not include_bias) or len(local) < 2:
        raise ValueError("NO_NONIDENTITY_MODEL_PROPOSAL")
    budget = _Budget(maximum_work, deadline, check)

    def cost(coordinates):
        budget.charge(width * width * len(source.M))
        value = program(dict(prime=prime, basis=tuple(zip(*coordinates.B)),
                             move_linear=coordinates.M, move_deltas=coordinates.c))
        if value is None:
            raise ValueError("AFFINE_LAYOUT_DELTA_PROGRAM_UNAVAILABLE")
        return AffineProgramCost(value["program_words"], value["mode"])

    baseline = cost(source)
    if strategy in ("flag", "dual_flag"):
        dual = strategy == "dual_flag"
        transform, stable = _common_unitriangular(source, local, budget, block_form=True, transpose=dual)
        # Q M^T Q^-1 = H implies Q^-T M Q^T = H^T. The annihilator
        # of the stable dual space is invariant for the local linear action.
        if transform == identity:
            raise ValueError("NO_NONIDENTITY_MODEL_PROPOSAL")
        changed = certify_affine_basis(source, transform, _budget=budget)
        if any((matrix[j][i] if dual else matrix[i][j]) != int(i == j)
               for matrix in changed.M for i in local[stable:] for j in local if i >= j):
            raise ValueError("AFFINE_LAYOUT_FLAG_PROOF")
        return AffineLayoutPlan(changed, transform, changed.inverse_transform, hardware.owner_axes,
                                words, lanes, tiles, baseline, cost(changed), 2,
                                (f"UNITRIANGULAR_SUBSPACE_DIM_{len(local)-stable}" if dual else
                                 "COMMON_LOCAL_UNITRIANGULAR" if not stable else
                                 f"UNITRIANGULAR_QUOTIENT_STABLE_DIM_{stable}"), hardware.hardware_key)
    # Count one vote per direction per label. Repeated columns of a single
    # rank-one generator all span the same line, even over an odd field.
    votes = {}
    for matrix, bias in zip(source.M, source.c, strict=True):
        budget.charge(width * (width + 1))
        if strategy == "dual":
            matrix = tuple(zip(*matrix))
        directions = {}
        for j in range(width + int(include_bias)):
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
    for ray in sorted(votes, key=lambda v: (-votes[v], v)):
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
    transform = tuple(columns) if strategy == "dual" else _inverse(tuple(zip(*columns)), prime, budget)
    changed = certify_affine_basis(source, transform, _budget=budget)
    proposed = cost(changed)
    stop = {"image": "IMAGE_BASIS", "bias": "BIAS_IMAGE_BASIS", "dual": "DUAL_BASIS"}
    return AffineLayoutPlan(changed, transform, changed.inverse_transform, hardware.owner_axes,
                            words, lanes, tiles, baseline, proposed, 2, stop[strategy], hardware.hardware_key)


def compile_affine_layout(source, hardware, *, generator_weights=None, maximum_candidates=None,
                          maximum_row_weight=None, maximum_work=None, deadline=None, check=None,
                          strategy="all", owner_count=None):
    """Construct an independent flag for the requested operation.

    The runtime asks for each structural objective separately. A host caller
    may supply explicit prices and choose between them here. Unpriced totals
    are absent. Equality of generator weights represents one use of each
    original label, including repeated and zero translations.
    """
    width = len(source.basis)
    identity = _identity(width)
    if source.prime != 2 or any(matrix != identity for matrix in source.M):
        raise ValueError("AFFINE_LAYOUT_BINARY_TRANSLATIONS_REQUIRED")
    if not isinstance(hardware, AffineLayoutHardware):
        raise ValueError("AFFINE_LAYOUT_HARDWARE")
    for value in (maximum_candidates, maximum_row_weight):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError("AFFINE_LAYOUT_SEARCH_BUDGET")
    axes = hardware.axes(width)
    weights = (1,) * len(source.labels) if generator_weights is None else tuple(generator_weights)
    if (len(weights) != len(source.labels)
            or any(type(weight) not in (int, float) or not isfinite(weight) or weight < 0 for weight in weights)
            or not isfinite(sum(weights))):
        raise ValueError("AFFINE_LAYOUT_GENERATOR_WEIGHTS")
    budget = _Budget(maximum_work, deadline, check)
    masks = tuple(sum(value << bit for bit, value in enumerate(delta)) for delta in source.c)
    baseline = _cost(masks, weights, hardware, axes, budget)
    seen = {identity}
    transforms = []
    reason = "FLAG_COMPLETE"
    if maximum_candidates == 1:
        reason = "CANDIDATE_LIMIT"
    else:
        try:
            for name, change in _translation_proposals(masks, weights, hardware, axes, budget, strategy, owner_count):
                if change in seen:
                    continue
                if maximum_row_weight is not None and any(sum(row) > maximum_row_weight for row in change):
                    reason = "ROW_WEIGHT_LIMIT"
                    continue
                if maximum_candidates is not None and len(seen) >= maximum_candidates:
                    reason = "CANDIDATE_LIMIT"
                    break
                seen.add(change)
                rows = tuple(sum(b << j for j, b in enumerate(row)) for row in change)
                cost = _cost(_changed_masks(rows, masks, budget), weights, hardware, axes, budget)
                transforms.append((change, cost))
        except AffineBudgetExceeded as error:
            reason = str(error)
    if not transforms:
        transform, selected_cost = identity, baseline
    elif strategy != "all":
        # A single unpriced proposal is a measurement candidate, even if
        # its descriptor would lose under someone else's cost model.
        transform, selected_cost = transforms[0]
    elif baseline.total is not None:
        transform, selected_cost = min([(identity, baseline), *transforms], key=lambda x: x[1].total)
    else:
        # Legacy host API returns one example. The automatic catalog
        # requests each construction and keeps canonical independently.
        transform, selected_cost = min([(identity, baseline), *transforms],
                                       key=lambda x: (x[1].distinct_source_tiles, x[1].distinct_source_words))
    selected, inverse = source, identity
    if transform != identity:
        try:
            selected = certify_affine_basis(source, transform, _budget=budget)
        except AffineBudgetExceeded as error:
            reason = "TRANSFORM_PROOF_" + str(error)
            selected_cost, transform = baseline, identity
        else:
            inverse = selected.inverse_transform
    owners = hardware.owner_axes
    for axis, row in enumerate(transform):
        if ((axis in owners and row != identity[axis])
                or (axis not in owners and any(row[owner] for owner in owners))):
            raise ValueError("AFFINE_LAYOUT_OWNER_PROOF")
    return AffineLayoutPlan(selected, transform, inverse, owners, axes[1], axes[2], axes[3],
                            baseline, selected_cost, len(seen), reason, hardware.hardware_key)


@dataclass(frozen=True)
class ProjectedOrbitGraph:
    """A labelled graph isomorphism restricted to the reachable component."""
    source_digest: str
    graph: object
    coordinates: object
    orbit: TriangularOrbitCodec
    synchronized: dict | None = None

    def compose_synchronized(self, proof):
        if self.synchronized is not None or proof["native_graph_sha256"] != self.source_digest:
            raise ValueError("ORBIT_SOURCE_MISMATCH")
        return ProjectedOrbitGraph(proof["original_graph_sha256"], self.graph,
                                   self.coordinates, self.orbit, proof)

    def encode(self, state):
        if self.synchronized is not None:
            from .synchronized_coordinates import restore_synchronized
            proof = self.synchronized
            reduced = [state[i] for i in proof["representative_positions"]]
            if restore_synchronized(reduced, proof) != list(state):
                raise ValueError("INVALID_SYNCHRONIZED_STATE")
            state = reduced
        source = self.coordinates.encode_digits(state)
        if self.orbit.complete_axes is not None:
            y = _apply(self.orbit.transform, source, self.orbit.prime)
            return [y[i] for i in self.orbit.complete_axes] + [1]
        rank = self.orbit.encode(source)
        digits = []
        for _ in self.orbit.witnesses:
            rank, digit = divmod(rank, self.orbit.prime)
            digits.append(digit)
        return digits + [1]

    def decode(self, state):
        width = len(self.orbit.witnesses)
        p = self.orbit.prime
        digits = _vector(state, width + 1, p)
        if digits[-1] != 1:
            raise ValueError("ORBIT_HOMOGENEOUS_COORDINATE")
        if self.orbit.complete_axes is not None:
            source = _apply(self.orbit.inverse, self.orbit.unproject(digits[:-1]), p)
        else:
            rank = sum(x * p**i for i, x in enumerate(digits[:-1]))
            source = self.orbit.decode(rank)
        row = list(self.coordinates.decode_digits(source))
        if self.synchronized is not None:
            from .synchronized_coordinates import restore_synchronized
            return restore_synchronized(row, self.synchronized)
        return row


def _permutation_orbit_prime(graph, budget):
    """Necessary characteristic for a nontrivial unitriangular orbit.

    A homogeneous unitriangular matrix in characteristic p has p-power
    order. Every cycle of every label must therefore rotate its seed
    word with p-power period. The first nonconstant word fixes p.
    This rejects only this representation, never the original action.
    """
    seed = graph.start
    prime = None
    for move in graph.action["generators"]:
        budget.charge(len(move))
        seen = bytearray(len(move))
        for i in range(len(move)):
            if seen[i]:
                continue
            word = []
            while not seen[i]:
                seen[i] = 1
                word.append(seed[i])
                i = move[i]
            n = len(word)
            if n == 1:
                continue
            if prime is None:
                # The prefix function gives the least cyclic period,
                # including words with a proper repeated motif.
                border = [0] * n
                for j in range(1, n):
                    k = border[j-1]
                    while k and word[j] != word[k]:
                        k = border[k-1]
                    border[j] = k + int(word[j] == word[k])
                period = n - border[-1]
                if n % period:
                    period = n
                if period == 1:
                    continue
                prime = 2
                while prime * prime <= period and period % prime:
                    prime += 1
                if period % prime:
                    prime = period
            step = 1
            while n % (step * prime) == 0:
                step *= prime
            if step < n and any(x != word[(j+step) % n] for j, x in enumerate(word)):
                return None
    if prime is not None and not _compatible_position_orbits(graph, prime, budget):
        return None
    return prime


def _compatible_position_orbits(graph, prime, budget):
    """Necessary condition on the joint action, including repeated symbols.

    On each transitive position component identify positions whose values
    agree in every reachable state. These classes are permuted transitively
    and have equal size. The kernel of the state action fixes every class.
    Thus a unitriangular state action induces a p-group on the classes and
    their number is a p-power. The p-free part of the component size must
    divide each seed multiplicity, since each symbol is a union of classes.
    No enumeration of states or construction of the classes is needed.
    """
    from collections import Counter

    moves = graph.action["generators"]
    seed = graph.start
    seen = bytearray(len(seed))
    for start in range(len(seed)):
        if seen[start]:
            continue
        seen[start] = 1
        stack = [start]
        counts = Counter()
        size = 0
        while stack:
            i = stack.pop()
            budget.charge(len(moves))
            counts[seed[i]] += 1
            size += 1
            for move in moves:
                j = move[i]
                if not seen[j]:
                    seen[j] = 1
                    stack.append(j)
        while size % prime == 0:
            size //= prime
        if size != 1 and any(count % size for count in counts.values()):
            return False
    return True


def _symbol_plane_chart(graph, prime, deadline, check):
    """Encode each symbol in the minimum number of base-p digits.

    This is a host-only conjugacy. The binary and single-symbol native
    ABIs never receive an expanded action. Every label permutes all
    digit planes identically, so digit concatenation commutes with it.
    """
    from .affine_coordinates import _check_slots

    budget = _Budget(None, deadline, check)
    alphabet = sorted(set(graph.start))
    codes = {value: i for i, value in enumerate(alphabet)}
    powers = [1]
    while powers[-1] * prime < len(alphabet):
        powers.append(powers[-1] * prime)
    n = graph.state_elements
    width = n * len(powers)
    moves = graph.action["generators"]
    _check_slots(width * len(moves), budget)

    def encode(state):
        if len(state) != n or any(type(x) is not int or x not in codes for x in state):
            raise ValueError("STATE_OUTSIDE_AFFINE_ALPHABET")
        return tuple(codes[x] // scale % prime for scale in powers for x in state)

    def decode(values):
        ids = [sum(scale * values[k*n+i] for k, scale in enumerate(powers)) for i in range(n)]
        if any(index >= len(alphabet) for index in ids):
            raise ValueError("UNUSED_AFFINE_HULL_SLOT")
        return tuple(alphabet[index] for index in ids)

    matrices = []
    for move in moves:
        budget.charge(width)
        matrices.append(_PermutationMap(tuple(k*n+j for k in range(len(powers)) for j in move)))
    return AffineCoordinates.compile(
        prime, matrices, [(0,)*width]*len(moves), encode(graph.start), labels=graph.generator_names,
        encode=encode, decode=decode, maximum_dimension=width, _budget=budget,
        adapter_kind="permutation-symbol-planes")


def compile_projected_orbit_graph(graph, *, deadline=None, check=None):
    """Lower a complete set of induced labelled actions to the matrix ABI."""
    from .affine_coordinates import compile_matrix_coordinates, compile_permutation_coordinates
    from .graph_definition import GraphDefinition

    # Single-plane adapters use one coordinate per input element.
    # Keep the live map-storage and deadline checks in the compiler.
    limits = dict(deadline=deadline, check=check, maximum_dimension=graph.state_elements)
    if graph.action_kind == "matrix":
        source = compile_matrix_coordinates(graph, precompress=False, **limits)
    elif graph.action_kind == "permutation":
        prime = _permutation_orbit_prime(graph, _Budget(None, deadline, check))
        if prime is None:
            return None
        if prime < len(set(graph.start)):
            source = _symbol_plane_chart(graph, prime, deadline, check)
        else:
            source = compile_permutation_coordinates(graph, prime=prime, **limits)
    else:
        return None
    if source is None:
        return None
    include_full = len(source.basis) + 1 < graph.state_elements
    if source.full_orbit and not include_full:
        return None
    p = source.prime
    charts = []
    triangular_orbit_size(dict(domain_kind="invariant-affine-hull", prime=p,
                               domain=source.domain, move_linear=source.move_linear,
                               move_deltas=source.move_deltas), deadline=deadline, check=check,
                          _codecs=charts, _include_full=include_full)
    orbit = charts[0] if charts else None
    if orbit is None or orbit.domain <= 1:
        return None
    width = len(orbit.witnesses)
    generators = []
    budget = _Budget(None, deadline, check)
    for action in orbit.projected_actions:
        budget.charge(width * width)
        if action is None:
            return None
        matrix, bias = action
        flat = []
        for row, offset in zip(matrix, bias, strict=True):
            # Native matrix multiplication wraps before field reduction.
            if sum(row) * (p - 1) + offset > (1 << 63) - 1:
                return None
            flat.extend((*row, offset))
        generators.append((flat + [0]*width + [1], p))
    reduced = GraphDefinition.matrix(width + 1, 1, generators, [0]*width + [1],
                                     generator_names=graph.generator_names,
                                     # The graph schema uses an optional uint64 hint. The full
                                     # cardinality remains available in the orbit certificate.
                                     expected_max_unique_states=orbit.domain if orbit.domain < 1 << 64 else None)
    return ProjectedOrbitGraph(graph.digest(), reduced, source, orbit)
