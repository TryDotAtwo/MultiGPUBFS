"""Binary central extensions on the native u=Qz cyclic-rank ABI.

The low global bits encode the logical owner. Only after dividing by
world are the low bits a phase. Groups describe shared quotient reads,
never permission to drop a label or collapse a BFS state.
"""
from dataclasses import dataclass
from hashlib import sha256
import json


def _bits(value, width):
    return tuple((value >> j) & 1 for j in range(width))


def _apply(rows, vector):
    return sum(((row & vector).bit_count() & 1) << i for i, row in enumerate(rows))


def _combine(mask, rows):
    result = 0
    while mask:
        bit = mask & -mask
        result ^= rows[bit.bit_length() - 1]
        mask ^= bit
    return result


def _transpose(rows):
    return tuple(sum(((row >> j) & 1) << i for i, row in enumerate(rows))
                 for j in range(len(rows)))


def _inverse(rows):
    n = len(rows)
    work = [row | (1 << (n + i)) for i, row in enumerate(rows)]
    for j in range(n):
        pivot = next((i for i in range(j, n) if work[i] & (1 << j)), None)
        if pivot is None:
            raise ValueError("CENTRAL_LAYOUT_DEPENDENT_AXES")
        work[j], work[pivot] = work[pivot], work[j]
        for i in range(n):
            if i != j and work[i] & (1 << j):
                work[i] ^= work[j]
    return tuple(row >> n for row in work)


def _insert(pivots, value):
    while value:
        pivot = value & -value
        if pivot not in pivots:
            pivots[pivot] = value
            return True
        value ^= pivots[pivot]
    return False


def _encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


@dataclass(frozen=True)
class PhaseGroup:
    owner_xor: int
    quotient_xor: int
    labels: tuple


@dataclass(frozen=True)
class CentralLayout:
    world: int
    center_bits: int
    transform: tuple
    inverse_transform: tuple
    linear_rows: tuple
    biases: tuple
    groups: tuple

    @property
    def owner_bits(self):
        return self.world.bit_length() - 1

    def _rank(self, rank):
        if type(rank) is not int or not 0 <= rank < 1 << len(self.transform):
            raise ValueError("CENTRAL_LAYOUT_RANK")
        return rank

    def encode(self, canonical):
        return _apply(self.transform, self._rank(canonical))

    def decode(self, rank):
        return _apply(self.inverse_transform, self._rank(rank))

    def address(self, rank):
        local, owner = divmod(self._rank(rank), self.world)
        return owner, local

    def step(self, rank, label):
        if type(label) is not int or not 0 <= label < len(self.biases):
            raise ValueError("CENTRAL_LAYOUT_LABEL")
        return _apply(self.linear_rows[label], self._rank(rank)) ^ self.biases[label]

    def native_request(self, canonical_certificate):
        """Native re-derives the whole certificate before accepting this request."""
        c = canonical_certificate
        n = len(self.transform)
        if (not isinstance(c, dict) or type(c.get("prime")) is not int or c["prime"] != 2
                or c.get("domain_kind") != "invariant-affine-hull" or c.get("domain") != 1 << n
                or "layout" in c or len(c.get("basis", ())) != n):
            raise ValueError("CENTRAL_LAYOUT_CANONICAL_BINDING")
        ident = tuple(1 << i for i in range(n))
        active = sum(rows != ident for rows in self.linear_rows)
        work = n * n * (2 * n * (1 + active) + len(c["origin"]) + len(self.biases))
        if work > 2_000_000:
            raise ValueError("BITMAP_AFFINE_LAYOUT_WORK_LIMIT")
        # Reconstruct the canonical actions from the lowered masks to bind
        # all original labels, including duplicate moves and fixed points.
        restored = tuple(tuple(_bits(_combine(_combine(row, matrix), self.transform), n)
                               for row in self.inverse_transform) for matrix in self.linear_rows)
        shifts = tuple(_bits(self.decode(bias), n) for bias in self.biases)
        if (_encode(restored) != _encode(c.get("move_linear"))
                or _encode(shifts) != _encode(c.get("move_deltas"))):
            raise ValueError("CENTRAL_LAYOUT_CANONICAL_BINDING")
        ownership = (dict(schema=2, owner_mode="cyclic_rank", owner_world=self.world)
                     if self.world > 1 else dict(schema=1))
        request = _encode(dict(
            **ownership, owner_axes=[], prime=2, r=n,
            transform=[_bits(row, n) for row in self.transform],
            inverse_transform=[_bits(row, n) for row in self.inverse_transform],
            canonical_digest=sha256(_encode(c).encode("ascii")).hexdigest(),
        ))
        if len(request) > 24 << 10:
            raise ValueError("AFFINE_LAYOUT_NATIVE_REQUEST_LIMIT")
        return request


def _owner_basis(quotient, biases, k):
    """Compare the original basis with a basis reduced in label space."""
    if not k:
        return (), quotient
    # Each bit identifies a label, including duplicates. Row XOR is the
    # corresponding change of linear form because each form annihilates Z.
    rows = [(f, sum(((f & b).bit_count() & 1) << g for g, b in enumerate(biases)))
            for f in quotient]

    def choose(basis):
        remaining = list(basis)
        cut = 0
        owners = []
        for _ in range(k):
            row = min(remaining, key=lambda r: ((r[1] & ~cut).bit_count(), r[0].bit_count(), r[0]))
            remaining.remove(row)
            owners.append(row[0])
            cut |= row[1]
        return cut.bit_count(), tuple(owners)

    cost, owners = choose(rows)
    if cost > k:
        # At full quotient rank at least k independent label columns must
        # cross. Eliminate shared columns to expose cuts hidden by the
        # input basis. Rank deficiency can hide invariant owner bits and
        # leave devices idle, so keep the old policy in that case.
        reduced = rows.copy()
        for i in range(len(rows)):
            form, mask = reduced[i]
            if not mask:
                break
            pivot = mask & -mask
            for j, (other, hits) in enumerate(reduced):
                if j != i and hits & pivot:
                    reduced[j] = other ^ form, hits ^ mask
        else:
            alternative, candidate = choose(reduced)
            if alternative < cost:
                owners = candidate
    # Complete with the original forms to avoid gratuitous changes to
    # within-rank addresses. The subsequent inverse checks the whole basis.
    pivots = {}
    for form in owners:
        _insert(pivots, form)
    return owners, [f for f in quotient if _insert(pivots, f)]


def compile_central_layout(row_masks, biases, center_basis, world, *, owner_forms=None):
    """Rows are full M, not M-I. Center vectors are columns in canonical ranks."""
    moves = tuple(tuple(matrix) for matrix in row_masks)
    biases, center = tuple(biases), tuple(center_basis)
    n = len(moves[0]) if moves else 0
    if (not 1 <= n <= 63 or not center or len(center) > n or len(moves) != len(biases)
            or any(len(matrix) != n for matrix in moves)
            or type(world) is not int or not 1 <= world <= 128 or world & (world - 1)):
        raise ValueError("CENTRAL_LAYOUT_SHAPE")
    k = world.bit_length() - 1
    z = len(center)
    if k + z > n:
        raise ValueError("CENTRAL_LAYOUT_OWNER_WIDTH")
    owners = None if owner_forms is None else tuple(owner_forms)
    if owners is not None and len(owners) != k:
        raise ValueError("CENTRAL_LAYOUT_OWNER_WIDTH")
    for rows in (*moves, biases, center, owners or ()):
        if any(type(row) is not int or not 0 <= row < 1 << n for row in rows):
            raise ValueError("CENTRAL_LAYOUT_MASK")
    identity = tuple(1 << i for i in range(n))
    changed = sum(sum(row != identity[i] for i, row in enumerate(matrix)) for matrix in moves)
    # After conjugation the changed rows are confined to the center. The
    # program size itself must be checked again in the new coordinates.
    if len(moves) > 8192 or (changed and 4 + 3 * len(moves) > 8192):
        raise ValueError("BITMAP_AFFINE_BINARY_PROGRAM_LIMIT")

    pivots = {}
    if not all(_insert(pivots, vector) for vector in center):
        raise ValueError("CENTRAL_LAYOUT_DEPENDENT_AXES")
    complement = [v for v in identity if _insert(pivots, v)]
    dual = _inverse(_transpose((*center, *complement)))
    # The quotient forms annihilate Z. For automatically chosen forms,
    # greedily minimize newly remote labels, counting their union only once.
    quotient = list(dual[z:])
    if owners is None:
        owners, quotient = _owner_basis(quotient, biases, k)
    else:
        pivots = {}
        for form in owners:
            if any(_apply((form,), v) for v in center) or not _insert(pivots, form):
                raise ValueError("CENTRAL_LAYOUT_OWNER_FORM")
        quotient = [f for f in quotient if _insert(pivots, f)]
    transform = (*owners, *dual[:z], *quotient)
    inverse = _inverse(transform)
    phase_mask = ((1 << z) - 1) << k
    linear = []
    groups = {}
    shifts = tuple(_apply(transform, bias) for bias in biases)
    changed = 0
    for g, matrix in enumerate(moves):
        rows = tuple(_combine(_combine(form, matrix), inverse) for form in transform)
        for i, row in enumerate(rows):
            delta = row ^ identity[i]
            if delta and (not (phase_mask & (1 << i)) or delta & phase_mask):
                raise ValueError("CENTRAL_LAYOUT_NOT_CENTRAL")
            changed += bool(delta)
        linear.append(rows)
        key = shifts[g] & (world - 1), shifts[g] >> (k + z)
        groups.setdefault(key, []).append(g)
    words = min(4 + 3 * len(moves) + 2 * changed, 4 + len(moves) * n * (n + 1)) if changed else len(moves)
    if words > 8192:
        raise ValueError("BITMAP_AFFINE_BINARY_PROGRAM_LIMIT")
    return CentralLayout(world, z, transform, inverse, tuple(linear), shifts,
                         tuple(PhaseGroup(*key, tuple(labels)) for key, labels in groups.items()))
