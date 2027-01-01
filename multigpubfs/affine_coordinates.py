"""Exact bounded affine-coordinate certificates shared by native plan compilers.

The common compiler consumes a *certified* representation T_g(x)=L_g*x+t_g.
Its domain p**r is the invariant affine hull, not generally the reachable orbit.
The adapters below certify their representation against the original action.
"""

from collections import deque
from dataclasses import dataclass, field
from math import isqrt
from time import monotonic
from typing import Callable


# Old workers counted abstract operations during admission. This number
# is for compatibility only. Proofs for current workers use caller limits.
AFFINE_RESOURCE_ABI = "bitmap_affine_resource_bounds_v1"
LEGACY_AFFINE_WORK = 2_000_000


class AffineBudgetExceeded(ValueError):
    """Compilation stopped without publishing an incomplete coordinate span."""


class _Budget:
    def __init__(self, maximum_work, deadline, check):
        if maximum_work is not None and (type(maximum_work) is not int or maximum_work < 1):
            raise ValueError("AFFINE_COMPILE_BUDGET")
        self.remaining, self.deadline, self.check = maximum_work, deadline, check

    def charge(self, work=1):
        if self.check is not None:
            self.check()
        if self.deadline is not None and monotonic() >= self.deadline:
            raise AffineBudgetExceeded("AFFINE_COMPILE_DEADLINE")
        if self.remaining is None:
            return
        if work > self.remaining:
            raise AffineBudgetExceeded("AFFINE_COMPILE_WORK_LIMIT")
        self.remaining -= work


def _check_map_storage(width, count, budget):
    _check_slots(width * width * count, budget)


def _check_slots(slots, budget):
    """Screen the next dense tuple allocation against live host headroom.

    Each retained row has one pointer per coefficient even if all its
    integers are shared. Do not infer tuple representation on other VMs,
    predict a full RSS, or turn absent inventory into a refusal.
    """
    from struct import calcsize
    from sys import implementation
    from .host_memory import inventory

    budget.charge(0)
    if implementation.name != "cpython" or not slots:
        return
    required = slots * calcsize("P")
    available = inventory()["available_bytes"]
    budget.charge(0)
    if available is not None and required > available:
        error = AffineBudgetExceeded("AFFINE_MAP_STORAGE_UNAVAILABLE")
        error.required_bytes, error.available_bytes = required, available
        raise error


def _prime(prime, budget):
    if type(prime) is not int or not 2 <= prime < 1 << 31:
        raise ValueError("AFFINE_PRIME_REQUIRED")
    for divisor in range(2, isqrt(prime) + 1):
        budget.charge()
        if prime % divisor == 0:
            raise ValueError("AFFINE_PRIME_REQUIRED")
    return prime


def _vector(values, width, prime):
    if (not isinstance(values, (tuple, list)) or len(values) != width
            or any(type(value) is not int or not 0 <= value < prime for value in values)):
        raise ValueError("AFFINE_CANONICAL_VECTOR")
    return tuple(values)


@dataclass(frozen=True)
class _PermutationMap:
    """One source per destination. Materialize rows only for matrix readers."""
    sources: tuple

    def __len__(self):
        return len(self.sources)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        j = self.sources[index]
        return (0,) * j + (1,) + (0,) * (len(self) - j - 1)

    def gather(self, values):
        return tuple(values[i] for i in self.sources)


@dataclass(frozen=True)
class _LeftMap:
    """Implicit G tensor I for a row-major matrix state."""
    rows: tuple
    columns: int

    def __len__(self):
        return len(self.rows) * self.columns

    def terms(self, index):
        i, j = divmod(index, self.columns)
        return ((k * self.columns + j, value) for k, value in enumerate(self.rows[i]) if value)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        row = [0] * len(self)
        for k, value in self.terms(index):
            row[k] = value
        return tuple(row)

    def apply(self, values, prime, budget):
        budget.charge(len(self) * len(self.rows))
        return tuple(sum(value * values[k] for k, value in self.terms(i)) % prime
                     for i in range(len(self)))


def _matvec(matrix, vector, prime, budget):
    if type(matrix) is _LeftMap:
        return matrix.apply(vector, prime, budget)
    if type(matrix) is _PermutationMap:
        budget.charge(len(vector))
        return matrix.gather(vector)
    if isinstance(matrix, _BinaryMap):
        return matrix.apply(vector, budget)
    result = []
    for row in matrix:
        budget.charge(len(vector))
        result.append(sum(a * b for a, b in zip(row, vector)) % prime)
    return tuple(result)


def _binary_pack(vector, budget):
    budget.charge(len(vector))
    return sum(value << column for column, value in enumerate(vector))


def _binary_unpack(value, width, budget):
    budget.charge(width)
    return tuple((value >> column) & 1 for column in range(width))


class _BinaryMap:
    """Immutable GF(2) rows; charge scalar setup and bounded word operations."""

    def __init__(self, matrix, width, budget):
        self.width, self.words = width, (width + 63) // 64
        self.rows = tuple(_binary_pack(row, budget) for row in matrix)

    def apply(self, vector, budget):
        packed = _binary_pack(vector, budget)
        budget.charge(self.width * max(1, self.words))
        return tuple((row & packed).bit_count() & 1 for row in self.rows)


def _identity(width):
    return tuple(tuple(int(row == column) for column in range(width)) for row in range(width))


@dataclass(frozen=True)
class AffineCoordinates:
    """Injective reachable-state coordinates inside an exact invariant hull.

    ``basis`` contains ascending-pivot RREF vectors (columns of B, transposed),
    matching the existing prime-phase ABI. P extracts their pivot coordinates.
    Coefficient tuples remain exact when the hull exceeds a scalar u64 rank.
    A physical adapter may leave unused hull slots with no physical decoding.
    """

    prime: int
    origin: tuple
    labels: tuple
    linear_maps: tuple
    translations: tuple
    pivot_columns: tuple
    basis: tuple
    move_linear: tuple
    move_deltas: tuple
    domain: int
    full_orbit: bool
    adapter_kind: str
    local_phase_tables: tuple = ()
    local_verification: str | None = None
    matrix_structure: object | None = None
    physical_components: tuple = ()
    _encode_state: Callable = field(default=tuple, repr=False, compare=False)
    _decode_state: Callable = field(default=tuple, repr=False, compare=False)

    @classmethod
    def compile(cls, prime, linear_maps, translations, origin, *, labels=None,
                encode=tuple, decode=tuple, maximum_dimension=256, maximum_work=None,
                deadline=None, check=None, _budget=None, adapter_kind="certified-affine",
                local_phase_tables=(), local_verification=None, matrix_structure=None, physical_components=()):
        """Compile a supplied certified model or raise without returning a span.

        ``encode``/``decode`` must certify an injective physical representation
        on reachable states. This entry point checks algebra, not that premise;
        graph adapters establish it. All original labels and zero-delta moves
        are retained. The work bound counts scalar validation and algebra, or
        bounded 64-bit word operations for the exact GF(2) backend.
        """
        budget = _budget or _Budget(maximum_work, deadline, check)
        prime = _prime(prime, budget)
        if (type(maximum_dimension) is not int or maximum_dimension < 1
                or not isinstance(origin, (tuple, list)) or not 0 <= len(origin) <= maximum_dimension):
            raise ValueError("AFFINE_DIMENSION_LIMIT")
        width = len(origin)
        origin = _vector(origin, width, prime)
        if (not isinstance(linear_maps, (tuple, list)) or not linear_maps
                or not isinstance(translations, (tuple, list)) or len(translations) != len(linear_maps)):
            raise ValueError("AFFINE_GENERATOR_SHAPE")
        if all(type(m) is _LeftMap for m in linear_maps):
            matrices = operators = tuple(linear_maps)
            for matrix in matrices:
                budget.charge(len(matrix.rows) ** 2)
                if (type(matrix.columns) is not int or matrix.columns <= 0
                        or type(matrix.rows) is not tuple or len(matrix) != width
                        or any(type(row) is not tuple or len(row) != len(matrix.rows)
                               or any(type(x) is not int or not 0 <= x < prime for x in row)
                               for row in matrix.rows)):
                    raise ValueError("AFFINE_GENERATOR_SHAPE")
        elif all(type(m) is _PermutationMap for m in linear_maps):
            matrices = operators = tuple(linear_maps)
            _check_slots(width * len(matrices), budget)
            for matrix in matrices:
                budget.charge(width)
                if (type(matrix.sources) is not tuple or len(matrix) != width
                        or any(type(i) is not int or not 0 <= i < width for i in matrix.sources)
                        or len(set(matrix.sources)) != width):
                    raise ValueError("AFFINE_GENERATOR_SHAPE")
        else:
            budget.charge(len(linear_maps) * width * width)
            _check_map_storage(width, len(linear_maps), budget)
            matrices = []
            for matrix in linear_maps:
                budget.charge(0)
                if (not isinstance(matrix, (tuple, list)) or len(matrix) != width
                        or any(not isinstance(row, (tuple, list)) or len(row) != width
                               or any(type(value) is not int for value in row) for row in matrix)):
                    raise ValueError("AFFINE_GENERATOR_SHAPE")
                matrices.append(tuple(tuple(value % prime for value in row) for row in matrix))
            matrices = tuple(matrices)
            operators = (tuple(_BinaryMap(matrix, width, budget) for matrix in matrices)
                         if prime == 2 else matrices)
        translations = tuple(_vector(vector, width, prime) for vector in translations)
        labels = tuple(range(len(matrices))) if labels is None else tuple(labels)
        if len(labels) != len(matrices) or not callable(encode) or not callable(decode):
            raise ValueError("AFFINE_GENERATOR_LABELS_OR_CODEC")
        budget.charge(width)
        if tuple(encode(decode(origin))) != origin:
            raise ValueError("AFFINE_CODEC_ORIGIN_MISMATCH")

        rows, pending = {}, deque()
        binary_rows = {}
        binary_words = (width + 63) // 64

        def insert(vector):
            if prime == 2:
                residual = _binary_pack(vector, budget)
                for pivot in sorted(binary_rows):
                    budget.charge()
                    if (residual >> pivot) & 1:
                        budget.charge(binary_words)
                        residual ^= binary_rows[pivot]
                if not residual:
                    return
                budget.charge(binary_words)
                pivot = (residual & -residual).bit_length() - 1
                for old_pivot, row in tuple(binary_rows.items()):
                    budget.charge()
                    if (row >> pivot) & 1:
                        budget.charge(binary_words)
                        binary_rows[old_pivot] = row ^ residual
                binary_rows[pivot] = residual
                pending.append(_binary_unpack(residual, width, budget))
                return
            residual = list(vector)
            for pivot in sorted(rows):
                coefficient = residual[pivot]
                if coefficient:
                    budget.charge(width)
                    residual = [(a - coefficient * b) % prime for a, b in zip(residual, rows[pivot])]
            pivot = next((i for i, value in enumerate(residual) if value), None)
            if pivot is None:
                return
            budget.charge(width)
            inverse = pow(residual[pivot], -1, prime)
            snapshot = tuple(value * inverse % prime for value in residual)
            for old_pivot, row in tuple(rows.items()):
                coefficient = row[pivot]
                if coefficient:
                    budget.charge(width)
                    rows[old_pivot] = tuple((a - coefficient * b) % prime for a, b in zip(row, snapshot))
            rows[pivot] = snapshot
            # Later RREF updates replace rows. They must never mutate queued v.
            pending.append(snapshot)

        displacements = []
        for matrix, translation in zip(operators, translations):
            image = _matvec(matrix, origin, prime, budget)
            displacement = tuple((a + b - o) % prime for a, b, o in zip(image, translation, origin))
            displacements.append(displacement)
            insert(displacement)
        while pending:
            vector = pending.popleft()
            # A generator fixing origin can still enlarge the invariant span.
            for matrix in operators:
                insert(_matvec(matrix, vector, prime, budget))

        rank = len(binary_rows) if prime == 2 else len(rows)
        # Count allocations still ahead, not the nonbinary basis already
        # resident in rows. Both the decoded binary basis and all restricted
        # maps survive in the certificate. No ambient image table is kept.
        _check_slots(rank * rank * len(matrices) + (rank * width if prime == 2 else 0), budget)
        if prime == 2:
            rows = {pivot: _binary_unpack(row, width, budget) for pivot, row in binary_rows.items()}
        pivots = tuple(sorted(rows))
        basis = tuple(rows[pivot] for pivot in pivots)
        packed_basis = tuple(binary_rows[pivot] for pivot in pivots) if prime == 2 else ()
        budget.charge(len(basis) ** 2)
        for column, pivot in enumerate(pivots):
            if any(vector[pivot] != (row == column) for row, vector in enumerate(basis)):
                raise ValueError("AFFINE_LEFT_INVERSE_PROOF")

        def verified_column(target):
            coefficients = tuple(target[pivot] for pivot in pivots)
            if prime == 2:
                budget.charge(len(basis))
                recovered = 0
                for coefficient, vector in zip(coefficients, packed_basis):
                    if coefficient:
                        budget.charge(binary_words)
                        recovered ^= vector
                valid = recovered == _binary_pack(target, budget)
            else:
                budget.charge(width * len(basis))
                recovered = tuple(sum(value * vector[column] for value, vector in zip(coefficients, basis)) % prime
                                  for column in range(width))
                valid = recovered == target
            if not valid:
                raise ValueError("AFFINE_INVARIANCE_PROOF")
            return coefficients

        reduced_maps, reduced_deltas = [], []
        full_orbit = True
        for matrix, displacement in zip(operators, displacements):
            delta = verified_column(displacement)
            if type(matrix) is _PermutationMap:
                # The reduced row at pivot i is B[move[i], :]. Stream
                # the full images solely for the independent closure proof.
                def reduced_row(i):
                    budget.charge(rank)
                    return tuple(v[matrix.sources[i]] for v in basis)

                reduced = tuple(reduced_row(i) for i in pivots)
                for j, vector in enumerate(basis):
                    column = verified_column(_matvec(matrix, vector, prime, budget))
                    if any(row[j] != c for row, c in zip(reduced, column)):
                        raise ValueError("AFFINE_INVARIANCE_PROOF")
            else:
                columns = tuple(verified_column(_matvec(matrix, v, prime, budget)) for v in basis)
                reduced = tuple(zip(*columns))
                del columns
            if full_orbit:
                full_orbit = all(value == (i == j) for i, row in enumerate(reduced)
                                 for j, value in enumerate(row))
            reduced_maps.append(reduced)
            reduced_deltas.append(delta)
        budget.charge()
        # Closure starts with all displacements. If every restricted linear
        # map is identity, their translations span W and positive powers give
        # every field coefficient. General affine hulls receive no orbit claim.
        return cls(prime, origin, labels, matrices, translations, pivots, basis,
                   tuple(reduced_maps), tuple(reduced_deltas), prime ** len(basis), full_orbit,
                   adapter_kind, local_phase_tables=tuple(local_phase_tables), local_verification=local_verification,
                   matrix_structure=matrix_structure, physical_components=tuple(physical_components),
                   _encode_state=encode, _decode_state=decode)

    @property
    def B(self):
        return tuple(tuple(vector[row] for vector in self.basis) for row in range(len(self.origin)))

    @property
    def P(self):
        return tuple(tuple(int(column == pivot) for column in range(len(self.origin)))
                     for pivot in self.pivot_columns)

    @property
    def M(self):
        return self.move_linear

    @property
    def c(self):
        return self.move_deltas

    @property
    def rank_bits(self):
        return (self.domain - 1).bit_length()

    def _ambient(self, digits):
        digits = _vector(digits, len(self.basis), self.prime)
        return tuple((origin + sum(value * vector[column] for value, vector in zip(digits, self.basis))) % self.prime
                     for column, origin in enumerate(self.origin))

    def encode_digits(self, state):
        ambient = _vector(self._encode_state(state), len(self.origin), self.prime)
        digits = tuple((ambient[pivot] - self.origin[pivot]) % self.prime for pivot in self.pivot_columns)
        if self._ambient(digits) != ambient or tuple(self._decode_state(ambient)) != tuple(state):
            raise ValueError("STATE_OUTSIDE_AFFINE_HULL")
        return digits

    def decode_digits(self, digits):
        ambient = self._ambient(digits)
        state = tuple(self._decode_state(ambient))
        if tuple(self._encode_state(state)) != ambient:
            raise ValueError("AFFINE_CODEC_ROUNDTRIP_MISMATCH")
        return state

    def rank(self, digits):
        if self.rank_bits > 64:
            raise ValueError("AFFINE_SCALAR_RANK_OVERFLOW")
        digits = _vector(digits, len(self.basis), self.prime)
        return sum(digit * self.prime ** i for i, digit in enumerate(digits))

    def digits(self, rank):
        if self.rank_bits > 64:
            raise ValueError("AFFINE_SCALAR_RANK_OVERFLOW")
        if type(rank) is not int or not 0 <= rank < self.domain:
            raise ValueError("RANK_OUTSIDE_AFFINE_HULL")
        values = []
        for _ in self.basis:
            rank, digit = divmod(rank, self.prime)
            values.append(digit)
        return tuple(values)

    def encode(self, state):
        return self.rank(self.encode_digits(state))

    def decode(self, rank):
        return self.decode_digits(self.digits(rank))

    def step_digits(self, digits, generator):
        digits = _vector(digits, len(self.basis), self.prime)
        if type(generator) is not int or not 0 <= generator < len(self.labels):
            raise ValueError("UNKNOWN_GENERATOR")
        return tuple((sum(a * b for a, b in zip(row, digits)) + delta) % self.prime
                     for row, delta in zip(self.move_linear[generator], self.move_deltas[generator]))

    def step(self, rank, generator):
        return self.rank(self.step_digits(self.digits(rank), generator))

    def compile_layout(self, hardware, **budget):
        """Compile an explicit exact host layout; this does not enable native/auto."""
        from .physical_coordinates import compile_affine_layout

        return compile_affine_layout(self, hardware, **budget)


def _matrix_field(graph, budget, maximum_dimension):
    """Validate the actual action arithmetic before any matrix representation."""
    from .graph_definition import I64_MAX

    action, start = graph._data["action"], tuple(graph.start)
    if action["kind"] != "matrix":
        return None
    prime = action["generators"][0]["modulo"]
    try:
        _prime(prime, budget)
    except ValueError as error:
        if isinstance(error, AffineBudgetExceeded):
            raise
        return None
    if (any(move["modulo"] != prime for move in action["generators"])
            or any(not 0 <= value < prime for value in start)):
        return None
    if type(maximum_dimension) is not int or maximum_dimension < 1 or len(start) > maximum_dimension:
        raise ValueError("AFFINE_DIMENSION_LIMIT")
    rows = action["rows"]
    budget.charge(rows * rows * len(action["generators"]))
    # Wrapping modulo 2**64 preserves parity. For odd p this absolute bound
    # must exclude overflow for every canonical state, before changing basis.
    if prime != 2 and any(
        sum(abs(value) for value in move["matrix"][i * rows:(i + 1) * rows]) * (prime - 1) > I64_MAX
        for move in action["generators"] for i in range(rows)
    ):
        return None
    return prime, action, start


def compile_matrix_coordinates(graph, *, precompress=True, **limits):
    """Certify actual flattened left G*X with wrap_i64 followed by modulo.

    Unsupported arithmetic returns None. A budget failure raises, never emits
    a partial plan. ``precompress=False`` retains the plain ambient certificate
    as a control; the default factors columns and certifies constant entries.
    """
    if precompress:
        from .matrix_coordinates import compile_structural_matrix_coordinates

        return compile_structural_matrix_coordinates(graph, **limits)
    budget = _Budget(limits.get("maximum_work"), limits.get("deadline"), limits.get("check"))
    validated = _matrix_field(graph, budget, limits.get("maximum_dimension", 256))
    if validated is None:
        return None
    prime, action, start = validated
    rows, columns = action["rows"], action["cols"]
    _check_map_storage(rows, len(action["generators"]), budget)
    matrices = []
    for move in action["generators"]:
        budget.charge(rows * rows)
        coefficients = move["matrix"]
        block = tuple(tuple(x % prime for x in coefficients[i:i+rows])
                      for i in range(0, rows * rows, rows))
        # With one column G already is the ambient action; in particular
        # retain the packed binary backend without creating identity blocks.
        matrices.append(block if columns == 1 else _LeftMap(block, columns))
    return AffineCoordinates.compile(prime, matrices, [(0,) * len(start)] * len(matrices), start,
                                     labels=graph.generator_names, _budget=budget,
                                     adapter_kind="matrix-left-gx", **limits)


def compile_permutation_coordinates(graph, *, prime=None, **limits):
    """Injectively encode symbols, then certify coordinate permutations.

    The affine hull may contain unused codes outside the physical alphabet.
    Those are not reachable states and decoding such a slot is rejected.
    """
    action, start = graph.action, tuple(graph.start)
    if action["kind"] != "permutation":
        return None
    budget = _Budget(limits.get("maximum_work"), limits.get("deadline"), limits.get("check"))
    alphabet = tuple(sorted(set(start)))
    if prime is None:
        prime = max(2, len(alphabet))
        while True:
            try:
                _prime(prime, budget)
                break
            except ValueError as error:
                if isinstance(error, AffineBudgetExceeded):
                    raise
                prime += 1
    else:
        _prime(prime, budget)
    if len(alphabet) > prime:
        return None
    width = len(start)
    if width > limits.get("maximum_dimension", 256):
        raise ValueError("AFFINE_DIMENSION_LIMIT")
    budget.charge(width * len(action["generators"]))
    codes = {symbol: index for index, symbol in enumerate(alphabet)}

    def encode(state):
        if len(state) != width or any(type(value) is not int or value not in codes for value in state):
            raise ValueError("STATE_OUTSIDE_AFFINE_ALPHABET")
        return tuple(codes[value] for value in state)

    def decode(values):
        if any(value >= len(alphabet) for value in values):
            raise ValueError("UNUSED_AFFINE_HULL_SLOT")
        return tuple(alphabet[value] for value in values)

    _check_slots(width * len(action["generators"]), budget)
    matrices = [_PermutationMap(tuple(move)) for move in action["generators"]]
    return AffineCoordinates.compile(prime, matrices, [(0,) * width] * len(matrices), encode(start),
                                     labels=graph.generator_names, encode=encode, decode=decode, _budget=budget,
                                     adapter_kind="permutation-symbols", **limits)


def _implicit_prime_order(block, moves, budget):
    """Find a translation in a transitive prime-degree affine action."""
    from .workload_geometry import _position_cycle

    width = len(block)
    if width < 3 or any(width % k == 0 for k in range(2, isqrt(width) + 1)):
        return None
    # With no explicit full cycle, a nonidentity affine map has one
    # fixed point. Transitivity forces some generator to move that point,
    # hence not commute with the map. AB(BA)^-1 cancels the scales and
    # is then a nonzero translation. One pivot suffices, no pair sweep.
    pivot = None
    for move in moves:
        budget.charge(width)
        if any(move[i] != i for i in block):
            pivot = move
            break
    if pivot is None:
        return None
    for move in moves:
        budget.charge(3 * width)
        commutator = {move[pivot[i]]: pivot[move[i]] for i in block}
        if all(i == j for i, j in commutator.items()):
            continue
        order = _position_cycle(commutator, block[0])
        # Only a candidate coordinate order. The caller still proves the
        # entire action table on each rotation, including seed stabilizers.
        return order if len(order) == width else None
    return None


def compile_cyclic_phase_coordinates(graph, *, implicit_order=True, **limits):
    """Certify all local rotations and every original action on every phase.

    Includes affine reflections fixing the seed. Detection requires a recovered
    cyclic order and a common prime least seed period. No sampled table is used.
    """
    from .permutation_coordinates import position_components
    from .workload_geometry import _recover_cyclic_order

    action, start = graph.action, tuple(graph.start)
    if action["kind"] != "permutation":
        return None
    budget = _Budget(limits.get("maximum_work"), limits.get("deadline"), limits.get("check"))
    if len(start) > limits.get("maximum_dimension", 256):
        raise ValueError("AFFINE_DIMENSION_LIMIT")
    moves = action["generators"]
    budget.charge(len(start) * len(moves))
    components, tables, prime = [], [[] for _ in moves], None
    for block in position_components(len(start), moves):
        if all(start[position] == start[block[0]] for position in block):
            continue  # Constant physical coordinates are restored by decode.
        order = _recover_cyclic_order(block, moves, budget.charge)
        if order is None and implicit_order:
            order = _implicit_prime_order(block, moves, budget)
        if order is None:
            return None
        seed = tuple(start[position] for position in order)
        rotations = []
        for phase in range(len(seed)):
            budget.charge(len(seed))
            values = seed[phase:] + seed[:phase]
            if values == seed and phase:
                break
            rotations.append(values)
        period = len(rotations)
        try:
            _prime(period, budget)
        except ValueError as error:
            if isinstance(error, AffineBudgetExceeded):
                raise
            return None
        if prime is not None and prime != period:
            return None
        prime = period
        rotation_ids = {values: phase for phase, values in enumerate(rotations)}
        if len(rotation_ids) != period:
            return None
        indices = {position: digit for digit, position in enumerate(order)}
        for generator, move in enumerate(moves):
            table = []
            for values in rotations:
                budget.charge(len(order))
                child = tuple(values[indices[move[position]]] for position in order)
                phase = rotation_ids.get(child)
                if phase is None:
                    return None
                table.append(phase)
            offset, scale = table[0], (table[1] - table[0]) % prime
            if any(value != (scale * phase + offset) % prime for phase, value in enumerate(table)):
                return None
            tables[generator].append(tuple(table))
        components.append((tuple(order), tuple(rotations)))
    if not components:
        return None
    width = len(components)

    def encode(state):
        if len(state) != len(start) or any(type(value) is not int for value in state):
            raise ValueError("STATE_OUTSIDE_AFFINE_PHASES")
        phases, restored = [], list(start)
        for order, rotations in components:
            values = tuple(state[position] for position in order)
            try:
                phases.append(rotations.index(values))
            except ValueError:
                raise ValueError("STATE_OUTSIDE_AFFINE_PHASES") from None
            for position, value in zip(order, values):
                restored[position] = value
        if tuple(restored) != tuple(state):
            raise ValueError("STATE_OUTSIDE_AFFINE_PHASES")
        return tuple(phases)

    def decode(phases):
        state = list(start)
        for (order, rotations), phase in zip(components, phases):
            for position, value in zip(order, rotations[phase]):
                state[position] = value
        return tuple(state)

    _check_map_storage(width, len(tables), budget)
    matrices = []
    for generator_tables in tables:
        budget.charge(0)
        matrices.append(tuple(tuple((table[1] - table[0]) % prime if row == column else 0
                                    for column in range(width)) for row, table in enumerate(generator_tables)))
    translations = [tuple(table[0] for table in generator_tables) for generator_tables in tables]
    return AffineCoordinates.compile(prime, matrices, translations, (0,) * width,
                                     labels=graph.generator_names, encode=encode, decode=decode, _budget=budget,
                                     adapter_kind="cyclic-complete-local-tables", local_phase_tables=tuple(map(tuple, tables)),
                                     local_verification="COMPLETE",
                                     physical_components=tuple((order, rotations[0]) for order, rotations in components),
                                     **limits)
