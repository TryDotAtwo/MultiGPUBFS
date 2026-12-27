"""Certified matrix representation reductions before the shared affine hull.

All field transformations follow the actual wrap/modulo arithmetic preflight.
These are CPU coordinate certificates, not CUDA kernels or placement plans.
"""

from collections import deque
from dataclasses import dataclass

from .affine_coordinates import (
    LEGACY_AFFINE_WORK, AffineCoordinates, _Budget, _check_map_storage, _identity, _matrix_field, _vector,
)


MAX_MATRIX_SOURCE_ELEMENTS = 4096
MAX_MATRIX_AMBIENT_ELEMENTS = 256
MAX_AUX_WORDS = 65_536
# Only to reproduce the historical v1 wire descriptor exactly.
_V1_FLAG_WORK = 100_000
_V1_PREPARATION_WORK = LEGACY_AFFINE_WORK


def _transpose(matrix):
    return tuple(map(tuple, zip(*matrix)))


def _product(left, right, prime, budget):
    columns = _transpose(right)
    budget.charge(len(left) * len(right) * len(columns))
    rows = []
    for row in left:
        budget.charge(0)  # Check cancellation without changing v1 accounting.
        rows.append(tuple(sum(a * b for a, b in zip(row, column)) % prime for column in columns))
    return tuple(rows)


def _rref(vectors, width, prime, budget):
    budget.charge(len(vectors) * width)
    rows = [list(vector) for vector in vectors if any(vector)]
    pivots = []
    for column in range(width):
        pivot = next((i for i in range(len(pivots), len(rows)) if rows[i][column]), None)
        if pivot is None:
            continue
        at = len(pivots)
        rows[at], rows[pivot] = rows[pivot], rows[at]
        budget.charge(width)
        inverse = pow(rows[at][column], -1, prime)
        rows[at] = [value * inverse % prime for value in rows[at]]
        for i, row in enumerate(rows):
            if i != at and row[column]:
                budget.charge(width)
                coefficient = row[column]
                rows[i] = [(value - coefficient * basis_value) % prime
                           for value, basis_value in zip(row, rows[at])]
        pivots.append(column)
    return tuple(map(tuple, rows[:len(pivots)])), tuple(pivots)


def _inverse(matrix, prime, budget):
    width = len(matrix)
    identity = _identity(width)
    rows = [list(row + unit) for row, unit in zip(matrix, identity)]
    for column in range(width):
        pivot = next((row for row in range(column, width) if rows[row][column]), None)
        if pivot is None:
            raise ValueError("MATRIX_COORDINATE_SINGULAR_BASIS")
        rows[column], rows[pivot] = rows[pivot], rows[column]
        budget.charge(2 * width)
        inverse = pow(rows[column][column], -1, prime)
        rows[column] = [value * inverse % prime for value in rows[column]]
        for row in range(width):
            if row != column and rows[row][column]:
                budget.charge(2 * width)
                coefficient = rows[row][column]
                rows[row] = [(value - coefficient * pivot_value) % prime
                             for value, pivot_value in zip(rows[row], rows[column])]
    if tuple(tuple(row[:width]) for row in rows) != identity:
        raise ValueError("MATRIX_COORDINATE_INVERSE_PROOF")
    return tuple(tuple(row[width:]) for row in rows)


def _native_inverse(matrix, prime, budget):
    """The kind3 compiler's exact RREF inverse, including probe accounting."""
    width = len(matrix)
    identity = _identity(width)
    reduced, pivots = _rref(tuple(row + unit for row, unit in zip(matrix, identity)),
                            2 * width, prime, budget)
    if (len(reduced) != width or pivots != tuple(range(width))
            or tuple(row[:width] for row in reduced) != identity):
        raise ValueError("MATRIX_COORDINATE_SINGULAR_BASIS")
    return tuple(row[width:] for row in reduced)


def _independent(vectors, width, prime, budget):
    basis, selected = (), []
    for index, vector in enumerate(vectors):
        candidate, _ = _rref((*basis, vector), width, prime, budget)
        if len(candidate) > len(basis):
            basis = candidate
            selected.append(index)
    return tuple(selected)


def _factor_columns(start, prime, budget, *, native_probe=False):
    columns = _transpose(start)
    selected = _independent(columns, len(start), prime, budget)
    if not selected:
        return selected, tuple(() for _ in start), ()
    left = tuple(tuple(row[column] for column in selected) for row in start)
    _, pivot_rows = _rref(_transpose(left), len(start), prime, budget)
    square = tuple(left[row] for row in pivot_rows)
    inverse = (_native_inverse if native_probe else _inverse)(square, prime, budget)
    right = _product(inverse, tuple(start[row] for row in pivot_rows), prime, budget)
    if (_product(left, right, prime, budget) != start
            or tuple(tuple(row[column] for column in selected) for row in right) != _identity(len(selected))):
        raise ValueError("MATRIX_COORDINATE_COLUMN_PROOF")
    return selected, left, right


class _BasisSearchLimit(Exception):
    pass


class _ProbeBudget:
    def __init__(self, budget, limit):
        self.budget, self.remaining = budget, limit

    def charge(self, work=1):
        if work > self.remaining:
            raise _BasisSearchLimit
        self.budget.charge(work)
        self.remaining -= work


class _NativePreparationBudget:
    """Native kind3 accounting before its optional representation choice.

    The host's global work/deadline is separate and can abort, never silently
    shrink the native probe. Native primality testing is not work-metered.
    """
    def __init__(self, host, validation_work):
        self.host = host
        self.remaining = _V1_PREPARATION_WORK - validation_work
        if self.remaining < 0:
            raise ValueError("MATRIX_STRUCTURAL_NATIVE_COMPILE_WORK_LIMIT")

    def charge(self, work=1):
        if work > self.remaining:
            raise ValueError("MATRIX_STRUCTURAL_NATIVE_COMPILE_WORK_LIMIT")
        self.host.charge(work)
        self.remaining -= work


def _nullspace(constraints, width, prime, budget):
    basis, pivots = _rref(constraints, width, prime, budget)
    budget.charge(width * width)
    return tuple(tuple(1 if column == free else (-basis[pivots.index(column)][free]) % prime
                       if column in pivots else 0 for column in range(width))
                 for free in range(width) if free not in pivots)


def _upper(matrices):
    return all(not matrix[row][column] for matrix in matrices
               for row in range(len(matrix)) for column in range(row))


def _unitriangular_basis(matrices, prime, budget, *, seed=None, native_probe=False):
    """Flag V_(i+1)={v: (G-I)v in V_i for every G}.

    Every V_i is invariant. Stop as soon as the independent seed columns
    lie in V_i. Their entire orbit then stays in V_i, regardless of the
    action on the complementary coordinates. If the chain stabilizes
    before containment, no common unipotent flag can contain the seed.
    """

    width = len(matrices[0])
    current, pivots, ordered = (), (), []
    while len(current) < width:
        constraints = []
        for matrix in matrices:
            budget.charge(width * width)
            difference = tuple(tuple((value - int(row == column)) % prime for column, value in enumerate(values))
                               for row, values in enumerate(matrix))
            for row in range(width):
                if row not in pivots:
                    budget.charge(width * (1 + len(current)))
                    constraints.append(tuple(
                        (difference[row][column] - sum(vector[row] * difference[pivot][column]
                                                       for vector, pivot in zip(current, pivots))) % prime
                        for column in range(width)))
        following = _nullspace(constraints, width, prime, budget)
        if len(following) <= len(current):
            return None
        span, _ = _rref(ordered, width, prime, budget)
        for vector in following:
            extended, _ = _rref((*span, vector), width, prime, budget)
            if len(extended) > len(span):
                ordered.append(vector)
                span = extended
        current, pivots = _rref(following, width, prime, budget)
        if seed is not None and len(seed[0]) <= len(current) < width:
            # The pivot rows read coordinates directly in the RREF basis.
            projected = _product(_transpose(current), tuple(seed[i] for i in pivots), prime, budget)
            if projected == seed:
                break
    active = len(current)
    if active < width:
        ordered.extend(tuple(int(i == j) for i in range(width)) for j in range(width) if j not in pivots)
    change = _transpose(ordered)
    inverse = (_native_inverse if native_probe else _inverse)(change, prime, budget)
    transformed = tuple(_product(_product(inverse, matrix, prime, budget), change, prime, budget)
                        for matrix in matrices)
    if any(matrix[i][j] != int(i == j) for matrix in transformed
           for j in range(active) for i in range(j, width)):
        raise ValueError("MATRIX_COORDINATE_UNITRIANGULAR_PROOF")
    return change, inverse, transformed, active


def _flag_column_chart(projected, prime, budget):
    """Align a rectangular seed with the row flag using right multiplication.

    Pivot on independent rows from the bottom. Every row below a pivot
    belongs to the span of later pivots. Making those pivot rows a unit
    matrix therefore clears each column below its pivot. This preserves
    the left action and the ranks of every row suffix.
    """
    n = len(projected)
    _, pivots = _rref(tuple(tuple(reversed(row)) for row in _transpose(projected)), n, prime, budget)
    if len(pivots) != len(projected[0]):
        raise ValueError("MATRIX_COORDINATE_COLUMN_PROOF")
    chart = tuple(projected[n - 1 - i] for i in reversed(pivots))
    return _inverse(chart, prime, budget), chart


def _chart_cost(change, inverse, right, reverse, coefficients, variable, prime, budget):
    """Exact physical descriptor size, including both sparse inverse maps."""
    if len(variable) > MAX_MATRIX_AMBIENT_ELEMENTS:
        return True, len(variable), 0
    folded = _product(reverse, coefficients, prime, budget)
    width = len(change) * len(coefficients[0])
    # Each nonzero in E or D is a pair. The header contains four words,
    # physical constants and the two CSR offset arrays.
    words = 4 + width + len(variable) + 1 + width + 1
    for index in variable:
        i, j = divmod(index, len(right))
        budget.charge(len(inverse[i]) + len(right) + len(change) + len(folded[j]))
        words += 2 * (sum(map(bool, inverse[i])) * sum(bool(row[j]) for row in right)
                      + sum(bool(row[i]) for row in change) * sum(map(bool, folded[j])))
    return words > MAX_AUX_WORDS, len(variable), words


def _variable_mask(matrices, origin, prime, budget):
    rows, columns = len(origin), len(origin[0])
    variable = set()
    for matrix in matrices:
        image = _product(matrix, origin, prime, budget)
        variable.update(row * columns + column for row in range(rows) for column in range(columns)
                        if image[row][column] != origin[row][column])
    pending = deque(sorted(variable))
    while pending:
        source, column = divmod(pending.popleft(), columns)
        for matrix in matrices:
            budget.charge(rows)
            for target in range(rows):
                index = target * columns + column
                if matrix[target][source] and index not in variable:
                    variable.add(index)
                    pending.append(index)
    # Verify constants over the entire selected coordinate domain, not samples.
    for matrix in matrices:
        image = _product(matrix, origin, prime, budget)
        for row in range(rows):
            for column in range(columns):
                if row * columns + column not in variable:
                    budget.charge(rows)
                    if (image[row][column] != origin[row][column] or any(
                        matrix[row][source] and source * columns + column in variable for source in range(rows)
                    )):
                        raise ValueError("MATRIX_COORDINATE_CONSTANT_PROOF")
    return tuple(sorted(variable))


@dataclass(frozen=True)
class MatrixStructure:
    rows: int
    columns: int
    independent_columns: tuple
    column_coefficients: tuple
    basis_change: tuple
    inverse_basis: tuple
    right_change: tuple
    right_inverse: tuple
    variable_entries: tuple
    constant_entries: tuple
    kind: str
    basis_search: str

    @property
    def precompressed_elements(self):
        return self.rows * len(self.independent_columns)


def compile_structural_matrix_coordinates(graph, *, maximum_basis_work=None, _native_probe=False, **limits):
    """Factor dependent columns and certify structural constants before RREF.

    The ordinary flag search advances by dimension until containment or
    stationarity. An explicit host probe allowance can request a fallback.
    The negotiated v1 decoder alone replays its historical work accounting.
    Deadline/cancellation invalidates the entire proposal on either ABI.
    """
    if maximum_basis_work is not None and (type(maximum_basis_work) is not int or maximum_basis_work < 0):
        raise ValueError("MATRIX_COORDINATE_BASIS_BUDGET")
    host_budget = _Budget(limits.get("maximum_work"), limits.get("deadline"), limits.get("check"))
    validated = _matrix_field(graph, host_budget, MAX_MATRIX_SOURCE_ELEMENTS)
    if validated is None:
        return None
    prime, action, flat = validated
    rows, columns = action["rows"], action["cols"]
    budget = (_NativePreparationBudget(host_budget, rows * rows * len(action["generators"]))
              if _native_probe else host_budget)
    start = tuple(tuple(flat[row * columns:(row + 1) * columns]) for row in range(rows))
    selected, left, coefficients = _factor_columns(start, prime, budget, native_probe=_native_probe)
    rank = len(selected)
    if not rank:
        def encode_zero(state):
            if tuple(state) != flat or any(type(value) is not int for value in state):
                raise ValueError("STATE_OUTSIDE_MATRIX_COLUMN_SPACE")
            return ()

        structure = MatrixStructure(rows, columns, (), (), _identity(rows), _identity(rows), (), (), (), (),
                                    "zero", "NOT_NEEDED")
        return AffineCoordinates.compile(prime, [()] * len(action["generators"]),
                                         [()] * len(action["generators"]), (), labels=graph.generator_names,
                                         encode=encode_zero, decode=lambda values: flat, _budget=host_budget,
                                         adapter_kind="matrix-structural", matrix_structure=structure, **limits)

    generators = tuple(tuple(tuple(move["matrix"][row * rows + column] % prime for column in range(rows))
                             for row in range(rows)) for move in action["generators"])
    change = inverse = _identity(rows)
    transformed, search = generators, "NOT_NEEDED"
    upper = _upper(generators)
    # A triangular matrix with nonunit diagonal cannot have a full
    # unipotent flag. Its restriction to an invariant seed space can.
    if not upper or (not _native_probe and rank < rows
                     and any(g[i][i] != 1 for g in generators for i in range(rows))):
        try:
            allowance = (min(_V1_FLAG_WORK, budget.remaining) if _native_probe else maximum_basis_work)
            probe = budget if allowance is None else _ProbeBudget(budget, allowance)
            result = _unitriangular_basis(generators, prime, probe, seed=None if _native_probe else left,
                                          native_probe=_native_probe)
        except _BasisSearchLimit:
            result, search = None, "BUDGET_FALLBACK"
        else:
            search = "CERTIFIED" if result is not None else "NO_COMMON_UNITRIANGULAR_FLAG"
        if result is not None:
            change, inverse, transformed, active = result
            if active < rows:
                search = "CERTIFIED_SEED_FLAG"
    if rank == rows:
        # Right normalization makes the transformed full-rank start identity.
        right = _product((_native_inverse if _native_probe else _inverse)(left, prime, budget), change, prime, budget)
        right_inverse = _product(inverse, left, prime, budget)
    else:
        right = right_inverse = _identity(rank)
    projected = _product(inverse, left, prime, budget)
    origin = _product(projected, right, prime, budget)
    variable = _variable_mask(transformed, origin, prime, budget)
    if (not _native_probe and rank < rows and variable
            and (upper or search in ("CERTIFIED", "CERTIFIED_SEED_FLAG"))):
        trial, reverse = _flag_column_chart(projected, prime, budget)
        if trial != right:
            candidate = _product(projected, trial, prime, budget)
            mask = _variable_mask(transformed, candidate, prime, budget)
            old_cost = _chart_cost(change, inverse, right, right_inverse, coefficients, variable, prime, budget)
            new_cost = _chart_cost(change, inverse, trial, reverse, coefficients, mask, prime, budget)
            if new_cost < old_cost:
                right, right_inverse, origin, variable = trial, reverse, candidate, mask
    maximum_dimension = limits.get("maximum_dimension", MAX_MATRIX_AMBIENT_ELEMENTS)
    if (type(maximum_dimension) is not int or maximum_dimension < 1
            or len(variable) > min(maximum_dimension, MAX_MATRIX_AMBIENT_ELEMENTS)):
        raise ValueError("AFFINE_DIMENSION_LIMIT")
    flat_origin = tuple(value for row in origin for value in row)
    constants = tuple((index, value) for index, value in enumerate(flat_origin) if index not in variable)

    def encode(state):
        state = _vector(state, rows * columns, prime)
        physical = tuple(tuple(state[row * columns:(row + 1) * columns]) for row in range(rows))
        physical_left = tuple(tuple(row[column] for column in selected) for row in physical)
        # Codecs run after compilation: arithmetic is finite on bounded shapes,
        # but must not consume the already-completed compilation work budget.
        direct = _Unmetered()
        if _product(physical_left, coefficients, prime, direct) != physical:
            raise ValueError("STATE_OUTSIDE_MATRIX_COLUMN_SPACE")
        mapped = _product(_product(inverse, physical_left, prime, direct), right, prime, direct)
        values = tuple(value for row in mapped for value in row)
        if any(values[index] != value for index, value in constants):
            raise ValueError("STATE_OUTSIDE_MATRIX_CONSTANT_MASK")
        return tuple(values[index] for index in variable)

    def decode(values):
        values = _vector(values, len(variable), prime)
        expanded = list(flat_origin)
        for index, value in zip(variable, values):
            expanded[index] = value
        mapped = tuple(tuple(expanded[row * rank:(row + 1) * rank]) for row in range(rows))
        direct = _Unmetered()
        physical_left = _product(_product(change, mapped, prime, direct), right_inverse, prime, direct)
        physical = _product(physical_left, coefficients, prime, direct)
        return tuple(value for row in physical for value in row)

    _check_map_storage(len(variable), len(transformed), host_budget)
    matrices, translations = [], []
    for matrix in transformed:
        budget.charge(len(variable) ** 2 + len(variable) * rows)
        matrices.append(tuple(tuple(matrix[target // rank][source // rank] if target % rank == source % rank else 0
                                    for source in variable) for target in variable))
        translations.append(tuple(sum(matrix[target // rank][source] * origin[source][target % rank]
                                      for source in range(rows) if source * rank + target % rank not in variable) % prime
                                  for target in variable))
    kind = ("unitriangular" if all(matrix[i][i] == 1 for matrix in transformed for i in range(rows))
            else "triangular") if _upper(transformed) else "general-fixed-mask"
    structure = MatrixStructure(rows, columns, selected, coefficients, change, inverse, right, right_inverse,
                                variable, constants, kind, search)
    return AffineCoordinates.compile(prime, matrices, translations, tuple(flat_origin[index] for index in variable),
                                     labels=graph.generator_names, encode=encode, decode=decode, _budget=host_budget,
                                     adapter_kind="matrix-structural", matrix_structure=structure, **limits)


class _Unmetered:
    """Bounded runtime codec arithmetic; does not mutate compile receipt state."""
    @staticmethod
    def charge(work=1):
        pass
