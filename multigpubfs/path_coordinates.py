"""Lossless column coordinates for labeled matrix path searches."""

from math import gcd

from .affine_coordinates import AffineBudgetExceeded, _Budget, _matrix_field
from .graph_definition import GraphDefinition, I64_MAX, I64_MIN, wrap_i64
from .matrix_coordinates import MAX_MATRIX_SOURCE_ELEMENTS, _Unmetered, _factor_columns, _product


def _select(state, width, columns):
    return [state[base + column] for base in range(0, len(state), width) for column in columns]


def _as_rows(state, width):
    return tuple(tuple(state[i:i + width]) for i in range(0, len(state), width))


def _canonical(x, modulo):
    return type(x) is int and (0 <= x < modulo if modulo else I64_MIN <= x <= I64_MAX)


def _expand(state, coefficients, modulo, budget):
    matrix = _product(_as_rows(state, len(coefficients)), coefficients, modulo or 1 << 64, budget)
    if not modulo:
        return [wrap_i64(value) for row in matrix for value in row]
    return [value for row in matrix for value in row]


def restore_path_state(state, evidence):
    """Expand a native row-major state in the submitted column order."""
    if evidence is None:
        return list(state)
    width, original = evidence["native_columns"], evidence["original_columns"]
    if evidence["schema"] != 1 or width < 1 or len(state) != evidence["rows"] * width:
        raise ValueError("PATH_COLUMN_LAYOUT")
    if evidence["kind"] in ("matrix_dependent_columns", "matrix_ring_columns"):
        ring = evidence["kind"] == "matrix_ring_columns"
        modulo = evidence["modulo" if ring else "prime"]
        coefficients = evidence["coefficients"]
        if (type(modulo) is not int or not (ring and modulo == 0 or 2 <= modulo <= 1 << 31)
                or len(coefficients) != width
                or any(len(row) != original for row in coefficients)
                or any(not _canonical(x, modulo) for row in coefficients for x in row)
                or any(not _canonical(x, modulo) for x in state)):
            raise ValueError("PATH_COLUMN_LAYOUT")
        return _expand(state, coefficients, modulo, _Unmetered())
    mapping = evidence.get("column_map", ())
    if (evidence["kind"] != "matrix_equal_columns" or len(mapping) != original
            or any(type(i) is not int or not 0 <= i < width for i in mapping)):
        raise ValueError("PATH_COLUMN_LAYOUT")
    return _select(state, width, mapping)


def _ring_factor(action, start, distinct, budget):
    """Reduce X by invertible row operations only, including over Z/2**64."""
    rows, width = action["rows"], action["cols"]
    moves = action["generators"]
    modulo = moves[0]["modulo"]
    budget.charge(rows * rows * len(moves))
    if any(g["modulo"] != modulo for g in moves) or any(not _canonical(x, modulo) for x in start):
        return None
    # Only powers of two divide the wrapping modulus. Otherwise every
    # original signed dot product must fit before the final reduction.
    if modulo & (modulo - 1) and any(
        sum(abs(x) for x in g["matrix"][i:i + rows]) * (modulo - 1) > I64_MAX
        for g in moves for i in range(0, rows * rows, rows)
    ):
        return None
    q = modulo or 1 << 64
    reduced = [[x % q for x in row] for row in _as_rows(start, width)]
    selected = []
    for k in range(rows):
        # A skipped nonunit column can acquire a unit after elimination.
        # Earlier pivot columns are already zero in every remaining row.
        pivot, nonzero = None, False
        for j in range(width):
            for i in range(k, rows):
                budget.charge()
                value = reduced[i][j]
                if value:
                    nonzero = True
                    if gcd(value, q) == 1:
                        pivot = i, j
                        break
            if pivot is not None:
                break
        if pivot is None:
            if nonzero:
                return None
            break
        if k + 1 >= distinct:
            return None
        i, j = pivot
        selected.append(j)
        reduced[k], reduced[i] = reduced[i], reduced[k]
        budget.charge(width + rows)
        inverse = pow(reduced[k][j], -1, q)
        reduced[k] = [x * inverse % q for x in reduced[k]]
        for i, row in enumerate(reduced):
            if i != k and row[j]:
                budget.charge(width)
                factor = row[j]
                reduced[i] = [(x - factor * y) % q for x, y in zip(row, reduced[k])]

    # E X = [C; 0] and E X[:, J] = [I; 0]. Check both identities directly
    # in the input representation before discarding any coordinate.
    if not selected:
        return None
    budget.charge(len(selected) * width)
    coefficients = reduced[:len(selected)]
    if not modulo:
        coefficients = [[wrap_i64(x) for x in row] for row in coefficients]
    if any(row[j] != int(i == t) for i, row in enumerate(coefficients) for t, j in enumerate(selected)):
        return None
    if _expand(_select(start, width, selected), coefficients, modulo, budget) != start:
        return None
    return selected, coefficients, modulo


def _linear_projection(graph, targets, action, start, distinct, budget):
    """Prove X = X[:, J] C, and therefore G X = (G X[:, J]) C for every label."""
    rows, width = action["rows"], action["cols"]
    if (graph.state_elements > MAX_MATRIX_SOURCE_ELEMENTS
            or rows * rows * graph.generator_count > budget.remaining):
        return None
    budget.charge(graph.state_elements)
    validated = _matrix_field(graph, budget, MAX_MATRIX_SOURCE_ELEMENTS)
    if validated is not None:
        modulo, _, flat = validated
        # _factor_columns verifies the exact seed reconstruction and C[:, J] = I.
        selected, _, coefficients = _factor_columns(_as_rows(flat, width), modulo, budget)
        if not 0 < len(selected) < distinct:
            return None
        layout = dict(kind="matrix_dependent_columns", prime=modulo)
    else:
        factor = _ring_factor(action, start, distinct, budget)
        if factor is None:
            return None
        selected, coefficients, modulo = factor
        layout = dict(kind="matrix_ring_columns", modulo=modulo)
    projected = []
    for target in targets:
        budget.charge(graph.state_elements)
        if len(target) != graph.state_elements or any(not _canonical(x, modulo) for x in target):
            return None
        compact = _select(target, width, selected)
        if _expand(compact, coefficients, modulo, budget) != list(target):
            return None
        projected.append(tuple(compact))
    budget.charge(0)
    return list(selected), projected, dict(layout, coefficients=[list(row) for row in coefficients])


def compile_path_coordinates(graph, targets, *, maximum_work=250_000, deadline=None):
    """Project a normalized graph and its entire ordered list of flat targets.

    Left multiplication applies the same dot product independently to each
    column, including signed wrapping and the generator's own final modulus.
    Thus copying a column commutes with every labeled step, even for mod=0.
    The inverse copy is exact on the start and must also be exact on every
    target. No generator, loop, target ID or word is removed by projection.

    The optional linear factorization uses a deterministic work allowance so
    ranks compiling the same query make the same choice. A coordinator can
    additionally pass an absolute monotonic deadline for this extra work.
    """
    definition = graph.to_dict()
    action, start = definition["action"], definition["start"]
    if action["kind"] != "matrix" or action["cols"] == 1:
        return graph, targets, None

    rows, width = action["rows"], action["cols"]
    classes, representatives, mapping = {}, [], []
    for column in range(width):
        # Dict membership compares the entire tuple even on a hash collision.
        slot = classes.setdefault(tuple(start[column::width]), len(classes))
        if slot == len(representatives):
            representatives.append(column)
        mapping.append(slot)
    distinct = len(representatives)
    linear = None
    if distinct > 1 and maximum_work != 0:
        try:
            linear = _linear_projection(graph, targets, action, start, distinct,
                                        _Budget(maximum_work, deadline, None))
        except AffineBudgetExceeded:
            # A partial basis never replaces the independently proven copy map.
            pass
    if linear is not None:
        representatives, native_targets, layout = linear
    else:
        if distinct == width:
            return graph, targets, None
        layout = dict(kind="matrix_equal_columns", column_map=mapping)
        native_targets = []
        for target in targets:
            if len(target) != len(start):
                return graph, targets, None
            compact = _select(target, width, representatives)
            for index, value in enumerate(target):
                if (type(value) is not int or not I64_MIN <= value <= I64_MAX
                        or value != compact[(index // width) * distinct + mapping[index % width]]):
                    return graph, targets, None
            native_targets.append(tuple(compact))

    # to_dict makes a private copy, including all generator IDs and bounds.
    size = len(representatives)
    action["cols"] = size
    definition["start"] = _select(start, width, representatives)
    native = GraphDefinition.from_dict(definition)
    evidence = dict(
        schema=1, rows=rows, original_columns=width, **layout,
        native_columns=size, representative_columns=representatives,
        original_graph_sha256=graph.digest(), native_graph_sha256=native.digest(),
        original_state_elements=graph.state_elements, native_state_elements=native.state_elements,
    )
    return native, native_targets, evidence
