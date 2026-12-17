"""Lossless column coordinates for labeled matrix path searches."""

from .affine_coordinates import AffineBudgetExceeded, _Budget, _matrix_field
from .graph_definition import GraphDefinition, I64_MAX, I64_MIN
from .matrix_coordinates import MAX_MATRIX_SOURCE_ELEMENTS, _Unmetered, _factor_columns, _product


def _select(state, width, columns):
    return [state[base + column] for base in range(0, len(state), width) for column in columns]


def _as_rows(state, width):
    return tuple(tuple(state[i:i + width]) for i in range(0, len(state), width))


def _expand(state, coefficients, prime, budget):
    matrix = _product(_as_rows(state, len(coefficients)), coefficients, prime, budget)
    return [value for row in matrix for value in row]


def restore_path_state(state, evidence):
    """Expand a native row-major state in the submitted column order."""
    if evidence is None:
        return list(state)
    width, original = evidence["native_columns"], evidence["original_columns"]
    if evidence["schema"] != 1 or width < 1 or len(state) != evidence["rows"] * width:
        raise ValueError("PATH_COLUMN_LAYOUT")
    if evidence["kind"] == "matrix_dependent_columns":
        prime, coefficients = evidence["prime"], evidence["coefficients"]
        if (type(prime) is not int or prime < 2 or len(coefficients) != width
                or any(len(row) != original for row in coefficients)
                or any(type(x) is not int or not 0 <= x < prime for row in coefficients for x in row)
                or any(type(x) is not int or not 0 <= x < prime for x in state)):
            raise ValueError("PATH_COLUMN_LAYOUT")
        return _expand(state, coefficients, prime, _Unmetered())
    mapping = evidence.get("column_map", ())
    if (evidence["kind"] != "matrix_equal_columns" or len(mapping) != original
            or any(type(i) is not int or not 0 <= i < width for i in mapping)):
        raise ValueError("PATH_COLUMN_LAYOUT")
    return _select(state, width, mapping)


def _field_projection(graph, targets, rows, width, distinct, budget):
    """Certify X = X[:, J] C, and therefore G X = (G X[:, J]) C.

    The field check includes canonical input and the original signed dot
    product bound before reducing coefficients. Parity survives i64 wrapping.
    No assumption about the size of the reachable orbit is needed.
    """
    if (graph.state_elements > MAX_MATRIX_SOURCE_ELEMENTS
            or rows * rows * graph.generator_count > budget.remaining):
        return None
    budget.charge(graph.state_elements)
    validated = _matrix_field(graph, budget, MAX_MATRIX_SOURCE_ELEMENTS)
    if validated is None:
        return None
    prime, _, start = validated
    # _factor_columns verifies the exact seed reconstruction and C[:, J] = I.
    selected, _, coefficients = _factor_columns(_as_rows(start, width), prime, budget)
    if not 0 < len(selected) < distinct:
        return None
    projected = []
    for target in targets:
        budget.charge(graph.state_elements)
        if (len(target) != graph.state_elements
                or any(type(x) is not int or not 0 <= x < prime for x in target)):
            return None
        compact = _select(target, width, selected)
        if _expand(compact, coefficients, prime, budget) != list(target):
            return None
        projected.append(tuple(compact))
    budget.charge(0)
    return list(selected), projected, dict(
        kind="matrix_dependent_columns", prime=prime,
        coefficients=[list(row) for row in coefficients],
    )


def compile_path_coordinates(graph, targets, *, maximum_work=250_000, deadline=None):
    """Project a normalized graph and its entire ordered list of flat targets.

    Left multiplication applies the same dot product independently to each
    column, including signed wrapping and the generator's own final modulus.
    Thus copying a column commutes with every labeled step, even for mod=0.
    The inverse copy is exact on the start and must also be exact on every
    target. No generator, loop, target ID or word is removed by projection.

    The optional field factorization uses a deterministic work allowance so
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
    field = None
    if distinct > 1 and maximum_work != 0:
        try:
            field = _field_projection(graph, targets, rows, width, distinct,
                                      _Budget(maximum_work, deadline, None))
        except AffineBudgetExceeded:
            # A partial basis never replaces the independently proven copy map.
            pass
    if field is not None:
        representatives, native_targets, layout = field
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
