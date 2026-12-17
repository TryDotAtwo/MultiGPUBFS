"""Lossless column coordinates for labeled matrix path searches."""

from .graph_definition import GraphDefinition, I64_MAX, I64_MIN


def _select(state, width, columns):
    return [state[base + column] for base in range(0, len(state), width) for column in columns]


def restore_path_state(state, evidence):
    """Expand a native row-major state in the submitted column order."""
    if evidence is None:
        return list(state)
    width, mapping = evidence["native_columns"], evidence["column_map"]
    if (evidence["schema"] != 1 or evidence["kind"] != "matrix_equal_columns"
            or width < 1 or len(state) != evidence["rows"] * width
            or len(mapping) != evidence["original_columns"]
            or any(type(i) is not int or not 0 <= i < width for i in mapping)):
        raise ValueError("PATH_COLUMN_LAYOUT")
    return _select(state, width, mapping)


def compile_path_coordinates(graph, targets):
    """Project a normalized graph and its entire ordered list of flat targets.

    Left multiplication applies the same dot product independently to each
    column, including signed wrapping and the generator's own final modulus.
    Thus copying a column commutes with every labeled step, even for mod=0.
    The inverse copy is exact on the start and must also be exact on every
    target. No generator, loop, target ID or word is removed by projection.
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
    size = len(representatives)
    if size == width:
        return graph, targets, None

    native_targets = []
    for target in targets:
        if len(target) != len(start):
            return graph, targets, None
        compact = _select(target, width, representatives)
        for index, value in enumerate(target):
            if (type(value) is not int or not I64_MIN <= value <= I64_MAX
                    or value != compact[(index // width) * size + mapping[index % width]]):
                return graph, targets, None
        native_targets.append(tuple(compact))

    # to_dict makes a private copy, including all generator IDs and bounds.
    action["cols"] = size
    definition["start"] = _select(start, width, representatives)
    native = GraphDefinition.from_dict(definition)
    evidence = dict(
        schema=1, kind="matrix_equal_columns", rows=rows, original_columns=width,
        native_columns=size, representative_columns=representatives, column_map=mapping,
        original_graph_sha256=graph.digest(), native_graph_sha256=native.digest(),
        original_state_elements=graph.state_elements, native_state_elements=native.state_elements,
    )
    return native, native_targets, evidence
