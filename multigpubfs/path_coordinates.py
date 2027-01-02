"""Exact column and byte coordinates for labeled native path searches."""

from math import gcd
from time import monotonic

from .affine_coordinates import AffineBudgetExceeded, _Budget, _matrix_field
from .graph_definition import GraphDefinition, I64_MAX, I64_MIN, wrap_i64
from .matrix_coordinates import MAX_MATRIX_SOURCE_ELEMENTS, _Unmetered, _factor_columns, _product
from .synchronized_coordinates import compile_synchronized, restore_synchronized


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


def _symbol_planes(definition, targets, budget, bidirectional):
    """The same gather in each digit plane commutes with every labeled move."""
    start = definition["start"]
    n = len(start)
    # Up to 24 elements use the raw path ABI even for a byte alphabet.
    if n <= 24:
        return None
    action = definition["action"]
    budget.charge(n)
    byte_start = all(0 <= x <= 255 for x in start)
    # Forward lookup compares i64 goals directly against byte rows. Reverse
    # roots are inserted into a second arena with the same width as the first.
    if byte_start and not bidirectional:
        return None
    # Use stable first occurrence. Include targets outside the start alphabet
    # so a reverse search also has an injective representation of its roots.
    codes = dict.fromkeys(start)
    for state in targets:
        budget.charge(n)
        if len(state) != n or any(not _canonical(x, 0) for x in state):
            return None
        codes.update(dict.fromkeys(state))
    if byte_start and all(0 <= x <= 255 for x in codes):
        return None
    digits = max(1, ((len(codes) - 1).bit_length() + 7) // 8)
    width = n * digits
    if digits >= 8 or width >= 1 << 32:
        return None
    generators = action["generators"]
    budget.charge(width * (1 + len(targets) + len(generators)))
    alphabet = list(codes)
    codes = {x: i for i, x in enumerate(alphabet)}

    def encode(state):
        budget.charge(0)
        return [(codes[x] >> (8 * j)) & 255 for j in range(digits) for x in state]

    definition["start"] = encode(start)
    action["degree"] = width
    if digits > 1:
        for label, move in enumerate(generators):
            budget.charge(0)
            generators[label] = [offset + i for offset in range(0, width, n) for i in move]
    encoded = [tuple(encode(t)) for t in targets]
    budget.charge(0)
    return (GraphDefinition.from_dict(definition), encoded,
            dict(kind="permutation_byte_planes", alphabet=alphabet, planes=digits))


def restore_path_state(state, evidence):
    """Expand a native state in the submitted coordinate order."""
    if evidence is None:
        return list(state)
    if evidence.get("kind") == "synchronized_permutation":
        row = restore_path_state(state, evidence.get("storage_coordinates"))
        return restore_synchronized(row, evidence)
    if evidence.get("kind") == "permutation-rooted-binary-span-v1":
        from .permutation_binary_hull import decode_binary_hull_state
        return decode_binary_hull_state(state,evidence)
    if evidence.get("kind") == "permutation_byte_planes":
        n, digits, symbols = evidence["original_state_elements"], evidence["planes"], evidence["alphabet"]
        if (evidence["schema"] != 1 or type(n) is not int or n <= 0
                or type(digits) is not int or not 1 <= digits < 8 or len(state) != n * digits
                or evidence["native_state_elements"] != len(state)
                or any(not _canonical(x, 256) for x in state)
                or any(not _canonical(x, 0) for x in symbols) or len(set(symbols)) != len(symbols)):
            raise ValueError("PATH_SYMBOL_LAYOUT")
        codes = [sum(state[j*n + i] << (8*j) for j in range(digits)) for i in range(n)]
        if any(i >= len(symbols) for i in codes):
            raise ValueError("PATH_SYMBOL_LAYOUT")
        return [symbols[i] for i in codes]
    if evidence["kind"] == "matrix_affine_columns":
        base = restore_path_state(state, dict(evidence, kind="matrix_ring_columns"))
        offset, modulus = evidence["offset"], evidence["modulo"]
        if len(offset) != len(base) or any(not _canonical(x, modulus) for x in offset):
            raise ValueError("PATH_COLUMN_LAYOUT")
        return [(x+k) % modulus if modulus else wrap_i64(x+k) for x, k in zip(base, offset)]
    if evidence["kind"] == "matrix_fixed_basis":
        basis = restore_path_state(state, evidence["insert_constants"])
        return restore_path_state(basis, evidence["expand_basis"])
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
    if evidence["kind"] == "matrix_fixed_columns":
        constants = evidence["fixed_columns"]
        if (len(mapping) != original or not constants
                or any(type(j) is not int or not -len(constants) <= j < width for j in mapping)
                or any(len(column) != evidence["rows"] or any(not _canonical(x, 0) for x in column)
                       for column in constants)):
            raise ValueError("PATH_COLUMN_LAYOUT")
        return [state[i * width + j] if j >= 0 else constants[-1-j][i]
                for i in range(evidence["rows"]) for j in mapping]
    if (evidence["kind"] != "matrix_equal_columns" or len(mapping) != original
            or any(type(i) is not int or not 0 <= i < width for i in mapping)):
        raise ValueError("PATH_COLUMN_LAYOUT")
    return _select(state, width, mapping)


def _ring_factor(action, start, distinct, budget, *, differences=None):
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
    if differences is not None:
        start = differences
        rows = len(start) // width
    divisor = 1
    if differences is not None:
        # D = g E modulo q. D[:, J] C = D iff E[:, J] C = E mod q/g.
        # Only the coefficient search changes ring. Keep the original
        # modulus for verification, offsets, target checks and native steps.
        budget.charge(len(start))
        divisor = q
        for value in start:
            divisor = gcd(divisor, value)
            if divisor == 1:
                break
        if divisor == q:
            return None
        q //= divisor
    reduced = [[(x // divisor) % q for x in row] for row in _as_rows(start, width)]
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


def _affine_columns(graph, targets, action, start, best, budget):
    """Factor the stacked (G-I)X. Residual columns then lie in every ker(G-I).

    For any word W, X = X[:, J] C + K implies W X = (W X[:, J]) C + K.
    The common ring and wrapping checks in _ring_factor apply to X and K.
    """
    width = action["cols"]
    if best <= 1 or len(start) > MAX_MATRIX_SOURCE_ELEMENTS:
        return None
    budget.charge(graph.generator_count * len(start) * (action["rows"] + 2))
    modulo = action["generators"][0]["modulo"]
    reduce_value = (lambda x: x % modulo) if modulo else wrap_i64
    delta = []
    for label in range(graph.generator_count):
        budget.charge(0)
        child = graph.successor(start, label)
        delta.extend(reduce_value(y-x) for x, y in zip(start, child, strict=True))
    factor = _ring_factor(action, start, best, budget, differences=delta)
    if factor is None:
        return None
    selected, coefficients, modulo = factor
    base = _expand(_select(start, width, selected), coefficients, modulo, budget)
    offset = [reduce_value(x-y) for x, y in zip(start, base, strict=True)]
    compact = []
    for target in targets:
        budget.charge(len(start))
        if len(target) != len(start) or any(not _canonical(x, modulo) for x in target):
            return None
        row = _select(target, width, selected)
        decoded = _expand(row, coefficients, modulo, budget)
        if any(reduce_value(x+k) != y for x, k, y in zip(decoded, offset, target, strict=True)):
            return None
        compact.append(tuple(row))
    return selected, compact, dict(kind="matrix_affine_columns", coefficients=coefficients,
                                   modulo=modulo, offset=offset)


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


def compile_native_path_coordinates(graph, targets, *, deadline, byte_planes, bidirectional, allow_binary_hull=True):
    """Only project when every target lies in the same equivariant image.

    The invariant binary offer is optional in maxmemory. Raw native
    path memory has no packed-hull live comparison here, so require
    a strict resident row-byte gain with no immutable map expansion.
    """
    options = dict(deadline=deadline, byte_planes=byte_planes, bidirectional=bidirectional)
    baseline=None
    if graph.action_kind == "permutation":
        reduced, proof = compile_synchronized(graph, deadline)
        if proof is not None:
            projected = []
            for target in targets:
                if deadline is not None and monotonic() >= deadline:
                    return graph, targets, None
                if len(target) != graph.state_elements:
                    break
                row = tuple(target[i] for i in proof["representative_positions"])
                try:
                    if restore_synchronized(row, proof) != list(target):
                        break
                except ValueError:
                    break
                projected.append(row)
            else:
                native, roots, storage = compile_path_coordinates(reduced, projected, **options)
                if storage is not None:
                    proof.update(storage_coordinates=storage,
                                 native_graph_sha256=storage["native_graph_sha256"],
                                 native_state_elements=native.state_elements)
                baseline=native,roots,proof
    if baseline is None:baseline=compile_path_coordinates(graph, targets, **options)
    if allow_binary_hull and graph.action_kind=="permutation" and byte_planes:
        offer=compile_binary_native_path_offer(graph,targets,baseline[0],deadline)
        if offer is not None:return offer
    return baseline


def compile_binary_native_path_offer(graph, targets, baseline, deadline):
    """One optional compact offer using the already admitted raw baseline."""
    from .permutation_binary_hull import compile_permutation_binary_hull,raw_path_geometry_dominates

    if deadline is not None and monotonic()>=deadline:return None
    chart=compile_permutation_binary_hull(graph,deadline)
    if chart is None or not raw_path_geometry_dominates(chart,baseline):return None
    roots=[]
    try:
        for target in targets:
            if deadline is not None and monotonic()>=deadline:return None
            roots.append(tuple(chart.encode(target)))
        if deadline is not None and monotonic()>=deadline:return None
        # Original permutations restrict to bijections of this finite
        # invariant hull, so reverse paths preserve the same label IDs.
        return chart.graph,roots,chart.proof()
    except (ValueError,MemoryError):return None


def _omit_fixed_columns(graph, targets, representatives, mapping, best, budget):
    """Each left action preserves a column fixed by every individual label."""
    action = graph.action
    rows = action["rows"]
    width = graph.state_elements // rows
    seed = graph.start
    # Preserve the original native domain for noncanonical modular roots.
    limit = min((g["modulo"] for g in action["generators"] if g["modulo"]), default=0)
    if limit and any(not _canonical(x, limit) for x in seed):
        return None
    moving = set()
    for label in range(graph.generator_count):
        budget.charge(rows * len(seed))
        child = graph.successor(seed, label)
        moving.update(i % width for i, value in enumerate(child) if value != seed[i])
    kept = [j for j in representatives if j in moving]
    if not kept or len(kept) >= best:
        return None
    constants, slots = [], {}
    for j in representatives:
        if j in moving:
            slots[j] = len(slots) - len(constants)
        else:
            constants.append(seed[j::width])
            slots[j] = -len(constants)
    encoded = [slots[representatives[j]] for j in mapping]
    projected = []
    for target in targets:
        budget.charge(len(seed))
        if len(target) != len(seed):
            return None
        compact = _select(target, width, kept)
        for index, value in enumerate(target):
            row, column = divmod(index, width)
            slot = encoded[column]
            expected = compact[row * len(kept) + slot] if slot >= 0 else seed[index]
            if not _canonical(value, 0) or expected != value:
                return None
        projected.append(tuple(compact))
    return kept, projected, dict(kind="matrix_fixed_columns", column_map=encoded, fixed_columns=constants)


def compile_path_coordinates(graph, targets, *, maximum_work=None, deadline=None, byte_planes=False,
                             bidirectional=False, omit_fixed=True, combine_fixed=True, affine_columns=True):
    """Project a normalized graph and its entire ordered list of flat targets.

    Left multiplication applies the same dot product independently to each
    column, including signed wrapping and the generator's own final modulus.
    Thus copying a column commutes with every labeled step, even for mod=0.
    The inverse copy is exact on the start and must also be exact on every
    target. No generator, loop, target ID or word is removed by projection.

    The matrix probe defaults to 250,000 units. Byte planes need one scan of
    start and targets and at most seven output digits per input coordinate,
    including each generator. An explicit work limit overrides either default.
    A coordinator can additionally pass an absolute monotonic deadline.
    """
    definition = graph.to_dict()
    action, start = definition["action"], definition["start"]
    if byte_planes and action["kind"] == "permutation" and maximum_work != 0:
        if maximum_work is None:
            maximum_work = 8 * len(start) * (1 + len(targets) + len(action["generators"]))
        budget = _Budget(maximum_work, deadline, None)
        try:
            result = _symbol_planes(definition, targets, budget, bidirectional)
            if result is None:
                return graph, targets, None
            native, encoded, layout = result
            budget.charge(0)
            proof = dict(
                schema=1, **layout, original_graph_sha256=graph.digest(), native_graph_sha256=native.digest(),
                original_state_elements=graph.state_elements, native_state_elements=native.state_elements,
            )
            budget.charge(0)
            return native, encoded, proof
        except AffineBudgetExceeded:
            return graph, targets, None
    if action["kind"] != "matrix" or action["cols"] == 1:
        return graph, targets, None

    if maximum_work is None:
        maximum_work = 250_000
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
            budget = _Budget(maximum_work, deadline, None)
            linear = _linear_projection(graph, targets, action, start, distinct, budget)
            if omit_fixed and (linear is None or len(linear[0]) > 1):
                fixed = _omit_fixed_columns(graph, targets, representatives, mapping, distinct, budget)
                basis = linear
                if fixed and (not basis or len(fixed[0]) < len(basis[0])):
                    linear = fixed
                if combine_fixed and fixed and basis:
                    # Each selected column is itself a column of the original
                    # state. Constant ones need no storage even inside X[:, J].
                    selected, _, expansion = basis
                    changing = set(fixed[0])
                    live = [j for j in selected if representatives[mapping[j]] in changing]
                    if live and len(live) < len(linear[0]):
                        budget.charge(len(start) * (1 + len(targets)))
                        slots = {j: i for i, j in enumerate(live)}
                        constants = []
                        for j in selected:
                            if j not in slots:
                                constants.append(start[j::width])
                                slots[j] = -len(constants)
                        insert = dict(schema=1, kind="matrix_fixed_columns", rows=rows,
                                      original_columns=len(selected), native_columns=len(live),
                                      native_state_elements=rows * len(live), fixed_columns=constants,
                                      column_map=[slots[j] for j in selected])
                        expand = dict(schema=1, rows=rows, original_columns=width,
                                      native_columns=len(selected), native_state_elements=rows * len(selected),
                                      **expansion)
                        linear = (live, [tuple(_select(t, width, live)) for t in targets],
                                  dict(kind="matrix_fixed_basis", insert_constants=insert, expand_basis=expand))
            if affine_columns and omit_fixed and combine_fixed:
                better = _affine_columns(graph, targets, action, start,
                                         len(linear[0]) if linear else distinct, budget)
                if better is not None:
                    linear = better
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
