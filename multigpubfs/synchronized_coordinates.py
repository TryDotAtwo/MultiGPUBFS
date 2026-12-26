"""Certified projections of labelled permutation actions.

A retained orbit can cover a different orbit. For a map p from the
retained positions to the removed ones, p(g(j)) = g(p(j)) and
x[p(j)] = f(x[j]) at the root imply the same equality after every word.
The complete fibres matter for reverse roots, including unreachable ones.
"""
from collections import Counter, deque
from time import monotonic

from .graph_definition import GraphDefinition
from .permutation_coordinates import position_components


class _Limit(Exception):
    pass


def _cover(source, block, seed, moves, check):
    # A map of transitive finite actions is onto with equally sized fibres.
    # Equal source symbols have to induce equal target symbols. In particular
    # each target symbol must have enough preimages to accommodate its fibre.
    multiplicity, remainder = divmod(len(source), len(block))
    if remainder:
        return None
    source_counts = Counter(seed[j] for j in source)
    target_counts = Counter(seed[i] for i in block)
    if (len(source_counts) < len(target_counts) or
            max(source_counts.values()) > multiplicity * max(target_counts.values())):
        return None
    if (len(source_counts) == len(target_counts)
            and sorted(source_counts.values()) != sorted(multiplicity * x for x in target_counts.values())):
        return None
    # A single anchor determines a candidate on the entire source. Restrict
    # images only by necessary conditions, never by the order of the labels.
    anchor = max(source, key=lambda j: source_counts[seed[j]])
    for root in block:
        check()
        if multiplicity * target_counts[seed[root]] < source_counts[seed[anchor]]:
            continue
        image = {anchor: root}
        labels = {}
        pending = [anchor]
        while pending:
            check()
            j = pending.pop()
            i = image[j]
            if labels.setdefault(seed[j], seed[i]) != seed[i]:
                break
            for move in moves:
                a, b = move[j], move[i]
                if a not in image:
                    image[a] = b
                    pending.append(a)
                elif image[a] != b:
                    break
            else:
                continue
            break
        else:
            if len(image) == len(source) and set(image.values()) == set(block):
                # Legacy one-to-one copies were ordered by target. Schema 4
                # stores every source of each fibre, keeping a total decoder.
                pairs = sorted((i, j) for j, i in image.items())
                return dict(positions=[i for i, _ in pairs], sources=[j for _, j in pairs],
                            labels=[[x, y] for x, y in sorted(labels.items())])
    return None


def _stable_positions(reps, seed, moves, check):
    """Coarsest stable seed-colour partition on a closed set of positions.

    Permutations map a partition to one of the same cardinality. Refinement
    by forward images suffices for stability in both directions. If the old
    splitter was already processed, the larger child's image is determined
    by subtraction. A position is therefore processed O(log n) times.
    """
    cells, ids, owner = [], {}, {}
    for i in reps:
        c = ids.setdefault(seed[i], len(cells))
        if c == len(cells):
            cells.append(set())
        cells[c].add(i)
        owner[i] = c
    if len(cells) == len(reps):
        return {}
    largest = max(range(len(cells)), key=lambda c: len(cells[c]))
    pending = deque(c for c in range(len(cells)) if c != largest)
    queued = set(pending)
    while pending and len(cells) < len(reps):
        current = pending.popleft()
        queued.remove(current)
        splitter = tuple(cells[current])
        for g in moves:
            check()
            hits = {}
            for j in splitter:
                i = g[j]
                hits.setdefault(owner[i], []).append(i)
            for c, touched in hits.items():
                if len(touched) == len(cells[c]):
                    continue
                new = len(cells)
                cells[c].difference_update(touched)
                cells.append(set(touched))
                for i in touched:
                    owner[i] = new
                todo = new if c in queued or len(touched) <= len(cells[c]) else c
                pending.append(todo)
                queued.add(todo)
    first = [min(group) for group in cells]
    return {i: first[owner[i]] for i in reps if i != first[owner[i]]}


def _lower(data, reps, equal):
    index = {i: j for j, i in enumerate(reps)}
    index.update((i, index[j]) for i, j in equal.items())
    # The caller owns this private graph definition. Preserve label order,
    # duplicates, output name and any independent bound on reachable states.
    data["start"] = [data["start"][i] for i in reps]
    data["action"].update(degree=len(reps),
                          generators=[[index[g[i]] for i in reps] for g in data["action"]["generators"]])
    return GraphDefinition.from_dict(data)


def _certificate(graph, native, reps, copies, equal, constants):
    proof = dict(schema=1, kind="synchronized_permutation", representative_positions=reps,
                 original_graph_sha256=graph.digest(), native_graph_sha256=native.digest(),
                 original_state_elements=graph.state_elements, native_state_elements=len(reps), copies=copies)
    if equal:
        proof.update(schema=2, equal_positions=[[i, j] for i, j in equal.items()])
    if constants:
        proof.update(schema=3, constant_positions=constants)
    if any(len(set(copy["positions"])) < len(copy["positions"]) for copy in copies):
        proof.update(schema=4)
    return proof

def compile_synchronized(graph, deadline=None, *, refine=True, omit_constants=True):
    if graph.action_kind != "permutation":
        return graph, None

    def check():
        if deadline is not None and monotonic() >= deadline:
            raise _Limit

    try:
        check()
        n = graph.state_elements
        data = graph.to_dict()
        seed, moves = data["start"], data["action"]["generators"]
        blocks = position_components(n, moves, check=check)
        constants = []
        if refine and omit_constants:
            active = [b for b in blocks if any(seed[i] != seed[b[0]] for i in b)]
            # Preserve symbol-plane storage for independent reverse roots of
            # actions with no nonconstant component.
            if not active:
                return graph, None
            if len(active) < len(blocks):
                live = {i for b in active for i in b}
                constants = [[i, seed[i]] for i in range(n) if i not in live]
                blocks = active
        # A cover can only decrease size, then alphabet cardinality. If a
        # potential source was itself removed, compose its map with the
        # earlier one. Thus retained sources suffice, even when tied.
        ordered = sorted((b for b in blocks if len(b) > 1),
                         key=lambda b: (-len(b), -len({seed[i] for i in b})))
        kept, copies = {}, []
        for block in ordered:
            check()
            candidates = (source for size, group in kept.items()
                          if size % len(block) == 0 and (refine or size == len(block)) for source in group)
            for source in candidates:
                copy = _cover(source, block, seed, moves, check)
                if copy is not None:
                    copies.append(copy)
                    break
            else:
                kept.setdefault(len(block), []).append(block)
        removed = {i for copy in copies for i in copy["positions"]}
        removed.update(i for i, _ in constants)
        reps = [i for i in range(n) if i not in removed]
        equal = _stable_positions(reps, seed, moves, check) if refine and ordered else {}
        if not copies and not equal and not constants:
            return graph, None
        check()
        reps = [i for i in reps if i not in equal]
        native = _lower(data, reps, equal)
        proof = _certificate(graph, native, reps, copies, equal, constants)
        check()
        return native, proof
    except _Limit:
        return graph, None


def _verify(graph, proof):
    """Rebuild the induced action, never the discovery order or its budget."""
    if (graph.action_kind != "permutation" or type(proof) is not dict
            or type(proof["schema"]) is not int or type(proof["original_state_elements"]) is not int
            or type(proof["native_state_elements"]) is not int):
        return None
    data = graph.to_dict()
    seed, moves = data["start"], data["action"]["generators"]
    n = len(seed)

    def position(i):
        return type(i) is int and 0 <= i < n

    def pairs(entries):
        return (type(entries) is list and all(type(pair) is list and len(pair) == 2
                and all(type(i) is int for i in pair) for pair in entries))

    reps, copies = proof["representative_positions"], proof["copies"]
    constants, equal_rows = proof.get("constant_positions", []), proof.get("equal_positions", [])
    if (type(reps) is not list or not 0 < len(reps) < n or not all(map(position, reps))
            or sorted(set(reps)) != reps or type(copies) is not list
            or not pairs(constants) or not pairs(equal_rows)):
        return None
    root = {i: i for i in reps}
    equal = {}
    for i, j in equal_rows:
        if i in root or not position(i) or root.get(j) != j or seed[i] != seed[j]:
            return None
        root[i] = equal[i] = j
    for i, j in root.items():
        for g in moves:
            if g[i] not in root or root[g[i]] != root.get(g[j]):
                return None
    occupied = set(root)
    fixed = set()
    for i, x in constants:
        if not position(i) or i in occupied or seed[i] != x:
            return None
        fixed.add(i)
        occupied.add(i)
    if any(g[i] not in fixed or seed[g[i]] != seed[i] for i in fixed for g in moves):
        return None
    for copy in copies:
        if type(copy) is not dict or copy.keys() != {"positions", "sources", "labels"}:
            return None
        targets, sources, labels = copy["positions"], copy["sources"], copy["labels"]
        if (type(targets) is not list or type(sources) is not list or not sources
                or len(sources) != len(targets) or len(sources) > len(root)
                or not all(map(position, targets)) or not all(map(position, sources))
                or not pairs(labels)):
            return None
        image = dict(zip(sources, targets))
        covered = set(targets)
        if (len(image) != len(sources) or not image.keys() <= root.keys() or occupied & covered
                or any(image.get(g[j]) != g[i] for j, i in image.items() for g in moves)):
            return None
        table = {}
        for j, i in image.items():
            if table.setdefault(seed[j], seed[i]) != seed[i]:
                return None
        if labels != [[x, y] for x, y in sorted(table.items())]:
            return None
        occupied.update(covered)
    if len(occupied) != n:
        return None
    native = _lower(data, reps, equal)
    if proof != _certificate(graph, native, reps, copies, equal, constants):
        return None
    return native


def verified_synchronized_graph(graph, proof):
    """Accept any certified decomposition, including historical schemas 1–3."""
    try:
        return _verify(graph, proof)
    except (KeyError, TypeError, ValueError, IndexError):
        return None


def restore_synchronized(row, proof):
    full = [None] * proof["original_state_elements"]
    for i, value in zip(proof["representative_positions"], row, strict=True):
        full[i] = value
    for i, value in proof.get("constant_positions", ()):
        full[i] = value
    for i, j in proof.get("equal_positions", ()):
        full[i] = full[j]
    for copy in proof["copies"]:
        labels = dict(copy["labels"])
        for i, j in zip(copy["positions"], copy["sources"], strict=True):
            if full[j] not in labels:
                raise ValueError("INVALID_SYNCHRONIZED_STATE")
            value = labels[full[j]]
            if full[i] is not None and (proof["schema"] != 4 or full[i] != value):
                raise ValueError("INVALID_SYNCHRONIZED_STATE")
            full[i] = value
    if None in full:
        raise ValueError("INVALID_SYNCHRONIZED_STATE")
    return full
