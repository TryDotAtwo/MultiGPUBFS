"""Quotient redundant position blocks, retaining each labeled edge exactly."""

from time import monotonic

from .graph_definition import GraphDefinition
from .permutation_coordinates import position_components


def _match(block, source, seed, moves, charge):
    # On a transitive block the image of one position determines every
    # other image. Forward walks suffice since each move has finite order.
    for root in source:
        image = {block[0]: root}
        labels = {}
        pending = [block[0]]
        while pending:
            charge(len(moves) + 1)
            i = pending.pop()
            j = image[i]
            if labels.setdefault(seed[j], seed[i]) != seed[i]:
                break
            for move in moves:
                a, b = move[i], move[j]
                if a not in image:
                    image[a] = b
                    pending.append(a)
                elif image[a] != b:
                    break
            else:
                continue
            break
        else:
            if len(image) == len(block) and set(image.values()) == set(source):
                # image[g(i)] = g(image[i]) and seed[i] = f(seed[image[i]]).
                # Applying either side to a successor preserves the relation.
                return dict(positions=list(block), sources=[image[i] for i in block],
                            labels=[[x, y] for x, y in sorted(labels.items())])
    return None


class _Limit(Exception):
    pass


def _stable_positions(reps, seed, moves, charge):
    """Coarsest seed-colour partition respected by every labelled gather."""
    colours = {i: seed[i] for i in reps}
    count = len(set(colours.values()))
    while count < len(reps):
        charge(len(reps) * (1 + len(moves)))
        classes = {}
        refined = {}
        for i in reps:
            signature = (colours[i], *(colours[g[i]] for g in moves))
            refined[i] = classes.setdefault(signature, i)
        # Refinement never merges. Equal counts therefore certify stability,
        # including for inverse moves since each induced map is surjective.
        if len(classes) == count:
            return {i: j for i, j in refined.items() if i != j}
        colours, count = refined, len(classes)
    return {}


def compile_synchronized(graph, deadline=None, *, refine=True, omit_constants=True):
    n = graph.state_elements
    if (graph.action_kind != "permutation" or n < 4 or n > 4096
            or n * graph.generator_count > 100_000):
        return graph, None
    remaining = 500_000

    def charge(cost=1):
        nonlocal remaining
        remaining -= cost
        if remaining < 0 or deadline is not None and monotonic() >= deadline:
            raise _Limit

    try:
        charge()
        seed, moves = graph.start, graph.action["generators"]
        blocks = position_components(n, moves, check=charge)
        # Each component is closed under all gathers and their inverses.
        # Even moving positions are constant if their whole component is
        # monochromatic. Keep a nonempty action for singleton orbits.
        constants = []
        if refine and omit_constants:
            active = [b for b in blocks if any(seed[i] != seed[b[0]] for i in b)]
            if active and len(active) < len(blocks):
                live = {i for b in active for i in b}
                constants = [[i, seed[i]] for i in range(n) if i not in live]
                blocks = active
        # Richer alphabets can determine coarser ones, but not conversely.
        ordered = sorted((b for b in blocks if len(b) > 1),
                         key=lambda b: -len({seed[i] for i in b}))
        kept = {}
        copies = []
        for block in ordered:
            sources = kept.setdefault(len(block), [])
            for source in sources:
                copy = _match(block, source, seed, moves, charge)
                if copy is not None:
                    copies.append(copy)
                    break
            else:
                sources.append(block)
        removed = {i for copy in copies for i in copy["positions"]}
        removed.update(i for i, _ in constants)
        reps = [i for i in range(n) if i not in removed]
        equal = {}
        # With only fixed points no expansion can save work. Preserve
        # the existing symbol-plane layout for independent reverse roots.
        if refine and ordered:
            # Reserve enough work to publish any existing block certificate.
            reserve = min(remaining, len(moves) * len(reps) + 1)
            remaining -= reserve
            try:
                equal = _stable_positions(reps, seed, moves, charge)
            except _Limit:
                if not copies and not constants:
                    return graph, None
                remaining = 0
            remaining += reserve
        if not copies and not equal and not constants:
            return graph, None
        reps = [i for i in reps if i not in equal]
        index = {i: j for j, i in enumerate(reps)}
        index.update((i, index[j]) for i, j in equal.items())
        charge(len(moves) * len(reps))
        data = graph.to_dict()
        data["start"] = [seed[i] for i in reps]
        data["action"].update(degree=len(reps),
                              generators=[[index[g[i]] for i in reps] for g in moves])
        native = GraphDefinition.from_dict(data)
        proof = dict(schema=1, kind="synchronized_permutation", representative_positions=reps,
                     original_graph_sha256=graph.digest(), native_graph_sha256=native.digest(),
                     original_state_elements=n, native_state_elements=len(reps), copies=copies)
        if equal:
            proof.update(schema=2, equal_positions=[[i, j] for i, j in equal.items()])
        if constants:
            proof.update(schema=3, constant_positions=constants)
        charge()
        return native, proof
    except _Limit:
        return graph, None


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
            if full[j] not in labels or full[i] is not None:
                raise ValueError("INVALID_SYNCHRONIZED_STATE")
            full[i] = labels[full[j]]
    if None in full:
        raise ValueError("INVALID_SYNCHRONIZED_STATE")
    return full
