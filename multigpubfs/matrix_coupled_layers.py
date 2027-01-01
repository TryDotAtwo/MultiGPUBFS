"""Exact min-plus distance profiles for partially synchronized matrix factors.

Row dependency partitions and frozen root rows are certified directly in
the physical signed-word semantics. Local maps can be noninvertible and
each label may use its own modulus. No global Cartesian orbit is built.
"""
from collections import deque
from sys import getsizeof

from .coupled_layers import _close, _profile_product
from .graph_definition import wrap_i64
from .structural_storage import ProofStorage, ProofProgress, optional_proof


def _partition(graph, storage):
    a = graph._data["action"]
    n, cols, seed = a["rows"], a["cols"], tuple(graph.start)
    check = storage.check
    matrices = []
    root_changed = []
    fixed = set(range(n))
    for gen in a["generators"]:
        check()
        mx, mod = gen["matrix"], gen["modulo"]
        rows = []
        for i in range(n):
            check()
            terms = tuple((j,w) for j,w in enumerate(mx[i*n:(i+1)*n]) if w)
            storage.retain(getsizeof(terms) + sum(getsizeof(term)+getsizeof(term[0])
                                                  for term in terms))
            rows.append(terms)
        storage.retain(storage.tuple_bytes(n))
        rows = tuple(rows)
        matrices.append((rows, mod))
        changed = set()
        for i in range(n):
            check()
            value = tuple(_residue(sum(w*seed[j*cols+c] for j,w in rows[i]), mod)
                          for c in range(cols))
            if value != seed[i*cols:(i+1)*cols]:
                changed.add(i)
        fixed.difference_update(changed)
        root_changed.append(changed)
    # A fixed row must read only fixed rows. Conservative support is safe
    # even when a nonzero coefficient happens to vanish modulo a label.
    readers = [set() for _ in range(n)]
    for rows, _ in matrices:
        for i in fixed:
            check()
            for j, _ in rows[i]:
                readers[j].add(i)
    queue = deque(i for i in range(n) if i not in fixed)
    while queue:
        check()
        for i in readers[queue.popleft()]:
            if i in fixed:
                fixed.remove(i)
                queue.append(i)
    parent = list(range(n))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for rows, _ in matrices:
        for i, terms in enumerate(rows):
            check()
            if i not in fixed:
                for j, _ in terms:
                    if j not in fixed:
                        parent[root(j)] = root(i)
    grouped = {}
    for i in range(n):
        if i not in fixed:
            grouped.setdefault(root(i), []).append(i)
    blocks = tuple(tuple(b) for b in grouped.values())
    if len(blocks) < 2:
        return None
    # Uniform canonical residue domains already have a cheap independent
    # block route. Word-only identity rows also really preserve any word.
    # A mixed final modulus is never ignored merely for a diagonal row.
    modulus = matrices[0][1]
    identity_domain = (all(q == modulus for _, q in matrices)
                       and (not modulus or all(0 <= x < modulus for x in seed)))
    possible_private = False
    active = []
    for (rows, _), changed in zip(matrices, root_changed):
        check()
        written = sum(any(rows[i] != ((i,1),) for i in block) for block in blocks)
        witnessed = sum(any(i in changed for i in block) for block in blocks)
        active.append(written)
        # Two actual root changes already witness a shared label. A true
        # identity is useless. Everything else is unresolved until local
        # maps are closed; no estimated probability of a private move.
        if witnessed < 2 and (not identity_domain or written != 0):
            possible_private = True
    if not possible_private:
        return None
    if modulus and identity_domain and max(active) <= 1:
        return None
    storage.refresh()
    return seed, cols, fixed, blocks, matrices


def _residue(value, mod):
    value = wrap_i64(value)
    return value % mod if mod else value


def _local_maps(seed, cols, fixed, block, matrices, storage):
    """Enumerate only the exact local projected orbit, with original labels."""
    check = storage.check
    positions = tuple(i*cols+c for i in block for c in range(cols))
    local = {i:j for j,i in enumerate(block)}
    programs = []
    for rows, mod in matrices:
        check()
        ops = []
        for i in block:
            terms = rows[i]
            variable = tuple((local[j], w) for j,w in terms if j not in fixed)
            constants = tuple(sum(w*seed[j*cols+c] for j,w in terms if j in fixed)
                              for c in range(cols))
            ops.append((variable, constants))
        programs.append((tuple(ops), mod))

    # Equal physical programs share local successor evaluation only.
    # Keep the full label-to-program map; no loss of label semantics.
    unique = tuple(dict.fromkeys(programs))
    ids = {p:i for i,p in enumerate(unique)}
    labels = tuple(ids[p] for p in programs)
    def apply(state, program):
        ops, mod = program
        return tuple(_residue(const[c]+sum(w*state[j*cols+c] for j,w in terms),mod)
                     for terms,const in ops for c in range(cols))
    root = tuple(seed[i] for i in positions)
    states = [root]
    seen = {root:0}
    maps = [[] for _ in unique]
    storage.retain(getsizeof(root)+sum(map(getsizeof,root))+storage.pointer)
    progress = ProofProgress(check)
    previous_footprint = getsizeof(seen) + getsizeof(states) + len(maps)*getsizeof(maps[0])
    for i, state in enumerate(states):
        check()
        for g, program in enumerate(unique):
            check()
            child = apply(state, program)
            j = seen.get(child)
            if j is None:
                storage.retain(getsizeof(child)+sum(map(getsizeof,child))+2*storage.pointer+getsizeof(i))
                j = seen[child] = len(states)
                states.append(child)
            storage.retain(storage.pointer)
            maps[g].append(j)
        progress.advance(len(unique),(len(states)-i-1)*len(unique))
        # Recheck actual remaining headroom at a concrete container growth.
        # This covers the index slack as well as retained rows and map IDs.
        footprint = getsizeof(seen) + getsizeof(states) + len(maps)*getsizeof(maps[0])
        if footprint != previous_footprint:
            storage.refresh()
            previous_footprint = footprint
    storage.refresh()
    storage.fits(len(unique)*storage.tuple_bytes(len(states)))
    maps = tuple(tuple(m) for m in maps)
    return positions, states, tuple(maps[g] for g in labels)


@optional_proof
def compile_coupled_matrix_layers(graph, check=None):
    if graph.action_kind != "matrix":
        return None
    storage = ProofStorage(check)
    check = storage.check
    partition = _partition(graph, storage)
    if partition is None:
        return None
    seed, cols, fixed, blocks, matrices = partition
    positions, states, maps = [], [], []
    for block in blocks:
        check()
        pos, rows, transitions = _local_maps(seed,cols,fixed,block,matrices,storage)
        if len(rows) > 1:
            positions.append(pos)
            states.append(rows)
            maps.append(transitions)
    if len(states) < 2:
        return None
    identities = [tuple(range(len(rows))) for rows in states]
    private = [set() for _ in states]
    shared = set()
    for label in range(len(matrices)):
        check()
        projected = tuple(m[label] for m in maps)
        active = [i for i,p in enumerate(projected) if p != identities[i]]
        if len(active) == 1:
            j = active[0]
            private[j].add(projected[j])
        elif active:
            shared.add(projected)
    if shared and not any(private):
        # No private closure would buy compression: one profile per
        # reachable global tuple. Leave ordinary traversal available.
        return None
    # Shared actions need not be invertible or form a Cartesian catalogue.
    # With no shared actions this is just a certified independent product.
    shared = tuple(sorted(shared))
    edges, actions, root = [], [], []
    for i, rows in enumerate(states):
        check()
        local = tuple(sorted(private[i]))
        edges.append(tuple(tuple(m[j] for m in local) for j in range(len(rows))))
        actions.append(tuple(p[i] for p in shared))
        root.append(_close([0]+[float("inf")]*(len(rows)-1),edges[-1],check))
    plan = _profile_product(seed, positions, states, edges, actions, tuple(root), storage,len(shared))
    plan.backend = "analytic_coupled_matrix"
    return plan
