"""Exact coupled permutation factors with shared labels and private words."""

from collections import Counter, defaultdict, deque
from math import inf
from sys import getsizeof

from .permutation_coordinates import multiset_domain, position_components
from .structural_storage import ProofStorage, ProofStorageExceeded


def _image(row, move):
    return tuple(row[i] for i in move)


def _close(cost, edges, check):
    # Different initial distances need repeated relaxations. Every
    # improvement decreases a nonnegative integer or replaces infinity.
    todo = deque(i for i, d in enumerate(cost) if d != inf)
    while todo:
        check()
        i = todo.popleft()
        for j in edges[i]:
            if cost[j] > cost[i] + 1:
                cost[j] = cost[i] + 1
                todo.append(j)
    return tuple(cost)


def _advance(profile, move, edges, check):
    cost = [inf] * len(move)
    for source, dest in enumerate(move):
        cost[dest] = profile[source]
    return _close(cost, edges, check)


def _factor(seed, private, common, storage):
    moves = set(private + common)
    # Swaps along a connected set generate every permutation there.
    # Their product is a lower bound, even with other generators present.
    swaps = [p for p in moves if sum(i != j for i, j in enumerate(p)) == 2]
    entry = storage.tuple_bytes(len(seed)) + (len(private) + len(common)) * storage.pointer
    floor = 1
    if swaps:
        for block in position_components(len(seed), swaps, check=storage.check):
            floor *= multiset_domain(Counter(seed[i] for i in block).values(), check=storage.check)
            storage.fits(floor * entry)

    rows = [seed]
    index = {seed: 0}
    storage.retain(entry)
    for row in rows:
        storage.check()
        for move in moves:
            storage.check()
            other = _image(row, move)
            if other not in index:
                storage.retain(entry)
                size = getsizeof(index)
                index[other] = len(rows)
                rows.append(other)
                if getsizeof(index) != size:
                    storage.refresh()
                    storage.fits(len(rows) * (len(private) + len(common)) * storage.pointer)
    storage.refresh()
    storage.fits(len(rows) * (len(private) + len(common)) * storage.pointer)
    edges, actions = [], []
    for row in rows:
        storage.check()
        edges.append(tuple(index[_image(row, move)] for move in private))
    for move in common:
        storage.check()
        actions.append(tuple(index[_image(row, move)] for row in rows))
    return rows, edges, actions


def _dominates(root, child, depth, check):
    # The maximum difference over the Cartesian support separates by
    # factor. If the root wins everywhere, the same suffix remains legal
    # and no continuation of this shared word can improve an answer.
    excess = 0
    for initial, costs in zip(root, child):
        check()
        excess += max(a-b for a, b in zip(initial, costs) if b != inf)
        if excess == inf:
            return False
    return excess <= depth


def _normalized(values):
    offset = min(values)
    if offset == inf:
        return None, None
    return tuple(v - offset for v in values), offset


def compile_coupled_layers(graph, check):
    """Prove complete counts and a terminal iterator or decline the proposal."""
    if graph.action_kind != "permutation":
        return None
    try:
        return _compile(graph, ProofStorage(check))
    except (ProofStorageExceeded, MemoryError):
        return None


def _compile(graph, storage):
    moves, start = graph._data["action"]["generators"], graph.start
    check = storage.check
    blocks = [b for b in position_components(len(start), moves, check=check)
              if any(start[i] != start[b[0]] for i in b)]
    if len(blocks) < 2:
        return None
    local = [set() for _ in blocks]
    indices = [{i: j for j, i in enumerate(block)} for block in blocks]
    identities = [tuple(range(len(b))) for b in blocks]
    shared = set()
    for move in moves:
        check()
        parts = tuple(tuple(index[move[i]] for i in block) for index, block in zip(indices, blocks))
        active = [j for j, p in enumerate(parts) if p != identities[j]]
        if len(active) == 1:
            local[active[0]].add(parts[active[0]])
        elif active:
            shared.add(parts)
    # With no private move the profile graph is the original joined BFS.
    # A single shared-only factor is fine if another factor admits closure.
    if not shared or not any(local):
        return None
    shared = sorted(shared)
    states, edges, actions, root = [], [], [], []
    for j, block in enumerate(blocks):
        rows, edge, action = _factor(tuple(start[i] for i in block), sorted(local[j]),
                                     [p[j] for p in shared], storage)
        states.append(rows)
        edges.append(edge)
        actions.append(action)
        root.append(_close([0] + [inf] * (len(rows) - 1), edge, check))

    # For a fixed ordered shared word, independent private minima add.
    # Each profile contains the exact private cost at every factor state.
    # Transport a local path to the final coordinate frame using the
    # remaining shared permutations. A repeated vertex there permits
    # deleting the intervening private edges while keeping the shared word.
    # Thus each finite minimum is below the factor size. Equal profiles
    # have identical continuations, so their first shared depth suffices.
    root = tuple(root)
    profiles = {root: 0}
    queue = deque([root])
    storage.refresh()
    size = getsizeof(root) + sum(map(getsizeof, root))
    while queue:
        current = queue.popleft()
        for g in range(len(shared)):
            check()
            child = tuple(_advance(row, actions[j][g], edges[j], check) for j, row in enumerate(current))
            depth = profiles[current] + 1
            if child not in profiles and not _dominates(root, child, depth, check):
                storage.retain(size)
                previous_size = getsizeof(profiles)
                profiles[child] = depth
                queue.append(child)
                if getsizeof(profiles) != previous_size:
                    storage.refresh()

    # Translation of every profile cost by the same amount commutes with
    # future additions and minima. Keep one normalized vector and a
    # histogram of its offsets. Backlinks retain the actual state choices.
    initial, base = _normalized(tuple(profiles.values()))
    counts = {initial: Counter({base: 1})}
    parents = []
    del edges, actions, queue
    storage.refresh()
    for j, rows in enumerate(states):
        check()
        storage.refresh()
        storage.fits(storage.tuple_bytes(len(profiles)))
        columns = defaultdict(list)
        for i, row in enumerate(rows):
            check()
            column, offset = _normalized(tuple(p[j][i] for p in profiles))
            if column is not None:
                key = column, offset
                if key not in columns:
                    storage.retain(getsizeof(column) + getsizeof(key) + getsizeof([]))
                storage.retain(storage.pointer)
                columns[key].append(row)
        links = defaultdict(list)
        following = defaultdict(Counter)
        for before, histogram in counts.items():
            for (column, offset), choices in columns.items():
                check()
                after, change = _normalized(tuple(a + b for a, b in zip(before, column)))
                if after is None:
                    continue
                delta = offset + change
                if after not in following:
                    storage.retain(getsizeof(after))
                result = following[after]
                for depth, multiplicity in histogram.items():
                    check()
                    updated = depth + delta
                    size = getsizeof(result)
                    result[updated] += multiplicity * len(choices)
                    storage.retain(getsizeof(result) - size)
                link = (before, choices, delta, histogram)
                storage.retain(getsizeof(link))
                links[after].append(link)
        parents.append(links)
        counts = following
    histogram = Counter()
    for depths in counts.values():
        check()
        histogram.update(depths)
    storage.fits(storage.tuple_bytes(max(histogram) + 1))
    return _CoupledLayers(start, blocks, parents, tuple(histogram[d] for d in range(max(histogram) + 1)))


class _CoupledLayers:
    def __init__(self, start, blocks, parents, sizes):
        self.start, self.blocks, self.parents, self.sizes = start, blocks, parents, sizes
        self.domain = sum(sizes)

    def layer_sizes(self):
        return self.sizes

    def iter_layer_states(self, depth):
        state = list(self.start)

        def choices(j, costs, remaining):
            for previous, rows, delta, offsets in self.parents[j][costs]:
                if remaining - delta in offsets:
                    for row in rows:
                        yield previous, row, remaining - delta

        for costs in self.parents[-1]:
            stack = [choices(len(self.blocks) - 1, costs, depth)]
            while stack:
                j = len(self.blocks) - len(stack)
                item = next(stack[-1], None)
                if item is None:
                    stack.pop()
                    continue
                previous, row, remaining = item
                for pos, value in zip(self.blocks[j], row):
                    state[pos] = value
                if j:
                    stack.append(choices(j - 1, previous, remaining))
                else:
                    yield tuple(state)
