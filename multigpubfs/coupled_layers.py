"""Exact counts for small permutation factors coupled by shared generators."""
from collections import Counter, defaultdict, deque
from math import inf

from .permutation_coordinates import position_components


def _image(row, move):
    return tuple(row[i] for i in move)


def _close(cost, edges):
    # Initial distances need not be equal after a shared step. Revisit
    # improved vertices until every local directed edge satisfies Bellman.
    todo = deque(i for i, d in enumerate(cost) if d != inf)
    while todo:
        i = todo.popleft()
        for j in edges[i]:
            if cost[j] > cost[i] + 1:
                cost[j] = cost[i] + 1
                todo.append(j)
    return tuple(cost)


def _advance(profile, move, edges):
    cost = [inf] * len(move)
    for source, dest in enumerate(move):
        cost[dest] = profile[source]
    return _close(cost, edges)


def compile_coupled_layers(graph, check):
    """Counts and terminal samples only. Decline before any partial publication."""
    if graph.action["kind"] != "permutation" or graph.state_elements > 128:
        return None
    moves = graph.action["generators"]
    if len(moves) > 256:
        return None
    blocks = [tuple(b) for b in position_components(graph.state_elements, moves, check=check) if len(b) > 1]
    if not 2 <= len(blocks) <= 32 or any(len(b) > 6 for b in blocks):
        return None
    local = [set() for _ in blocks]
    shared = set()
    for move in moves:
        check()
        parts = tuple(tuple(b.index(move[i]) for i in b) for b in blocks)
        active = [j for j, p in enumerate(parts) if p != tuple(range(len(p)))]
        if len(active) == 1:
            local[active[0]].add(parts[active[0]])
        elif active:
            shared.add(parts)
    if not 1 <= len(shared) <= 8 or not all(local):
        return None
    shared = sorted(shared)
    states, edges, actions, root = [], [], [], []
    for j, block in enumerate(blocks):
        check()
        rows = [tuple(graph.start[i] for i in block)]
        index = {rows[0]: 0}
        private = sorted(local[j])
        common = [p[j] for p in shared]
        for row in rows:
            for move in private + common:
                other = _image(row, move)
                if other not in index:
                    if len(rows) >= 64:
                        return None
                    index[other] = len(rows)
                    rows.append(other)
        states.append(rows)
        edges.append([[index[_image(r, p)] for p in private] for r in rows])
        actions.append([[index[_image(r, p)] for r in rows] for p in common])
        root.append(_close([0] + [inf] * (len(rows) - 1), edges[-1]))

    # Fix the ordered word of shared labels. Local words interleave freely
    # between them, so their minima add. Equal profiles have identical
    # continuations; BFS retains the shortest shared word for each profile.
    root = tuple(root)
    profiles = {root: 0}
    queue = deque([root])
    while queue:
        check()
        current = queue.popleft()
        for g in range(len(shared)):
            child = tuple(_advance(row, actions[j][g], edges[j]) for j, row in enumerate(current))
            if child not in profiles:
                if len(profiles) >= 64:
                    return None
                profiles[child] = profiles[current] + 1
                queue.append(child)

    # Each tuple of concrete component states contributes exactly once,
    # even if many shared words tie. Group equal vectors before convolution.
    initial = tuple(profiles.values())
    counts = {initial: 1}
    parents = []
    budget = 2_000_000
    for j, rows in enumerate(states):
        check()
        columns = defaultdict(list)
        for i, row in enumerate(rows):
            columns[tuple(p[j][i] for p in profiles)].append(row)
        budget -= len(counts) * len(columns) * len(profiles)
        if budget < 0 or len(counts) * len(columns) > 100_000:
            return None
        links = defaultdict(list)
        following = Counter()
        for index, (before, multiplicity) in enumerate(counts.items()):
            if index % 128 == 0:
                check()
            for column, choices in columns.items():
                after = tuple(a + b for a, b in zip(before, column))
                if min(after) != inf:
                    following[after] += multiplicity * len(choices)
                    links[after].append((before, choices))
        parents.append(links)
        counts = following
    histogram = Counter()
    for costs, ways in counts.items():
        histogram[min(costs)] += ways
    if sum(histogram.values()) >= 1 << 64:
        return None
    return _CoupledLayers(graph.start, blocks, parents, tuple(histogram[d] for d in range(max(histogram) + 1)))


class _CoupledLayers:
    def __init__(self, start, blocks, parents, sizes):
        self.start, self.blocks, self.parents, self.sizes = start, blocks, parents, sizes
        self.domain = sum(sizes)

    def layer_sizes(self):
        return self.sizes

    def iter_layer_states(self, depth):
        state = list(self.start)

        def expand(j, costs):
            if j < 0:
                yield tuple(state)
                return
            for previous, choices in self.parents[j][costs]:
                for row in choices:
                    for pos, value in zip(self.blocks[j], row):
                        state[pos] = value
                    yield from expand(j - 1, previous)

        for costs in self.parents[-1]:
            if min(costs) == depth:
                yield from expand(len(self.blocks) - 1, costs)
