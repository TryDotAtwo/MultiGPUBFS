"""Certify a shortest labeled word by projecting onto singleton positions."""

from collections import Counter, deque
from dataclasses import dataclass
from time import perf_counter


@dataclass(frozen=True)
class MarkerPath:
    index: int
    target: tuple
    labels: tuple
    marker_position: int
    backend = "analytic_marker_path"

    def nearest(self, targets, check):
        check()
        if (self.index, self.target) not in targets:
            raise RuntimeError("MARKER_TARGET_MISMATCH")
        return len(self.labels), self.index, self.target, self.labels


def marker_path(graph, targets, deadline):
    """Every full word moves a singleton along the same directed walk.

    A shortest projected word that solves its entire target attains the
    lower bound for all targets. A failed lift says nothing about reachability.
    """
    n = graph.state_elements
    if not targets or n * (len(targets) + graph.generator_count) > 262144:
        return None
    end = perf_counter() + 0.1
    if deadline is not None:
        end = min(end, deadline)
    action = graph.action
    if action["kind"] != "permutation" or perf_counter() >= end:
        return None
    start = graph.start
    counts = Counter(start)
    roots = [i for i, value in enumerate(start) if counts[value] == 1]
    if not roots:
        return None
    # Invert the gather once. Edges retain the original generator IDs.
    moves = []
    for gather in action["generators"]:
        if perf_counter() >= end:
            return None
        move = [0] * n
        for dst, src in enumerate(gather):
            move[src] = dst
        moves.append(move)
    positions = []
    for index, target in enumerate(targets):
        if perf_counter() >= end:
            return None
        if Counter(target) == counts:
            positions.append((index, target, {v: i for i, v in enumerate(target)}))
    if not positions:
        return None
    tried = set()
    for j in range(min(16, len(roots))):
        if perf_counter() >= end:
            return None
        root = roots[j * len(roots) // min(16, len(roots))]
        parent = {root: None}
        queue = deque([root])
        while queue:
            if perf_counter() >= end:
                return None
            src = queue.popleft()
            for label, move in enumerate(moves):
                dst = move[src]
                if dst not in parent:
                    parent[dst] = src, label
                    queue.append(dst)
        depth = {root: 0}
        for dst, edge in parent.items():
            if edge is not None:
                depth[dst] = depth[edge[0]] + 1
        best = min(((depth[pos[start[root]]], i, target, pos[start[root]])
                    for i, target, pos in positions if pos[start[root]] in depth), default=None)
        if best is None:
            return None
        _, index, target, dst = best
        reverse = []
        while dst != root:
            dst, label = parent[dst]
            reverse.append(label)
        labels = tuple(reversed(reverse))
        if (index, labels) in tried:
            continue
        tried.add((index, labels))
        state = start
        for label in labels:
            if perf_counter() >= end:
                return None
            state = [state[k] for k in action["generators"][label]]
        if tuple(state) == target:
            return MarkerPath(index, target, labels, root)
    return None
