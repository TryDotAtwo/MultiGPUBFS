"""Certify shortest words by tracking one occurrence through directed moves."""

from collections import Counter, deque
from dataclasses import dataclass
from time import perf_counter


@dataclass(frozen=True)
class MarkerPath:
    index: int
    target: tuple
    labels: tuple
    marker_position: int
    marker_destination: int
    backend = "analytic_marker_path"

    def nearest(self, targets, check):
        check()
        if (self.index, self.target) not in targets:
            raise RuntimeError("MARKER_TARGET_MISMATCH")
        return len(self.labels), self.index, self.target, self.labels

    def window_distance(self, graph, targets):
        """Certify only the lower endpoint. No word has been emitted yet."""
        state = graph.start
        for label in self.labels:
            state = graph.successor(state, label)
        if tuple(state) != self.target or tuple(targets[self.index]) != self.target:
            raise RuntimeError("MARKER_TARGET_MISMATCH")
        return dict(status="COMPLETE", d_min=len(self.labels),
                    distance_backend=self.backend, marker_start_position=self.marker_position,
                    marker_end_position=self.marker_destination,
                    nearest_witness=dict(target_index=self.index, generator_ids=list(self.labels)))


def marker_path(graph, targets, deadline):
    """Track an occurrence by its original index, even for repeated values.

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
    # Preserve the singleton order, then try other occurrences within the
    # same total budget. Distinct copies are not distinguished at a goal.
    singles = [i for i, value in enumerate(start) if counts[value] == 1]
    roots = []
    for group in (singles, [i for i, value in enumerate(start) if counts[value] > 1]):
        samples = min(16 - len(roots), len(group))
        roots.extend(group[i * len(group) // samples] for i in range(samples))
    # Invert the gather once. Edges retain the original generator IDs.
    moves = []
    for gather in action["generators"]:
        if perf_counter() >= end:
            return None
        move = [0] * n
        for dst, src in enumerate(gather):
            move[src] = dst
        moves.append(move)
    compatible = []
    for index, target in enumerate(targets):
        if perf_counter() >= end:
            return None
        if Counter(target) == counts:
            compatible.append((index, target))
    if not compatible:
        return None
    tried = set()
    for root in roots:
        if perf_counter() >= end:
            return None
        # A particular occurrence can end at ANY matching position. Picking
        # just one would overestimate the true distance and invalidate the proof.
        goals = {}
        for index, target in compatible:
            if perf_counter() >= end:
                return None
            for dst, value in enumerate(target):
                if value == start[root]:
                    goals.setdefault(dst, (index, target))
        parent = {root: None}
        queue = deque([root])
        best = None
        while queue and best is None:
            if perf_counter() >= end:
                return None
            # Finish the projected layer to respect the earliest target ID.
            for _ in range(len(queue)):
                if perf_counter() >= end:
                    return None
                src = queue.popleft()
                if src in goals:
                    index, target = goals[src]
                    if best is None or index < best[0]:
                        best = index, target, src
                if best is None:
                    for label, move in enumerate(moves):
                        dst = move[src]
                        if dst not in parent:
                            parent[dst] = src, label
                            queue.append(dst)
        if best is None:
            return None
        index, target, destination = best
        dst = destination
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
            return MarkerPath(index, target, labels, root, destination)
    return None
