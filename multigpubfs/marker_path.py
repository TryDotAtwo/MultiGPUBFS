"""Certify shortest words by tracking occurrences through directed moves."""

from collections import Counter, deque
from dataclasses import dataclass
from time import perf_counter


@dataclass(frozen=True)
class MarkerWindow:
    proof: object
    roots: tuple
    edges: dict
    count: int
    exact_count: int | None = None
    terminal_ids: dict | None = None
    backend = "analytic_marker_window"

    def candidates(self, length, check):
        # The same suffix may be reached by many distinctly labelled prefixes.
        word = []
        def visit(positions, left):
            check()
            if not left:
                yield tuple(word), None if self.terminal_ids is None else self.terminal_ids[positions]
                return
            for label, child in self.edges[left, positions]:
                word.append(label)
                yield from visit(child, left - 1)
                word.pop()
        if (length == 0 and (self.terminal_ids is None or self.roots in self.terminal_ids)) or (
                length and self.edges[length, self.roots]):
            yield from visit(self.roots, length)


def marker_window(graph, targets, proof, extra, deadline):
    """Compile a bounded superset of labelled words using exact suffix lengths."""
    minimum = len(proof.labels)
    maximum = minimum + extra
    if maximum > 128 or graph.state_elements * graph.generator_count > 262144:
        return None
    roots = (proof.marker_position, *proof.extra_positions)
    symbols = tuple(graph.start[i] for i in roots)
    moves = []
    for gather in graph.action["generators"]:
        if perf_counter() >= deadline:
            return None
        move = [0] * len(gather)
        for dst, src in enumerate(gather):
            move[src] = dst
        moves.append(move)

    # Bound the number of full-state gathers even if almost every projected
    # word turns out to be a false positive. No partial DAG can certify output.
    limit = max(1, 4_000_000 // (graph.state_elements * max(1, maximum)))
    counts, edges = {}, {}
    visits = 0

    class TooLarge(Exception):
        pass

    def build(left, positions):
        nonlocal visits
        key = left, positions
        if key in counts:
            return counts[key]
        if len(counts) >= 16384 or perf_counter() >= deadline:
            raise TooLarge
        count = 0
        if left == 0:
            for target in targets:
                if perf_counter() >= deadline:
                    raise TooLarge
                if all(target[pos] == symbol for pos, symbol in zip(positions, symbols)):
                    count = 1
                    break
        else:
            valid = []
            for label, move in enumerate(moves):
                visits += 1
                if visits > 65536 or perf_counter() >= deadline:
                    raise TooLarge
                child = tuple(move[pos] for pos in positions)
                suffixes = build(left - 1, child)
                if suffixes:
                    valid.append((label, child))
                    count += suffixes
            edges[key] = valid
        counts[key] = count
        return count

    try:
        total = sum(build(length, roots) for length in range(minimum, maximum + 1))
    except TooLarge:
        return None
    if not total or perf_counter() >= deadline:
        return None
    if total <= limit:
        return MarkerWindow(proof, roots, edges, total)

    # Repeated words can share exact suffixes. Keep occurrence positions in
    # the key because equal symbols can arrive via different permutations.
    # Count label edges separately even if they lead to the same child.
    goals = {tuple(target): index for index, target in enumerate(targets)}
    exact, terminals, memo, nodes = {}, {}, {}, {}
    gathers = graph.action["generators"]
    start = (roots, tuple(graph.start))
    remaining = 4_000_000
    rows = min(16384, 524288 // graph.state_elements)
    transitions = 65536

    def refine(left, node):
        nonlocal remaining, rows, transitions
        if perf_counter() >= deadline:
            raise TooLarge
        key = left, node
        if key in memo:
            return memo[key]
        rows -= 1
        if rows < 0:
            raise TooLarge
        positions, state = node
        if not left:
            if state in goals:
                terminals[node] = goals[state]
            count = int(node in terminals)
        else:
            count = 0
            valid = []
            for label, child in edges[left, positions]:
                transitions -= 1
                remaining -= graph.state_elements
                if transitions < 0 or remaining < 0:
                    raise TooLarge
                dest = child, tuple(state[i] for i in gathers[label])
                dest = nodes.setdefault(dest, dest)
                suffixes = refine(left - 1, dest)
                if suffixes:
                    valid.append((label, dest))
                    count += suffixes
            exact[key] = valid
        memo[key] = count
        return count

    try:
        accepted = sum(refine(length, start) for length in range(minimum, maximum + 1))
    except TooLarge:
        return None
    if not accepted or perf_counter() >= deadline:
        return None
    return MarkerWindow(proof, start, exact, total, accepted, terminals)


@dataclass(frozen=True)
class MarkerPath:
    index: int
    target: tuple
    labels: tuple
    marker_position: int
    marker_destination: int
    extra_positions: tuple = ()
    extra_destinations: tuple = ()
    backend = "analytic_marker_path"

    def evidence(self):
        return dict(marker_start_position=self.marker_position,
                    marker_end_position=self.marker_destination,
                    marker_start_positions=[self.marker_position, *self.extra_positions],
                    marker_end_positions=[self.marker_destination, *self.extra_destinations])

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
                    distance_backend=self.backend, **self.evidence(),
                    nearest_witness=dict(target_index=self.index, generator_ids=list(self.labels)))


def _refine(start, compatible, gathers, moves, root, failure, end):
    """Exclude each failed witness by tracking the occurrence it misplaced."""
    roots = (root,)
    remaining = 8192
    while len(roots) < 8 and remaining > 0:
        labels, mismatch = failure
        # Follow the incorrect destination backwards to its source. This
        # works for repeated symbols too, without assigning copies to goals.
        for label in reversed(labels):
            mismatch = gathers[label][mismatch]
        if mismatch in roots or perf_counter() >= end:
            return None
        roots += (mismatch,)
        symbols = tuple(start[i] for i in roots)
        parent = {roots: None}
        layer = [roots]
        best = None
        while layer and best is None:
            # Test the whole depth before selecting the earliest target.
            for index, target in compatible:
                for positions in layer:
                    if perf_counter() >= end:
                        return None
                    if all(target[pos] == value for pos, value in zip(positions, symbols)):
                        best = index, target, positions
                        break
                if best is not None:
                    break
            if best is not None:
                break
            following = []
            for positions in layer:
                for label, move in enumerate(moves):
                    if perf_counter() >= end:
                        return None
                    child = tuple(move[i] for i in positions)
                    if child not in parent:
                        if remaining == 0:
                            return None
                        remaining -= 1
                        parent[child] = positions, label
                        following.append(child)
            layer = following
        if best is None:
            return None
        index, target, destinations = best
        reverse = []
        pos = destinations
        while pos != roots:
            pos, label = parent[pos]
            reverse.append(label)
        labels = tuple(reversed(reverse))
        state = start
        for label in labels:
            if perf_counter() >= end:
                return None
            state = [state[k] for k in gathers[label]]
        mismatch = next((i for i, v in enumerate(state) if target[i] != v), None)
        if mismatch is None:
            return MarkerPath(index, target, labels, roots[0], destinations[0],
                              roots[1:], destinations[1:])
        failure = labels, mismatch
    return None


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
    seed = None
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
        if seed is None or len(labels) > len(seed[1]):
            seed = root, labels, next(i for i, v in enumerate(state) if target[i] != v)
    if seed is not None:
        return _refine(start, compatible, action["generators"], moves, seed[0], seed[1:], end)
    return None
