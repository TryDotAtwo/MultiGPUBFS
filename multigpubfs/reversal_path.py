"""Exact labelled paths for families of reversals sharing an endpoint."""

from dataclasses import dataclass
from time import perf_counter

from .marker_path import MarkerWindow


@dataclass(frozen=True)
class ReversalPath:
    target: tuple
    labels: tuple
    side: str
    backend = "analytic_reversal_path"

    def evidence(self):
        return dict(reversal_endpoint=self.side, adjacency_lower_bound=len(self.labels))

    def nearest(self, targets, check):
        check()
        if (0, self.target) not in targets:
            raise RuntimeError("REVERSAL_TARGET_MISMATCH")
        return len(self.labels), 0, self.target, self.labels


class ReversalWindow(MarkerWindow):
    backend = "analytic_reversal_window"


def reversal_paths(graph, targets, extra, deadline):
    """Return a tight adjacency certificate or decline the entire proposal.

    In target coordinates the final support is n. A reversal of length k
    keeps all internal unordered adjacencies. Its only changed edge joins
    k-1 to k before the move and 0 to k afterwards, including k == n.
    Thus at least one move is needed per missing adjacency. Check the
    terminal tuple too. A failed search never implies unreachability.
    """
    n = graph.state_elements
    if (len(targets) != 1 or graph.action["kind"] != "permutation"
            or n * graph.generator_count > 262144 or not 2 <= n <= 1024):
        return None
    target = tuple(targets[0])
    if len(set(target)) != n or set(graph.start) != set(target):
        return None
    for reverse in (False, True):
        cuts = []
        for gather in graph.action["generators"]:
            if perf_counter() >= deadline:
                return None
            k = n - gather[-1] if reverse else gather[0] + 1
            if any((n - 1 - gather[n - 1 - i] if reverse else gather[i])
                   != (k - 1 - i if i < k else i) for i in range(n)):
                break
            cuts.append(k)
        else:
            break
    else:
        return None
    step = -1 if reverse else 1
    positions = {v: i for i, v in enumerate(target[::step])}
    start = tuple(positions[v] for v in graph.start[::step])
    goal = tuple(range(n))
    minimum = sum(abs(a - b) != 1 for a, b in zip(start, start[1:] + (n,)))
    maximum = minimum if extra is None else minimum + extra
    if maximum > 128:
        return None

    # Keep a bounded DAG indexed by remaining length. Duplicate actions
    # share suffix calculations while retaining distinct incoming labels.
    edges, counts = {}, {}
    visits = retained = 0

    class Exhausted(Exception):
        pass

    def build(state, gaps, left):
        nonlocal visits, retained
        if left == 0:
            return int(state == goal)
        key = left, state
        if key in counts:
            return counts[key]
        if len(counts) >= 16384 or perf_counter() >= deadline:
            raise Exhausted
        count = 0
        outgoing = []
        for label, k in enumerate(cuts):
            visits += 1
            if visits > 131072 or (visits % 128 == 0 and perf_counter() >= deadline):
                raise Exhausted
            following = state[k] if k < n else n
            child_gaps = gaps - (abs(state[k - 1] - following) != 1) + (abs(state[0] - following) != 1)
            if child_gaps >= left:
                continue
            child = state[:k][::-1] + state[k:]
            paths = build(child, child_gaps, left - 1)
            if paths:
                retained += n
                if retained > 2_000_000:
                    raise Exhausted
                outgoing.append((label, child))
                count += paths
                if extra is None:
                    break
        counts[key] = count
        edges[key] = outgoing
        return count

    try:
        total = build(start, minimum, minimum)
        if not total:
            return None
        state = start
        word = []
        for left in range(minimum, 0, -1):
            label, state = edges[left, state][0]
            word.append(label)
        proof = ReversalPath(target, tuple(word), "last" if reverse else "first")
        if extra is None:
            return proof
        for length in range(minimum + 1, maximum + 1):
            total += build(start, minimum, length)
        return ReversalWindow(proof, start, edges, total, total, {goal: 0})
    except Exhausted:
        return None
