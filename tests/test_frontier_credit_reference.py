"""Reference semantics only: exact incoming-credit history retirement.

No native GPU capability or performance claim. See research/astra-frontier-retirement.
"""
from collections import Counter
from itertools import product


def credit_layers(adjacency, start, incoming_bound):
    """Return exact layer sets and transient duplicate-detector peak.

    adjacency[u] enumerates every outgoing labeled edge occurrence once.
    incoming_bound(v) is certified >= total indegree, not outdegree.
    The caller must supply a correct bound. Keys are retired only after
    the previous layer is drained. Frontier storage is independent.
    """
    frontier = [start]
    remaining = {start: incoming_bound(start)}
    peak = 1
    layers = []
    while frontier:
        layers.append(frozenset(frontier))
        next_frontier = []
        for u in frontier:
            for v in adjacency[u]:
                if v not in remaining:
                    remaining[v] = incoming_bound(v)
                    next_frontier.append(v)
                remaining[v] -= 1
                if remaining[v] < 0:
                    raise ValueError("INCOMING_CREDIT_OVERDRAW")
        peak = max(peak, len(remaining))
        remaining = {v: c for v, c in remaining.items() if c}
        frontier = next_frontier
    return layers, peak


def append_only_layers(adjacency, start):
    seen = {start}
    frontier = [start]
    layers = []
    while frontier:
        layers.append(frozenset(frontier))
        next_frontier = []
        for u in frontier:
            for v in adjacency[u]:
                if v not in seen:
                    seen.add(v)
                    next_frontier.append(v)
        frontier = next_frontier
    return layers, len(seen)


def _check(adjacency, start):
    n = len(adjacency)
    incoming = Counter(v for row in adjacency for v in row)
    expected, retained = append_only_layers(adjacency, start)
    actual, peak = credit_layers(adjacency, start, incoming.__getitem__)
    assert actual == expected
    assert peak <= retained
    loose, _ = credit_layers(adjacency, start, lambda v: incoming[v] + 1)
    assert loose == expected


def test_directed_multigraph_credit_reference():
    # Directed parallel edges, loops, unreachable predecessors, and seed with
    # no incoming edges. These control graphs do not define dispatch policy.
    for adjacency in (
        ((1, 1), (1, 2), (), (0, 1)),
        ((1,), (2,), (3,), (0,)),
        ((), (0,), (0, 1)),
        ((0, 0),),
    ):
        for start in range(len(adjacency)):
            _check(adjacency, start)


def test_all_three_vertex_directed_graphs():
    for bits in product((0, 1), repeat=9):
        adjacency = tuple(
            tuple(v for v in range(3) if bits[3*u+v])
            for u in range(3)
        )
        for start in range(3):
            _check(adjacency, start)


def test_cycle_credit_peak():
    n = 1000
    adjacency = tuple(((u+1) % n, (u+1) % n) for u in range(n))
    expected, retained = append_only_layers(adjacency, 0)
    actual, peak = credit_layers(adjacency, 0, lambda _: 2)
    assert actual == expected
    assert retained == n
    assert peak == 2
