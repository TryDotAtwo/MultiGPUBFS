from collections import Counter, deque

import pytest

from multigpubfs.central_layers import central_layers, central_supports


@pytest.mark.parametrize("conflicts", [
    (), (0, 0, 0), (2, 1), (2, 1, 0, 0), (2, 5, 2, 16, 8), (6, 5, 3),
])
def test_central_matches_ordered_product_bfs(conflicts):
    distances = {(0, 0): 0}
    todo = deque(distances)
    while todo:
        mask, phase = todo.popleft()
        for i, neighbors in enumerate(conflicts):
            # Right multiplication commutes the new letter past larger axes.
            swaps = ((neighbors & mask) >> (i + 1)).bit_count()
            child = (mask ^ (1 << i), phase ^ (swaps & 1))
            if child not in distances:
                distances[child] = distances[mask, phase] + 1
                todo.append(child)
    counts = Counter(distances.values())
    assert central_layers(conflicts) == tuple(counts[d] for d in range(max(counts) + 1))
    for d in range(max(counts) + 2):
        layer = central_supports(conflicts, d)
        assert len(layer) == counts[d]
        assert set(layer) == {v for v, depth in distances.items() if depth == d}


def test_central_never_returns_partial_evidence(monkeypatch):
    from multigpubfs.central_layers import central_sample
    from multigpubfs import central_layers as solver
    for graph in ((2, 0), (1,), (-1,), (4, 0)):
        assert central_layers(graph) is None
        assert central_supports(graph, 0) is None
    assert central_layers((2, 1), deadline=0) is None
    assert central_supports((2, 1), 2, deadline=0) is None
    # A caller can ask for a short terminal sample even if it cannot
    # materialize the complete layer. Never return that prefix as a layer.
    monkeypatch.setattr(solver, "inventory", lambda: {"available_bytes": 4096})
    assert central_supports((0,) * 40, 20) is None
    sample = central_sample((0,) * 40, 20, 2)
    assert sample == (((1 << 20) - 1, 0), ((1 << 19) - 1 + (1 << 20), 0))
    assert central_sample((2, 1), 1, 3) is None
    assert central_supports((0,) * 100, 100) == (((1 << 100) - 1, 0),)
