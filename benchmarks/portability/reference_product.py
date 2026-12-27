"""Audit all count layers of a local-cycle/local-swap product with a shared swap.

This is a benchmark oracle and is never loaded by the selector. It does
not import any production profiler, state codec, search code or decoder.
"""
from collections import Counter, deque
from itertools import permutations
from math import factorial, prod


def _distance(width, limit):
    # Ordinary BFS on (permutation, NUMBER of simultaneous swaps).
    # Every edge including the shared one costs exactly one here.
    root = tuple(range(width))
    distance = {(root, 0): 0}
    queue = deque([(root, 0)])
    while queue:
        state, shared = queue.popleft()
        swapped = (state[1], state[0], *state[2:])
        moves = [(state[1:] + state[:1], shared), (swapped, shared)]
        if shared < limit:
            moves.append((swapped, shared + 1))
        for pair in moves:
            if pair not in distance:
                distance[pair] = distance[state, shared] + 1
                queue.append(pair)
    return Counter(tuple(distance[row, k] for k in range(limit + 1)) for row in permutations(root))


def _join(profiles, columns):
    result = Counter()
    for a, wa in profiles.items():
        for b, wb in columns.items():
            # Shared steps counted once in each independent BFS must be
            # billed once in the product. Private steps interleave freely
            # between consecutive shared moves, proving attainability.
            result[tuple(u + v for u, v in zip(a, b, strict=True))] += wa * wb
    return result


def audit(widths, sizes):
    # Independent private walks to any tuple supply a finite upper bound
    # on the length of ANY shortest word, hence on its shared letters.
    diameter = {w: max(x[0] for x in _distance(w, 0)) for w in set(widths)}
    bound = sum(diameter[w] for w in widths)
    factors = {w: _distance(w, bound) for w in set(widths)}
    # Drop a count only if the private-only word is at least as good
    # for every tuple. The worst additive difference separates by block.
    relevant = [0]
    for k in range(1, bound + 1):
        if sum(max(row[0] - row[k] for row in factors[w]) for w in widths) + (len(widths)-1)*k > 0:
            relevant.append(k)
    def compact(width):
        counter = Counter()
        for row, count in factors[width].items():
            counter[tuple(row[k] - k for k in relevant)] += count
        return counter

    # Split into two independently grouped sides. Store private costs,
    # add the shared cost once at the final minimum. No common-word
    # closure or subtraction of a normalized histogram is needed.
    def side(blocks):
        counter = Counter({(0,) * len(relevant): 1})
        for width in blocks:
            counter = _join(counter, compact(width))
        return counter

    split = len(widths) // 2
    left, right = side(widths[:split]), side(widths[split:])
    import numpy as np
    b = np.asarray(list(right), dtype=np.int64)
    weight = np.asarray(list(right.values()), dtype=np.int64)
    assert prod(map(factorial, widths)) < 1 << 63
    counts = np.zeros(bound + 1, dtype=np.int64)
    offsets = np.asarray(relevant, dtype=np.int64)
    for row, n in left.items():
        # Private steps from both sides plus exactly k shared steps.
        cost = (b + row + offsets).min(axis=1)
        np.add.at(counts, cost, weight * n)
    observed = counts[:int(np.flatnonzero(counts)[-1]) + 1].tolist()
    if list(sizes) != observed:
        raise ValueError("PRODUCT_DISTANCE_HISTOGRAM_MISMATCH")
    return {"private_bound": bound, "shared_counts": relevant, "audited_layers": len(observed),
            "vertices": sum(observed), "terminal": observed[-1]}
