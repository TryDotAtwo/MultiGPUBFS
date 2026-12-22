"""Exact distances for CayleyPy globe_puzzle(a, 1), an even number of rows.

Each mirror pair has a private alphabet (top-left, top-right, bottom-left,
bottom-right). Rows swap locally. The two global flips swap left or right
columns simultaneously in every pair. Start labels are range(2*(a+1)).
"""
from collections import Counter
from itertools import combinations_with_replacement, permutations, product
from math import factorial, prod


def _swap(row, i, j):
    row = list(row)
    row[i], row[j] = row[j], row[i]
    return tuple(row)


def _costs():
    # Gather composition lets us move all global flips to the right.
    # Their product h is an involution. Local swaps are conjugated by
    # the prefix of global flips, so their set depends on parity alone.
    states = list(permutations(range(4)))
    index = {row: i for i, row in enumerate(states)}
    old = [float("inf")] * len(states)
    old[0] = 0
    k = 0
    while True:
        edges = ((1, 2), (0, 3)) if k % 2 else ((0, 1), (2, 3))
        # Between flips the two transpositions commute. Four possibilities
        # exhaust the shortest local words, independently in each pair.
        new = old.copy()
        for i, row in enumerate(states):
            for flags in product(range(2), repeat=2):
                target = row
                for flag, edge in zip(flags, edges):
                    if flag:
                        target = _swap(target, *edge)
                j = index[target]
                new[j] = min(new[j], old[i] + sum(flags))
        for left in range(2 if k else 1):
            right = left ^ (k % 2)
            # For k >= 1 both products of the right parity occur. Padding
            # by equal consecutive flips changes neither h nor that parity.
            def cost(row):
                if left:
                    row = _swap(row, 0, 2)
                if right:
                    row = _swap(row, 1, 3)
                return new[index[row]]

            yield k, tuple(map(cost, states))
        # Consecutive equal tables are closed under both sets of swaps.
        # All later choices of h have been seen at equal or lower cost.
        if k >= 3 and new == old:
            return
        old = new
        k += 1


def oracle(a):
    """Return histogram, last set and penultimate set in original labels."""
    if a < 1 or a % 2 == 0:
        raise ValueError("expected an even number of two-element rows")
    pairs = (a + 1) // 2
    states = list(permutations(range(4)))
    tables = list(_costs())
    factorials = [factorial(i) for i in range(pairs + 1)]
    counts = Counter()
    terminal = {}
    farthest = 0
    for codes in combinations_with_replacement(range(24), pairs):
        # One shared flip schedule, independent optimal local words.
        d = min(k + sum(cost[i] for i in codes) for k, cost in tables)
        weight = factorials[pairs] // prod(factorials[m] for m in Counter(codes).values())
        counts[d] += weight
        if d > farthest:
            farthest = d
            terminal = {j: v for j, v in terminal.items() if j >= d - 1}
        if d >= farthest - 1 and counts[d] <= 100_000:
            terminal.setdefault(d, []).append(codes)
    assert sum(counts.values()) == 24 ** pairs
    width = 4 * pairs
    positions = [(i, i + 1, width - 2 - i, width - 1 - i) for i in range(0, 2 * pairs, 2)]

    def expand(depth):
        if counts[depth] > 100_000:
            return None
        rows = set()
        for codes in terminal[depth]:
            for order in set(permutations(codes)):
                row = [None] * width
                for block, code in zip(positions, order):
                    for dest, source in zip(block, states[code]):
                        row[dest] = block[source]
                rows.add(tuple(row))
        assert len(rows) == counts[depth]
        return rows

    return [counts[i] for i in range(farthest + 1)], expand(farthest), expand(farthest - 1)
