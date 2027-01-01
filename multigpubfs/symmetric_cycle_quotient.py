"""Compact product-symmetric normalizer quotients without enumerating a group."""
from collections import Counter
from dataclasses import dataclass
from math import factorial, prod

from .structural_storage import LocalTable, ProofStorage, ProofUnavailable, optional_proof


def _blocks(moves, check, *, root=None, capture=False):
    """Equivalence classes of certified normalizing position transpositions.

    If (i j) and (j k) normalize the operator support then so does (i k).
    Cycle-length incidence is a necessary invariant, not a sufficient test.
    """
    n = len(moves[0])
    profiles = [Counter() for _ in range(n)]
    support = tuple(dict.fromkeys(moves))
    for move in support:
        check()
        seen = set()
        for i in range(n):
            if i in seen:
                continue
            cycle = []
            while i not in seen:
                seen.add(i)
                cycle.append(i)
                i = move[i]
            for j in cycle:
                profiles[j][len(cycle)] += 1
    buckets = {}
    for i, profile in enumerate(profiles):
        buckets.setdefault((None if root is None else root[i],
                            tuple(sorted(profile.items()))), []).append(i)

    from .operator_stabilizer import AnchorMaps
    verifier = AnchorMaps(support,n,"permutation",check,capture=capture)
    groups = []
    for bucket in buckets.values():
        local = []
        for i in bucket:
            for part in local:
                if verifier.verify(part[0], i):
                    part.append(i)
                    break
            else:
                local.append([i])
        groups.extend(local)
    blocks = tuple(tuple(row) for row in groups)
    return (blocks, verifier.finish(blocks)) if root is not None else blocks


def _necklace(row):
    """Lexicographically least cyclic rotation, in linear time."""
    n = len(row)
    doubled = row + row
    i, j, k = 0, 1, 0
    while i < n and j < n and k < n:
        a, b = doubled[i+k], doubled[j+k]
        if a == b:
            k += 1
            continue
        if a > b:
            i += k+1
            if i == j:
                i += 1
        else:
            j += k+1
            if i == j:
                j += 1
        k = 0
    p = min(i, j)
    return doubled[p:p+n]


def _period(row):
    """Minimal cyclic period from the prefix-function."""
    prefix = [0]*len(row)
    for i in range(1, len(row)):
        j = prefix[i-1]
        while j and row[i] != row[j]:
            j = prefix[j-1]
        if row[i] == row[j]:
            j += 1
        prefix[i] = j
    p = len(row)-prefix[-1]
    return p if len(row) % p == 0 else len(row)


def _canonical(state, colors):
    seen, cycles = set(), []
    for i in range(len(state)):
        if i in seen:
            continue
        cycle = []
        while i not in seen:
            seen.add(i)
            cycle.append(colors[i])
            i = state[i]
        cycles.append(_necklace(tuple(cycle)))
    return tuple(sorted(cycles))


def _representative(signature, blocks):
    cursor = [0]*len(blocks)
    state = [None]*sum(map(len, blocks))
    for row in signature:
        cycle = []
        for color in row:
            cycle.append(blocks[color][cursor[color]])
            cursor[color] += 1
        for i, j in zip(cycle, cycle[1:]+cycle[:1]):
            state[i] = j
    return tuple(state)


def _orbit_size(signature, group_order):
    centralizer = prod(factorial(m) * (len(row)//_period(row))**m
                       for row, m in Counter(signature).items())
    return group_order//centralizer


def _lifts(signature, blocks):
    """Stream unique physical permutations with the given colored necklaces.

    Within a cycle, select the least vertex among equivalent rotations as
    the anchor. Order identical necklace cycles by that anchor. This removes
    exactly the stabilizer actions; other assignments are not discarded.
    """
    slots = []
    position = 0
    previous_row = None
    previous_anchor = None
    for row in signature:
        start = position
        period = _period(row)
        for j, color in enumerate(row):
            slots.append((color, start if j and j % period == 0 else None,
                          previous_anchor if j == 0 and row == previous_row else None))
            position += 1
        previous_row, previous_anchor = row, start
    n = len(slots)
    assignment = [-1]*n
    used = set()
    # Explicit backtracking stack: no factorial group list or recursion.
    choices = [None]*n
    depth = 0
    while depth >= 0:
        if depth == n:
            state = [None]*n
            start = 0
            for row in signature:
                cycle = assignment[start:start+len(row)]
                for i, j in zip(cycle, cycle[1:]+cycle[:1]):
                    state[i] = j
                start += len(row)
            yield tuple(state)
            depth -= 1
            used.remove(assignment[depth])
            continue
        color, rotate_anchor, previous = slots[depth]
        if choices[depth] is None:
            floor = max(assignment[rotate_anchor] if rotate_anchor is not None else -1,
                        assignment[previous] if previous is not None else -1)
            choices[depth] = filter(lambda i, floor=floor: i > floor, blocks[color])
        value = next(choices[depth], None)
        if value is None:
            choices[depth] = None
            depth -= 1
            if depth >= 0:
                used.remove(assignment[depth])
            continue
        if value in used:
            continue
        assignment[depth] = value
        used.add(value)
        depth += 1


@dataclass(frozen=True)
class SymmetricCycleLayers:
    seed: tuple
    blocks: tuple
    layers: tuple
    sizes: tuple

    def layer_sizes(self):
        return self.sizes

    def iter_layer_states(self, depth):
        if 0 <= depth < len(self.layers):
            for signature in self.layers[depth]:
                for row in _lifts(signature, self.blocks):
                    yield tuple(self.seed[i] for i in row)

    @classmethod
    @optional_proof
    def compile(cls, seed, moves, limit, check, reachable_lower=1):
        if limit < 1 or not moves or len(set(seed)) != len(seed):
            return None
        tick = check if check is not None else lambda: None
        n = len(seed)
        blocks = _blocks(moves, tick)
        order = prod(map(factorial, map(len, blocks)))
        if order == 1:
            return None
        colors = [None]*n
        for color, block in enumerate(blocks):
            for i in block:
                colors[i] = color
        lower = (reachable_lower-1)//order+1
        if lower > limit:
            return None
        table = LocalTable(check, total=lower)
        table.storage.fits(lower*table.storage.tuple_bytes(n))
        root = _canonical(tuple(range(n)), colors)
        layers, sizes, seen = [(root,)], [], {root}
        while True:
            following, count = [], 0
            for signature in layers[-1]:
                tick()
                count += _orbit_size(signature, order)
                state = _representative(signature, blocks)
                for move in moves:
                    tick()
                    child = _canonical(tuple(state[j] for j in move), colors)
                    if child not in seen:
                        if len(seen) >= limit:
                            raise ProofUnavailable("SYMMETRIC_CYCLE_TABLE_FULL")
                        table.add(child, *child)
                        seen.add(child)
                        following.append(child)
            sizes.append(count)
            table.advance(seen, len(layers[-1]))
            if not following:
                break
            layers.append(tuple(following))
        if not reachable_lower <= sum(sizes) <= factorial(n):
            raise RuntimeError("SYMMETRIC_CYCLE_ORBIT_MISMATCH")
        return cls(seed, blocks, tuple(layers), tuple(sizes))
