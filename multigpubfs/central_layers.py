"""Exact layers for certified involutions with one common central commutator.

The caller certifies the independent parity axes and the central extension.
The graph alone describes which generator pairs toggle the central bit.
"""

from itertools import combinations, islice
from math import comb
from struct import calcsize
from sys import getsizeof, maxsize
from time import perf_counter

from .host_memory import inventory


class _Limit(Exception):
    pass


def _bits(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def _check(deadline):
    if deadline is not None and perf_counter() >= deadline:
        raise _Limit


def _validate(conflicts, deadline):
    _check(deadline)
    if not isinstance(conflicts, tuple):
        raise _Limit
    m = len(conflicts)
    for i, row in enumerate(conflicts):
        if type(row) is not int or row < 0 or row.bit_length() > m or row & (1 << i):
            raise _Limit
    isolated = 0
    for i, row in enumerate(conflicts):
        _check(deadline)
        if not row:
            isolated |= 1 << i
        for bit in _bits(row):
            if not conflicts[bit.bit_length() - 1] & (1 << i):
                raise _Limit
    return (1 << m) - 1, isolated


def _independence(conflicts, full, deadline):
    memo = {0: (1,)}
    # The independent-set recurrence strictly deletes vertices. Memoization
    # changes the run time only. Skip cache entries if they would spend the
    # observed host/cgroup headroom, without changing the recurrence.
    available = inventory()["available_bytes"]
    stored = 0

    def solve(mask):
        nonlocal stored
        _check(deadline)
        if mask in memo:
            return memo[mask]
        # Isolates contribute (1+x)^t. Among remaining vertices branch
        # on a maximum-degree vertex to shorten the inclusion branch.
        degree = count = pivot = 0
        active = 0
        for bit in _bits(mask):
            n = (conflicts[bit.bit_length() - 1] & mask).bit_count()
            if n:
                active |= bit
                if n > degree:
                    degree, pivot = n, bit
            else:
                count += 1
        if count:
            left = tuple(comb(count, k) for k in range(count + 1))
            right = solve(active)
        else:
            component = pending = pivot
            while pending:
                bit = pending & -pending
                new = conflicts[bit.bit_length() - 1] & mask & ~component
                component |= new
                pending = (pending ^ bit) | new
            if component == mask:
                rest = mask ^ pivot
                exclude = solve(rest)
                include = solve(rest & ~conflicts[pivot.bit_length() - 1])
                out = list(exclude)
                if len(include) == len(out):
                    out.append(0)
                for k, value in enumerate(include, 1):
                    out[k] += value
                left = None
            else:
                left = solve(component)
                right = solve(mask ^ component)
        if left is not None:
            out = [0] * (len(left) + len(right) - 1)
            for i, a in enumerate(left):
                _check(deadline)
                for j, b in enumerate(right):
                    out[i + j] += a * b
        result = tuple(out)
        entry = getsizeof(mask) + getsizeof(result) + sum(map(getsizeof, result))
        if available is None or stored + getsizeof(memo) + entry <= available:
            memo[mask] = result
            stored += entry
        return result

    try:
        return solve(full)
    finally:
        memo.clear()


def central_layers(conflicts, *, deadline=None):
    """Return the complete histogram or None on invalid input or budget exhaustion."""
    try:
        full, isolated = _validate(conflicts, deadline)
        m = len(conflicts)
        if full == isolated:
            result = tuple(comb(m, h) for h in range(m + 1))
            _check(deadline)
            return result
        independent = _independence(conflicts, full, deadline)
        layers = [0] * (m + 5)
        for h in range(m + 1):
            _check(deadline)
            free = independent[h] if h < len(independent) else 0
            alone = comb(isolated.bit_count(), h)
            layers[h] += 2 * comb(m, h) - free
            layers[h + 2] += free - alone
            layers[h + 4] += alone
        while not layers[-1]:
            layers.pop()
        _check(deadline)
        return tuple(layers)
    except (_Limit, MemoryError, RecursionError):
        return None


def _supports(conflicts, depth, full, isolated, deadline):
    """Partition words by support and whether their central lift is toggled."""
    m = len(conflicts)
    if depth < 0 or depth > m + 4:
        return
    incident = full ^ isolated
    for selected in combinations(_bits(full), depth):
        _check(deadline)
        mask = sum(selected)
        yield mask, 0
        if any(conflicts[bit.bit_length() - 1] & mask for bit in selected):
            yield mask, 1
    if incident and depth >= 4:
        for selected in combinations(_bits(isolated), depth - 4):
            _check(deadline)
            yield sum(selected), 1

    def independent(available, need, mask):
        _check(deadline)
        if not (available | mask) & incident:
            return
        if not need:
            if mask & incident:
                yield mask, 1
            return
        while available.bit_count() >= need:
            bit = available & -available
            available ^= bit
            yield from independent(available & ~conflicts[bit.bit_length() - 1], need - 1, mask | bit)

    if incident and 2 < depth <= m + 2:
        yield from independent(full, depth - 2, 0)


def _materialize(conflicts, depth, deadline, sample):
    try:
        full, isolated = _validate(conflicts, deadline)
        if type(depth) is not int:
            return None
        if depth < 0 or depth > len(conflicts) + 4:
            return ()
        # Every weight-depth support contributes at least one result.
        # An isolated support costs four additional steps to flip the lift.
        mandatory = comb(len(conflicts), depth)
        if full != isolated and depth >= 4:
            mandatory += comb(isolated.bit_count(), depth - 4)
        available = inventory()["available_bytes"]
        # Each emitted pair is distinct. This excludes even the integer
        # payload, transient list and allocator overhead from the floor.
        capacity = maxsize if available is None else available // (getsizeof((0, 0)) + calcsize("P"))
        if (mandatory if sample is None else sample) > capacity:
            return None
        pairs = _supports(conflicts, depth, full, isolated, deadline)
        if sample is not None:
            pairs = islice(pairs, sample)
        out = []
        for item in pairs:
            if len(out) >= capacity:
                return None
            out.append(item)
        _check(deadline)
        return tuple(out)
    except (_Limit, MemoryError, RecursionError):
        return None


def central_supports(conflicts, depth, *, deadline=None):
    """Return every (support, alternate) pair for this depth or None."""
    return _materialize(conflicts, depth, deadline, None)


def central_sample(conflicts, depth, count, *, deadline=None):
    """Return a requested prefix of a separately counted layer, never a short prefix."""
    if type(count) is not int or count < 0:
        return None
    values = _materialize(conflicts, depth, deadline, count)
    return values if values is not None and len(values) == count else None
