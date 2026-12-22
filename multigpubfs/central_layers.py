"""Exact layers for certified involutions with one common central commutator.

The caller certifies the independent parity axes and the central extension.
The graph alone describes which generator pairs toggle the central bit.
"""

from itertools import combinations
from math import comb
from time import perf_counter


_MAX_AXES = 256
_MAX_CELLS = 250_000
_MAX_SUBPROBLEMS = 32_768
_MAX_WORK = 2_000_000
_MAX_MASKS = 250_000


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
    if not isinstance(conflicts, tuple) or len(conflicts) > _MAX_AXES:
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
    work = cells = 0

    def solve(mask):
        nonlocal work, cells
        _check(deadline)
        if mask in memo:
            return memo[mask]
        size = mask.bit_count()
        work += size
        if work > _MAX_WORK:
            raise _Limit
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
            work += len(left) * len(right)
            if work > _MAX_WORK:
                raise _Limit
            out = [0] * (len(left) + len(right) - 1)
            for i, a in enumerate(left):
                for j, b in enumerate(right):
                    out[i + j] += a * b
        cells += len(out)
        if cells > _MAX_CELLS or len(memo) >= _MAX_SUBPROBLEMS:
            raise _Limit
        memo[mask] = tuple(out)
        return memo[mask]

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
            return tuple(comb(m, h) for h in range(m + 1))
        independent = _independence(conflicts, full, deadline)
        layers = [0] * (m + 5)
        for h in range(m + 1):
            free = independent[h] if h < len(independent) else 0
            alone = comb(isolated.bit_count(), h)
            layers[h] += 2 * comb(m, h) - free
            layers[h + 2] += free - alone
            layers[h + 4] += alone
        while not layers[-1]:
            layers.pop()
        _check(deadline)
        return tuple(layers)
    except _Limit:
        return None


def central_supports(conflicts, depth, *, deadline=None):
    """Return exact (support, alternate) pairs for one depth, never a partial layer.

    At most 250,000 candidate supports and 2,000,000 search steps, or None.
    Alternate is relative to the canonical ordered product of selected axes.
    """
    try:
        full, isolated = _validate(conflicts, deadline)
        if type(depth) is not int:
            return None
        m = len(conflicts)
        if depth < 0 or depth > m + 4:
            return ()
        out = []
        incident = full ^ isolated
        same = comb(m, depth)
        extra = comb(isolated.bit_count(), depth - 4) if incident and depth >= 4 else 0
        if same + extra > _MAX_MASKS:
            return None
        remaining = _MAX_MASKS - same - extra
        work = 0
        for selected in combinations(_bits(full), depth):
            _check(deadline)
            mask = sum(selected)
            out.append((mask, 0))
            if incident and any(conflicts[bit.bit_length() - 1] & mask for bit in selected):
                out.append((mask, 1))
        if extra:
            for selected in combinations(_bits(isolated), depth - 4):
                _check(deadline)
                out.append((sum(selected), 1))

        def independent(available, need, mask):
            nonlocal remaining, work
            work += 1
            if work > _MAX_WORK:
                raise _Limit
            _check(deadline)
            if not (available | mask) & incident:
                return
            if not need:
                if mask & incident:
                    if not remaining:
                        raise _Limit
                    remaining -= 1
                    out.append((mask, 1))
                return
            while available.bit_count() >= need:
                bit = available & -available
                available ^= bit
                independent(available & ~conflicts[bit.bit_length() - 1], need - 1, mask | bit)

        if incident and 2 < depth <= m + 2:
            independent(full, depth - 2, 0)
        _check(deadline)
        return tuple(out)
    except _Limit:
        return None
