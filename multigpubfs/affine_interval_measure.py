"""Exact inter-owner labelled arcs for balanced intervals on a prime-field box.

The coordinates certify the prime field and its original labelled maps. This
counts the entire p**r box, including points outside a reachable orbit. It
does not model a particular frontier, packet combination or physical bytes.

For F(a,b) = #{x: rank(x)<a, rank(Mx+c)<b}, process output digits from high
to low. Eliminate the *lowest* free input digit in each equality. A solved
digit is then a function only of more significant digits. Consequently the
order on each fibre is exactly the lexicographic order of its free digits:
among solutions to the output prefix, x<a always selects an initial segment.
Only the length of that segment needs to be carried from one step to the next.
"""
from collections import Counter
from typing import NamedTuple

from .affine_coordinates import _vector


def _floor_sum(n, p, a, b, check):
    """Sum floor((a*t + b)/p) for 0 <= t < n, including signed b."""
    value = 0
    while n:
        check()
        q, a = divmod(a, p)
        value += q * n * (n - 1) // 2
        q, b = divmod(b, p)
        value += q * n
        # Transpose the remaining lattice triangle. If a is zero the
        # reduced b is below p and the next n is zero.
        n, b = divmod(a * n + b, p)
        p, a = a, p
    return value


def _below(n, p, slope, offset, limit, check):
    """Count t<n with (slope*t+offset) mod p < limit in O(log p)."""
    if not n or not limit:
        return 0
    if n == 1:
        return int(offset < limit)
    # For z=q*p+u, floor(z/p) - floor((z-limit)/p) equals [u<limit].
    return (_floor_sum(n, p, slope, offset, check)
            - _floor_sum(n, p, slope, offset - limit, check))


class _Step(NamedTuple):
    lower: int       # Number of assignments to the lower free digits.
    slope: int       # Zero denotes a dependent output row.
    inverse: int
    tail: tuple      # Reduced coefficients strictly above this pivot.
    reductions: tuple  # Earlier equations subtracted from this one.


def _compile(rows, p, check):
    """One elimination for all shifts and all source/destination cuts."""
    pivots = {}
    steps = []
    for index, row in enumerate(rows):  # Already in descending output order.
        check()
        work = list(row)
        reductions = []
        for digit, slope in enumerate(work):
            if not slope:
                continue
            if digit not in pivots:
                lower = p ** (digit - sum(i < digit for i in pivots))
                inverse = pow(slope, -1, p)
                tail = tuple((i, work[i]) for i in range(digit + 1, len(work)) if work[i])
                pivots[digit] = (index, inverse, tail)
                steps.append(_Step(lower, slope, inverse, tail, tuple(reductions)))
                break
            check()
            earlier, inverse, tail = pivots[digit]
            factor = slope * inverse % p
            reductions.append((earlier, factor))
            # All coefficients of the earlier pivot below digit are zero.
            for i, coefficient in tail:
                work[i] = (work[i] - factor * coefficient) % p
        else:
            steps.append(_Step(0, 0, 0, (), tuple(reductions)))
    return tuple(steps)


def _reduce(steps, values, p, check):
    """Apply the same lower triangular row operations to a right hand side."""
    result = []
    for step, value in zip(steps, values):
        check()
        result.append((value - sum(k * result[j] for j, k in step.reductions)) % p)
    return tuple(result)


def _projections(steps, digits, p, check):
    """Precompute both uses of every internal cut, shared by all biases."""
    sources, targets = {}, {}
    for index, point in digits.items():
        check()
        sources[index] = tuple(sum(k * point[j] for j, k in step.tail) % p for step in steps)
        # Low zero digits cannot make a strict comparison succeed.
        prefix = tuple(reversed(point))[:len(steps)]
        stop = len(prefix)
        while not prefix[stop - 1]:
            stop -= 1
        prefix = prefix[:stop]
        reduced = _reduce(steps, prefix, p, check)
        # On the equality fibre, y_j = reduced_row_j*x + reduced_c_j
        # + b_j - reduced_b_j because the coefficient of y_j stays one.
        targets[index] = tuple((limit, limit - value) for limit, value in zip(prefix, reduced))
    # For x<N all remaining blocks are full, so no source tail is read.
    sources[len(digits) + 1] = ()
    return sources, targets


def _prefix(size, source, target, steps, shift, p, check):
    """Count F(a,b) for a nonzero source cut and an interior output cut."""
    below = 0
    for j, (limit, correction) in enumerate(target):
        check()
        step = steps[j]
        if not step.slope:
            value = (shift[j] + correction) % p
            if value != limit:
                return below + (size if value < limit else 0)
            continue

        # With higher free digits fixed, each pivot value occurs in one
        # block of L consecutive solutions. A complete p*L group contributes
        # limit*L smaller outputs and L extensions of the equality prefix.
        lower = step.lower
        full, rest = divmod(size, p * lower)
        size = full * lower
        below += size * limit
        if rest:
            # The unique split group must agree with the original cut a in
            # every more significant input digit (solved ones included).
            offset = (source[j] + shift[j] + correction) % p
            count, tail = divmod(rest, lower)
            below += lower * _below(count, p, step.slope, offset, limit, check)
            if (step.slope * count + offset) % p < limit:
                below += tail
            equal = (limit - offset) * step.inverse % p
            if equal < count:
                size += lower
            elif equal == count:
                size += tail
        if not size:
            break
    return below


def _node_runs(rank_nodes, world):
    """Use physical rank membership without publishing host identifiers."""
    if rank_nodes is None or len(rank_nodes) != world or None in rank_nodes:
        return ()
    runs = {}
    for i, node in enumerate(rank_nodes):
        spans = runs.setdefault(node, [])
        if spans and spans[-1][1] == i:
            spans[-1] = (spans[-1][0], i+1)
        else:
            spans.append((i, i+1))
    return tuple(runs.values()) if len(runs) > 1 else ()


def _crossings(cuts, steps, sources, targets, shift, p, check, node_runs=()):
    """Inclusion-exclusion on each diagonal owner rectangle."""
    world = len(cuts) - 1

    def f(i, j):
        if not i or not j:
            return 0
        if j == world:
            return cuts[i]
        return _prefix(cuts[i], sources[i], targets[j], steps, shift, p, check)

    rank_flows = []
    previous = received = 0
    for i in range(world):
        check()
        diagonal = f(i + 1, i + 1)
        local = diagonal + previous - f(i + 1, i) - f(i, i + 1)
        # The vertical strip counts every preimage, even for a singular
        # action. Remove the same local rectangle from both marginals.
        end = f(world, i + 1)
        flow = cuts[i + 1] - cuts[i] - local, end - received - local
        if node_runs:
            rank_flows.append(flow)
        yield flow
        previous, received = diagonal, end

    # For a node with input/output set U the local count is the mass
    # of U x U, including distinct ranks on that node. Only these
    # rectangles are needed, even for an interleaved assignment.
    for spans in node_runs:
        check()
        if len(spans) == 1 and spans[0][1] == spans[0][0]+1:
            yield rank_flows[spans[0][0]]
            continue
        local = sum(f(b, d) - f(a, d) - f(b, c) + f(a, c)
                    for a, b in spans for c, d in spans)
        outgoing = sum(cuts[b] - cuts[a] for a, b in spans)
        incoming = sum(f(world, b) - f(world, a) for a, b in spans)
        yield outgoing - local, incoming - local


def interval_measure(coordinates, world, *, check=None, rank_nodes=None, replay_bounds=False):
    """Count crossings by sending and receiving owner and by original label, with multiplicity.

    The input is a certified prime-field action with least significant input
    digit first. Matrices may be singular. A cancellation from check propagates
    without returning an incomplete count.
    """
    if check is None:
        def check():
            pass
    check()
    p, domain = coordinates.prime, coordinates.domain
    if (type(world) is not int or not 2 <= world <= 128 or type(domain) is not int
            or domain < world or type(p) is not int or p < 2):
        raise ValueError("AFFINE_INTERVAL_GEOMETRY")
    width, remaining = 0, domain
    while remaining > 1:
        check()
        remaining, remainder = divmod(remaining, p)
        if remainder:
            raise ValueError("AFFINE_INTERVAL_DOMAIN")
        width += 1

    rows, extra = divmod(domain, world)
    cuts = tuple(i * rows + min(i, extra) for i in range(world + 1))
    digits = {}
    active = 0
    for i in range(1, world):
        check()
        point, value = [], cuts[i]
        for j in range(width):
            value, digit = divmod(value, p)
            point.append(digit)
            if digit:
                active = max(active, width - j)
        digits[i] = tuple(point)

    # If all cuts have trailing zero digits, those low output rows do not
    # participate in any owner decision. Keep *all* input columns.
    identity = tuple(tuple(int(i == j) for j in range(width))
                     for i in range(width - 1, width - active - 1, -1))
    groups, by_label = {}, []
    for label, (matrix, delta) in enumerate(zip(coordinates.M, coordinates.c, strict=True)):
        check()
        if len(matrix) != width:
            raise ValueError("AFFINE_INTERVAL_MATRIX_SHAPE")
        key = tuple(_vector(row, width, p) for row in reversed(matrix))[:active]
        shift = _vector(delta, width, p)[::-1][:active]
        by_label.append(0)
        if not any(shift) and key == identity:
            continue
        groups.setdefault(key, {}).setdefault(shift, []).append(label)

    node_runs = _node_runs(rank_nodes, world)
    if replay_bounds:
        # A label contributes at most min(selected inputs, crossing
        # inputs) per source. Keep multiplicity, including singular maps.
        # Identically local labels add zero and need no histogram entry.
        rank_hist = [Counter() for _ in range(world)]
        node_hist = [Counter() for _ in node_runs]
    node_send, node_recv = [0]*len(node_runs), [0]*len(node_runs)
    by_source = [0] * world
    by_destination = [0] * world
    for key, shifts in groups.items():
        check()
        steps = _compile(key, p, check)
        sources, targets = _projections(steps, digits, p, check)
        for shift, labels in shifts.items():
            check()
            reduced = _reduce(steps, shift, p, check)
            count = 0
            crossings = _crossings(cuts, steps, sources, targets, reduced, p, check, node_runs)
            for owner in range(world):
                arcs, incoming = next(crossings)
                by_source[owner] += len(labels) * arcs
                by_destination[owner] += len(labels) * incoming
                if replay_bounds and arcs:
                    rank_hist[owner][arcs] += len(labels)
                count += arcs
            for node, (sent, received) in enumerate(crossings):
                if replay_bounds and sent:
                    node_hist[node][sent] += len(labels)
                node_send[node] += len(labels) * sent
                node_recv[node] += len(labels) * received
            for label in labels:
                by_label[label] = count
    check()
    extra = {}
    if node_runs:
        extra["inter_node"] = dict(total=sum(node_send), by_source=tuple(node_send),
                                   by_destination=tuple(node_recv), scope="FULL_COORDINATE_DOMAIN",
                                   exact=True, rank_runs=node_runs)
    if replay_bounds:
        from .affine_owner_coordinates import _cut_envelope
        sizes = tuple(b-a for a, b in zip(cuts, cuts[1:]))
        extra["cut_envelope"] = _cut_envelope(rank_hist, sizes)
        if node_runs:
            node_sizes = tuple(sum(cuts[b]-cuts[a] for a, b in spans) for spans in node_runs)
            extra["inter_node"]["cut_envelope"] = _cut_envelope(node_hist, node_sizes)
        check()
    return dict(**extra, total=sum(by_source), by_source=tuple(by_source), by_destination=tuple(by_destination),
                by_label=tuple(by_label),
                guaranteed_local_labels=by_label.count(0), scope="FULL_COORDINATE_DOMAIN", exact=True)
