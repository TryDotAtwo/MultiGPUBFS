"""Cyclic owner charts for arbitrary labelled affine actions over a prime field.

The direction space D_g = span(c_g, columns of M_g-I) is the span of
all displacements, by evaluating at zero and at the unit vectors. A
whole label is local for world=p**k iff D_g maps to the high digits.
Detected directions are used only to propose Q. Every transition is
still lowered in its original position by the ordinary physical codec.
"""

from collections import Counter
from fractions import Fraction

from .affine_coordinates import _Budget, _identity
from .matrix_coordinates import _inverse, _product, _rref
from .physical_coordinates import (
    AffineLayoutPlan, AffineOwnerCost, certify_affine_basis,
)


def _spaces(source, budget):
    width, prime = len(source.basis), source.prime
    spaces = Counter()
    for matrix, shift in zip(source.M, source.c, strict=True):
        columns = tuple(tuple((a - (i == j)) % prime for i, a in enumerate(col))
                        for j, col in enumerate(zip(*matrix)))
        rows, _ = _rref((*columns, shift), width, prime, budget)
        if rows:
            spaces[rows] += 1
    return spaces


def _quotient(spaces, block, width, prime, budget):
    """Coalesce labels that differ only in the already local subspace."""
    reduced = Counter()
    for rows, count in spaces.items():
        residual = []
        for row in rows:
            for pivot, vector in block:
                budget.charge()
                if row[pivot]:
                    budget.charge(width)
                    row = tuple((a - row[pivot] * b) % prime for a, b in zip(row, vector))
            residual.append(row)
        basis, _ = _rref(residual, width, prime, budget)
        if basis:
            reduced[basis] += count
    return reduced


def _targets(places, prime):
    # Pair equal or opposite nonzero place values modulo world. Use a
    # star per class so the contrasts are independent even when several
    # digits have the same weight. An untouched anchor completes each star.
    identity = _identity(len(places))
    local, pairs, roots = [], [], {}
    for i, weight in enumerate(places):
        if not weight:
            local.append(identity[i])
            continue
        key = abs(weight)
        if key not in roots:
            roots[key] = i
            continue
        root = roots[key]
        contrast = list(identity[i])
        contrast[root] = (-1 if weight == places[root] else 1) % prime
        pairs.append(tuple(contrast))
    return local, pairs


def _complete(columns, identity, prime, budget):
    _, pivots = _rref(columns, len(identity), prime, budget)
    return tuple(zip(*columns, *(unit for i, unit in enumerate(identity) if i not in pivots)))


def _change(source, places, budget):
    width, prime = len(places), source.prime
    local, pairs = _targets(places, prime)
    if not local and not pairs:
        return None
    spaces = _spaces(source, budget)
    directions, targets = [], []
    while len(targets) < len(local):
        # Gain is the original label multiplicity per additional dimension,
        # not a device price. Recompute in the quotient after each block.
        # This is a greedy proposal, not a proof of an optimal owner cut.
        free = len(local) - len(targets)
        best = min((s for s in spaces if len(s) <= free),
                   key=lambda s: (-Fraction(spaces[s], len(s)), s), default=None)
        if best is None:
            break
        directions.extend(best)
        targets.extend(local[len(targets):len(directions)])
        if len(targets) < len(local) or pairs:
            block = tuple((next(i for i, v in enumerate(row) if v), row) for row in best)
            spaces = _quotient(spaces, block, width, prime, budget)

    # A single independent residual ray can be put on a paired contrast.
    # Matroid greedy maximizes the number of labels witnessed on those rays.
    if pairs:
        rays = sorted((s for s in spaces if len(s) == 1), key=lambda s: (-spaces[s], s))
        for ray in rays:
            rows, _ = _rref((*directions, *ray), width, prime, budget)
            if len(rows) > len(directions):
                targets.append(pairs[len(targets) - len(local)])
                directions.extend(ray)
                if len(targets) == len(local) + len(pairs):
                    break
    if not directions:
        return None
    identity = _identity(width)
    old = _complete(directions, identity, prime, budget)
    new = _complete(targets, identity, prime, budget)
    return _product(new, _inverse(old, prime, budget), prime, budget)


def _crossings(coordinates, places, exact, budget):
    """Count logical arcs. No inference about frontier density, bytes or time."""
    width, p, domain = len(places), coordinates.prime, coordinates.domain
    always_local = total = 0
    for matrix, shift in zip(coordinates.M, coordinates.c, strict=True):
        rows = {i: tuple((a - (i == j)) % p for j, a in enumerate(row)) + (shift[i],)
                for i, row in enumerate(matrix) if places[i]}
        changed = [i for i, row in rows.items() if any(row)]
        if not changed:
            always_local += 1
            continue
        # Count solutions where all significant digits agree. This is
        # necessary and sufficient when the owner is the low base-p digits.
        _, pivots = _rref(tuple(rows[i] for i in changed), width + 1, p, budget)
        local = 0 if width in pivots else domain // p ** len(pivots)
        if len(changed) == 2:
            i, j = changed
            if abs(places[i]) == abs(places[j]):
                sign = 1 if places[i] == places[j] else -1
                if all((a + sign * b) % p == 0 for a, b in zip(rows[i], rows[j])):
                    # The digit sum (difference) stays fixed modulo p. At
                    # sum p-1 (difference 0) it has a unique integer lift.
                    # These domain/p parents stay local, even for a shear.
                    local = max(local, domain // p)
        total += domain - local
    return AffineOwnerCost(total, exact, always_local)


def compile_owner_layout(source, hardware, world, *, maximum_work=None, deadline=None, check=None,
                         quotient=False):
    """Construct one owner proposal using no state or owner-pair enumeration."""
    width, p = len(source.basis), source.prime
    if (hardware.owner_axes or type(world) is not int or not 2 <= world <= min(128, source.domain)):
        raise ValueError("AFFINE_LAYOUT_OWNER_PROOF")
    _, words, lanes, tiles = hardware.axes(width)
    budget = _Budget(maximum_work, deadline, check)
    # Symmetric representatives expose opposite weights over arbitrary
    # cyclic rank counts. A zero residue is an unconditionally local digit.
    places = tuple((pow(p, i, world) + world // 2) % world - world // 2 for i in range(width))
    if quotient:
        from .physical_coordinates import _common_unitriangular

        if source.domain % world:
            raise ValueError("AFFINE_LAYOUT_OWNER_GEOMETRY_UNSUPPORTED")
        digits = sum(bool(x) for x in places)
        transform = _common_unitriangular(source, tuple(range(width)), budget, quotient_digits=digits)
    else:
        transform = _change(source, places, budget)
    if transform is None or transform == _identity(width):
        raise ValueError("NO_NONIDENTITY_MODEL_PROPOSAL")
    changed = certify_affine_basis(source, transform, _budget=budget)
    if quotient:
        # In this chart every label induces a permutation of owners.
        # The bias may move a complete fiber but cannot split it.
        for matrix in changed.M:
            budget.charge(digits * width)
            if any(matrix[i][j] != int(i == j) for i in range(digits) for j in range(i, width)):
                raise ValueError("AFFINE_OWNER_QUOTIENT_PROOF")
    exact = source.domain % world == 0
    return AffineLayoutPlan(
        changed, transform, changed.inverse_transform, (), words, lanes, tiles,
        _crossings(source, places, exact, budget), _crossings(changed, places, exact, budget),
        2, "UNITRIANGULAR_OWNER_QUOTIENT" if quotient else "CYCLIC_DISPLACEMENT_SPACES", hardware.hardware_key,
    )


def _cut_envelope(histograms, fiber):
    """Compress the upper cut for any subset of distinct input states.

    With x parents in one owner fiber, a label with c crossing parents
    contributes at most min(c,x). The sum is concave. Merge decreasing
    marginal slopes across owners to maximize it at fixed global work.
    A lower bound follows by pricing the complement. Both extrema are
    attained over arbitrary subsets when each label routes whole fibers.
    """
    slopes = Counter()
    sizes = (fiber for _ in histograms) if type(fiber) is int else fiber
    for counts, size in zip(histograms, sizes, strict=True):
        degree = sum(counts.values())
        previous = 0
        for cut, labels in sorted(counts.items()):
            if cut > previous:
                slopes[degree] += cut - previous
            degree -= labels
            previous = cut
        slopes[0] += size - previous
    return tuple((d, n) for d, n in sorted(slopes.items(), reverse=True) if n)


def _add_digit(target, source, step, start, length):
    """Add the circular sum for digit values in [start, start + length).

    The rank residues form gcd(step, world) cycles. A complete turn
    contributes a constant, and the remainder is a sliding window.
    """
    from math import gcd

    world = len(source)
    cycles = gcd(step, world)
    period = world // cycles
    turns, tail = divmod(length, period)
    for base in range(cycles):
        total = turns * sum(source[(base + i*step) % world] for i in range(period)) if turns else 0
        window = sum(source[(base - i*step) % world] for i in range(tail))
        pos = base
        for _ in range(period):
            target[(pos + start*step) % world] += total + window
            pos = (pos + step) % world
            window += source[pos] - source[(pos - tail*step) % world]


def _translation_routes(bias, p, world, budget):
    """Joint counts of source residue and cyclic displacement, not independent marginals.

    Each digit either wraps modulo p or does not. Within either range its
    contribution to child minus parent is constant. O(digits * world**2)
    time and O(world**2) space, independent of the number of vertices.
    """
    rows = {0: [1] + [0]*(world - 1)}
    step = 1
    for shift in bias:
        updated = {}
        for displacement, counts in rows.items():
            budget.charge(world)
            for start, length, delta in ((0, p-shift, shift), (p-shift, shift, shift-p)):
                if length:
                    dest = (displacement + step*delta) % world
                    _add_digit(updated.setdefault(dest, [0]*world), counts, step, start, length)
        rows = updated
        step = step*p % world
    return rows


def _floor_sum(n, modulus, a, b):
    """Sum floor((a*i+b)/modulus) over 0 <= i < n by Euclidean reciprocity."""
    total = 0
    while True:
        scale, a = divmod(a, modulus)
        shift, b = divmod(b, modulus)
        total += scale*n*(n-1)//2 + shift*n
        n, b = divmod(a*n + b, modulus)
        if not n:
            return total
        a, modulus = modulus, a


def _digit_pairs(p, world, a, b, budget):
    """Histogram of x mod world and ((a*x+b) mod p) mod world.

    Write x=r+world*t and y=s+world*u. Then u=a*t+offset mod p.
    The difference of two floors counts u below the size of fiber s.
    Coprimality of world and p makes the change of variables invertible.
    """
    inverse = pow(world, -1, p)
    for r in range(world):
        budget.charge(world)
        n = (p-1-r)//world + 1
        for s in range(world):
            limit = (p-1-s)//world + 1
            offset = ((a*r+b-s)*inverse) % p
            count = _floor_sum(n, p, a, offset) - _floor_sum(n, p, a, offset-limit)
            if count:
                yield r, s, count


def _floor_moments(n, modulus, a, b):
    """Return sums of f, i*f and f*f for f=floor((a*i+b)/modulus)."""
    scale, a = divmod(a, modulus)
    shift, b = divmod(b, modulus)
    linear = n*(n-1)//2
    square = n*(n-1)*(2*n-1)//6
    h = (a*(n-1) + b)//modulus if n else 0
    total = weighted = squared = 0
    if h:
        # Level j+1 starts at ceil(((j+1)*modulus-b)/a). Transposing
        # the staircase exchanges the two axes and reduces the modulus.
        first, indexed, second = _floor_moments(h, a, modulus, modulus-b+a-1)
        total = n*h - first
        weighted = h*linear - (second-first)//2
        squared = n*h*h - 2*indexed - first
    return (total + scale*linear + shift*n,
            weighted + scale*square + shift*linear,
            squared + scale*scale*square + shift*shift*n
            + 2*(scale*weighted + shift*total + scale*shift*linear))


def _residue_prefix(n, p, a, b, limit):
    """Count and sum residues (a*i+b) mod p below limit for i in range(n)."""
    # F-G is the indicator of inclusion. On included rows F*I=(F²-G²+I)/2.
    f, fi, ff = _floor_moments(n, p, a, b)
    g, gi, gg = _floor_moments(n, p, a, b-limit)
    count = f-g
    return count, a*(fi-gi) + b*count - p*((ff-gg+count)//2)


def _shear_pairs(p, world, a, b, c, u, v, y, z, budget):
    """Count (u,v) -> (u+a*v+b,v+c) with arbitrary rank place weights."""
    inverse = pow(world, -1, p)
    pairs = Counter()
    # Split at the wrap of v+c. For v=start+world*t and
    # (a*v+b) mod p = s+world*k, the first two moments needed are
    # count and sum(k). For each u residue the wrap count is affine in k.
    for lo, hi in ((0, p-c), (p-c, p)):
        for start in range(lo, min(lo+world, hi)):
            n = (hi-1-start)//world + 1
            for s in range(min(p, world)):
                budget.charge(world)
                offset = ((a*start+b-s)*inverse) % p
                count, steps = _residue_prefix(n, p, a, offset, (p-1-s)//world + 1)
                if not count:
                    continue
                for r in range(min(p, world)):
                    size = (p-1-r)//world + 1
                    stay = ((p-1-r-s)//world + 1)*count - steps
                    src = (u*r + v*start) % world
                    dst = (y*(r+s) + z*((start+c) % p)) % world
                    pairs[src, dst] += stay
                    pairs[src, (dst-y*p) % world] += size*count - stay
    return tuple((x, y, n) for (x, y), n in pairs.items() if n)


def _block_routes(matrix, bias, p, world, budget):
    """Factor into independent input/output digits and isolated affine shears."""
    from math import gcd

    if gcd(world, p) != 1:
        return None
    weights = [pow(p, j, world) for j in range(len(matrix))]
    outputs = [tuple(i for i, a in enumerate(column) if a) for column in zip(*matrix)]
    consumed = set()
    blocks = []
    for i, row in enumerate(matrix):
        inputs = [j for j, a in enumerate(row) if a]
        if len(inputs) < 2:
            continue
        if len(inputs) != 2:
            return None
        u, v = sorted(inputs, key=lambda j: len(outputs[j]))
        if outputs[u] != (i,) or row[u] != 1 or len(outputs[v]) != 2:
            return None
        z, = (out for out in outputs[v] if out != i)
        if matrix[z][v] != 1 or sum(map(bool, matrix[z])) != 1:
            return None
        consumed.update(inputs)
        blocks.append((u, v, i, z))
    if any(len(out) > 1 and j not in consumed for j, out in enumerate(outputs)):
        return None

    states = {(0, 0): 1}
    blocks.extend((j,) for j in range(len(matrix)) if j not in consumed)
    for block in blocks:
        if len(block) == 4:
            u, v, i, z = block
            pairs = _shear_pairs(p, world, matrix[i][v], bias[i], bias[z],
                                 weights[u], weights[v], weights[i], weights[z], budget)
        else:
            j, = block
            if outputs[j]:
                i, = outputs[j]
                dst, a, b = weights[i], matrix[i][j], bias[i]
            else:
                dst = a = b = 0
            pairs = tuple((weights[j]*r % world, dst*s % world, n)
                          for r, s, n in _digit_pairs(p, world, a, b, budget))
        updated = Counter()
        for (x, y), count in states.items():
            budget.charge(len(pairs))
            for r, s, n in pairs:
                updated[(x + r) % world, (y + s) % world] += count*n
        states = updated
    constant = sum(pow(p, i, world)*bias[i] for i, row in enumerate(matrix) if not any(row))
    rows = {}
    for (src, dst), count in states.items():
        rows.setdefault((constant+dst-src) % world, [0]*world)[src] += count
    return rows


def _coupled_routes(matrix, bias, p, world, budget):
    """Eliminate input digits, retaining only unresolved output equations.

    The result uses the same source/displacement table as translations.
    If the intermediate frontier outgrows the final residue table, try
    a factored count before declining the proof. Keep the layout.
    """
    width = len(matrix)
    weights = [pow(p, i, world) for i in range(width)]
    support = [{j for j, value in enumerate(row) if value} for row in matrix]
    constant = sum(weights[i]*bias[i] for i in range(width) if not support[i]) % world
    # For a coupled row the first input produces p distinct partial
    # sums. Separable actions do not have this lower bound.
    if p > world**2:
        return _block_routes(matrix, bias, p, world, budget)
    remaining = set(range(width))
    active = ()
    states = {(0, constant, ()): 1}
    while remaining:
        budget.charge()
        # Minimize the number of unresolved equations after this step. Only the cost depends on this order.
        def score(j):
            return (sum(j in cols and len(cols) > 1 and i not in active
                        for i, cols in enumerate(support))
                    - sum(cols == {j} and i in active for i, cols in enumerate(support)), j)

        j = min(remaining, key=score)
        remaining.remove(j)
        touched = {i for i, cols in enumerate(support) if j in cols}
        for i in touched:
            support[i].remove(j)
        closed = tuple(i for i in touched if not support[i])
        live = tuple(sorted((set(active) | touched) - set(closed)))
        updated = Counter()
        for (src, dst, partial), count in states.items():
            offsets = dict(zip(active, partial))
            for x in range(p):
                budget.charge()
                target = dst + sum(weights[i]*((offsets.get(i, bias[i]) + matrix[i][j]*x) % p)
                                   for i in closed)
                carry = tuple((offsets.get(i, bias[i]) + matrix[i][j]*x) % p for i in live)
                key = ((src + weights[j]*x) % world, target % world, carry)
                if key not in updated and len(updated) == world**2:
                    return _block_routes(matrix, bias, p, world, budget)
                updated[key] += count
        active, states = live, updated
    rows = {}
    for (src, dst, _), count in states.items():
        rows.setdefault((dst-src) % world, [0]*world)[src] += count
    return rows


def _uneven_measure(source, world, runs, nodes, budget):
    whole, extra = divmod(source.domain, world)
    sizes = [whole + (rank < extra) for rank in range(world)]
    sent, received = [0]*world, [0]*world
    outgoing, incoming = [0]*len(runs), [0]*len(runs)
    cuts = [Counter() for _ in sizes]
    network = [Counter() for _ in sizes] if runs else []
    labels = []
    identity = _identity(len(source.M[0])) if source.M else ()
    for matrix, bias in zip(source.M, source.c, strict=True):
        rows = (_translation_routes(bias, source.prime, world, budget) if matrix == identity else
                _coupled_routes(matrix, bias, source.prime, world, budget))
        if rows is None:
            return None
        cut = 0
        for rank, count in enumerate(rows.get(0, [0]*world)):
            budget.charge(len(rows))
            crossing = sizes[rank] - count
            sent[rank] += crossing
            for delta, row in rows.items():
                dst = (rank + delta) % world
                if delta:
                    received[dst] += row[rank]
                if runs and nodes[dst] != nodes[rank]:
                    incoming[nodes[dst]] += row[rank]
            cuts[rank][crossing] += 1
            cut += crossing
            if runs:
                node = nodes[rank]
                remote = sum(row[rank] for delta, row in rows.items() if nodes[(rank+delta) % world] != node)
                outgoing[node] += remote
                network[rank][remote] += 1
        labels.append(cut)
    result = dict(cut_envelope=_cut_envelope(cuts, sizes), total=sum(sent),
                  by_source=tuple(sent), by_destination=tuple(received), by_label=tuple(labels),
                  guaranteed_local_labels=labels.count(0), scope="FULL_COORDINATE_DOMAIN", exact=True)
    if runs:
        result["inter_node"] = dict(cut_envelope=_cut_envelope(network, sizes), total=sum(outgoing),
                                    by_source=tuple(outgoing), by_destination=tuple(incoming),
                                    rank_runs=runs, scope="FULL_COORDINATE_DOMAIN", exact=True)
    return result


def cyclic_measure(source, world, *, rank_nodes=None, deadline=None):
    """Exact labeled cuts for low base-p digits, including singular maps.

    Unequal fibers use residue elimination, returning None if the partial
    sums outgrow the route table. For equal
    sizes at a fixed source rank, free high digits map uniformly onto one
    coset of the high-to-low block image. Group destinations by their
    canonical residual modulo this image. Counting ranks in a coset per
    node avoids both vertex enumeration and a rank-pair table.
    """
    from .affine_interval_measure import _node_runs

    p = source.prime
    if type(world) is not int or not 1 < world <= source.domain:
        raise ValueError("AFFINE_LAYOUT_OWNER_GEOMETRY_UNSUPPORTED")
    budget = _Budget(None, deadline, None)
    k, power = 0, 1
    while power < world:
        k += 1
        power *= p
    runs = _node_runs(rank_nodes, world)
    nodes = [None] * world
    for node, spans in enumerate(runs):
        for start, end in spans:
            nodes[start:end] = [node] * (end - start)
    if source.domain % world:
        return _uneven_measure(source, world, runs, nodes, budget)
    digits = [tuple(rank // p**i % p for i in range(k)) for rank in range(world)]
    sent, received = [0]*world, [0]*world
    outgoing, incoming = [0]*len(runs), [0]*len(runs)
    labels = []
    cuts = [Counter() for _ in digits]
    network = [Counter() for _ in digits] if runs else []
    fiber = source.domain // world
    for matrix, bias in zip(source.M, source.c, strict=True):
        budget.charge(k * len(matrix))
        rows, pivots = _rref(tuple(zip(*(row[k:] for row in matrix[:k]))), k, p, budget)

        def residual(vector):
            for row, pivot in zip(rows, pivots, strict=True):
                if vector[pivot]:
                    vector = tuple((x - vector[pivot]*y) % p for x, y in zip(vector, row))
            return vector

        budget.charge(world * k * (k + 2*len(rows)))
        targets = [residual(v) for v in digits]
        origins = [residual(tuple((bias[i] + sum(a*b for a, b in zip(matrix[i], v))) % p
                                  for i in range(k))) for v in digits]
        sources = Counter(origins)
        local_sources = Counter(zip(origins, nodes))
        local_targets = Counter(zip(targets, nodes))
        multiplicity = fiber // p**len(rows)
        cut = 0
        for rank, (src, dst, node) in enumerate(zip(origins, targets, nodes, strict=True)):
            stay = multiplicity if src == dst else 0
            cuts[rank][fiber - stay] += 1
            sent[rank] += fiber - stay
            received[rank] += sources[dst]*multiplicity - stay
            cut += fiber - stay
            if runs:
                remote = fiber - local_targets[src, node]*multiplicity
                network[rank][remote] += 1
                outgoing[node] += remote
                incoming[node] += (sources[dst] - local_sources[dst, node])*multiplicity
        labels.append(cut)
    result = dict(cut_envelope=_cut_envelope(cuts, fiber), total=sum(sent), by_source=tuple(sent), by_destination=tuple(received),
                  by_label=tuple(labels), guaranteed_local_labels=labels.count(0),
                  scope="FULL_COORDINATE_DOMAIN", exact=True)
    if runs:
        result["inter_node"] = dict(cut_envelope=_cut_envelope(network, fiber),
                                    total=sum(outgoing), by_source=tuple(outgoing),
                                    by_destination=tuple(incoming), rank_runs=runs,
                                    scope="FULL_COORDINATE_DOMAIN", exact=True)
    return result
