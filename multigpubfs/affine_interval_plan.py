"""Find owner intervals in a new affine basis from labelled displacement spaces.

For x -> Mx+c the span of all displacements is exactly span(c, columns
of M-I): evaluate at zero and at the unit vectors. A change contained in
the low k digits stays in one aligned p**k bin. Only a bin split between
owners can send a record. This statement needs neither a uniform input
distribution nor a transitive group. All counts here refer to logical
labelled arcs, before duplicate removal, padding, or physical encoding.
"""

from collections import Counter, defaultdict
from functools import lru_cache

from .affine_coordinates import _Budget, _identity, _matvec
from .matrix_coordinates import _inverse
from .physical_coordinates import AffineLayoutPlan, AffineOwnerCost, certify_affine_basis


def _space_components(source, budget, incidence=None):
    """Finest direct sum on which each nonzero label occupies one summand.

    A vector chosen from a label image must be in its summand in any such
    decomposition. Every other vector from that label has zero projection
    on all other summands. Thus the support unions below are necessary.
    The resulting subsets of an independent basis also suffice.
    """
    r, p = len(source.basis), source.prime
    labels = []
    linear, shifts = set(), set()
    for m, c in zip(source.M, source.c, strict=True):
        budget.charge(r*r)
        images = tuple(tuple((x - (i == j)) % p for i, x in enumerate(row))
                       for j, row in enumerate(zip(*m)))
        # Put linear images before translations in each independent block.
        # A remaining translation then changes its new top digit by a
        # constant. Preserve its scale and identify both orientations.
        linear.update(v for v in images if any(v))
        if any(c):
            shifts.add(min(tuple(c), tuple(-x % p for x in c)))
        labels.append(tuple(v for v in (*images, c) if any(v)))
    chosen = []
    echelon = {}
    for vector in (*sorted(linear), *sorted(shifts), *_identity(r)):
        if len(chosen) == r:
            break
        row = vector
        for pivot in sorted(echelon):
            if row[pivot]:
                budget.charge(r)
                row = tuple((x-row[pivot]*y) % p for x, y in zip(row, echelon[pivot]))
        if any(row):
            pivot = next(i for i, x in enumerate(row) if x)
            scale = pow(row[pivot], -1, p)
            echelon[pivot] = tuple(x*scale % p for x in row)
            chosen.append(vector)
    dual = _inverse(tuple(zip(*chosen)), p, budget)
    parent = list(range(r))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    supports = {}
    first = []
    for vectors in labels:
        indices = set()
        for v in vectors:
            if v not in supports:
                supports[v] = tuple(i for i, x in enumerate(_matvec(dual, v, p, budget)) if x)
            indices.update(supports[v])
        if indices:
            if incidence is not None:
                incidence[frozenset(dual[i] for i in indices)] += 1
            anchor = min(indices)
            first.append(anchor)
            for i in indices:
                a, b = root(anchor), root(i)
                parent[max(a, b)] = min(a, b)
    weights = Counter(root(i) for i in first)
    groups = defaultdict(list)
    for j, row in enumerate(dual):
        groups[root(j)].append(row)
    return tuple((tuple(group), weights[k]) for k, group in groups.items())


def split_costs(domain, prime, digits, world, *, objective="aggregate"):
    """Nested-bin bounds, counting each input once even at coincident cuts."""
    if type(world) is not int or not 2 <= world <= min(domain, 128):
        raise ValueError("AFFINE_LAYOUT_OWNER_PROOF")
    if objective not in ("aggregate", "busiest"):
        raise ValueError("AFFINE_INTERVAL_OBJECTIVE")
    sizes, extra = divmod(domain, world)
    cuts = [sizes*i + min(extra, i) for i in range(world+1)]
    values = []
    for k in range(digits+1):
        length = prime**k
        split = {cut//length for cut in cuts if cut % length}
        if objective == "aggregate":
            values.append(len(split)*length)
        else:
            # A source interval intersects split bins only at its own ends,
            # possibly in the very same bin. Max of per-owner upper bounds.
            values.append(max(sum(min(b, (i+1)*length)-max(a, i*length)
                                  for i in {a//length, (b-1)//length} if i in split)
                              for a, b in zip(cuts, cuts[1:])))
    return tuple(values)


def optimal_blocks(groups, costs, budget):
    """Minimize sum_j multiplicity_j * C(end_digit_j) over ALL block orders.

    Swapping two equal-length blocks changes no other completion level.
    Since C is nondecreasing, the heavier one can always come first.
    State only needs a count for each distinct remaining length. Distinct
    lengths sum to at most the number of rank digits, even for many labels.
    """
    bins = defaultdict(list)
    for block, weight in groups:
        bins[len(block)].append((weight, block))
    widths = tuple(sorted(bins))
    choices = [sorted(bins[n], key=lambda pair: (-pair[0], pair[1])) for n in widths]

    @lru_cache(maxsize=None)
    def best(state):
        budget.charge()
        end = sum(n*used for n, used in zip(widths, state))
        if not end:
            return 0, ()
        result = None
        for j, used in enumerate(state):
            if used:
                weight, block = choices[j][used-1]
                sub, sequence = best((*state[:j], used-1, *state[j+1:]))
                value = sub + weight*costs[end], (*sequence, j)
                if result is None or value < result:
                    result = value
        return result

    loss, order = best(tuple(map(len, choices)))
    states = best.cache_info().currsize
    best.cache_clear()
    queues = [iter(items) for items in choices]
    return tuple(row for j in order for row in next(queues[j])[1]), loss, states


def _support_order(reference, incidence, costs, budget):
    """Peel high digits by the number of newly exposed labelled operations.

    A row belongs to a label support iff it does not annihilate the
    displacement space. Its most significant such row determines the
    smallest aligned bin holding every transition of that label. A label
    already exposed on a higher digit incurs no further split-bin cost.
    This minimizes each immediate exposure, not the global ordering cost.
    """
    # Resolve equal exposures by retaining the block optimum's high
    # digits first. In particular interchangeable digits do not cause
    # an extra permutation solely because their vector spelling differs.
    rows = list(reversed(reference))
    active = dict(incidence)
    high, counts = [], []
    while rows:
        budget.charge(len(rows) + sum(map(len, active)))
        exposure = Counter()
        for support, multiplicity in active.items():
            for row in support:
                exposure[row] += multiplicity
        chosen = min(rows, key=exposure.__getitem__)
        high.append(chosen)
        counts.append(exposure[chosen])
        rows.remove(chosen)
        active = {support: weight for support, weight in active.items() if chosen not in support}
    counts.reverse()
    return tuple(reversed(high)), counts, sum(c*w for c, w in zip(costs[1:], counts, strict=True))


def _bound(coordinates, costs, budget):
    n = len(coordinates.M[0])
    total = local = 0
    for m, c in zip(coordinates.M, coordinates.c, strict=True):
        budget.charge(n*n)
        last = max((i+1 for i, row in enumerate(m)
                    if c[i] or any(x != (i == j) for j, x in enumerate(row))), default=0)
        total += costs[last]
        local += costs[last] == 0
    return AffineOwnerCost(total, False, local)


def plan_intervals(source, hardware, world, *, objective="aggregate", maximum_work=None,
                   deadline=None, check=None, _space_cache=None):
    n = len(source.basis)
    if hardware.owner_axes or not 0 < n < 64 or not 1 < source.domain < 1 << 64:
        raise ValueError("AFFINE_LAYOUT_NATIVE_DOMAIN")
    budget = _Budget(maximum_work, deadline, check)
    peel = objective == "support"
    if peel:
        objective = "aggregate"
    costs = split_costs(source.domain, source.prime, n, world, objective=objective)
    _, words, lanes, tiles = hardware.axes(n)
    # The caller scopes this cache to one admission. Never reuse a
    # decomposition across actions or bypass an explicit work limit.
    cache = _space_cache if maximum_work is None and _space_cache is not None else {}
    if cache.get("source") is not source:
        incidence = Counter()
        components = _space_components(source, budget, incidence)
        cache.update(source=source, components=components, incidence=incidence, block_orders={})
    components = cache["components"]
    orders = cache["block_orders"]
    if costs not in orders:
        orders[costs] = optimal_blocks(components, costs, budget)
    q, optimum, states = orders[costs]
    if peel:
        q, counts, bound = _support_order(q, cache["incidence"], costs, budget)
        changed = certify_affine_basis(source, q, _budget=budget)
        actual = _bound(changed, costs, budget)
        if actual.total != bound:
            raise ValueError("AFFINE_INTERVAL_SUPPORT_CERTIFICATE")
        plan = AffineLayoutPlan(changed, q, changed.inverse_transform, (), words, lanes, tiles,
                                _bound(source, costs, budget), actual, 1,
                                "GREEDY_HIGH_DIGIT_SUPPORT", hardware.hardware_key)
        return plan, dict(objective=objective, labels_by_highest_digit=counts,
                          support_bound=bound, split_costs=costs,
                          scope="SPLIT_BIN_BOUND_FOR_LABEL_SUPPORTS")
    changed = certify_affine_basis(source, q, _budget=budget)
    actual = _bound(changed, costs, budget)
    if actual.total > optimum:
        raise ValueError("AFFINE_INTERVAL_BLOCK_CERTIFICATE")
    plan = AffineLayoutPlan(changed, q, changed.inverse_transform, (), words, lanes, tiles,
                            _bound(source, costs, budget), actual, states,
                            "OPTIMAL_WHOLE_DISPLACEMENT_BLOCK_BOUND", hardware.hardware_key)
    return plan, dict(objective=objective, dimension_multiplicity=[(len(g), w) for g, w in components],
                      block_bound=optimum, dp_states=states, split_costs=costs,
                      scope="SPLIT_BIN_BOUND_FOR_WHOLE_DISPLACEMENT_BLOCKS")
