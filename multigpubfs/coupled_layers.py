"""Exact coupled permutation factors with shared labels and private words."""

from collections import Counter, defaultdict, deque
from math import inf, prod
from sys import getsizeof

from .permutation_coordinates import multiset_domain, position_components
from .structural_storage import ProofStorage, ProofStorageExceeded, ProofProgress


def _image(row, move):
    return tuple(row[i] for i in move)


def _close(cost, edges, check):
    # Different initial distances need repeated relaxations. Every
    # improvement decreases a nonnegative integer or replaces infinity.
    todo = deque(i for i, d in enumerate(cost) if d != inf)
    while todo:
        check()
        i = todo.popleft()
        for j in edges[i]:
            if cost[j] > cost[i] + 1:
                cost[j] = cost[i] + 1
                todo.append(j)
    return tuple(cost)


def _advance(profile, move, edges, check):
    cost = [inf] * len(move)
    for source, dest in enumerate(move):
        cost[dest] = min(cost[dest], profile[source])
    return _close(cost, edges, check)


def _factor(seed, private, common, storage):
    moves = set(private + common)
    # Swaps along a connected set generate every permutation there.
    # Their product is a lower bound, even with other generators present.
    swaps = [p for p in moves if sum(i != j for i, j in enumerate(p)) == 2]
    entry = storage.tuple_bytes(len(seed)) + (len(private) + len(common)) * storage.pointer
    floor = 1
    if swaps:
        for block in position_components(len(seed), swaps, check=storage.check):
            floor *= multiset_domain(Counter(seed[i] for i in block).values(), check=storage.check)
            storage.fits(floor * entry)

    rows = [seed]
    index = {seed: 0}
    storage.retain(entry)
    progress=ProofProgress(storage.check)
    for i,row in enumerate(rows):
        storage.check()
        for move in moves:
            storage.check()
            other = _image(row, move)
            if other not in index:
                storage.retain(entry)
                size = getsizeof(index)
                index[other] = len(rows)
                rows.append(other)
                if getsizeof(index) != size:
                    storage.refresh()
                    storage.fits(len(rows) * (len(private) + len(common)) * storage.pointer)
        progress.advance(len(moves),(len(rows)-i-1)*len(moves))
    storage.refresh()
    storage.fits(len(rows) * (len(private) + len(common)) * storage.pointer)
    edges, actions = [], []
    for row in rows:
        storage.check()
        edges.append(tuple(index[_image(row, move)] for move in private))
    for move in common:
        storage.check()
        actions.append(tuple(index[_image(row, move)] for row in rows))
    return rows, edges, actions


def _dominates(root, child, depth, check):
    # The maximum difference over the Cartesian support separates by
    # factor. If the root wins everywhere, the same suffix remains legal
    # and no continuation of this shared word can improve an answer.
    excess = 0
    for initial, costs in zip(root, child):
        check()
        excess += max(a-b for a, b in zip(initial, costs) if b != inf)
        if excess == inf:
            return False
    return excess <= depth


def _normalized(values):
    offset = min(values)
    if offset == inf:
        return None, None
    return tuple(v - offset for v in values), offset


def compile_coupled_layers(graph, check):
    """Prove complete counts and a terminal iterator or decline the proposal."""
    if graph.action_kind != "permutation":
        return None
    try:
        return _compile(graph, ProofStorage(check))
    except (ProofStorageExceeded, MemoryError):
        return None


def _compile(graph, storage):
    moves, start = graph._data["action"]["generators"], graph.start
    check = storage.check
    blocks = [b for b in position_components(len(start), moves, check=check)
              if any(start[i] != start[b[0]] for i in b)]
    if len(blocks) < 2:
        return None
    local = [set() for _ in blocks]
    indices = [{i: j for j, i in enumerate(block)} for block in blocks]
    identities = [tuple(range(len(b))) for b in blocks]
    shared = set()
    for move in moves:
        check()
        parts = tuple(tuple(index[move[i]] for i in block) for index, block in zip(indices, blocks))
        active = [j for j, p in enumerate(parts) if p != identities[j]]
        if len(active) == 1:
            local[active[0]].add(parts[active[0]])
        elif active:
            shared.add(parts)
    if not shared:
        return None
    shared = sorted(shared)
    if not any(local):
        # A central label with an exclusive factor need not itself be
        # private: it may also move the arbitrary synchronized core.
        return _central_permutation(start,blocks,shared,storage)
    states, edges, actions, root = [], [], [], []
    for j, block in enumerate(blocks):
        rows, edge, action = _factor(tuple(start[i] for i in block), sorted(local[j]),
                                     [p[j] for p in shared], storage)
        states.append(rows)
        edges.append(edge)
        actions.append(action)
        root.append(_close([0] + [inf] * (len(rows) - 1), edge, check))

    return _profile_product(start, blocks, states, edges, actions, tuple(root), storage,
                            len(shared), invertible=True)


def _central_permutation(start, blocks, moves, storage):
    from .commuting_profiles import compile_commuting_profiles

    check=storage.check
    roots=tuple(tuple(start[i] for i in b) for b in blocks)
    # Full support no longer excludes an exact product of commuting
    # orbit alphabets. Compile the actual closed local catalogues once.
    states=[]
    by_factor=[]
    for f,root in enumerate(roots):
        check()
        programs=tuple(m[f] for m in moves)
        unique=tuple(dict.fromkeys(programs))
        index={m:i for i,m in enumerate(unique)}
        rows,_,actions=_factor(root,[],list(unique),storage)
        states.append(rows)
        by_factor.append(tuple(actions[index[p]] for p in programs))
    joined=tuple(dict.fromkeys(zip(*by_factor)))
    plan=compile_commuting_profiles(states,joined,check,exact_local_orbits=True)
    if plan is None:
        return None
    return _ProjectedCentralPermutation(start,blocks,plan)


class _ProjectedCentralPermutation:
    """Restore original positions (including invariant monochrome blocks)."""
    def __init__(self,start,blocks,plan):
        self.start=tuple(start)
        self.positions=tuple(i for block in blocks for i in block)
        self.plan=plan
        self.domain=plan.domain
        self.profile_count=plan.profile_count
        self.profile_distance_upper_bound=plan.profile_distance_upper_bound
        self.core_states=plan.core_states
        self.central_labels=plan.central_labels
        self.exponent_transitions=plan.exponent_transitions
        self.label_applications=plan.label_applications
        self.component_count=plan.component_count
        self.component_states=plan.component_states
        self.component_applications=plan.component_applications
        self.separator_peak_factors=getattr(plan,"separator_peak_factors",0)
        self.separator_peak_domain=getattr(plan,"separator_peak_domain",0)
        self.separator_profile_entries=getattr(plan,"separator_profile_entries",0)
        self.cross_orbit=getattr(plan,"cross_orbit",None)

    def layer_sizes(self):
        return self.plan.layer_sizes()

    def iter_layer_states(self,depth):
        for row in self.plan.iter_layer_states(depth):
            state=list(self.start)
            for position,value in zip(self.positions,row):
                state[position]=value
            yield tuple(state)


class _ProfileDominance:
    """A prior feasible word wins pointwise, and wins after any common suffix.

    A query examines the parent and at most the remaining shared-label
    fanout of recent same-support words. Each comparison reads one local
    cost vector bank, so the comparison count is bounded by the bank reads
    of one ordinary expansion. This is a work ceiling, not a claim that
    every probe saves time. Losing the optional support index never changes
    the exact answer.
    """
    def __init__(self, shared_count, storage):
        self.storage = storage
        self.width = max(0, shared_count-1)
        self.index = {} if self.width else None
        self.checked = self.pruned = 0

    def signature(self, profile):
        if self.index is None:
            return None
        self.storage.fits(self.storage.tuple_bytes(len(profile)) + sum(
            getsizeof(b"") + len(row) for row in profile))
        return tuple(bytes(v != inf for v in row) for row in profile)

    def dominates(self, current, child, depth, profiles):
        check = self.storage.check
        self.checked += 1
        if _dominates(current, child, 1, check):
            self.pruned += 1
            return True
        try:
            key = self.signature(child)
            if key is None:
                return False
            bucket = self.index.get(key, ())
            for previous in reversed(bucket):
                if previous == current:
                    continue
                self.checked += 1
                if _dominates(previous, child, depth-profiles[previous], check):
                    self.pruned += 1
                    return True
            if key not in self.index:
                bucket = deque(maxlen=self.width)
                self.storage.retain(getsizeof(key)+sum(map(getsizeof,key))+
                                    getsizeof(bucket)+self.storage.pointer)
                self.index[key] = bucket
            before = getsizeof(bucket)
            bucket.append(child)
            self.storage.retain(max(0,getsizeof(bucket)-before))
        except ProofStorageExceeded:
            # Only an optional search index is dropped. Do not discard the
            # feasible profile, and never catch a deadline exception here.
            self.index = None
            self.storage.refresh()
        return False


def _profile_product(start, blocks, states, edges, actions, root, storage, shared_count, *,
                     invertible=False):
    """Exact distances for deterministic finite factors with private/shared labels.

    For a fixed ordered shared word, private minima add. A local factor
    can have merging transitions: pull back via min over ALL preimages.
    Any reachable global tuple has a simple shortest path of at most
    product(local orbit sizes)-1 edges, whether or not actions are invertible.
    Thus no longer shared word or private cost can be necessary.
    """
    check = storage.check
    max_distance = prod(map(len, states)) - 1

    def covering_bound(profile, depth):
        # One shared word whose local private closures cover every factor
        # certifies a path to every Cartesian tuple. Its largest additive
        # cost is a much tighter bound than the ambient product size.
        maxima = tuple(map(max, profile))
        return depth + sum(maxima) if all(v != inf for v in maxima) else max_distance

    max_distance = min(max_distance, covering_bound(root, 0))
    profiles = {root: 0}
    queue = deque([root])
    dominance = _ProfileDominance(shared_count,storage)
    storage.refresh()
    size = getsizeof(root) + sum(map(getsizeof, root))
    progress = ProofProgress(check)
    while queue:
        current = queue.popleft()
        depth = profiles[current] + 1
        if depth > max_distance:
            continue
        for g in range(shared_count):
            check()
            child = tuple(_advance(row, actions[j][g], edges[j], check)
                          for j, row in enumerate(current))
            if not invertible:
                # A globally shortest witness has every private subtotal
                # <= D-depth. Costs above this cannot participate in such
                # a witness, even after any continuation.
                remaining = max_distance - depth
                child = tuple(tuple(v if v <= remaining else inf for v in row)
                              for row in child)
                if any(min(row) == inf for row in child):
                    continue
            max_distance = min(max_distance, covering_bound(child, depth))
            if (child not in profiles and not _dominates(root, child, depth, check)
                    and not dominance.dominates(current, child, depth, profiles)):
                storage.retain(size + sum(getsizeof(v) for row in child for v in row if v != inf))
                previous_size = getsizeof(profiles)
                profiles[child] = depth
                queue.append(child)
                if getsizeof(profiles) != previous_size:
                    storage.refresh()
        progress.advance(shared_count, len(queue)*shared_count)

    # Translation of every profile cost by the same amount commutes with
    # future additions and minima. Keep one normalized vector and a
    # histogram of its offsets. Backlinks retain the actual state choices.
    initial, base = _normalized(tuple(profiles.values()))
    counts = {initial: Counter({base: 1})}
    parents = []
    del edges, actions, queue
    dominance.index = None
    storage.refresh()
    for j, rows in enumerate(states):
        check()
        storage.refresh()
        storage.fits(storage.tuple_bytes(len(profiles)))
        columns = defaultdict(list)
        for i, row in enumerate(rows):
            check()
            column, offset = _normalized(tuple(p[j][i] for p in profiles))
            if column is not None:
                key = column, offset
                if key not in columns:
                    storage.retain(getsizeof(column) + getsizeof(key) + getsizeof([]))
                storage.retain(storage.pointer)
                columns[key].append(row)
        links = defaultdict(list)
        following = defaultdict(Counter)
        for before, histogram in counts.items():
            for (column, offset), choices in columns.items():
                check()
                after, change = _normalized(tuple(a + b for a, b in zip(before, column)))
                if after is None:
                    continue
                delta = offset + change
                if after not in following:
                    storage.retain(getsizeof(after))
                result = following[after]
                for depth, multiplicity in histogram.items():
                    check()
                    updated = depth + delta
                    size = getsizeof(result)
                    result[updated] += multiplicity * len(choices)
                    storage.retain(getsizeof(result) - size)
                link = (before, choices, delta, histogram)
                storage.retain(getsizeof(link))
                links[after].append(link)
        parents.append(links)
        counts = following
    histogram = Counter()
    for depths in counts.values():
        check()
        histogram.update(depths)
    storage.fits(storage.tuple_bytes(max(histogram) + 1))
    plan = _CoupledLayers(start, blocks, parents, tuple(histogram[d] for d in range(max(histogram) + 1)))
    plan.profile_count = len(profiles)
    plan.profile_dominance_checked = dominance.checked
    plan.profile_dominance_pruned = dominance.pruned
    plan.profile_distance_upper_bound = max_distance
    plan.factor_state_counts = tuple(map(len, states))
    return plan


class _CoupledLayers:
    def __init__(self, start, blocks, parents, sizes):
        self.start, self.blocks, self.parents, self.sizes = start, blocks, parents, sizes
        self.domain = sum(sizes)

    def layer_sizes(self):
        return self.sizes

    def iter_layer_states(self, depth):
        state = list(self.start)

        def choices(j, costs, remaining):
            for previous, rows, delta, offsets in self.parents[j][costs]:
                if remaining - delta in offsets:
                    for row in rows:
                        yield previous, row, remaining - delta

        for costs in self.parents[-1]:
            stack = [choices(len(self.blocks) - 1, costs, depth)]
            while stack:
                j = len(self.blocks) - len(stack)
                item = next(stack[-1], None)
                if item is None:
                    stack.pop()
                    continue
                previous, row, remaining = item
                for pos, value in zip(self.blocks[j], row):
                    state[pos] = value
                if j:
                    stack.append(choices(j - 1, previous, remaining))
                else:
                    yield tuple(state)
