"""Exact one-bit pull candidate for distinct permutation charts.

Capacity and structural feasibility are not performance evidence.  This
module does not yet replace the measured ordinary execution selector.
"""
from dataclasses import dataclass
from math import factorial
from time import monotonic

_MAX_DEGREE = 20  # Largest factorial representable by native uint64 IDs.
_WORD_BITS = 32   # Native per-warp bitmap word width.
_WORD_BYTES = 4

def full_symmetric_from_transpositions(moves,n):
    # Conjugates of actual transposition labels by products of actual
    # generators remain in the generated subgroup. Their connected
    # support components generate the corresponding symmetric groups.
    # This is sufficient, not necessary, for the full physical domain.
    pairs=set()
    for row in moves:
        changed=tuple(i for i,j in enumerate(row) if i!=j)
        if len(changed)==2:pairs.add(changed)
    pending=list(pairs)
    while pending:
        a,b=pending.pop()
        for row in moves:
            pair=tuple(sorted((row[a],row[b])))
            if pair not in pairs:pairs.add(pair);pending.append(pair)
    connected={0}
    while True:
        enlarged=connected|{y for a,b in pairs for x,y in ((a,b),(b,a)) if x in connected}
        if enlarged==connected:break
        connected=enlarged
    return len(connected)==n


@dataclass(frozen=True)
class GradedPermutation:
    coordinates: tuple
    moves: tuple
    domain: int
    full_domain: bool

    @classmethod
    def compile(cls, graph):
        if graph.action["kind"] != "permutation":
            return None
        rows = graph.action["generators"]
        active = []
        for i in range(graph.state_elements):
            if any(row[i] != i for row in rows):
                active.append(i)
                if len(active)>_MAX_DEGREE:
                    return None
        active = tuple(active)
        n = len(active)
        if not 2 <= n <= _MAX_DEGREE or len({graph.start[i] for i in active}) != n:
            return None
        index = {p: i for i, p in enumerate(active)}
        identity = tuple(range(n))
        moves = tuple(dict.fromkeys(tuple(index[row[p]] for p in active) for row in rows))
        moves = tuple(row for row in moves if row != identity)
        support = set(moves)
        for row in moves:
            if sum(x > y for i, x in enumerate(row) for y in row[i+1:]) % 2 != 1:
                return None
            inverse = [0] * n
            for i, j in enumerate(row):
                inverse[j] = i
            if tuple(inverse) not in support:
                return None
        return cls(active, moves, factorial(n), full_symmetric_from_transpositions(moves,n))

    @property
    def words(self):
        return (self.domain // 2 + _WORD_BITS - 1) // _WORD_BITS

    def estimate(self, inventory, peer_access, *, terminal_capacity, context_guard, deadline=None):
        """Exact fixed allocation plus caller's existing context headroom.

        Peer availability must be determined for the actual ordered pairs;
        cudaDeviceEnablePeerAccess is independently checked before allocating.
        The caller may separately propose a subset of devices.
        """
        return estimate_word_arena(self.words,2*_WORD_BYTES,
                                   len(self.coordinates)*len(self.moves),self.domain,1,
                                   inventory,peer_access,terminal_capacity,context_guard,deadline=deadline)

def estimate_word_arena(words,bytes_per_word,immutable_bytes,domain,bits_per_state,
                        inventory,peer_access,terminal_capacity,context_guard,*,deadline=None):
    world = len(inventory)
    if not 1 <= world <= 128 or type(terminal_capacity) is not int or not 0 <= terminal_capacity < 2**32:
        raise ValueError("graded permutation arena shape")
    if type(context_guard) is not int or context_guard < 0:
        raise ValueError("graded permutation context guard")
    if len(peer_access) != world or any(len(row) != world for row in peer_access):
        return None
    fixed = immutable_bytes + 8 + 8 * terminal_capacity
    if any(type(row.get("free_bytes")) is not int or row["free_bytes"]<0
           or type(row.get("additional_reserve_bytes",0)) is not int
           or row.get("additional_reserve_bytes",0)<0 for row in inventory):
        return None
    budgets = tuple(max(0, row["free_bytes"] - row.get("additional_reserve_bytes", 0))
                    for row in inventory)
    capacities = tuple(max(0, min(words, (budget-fixed-context_guard)//(bytes_per_word)))
                       for budget in budgets)
    # All ranks that participate must be directly readable from each
    # other. Refusal is not a proof that no compatible subset exists.
    if sum(capacities) < words:
        return None
    def balanced(caps):
        if sum(caps) < words:
            return None
        low, high = 1, max(caps)
        while low < high:
            middle = (low+high)//2
            if sum(min(cap, middle) for cap in caps) >= words:
                high = middle
            else:
                low = middle+1
        counts = [min(cap, low-1) for cap in caps]
        remaining = words-sum(counts)
        for i, cap in enumerate(caps):
            if remaining and cap > counts[i]:
                counts[i] += 1
                remaining -= 1
        return counts
    counts = balanced(capacities)
    participating = [i for i, count in enumerate(counts) if count]
    if any(peer_access[i][j] is not True for i in participating for j in participating if i != j):
        # A single-rank plan needs no peer information; retain it rather
        # than buy a topology search. Otherwise seek a certified subset.
        if max(capacities) >= words:
            i = max(range(world), key=capacities.__getitem__)
            counts = [words if j == i else 0 for j in range(world)]
        else:
            owners = capacity_clique(capacities,peer_access,words,deadline=deadline)
            if owners is None:return None
            counts=balanced(tuple(cap if i in owners else 0 for i,cap in enumerate(capacities)))
    ends=[]
    for count in counts:
        ends.append((ends[-1] if ends else 0)+count)
    allocation=tuple(bytes_per_word*count+fixed if count else 0 for count in counts)
    return dict(owner_word_ends=tuple(ends), allocation_bytes=allocation,
                guarded_bytes=tuple(size+context_guard if size else 0 for size in allocation),
                rank_domain=domain, bits_per_state=bits_per_state,
                full_domain_scan=True, performance="UNMEASURED")


def capacity_clique(capacities,peer_access,required,*,deadline=None):
    """Find mutually accessible owners with enough aggregate word capacity.

    Only reciprocally verified edges are admitted. Polynomial seeded
    witnesses precede exact branch-and-bound inside the existing time lease.
    The coloring bound is the sum of maximum weights in independent color
    classes. Deadline refusal is not a proof of infeasibility.
    """
    order=tuple(sorted((i for i,c in enumerate(capacities) if c),
                       key=lambda i:(-capacities[i],i)))
    limit=lambda: deadline is not None and monotonic()>=deadline
    if not order or sum(capacities[i] for i in order)<required:return None
    edges={i:sum(1<<j for j in order if j!=i and
                 peer_access[i][j] is True and peer_access[j][i] is True) for i in order}
    universe=sum(1<<i for i in order)
    # Greedy witnesses are cheap and often enough for complete NVLink or
    # PCIe islands. They certify only feasibility, not fastest placement.
    for seed in order:
        if limit():return None
        group={seed};total=capacities[seed];pending=edges[seed]
        for j in order:
            if total>=required:return frozenset(group)
            if pending>>j&1:
                group.add(j);total+=capacities[j];pending&=edges[j]
        if total>=required:return frozenset(group)
    if deadline is None:return None # No unbounded exponential purchase.
    def upper(mask):
        # Partition the candidate-induced graph into independent sets.
        # Each clique takes at most one member from each such set.
        bound=0
        while mask:
            available=mask;largest=0
            for j in order:
                bit=1<<j
                if available&bit:
                    available&=~(edges[j]|bit);mask&=~bit
                    largest=max(largest,capacities[j])
            bound+=largest
        return bound
    def search(mask,remaining,chosen):
        if remaining<=0:return frozenset(chosen)
        if not mask or limit() or upper(mask)<remaining:return None
        # Exclude each considered first vertex from later branches;
        # every possible clique occurs in exactly one of these branches.
        for j in order:
            bit=1<<j
            if not mask&bit:continue
            if limit():return None
            mask&=~bit
            found=search(mask&edges[j],remaining-capacities[j],(*chosen,j))
            if found is not None:return found
            if upper(mask)<remaining:return None
        return None
    return search(universe,required,())
