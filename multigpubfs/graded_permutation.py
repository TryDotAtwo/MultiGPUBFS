"""Exact one-bit pull candidate for distinct permutation charts.

Capacity and structural feasibility are not performance evidence.  This
module does not yet replace the measured ordinary execution selector.
"""
from dataclasses import dataclass
from math import factorial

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

    def estimate(self, inventory, peer_access, *, terminal_capacity, context_guard):
        """Exact fixed allocation plus caller's existing context headroom.

        Peer availability must be determined for the actual ordered pairs;
        cudaDeviceEnablePeerAccess is independently checked before allocating.
        The caller may separately propose a subset of devices.
        """
        return estimate_word_arena(self.words,2*_WORD_BYTES,
                                   len(self.coordinates)*len(self.moves),self.domain,1,
                                   inventory,peer_access,terminal_capacity,context_guard)

def estimate_word_arena(words,bytes_per_word,immutable_bytes,domain,bits_per_state,
                        inventory,peer_access,terminal_capacity,context_guard):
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
        # A single-rank plan needs no peer information. A partial-clique
        # search is a separate optional planning problem, not excluded.
        if max(capacities) < words:
            return None
        i = max(range(world), key=capacities.__getitem__)
        counts = [words if j == i else 0 for j in range(world)]
    ends=[]
    for count in counts:
        ends.append((ends[-1] if ends else 0)+count)
    allocation=tuple(bytes_per_word*count+fixed if count else 0 for count in counts)
    return dict(owner_word_ends=tuple(ends), allocation_bytes=allocation,
                guarded_bytes=tuple(size+context_guard if size else 0 for size in allocation),
                rank_domain=domain, bits_per_state=bits_per_state,
                full_domain_scan=True, performance="UNMEASURED")
