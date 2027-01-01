"""Exact exponent profiles for central deterministic factor actions.

No inverses, group structure or cyclic period assumptions are needed.
Each generator has a finite root tail and cycle. A root-power equality
persists after every other generator by commutativity.
"""
from collections import Counter, defaultdict
from math import prod
from sys import getsizeof
from .commuting_layers import alias_independence, certified_independence
from .structural_storage import ProofProgress, ProofStorage


def _profile(cost):
    base=min(cost.values())
    return tuple(sorted((state,d-base) for state,d in cost.items())),base


def _choices(move, exclusive, root, storage):
    """Canonical exponent classes indexed by observable exclusive outputs."""
    check=storage.check
    x=root
    seen=set()
    classes=defaultdict(list)
    a=0
    previous_size=getsizeof(seen)
    while x not in seen:
        check()
        storage.retain(getsizeof(x)+2*storage.pointer)
        seen.add(x)
        if getsizeof(seen)!=previous_size:
            storage.refresh()
            previous_size=getsizeof(seen)
        key=tuple(x[i] for i in exclusive)
        if key not in classes:
            storage.retain(getsizeof(key)+getsizeof([])+2*storage.pointer)
        storage.retain(getsizeof(a)+storage.pointer)
        classes[key].append(a)
        x=tuple(m[v] for m,v in zip(move,x))
        a+=1
    return tuple((state,tuple(exponents)) for state,exponents in classes.items()),a


def _core_profile(moves, shared, storage):
    """Exact projected BFS of labels not proved central.

    All selected central-exclusive factors are invariant under these
    moves, so the projected root orbit is the complete core orbit.
    """
    check=storage.check
    root=(0,)*len(shared)
    distance={root:0}
    frontier=[root]
    transforms=tuple(dict.fromkeys(tuple(move[f] for f in shared) for move in moves))
    work=0
    progress=ProofProgress(check)
    previous_size=getsizeof(distance)
    while frontier:
        following=[]
        for i,state in enumerate(frontier):
            check()
            d=distance[state]+1
            for move in transforms:
                check()
                child=tuple(m[v] for m,v in zip(move,state))
                if child not in distance:
                    storage.retain(getsizeof(child)+getsizeof(d)+3*storage.pointer)
                    distance[child]=d
                    following.append(child)
                    if getsizeof(distance)!=previous_size:
                        storage.refresh()
                        previous_size=getsizeof(distance)
            work+=len(transforms)
            progress.advance(len(transforms),(len(frontier)-i-1+len(following))*len(transforms))
        frontier=following
    storage.fits(2*storage.tuple_bytes(len(distance))+len(distance)*storage.tuple_bytes(2))
    return tuple(sorted(distance.items())),work


def compile_commuting_profiles(rows,moves,check,independence=None, *, exact_local_orbits=False):
    """One exact sparse min-plus interface per distinct private assignment.

    A certified central subset can be separated from an arbitrary core.

    Call only with closed factor maps and a fixed label ordering. An optional
    exact independence certificate can cover non-alias local commutations.
    exact_local_orbits certifies each rows[f] is precisely the projected
    reachable orbit from index zero, not just an invariant superset.
    """
    storage=ProofStorage(check)
    check=storage.check
    moves=tuple(dict.fromkeys(moves))
    n=len(moves)
    if n<2:
        return None
    identities=tuple(tuple(range(len(r))) for r in rows)
    active=[tuple(g for g,m in enumerate(moves) if m[f]!=identity)
            for f,identity in enumerate(identities)]
    shared_candidates=tuple(f for f,a in enumerate(active) if len(a)>1)
    exclusive=tuple(tuple(f for f,a in enumerate(active) if a==(g,))
                    for g in range(n))
    if not shared_candidates or not any(exclusive):
        return None
    if independence is None:
        independence=alias_independence(moves,storage)
    all_labels=(1<<n)-1
    if len(independence)!=n:
        return None
    def central_labels(cert):
        return tuple(g for g,mask in enumerate(cert) if mask==(all_labels^(1<<g)))
    central=central_labels(independence)
    if not any(exclusive[g] for g in central):
        # Even without commutativity, exclusive factors witness at least
        # this many physical tuples: each label independently attains all
        # values of its largest exclusive projection. To generate them
        # a full explicit closure must apply at least Q-1 transitions.
        def orbit_size(g,f):
            if exact_local_orbits:
                return len(rows[f])
            # Standalone callers may supply a closed superset. Count only
            # actual root powers to certify the private lower bound.
            seen=set()
            x=0
            while x not in seen:
                check()
                storage.retain(2*storage.pointer+getsizeof(x))
                seen.add(x)
                x=moves[g][f][x]
            return len(seen)
        private_floor=prod(max((orbit_size(g,f) for f in only),default=1)
                           for g,only in enumerate(exclusive))
        unresolved=sum(n-1-mask.bit_count() for mask in independence)//2
        # Four local integer map reads per composition comparison.
        # This is a conservative *work allowance*, not a wall-time
        # prediction or a claim the subsequent DP will be cheap.
        proof_reads=4*unresolved*sum(map(len,rows))
        direct_reads=(private_floor-1)*len(rows)
        if proof_reads > direct_reads:
            return None
        independence=certified_independence(moves,storage,initial=independence)
        central=central_labels(independence)
        if not any(exclusive[g] for g in central):
            return None
    # Unresolved/noncentral labels are never discarded. They form a
    # general exact projected core, independent of the chosen private
    # outputs. Proven central labels commute with *all* original moves.
    central_set=set(central)
    core=tuple(move for g,move in enumerate(moves) if g not in central_set)
    extracted={f for g in central for f in exclusive[g]}
    shared=tuple(f for f,a in enumerate(active) if a and f not in extracted)
    support=tuple(tuple(f for f,a in enumerate(active) if g in a) for g in range(n))
    initial,core_work=_core_profile(core,shared,storage)
    core_states=len(initial)
    counts={initial:Counter({0:1})}
    parents=[]
    max_profiles=1
    transition_count=0
    for g in central:
        check()
        move=moves[g]
        # Inactive factors are identity throughout their domain; root
        # power equality needs only the actual support, not all rows.
        support_ids=support[g]
        local={f:i for i,f in enumerate(support_ids)}
        classes,period=_choices(tuple(move[f] for f in support_ids),
                                tuple(local[f] for f in exclusive[g]),
                                (0,)*len(support_ids),storage)
        # Cache only shared states that actually occur in the preceding
        # sparse profiles. Compute the entire admitted exponent chain
        # once per such state, not per private assignment.
        powers={}
        def exponent_chain(s):
            if s in powers:
                return powers[s]
            chain=[s]
            for _ in range(1,period):
                check()
                child=tuple(move[f][v] for f,v in zip(shared,chain[-1]))
                storage.retain(getsizeof(child)+storage.pointer)
                chain.append(child)
            storage.retain(getsizeof(chain)+getsizeof(s)+storage.pointer)
            powers[s]=chain
            return chain
        after_counts=defaultdict(Counter)
        links=defaultdict(list)
        progress=ProofProgress(check)
        # Fixed costs for each distinct before-profile and private choice.
        # The next sparse profile may merge costs from many exponents.
        pending=sum(len(before)*period for before in counts)
        for before,histogram in counts.items():
            for private,exponents in classes:
                check()
                value={}
                for s,d in before:
                    chain=exponent_chain(s)
                    for a in exponents:
                        check()
                        target=chain[a]
                        cost=d+a
                        if target not in value:
                            storage.retain(getsizeof(target)+getsizeof(cost)+2*storage.pointer)
                            value[target]=cost
                        elif cost<value[target]:
                            value[target]=cost
                        transition_count+=1
                after,delta=_profile(value)
                if after not in after_counts:
                    storage.retain(getsizeof(after)+sum(getsizeof(x)+getsizeof(x[1]) for x in after))
                target=after_counts[after]
                for offset,weight in histogram.items():
                    check()
                    d=offset+delta
                    size=getsizeof(target)
                    target[d]+=weight
                    storage.retain(getsizeof(target)-size+getsizeof(target[d]))
                link=(before,private,delta,histogram)
                storage.retain(getsizeof(link)+storage.pointer)
                links[after].append(link)
            completed=len(before)*period
            pending-=completed
            progress.advance(completed,pending)
        parents.append(dict(links))
        counts=dict(after_counts)
        max_profiles=max(max_profiles,len(counts))
        del powers
        storage.refresh()
    histogram=Counter()
    for profile,offsets in counts.items():
        for off,weight in offsets.items():
            for _,d in profile:
                check()
                histogram[off+d]+=weight
    storage.fits(storage.tuple_bytes(max(histogram)+1))
    plan=_CommutingProfiles(rows,shared,tuple(exclusive[g] for g in central),parents,counts,
                            tuple(histogram[d] for d in range(max(histogram)+1)))
    plan.profile_count=max_profiles
    plan.exponent_transitions=transition_count
    plan.label_applications=core_work
    plan.core_states=core_states
    plan.central_labels=len(central)
    return plan


class _CommutingProfiles:
    enumerated_states=0
    label_applications=0

    def __init__(self,rows,shared,exclusive,parents,counts,sizes):
        self.rows=rows
        self.shared=shared
        self.exclusive=exclusive
        self.parents=parents
        self.counts=counts
        self.sizes=sizes
        self.domain=sum(sizes)
        self.profile_distance_upper_bound=len(sizes)-1

    def layer_sizes(self):
        return self.sizes

    def iter_layer_states(self,depth):
        if not 0<=depth<len(self.sizes):
            return
        state=[0]*len(self.rows)
        def choices(g,p,offset):
            for before,private,delta,histogram in self.parents[g][p]:
                prior=offset-delta
                if prior in histogram:
                    yield before,private,prior
        for profile,histogram in self.counts.items():
            for shared,d in profile:
                offset=depth-d
                if offset not in histogram:
                    continue
                for f,v in zip(self.shared,shared):
                    state[f]=v
                stack=[choices(len(self.parents)-1,profile,offset)]
                while stack:
                    g=len(self.parents)-len(stack)
                    item=next(stack[-1],None)
                    if item is None:
                        stack.pop()
                        continue
                    before,private,prior=item
                    for f,v in zip(self.exclusive[g],private):
                        state[f]=v
                    if not g:
                        yield tuple(v for rows,x in zip(self.rows,state) for v in rows[x])
                    else:
                        stack.append(choices(g-1,before,prior))
