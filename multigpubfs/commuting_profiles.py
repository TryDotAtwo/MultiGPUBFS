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


def _commuting_components(cert,check):
    """Connected components of the complement of a verified relation.

    Unknown pairs are conflicts here. Different components therefore
    commute pairwise, without assuming anything about internal edges.
    """
    n=len(cert)
    all_labels=(1<<n)-1
    remaining=all_labels
    groups=[]
    while remaining:
        check()
        todo=remaining & -remaining
        remaining ^= todo
        group=[]
        while todo:
            check()
            bit=todo & -todo
            todo ^= bit
            g=bit.bit_length()-1
            group.append(g)
            new=remaining & ~cert[g]
            remaining ^= new
            todo |= new
        groups.append(tuple(sorted(group)))
    return tuple(groups)


def _extract_components(cert, active, check):
    groups=_commuting_components(cert,check)
    owner={g:i for i,group in enumerate(groups) for g in group}
    private=[[] for _ in groups]
    for f,labels in enumerate(active):
        check()
        if labels and all(owner[g]==owner[labels[0]] for g in labels):
            private[owner[labels[0]]].append(f)
    if len(groups)<2:
        return ()
    noncentral=sum(len(g)>1 and bool(p) for g,p in zip(groups,private))
    central_private=any(len(g)==1 and p for g,p in zip(groups,private))
    # With one noncentral component, existing central/core extraction
    # visits it once without building another representative circuit.
    # If central extraction cannot help, a noncentral exclusive factor
    # can still be separated from another (possibly shared-only) core.
    partition=noncentral>=2 or (not central_private and noncentral>0)
    selected=tuple((g,tuple(p)) for g,p in zip(groups,private)
                   if len(g)==1 or (partition and p))
    return selected if any(p for _,p in selected) else ()


def _word_choices(moves, exclusive, storage):
    """Shortest root representative for every local component vertex.

    The predecessor table is also a circuit for replaying all chosen
    words on an arbitrary incoming shared-interface state.
    """
    check=storage.check
    root=(0,)*len(moves[0])
    seen={root:0}
    states=[root]
    costs=[0]
    parents=[None]
    classes=defaultdict(list)
    progress=ProofProgress(check)
    previous_size=getsizeof(seen)
    work=0
    for i,state in enumerate(states):
        check()
        private=tuple(state[f] for f in exclusive)
        if private not in classes:
            storage.retain(getsizeof(private)+getsizeof([])+2*storage.pointer)
        storage.retain(storage.pointer)
        classes[private].append(i)
        for g,move in enumerate(moves):
            check()
            child=tuple(m[x] for m,x in zip(move,state))
            if child not in seen:
                d=costs[i]+1
                parent=(i,g)
                storage.retain(getsizeof(child)+getsizeof(d)+getsizeof(parent)+5*storage.pointer)
                seen[child]=len(states)
                states.append(child)
                costs.append(d)
                parents.append(parent)
                if getsizeof(seen)!=previous_size:
                    storage.refresh()
                    previous_size=getsizeof(seen)
        work+=len(moves)
        progress.advance(len(moves),(len(states)-i-1)*len(moves))
    return tuple((v,tuple(ids)) for v,ids in classes.items()),costs,parents,work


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
    if not shared_candidates:
        return None
    if independence is None:
        independence=alias_independence(moves,storage)
    if len(independence)!=n:
        return None
    selected=_extract_components(independence,active,check)
    if not selected:
        # Any family of factors with pairwise disjoint active-label
        # sets witnesses a Cartesian lower bound, even when all actual
        # labels fail to commute on other factors. For each requested
        # factor value use a word in its active labels; the other
        # chosen factors stay invariant. Greedy packing is a bound,
        # not an assertion of maximum packing or a probability.
        sizes={}
        def reachable_size(f):
            if f in sizes:
                return sizes[f]
            if exact_local_orbits:
                size=len(rows[f])
            else:
                seen={0}
                todo=[0]
                for x in todo:
                    check()
                    for g in active[f]:
                        y=moves[g][f][x]
                        if y not in seen:
                            storage.retain(getsizeof(y)+3*storage.pointer)
                            seen.add(y)
                            todo.append(y)
                size=len(seen)
            sizes[f]=size
            return size
        def packing(order):
            occupied=set()
            size=1
            for f in order:
                check()
                labels=active[f]
                if labels and not occupied.intersection(labels):
                    size*=reachable_size(f)
                    occupied.update(labels)
            return size
        factors=tuple(f for f,a in enumerate(active) if a)
        # Two unweighted priority orders: larger closed domains first,
        # and fewer conflicting labels first. The latter retains the
        # earlier exclusive-label product floor; neither is a maximum
        # packing claim. Take the better *certified* lower bound.
        private_floor=max(
            packing(sorted(factors,key=lambda f:(-len(rows[f]),len(active[f])))),
            packing(sorted(factors,key=lambda f:(len(active[f]),-len(rows[f])))))
        unresolved=sum(n-1-mask.bit_count() for mask in independence)//2
        # Four local integer map reads per composition comparison.
        # This is a conservative *work allowance*, not a wall-time
        # prediction or a claim the subsequent DP will be cheap.
        proof_reads=4*unresolved*sum(map(len,rows))
        direct_reads=(private_floor-1)*len(rows)
        if proof_reads > direct_reads:
            return None
        independence=certified_independence(moves,storage,initial=independence)
        selected=_extract_components(independence,active,check)
        if not selected:
            return None
    # Every extracted group commutes with every other group and core
    # label. Unselected labels still form the complete exact core.
    extracted_labels={g for group,_ in selected for g in group}
    core=tuple(move for g,move in enumerate(moves) if g not in extracted_labels)
    extracted={f for _,only in selected for f in only}
    shared=tuple(f for f,a in enumerate(active) if a and f not in extracted)
    initial,core_work=_core_profile(core,shared,storage)
    core_states=len(initial)
    counts={initial:Counter({0:1})}
    parents=[]
    max_profiles=1
    transition_count=0
    component_states=component_work=singleton_count=0
    for group,only in selected:
        check()
        group_set=set(group)
        support_ids=tuple(f for f,a in enumerate(active) if group_set.intersection(a))
        local={f:i for i,f in enumerate(support_ids)}
        projected=tuple(tuple(moves[g][f] for f in support_ids) for g in group)
        shared_moves=tuple(tuple(moves[g][f] for f in shared) for g in group)
        if len(group)==1:
            singleton_count+=1
            classes,period=_choices(projected[0],tuple(local[f] for f in only),
                                    (0,)*len(support_ids),storage)
            costs=range(period)
            predecessors=None
        else:
            classes,costs,predecessors,work=_word_choices(
                projected,tuple(local[f] for f in only),storage)
            period=len(costs)
            component_states+=period
            component_work+=work
        # Cache the exact shared image of each shortest root word for
        # the actual incoming shared tuple. Parent paths share prefixes.
        powers={}
        def exponent_chain(s):
            if s in powers:
                return powers[s]
            chain=[s]
            for i in range(1,period):
                check()
                if predecessors is None:
                    prior,move=chain[-1],shared_moves[0]
                else:
                    parent,g=predecessors[i]
                    prior,move=chain[parent],shared_moves[g]
                child=tuple(m[v] for m,v in zip(move,prior))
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
                        cost=d+costs[a]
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
    plan=_CommutingProfiles(rows,shared,tuple(only for _,only in selected),parents,counts,
                            tuple(histogram[d] for d in range(max(histogram)+1)))
    plan.profile_count=max_profiles
    plan.exponent_transitions=transition_count
    plan.label_applications=core_work
    plan.core_states=core_states
    plan.central_labels=singleton_count
    plan.component_count=sum(len(group)>1 for group,_ in selected)
    plan.component_states=component_states
    plan.component_applications=component_work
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
