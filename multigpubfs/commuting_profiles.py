"""Exact exponent profiles for central deterministic factor actions.

No inverses, group structure or cyclic period assumptions are needed.
Each generator has a finite root tail and cycle. A root-power equality
persists after every other generator by commutativity.
"""
from collections import Counter, defaultdict
from math import prod
from sys import getsizeof
from .commuting_layers import alias_independence, ClassCommutation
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


def _separator_order(groups,active,rows,check,*,last=None):
    """Greedy variable-finish order priced by actual live-domain capacity.

    This is a structural upper bound on physical interface tuples,
    not a calibrated prediction of profile count or running time.
    """
    supports=[]
    for group in groups:
        check()
        labels=set(group)
        supports.append({f for f,a in enumerate(active) if labels.intersection(a)})
    remaining=[sum(f in support for support in supports) for f in range(len(rows))]
    todo=set(range(len(groups)))
    live=set()
    schedule=[]
    while todo:
        best=None
        for i in todo:
            check()
            if i==last and len(todo)>1:
                continue
            support=supports[i]
            after={f for f in live|support if remaining[f]>(f in support)}
            price=(prod(len(rows[f]) for f in after),
                   prod(len(rows[f]) for f in support),i)
            if best is None or price<best[0]:
                best=price,i,after
        _,i,after=best
        support=supports[i]
        finished=tuple(sorted(f for f in support if remaining[f]==1))
        schedule.append((groups[i],tuple(sorted(support)),tuple(sorted(live)),
                         tuple(sorted(after)),finished))
        for f in support:
            remaining[f]-=1
        live=after
        todo.remove(i)
    schedule=tuple(schedule)
    if last is None and not any(stage[4] for stage in schedule[:-1]):
        all_active={f for f,a in enumerate(active) if a}
        candidates=[i for i,support in enumerate(supports) if support!=all_active]
        if candidates:
            reserve=min(candidates,key=lambda i:(prod(len(rows[f]) for f in supports[i]),i))
            return _separator_order(groups,active,rows,check,last=reserve)
    return schedule


def _separator_profiles(rows,moves,active,cert,storage,*,schedule=None):
    """Exact moving-interface profiles; no exclusive-factor hypothesis.

    A factor is published into the completed assignment only after its
    last touching commutation component. No later word can change it.
    """
    check=storage.check
    groups=_commuting_components(cert,check)
    if len(groups)<2:
        return None
    if schedule is None:
        schedule=_separator_order(groups,active,rows,check)
    if not any(stage[4] for stage in schedule[:-1]):
        # No early observable output: this proof would retain the entire
        # physical interface until its last move group.
        return None
    counts={(((),0),):Counter({0:1})}
    parents=[]
    max_profiles=1
    transitions=component_states=component_work=singletons=0
    max_entries=1
    for group,support,before_live,after_live,finished in schedule:
        check()
        before_index={f:i for i,f in enumerate(before_live)}
        support_index={f:i for i,f in enumerate(support)}
        projected=tuple(tuple(moves[g][f] for f in support) for g in group)
        if len(group)==1:
            singletons+=1
            _,period=_choices(projected[0],(),(0,)*len(support),storage)
            costs=range(period)
            predecessors=None
        else:
            _,costs,predecessors,work=_word_choices(projected,(),storage)
            period=len(costs)
            component_states+=period
            component_work+=work
        # One evaluation for each *input on this support*, even when
        # unrelated still-live factors differ.
        replay={}
        def chain(s):
            state=tuple(s[before_index[f]] if f in before_index else 0 for f in support)
            if state in replay:
                return replay[state]
            result=[state]
            for i in range(1,period):
                check()
                if predecessors is None:
                    prior,move=result[-1],projected[0]
                else:
                    parent,g=predecessors[i]
                    prior,move=result[parent],projected[g]
                child=tuple(m[v] for m,v in zip(move,prior))
                storage.retain(getsizeof(child)+storage.pointer)
                result.append(child)
            storage.retain(getsizeof(result)+getsizeof(state)+storage.pointer)
            replay[state]=result
            return result
        next_counts=defaultdict(Counter)
        links=defaultdict(list)
        progress=ProofProgress(check)
        pending=sum(len(before)*period for before in counts)
        for before,histogram in counts.items():
            # Different representatives can yield the same observable
            # output; minimize jointly across all of them and all live
            # inputs before counting an assignment once.
            by_finished=defaultdict(dict)
            for s,d in before:
                for a,child in enumerate(chain(s)):
                    check()
                    final=tuple(child[support_index[f]] for f in finished)
                    live=tuple(child[support_index[f]] if f in support_index
                               else s[before_index[f]] for f in after_live)
                    cost=d+costs[a]
                    if final not in by_finished:
                        storage.retain(getsizeof(final)+getsizeof({})+storage.pointer)
                    value=by_finished[final]
                    if live not in value:
                        storage.retain(getsizeof(live)+getsizeof(cost)+2*storage.pointer)
                        value[live]=cost
                    elif cost<value[live]:
                        value[live]=cost
                    transitions+=1
            for final,value in by_finished.items():
                check()
                after,delta=_profile(value)
                max_entries=max(max_entries,len(after))
                if after not in next_counts:
                    storage.retain(getsizeof(after)+sum(getsizeof(x)+getsizeof(x[1]) for x in after))
                target=next_counts[after]
                for off,weight in histogram.items():
                    check()
                    offset=off+delta
                    prev=getsizeof(target)
                    target[offset]+=weight
                    storage.retain(getsizeof(target)-prev+getsizeof(target[offset]))
                link=(before,final,delta,histogram)
                storage.retain(getsizeof(link)+storage.pointer)
                links[after].append(link)
            completed=len(before)*period
            pending-=completed
            progress.advance(completed,pending)
        parents.append(dict(links))
        counts=dict(next_counts)
        max_profiles=max(max_profiles,len(counts))
        del replay
        storage.refresh()
    # Every active factor has been finalized; no live coordinate remains.
    if set(counts)!={(((),0),)}:
        raise RuntimeError("SEPARATOR_FINAL_INTERFACE")
    histogram=counts[(((),0),)]
    storage.fits(storage.tuple_bytes(max(histogram)+1))
    plan=_CommutingProfiles(rows,(),tuple(stage[4] for stage in schedule),
                            parents,counts,tuple(histogram[d] for d in range(max(histogram)+1)))
    plan.profile_count=max_profiles
    plan.exponent_transitions=transitions
    plan.label_applications=0
    plan.core_states=1
    plan.central_labels=singletons
    plan.component_count=sum(len(group)>1 for group in groups)
    plan.component_states=component_states
    plan.component_applications=component_work
    plan.separator_peak_factors=max(len(stage[3]) for stage in schedule)
    plan.separator_peak_domain=max(prod(len(rows[f]) for f in stage[3]) for stage in schedule)
    plan.separator_profile_entries=max_entries
    return plan


def compile_commuting_profiles(rows,moves,check,independence=None,*,exact_local_orbits=False):
    """Try algebraic products, then a general finite product-map frontier."""
    from time import perf_counter
    from .structural_storage import ProofUnavailable
    started=perf_counter()
    moves=tuple(moves)
    if exact_local_orbits and len(rows)>1:
        # With no private single-factor label a direct product of
        # physical supports may look fully coupled. Actual regular
        # abelian factors can uncover independent translation *directions*
        # in another basis, including noncyclic local alphabets.
        identities=tuple(tuple(range(len(r))) for r in rows)
        effective=tuple(dict.fromkeys(m for m in moves if m!=identities))
        if len(effective)>1 and all(sum(a!=b for a,b in zip(m,identities))>1 for m in effective):
            from .regular_abelian_translation_layers import compile_regular_abelian_translation_layers
            candidate=compile_regular_abelian_translation_layers(rows,effective,ProofStorage(check))
            if candidate is not None:return candidate
    try:plan=_compile_commuting_profiles(rows,moves,check,independence,
                                         exact_local_orbits=exact_local_orbits)
    except (ProofUnavailable,MemoryError):
        if not exact_local_orbits:raise
        plan=None
    if plan is not None or not exact_local_orbits:return plan
    # First remove certified redundant factors; the remaining
    # product coordinates are a bijection on the actual rooted orbit.
    # This is independent of commutation and local numerical encoding.
    storage=ProofStorage(check)
    from .factor_dependencies import compress_factors,DecodedFactorLayers,_OneFactorLayers
    compression=compress_factors(rows,moves,storage)
    if compression is not None:
        try:
            if len(compression.rows)==1:
                reduced=_OneFactorLayers(compression.rows,compression.moves,storage)
            else:
                reduced=_compile_commuting_profiles(compression.rows,compression.moves,check,
                                                    exact_local_orbits=True)
                if reduced is None:
                    from .cross_orbit_layers import compile_cross_orbit_layers
                    reduced=compile_cross_orbit_layers(compression.rows,compression.moves,storage,
                                                       exact_local_orbits=True)
                if reduced is None:
                    from .symbolic_joined_layers import compile_symbolic_joined_layers
                    ids=tuple(tuple(range(len(r))) for r in compression.rows)
                    effective=tuple(dict.fromkeys(m for m in compression.moves if m!=ids))
                    reduced=compile_symbolic_joined_layers(compression.rows,effective,storage)
            if reduced is not None:
                result=DecodedFactorLayers(compression,reduced)
                result.cross_orbit["factor_dependency_prior_and_selection_seconds"]=perf_counter()-started
                return result
        except (ProofUnavailable,MemoryError):
            pass
        storage.refresh()
    # Global identity and equal unit-cost maps cannot alter a distance.
    # The symbolic method is independent of any commutation evidence.
    storage=ProofStorage(check)
    identities=tuple(tuple(range(len(r))) for r in rows)
    effective=tuple(dict.fromkeys(m for m in moves if m!=identities))
    from .symbolic_joined_layers import compile_symbolic_joined_layers
    from .factor_fusion import fuse_factors,DecodedFusionLayers
    def try_fusion(fusion):
        if fusion is None:return None
        try:
            if len(fusion.rows)==1:
                reduced=_OneFactorLayers(fusion.rows,fusion.moves,storage)
            else:
                reduced=_compile_commuting_profiles(fusion.rows,fusion.moves,check,exact_local_orbits=True)
                if reduced is None:
                    reduced=compile_symbolic_joined_layers(fusion.rows,fusion.moves,storage)
            if reduced is None:return None
            result=DecodedFusionLayers(fusion,reduced)
            result.cross_orbit["factor_fusion_prior_and_selection_seconds"]=perf_counter()-started
            return result
        except (ProofUnavailable,MemoryError):return None
    # An exact pair certificate that strictly lowers both local-map
    # storage and Cartesian capacity is worth a reduced proposal first.
    # Otherwise leave the existing measured symbolic route in place.
    dominant=fuse_factors(rows,effective,storage,dominance_only=True)
    plan=try_fusion(dominant)
    if plan is not None:return plan
    storage.refresh()
    prior_seconds=perf_counter()-started
    plan=compile_symbolic_joined_layers(rows,effective,storage)
    if plan is not None:
        plan.cross_orbit["symbolic_prior_proposal_seconds"]=prior_seconds
        return plan
    if dominant is not None:return None # same fused proposal already declined
    storage.refresh()
    return try_fusion(fuse_factors(rows,effective,storage))


def _compile_commuting_profiles(rows,moves,check,independence=None, *, exact_local_orbits=False):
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
    effective=tuple(m for m in moves if m!=identities)
    if exact_local_orbits and len(effective)>=2 and all(
            all(m[f]!=identity for m in effective) for f,identity in enumerate(identities)):
        # No factor can be finalized early, irrespective of a
        # commutation separator. Reversible cross-orbit products can
        # still have a compact exact quotient and distance histogram.
        from .cross_orbit_layers import compile_cross_orbit_layers
        return compile_cross_orbit_layers(rows,effective,storage,exact_local_orbits=True)
    active=[tuple(g for g,m in enumerate(moves) if m[f]!=identity)
            for f,identity in enumerate(identities)]
    shared_candidates=tuple(f for f,a in enumerate(active) if len(a)>1)
    if not shared_candidates:
        return None
    if independence is None:
        independence=alias_independence(moves,storage)
    if len(independence)!=n:
        return None
    def cross_existing(relation):
        if exact_local_orbits and len(_commuting_components(relation,check))>=2:
            from .cross_orbit_layers import compile_cross_orbit_layers
            return compile_cross_orbit_layers(rows,moves,storage,exact_local_orbits=True,
                                              initial_certificate=relation)
        return None
    selected=_extract_components(independence,active,check)
    if not selected:
        separator=_separator_profiles(rows,moves,active,independence,storage)
        if separator is not None:
            return separator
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
        certificate=ClassCommutation(moves,storage,independence)
        # Four local integer map reads per composition comparison.
        # This is a conservative *work allowance*, not a wall-time
        # prediction or a claim the subsequent DP will be cheap.
        proof_reads=certificate.read_bound
        direct_reads=(private_floor-1)*len(rows)
        if proof_reads > direct_reads:
            return cross_existing(independence)
        independence=certificate.refine()
        selected=_extract_components(independence,active,check)
        if not selected:
            return (_separator_profiles(rows,moves,active,independence,storage)
                    or cross_existing(independence))
    # The previous fixed-interface method remains preferable unless an
    # actual interaction factor of multiple extracted groups can be
    # finalized early and the moving interface has a strictly smaller
    # live-domain capacity. This addresses a genuine shared-interface
    # bottleneck, not merely a different description of a tiny core.
    extracted_factors={f for _,only in selected for f in only}
    fixed_shared={f for f,a in enumerate(active) if a and f not in extracted_factors}
    interacting={f for f in fixed_shared
                 if sum(any(g in active[f] for g in group) for group,_ in selected)>1}
    if interacting:
        groups=_commuting_components(independence,check)
        owner={g:i for i,group in enumerate(groups) for g in group}
        # A factor touched by every group is never finalized early,
        # irrespective of the scheduling heuristic; avoid order search.
        interacting={f for f in interacting
                     if len({owner[g] for g in active[f]})<len(groups)}
        if interacting:
            schedule=_separator_order(groups,active,rows,check)
            early={f for stage in schedule[:-1] for f in stage[4]}
            moving_peak=max(prod(len(rows[f]) for f in stage[3]) for stage in schedule)
            if interacting.intersection(early) and moving_peak<prod(len(rows[f]) for f in fixed_shared):
                separator=_separator_profiles(rows,moves,active,independence,storage,schedule=schedule)
                if separator is not None:
                    return separator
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
