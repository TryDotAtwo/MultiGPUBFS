"""Full layer profiles for overlapping reversible commuting components.

The physical quotient signatures partition the reachable set. For each
bucket translate by a shortest baseline and combine exact offset-state
profiles, retaining signature multiplicity separately from physical fibers.
"""
from collections import Counter,defaultdict
from math import prod
from sys import getsizeof
from .multi_quotient_layers import _apply


class MultiOffsetLayers:
    central_labels=0
    label_applications=0
    separator_peak_factors=0
    separator_peak_domain=0
    separator_profile_entries=0

    def __init__(self,rows,moves,orbits,local,history,back,final,sizes,facts):
        self.rows=rows;self.moves=moves;self.orbits=orbits
        self.local=local;self.history=history;self.back=back;self.final=final
        self.sizes=sizes;self.domain=sum(sizes);self.cross_orbit=facts
        self.profile_distance_upper_bound=len(sizes)-1
        self.profile_count=sum(map(len,local))
        self.enumerated_states=sum(len(o.states) for o in orbits)
        self.component_count=len(orbits);self.component_states=self.enumerated_states
        self.component_applications=sum(o.applications for o in orbits)
        self.core_states=facts["max_offset_profile_width"]
        self.exponent_transitions=facts["offset_profile_comparisons"]

    def layer_sizes(self):return self.sizes

    def _decode(self,profile,shift,offset):
        def options(k,p,d):
            for prior,local in self.back[k][p]:
                counts=self.history[k][prior]
                for a,ids in self.local[k][local].items():
                    if d-a in counts:
                        for j in ids:yield prior,d-a,j
        k=len(self.orbits)-1
        stack=[(options(k,profile,shift),offset)]
        while stack:
            it,parent=stack[-1]
            item=next(it,None)
            if item is None:
                stack.pop();continue
            p,d,j=item;stage=len(self.orbits)-len(stack)
            state=parent
            # Share the actual physical suffix across every descendant
            # baseline choice. The decoder never restarts at the offset
            # for a different leaf under the same baseline prefix.
            for g in self.orbits[stage].word(j):state=_apply(self.moves[g],state)
            if stage==0:
                if d!=0:raise RuntimeError("OFFSET_BASELINE_SHIFT")
                yield tuple(v for f,i in enumerate(state) for v in self.rows[f][i])
            else:
                stack.append((options(stage-1,p,d),state))

    def iter_layer_states(self,depth):
        if depth<0 or depth>=len(self.sizes):return
        for profile,counts in self.final.items():
            for offset,cost in profile:
                shift=depth-cost
                if shift in counts:yield from self._decode(profile,shift,offset)


def compile_offset_profiles(rows,moves,probed,storage,work,prework,reversibility_reads):
    """Use actual finite orbit evidence, not a conjectured factorization.

    All labels must already have certified bijectivity on local domains.
    The caller retains the ordinary exact fallback when this plan declines.
    """
    check=storage.check;f=len(rows);g=len(moves)
    orbits,accepted,_,facts=probed
    if len(accepted)==len(orbits):return None
    root=(0,)*f
    buckets=[]
    for o in orbits:
        check()
        if not o.complete:o.run(signature=False)
        bb={}
        for j,state in enumerate(o.states):
            check();key=o.signature(state)
            if key not in bb:
                storage.retain(getsizeof(key)+getsizeof([])+3*storage.pointer);bb[key]=[]
            storage.retain(storage.pointer);bb[key].append(j)
        buckets.append(bb)
        o.tables=None;o.signature_index.clear()
    # Every signature tuple is attainable and distinct from all
    # others, even if its offset fiber is not known yet.
    signature_product=prod(map(len,buckets))
    direct_floor=signature_product*g*f
    if prework+reversibility_reads+work.done>=direct_floor:return None
    work.limit=min(work.limit,direct_floor-prework-reversibility_reads)
    inv={}
    def inverse(g):
        cached=inv.get(g)
        if cached is not None:return cached
        maps=[]
        for m in moves[g]:
            check();work.add(len(m))
            storage.retain(storage.tuple_bytes(len(m))+len(m)*getsizeof(len(m)))
            r=[None]*len(m)
            for i,j in enumerate(m):
                if r[j] is not None:raise RuntimeError("OFFSET_INVERSE")
                r[j]=i
            maps.append(tuple(r))
        inv[g]=tuple(maps)
        return inv[g]
    local=[];actions=[];offset_states=set()
    for o,bb in zip(orbits,buckets):
        groups={};act={}
        for ids in bb.values():
            check()
            # BFS order: first baseline has minimum actual distance.
            b=ids[0];shift=o.distance[b];reverse=tuple(reversed(o.word(b)))
            # Offset maps are positive u followed by inverse b.
            # Apply to actual u now; keep one representative per
            # distinct root offset for transport across other groups.
            costs={}
            for j in ids:
                state=o.states[j]
                for label in reverse:
                    check();work.add(f);state=_apply(inverse(label),state)
                if state in costs:raise RuntimeError("OFFSET_BASELINE_INJECTIVITY")
                cost=o.distance[j]-shift
                storage.retain(getsizeof(state)+getsizeof(cost)+3*storage.pointer)
                costs[state]=cost
                if state not in act:
                    storage.retain(getsizeof(state)+storage.tuple_bytes(2)+3*storage.pointer)
                    act[state]=(j,b)
            if costs.get(root)!=0:raise RuntimeError("OFFSET_ROOT")
            key=tuple(sorted(costs.items()))
            if key not in groups:
                storage.retain(getsizeof(key)+len(key)*storage.tuple_bytes(2)+getsizeof({})+3*storage.pointer)
                groups[key]={}
            hist=groups[key]
            if shift not in hist:
                storage.retain(getsizeof(shift)+getsizeof([])+3*storage.pointer)
                hist[shift]=[]
            storage.retain(storage.pointer);hist[shift].append(b)
            for state in costs:
                if state not in offset_states:
                    storage.retain(3*storage.pointer);offset_states.add(state)
        local.append(groups);actions.append(act)
        storage.refresh()
    del buckets
    start=((root,0),)
    current={start:Counter({0:1})}
    history=[];back=[];comparisons=0;profile_pairs=0;shift_products=0;replays=0
    peak_width=1;peak_profiles=1
    for o,groups,act in zip(orbits,local,actions):
        check()
        history.append(current);following={};incoming=defaultdict(list)
        # Exact reusable transport within this stage. Candidate offsets
        # may collide across signatures, but identical root endpoints
        # give equal action on earlier component words, incl. inverses.
        cache={}
        for p,counts in current.items():
            for q,bases in groups.items():
                check();profile_pairs+=1
                combined={}
                for x,a in p:
                    check()
                    for y,b in q:
                        check();work.add();comparisons+=1
                        key=x,y
                        z=cache.get(key)
                        if z is None:
                            j,k=act[y];z=x
                            for label in o.word(j):
                                check();work.add(f);z=_apply(moves[label],z);replays+=1
                            for label in reversed(o.word(k)):
                                check();work.add(f);z=_apply(inverse(label),z);replays+=1
                            storage.retain(getsizeof(key)+getsizeof(z)+3*storage.pointer)
                            cache[key]=z
                        c=a+b
                        if z not in combined:
                            storage.retain(getsizeof(c)+3*storage.pointer)
                            combined[z]=c
                        elif c<combined[z]:combined[z]=c
                key=tuple(sorted(combined.items()))
                if combined.get(root)!=0:raise RuntimeError("OFFSET_MINPLUS_ROOT")
                peak_width=max(peak_width,len(key))
                if key not in following:
                    storage.retain(getsizeof(key)+len(key)*storage.tuple_bytes(2)+getsizeof(Counter())+3*storage.pointer)
                    following[key]=Counter()
                dest=following[key]
                for a,m in counts.items():
                    check()
                    for b,ids in bases.items():
                        check();work.add();shift_products+=1
                        d=a+b
                        if d not in dest:storage.retain(getsizeof(d)+3*storage.pointer)
                        old=dest.get(d,0);new=old+m*len(ids)
                        storage.retain(max(0,getsizeof(new)-getsizeof(old)))
                        dest[d]=new
                storage.retain(storage.tuple_bytes(2)+storage.pointer)
                incoming[key].append((p,q))
        current=following;back.append(dict(incoming));peak_profiles=max(peak_profiles,len(current))
        storage.refresh()
    hist=Counter();naive_archive=0
    if sum(sum(h.values()) for h in current.values())!=signature_product:
        raise RuntimeError("OFFSET_SIGNATURE_COUNT")
    for p,counts in current.items():
        for _,c in p:
            check()
            for shift,n in counts.items():
                check();work.add()
                hist[c+shift]+=n;naive_archive+=n*shift*f
    domain=sum(hist.values())
    if hist[0]!=1 or not domain or domain<signature_product:
        raise RuntimeError("OFFSET_HISTOGRAM")
    sizes=tuple(hist[d] for d in range(max(hist)+1))
    if not all(sizes):raise RuntimeError("OFFSET_HISTOGRAM_GAP")
    # Price actual prefix-sharing archive decode without expanding a
    # single product state. Each (final profile,shift,offset) launches
    # one reverse tree; propagate its number of prefix invocations
    # through the same exact backward choices used by the decoder.
    storage.fits(sum(map(len,current.values()))*(storage.tuple_bytes(2)+3*storage.pointer+getsizeof(1)))
    suffix=Counter({(p,shift):len(p) for p,counts in current.items() for shift in counts})
    archive=0;archive_geometry_products=0
    for k in range(len(orbits)-1,-1,-1):
        check();previous=Counter()
        for (p,shift),copies in suffix.items():
            check()
            for prior,q in back[k][p]:
                available=history[k][prior]
                for a,ids in local[k][q].items():
                    check();work.add();archive_geometry_products+=1
                    if shift-a not in available:continue
                    count=copies*len(ids);key=prior,shift-a
                    if key not in previous:storage.retain(getsizeof(key)+3*storage.pointer)
                    old=previous.get(key,0);new=old+count
                    storage.retain(max(0,getsizeof(new)-getsizeof(old)))
                    previous[key]=new
                    archive+=count*a*f
        suffix=previous;storage.refresh()
    if suffix!={(start,0):domain} or archive>naive_archive:
        raise RuntimeError("OFFSET_ARCHIVE_GEOMETRY")
    facts.update(method="local_quotient_offset_profiles",
                 commutation_components=len(orbits),injective_components=len(accepted),
                 component_orbits=[len(o.states) for o in orbits],
                 signature_product=signature_product,domain=domain,
                 local_offset_profile_counts=list(map(len,local)),
                 max_offset_profile_width=peak_width,max_offset_profile_count=peak_profiles,
                 offset_profile_pairs=profile_pairs,offset_profile_comparisons=comparisons,
                 offset_shift_products=shift_products,offset_replay_applications=replays,
                 counted_local_offset_states=len(offset_states),
                 reversible_map_reads=reversibility_reads,
                 accounted_candidate_geometry=prework+reversibility_reads+work.done,
                 explicit_map_read_geometry=domain*g*f,
                 full_archive_replay_map_reads=archive,
                 full_archive_naive_replay_map_reads=naive_archive,
                 archive_geometry_products=archive_geometry_products)
    return MultiOffsetLayers(rows,moves,orbits,local,history,back,current,sizes,facts)
