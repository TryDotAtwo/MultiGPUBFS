"""Exact noninvertible overlapping component layers by future action isomorphism.

A canonical profile includes the actual minimum distances and the full
rooted local deterministic systems for every untouched original label.
Equal profiles certify equal future behavior, not just equal signatures.
"""
from collections import Counter,defaultdict
from math import prod
from sys import getsizeof
from .multi_quotient_layers import _apply


def _normalize(costs,maps,storage,work,registry):
    """Canonical rooted local closure with a lossless physical decoder.

    Ordering roots by (cost,parent coordinates) is sufficient for exact
    equality; it need not discover every possible isomorphism.
    """
    check=storage.check
    shift=min(costs.values())
    roots=sorted(costs,key=lambda x:(costs[x],x))
    width=len(roots[0])
    decode=[];indices=[];columns=[]
    for f in range(width):
        check();seen={};values=[]
        def add(x):
            j=seen.get(x)
            if j is None:
                j=len(values);seen[x]=j;values.append(x)
                storage.retain(getsizeof(x)+getsizeof(j)+4*storage.pointer)
            return j
        for x in roots:check();work.add();add(x[f])
        local=tuple(m[f] for m in maps)
        unique=tuple(dict.fromkeys(local))
        index={m:i for i,m in enumerate(unique)}
        tables=[[] for _ in unique]
        for x in values:
            check()
            for k,m in enumerate(unique):
                check();work.add();j=add(m[x]);tables[k].append(j)
                storage.retain(storage.pointer)
        canonical=[]
        for m in tables:
            check();key=tuple(m)
            old=registry.get(key)
            if old is None:
                storage.retain(getsizeof(key)+sum(map(getsizeof,key))+3*storage.pointer)
                registry[key]=key;old=key
            canonical.append(old)
        columns.append(tuple(canonical[index[m]] for m in local))
        decode.append(tuple(values));indices.append(seen)
        storage.retain(getsizeof(decode[-1])+getsizeof(columns[-1]))
        storage.refresh()
    encoded=[]
    for x in roots:
        check();work.add(width)
        state=tuple(z[v] for z,v in zip(indices,x))
        cost=costs[x]-shift
        storage.retain(getsizeof(state)+getsizeof(cost)+storage.tuple_bytes(2)+storage.pointer)
        encoded.append((state,cost))
    key=(tuple(sorted(encoded)),tuple(zip(*columns)) if maps else ())
    storage.retain(getsizeof(key)+sum(map(getsizeof,key))+sum(map(getsizeof,key[1])))
    return key,shift,tuple(decode)


class MultiFutureLayers:
    central_labels=0
    label_applications=0
    separator_peak_factors=0
    separator_peak_domain=0
    separator_profile_entries=0

    def __init__(self,rows,orbits,history,back,final,sizes,facts):
        self.rows=rows;self.orbits=orbits
        self.history=history;self.back=back;self.final=final
        self.sizes=sizes;self.domain=sum(sizes);self.cross_orbit=facts
        self.profile_distance_upper_bound=len(sizes)-1
        self.profile_count=sum(map(len,history))+len(final)
        self.enumerated_states=sum(len(o.states) for o in orbits)
        self.component_count=len(orbits);self.component_states=self.enumerated_states
        self.component_applications=sum(o.applications for o in orbits)
        self.core_states=facts["max_future_profile_width"]
        self.exponent_transitions=facts["future_profile_endpoint_images"]

    def layer_sizes(self):return self.sizes

    def _decode(self,profile,shift,state):
        def choices(k,p,d):
            for prior,delta,mapping in self.back[k][p]:
                if d-delta in self.history[k][prior]:
                    yield prior,d-delta,mapping
        k=len(self.orbits)-1
        stack=[(choices(k,profile,shift),state)]
        while stack:
            it,state=stack[-1];item=next(it,None)
            if item is None:
                stack.pop();continue
            prior,d,mapping=item
            parent=tuple(m[x] for m,x in zip(mapping,state))
            stage=len(self.orbits)-len(stack)
            if stage==0:
                if d!=0:raise RuntimeError("FUTURE_PROFILE_SHIFT")
                yield tuple(v for f,i in enumerate(parent) for v in self.rows[f][i])
            else:
                stack.append((choices(stage-1,prior,d),parent))

    def iter_layer_states(self,depth):
        if not 0<=depth<len(self.sizes):return
        for profile,counts in self.final.items():
            for state,cost in profile[0]:
                shift=depth-cost
                if shift in counts:yield from self._decode(profile,shift,state)


def compile_future_profiles(rows,moves,probed,storage,work,prework,reversibility_reads):
    check=storage.check;f=len(rows);g=len(moves)
    orbits,accepted,_,facts=probed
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
    signature_product=prod(map(len,buckets))
    direct_floor=signature_product*g*f
    if prework+reversibility_reads+work.done>=direct_floor:return None
    work.limit=min(work.limit,direct_floor-prework-reversibility_reads)
    # Fewer actual root-local endpoints first, independent of graph
    # names. This is a cost ordering only; all groups are exhausted.
    order=sorted(range(len(orbits)),key=lambda i:(len(orbits[i].states),i))
    orbits=[orbits[i] for i in order]
    buckets=[buckets[i] for i in order]
    remaining=tuple(range(g))
    root=(0,)*f
    start=(((root,0),),tuple(moves))
    current={start:Counter({0:1})}
    history=[];back=[]
    profile_pairs=endpoint_images=parent_replays=shift_products=0
    peak_width=peak_profiles=1;canonical_tables=0
    for o,bb in zip(orbits,buckets):
        check();history.append(current)
        label_index={g:i for i,g in enumerate(remaining)}
        removed=set(o.labels)
        after=tuple(g for g in remaining if g not in removed)
        after_ids=tuple(label_index[g] for g in after)
        endpoint_bucket=[None]*len(o.states)
        for k,ids in enumerate(bb.values()):
            for j in ids:check();endpoint_bucket[j]=k
        following={};incoming=defaultdict(list);registry={}
        for p,counts in current.items():
            check();states,local_maps=p
            candidates=[{} for _ in bb]
            storage.retain(len(bb)*(getsizeof({})+storage.pointer))
            for x,a in states:
                check();images=[x]
                storage.fits(len(o.states)*(storage.tuple_bytes(f)+storage.pointer))
                for parent,label in o.parents[1:]:
                    check();work.add(f)
                    images.append(_apply(local_maps[label_index[label]],images[parent]))
                    parent_replays+=1
                for j,y in enumerate(images):
                    check();work.add();endpoint_images+=1
                    dest=candidates[endpoint_bucket[j]]
                    c=a+o.distance[j]
                    if y not in dest:
                        storage.retain(getsizeof(y)+getsizeof(c)+3*storage.pointer)
                        dest[y]=c
                    elif c<dest[y]:dest[y]=c
            # All these candidate fibers are nonempty (every component
            # word is defined on every previous physical state).
            future=tuple(local_maps[i] for i in after_ids)
            for fiber in candidates:
                check();profile_pairs+=1
                q,delta,mapping=_normalize(fiber,future,storage,work,registry)
                peak_width=max(peak_width,len(q[0]))
                if q not in following:
                    storage.retain(getsizeof(Counter())+3*storage.pointer)
                    following[q]=Counter()
                dest=following[q]
                for shift,n in counts.items():
                    check();work.add();shift_products+=1
                    d=shift+delta
                    if d not in dest:storage.retain(getsizeof(d)+3*storage.pointer)
                    old=dest.get(d,0);new=old+n
                    storage.retain(max(0,getsizeof(new)-getsizeof(old)));dest[d]=new
                # Each entry is one actual quotient bucket. Equal child
                # profiles are compressed, distinct decoder choices are
                # retained, even if their numeric cost is equal.
                storage.retain(storage.tuple_bytes(3)+getsizeof(mapping)+storage.pointer)
                incoming[q].append((p,delta,mapping))
            storage.refresh()
        current=following;back.append(dict(incoming));remaining=after
        peak_profiles=max(peak_profiles,len(current));canonical_tables+=len(registry)
        storage.refresh()
    if remaining:raise RuntimeError("FUTURE_PROFILE_REMAINING_LABELS")
    if sum(sum(h.values()) for h in current.values())!=signature_product:
        raise RuntimeError("FUTURE_PROFILE_SIGNATURE_COUNT")
    hist=Counter()
    for p,counts in current.items():
        for _,c in p[0]:
            check()
            for shift,n in counts.items():
                check();work.add();hist[shift+c]+=n
    domain=sum(hist.values())
    if hist[0]!=1 or domain<signature_product:raise RuntimeError("FUTURE_PROFILE_HISTOGRAM")
    sizes=tuple(hist[d] for d in range(max(hist)+1))
    if not all(sizes):raise RuntimeError("FUTURE_PROFILE_HISTOGRAM_GAP")
    # Exact count of actual decoder map reads across all layers,
    # using reverse-prefix multiplicities instead of vertex expansion.
    storage.fits(sum(map(len,current.values()))*(storage.tuple_bytes(2)+3*storage.pointer+getsizeof(1)))
    suffix=Counter({(p,shift):len(p[0]) for p,h in current.items() for shift in h})
    archive=archive_products=0
    for k in range(len(orbits)-1,-1,-1):
        check();prior_counts=Counter()
        for (p,d),copies in suffix.items():
            check()
            for prior,delta,_ in back[k][p]:
                check();work.add();archive_products+=1
                if d-delta not in history[k][prior]:continue
                key=prior,d-delta
                if key not in prior_counts:storage.retain(getsizeof(key)+3*storage.pointer)
                old=prior_counts.get(key,0);new=old+copies
                storage.retain(max(0,getsizeof(new)-getsizeof(old)))
                prior_counts[key]=new;archive+=copies*f
        suffix=prior_counts;storage.refresh()
    if suffix!={(start,0):domain}:raise RuntimeError("FUTURE_PROFILE_ARCHIVE_COUNT")
    facts.update(method="local_quotient_future_profiles",commutation_components=len(orbits),
                 injective_components=len(accepted),component_orbits=[len(o.states) for o in orbits],
                 signature_product=signature_product,domain=domain,
                 max_future_profile_width=peak_width,max_future_profile_count=peak_profiles,
                 future_profile_pairs=profile_pairs,future_profile_endpoint_images=endpoint_images,
                 future_profile_parent_replays=parent_replays,future_profile_shift_products=shift_products,
                 future_canonical_distinct_tables=canonical_tables,
                 accounted_candidate_geometry=prework+reversibility_reads+work.done,
                 explicit_map_read_geometry=domain*g*f,full_archive_replay_map_reads=archive,
                 archive_geometry_products=archive_products)
    return MultiFutureLayers(rows,orbits,history,back,current,sizes,facts)
