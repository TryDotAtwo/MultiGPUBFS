"""Exact indexed target decoding from certified commuting quotient orbits."""
from dataclasses import dataclass
from math import prod
from sys import getsizeof
from .multi_quotient_layers import _apply,_recover,_probe_orbits,_Work
from .structural_storage import ProofUnavailable


@dataclass
class RecoveredTargets:
    orbits: tuple
    decoded: tuple
    witness: object
    facts: dict
    fiber_plans: tuple | None = None


def recover_targets(rows,moves,labels,groups,reversible,eligible,storage,*,attempt=None,allow_collisions=False,retain_fibers=False):
    """No layer histogram or ambient Cartesian orbit is required.

    The cold proposal uses a local-catalogue geometry lease, plus
    unavoidable per-target signature and witness-read geometry. A
    decline is not a proof of absence.
    """
    f=len(rows);g=len(moves);check=storage.check
    geometry=sum(len(r)*len(r[0])*len({m[i] for m in moves})
                 for i,r in enumerate(rows))
    # The quotient construction always reads every label's local map.
    # Include that actual input geometry even where many labels alias
    # locally. The candidate must not consume a full ambient traversal.
    local_reads=sum(len(r)*g for r in rows)
    # Union-by-size find depth <= floor(log2 n); each exclusive
    # edge participates in at most ceil(log2 C) sibling subtrees.
    # Pay a worst-case upper bound for the exact quotient certificate,
    # then allow the actual unused capacity plus one physical local
    # catalogue pass for recovery. Not a conjectured orbit size.
    depth=(len(groups)-1).bit_length()
    proof_cap=local_reads+sum(
        len(r)*g*max(1,depth)*(2+2*len(r).bit_length())
        +len(groups)*len(r)*len(r).bit_length() for r in rows)
    work=_Work(min(prod(map(len,rows))*g*f,
                   geometry+proof_cap+len(eligible)*f*len(groups)))
    status="not_independent"
    def rev():
        # Caller has already determined exact per-label bijectivity.
        return reversible,0
    try:
        probed=None
        if allow_collisions:
            probed=_probe_orbits(rows,moves,groups,storage,work)
            if len(probed[1])!=len(groups):
                r=_collision_nearest(probed,labels,eligible,storage,work,retain_fibers=retain_fibers)
                if r is not None:status="certified"
                return r
        recovered=_recover(rows,moves,groups,storage,work,rev,keep_signatures=True,probed=probed)
        if recovered is None:return None
        orbits,selected,_,facts=recovered
        if sum(len(o.states)>1 for o in orbits)<2:return None
        residual=selected<len(orbits)
        inverse={}
        def undo(g,x):
            if g not in inverse:
                maps=[]
                for m in moves[g]:
                    check();work.add(len(m))
                    storage.retain(storage.tuple_bytes(len(m))+len(m)*getsizeof(len(m)))
                    inv=[None]*len(m)
                    for i,j in enumerate(m):
                        if inv[j] is not None:raise RuntimeError("QUOTIENT_INVERSE")
                        inv[j]=i
                    maps.append(tuple(inv))
                inverse[g]=tuple(maps)
            work.add(f)
            return _apply(inverse[g],x)
        best=None;decoded=[]
        for idx,target,codes in eligible:
            check()
            ids=[]
            for o in orbits[:selected]:
                j=o.signature_index.get(o.signature(codes))
                if j is None:break
                ids.append(j)
            if len(ids)!=selected:continue
            if residual:
                rest=codes
                for o,j in zip(reversed(orbits[:selected]),reversed(ids)):
                    for g in reversed(o.word(j)):
                        check();rest=undo(g,rest)
                j=orbits[-1].index.get(rest)
                if j is None:continue
                ids.append(j)
            # Signature membership alone is not a global reachability
            # certificate: e.g. independently encoded common parity.
            base=max(range(len(ids)),key=lambda i:orbits[i].distance[ids[i]])
            state=orbits[base].states[ids[base]]
            for i,j in enumerate(ids):
                if i==base:continue
                for g in orbits[i].word(j):
                    check();work.add(f);state=_apply(moves[g],state)
            if state!=codes:continue
            d=sum(o.distance[j] for o,j in zip(orbits,ids))
            storage.retain(storage.tuple_bytes(len(ids))+storage.tuple_bytes(4)+getsizeof(d))
            decoded.append((idx,target,tuple(ids),d))
            if best is None or (d,idx)<best[:2]:
                storage.fits(2*storage.tuple_bytes(d))
                word=tuple(labels[g] for o,j in zip(orbits,ids) for g in o.word(j))
                best=(d,idx,target,word)
        facts.update(commuting_path_method="local_quotient_target_decoding",
                     quotient_target_orbits=[len(o.states) for o in orbits],
                     quotient_target_decoded=len(decoded),
                     quotient_target_accounted_geometry=work.done,
                     quotient_target_domain=prod(len(o.states) for o in orbits))
        for o in orbits:
            o.tables=None;o.signature_index.clear()
        status="certified"
        return RecoveredTargets(tuple(orbits),tuple(decoded),best,facts)
    except (ProofUnavailable,MemoryError) as exc:
        status=str(exc) or type(exc).__name__
        return None
    finally:
        if attempt is not None:
            attempt.update(quotient_target_attempt_geometry=work.done,
                           quotient_target_attempt_lease=work.limit,
                           quotient_target_attempt_status=status)



def _collision_nearest(probed,labels,eligible,storage,work,*,retain_fibers=False):
    """Exact target-conditioned min-plus DP for many-to-one signatures.

    A representative's action on a state reached by other components
    depends only on its root endpoint, by cross commutation. Dedup
    actual equal partial physical states, not equal quotient codes.
    """
    trials,accepted,_,facts=probed
    check=storage.check
    if sum(len(o.states)>1 for o in trials)<2 and len(accepted)==len(trials):
        return None
    targets=[(idx,t,codes) for idx,t,codes in eligible]
    if not targets:
        facts.update(commuting_path_method="local_quotient_target_fibers",quotient_target_decoded=0)
        return RecoveredTargets(tuple(trials),(),None,facts,() if retain_fibers else None)
    # Only retain buckets for the actually requested signatures.
    target_buckets=[]
    for o in trials:
        check()
        desired={}
        for _,_,codes in targets:
            key=o.signature(codes)
            if key not in desired:
                storage.retain(getsizeof(key)+getsizeof([])+3*storage.pointer)
                desired[key]=[]
        if not o.complete:o.run(signature=False)
        for j,state in enumerate(o.states):
            check();v=desired.get(o.signature(state))
            if v is not None:
                storage.retain(storage.pointer);v.append(j)
        target_buckets.append(desired)
        o.signature_index.clear()
    best=None;decoded=[];peak=0;transitions=0;replays=0;max_bucket=0;deferred=0
    plans=[]
    for idx,target,codes in targets:
        check()
        buckets=[b[o.signature(codes)] for b,o in zip(target_buckets,trials)]
        if not all(buckets):continue
        max_bucket=max(max_bucket,max(map(len,buckets)))
        lower=sum(min(o.distance[j] for j in b) for o,b in zip(trials,buckets))
        if not retain_fibers and best is not None and (lower,idx)>=best[:2]:
            deferred+=1;continue
        # Smaller actual endpoint sets first. This affects cost only.
        order=sorted(range(len(trials)),key=lambda i:(len(buckets[i]),i))
        costs={trials[0].states[0]:0};links=[];stages=[]
        for i in order:
            check();o=trials[i];b=buckets[i]
            needed=set()
            for j in b:
                while j and j not in needed:
                    check();work.add();storage.retain(3*storage.pointer);needed.add(j);j=o.parents[j][0]
            needed=sorted(needed)
            nxt={};back={};stage={} if retain_fibers else None
            for state,d in costs.items():
                check()
                images={0:state}
                storage.fits(len(needed)*(storage.tuple_bytes(o.width)+3*storage.pointer))
                for j in needed:
                    check();parent,g=o.parents[j];work.add(o.width)
                    images[j]=_apply(o.moves[g],images[parent]);replays+=1
                edges=[] if retain_fibers else None
                for j in b:
                    check();work.add();transitions+=1
                    child=images[j];c=d+o.distance[j]
                    if retain_fibers:
                        storage.retain(storage.tuple_bytes(2)+getsizeof(child)+storage.pointer)
                        edges.append((j,child))
                    if child not in nxt or c<nxt[child]:
                        if child not in nxt:
                            storage.retain(getsizeof(child)+storage.tuple_bytes(2)+getsizeof(c)+6*storage.pointer)
                        nxt[child]=c;back[child]=(state,j)
                if retain_fibers:
                    storage.retain(getsizeof(edges)+storage.tuple_bytes(2)+3*storage.pointer)
                    stage[state]=(d,edges)
            if retain_fibers:stages.append(stage)
            costs=nxt;links.append(back);peak=max(peak,len(costs))
            storage.refresh()
        d=costs.get(codes)
        if d is None:continue
        if retain_fibers:
            # Reverse trim on actual physical stage edges. The exact
            # suffix distance bounds every viable local length later.
            tail={codes:0}
            for k in range(len(order)-1,-1,-1):
                check();o=trials[order[k]];prior={};trim={}
                for source,(prefix,edges) in stages[k].items():
                    check();viable=[];best_tail=None
                    for j,child in edges:
                        check();work.add()
                        b=tail.get(child)
                        if b is None:continue
                        value=o.distance[j]+b
                        best_tail=value if best_tail is None else min(best_tail,value)
                        storage.retain(storage.tuple_bytes(3)+storage.pointer)
                        viable.append((j,child,b))
                    if viable:
                        storage.retain(getsizeof(viable)+getsizeof(best_tail)
                                       +storage.tuple_bytes(2)+6*storage.pointer)
                        prior[source]=best_tail;trim[source]=(prefix,viable)
                stages[k]=trim;tail=prior
                storage.refresh()
            if tail.get(trials[0].states[0])!=d:
                raise RuntimeError("QUOTIENT_FIBER_SUFFIX_DISTANCE")
            plans.append((idx,codes,d,tuple(order),tuple(stages)))
        ids=[None]*len(trials);state=codes
        for i,back in zip(reversed(order),reversed(links)):
            check();state,j=back[state];ids[i]=j
        if state!=trials[0].states[0]:raise RuntimeError("QUOTIENT_FIBER_ROOT")
        storage.fits(2*storage.tuple_bytes(d))
        word=tuple(labels[g] for o,j in zip(trials,ids) for g in o.word(j))
        if len(word)!=d:raise RuntimeError("QUOTIENT_FIBER_DISTANCE")
        decoded.append((idx,target,tuple(ids),d))
        if best is None or (d,idx)<best[:2]:best=(d,idx,target,word)
    facts.update(commuting_path_method="local_quotient_target_fibers",
                 quotient_fiber_orbits=[len(o.states) for o in trials],
                 quotient_fiber_injective_components=len(accepted),
                 quotient_fiber_peak_partial_states=peak,
                 quotient_fiber_max_target_bucket=max_bucket,
                 quotient_fiber_transitions=transitions,
                 quotient_fiber_replays=replays,
                 quotient_target_accounted_geometry=work.done,
                 quotient_fiber_evaluated_reachable_targets=len(decoded),
                 quotient_fiber_deferred_by_nearest_bound=deferred)
    for o in trials:o.tables=None
    return RecoveredTargets(tuple(trials),tuple(decoded),best,facts,tuple(plans) if retain_fibers else None)


def _word_components(orbits,aliases,identity_labels,storage):
    from .commuting_window import _Component,_component
    check=storage.check
    components=[]
    for o in orbits:
        edges=[];incoming=[[] for _ in o.states]
        storage.retain(len(o.states)*(getsizeof([])+2*storage.pointer))
        for i,state in enumerate(o.states):
            check();out=[]
            for g in o.labels:
                check();j=o.index[_apply(o.moves[g],state)]
                edge=(j,aliases[g]);back=(i,aliases[g])
                storage.retain(getsizeof(edge)+getsizeof(back)+2*storage.pointer)
                out.append(edge);incoming[j].append(back)
            edges.append(tuple(out))
        # _local_words needs only labelled edges and local count tables.
        components.append(_Component((),tuple(edges),tuple(tuple(x) for x in incoming)))
    if identity_labels:
        components.append(_component((0,),(),(),(),(),((),),(identity_labels,),storage))
    return components


def compile_quotient_window(recovered,aliases,identity_labels,extra,facts,storage):
    """Count original words by disjoint alphabet subsequences.

    The quotient decoder fixes a unique local endpoint tuple. Every
    word has a unique component subsequence decomposition and shuffle.
    """
    from math import comb
    from collections import defaultdict
    from .commuting_nearest import QuotientNearest
    from .commuting_window import (_Component,_component,_local_counts,
                                   CommutingWindow)
    from .graph_definition import I64_MAX
    if recovered.fiber_plans is not None:
        return _compile_fiber_window(recovered,aliases,identity_labels,extra,facts,storage)
    check=storage.check
    facts.update(recovered.facts)
    proof=QuotientNearest(recovered.witness,facts)
    # Reuse the exact existing lazy word decomposition/shuffle emitter.
    class QuotientWindow(CommutingWindow):
        backend="analytic_component_quotient_window"
    if recovered.witness is None:
        return QuotientWindow(proof,(),(),0,{})
    minimum=recovered.witness[0];maximum=minimum+extra
    if maximum>I64_MAX:
        return QuotientWindow(proof,(),(),None,{"commuting_window_length_range":False})
    eligible=[(i,ids,d) for i,_,ids,d in recovered.decoded if d<=maximum]
    # Actual global shortest distance supplies each component's cap.
    # Every other component requires at least its certified distance.
    bounds=[max(maximum-d+o.distance[ids[k]] for _,ids,d in eligible)
            for k,o in enumerate(recovered.orbits)]
    if identity_labels:bounds.append(maximum-min(d for _,_,d in eligible))
    storage.fits(sum(b+1 for b in bounds)*(getsizeof({0:1})+storage.pointer))
    components=_word_components(recovered.orbits,aliases,identity_labels,storage)
    for c,b in zip(components,bounds):_local_counts(c,b,storage)
    plans=[];histogram=defaultdict(int);transitions=0
    for idx,ids,d in eligible:
        check()
        local_min=[o.distance[j] for o,j in zip(recovered.orbits,ids)]
        if identity_labels:ids=ids+(0,);local_min.append(0)
        suffix=[0]*(len(ids)+1)
        for i in range(len(ids)-1,-1,-1):suffix[i]=suffix[i+1]+local_min[i]
        counts={0:1};links=[]
        for k,(c,j) in enumerate(zip(components,ids)):
            limit=maximum-suffix[k+1]
            following=defaultdict(int);back=defaultdict(list)
            for a,n in counts.items():
                check()
                for b,m in c.by_rep[j]:
                    check();length=a+b
                    if length>limit:break
                    key=((),length)
                    edge=(((),a),j,b)
                    if length not in following:
                        storage.retain(getsizeof(length)+storage.tuple_bytes(2)+4*storage.pointer)
                    following[length]+=n*m*comb(length,b)
                    storage.retain(getsizeof(edge)+getsizeof(edge[0])+getsizeof(following[length])+storage.pointer)
                    back[key].append(edge);transitions+=1
            links.append(back);counts=following
        hist={length:n for length,n in counts.items() if length>=minimum}
        if hist:
            storage.retain(getsizeof(hist)+getsizeof(links)+sum(map(getsizeof,hist.values())))
            plans.append((idx,hist,tuple(links)))
            for length,n in hist.items():histogram[length]+=n
        storage.refresh()
    total=sum(histogram.values())
    if not total or min(histogram)!=minimum:raise RuntimeError("QUOTIENT_WINDOW_DISTANCE_PARITY")
    evidence=dict(commuting_window_components=len(components),
                  commuting_window_root_states=sum(len(c.edges) for c in components),
                  commuting_window_local_length_entries=sum(len(t) for c in components for t in c.by_length),
                  commuting_window_local_depth_caps=bounds,
                  commuting_window_transitions=transitions,
                  commuting_window_identity_labels=len(identity_labels),
                  commuting_window_lengths=[{"length":d,"count":n} for d,n in sorted(histogram.items())])
    return QuotientWindow(proof,tuple(components),tuple(sorted(plans,key=lambda p:p[0])),total,evidence)


@dataclass
class FiberWindow:
    proof: object
    components: tuple
    targets: tuple
    exact_count: int | None
    facts: dict
    backend="analytic_component_quotient_window"

    @property
    def count(self):return self.exact_count

    def evidence(self):return dict(self.facts)

    def candidates(self,length,check):
        from .commuting_window import _decompositions,_word_product,_shuffles
        for idx,codes,order,hist,links,root in self.targets:
            check()
            if not hist.get(length):continue
            components=tuple(self.components[i] for i in order)
            for choices in _decompositions(links,length,check,root=root,terminal=codes):
                for words in _word_product(components,choices,check):
                    for word in _shuffles(words,check):
                        yield word,idx


def _compile_fiber_window(recovered,aliases,identity_labels,extra,facts,storage):
    """Exact word counts through the retained many-to-one physical DAG."""
    from collections import defaultdict
    from math import comb
    from .commuting_nearest import QuotientNearest
    from .commuting_window import _local_counts
    from .graph_definition import I64_MAX
    check=storage.check
    facts.update(recovered.facts)
    proof=QuotientNearest(recovered.witness,facts)
    if recovered.witness is None:return FiberWindow(proof,(),(),0,{})
    minimum=recovered.witness[0];maximum=minimum+extra
    if maximum>I64_MAX:return FiberWindow(proof,(),(),None,{"commuting_window_length_range":False})
    plans=tuple(p for p in recovered.fiber_plans if p[2]<=maximum)
    root=recovered.orbits[0].states[0]
    # For each actual viable physical transition, the shortest prefix
    # and suffix give an exact necessary cap on its local word length.
    # Use only edges capable of completing inside the requested window.
    bounds=[0]*len(recovered.orbits)
    for _,_,_,order,stages in plans:
        for i,stage in zip(order,stages):
            check();o=recovered.orbits[i]
            for prefix,edges in stage.values():
                for j,_,tail in edges:
                    check();b=maximum-prefix-tail
                    if b>=o.distance[j]:bounds[i]=max(bounds[i],b)
    if identity_labels:bounds.append(maximum-min(p[2] for p in plans))
    storage.fits(sum(b+1 for b in bounds)*(getsizeof({0:1})+storage.pointer))
    components=_word_components(recovered.orbits,aliases,identity_labels,storage)
    for c,b in zip(components,bounds):_local_counts(c,b,storage)
    out=[];histogram=defaultdict(int);transitions=0;peak=1
    for idx,codes,d,order,stages in plans:
        check()
        if identity_labels:
            order=order+(len(components)-1,)
            stages=stages+({codes:(d,((0,codes,0),))},)
        counts={(root,0):1};links=[]
        for i,stage in zip(order,stages):
            check();component=components[i]
            following=defaultdict(int);back=defaultdict(list)
            for (source,a),n in counts.items():
                check()
                row=stage.get(source)
                if row is None:continue
                _,edges=row
                for j,child,tail in edges:
                    check();limit=maximum-tail-a
                    for b,m in component.by_rep[j]:
                        check()
                        if b>limit:break
                        length=a+b;key=(child,length)
                        edge=((source,a),j,b)
                        if key not in following:
                            storage.retain(getsizeof(key)+getsizeof(length)+4*storage.pointer)
                        following[key]+=n*m*comb(length,b)
                        storage.retain(getsizeof(edge)+getsizeof(edge[0])+getsizeof(following[key])+storage.pointer)
                        back[key].append(edge);transitions+=1
            links.append(back);counts=following;peak=max(peak,len(counts))
            storage.refresh()
        hist={length:n for (child,length),n in counts.items() if child==codes and length>=minimum}
        if hist:
            storage.retain(getsizeof(hist)+getsizeof(links)+sum(map(getsizeof,hist.values())))
            out.append((idx,codes,order,hist,tuple(links),root))
            for length,n in hist.items():histogram[length]+=n
    total=sum(histogram.values())
    if not total or min(histogram)!=minimum:raise RuntimeError("QUOTIENT_FIBER_WINDOW_DISTANCE")
    evidence=dict(commuting_window_components=len(components),
                  commuting_window_root_states=sum(len(c.edges) for c in components),
                  commuting_window_local_length_entries=sum(len(t) for c in components for t in c.by_length),
                  commuting_window_local_depth_caps=bounds,
                  commuting_window_transitions=transitions,
                  quotient_fiber_window_peak_state_lengths=peak,
                  commuting_window_identity_labels=len(identity_labels),
                  commuting_window_lengths=[{"length":d,"count":n} for d,n in sorted(histogram.items())])
    return FiberWindow(proof,tuple(components),tuple(sorted(out,key=lambda p:p[0])),total,evidence)
