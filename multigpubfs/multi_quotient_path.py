"""Exact indexed target decoding from certified commuting quotient orbits."""
from dataclasses import dataclass
from math import prod
from sys import getsizeof
from .multi_quotient_layers import _apply,_recover,_Work
from .structural_storage import ProofUnavailable


@dataclass
class RecoveredTargets:
    orbits: tuple
    decoded: tuple
    witness: object
    facts: dict


def recover_targets(rows,moves,labels,groups,reversible,eligible,storage,*,attempt=None):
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
        recovered=_recover(rows,moves,groups,storage,work,rev,keep_signatures=True)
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
    components=[]
    for o in recovered.orbits:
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
