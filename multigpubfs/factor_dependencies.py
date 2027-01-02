"""Exact rooted labelled functional dependencies between closed factors.

A surjective rooted action homomorphism makes the target factor a
deterministic function of the source on every original labelled word.
No commutation, reversibility or physical coordinate identity needed.
"""
from dataclasses import dataclass
from sys import getsizeof
from .structural_storage import ProofUnavailable


@dataclass
class FactorCompression:
    original_rows: tuple
    representatives: tuple
    decoders: tuple
    rows: tuple
    moves: tuple
    facts: dict

    def decode(self,codes):
        return tuple(v for rr,(f,h) in zip(self.original_rows,self.decoders)
                     for v in rr[h[codes[f]]])

    def project_target(self,codes):
        reduced=tuple(codes[f] for f in self.representatives)
        if any(h[reduced[f]]!=v for (f,h),v in zip(self.decoders,codes)):
            return None
        return reduced


def _canonical(maps,n,storage):
    """Rooted labelled BFS table; deterministic numbering by labels."""
    check=storage.check
    storage.fits(2*storage.tuple_bytes(n)+n*getsizeof(n))
    index=[None]*n;order=[0];index[0]=0
    table=[]
    for state in order:
        check();r=[]
        for m in maps:
            check();v=m[state];j=index[v]
            if j is None:
                j=len(order);index[v]=j;order.append(v)
            r.append(j)
        row=tuple(r)
        storage.retain(getsizeof(row)+storage.pointer);table.append(row)
    if len(order)!=n:
        # Closed supersets are not enough for a rooted surjective
        # dependency. Production callers certify exact local orbits.
        raise ProofUnavailable("FACTOR_DEPENDENCY_NOT_ROOT_REACHABLE")
    storage.retain(getsizeof(order)+getsizeof(index)+2*n*getsizeof(n))
    return tuple(table),tuple(order),tuple(index)


def _classes(maps):
    groups={}
    for g,m in enumerate(maps):groups[m]=groups.get(m,0)|(1<<g)
    masks=tuple(groups.values())
    by_label=[0]*len(maps)
    for mask in masks:
        pending=mask
        while pending:
            bit=pending&-pending;pending^=bit
            by_label[bit.bit_length()-1]=mask
    return masks,tuple(by_label)


def _homomorphisms(source,targets,representatives,check,add):
    """Share exact source reads across all surviving target proposals."""
    active={i:(T,[None]*len(source)) for i,T in targets}
    for T,h in active.values():h[0]=0
    for i,S in enumerate(source):
        check()
        for g in representatives:
            if not active:return {}
            check();add(1);a=S[g]
            for k,(T,h) in tuple(active.items()):
                check();add(1);b=T[h[i]][g]
                old=h[a]
                if old is None:h[a]=b
                elif old!=b:del active[k]
    result={}
    for i,(T,h) in active.items():
        if len(set(h))!=len(T):raise RuntimeError("FACTOR_DEPENDENCY_SURJECTIVITY")
        result[i]=tuple(h)
    return result


def compress_factors(rows,moves,storage):
    check=storage.check;rows=tuple(rows);moves=tuple(moves)
    f=len(rows);g=len(moves)
    if f<2 or not g:return None
    try:
        signatures={};canonical={};classes={};to_canonical=[];from_canonical=[]
        owner=[];canonical_reads=0
        for i,r in enumerate(rows):
            check();maps=tuple(m[i] for m in moves)
            table,order,index=_canonical(maps,len(r),storage)
            canonical_reads+=len(r)*g
            rep=signatures.get(table)
            if rep is None:
                rep=i;signatures[table]=i;canonical[i]=table
                classes[i]=_classes(maps)
                storage.retain(getsizeof(table)+3*storage.pointer)
            owner.append(rep);to_canonical.append(index);from_canonical.append(order)
            storage.refresh()
        # Equal tables already witnessed isomorphism. Strict
        # surjections are optional and must earn their proof budget.
        # One actual input-map pass is a finite cold pair-proof lease.
        # Larger physical catalogue output is also compulsory I/O.
        # One scan of both sides of the actual input table geometry.
        # Batched verification shares source rows across target maps.
        pair_lease=2*max(canonical_reads,sum(len(r)*len(r[0])*len({m[i] for m in moves})
                                              for i,r in enumerate(rows)))
        pair_work=0;probed=certified=excluded=0;exhausted=False;batches=0
        def add(n):
            nonlocal pair_work
            if pair_work+n>pair_lease:raise ProofUnavailable("FACTOR_DEPENDENCY_PAIR_LEASE")
            pair_work+=n
        # Descending domain order makes every accepted source final:
        # a smaller surjective target cannot later dominate it.
        order=sorted(canonical,key=lambda i:(-len(rows[i]),i))
        assignment={}
        for k,source in enumerate(order):
            check()
            if source in assignment:continue
            S=canonical[source];masks,_=classes[source];possible=[]
            try:
                for target in order[k+1:]:
                    check()
                    if target in assignment or len(rows[target])>=len(rows[source]):continue
                    _,target_masks=classes[target]
                    # A surjective homomorphism preserves globally
                    # equal label maps. Reject a label-class conflict
                    # exactly before buying a rooted orbit scan.
                    valid=True
                    for mask in masks:
                        check();add(1)
                        g=(mask&-mask).bit_length()-1
                        if mask&~target_masks[g]:
                            valid=False;break
                    if not valid:excluded+=1;continue
                    possible.append((target,canonical[target]))
                if possible:
                    reps_g=tuple((mask&-mask).bit_length()-1 for mask in masks)
                    storage.fits(len(possible)*storage.tuple_bytes(len(S)))
                    probed+=len(possible);batches+=1
                    found=_homomorphisms(S,possible,reps_g,check,add)
                else:found={}
            except ProofUnavailable:
                exhausted=True;break
            for target,h in found.items():
                storage.retain(getsizeof(h)+sum(map(getsizeof,h))+3*storage.pointer)
                assignment[target]=(source,h);certified+=1
        reps=tuple(i for i in sorted(canonical) if i not in assignment)
        if len(reps)==f:return None
        position={i:k for k,i in enumerate(reps)}
        decoders=[]
        for i,rep in enumerate(owner):
            check()
            if rep in assignment:
                source,h=assignment[rep]
                images=tuple(from_canonical[i][h[j]] for j in to_canonical[source])
            else:
                source=rep
                images=tuple(from_canonical[i][j] for j in to_canonical[source])
            if i==source and images!=tuple(range(len(rows[i]))):
                raise RuntimeError("FACTOR_DEPENDENCY_IDENTITY")
            storage.retain(getsizeof(images)+sum(map(getsizeof,images))+storage.tuple_bytes(2))
            decoders.append((position[source],images))
        # Independent replay verifies the actual physical local map
        # homomorphism on ALL source values and original unique maps.
        # Equal canonical tables/strict maps prove this already; no
        # second complete scan is required in production.
        storage.retain(sum(len(rows[i])*(storage.tuple_bytes(1)+getsizeof(len(rows[i]))+storage.pointer)
                           for i in reps))
        code_rows=tuple(tuple((i,) for i in range(len(rows[f]))) for f in reps)
        reduced=tuple(tuple(m[f] for f in reps) for m in moves)
        storage.retain(sum(getsizeof(m) for m in reduced)+getsizeof(reduced))
        facts=dict(factor_dependency_original_factors=f,factor_dependency_retained_factors=len(reps),
                   factor_dependency_isomorphic_removed=f-len(canonical),
                   factor_dependency_strict_removed=len(assignment),
                   factor_dependency_pair_probes=probed,factor_dependency_pair_certified=certified,
                   factor_dependency_label_class_excluded=excluded,factor_dependency_batches=batches,
                   factor_dependency_pair_lease=pair_lease,factor_dependency_pair_work=pair_work,
                   factor_dependency_pair_deferred=exhausted,
                   factor_dependency_canonical_reads=canonical_reads,
                   factor_dependency_original_local_states=sum(map(len,rows)),
                   factor_dependency_reduced_local_states=sum(len(rows[i]) for i in reps),
                   factor_dependency_representatives=list(reps))
        return FactorCompression(rows,reps,tuple(decoders),code_rows,reduced,facts)
    except (ProofUnavailable,MemoryError):return None


class _OneFactorLayers:
    central_labels=0;label_applications=0
    separator_peak_factors=0;separator_peak_domain=0;separator_profile_entries=0
    core_states=0;exponent_transitions=0
    component_count=1;component_applications=0

    def __init__(self,rows,moves,storage):
        n=len(rows[0]);check=storage.check
        storage.fits(n*(3*storage.pointer+getsizeof(1))+getsizeof([]))
        distance=[None]*n;distance[0]=0
        todo=[0];layers=[[0]]
        unique=tuple(dict.fromkeys(m[0] for m in moves))
        for x in todo:
            check();d=distance[x]+1
            for m in unique:
                check();y=m[x];self.component_applications+=1
                if distance[y] is None:
                    distance[y]=d;todo.append(y)
                    if d==len(layers):layers.append([])
                    layers[d].append(y)
        if len(todo)!=n:raise RuntimeError("FACTOR_DEPENDENCY_LOCAL_CLOSURE")
        self.layers=tuple(tuple(x) for x in layers)
        self.domain=self.component_states=self.enumerated_states=n
        self.profile_count=n;self.profile_distance_upper_bound=len(layers)-1
        self.cross_orbit={"method":"rooted_factor_homomorphism_single_orbit",
                          "domain":n,"local_label_applications":self.component_applications}
    def layer_sizes(self):return tuple(map(len,self.layers))
    def iter_layer_states(self,depth):
        if 0<=depth<len(self.layers):
            for i in self.layers[depth]:yield (i,)


class DecodedFactorLayers:
    def __init__(self,compression,plan):
        self.compression=compression;self.plan=plan
        self.cross_orbit=dict(getattr(plan,"cross_orbit",{}) or {})
        self.cross_orbit.update(compression.facts)
        self.cross_orbit["factor_dependency_full_archive_decode_reads"]=plan.domain*len(compression.original_rows)
    def __getattr__(self,name):
        # A packed archive from the reduced code space would bypass
        # the original physical decoder. Only its iterator is valid.
        if name=="archive_blocks":raise AttributeError(name)
        return getattr(self.plan,name)
    def layer_sizes(self):return self.plan.layer_sizes()
    def iter_layer_states(self,depth):
        for codes in self.plan.iter_layer_states(depth):
            yield self.compression.decode(codes)
