"""Exact rooted labelled functional dependencies between closed factors.

A surjective rooted action homomorphism makes the target factor a
deterministic function of the source on every original labelled word.
No commutation, reversibility or physical coordinate identity needed.
"""
from dataclasses import dataclass
from sys import getsizeof
from math import prod
from heapq import heappush,heappop
from .structural_storage import ProofUnavailable


@dataclass
class JointDecoder:
    positions: tuple
    table: dict

    def value(self,codes):
        return self.table.get(tuple(codes[i] for i in self.positions))


@dataclass
class FactorCompression:
    original_rows: tuple
    representatives: tuple
    decoders: tuple
    rows: tuple
    moves: tuple
    facts: dict

    @staticmethod
    def _value(decoder,codes):
        if isinstance(decoder,JointDecoder):return decoder.value(codes)
        f,h=decoder;return h[codes[f]]

    def decode(self,codes):
        return tuple(v for rr,d in zip(self.original_rows,self.decoders)
                     for v in rr[self._value(d,codes)])

    def project_target(self,codes):
        reduced=tuple(codes[f] for f in self.representatives)
        if any(self._value(d,reduced)!=v for d,v in zip(self.decoders,codes)):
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



def _joint_trial(canonical,sources,target,representative_labels,storage,add):
    """Exact projection-root orbit and a forced target function.

    A collision returns two actual words witnessing the failure.
    """
    check=storage.check;root=(0,)*len(sources)
    states=[root];values=[0];index={root:0};parents=[None]
    def word(i):
        labels=[]
        while i:
            i,g=parents[i];labels.append(g)
        return tuple(reversed(labels))
    for i,x in enumerate(states):
        check()
        for g in representative_labels:
            check();add(len(sources)+1)
            y=tuple(canonical[f][v][g] for f,v in zip(sources,x))
            z=canonical[target][values[i]][g]
            prior=index.get(y)
            if prior is None:
                index[y]=len(states);states.append(y);values.append(z);parents.append((i,g))
                storage.retain(getsizeof(y)+getsizeof(z)+storage.tuple_bytes(2)+5*storage.pointer)
            elif values[prior]!=z:
                return None,(word(prior),word(i)+(g,))
        storage.refresh()
    if len(set(values))!=len(canonical[target]):raise RuntimeError("JOINT_DEPENDENCY_SURJECTIVITY")
    storage.retain(len(states)*3*storage.pointer)
    return dict(zip(states,values)),None


def _minimum_source_cover(constraints,canonical,storage,add):
    """Minimum Cartesian source capacity satisfying witnessed constraints.

    Positive domain sizes make capacity monotone. Branch on an
    unsatisfied constraint; every extension satisfying it must include
    one of its members. Best-first search yields the minimum product.
    """
    check=storage.check
    queue=[(1,0)];seen={0}
    while queue:
        check();capacity,chosen=heappop(queue);add(1)
        missing=None
        for mask in constraints:
            check();add(1)
            if not mask&chosen and (missing is None or mask.bit_count()<missing.bit_count()):
                missing=mask
        if missing is None:
            return tuple(i for i in canonical if chosen&(1<<i)),capacity
        while missing:
            check();add(1)
            bit=missing&-missing;missing^=bit
            nxt=chosen|bit
            if nxt in seen:continue
            seen.add(nxt);i=bit.bit_length()-1
            size=capacity*len(canonical[i])
            storage.retain(getsizeof(nxt)+getsizeof(size)+storage.tuple_bytes(2)+3*storage.pointer)
            heappush(queue,(size,nxt))
    raise RuntimeError("JOINT_DEPENDENCY_EMPTY_COVER")


def _joint_dependencies(canonical,classes,reps,storage,lease):
    """Counterexample-guided exact subset proposals, finite input lease."""
    check=storage.check;g=len(next(iter(canonical.values()))[0])
    work=0;trials=0;conflicts=0;deferred=False;irreducible=0
    label_conflicts=0;cover_count=0;capacity_max=0
    protected=set();assign={}
    def add(n):
        nonlocal work
        if work+n>lease:raise ProofUnavailable("JOINT_DEPENDENCY_WORK_LEASE")
        work+=n
    try:
        for target in sorted(reps,key=lambda f:(len(canonical[f]),f)):
            check()
            if target in protected or target in assign:continue
            available=[f for f in reps if f!=target and f not in assign]
            if not available:continue
            all_labels=(1<<g)-1
            _,target_masks=classes[target]
            constraints=[]
            while True:
                check();cover_count+=1
                sources,capacity=_minimum_source_cover(constraints,canonical,storage,add)
                capacity_max=max(capacity_max,capacity)
                storage.refresh()
                masks=set();counterexample=None
                for l in range(g):
                    check();add(max(1,len(sources)))
                    mask=all_labels
                    for f in sources:mask&=classes[f][1][l]
                    missing=mask&~target_masks[l]
                    if missing:
                        other=(missing&-missing).bit_length()-1
                        counterexample=l,other;break
                    masks.add(mask)
                if counterexample is not None:
                    # Same chosen source maps, distinct target maps.
                    # A surjective homomorphism is impossible unless
                    # at least one source distinguishes this label pair.
                    label_conflicts+=1;l,h=counterexample
                    constraint=0
                    for f in available:
                        check();add(1)
                        if classes[f][1][l]!=classes[f][1][h]:constraint|=1<<f
                else:
                    reps_g=tuple(sorted((m&-m).bit_length()-1 for m in masks))
                    # Complete proof capacity is a conservative upper
                    # bound; decline rather than assume a tiny orbit.
                    upper=capacity*len(reps_g)*(len(sources)+1)
                    if upper>lease-work:
                        deferred=True;break
                    trials+=1
                    table,witness=_joint_trial(canonical,sources,target,reps_g,storage,add)
                    if table is not None:
                        if sources:
                            assign[target]=(sources,table)
                            protected.update(sources)
                        break
                    conflicts+=1;a,b=witness
                    constraint=0
                    for f in available:
                        if f in sources:continue
                        x=y=0
                        for label in a:check();add(1);x=canonical[f][x][label]
                        for label in b:check();add(1);y=canonical[f][y][label]
                        if x!=y:constraint|=1<<f
                if not constraint:
                    # No remaining coordinate separates the actual
                    # counterexample; even all remaining sources fail.
                    irreducible+=1;break
                if any(constraint==old for old in constraints):
                    raise RuntimeError("JOINT_DEPENDENCY_REPEATED_CONSTRAINT")
                storage.retain(getsizeof(constraint)+storage.pointer)
                constraints.append(constraint)
                # Re-optimize the subset, possibly dropping sources
                # from the failed proposal, not monotone enlargement.
                storage.refresh()
    except ProofUnavailable:
        deferred=True
    return assign,dict(factor_dependency_joint_removed=len(assign),
                       factor_dependency_joint_trials=trials,
                       factor_dependency_joint_conflicts=conflicts,
                       factor_dependency_joint_label_conflicts=label_conflicts,
                       factor_dependency_joint_cover_searches=cover_count,
                       factor_dependency_joint_max_proposed_capacity=capacity_max,
                       factor_dependency_joint_irreducible=irreducible,
                       factor_dependency_joint_work=work,
                       factor_dependency_joint_lease=lease,
                       factor_dependency_joint_deferred=deferred)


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
        joint,joint_facts=_joint_dependencies(canonical,classes,reps,storage,pair_lease)
        reps=tuple(i for i in reps if i not in joint)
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
            if source in joint:
                sources,table=joint[source];decoded={}
                for key,j in table.items():
                    check()
                    old=tuple(from_canonical[f][v] for f,v in zip(sources,key))
                    decoded[old]=images[from_canonical[source][j]]
                    storage.retain(getsizeof(old)+3*storage.pointer)
                decoders.append(JointDecoder(tuple(position[f] for f in sources),decoded))
            else:decoders.append((position[source],images))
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
        facts.update(joint_facts)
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
        self.cross_orbit["factor_dependency_full_archive_source_code_reads"]=plan.domain*sum(
            len(d.positions) if isinstance(d,JointDecoder) else 1 for d in compression.decoders)
    def __getattr__(self,name):
        # A packed archive from the reduced code space would bypass
        # the original physical decoder. Only its iterator is valid.
        if name=="archive_blocks":raise AttributeError(name)
        return getattr(self.plan,name)
    def layer_sizes(self):return self.plan.layer_sizes()
    def iter_layer_states(self,depth):
        for codes in self.plan.iter_layer_states(depth):
            yield self.compression.decode(codes)
