"""Exact intrinsic Cartesian quotients of a rooted finite permutation action.

Principal invariant equivalences, their joins, and intersections of
root blocks. Transitivity makes a congruence uniquely determined by
its root block and all its classes equicardinal. A family is a full
Cartesian coordinate iff its quotient sizes multiply to the domain
and the intersection of its root blocks is a singleton.
"""
from dataclasses import dataclass
from heapq import heappush,heappop
from sys import getsizeof
from .structural_storage import ProofUnavailable


@dataclass(frozen=True)
class IntrinsicQuotients:
    partitions: tuple
    radices: tuple
    lookup: dict
    moves: tuple
    facts: dict
    source_moves: tuple

    def encode(self,value):
        return tuple(p[value] for p in self.partitions)

    def decode(self,codes):
        return self.lookup.get(tuple(codes))


def _canonical(parent,find,n,add):
    ids={};part=[]
    for x in range(n):
        add(1);r=find(x)
        if r not in ids:ids[r]=len(ids)
        part.append(ids[r])
    return tuple(part),len(ids)


def _union_find(n,add):
    parent=list(range(n));size=[1]*n
    def find(x):
        while True:
            add(1);p=parent[x]
            if p==x:return x
            parent[x]=parent[p];x=parent[x]
    def union(x,y):
        a,b=find(x),find(y)
        if a==b:return False
        if size[a]<size[b]:a,b=b,a
        parent[b]=a;size[a]+=size[b]
        return True
    return parent,find,union


def _principal(seed,maps,n,storage,add):
    storage.fits(2*storage.tuple_bytes(n)+n*getsizeof(n))
    parent,find,union=_union_find(n,add)
    todo=[(0,seed)];pos=0
    while pos<len(todo):
        storage.check();x,y=todo[pos];pos+=1
        if not union(x,y):continue
        for m in maps:
            add(2);storage.retain(storage.tuple_bytes(2)+storage.pointer)
            todo.append((m[x],m[y]))
    return _canonical(parent,find,n,add)


def _join(a,b,n,storage,add):
    # A join of already invariant equivalences is invariant: the
    # transitive closure of their union needs no further map probes.
    storage.fits(2*storage.tuple_bytes(n)+n*getsizeof(n))
    parent,find,union=_union_find(n,add)
    for part in (a,b):
        reps={}
        for x,v in enumerate(part):
            add(1)
            if v in reps:union(x,reps[v])
            else:reps[v]=x
    return _canonical(parent,find,n,add)


def _prime_sum(n,add):
    value=n;total=0;d=2
    while d*d<=value:
        add(1)
        if value%d==0:total+=d;value//=d
        else:d+=1
    return total+(value if value>1 else 0)


def decompose_local_maps(moves,storage,*,lease,receipt=None):
    """Offer a smaller exact full-product chart, otherwise retain onehot.

    The work lease is in actual local map/partition reads. Exhaustion
    never proves indecomposability; the best complete acquired chart
    remains admissible. Every original label is kept.
    """
    check=storage.check;moves=tuple(moves)
    if not moves:return None
    n=len(moves[0]);work=0;reserved=0
    if n<=1:return None
    deferred=False;principals=0;joins=0;dp_trials=0
    catalogue=[];seen={};queue=[];join_seen=set()
    full_mask=(1<<n)-1
    # Current intersection root block -> best acquired width and IDs.
    dp={full_mask:(0,())};best=(n,())
    def add(k):
        nonlocal work
        check()
        if work+k+reserved>lease:raise ProofUnavailable("INTRINSIC_QUOTIENT_WORK_LEASE")
        work+=k
    def retain_partition(part):
        storage.retain(getsizeof(part)+3*storage.pointer)
    def register(part,q):
        nonlocal best,dp_trials,reserved
        if not 1<q<n:return
        mask=0
        for x,c in enumerate(part):
            add(1)
            if c==0:mask|=1<<x
        if mask in seen:return
        if n%q or mask.bit_count()!=n//q:raise RuntimeError("INTRINSIC_NONUNIFORM_CLASSES")
        i=len(catalogue);retain_partition(part)
        catalogue.append((part,q,mask));seen[mask]=i
        # Exact dynamic programming over acquired congruences. Root
        # block intersection determines the whole joint partition.
        storage.fits(len(dp)*(storage.tuple_bytes(2)+storage.pointer))
        for prior,(cost,path) in tuple(dp.items()):
            add(1);dp_trials+=1
            if cost+q>=best[0]:continue
            both=prior&mask;size=prior.bit_count()
            if not both or both.bit_count()*q!=size:continue
            # Full Cartesian independence with every selected factor.
            value=(cost+q,path+(i,));old=dp.get(both)
            if old is None or value[0]<old[0]:
                storage.retain(getsizeof(both)+getsizeof(value)+storage.tuple_bytes(len(value[1]))+3*storage.pointer)
                if both==1:
                    # Preserve exact final materialization room before
                    # spending on any further optional lattice search.
                    final=n*len(value[1])*(1+3*len(moves))+len(moves)*value[0]
                    if work+final<=lease:
                        dp[both]=value;best=value;reserved=final
                else:dp[both]=value
        for j in range(i):
            add(1);other=catalogue[j]
            # Comparable equivalences have a known join already.
            common=mask&other[2]
            if common==mask or common==other[2]:continue
            storage.retain(storage.tuple_bytes(3)+storage.pointer)
            heappush(queue,(min(q,other[1]),j,i))
    try:
        distinct=tuple(dict.fromkeys(moves))
        for m in distinct:
            add(len(m));storage.fits(n*storage.pointer*2)
            if len(m)!=n or len(set(m))!=n or any(not 0<=v<n for v in m):return None
        storage.fits(n*(getsizeof(n)+4*storage.pointer))
        reached={0};todo=[0]
        for x in todo:
            for m in distinct:
                add(1);y=m[x]
                if y not in reached:reached.add(y);todo.append(y)
        if len(reached)!=n:return None
        lower=_prime_sum(n,add)
        if lower>=n:return None
        root_images=tuple(dict.fromkeys(m[0] for m in distinct if m[0]))
        root_set=set(root_images)
        seeds=(x for x in range(1,n) if x not in root_set)
        # First actual generator images, then closure of joins, then
        # other witnessed local states if the acquired lattice is
        # insufficient. No sampled agreement is a certificate.
        for x in root_images:
            check();principals+=1;register(*_principal(x,distinct,n,storage,add))
            if best[0]==lower:break
        while best[0]>lower:
            check()
            if queue:
                _,i,j=heappop(queue)
                if (i,j) in join_seen:continue
                join_seen.add((i,j));joins+=1
                register(*_join(catalogue[i][0],catalogue[j][0],n,storage,add))
            else:
                x=next(seeds,None)
                if x is None:break
                principals+=1;register(*_principal(x,distinct,n,storage,add))
            storage.refresh()
    except (ProofUnavailable,MemoryError):deferred=True
    finally:
        if receipt is not None:receipt.update(work=work,deferred=deferred)
    if not best[1]:return None
    # Mandatory final materialization is also bounded by the actual
    # input map geometry; no partial quotient tables are published.
    try:
        acquisition_work=work;reserved=0
        parts=tuple(catalogue[i][0] for i in best[1]);radices=tuple(catalogue[i][1] for i in best[1])
        # The selection certificate is exact; explicitly bind every
        # original labelled transition and all physical decoder slots.
        lookup={};local=[]
        for x in range(n):
            check();add(len(parts));code=tuple(p[x] for p in parts)
            if code in lookup:raise RuntimeError("INTRINSIC_JOIN_NOT_INJECTIVE")
            storage.retain(getsizeof(code)+getsizeof(x)+4*storage.pointer);lookup[code]=x
        for m in moves:
            check();maps=[]
            for p,q in zip(parts,radices):
                table=[None]*q
                for x,y in enumerate(m):
                    add(3);a,b=p[x],p[y]
                    if table[a] is None:table[a]=b
                    elif table[a]!=b:raise RuntimeError("INTRINSIC_CONGRUENCE_TRANSITION")
                add(q)
                if len(set(table))!=q:raise RuntimeError("INTRINSIC_QUOTIENT_NONBIJECTIVE")
                storage.retain(storage.tuple_bytes(q));maps.append(tuple(table))
            local.append(tuple(maps))
        from math import prod
        if prod(radices)!=n:raise RuntimeError("INTRINSIC_CARTESIAN_COUNT")
        final_reads=work-acquisition_work
        return IntrinsicQuotients(parts,radices,lookup,tuple(local),dict(
            original_domain=n,radices=radices,original_width=n,coordinate_width=sum(radices),
            proof_work=work,proof_lease=lease,acquisition_work=acquisition_work,final_materialization_reads=final_reads,
            principal_trials=principals,join_trials=joins,acquired_congruences=len(catalogue),
            selection_trials=dp_trials,deferred=deferred,arithmetic_lower_bound=locals().get("lower",n)),moves)
    except (ProofUnavailable,MemoryError):return None
    finally:
        if receipt is not None:receipt.update(work=work,deferred=deferred)
