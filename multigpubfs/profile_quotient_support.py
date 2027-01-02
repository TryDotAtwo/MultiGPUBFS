"""Exact weighted union of rooted profile supports in a factor quotient."""
from math import comb, inf
from sys import getsizeof

from .structural_storage import ProofStorageExceeded


def quotient_support_count(profiles,types,storage,lease):
    """Count quotient vertices and all outgoing applications without BFS.

    A type-local occupancy vector with positive support A fits shared
    word w iff A is contained in w's finite local support. Its number
    of distinct count assignments is C(m-1, |A|-1). Intersect feasible
    shared-word masks across types; discard a zero intersection.
    The same DP counts the sum of occupied private outdegrees and
    physical tuples with exactly this support (surjections).
    """
    if not profiles:return None
    full=(1<<len(profiles))-1
    work=0
    def step(amount=1):
        nonlocal work
        storage.check()
        work+=amount
        if work>lease:raise _LeaseExhausted
    def accumulate(dst,key,*values):
        prior=dst.get(key)
        if prior is None:
            storage.retain(getsizeof(key)+sum(map(getsizeof,values))+
                           (len(values)+2)*storage.pointer)
            dst[key]=values
        else:
            result=tuple(a+b for a,b in zip(prior,values,strict=True))
            storage.retain(max(0,sum(map(getsizeof,result))-sum(map(getsizeof,prior))))
            dst[key]=result
    try:
        total={full:(1,0,1)}
        for f,m in enumerate(types.multiplicities):
            # DP over occupied local support subsets. Equal feasibility
            # masks and cardinalities coalesce, including across different
            # actual local states. No enumeration of count vectors.
            bank={(full,0):(1,0)}
            for s,edges in enumerate(types.edges[f]):
                step(len(profiles))
                mask=sum(1<<i for i,p in enumerate(profiles) if p[f][s]!=inf)
                degree=len(set(edges)-{s})
                following={}
                for (bits,k),(count,arcs) in bank.items():
                    step()
                    accumulate(following,(bits,k),count,arcs)
                    both=bits&mask
                    if both and k<m:
                        accumulate(following,(both,k+1),count,arcs+count*degree)
                bank=following
            local={};weights={}
            for (mask,k),(count,arcs) in bank.items():
                step()
                if not k:continue
                prior=weights.get(k)
                if prior is None:
                    # Occupancy counts and ordered physical assignments
                    # with exactly the same occupied value subset.
                    w=comb(m-1,k-1)
                    surjections=0
                    for j in range(k+1):
                        step()
                        surjections+=(-1 if j&1 else 1)*comb(k,j)*pow(k-j,m)
                    storage.retain(getsizeof(w)+getsizeof(surjections)+3*storage.pointer)
                    weights[k]=(w,surjections)
                else:w,surjections=prior
                accumulate(local,mask,count*w,arcs*w,count*surjections)
            following={}
            for a,(ca,da,pa) in total.items():
                for b,(cb,db,pb) in local.items():
                    step()
                    mask=a&b
                    if mask:accumulate(following,mask,ca*cb,da*cb+db*ca,pa*pb)
            total=following
            storage.refresh()
        count=sum(v[0] for v in total.values())
        private=sum(v[1] for v in total.values())
        physical=sum(v[2] for v in total.values())
        shared=len(set(zip(*types.actions)))
        return dict(representatives=count,transitions=private+count*shared,
                    physical_reachable=physical,support_work=work,support_classes=len(total))
    except (_LeaseExhausted,ProofStorageExceeded,MemoryError):
        storage.refresh()
        return None


class _LeaseExhausted(Exception):pass
