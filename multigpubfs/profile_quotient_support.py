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
    The same DP counts the sum of occupied private outdegrees.
    """
    if not profiles:return None
    full=(1<<len(profiles))-1
    work=0
    def step(amount=1):
        nonlocal work
        storage.check()
        work+=amount
        if work>lease:raise _LeaseExhausted
    def accumulate(dst,key,a,b):
        if key not in dst:
            storage.retain(getsizeof(key)+getsizeof(a)+getsizeof(b)+
                           4*storage.pointer)
            dst[key]=(a,b)
        else:
            x,y=dst[key];u,v=x+a,y+b
            storage.retain(max(0,getsizeof(u)+getsizeof(v)-getsizeof(x)-getsizeof(y)))
            dst[key]=u,v
    try:
        total={full:(1,0)}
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
            local={}
            for (mask,k),(count,arcs) in bank.items():
                step()
                if not k:continue
                w=comb(m-1,k-1)
                accumulate(local,mask,count*w,arcs*w)
            following={}
            for a,(ca,da) in total.items():
                for b,(cb,db) in local.items():
                    step()
                    mask=a&b
                    if mask:accumulate(following,mask,ca*cb,da*cb+db*ca)
            total=following
            storage.refresh()
        count=sum(v[0] for v in total.values())
        private=sum(v[1] for v in total.values())
        shared=len(set(zip(*types.actions)))
        return dict(representatives=count,transitions=private+count*shared,
                    support_work=work,support_classes=len(total))
    except (_LeaseExhausted,ProofStorageExceeded,MemoryError):
        storage.refresh()
        return None


class _LeaseExhausted(Exception):pass
