"""Exact equality of local distance operators, independent of physical rows.

A rooted local renaming preserves private edge sets and every ordered
shared map. This is a distance/state-set equivalence, not a claim about
individual private label aliases or multiplicities.
"""
from collections import Counter, deque
from dataclasses import dataclass
from sys import getsizeof

from .structural_storage import ProofStorageExceeded


@dataclass(frozen=True)
class FactorTypes:
    edges: tuple
    actions: tuple
    root: tuple
    factor_types: tuple
    indices: tuple
    multiplicities: tuple

    @property
    def shared(self):
        return len(self.edges)<len(self.factor_types)


def _unchanged(edges, actions, root):
    n=len(edges)
    return FactorTypes(tuple(edges),tuple(actions),tuple(root),
                       tuple(range(n)),(None,)*n,(1,)*n)


def _canonical(edges, actions, root, storage):
    """Try a cheap rooted renaming; equality of the complete result proves it.

    Shared actions have their fixed global order. Private edges are a set;
    their sorted local order is only a way to propose a renaming. A missed
    isomorphism is safe: no claim of inequivalence is made.
    """
    check=storage.check;n=len(edges)
    # Count retained source-width data before creating canonical arrays.
    storage.fits((n*(len(actions)+4)+sum(map(len,edges)))*storage.pointer)
    order=[0];index={0:0}
    for x in order:
        check()
        for y in (*[m[x] for m in actions],*sorted(set(edges[x]))):
            if y not in index:
                index[y]=len(order);order.append(y)
    # Generic callers may supply an invariant local alphabet larger than
    # the projected orbit. Complete the renaming on all alphabet values.
    for x in range(n):
        if x not in index:
            index[x]=len(order);order.append(x)
    indices=tuple(index[x] for x in range(n))
    private=tuple(tuple(sorted({index[y] for y in edges[x]})) for x in order)
    shared=tuple(tuple(index[m[x]] for x in order) for m in actions)
    costs=tuple(root[x] for x in order)
    signature=(private,shared,costs)
    return indices,signature


def compress_factor_types(edges, actions, root, storage):
    """Reuse identical local min-plus computations; preserve every fiber."""
    dimensions=Counter(map(len,edges))
    if len(dimensions)==len(edges):
        return _unchanged(edges,actions,root)
    try:
        signatures={};groups=[];maps=[];weights=[];indices=[]
        out_edges=[];out_actions=[];out_root=[]
        for i,(local,shared,costs) in enumerate(zip(edges,actions,root,strict=True)):
            storage.check()
            if dimensions[len(local)]==1:
                j=len(groups)
                indices.append(None)
                groups.append(i);weights.append(1);maps.append(j)
                out_edges.append(local);out_actions.append(shared);out_root.append(costs)
                continue
            mapping,signature=_canonical(local,shared,costs,storage)
            storage.retain(getsizeof(mapping)+getsizeof(signature)+storage.pointer)
            existing=signatures.get(signature)
            if existing is not None:
                maps.append(existing);weights[existing]+=1;indices.append(mapping)
                continue
            j=len(groups);groups.append(i);weights.append(1);maps.append(j);indices.append(mapping)
            a,b,c=signature
            storage.retain(getsizeof(a)+sum(map(getsizeof,a))+
                           getsizeof(b)+sum(map(getsizeof,b))+getsizeof(c)+4*storage.pointer)
            signatures[signature]=j
            out_edges.append(a);out_actions.append(b);out_root.append(c)
        if len(groups)==len(edges):
            return _unchanged(edges,actions,root)
        return FactorTypes(tuple(out_edges),tuple(out_actions),tuple(out_root),
                           tuple(maps),tuple(indices),tuple(weights))
    except (ProofStorageExceeded,MemoryError):
        # The original transition tables are still the general route.
        return _unchanged(edges,actions,root)
