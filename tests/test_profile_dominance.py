from collections import deque
from itertools import product
from math import inf
import random

from multigpubfs.coupled_layers import _close, _profile_product
from multigpubfs.structural_storage import ProofStorage


def controls(seed, count=200):
    rng=random.Random(seed)
    for case in range(count):
        dims=[2+rng.randrange(2) for _ in range(2+case%2)]
        private=[tuple(tuple(rng.randrange(n) for _ in range(n))
                       for _ in range(rng.randrange(3))) for n in dims]
        shared=[tuple(tuple(rng.randrange(n) for _ in range(n))
                      for n in dims) for _ in range(1+case%3)]
        yield dims,private,shared


def build(dims,private,shared):
    rows=[[(i,) for i in range(n)] for n in dims]
    edges=[tuple(tuple(m[j] for m in p) for j in range(n))
           for n,p in zip(dims,private)]
    actions=[tuple(m[i] for m in shared) for i in range(len(dims))]
    root=tuple(_close([0]+[inf]*(n-1),e,lambda:None)
               for n,e in zip(dims,edges))
    return rows,edges,actions,root


def reference(dims,private,shared):
    d={(0,)*len(dims):0};q=deque(d)
    while q:
        v=q.popleft()
        out=[tuple(m[x] for m,x in zip(s,v)) for s in shared]
        for i,p in enumerate(private):
            out.extend(v[:i]+(m[v[i]],)+v[i+1:] for m in p)
        for w in out:
            if w not in d:d[w]=d[v]+1;q.append(w)
    return d


def test_general_shared_profile_pruning_preserves_all_distances_and_states():
    pruned=0
    for dims,private,shared in controls(20270102):
        rows,edges,actions,root=build(dims,private,shared)
        plan=_profile_product((0,)*len(dims),[(i,) for i in range(len(dims))],
            rows,edges,actions,root,ProofStorage(None),len(shared),allow_quotient=False)
        d=reference(dims,private,shared)
        assert plan.layer_sizes()==tuple(sum(v==i for v in d.values()) for i in range(max(d.values())+1))
        for depth in range(len(plan.layer_sizes())):
            actual=list(plan.iter_layer_states(depth))
            expected={x for x,k in d.items() if k==depth}
            assert len(actual)==len(expected) and set(actual)==expected
        pruned+=plan.profile_dominance_pruned
    assert pruned


def test_optional_index_memory_fallback_preserves_answer(monkeypatch):
    from multigpubfs.coupled_layers import _ProfileDominance
    from multigpubfs.structural_storage import ProofStorageExceeded
    monkeypatch.setattr(_ProfileDominance,"signature",lambda *_:(_ for _ in ()).throw(ProofStorageExceeded()))
    dims,private,shared=list(controls(20270102))[143]
    rows,edges,actions,root=build(dims,private,shared)
    plan=_profile_product((0,)*len(dims),[(i,) for i in range(len(dims))],
        rows,edges,actions,root,ProofStorage(None),len(shared),allow_quotient=False)
    d=reference(dims,private,shared)
    assert plan.layer_sizes()==tuple(sum(v==i for v in d.values()) for i in range(max(d.values())+1))
