from math import inf
from itertools import product
from random import Random

from multigpubfs.profile_factor_types import compress_factor_types, _unchanged
from multigpubfs.profile_suffix_envelope import SuffixEnvelope
from multigpubfs.structural_storage import ProofStorage, ProofStorageExceeded
from multigpubfs.coupled_layers import _profile_product
from test_profile_dominance import build, reference, controls


def test_rooted_local_renaming_and_private_edge_aliases():
    # Shared label cycle certifies a unique rooted order. A different
    # physical state numbering and duplicated private edges are irrelevant
    # for distances, but the iterator must lift each separate physical row.
    n=3;perm=(0,2,1)
    a=(1,2,0);m=(0,0,1)
    def rename(move):
        out=[None]*n
        for x,y in enumerate(move):out[perm[x]]=perm[y]
        return tuple(out)
    dims=[3,3]
    private=[(m,), (rename(m),rename(m))]
    shared=[(a,rename(a))]
    rows,edges,actions,root=build(dims,private,shared)
    typ=compress_factor_types(edges,actions,root,ProofStorage(None))
    assert typ.factor_types==(0,0) and typ.multiplicities==(2,)
    assert typ.indices[0]!=typ.indices[1]
    plan=_profile_product((0,0),[(0,),(1,)],rows,edges,actions,root,ProofStorage(None),1,allow_quotient=False)
    d=reference(dims,private,shared)
    assert plan.profile_factor_types==1
    for depth in range(len(plan.sizes)):
        assert set(plan.iter_layer_states(depth))=={x for x,k in d.items() if k==depth}
    # Different ordered shared maps must not be merged by local size.
    other=compress_factor_types(edges,(actions[0],((0,1,2),)),root,ProofStorage(None))
    assert not other.shared


def test_suffix_interval_removal_preserves_minimum_for_every_suffix():
    rng=Random(79211);removed=0
    for case in range(400):
        dims=[2+rng.randrange(2) for _ in range(2+case%3)]
        width=2+case%5
        profiles=[]
        for w in range(width):
            rows=[]
            for n in dims:
                row=[inf if rng.randrange(3)==0 else rng.randrange(6) for _ in range(n)]
                row[rng.randrange(n)]=0
                rows.append(tuple(row))
            profiles.append(tuple(rows))
        types=_unchanged([tuple(() for _ in range(n)) for n in dims],
                         [() for _ in dims],[tuple(0 for _ in range(n)) for n in dims])
        s=SuffixEnvelope(profiles,types,ProofStorage(None))
        for at in range(len(dims)):
            s.advance(at)
            for _ in range(5):
                values=tuple(inf if rng.randrange(4)==0 else rng.randrange(12) for _ in range(width))
                pruned=s.prune(values)
                for x in product(*(range(n) for n in dims[at+1:])):
                    tail=[sum(p[i][v] for i,v in enumerate(x,at+1)) for p in profiles]
                    assert min(a+b for a,b in zip(values,tail))==min(a+b for a,b in zip(pruned,tail))
        removed+=s.removed
    assert removed


def test_type_and_envelope_disabled_on_storage_refusal(monkeypatch):
    from multigpubfs import profile_factor_types
    from multigpubfs import profile_suffix_envelope
    def unavailable(*_):raise ProofStorageExceeded()
    monkeypatch.setattr(profile_factor_types,"_canonical",unavailable)
    monkeypatch.setattr(profile_suffix_envelope.SuffixEnvelope,"_groups",unavailable)
    d,p,s=list(controls(20270102))[143];d=d*2;p=p*2;s=[m*2 for m in s]
    rows,edges,actions,root=build(d,p,s)
    plan=_profile_product((0,)*len(d),[(i,) for i in range(len(d))],
                          rows,edges,actions,root,ProofStorage(None),len(s),allow_quotient=False)
    dist=reference(d,p,s)
    assert plan.profile_factor_types==len(d)
    assert plan.sizes==tuple(sum(v==i for v in dist.values()) for i in range(max(dist.values())+1))
