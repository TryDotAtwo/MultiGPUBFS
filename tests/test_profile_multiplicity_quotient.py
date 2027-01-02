from collections import Counter
from itertools import product
from math import inf
from random import Random

from multigpubfs.profile_factor_types import compress_factor_types,FactorTypes
from multigpubfs.profile_multiplicity_quotient import MultiplicitySearch,MultiplicityRace
from multigpubfs.profile_quotient_support import quotient_support_count
from multigpubfs.structural_storage import ProofStorage,ProofStorageExceeded
from multigpubfs.coupled_layers import _profile_product
from test_profile_dominance import controls,build,reference


def test_exact_multiplicity_search_lifts_all_states_on_arbitrary_directed_actions():
    for d,p,s in controls(20270102):
        d=d*2;p=p*2;s=[m*2 for m in s]
        rows,edges,actions,root=build(d,p,s);storage=ProofStorage(None)
        types=compress_factor_types(edges,actions,root,storage)
        assert types.shared
        q=MultiplicitySearch((0,)*len(d),[(i,) for i in range(len(d))],rows,types,storage)
        while not q.done:q.step()
        plan=q.result();oracle=reference(d,p,s)
        assert plan.domain==len(oracle)
        for depth,sz in enumerate(plan.sizes):
            actual=list(plan.iter_layer_states(depth));expected={x for x,k in oracle.items() if k==depth}
            assert sz==len(expected)==len(actual) and set(actual)==expected


def test_exact_support_counter_and_outdegrees_against_independent_occupancies():
    rng=Random(20270103)
    for case in range(400):
        dims=[2+rng.randrange(3) for _ in range(1+case%3)]
        mult=[1+rng.randrange(4) for _ in dims]
        edges=tuple(tuple(tuple(rng.randrange(n) for _ in range(1+case%3))
                      for _ in range(n)) for n in dims)
        actions=tuple(tuple(tuple(rng.randrange(n) for _ in range(n))
                        for _ in range(1+case%2)) for n in dims)
        types=FactorTypes(edges,actions,tuple((0,)+(inf,)*(n-1) for n in dims),
             tuple(f for f,m in enumerate(mult) for _ in range(m)),
             (None,)*sum(mult),tuple(mult))
        profiles=[]
        for _ in range(1+case%5):
            rows=[]
            for n in dims:
                row=[inf if rng.randrange(3)==0 else rng.randrange(8) for _ in range(n)]
                row[rng.randrange(n)]=0;rows.append(tuple(row))
            profiles.append(tuple(rows))
        count=quotient_support_count(profiles,types,ProofStorage(None),100000)
        local=[set(tuple(sorted(Counter(x).items())) for x in product(range(n),repeat=m))
               for n,m in zip(dims,mult)]
        reps=apps=0
        for hist in product(*local):
            if not any(all(all(p[f][i]!=inf for i,_ in row)
                       for f,row in enumerate(hist)) for p in profiles):continue
            reps+=1
            apps+=len(set(zip(*actions)))+sum(len(set(edges[f][i])-{i})
               for f,row in enumerate(hist) for i,_ in row)
        assert (count["representatives"],count["transitions"])==(reps,apps)
        assert quotient_support_count(profiles,types,ProofStorage(None),0) is None


def test_profile_support_proof_matches_complete_quotient_actual_closure(monkeypatch):
    d,p,s=list(controls(20270102))[143];d=d*4;p=p*4;s=[m*4 for m in s]
    rows,edges,actions,root=build(d,p,s);seen=[]
    def capture(self,profiles,advances):
        seen.append(quotient_support_count(tuple(profiles),self.args[3],self.args[-1],100000))
    monkeypatch.setattr(MultiplicityRace,"certify",capture)
    plan=_profile_product((0,)*len(d),[(i,) for i in range(len(d))],rows,edges,actions,root,
                          ProofStorage(None),len(s),allow_quotient=False)
    assert plan.domain==7857
    assert seen[0]["representatives"]==300 and seen[0]["transitions"]==1670


def test_quotient_refusal_preserves_profile_result(monkeypatch):
    def no_memory(self):raise ProofStorageExceeded()
    monkeypatch.setattr(MultiplicitySearch,"step",no_memory)
    d,p,s=list(controls(20270102))[143];d=d*2;p=p*2;s=[m*2 for m in s]
    rows,edges,actions,root=build(d,p,s)
    plan=_profile_product((0,)*len(d),[(i,) for i in range(len(d))],rows,edges,actions,root,
                          ProofStorage(None),len(s))
    assert not plan.profile_quotient["selected"]
    dist=reference(d,p,s)
    assert plan.sizes==tuple(sum(v==i for v in dist.values()) for i in range(max(dist.values())+1))


def test_profile_retries_after_concurrent_quotient_memory_pressure(monkeypatch):
    from multigpubfs import coupled_layers
    d,p,s=list(controls(20270102))[143];d=d*2;p=p*2;s=[m*2 for m in s]
    rows,edges,actions,root=build(d,p,s)
    original=coupled_layers._normalized
    state={"started":False,"refused":False}
    def service(self,*_args):
        if self.enabled and self.search is None:
            self.search=MultiplicitySearch(*self.args);self.search.step()
            state["started"]=True
        return None
    def normalize(values):
        if state["started"] and not state["refused"]:
            state["refused"]=True
            raise ProofStorageExceeded()
        return original(values)
    monkeypatch.setattr(MultiplicityRace,"service",service)
    monkeypatch.setattr(coupled_layers,"_normalized",normalize)
    plan=_profile_product((0,)*len(d),[(i,) for i in range(len(d))],rows,edges,actions,root,
                          ProofStorage(None),len(s))
    assert state=={"started":True,"refused":True}
    assert plan.profile_quotient["decision"]=="PROFILE_RETRY_AFTER_QUOTIENT_MEMORY"
    dist=reference(d,p,s)
    assert plan.sizes==tuple(sum(v==i for v in dist.values()) for i in range(max(dist.values())+1))
