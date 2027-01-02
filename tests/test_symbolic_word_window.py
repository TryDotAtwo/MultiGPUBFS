from collections import defaultdict
from itertools import permutations,product
from random import Random
from time import perf_counter
from multigpubfs import GraphDefinition,open_session
from multigpubfs.symbolic_word_window import _Weights,SymbolicWordWindow,compile_symbolic_word_window
from multigpubfs.structural_storage import ProofStorage
from test_symbolic_nearest import _nonabelian
from test_symbolic_joined_layers import _noncommuting_resets
from test_factor_word_window import _word_sets


def test_weighted_pullback_arbitrary_total_maps_and_aliases():
    rng=Random(228)
    for _ in range(60):
        sizes=tuple(rng.randrange(2,5) for _ in range(rng.randrange(2,5)))
        rows=[tuple((i,) for i in range(n)) for n in sizes]
        moves=tuple(tuple(tuple(rng.randrange(n) for _ in range(n)) for n in sizes)
                    for _ in range(rng.randrange(2,5)))
        domain=tuple(product(*(range(n) for n in sizes)))
        targets=set(rng.sample(domain,rng.randrange(1,len(domain)+1)))
        aliases=[];next_id=0
        for m in moves:
            copies=rng.randrange(1,4)
            aliases.append(tuple(range(next_id,next_id+copies)));next_id+=copies
        w=_Weights(rows,moves,ProofStorage(None),len(targets))
        # Unit algebra checks deliberately bypass economic admission.
        w.setup=w.limit=float("inf")
        ref=w.indicator(targets);expected={x:int(x in targets) for x in domain}
        for length in range(5):
            assert w.support[ref[1]]==sum(v>0 for v in expected.values())
            assert {x:w.evaluate(ref,x) for x in domain}==expected
            if length<4:
                for action,m in zip(w.label_actions,moves):
                    assert w.volume(ref[1],action)==sum(expected[tuple(a[v] for a,v in zip(m,x))]>0 for x in domain)
                ref=w.step(ref,aliases)
                expected={x:sum(len(a)*expected[tuple(t[v] for t,v in zip(m,x))]
                               for m,a in zip(moves,aliases)) for x in domain}


def test_lazy_words_all_aliases_identity_and_irreversible():
    rows,moves=_noncommuting_resets(3)
    identity=tuple(tuple(range(len(r))) for r in rows)
    moves=moves+(identity,);aliases=((0,1),(2,),(3,4),(5,6))
    root=(0,)*len(rows)
    target=tuple(m[0] for m in moves[0]);bad=(1,0,0)
    eligible=[(0,target,target),(1,root,root),(2,bad,bad)]
    targets={t:i for i,_,t in eligible}
    w=_Weights(rows,moves,ProofStorage(None),len(targets));w.setup=w.limit=float("inf")
    roots=[w.indicator(targets)]
    for d in range(4):roots.append(w.step(roots[-1],aliases))
    expected=_word_sets(moves,aliases,eligible,4)
    total=sum(w.evaluate(r,root) for r in roots)
    plan=SymbolicWordWindow(None,w,tuple(roots),targets,moves,aliases,total,{})
    assert total==sum(map(len,expected.values()))
    for d in range(5):
        got=list(plan.candidates(d,lambda:None))
        assert len(got)==len(set(got)) and set(got)==expected.get(d,set())


def _aggregated_counts(n,maximum,identity_count=0):
    # Independent DP on numbers of flipped bits in each label class
    # and their actual nonabelian common S3 coordinate. No symbolic
    # diagram or endpoint-state materialization is used.
    S=tuple(permutations(range(3)));e=(0,1,2);x=(1,0,2);y=(0,2,1)
    def mul(a,b):return tuple(a[j] for j in b)
    a=(n+1)//2;b=n-a;target=e
    for g in range(n):target=mul(x if g%2==0 else y,target)
    dp={(0,0,e):1};hist={}
    for length in range(maximum+1):
        v=dp.get((a,b,target),0)
        if v:hist[length]=v
        nxt=defaultdict(int)
        for (i,j,p),v in dp.items():
            if i<a:nxt[i+1,j,mul(x,p)]+=v*(a-i)
            if i:nxt[i-1,j,mul(x,p)]+=v*i
            if j<b:nxt[i,j+1,mul(y,p)]+=v*(b-j)
            if j:nxt[i,j-1,mul(y,p)]+=v*j
            if identity_count:nxt[i,j,p]+=v*identity_count
        dp=nxt
    return hist


def test_public_noncommuting_weighted_window_and_exact_count(tmp_path):
    n=14;rows,moves=_nonabelian(n);w=len(rows[0])
    base=[[f*w+v for f,m in enumerate(move) for v in m] for move in moves]
    g=GraphDefinition.permutation(base+[list(range(n*w))]*2,list(range(n*w)))
    t=g.start
    for label in range(n):t=g.successor(t,label)
    expected=_aggregated_counts(n,n+2,2)
    start=perf_counter()
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.solve(g,targets=[t],goal_mode="window",extra_steps=2,max_paths=5)
    assert r.report["backend"]=="analytic_symbolic_product_window"
    assert r.report["d_min"]==n
    assert r.report["symbolic_word_retained_nodes"]<r.report["symbolic_word_nodes"]
    # The physical permutation uses right composition on position
    # arrays and the independent local model uses left. Reversal of
    # each word is a bijection of words respecting multiplicities.
    assert r.report["exact_window_word_count"]==sum(expected.values())
    assert r.report["commuting_window_lengths"]==[{"length":d,"count":v} for d,v in sorted(expected.items())]
    words=list(r.iter_paths())
    assert len(words)==5 and len({tuple(w["generator_ids"]) for w in words})==5
    for word in words:
        state=g.start
        for label in word["generator_ids"]:state=g.successor(state,label)
        assert state==t
    print("symbolic public window",3*2**n,sum(expected.values()),perf_counter()-start,
          {k:v for k,v in r.report.items() if k.startswith("symbolic_word")})


def test_irreversible_weighted_window_actual_exact_counts():
    n=16;rows,moves=_noncommuting_resets(n);labels=tuple(range(n))
    root=(0,)*n;t=root
    for m in moves:t=tuple(a[x] for a,x in zip(m,t))
    p=compile_symbolic_word_window(rows,moves,labels,tuple((g,) for g in labels),(),[(0,t,t)],{},2,ProofStorage(None))
    assert p is not None and p.proof.witness[0]==n
    # Last action's reset type must be the desired common coordinate.
    # At length n every private flip is used once. At n+2, exactly
    # one label occurs three times and all others once.
    from math import factorial
    b=n//2
    shortest=b*factorial(n-1)
    longer=(b*(3+(b-1))*factorial(n+1)//6 + (n-b)*b*factorial(n+1)//6)
    assert p.facts["commuting_window_lengths"]==[{"length":n,"count":shortest},{"length":n+2,"count":longer}]
    print("irreversible symbolic window",p.exact_count,p.facts)


def test_backward_support_fixed_point_and_nearest_fallback(monkeypatch):
    from multigpubfs.symbolic_word_window import _backward_single
    rows,moves=_nonabelian(14);labels=tuple(range(len(moves)));aliases=tuple((g,) for g in labels)
    root=(0,)*len(rows);t=root
    for m in moves:t=tuple(a[x] for a,x in zip(m,t))
    # Simulate an optional forward lease refusal without claiming that
    # the actual graph would necessarily refuse that proposal.
    monkeypatch.setattr("multigpubfs.symbolic_joined_layers.symbolic_nearest",lambda *a:None)
    p=compile_symbolic_word_window(rows,moves,labels,aliases,(),[(0,t,t)],{},2,ProofStorage(None))
    assert p is not None and p.proof.witness[0]==len(rows)
    assert p.proof.facts["commuting_path_method"]=="symbolic_backward_weighted_nearest"
    assert p.exact_count==sum(_aggregated_counts(len(rows),len(rows)+2).values())
    # Actual finite support fixed point with no target at root.
    rows=[((0,),(1,))]*2;moves=(((1,0),(1,0)),)
    w=_Weights(rows,moves,ProofStorage(None),1,retain_support=True)
    w.setup=w.limit=float("inf")
    roots=[w.indicator([(0,1)])]
    assert _backward_single(w,roots,moves,((0,),),(0,1),ProofStorage(None)) is None
