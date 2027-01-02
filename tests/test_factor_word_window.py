from collections import defaultdict
from itertools import product
from math import comb,prod
from random import Random
from time import perf_counter

from multigpubfs import GraphDefinition,open_session
from multigpubfs.commuting_window import compile_commuting_window
from multigpubfs.factor_word_window import compile_factor_word_window
from multigpubfs.structural_storage import ProofStorage,ProofUnavailable
from test_commuting_split import _shared_groups
from test_rectangle_nearest import _prime_cycle_resets


def _word_sets(moves,aliases,eligible,maximum):
    labels={g:moves[i] for i,aa in enumerate(aliases) for g in aa}
    root=(0,)*len(moves[0])
    target_ids={codes:i for i,_,codes in eligible}
    sets={}
    for length in range(maximum+1):
        words=set()
        for w in product(labels,repeat=length):
            x=root
            for g in w:x=tuple(m[v] for m,v in zip(labels[g],x))
            if x in target_ids:words.add((w,target_ids[x]))
        if words:sets[length]=words
    return sets


def test_rectangular_words_random_multiplicity_and_overlap():
    rng=Random(277)
    admitted=refused=0
    for _ in range(60):
        sizes=(rng.randrange(3,7),rng.randrange(3,7),rng.randrange(3,6))
        rows=[tuple(range(n)) for n in sizes]
        moves=tuple(tuple(tuple(rng.randrange(n) for _ in range(n)) for n in sizes)
                    for _ in range(3))
        identity=tuple(tuple(range(n)) for n in sizes)
        aliases=((0,1),(2,),(3,4))
        root=(0,)*len(sizes)
        generated=tuple(m[0] for m in moves[0])
        extra=rng.randrange(1,5)
        codes=list(dict.fromkeys([root,generated,tuple(rng.randrange(n) for n in sizes)]))
        eligible=[(i,t,t) for i,t in enumerate(codes)]
        try:
            p=compile_factor_word_window(rows,moves,(0,2,3),aliases,(5,),
                                         ("rectangle",(),()),eligible,{},extra,ProofStorage(None))
        except ProofUnavailable:
            refused+=1;continue
        expected=_word_sets(moves+(identity,),aliases+((5,),),eligible,extra)
        assert p.proof.witness[0]==0
        assert p.exact_count==sum(map(len,expected.values()))
        for length in range(extra+1):
            got=list(p.candidates(length,lambda:None))
            assert len(got)==len(set(got)) and set(got)==expected.get(length,set())
        admitted+=1
    print("rectangular multiplicity controls",admitted,"admitted",refused,"refused")
    assert admitted>=20


def _permutation_brute(g,targets,maximum):
    ids={t:i for i,t in enumerate(targets)}
    moves=g.action["generators"]
    rows={}
    for length in range(maximum+1):
        words=set()
        for w in product(range(len(moves)),repeat=length):
            x=tuple(g.start)
            for label in w:x=tuple(x[j] for j in moves[label])
            if x in ids:words.add((w,ids[x]))
        if words:rows[length]=words
    return rows


def test_split_window_aliases_and_identity_and_targets():
    g0=_shared_groups(2);moves=g0.action["generators"]
    identity=list(range(len(g0.start)))
    g=GraphDefinition.permutation([identity,moves[0],moves[0]]+moves[1:],g0.start)
    targets=[tuple(g.start),tuple(g.successor(g.start,1)),tuple(g.successor(g.start,4))]
    p=compile_commuting_window(g,list(enumerate(targets)),3)
    assert p is not None and p.backend=="analytic_commuting_split_window"
    expected=_permutation_brute(g,targets,3)
    assert p.exact_count==sum(map(len,expected.values()))
    for length in range(4):
        got=list(p.candidates(length,lambda:None))
        assert len(got)==len(set(got)) and set(got)==expected.get(length,set())


def test_large_rectangular_window_public_and_count(tmp_path):
    primes=(7,11,13,17,19,23,29,31)
    g0,t=_prime_cycle_resets(primes)
    n=len(g0.start);I=[int(i==j) for i in range(n) for j in range(n)]
    gs=[(a["matrix"],a["modulo"]) for a in g0.action["generators"]]
    g=GraphDefinition.matrix(n,1,[gs[0],gs[0],gs[1],(I,2),(I,2)],g0.start)
    # Independent exact count directly on the tuple of physical phase
    # values, including all original aliases and loops.
    root=(0,)*len(primes);target=tuple(p-1 for p in primes)
    counts={root:1};hist={}
    extra=10;maximum=5+extra
    for d in range(1,maximum+1):
        after=defaultdict(int)
        for x,c in counts.items():
            after[tuple((v+1)%p for v,p in zip(x,primes))]+=2*c
            after[tuple(p-1 if v>=4 else 0 for v,p in zip(x,primes))]+=c
            after[x]+=2*c
        counts=after
        if counts.get(target):hist[d]=counts[target]
    started=perf_counter()
    with open_session(gpus=1,output_root=tmp_path) as s:
        result=s.solve(g,targets=[t],goal_mode="window",extra_steps=extra,max_paths=5)
    r=result.report
    assert r["backend"]=="analytic_rectangular_word_window"
    assert r["d_min"]==5
    assert r["exact_window_word_count"]==sum(hist.values())
    assert r["commuting_window_lengths"]==[{"length":d,"count":c} for d,c in hist.items()]
    assert r["status"]=="INCOMPLETE" and r["stop_reason"]=="PATH_LIMIT"
    words=list(result.iter_paths())
    assert len(words)==5 and len({tuple(w["generator_ids"]) for w in words})==5
    for w in words:
        x=root
        for label in w["generator_ids"]:
            if label<=1:x=tuple((v+1)%p for v,p in zip(x,primes))
            elif label==2:x=tuple(p-1 if v>=4 else 0 for v,p in zip(x,primes))
        assert x==target
    print("rectangular window",prod(primes),"vertices",r["exact_window_word_count"],
          "time",perf_counter()-started,
          {k:v for k,v in r.items() if k.startswith("factor_window")})


def test_large_split_window_independent_group_words(tmp_path):
    n=5;g=_shared_groups(n)
    target=g.start
    for label in list(range(1,n+1))+list(range(n+2,2*n+2)):
        target=g.successor(target,label)
    # Each subgroup is an independent product of S3 coordinates with
    # shared parity. Count its original words independently.
    e=(0,1,2);x=(1,0,2);y=(0,2,1)
    root=(e,)*n
    def apply(state,label):
        return tuple(tuple(p[i] for i in (y if label==f+1 else x))
                     for f,p in enumerate(state))
    goal=root
    for label in range(1,n+1):goal=apply(goal,label)
    maximum=2*n+2
    counts={root:1};by_length=[int(root==goal)]
    for d in range(1,maximum+1):
        after=defaultdict(int)
        for state,c in counts.items():
            for label in range(n+1):after[apply(state,label)]+=c
        counts=after;by_length.append(counts.get(goal,0))
    hist={}
    for d in range(maximum+1):
        c=sum(comb(d,k)*by_length[k]*by_length[d-k] for k in range(d+1))
        if c:hist[d]=c
    started=perf_counter()
    with open_session(gpus=1,output_root=tmp_path) as s:
        result=s.solve(g,targets=[target],goal_mode="window",extra_steps=2,max_paths=5)
    r=result.report
    assert r["backend"]=="analytic_commuting_split_window"
    assert r["d_min"]==2*n
    assert r["exact_window_word_count"]==sum(hist.values())
    assert r["commuting_window_lengths"]==[{"length":d,"count":c} for d,c in hist.items()]
    words=list(result.iter_paths())
    assert len(words)==5 and len({tuple(w["generator_ids"]) for w in words})==5
    for w in words:
        t=g.start
        for label in w["generator_ids"]:t=g.successor(t,label)
        assert t==target
    print("split window",4*9**n,"vertices",r["exact_window_word_count"],
          "time",perf_counter()-started,{k:v for k,v in r.items() if k.startswith("factor_window")})


def test_reverse_rectangles_never_discard_contained_distinct_words():
    from multigpubfs.factor_word_window import _WordTables,FactorWordWindow
    from multigpubfs.commuting_nearest import RectangularNearest
    sizes=(5,5,5);rows=[tuple(range(n)) for n in sizes]
    a=tuple((1,1,2,3,4) for _ in sizes)
    b=tuple((1,2,2,3,4) for _ in sizes)
    identity=tuple(tuple(range(n)) for n in sizes)
    moves=(a,b);aliases=((0,1),(2,),(3,))
    target=(1,)*len(sizes);eligible=[(0,target,target)]
    storage=ProofStorage(None)
    tables=_WordTables(rows,moves,aliases,eligible,(0,1,2),(0,1,2),
                      "rectangle",{},storage,4)
    for _ in range(4):tables.reverse()
    # The one-label predecessor of b is strictly contained in a's
    # predecessor. Both words must contribute at the root.
    assert len(tables.R[1].counts)==3
    expected=_word_sets(moves+(identity,),aliases,eligible,4)
    plans={};total=0
    for length in range(1,5):
        entries,n=tables.join(0,length,1);plans[length]=entries;total+=n
    p=FactorWordWindow(RectangularNearest((1,0,target,(0,)),{}),tables,plans,total,{},
                       "analytic_rectangular_word_window")
    for length in range(1,5):
        got=list(p.candidates(length,lambda:None))
        assert len(got)==len(set(got)) and set(got)==expected[length]
    assert len(expected[1])==3
    assert total==sum(map(len,expected.values()))


def test_new_window_public_length_and_output_limits(tmp_path):
    from multigpubfs.graph_definition import I64_MAX
    g=_shared_groups(2)
    target=g.start
    for label in [1,2,4,5]:target=g.successor(target,label)
    with open_session(gpus=1,output_root=tmp_path/"range") as s:
        r=s.solve(g,targets=[target],goal_mode="window",extra_steps=I64_MAX,max_paths=1)
    assert r.report["backend"]=="analytic_commuting_split_window"
    assert r.report["stop_reason"]=="LENGTH_RANGE" and r.report["d_min"]==4
    assert not list(r.iter_paths())
    with open_session(gpus=1,output_root=tmp_path/"zero") as s:
        r=s.solve(g,targets=[target],goal_mode="window",extra_steps=0,max_paths=0)
    assert r.report["backend"]=="analytic_commuting_split_window"
    assert r.report["stop_reason"]=="PATH_LIMIT"
    assert r.report["exact_window_word_count"]>0
    assert not list(r.iter_paths())
