from itertools import product
from math import factorial
from random import Random
from time import perf_counter

from multigpubfs import GraphDefinition,open_session
from multigpubfs.commuting_nearest import compile_commuting_nearest
from multigpubfs.commuting_window import compile_commuting_window
from multigpubfs.multi_quotient_path import recover_targets,compile_quotient_window
from multigpubfs.structural_storage import ProofStorage
from test_multi_quotient_layers import _physical_permutation,_hidden_actions,_irreversible_maps
from test_factor_word_window import _permutation_brute,_word_sets
from test_rectangle_nearest import _joint


def _target(graph,word):
    t=graph.start
    for g in word:t=graph.successor(t,g)
    return tuple(t)


def test_public_huge_hidden_target_and_exact_windows(tmp_path):
    n=24;g=_physical_permutation(n)
    target=_target(g,range(2*n))
    started=perf_counter()
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.solve(g,targets=[target],goal_mode="window",extra_steps=2,max_paths=5)
    f=r.report
    assert f["backend"]=="analytic_component_quotient_window"
    assert f["d_min"]==2*n
    # Independent local enumeration verifies the length-2 and length-4
    # words for each S3 coordinate, then exact multinomial interleavings.
    rows,moves=_hidden_actions(1);root=(0,);goal=(moves[1][0][moves[0][0][0]],)
    counts={root:1};local=[]
    for d in range(5):
        local.append(counts.get(goal,0));after={}
        for x,c in counts.items():
            for m in moves:
                y=(m[0][x[0]],);after[y]=after.get(y,0)+c
        counts=after
    h0=factorial(2*n)//2**n
    h2=n*local[4]*factorial(2*n+2)//(factorial(4)*2**(n-1))
    assert local[2]==1 and local[3]==0
    assert f["commuting_window_lengths"]==[{"length":2*n,"count":h0},{"length":2*n+2,"count":h2}]
    assert f["exact_window_word_count"]==h0+h2
    assert f["quotient_target_orbits"]==[6]*n
    words=list(r.iter_paths())
    assert len(words)==5 and len({tuple(w["generator_ids"]) for w in words})==5
    for w in words:assert _target(g,w["generator_ids"])==target
    print("huge quotient window",6**n,"vertices", "exact words",h0+h2,"seconds",perf_counter()-started,f["quotient_target_accounted_geometry"],f["commuting_window_local_length_entries"],f["commuting_window_transitions"])
    p=compile_commuting_nearest(g,[(0,target)])
    assert p is not None and p.backend=="analytic_component_quotient_path"
    assert p.witness[0]==2*n and _target(g,p.witness[3])==target


def test_aliases_identity_unreachable_and_ties():
    g0=_physical_permutation(3);moves=g0.action["generators"]
    g=GraphDefinition.permutation([moves[0],moves[0],list(range(len(g0.start)))]+moves[1:],g0.start)
    target=_target(g,[0,4]);other=_target(g,[3,5])
    bad=list(g.start)
    # Local catalogue membership holds, but a single block's global
    # parity cannot disagree with the other two blocks.
    bad[:12]=_target(g,[0])[:12]
    bad=tuple(bad)
    targets=[bad,target,other]
    p=compile_commuting_window(g,list(enumerate(targets)),2)
    assert p is not None and p.backend=="analytic_component_quotient_window"
    expected=_permutation_brute(g,targets,4)
    assert p.proof.witness[:3]==(2,1,target)
    assert p.exact_count==sum(map(len,expected.values()))
    for length in range(2,5):
        words=list(p.candidates(length,lambda:None))
        assert len(words)==len(set(words)) and set(words)==expected.get(length,set())
    q=compile_commuting_nearest(g,[(0,bad)])
    assert q is not None and q.witness is None
    # Alias identity is counted even when its quotient orbit is singleton.
    p=compile_commuting_window(g,[(0,tuple(g.start))],2)
    expected=_permutation_brute(g,[tuple(g.start)],2)
    assert p.exact_count==sum(map(len,expected.values()))


def test_partial_inverse_and_noninvertible_against_oracle():
    for rows,moves,groups,rev in [
        (*_hidden_actions(3,residual=True),tuple((2*i,2*i+1) for i in range(5)),(True,)*10),
        (*_irreversible_maps(5),tuple((i,) for i in range(5)),(False,)*5)]:
        sizes=tuple(map(len,rows));d=_joint(moves,sizes)
        rng=Random(67)
        codes=list(dict.fromkeys(rng.sample(list(d),min(5,len(d)))+
                                [tuple(rng.randrange(k) for k in sizes) for _ in range(8)]))
        eligible=[(i,t,t) for i,t in enumerate(codes)]
        s=ProofStorage(None)
        r=recover_targets(rows,moves,tuple(range(len(moves))),groups,rev,eligible,s)
        assert r is not None
        assert {t:dist for _,t,_,dist in r.decoded}=={t:d[t] for t in codes if t in d}
        assert r.witness[:3]==min((d[t],i,t) for i,t in enumerate(codes) if t in d)
        # Exact short window including all hits, independently enumerate
        # words where bounded by the tested contract.
        if not all(rev):
            p=compile_quotient_window(r,tuple((i,) for i in range(len(moves))),(),1,{},s)
            maximum=r.witness[0]+1
            expected=_word_sets(moves,tuple((i,) for i in range(len(moves))),eligible,maximum)
            assert p.exact_count==sum(map(len,expected.values()))
            for length in range(r.witness[0],maximum+1):
                got=list(p.candidates(length,lambda:None))
                assert len(got)==len(set(got)) and set(got)==expected.get(length,set())


def test_public_irreversible_hidden_axes_and_longer_words(tmp_path):
    n=7;rows,moves=_irreversible_maps(n);width=3*n
    matrices=[]
    for g in moves:
        mx=[0]*(width*width)
        for f,m in enumerate(g):
            for x,y in enumerate(m):mx[(f*3+y)*width+f*3+x]=1
        matrices.append((mx,2))
    # Duplicate a real label and add identity: a longer path may
    # include arbitrary repeated resets and globally invisible loops.
    I=[int(i==j) for i in range(width) for j in range(width)]
    g=GraphDefinition.matrix(width,1,matrices+[matrices[0],(I,2)],[1,0,0]*n)
    target=_target(g,range(n))
    proof=compile_commuting_window(g,[(0,target)],1)
    assert proof is not None and proof.backend=="analytic_component_quotient_window"
    assert proof.proof.witness[0]==n
    # Every effective reset occurs at least once. At length n, only
    # the first component has two alias choices. At n+1 there is
    # either one identity or one repeated component (two aliases).
    a=2*factorial(n)
    b=factorial(n+1)*(2+2+(n-1))
    assert proof.facts["commuting_window_lengths"]==[{"length":n,"count":a},{"length":n+1,"count":b}]
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.solve(g,targets=[target],goal_mode="window",extra_steps=1,max_paths=3)
    assert r.report["backend"]=="analytic_component_quotient_window"
    assert r.report["exact_window_word_count"]==a+b
    for w in r.iter_paths():assert _target(g,w["generator_ids"])==target


def _overlap_actions(n):
    from itertools import permutations
    S=tuple(permutations(range(3)));x=(1,0,2);y=(0,2,1)
    local=tuple(product(S,range(3)));ids={s:i for i,s in enumerate(local)}
    def mul(a,b):return tuple(a[j] for j in b)
    moves=[]
    for owner in range(n):
        for g,delta in ((x,1),(y,2)):
            move=[]
            for f in range(n):
                move.append(tuple(ids[(mul(g,a) if f==owner else a,(b+delta)%3)]
                                  for a,b in local))
            moves.append(tuple(move))
    return [tuple((i,) for i in range(len(local)))]*n,tuple(moves)


def test_collision_fibers_many_groups_without_cartesian_expansion():
    n=18;rows,moves=_overlap_actions(n);labels=tuple(range(2*n))
    groups=tuple((2*i,2*i+1) for i in range(n))
    root=(0,)*n;target=root
    for m in moves:target=tuple(t[x] for t,x in zip(m,target))
    p=recover_targets(rows,moves,labels,groups,(True,)*len(labels),
                      [(0,target,target)],ProofStorage(None),allow_collisions=True)
    assert p is not None and p.witness[0]==2*n
    assert p.facts["commuting_path_method"]=="local_quotient_target_fibers"
    assert p.facts["quotient_fiber_orbits"]==[18]*n
    assert p.facts["quotient_fiber_injective_components"]==0
    assert p.facts["quotient_fiber_peak_partial_states"]==3
    t=root
    for g in p.witness[3]:t=tuple(m[x] for m,x in zip(moves[g],t))
    assert t==target
    print("collision fibers",3*6**n,"vertices",p.facts)
    # Independent complete small joint orbit comparison including
    # physical inconsistency in the common coordinate.
    rows,moves=_overlap_actions(3);sizes=tuple(map(len,rows));d=_joint(moves,sizes)
    rng=Random(414);labels=tuple(range(6));groups=((0,1),(2,3),(4,5))
    for _ in range(20):
        codes=rng.sample(list(d),3)+[tuple(rng.randrange(k) for k in sizes)]
        eligible=[(i,t,t) for i,t in enumerate(codes)]
        p=recover_targets(rows,moves,labels,groups,(True,)*6,eligible,ProofStorage(None),allow_collisions=True)
        assert p is not None
        assert p.witness[:3]==min((d[t],i,t) for i,t in enumerate(codes) if t in d)


def test_noninvertible_collision_without_cancellation():
    n=5;rows=[tuple(product(range(2),repeat=2))]*n
    ids={s:i for i,s in enumerate(rows[0])}
    moves=tuple(tuple(tuple(ids[(x^(f==g),1)] for x,_ in rows[f])
                      for f in range(n)) for g in range(n))
    sizes=tuple(map(len,rows));d=_joint(moves,sizes);labels=tuple(range(n))
    groups=tuple((i,) for i in labels)
    # Root-private signature is identical after a positive even word,
    # but the common reset destroys inverse cancellation.
    target=(1,)*n
    p=recover_targets(rows,moves,labels,groups,(False,)*n,
                      [(0,target,target)],ProofStorage(None),allow_collisions=True)
    assert p is not None and p.witness[0]==2
    assert p.facts["quotient_fiber_injective_components"]==0
    rng=Random(408)
    for _ in range(10):
        codes=rng.sample(list(d),3)+[tuple(rng.randrange(k) for k in sizes)]
        eligible=[(i,t,t) for i,t in enumerate(codes)]
        p=recover_targets(rows,moves,labels,groups,(False,)*n,eligible,ProofStorage(None),allow_collisions=True)
        assert p is not None and p.witness[:3]==min((d[t],i,t) for i,t in enumerate(codes) if t in d)


def test_public_collision_fibers_many_groups(tmp_path):
    n=18;rows,moves=_overlap_actions(n);width=len(rows[0])
    g=GraphDefinition.permutation([[f*width+v for f,m in enumerate(move) for v in m]
                                   for move in moves],list(range(n*width)))
    target=_target(g,range(2*n))
    started=perf_counter()
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.solve(g,targets=[target])
    assert r.report["backend"]=="analytic_component_quotient_path"
    assert r.report["commuting_path_method"]=="local_quotient_target_fibers"
    assert r.report["d_min"]==2*n
    assert r.report["quotient_fiber_peak_partial_states"]==3
    assert _target(g,list(r.iter_paths())[0]["generator_ids"])==target
    print("public collided signatures",3*6**n,"vertices",perf_counter()-started)


def test_collision_window_exact_common_phase_and_public(tmp_path):
    from math import comb
    from collections import defaultdict
    n=18;rows,moves=_overlap_actions(n);width=len(rows[0])
    g=GraphDefinition.permutation([[f*width+v for f,m in enumerate(move) for v in m]
                                   for move in moves],list(range(n*width)))
    target=_target(g,range(2*n))
    # Independent common-phase word coefficients for one S3 x C3
    # factor, then weighted convolution on the group product.
    local_goal=moves[1][0][moves[0][0][0]]//3
    local=[];counts={0:1}
    for k in range(5):
        local.append([counts.get(3*local_goal+c,0) for c in range(3)])
        nxt=defaultdict(int)
        for x,v in counts.items():
            for a in moves[:2]:nxt[a[0][x]]+=v
        counts=nxt
    total={(0,0):1}
    for i in range(n):
        nxt=defaultdict(int)
        for (a,c),v in total.items():
            for b in range(2,5):
                if a+b>2*(i+1)+2:continue
                for q,m in enumerate(local[b]):
                    if m:nxt[(a+b,(c+q)%3)]+=v*m*comb(a+b,b)
        total=nxt
    hist={k:v for (k,c),v in total.items() if c==0 and v}
    assert min(hist)==2*n
    start=perf_counter()
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.solve(g,targets=[target],goal_mode="window",extra_steps=2,max_paths=5)
    f=r.report
    assert f["backend"]=="analytic_component_quotient_window"
    assert f["commuting_path_method"]=="local_quotient_target_fibers"
    assert f["d_min"]==2*n and f["exact_window_word_count"]==sum(hist.values())
    assert f["commuting_window_lengths"]==[{"length":d,"count":c} for d,c in sorted(hist.items())]
    words=list(r.iter_paths())
    assert len(words)==5 and len({tuple(w["generator_ids"]) for w in words})==5
    for w in words:assert _target(g,w["generator_ids"])==target
    print("collision window public",3*6**n,"vertices",sum(hist.values()),perf_counter()-start,
          f["quotient_fiber_window_peak_state_lengths"],f["commuting_window_local_depth_caps"],
          f["commuting_window_transitions"],f["commuting_window_local_length_entries"])


def test_collision_windows_actual_all_labels_and_multiple_targets():
    n=3;rows,moves=_overlap_actions(n);width=len(rows[0])
    base=[[f*width+v for f,m in enumerate(move) for v in m] for move in moves]
    g=GraphDefinition.permutation([base[0],base[0],list(range(n*width))]+base[1:],
                                 list(range(n*width)))
    bad=list(g.start)
    bad[:width]=_target(g,[0])[:width]
    targets=[tuple(bad),_target(g,[0]),_target(g,[3,4]),tuple(g.start)]
    p=compile_commuting_window(g,list(enumerate(targets)),3)
    assert p is not None and p.backend=="analytic_component_quotient_window"
    assert p.proof.witness[0]==0 and p.proof.facts["commuting_path_method"]=="local_quotient_target_fibers"
    expected=_permutation_brute(g,targets,3)
    assert p.exact_count==sum(map(len,expected.values()))
    for length in range(4):
        got=list(p.candidates(length,lambda:None))
        assert len(got)==len(set(got)) and set(got)==expected.get(length,set())


def test_collision_windows_noninvertible_and_same_root_signature():
    n=5;rows=[tuple(product(range(2),repeat=2))]*n
    ids={s:i for i,s in enumerate(rows[0])}
    moves=tuple(tuple(tuple(ids[(x^(f==g),1)] for x,_ in rows[f])
                      for f in range(n)) for g in range(n))
    identity=tuple(tuple(range(4)) for _ in rows)
    aliases=((0,1),(2,),(3,),(4,),(5,))
    labels=tuple(a[0] for a in aliases)
    root=(0,)*n
    targets=[(1,)*n,tuple(m[0] for m in moves[0]),root]
    eligible=[(i,t,t) for i,t in enumerate(targets)]
    s=ProofStorage(None)
    p=recover_targets(rows,moves,labels,tuple((i,) for i in range(n)),(False,)*n,eligible,s,
                      allow_collisions=True,retain_fibers=True)
    assert p is not None and p.fiber_plans is not None
    w=compile_quotient_window(p,aliases,(6,),4,{},s)
    expected=_word_sets(moves+(identity,),aliases+((6,),),eligible,4)
    assert w.exact_count==sum(map(len,expected.values()))
    for length in range(5):
        got=list(w.candidates(length,lambda:None))
        assert len(got)==len(set(got)) and set(got)==expected.get(length,set())
