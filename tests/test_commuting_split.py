from itertools import permutations,product
from random import Random
from time import perf_counter

from multigpubfs import GraphDefinition,open_session
from multigpubfs.commuting_nearest import compile_commuting_nearest
from multigpubfs.commuting_split import split_nearest
from multigpubfs.structural_storage import ProofStorage


def _shared_groups(n):
    # Regular action of S3 x S3 on each physical block. Both alphabets
    # touch every block; within each alphabet, generators do not commute.
    # One uniform transposition + its single-coordinate variants generate
    # a common parity and independent A3 components (2*3^n each).
    perms=tuple(permutations(range(3)))
    pairs=tuple(product(perms,repeat=2));idx={x:i for i,x in enumerate(pairs)}
    x,y=(1,0,2),(0,2,1)
    moves=[]
    for axis in range(2):
        for variant in range(n+1):
            move=[]
            for f in range(n):
                s=y if variant==f+1 else x
                for pair in pairs:
                    t=list(pair);t[axis]=tuple(s[i] for i in t[axis])
                    move.append(f*len(pairs)+idx[tuple(t)])
            moves.append(move)
    return GraphDefinition.permutation(moves,list(range(n*len(pairs))))


def _verify(graph,proof,targets,d):
    assert proof is not None
    expected=min(((d[t],i,t) for i,t in targets if t in d),default=None)
    if expected is None:
        assert proof.witness is None;return
    distance,i,t,word=proof.witness
    assert (distance,i,t)==expected
    state=graph.start
    for g in word:state=graph.successor(state,g)
    assert len(word)==distance and tuple(state)==t


def test_dense_shared_noncommuting_groups_and_ties():
    g=_shared_groups(2)
    d={tuple(x):k for k,l in enumerate(g.exact_layers(36**2)) for x in l}
    assert len(d)==4*9**2
    rng=Random(672)
    states=tuple(d)
    # One transposition on just one block breaks the common parity.
    bad=list(g.start);first=g.action["generators"][0]
    bad[:36]=first[:36];bad=tuple(bad)
    assert bad not in d
    for _ in range(25):
        goals=list(enumerate(rng.sample(states,4)+[bad]))
        p=compile_commuting_nearest(g,goals)
        _verify(g,p,goals,d)
        if p.witness is not None and p.witness[0]>0:
            assert p.backend=="analytic_commuting_split_path"
    p=compile_commuting_nearest(g,[(0,bad)])
    _verify(g,p,[(0,bad)],d)
    goals=[(0,tuple(g.successor(g.start,1))),(1,tuple(g.successor(g.start,0)))]
    _verify(g,compile_commuting_nearest(g,goals),goals,d)


def test_split_noninvertible_forward_and_exact_multisource():
    # Arbitrary finite total maps, with an irreversible noncommuting
    # A alphabet and a bijective cross-commuting B alphabet.
    rows=[tuple((x,y) for x in range(3) for y in range(2))]*3
    def local(a,b):return tuple(a[x]*2+b[y] for x,y in rows[0])
    maps=[
        tuple(local((1,1,2),(0,1)) for _ in rows),
        tuple(local((0,2,0),(0,1)) for _ in rows),
        tuple(local((0,1,2),(1,0)) for _ in rows),
    ]
    root=(0,)*3;d={root:0};todo=[root]
    for x in todo:
        for move in maps:
            y=tuple(m[v] for m,v in zip(move,x))
            if y not in d:d[y]=d[x]+1;todo.append(y)
    rng=Random(491)
    domain=tuple(product(range(6),repeat=3))
    for _ in range(80):
        codes=rng.sample(domain,5)
        eligible=[(i,t,t) for i,t in enumerate(codes)]
        best,facts=split_nearest(rows,maps,tuple(range(3)),((0,1),(2,)),
                                (False,False,True),eligible,ProofStorage(None))
        expected=min(((d[t],i,t) for i,t in enumerate(codes) if t in d),default=None)
        assert (None if best is None else best[:3])==expected
        if best:
            x=root
            for label in best[3]:x=tuple(m[v] for m,v in zip(maps[label],x))
            assert x==best[2] and len(best[3])==best[0]


def test_dense_shared_large_point_query(tmp_path):
    n=7;g=_shared_groups(n)
    word=list(range(1,n+1))+list(range(n+2,2*n+2))
    target=g.start
    for label in word:target=g.successor(target,label)
    started=perf_counter();proof=compile_commuting_nearest(g,[(0,tuple(target))])
    assert proof is not None and proof.backend=="analytic_commuting_split_path"
    distance,_,_,w=proof.witness
    state=g.start
    for label in w:state=g.successor(state,label)
    assert state==target and distance<=len(word)
    f=proof.evidence()
    assert f["commuting_split_left_states"]<=2*3**n
    assert f["commuting_split_right_states"]<=2*3**n
    print("dense shared:",4*9**n,"vertices; split",f["commuting_split_left_states"],f["commuting_split_right_states"],
          "distance",distance,"seconds",perf_counter()-started)
    # Public API, without forcing a native or analytic backend.
    small=_shared_groups(3);t=small.start
    for label in [1,2,3,5,6,7]:t=small.successor(t,label)
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.solve(small,targets=[t])
    assert r.report["backend"]=="analytic_commuting_split_path"
    assert r.report["status"]=="COMPLETE"
    assert len(list(r.iter_paths())[0]["generator_ids"])==r.report["d_min"]


def test_dense_shared_matrix_semantics_and_unreachable():
    p=_shared_groups(2)
    n=len(p.start)
    # A matrix action with exactly the same finite physical transitions;
    # degree/root values fit the actual residue ring without signed wrap.
    generators=[([int(j==move[i]) for i in range(n) for j in range(n)],n+1)
                for move in p.action["generators"]]
    g=GraphDefinition.matrix(n,1,generators,p.start)
    d={tuple(x):k for k,l in enumerate(p.exact_layers(36**2)) for x in l}
    rng=Random(731)
    bad=list(g.start);bad[:36]=p.action["generators"][0][:36];bad=tuple(bad)
    for _ in range(8):
        targets=list(enumerate(rng.sample(tuple(d),3)+[bad]))
        proof=compile_commuting_nearest(g,targets)
        _verify(g,proof,targets,d)
        if proof.witness and proof.witness[0]>0:
            assert proof.backend=="analytic_commuting_split_path"
    _verify(g,compile_commuting_nearest(g,[(0,bad)]),[(0,bad)],d)
