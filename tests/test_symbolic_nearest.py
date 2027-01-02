from itertools import permutations,product
from random import Random
from time import perf_counter
from multigpubfs import GraphDefinition,open_session
from multigpubfs.symbolic_joined_layers import symbolic_nearest
from multigpubfs.commuting_nearest import compile_commuting_nearest
from multigpubfs.structural_storage import ProofStorage
from test_cross_orbit_layers import _oracle
from test_symbolic_joined_layers import _noncommuting_resets
from test_rectangle_nearest import _verify,_joint


def _nonabelian(n):
    S=tuple(permutations(range(3)));x=(1,0,2);y=(0,2,1)
    def mul(a,b):return tuple(a[j] for j in b)
    local=tuple(product(range(2),S));ids={s:i for i,s in enumerate(local)}
    rows=[tuple((i,) for i in range(len(local)))]*n
    moves=tuple(tuple(tuple(ids[(b^(f==g),mul(x if g%2==0 else y,p))] for b,p in local)
                       for f in range(n)) for g in range(n))
    return rows,moves


def test_symbolic_nearest_full_oracle_multiple_targets_and_unreachable():
    rng=Random(488)
    for rows,moves in (_nonabelian(10),_noncommuting_resets(15)):
        d=_joint(moves,tuple(map(len,rows)))
        labels=tuple(2*i+1 for i in range(len(moves)))
        admitted=0
        for _ in range(8):
            goals=rng.sample(list(d),3)+[tuple(rng.randrange(len(r)) for r in rows)]
            eligible=[(i,t,t) for i,t in enumerate(goals)]
            p=symbolic_nearest(rows,moves,labels,eligible,ProofStorage(None))
            if p is not None:
                _verify(moves,labels,eligible,d,p[0]);admitted+=1
        assert admitted>0
        bad=list(next(t for t in d if t!=(0,)*len(rows)))
        bad[0]=0 if bad[0]!=0 else 1
        bad=tuple(bad)
        assert bad not in d
        p=symbolic_nearest(rows,moves,labels,[(0,bad,bad)],ProofStorage(None))
        assert p is not None and p[0] is None


def test_public_noncommuting_reversible_nearest(tmp_path):
    n=18;rows,moves=_nonabelian(n);w=len(rows[0])
    base=[[f*w+v for f,m in enumerate(move) for v in m] for move in moves]
    graph=GraphDefinition.permutation([list(range(n*w)),base[0],base[0]]+base[1:],list(range(n*w)))
    target=graph.start
    for label in (1,*range(3,n+2)):target=graph.successor(target,label)
    start=perf_counter()
    with open_session(gpus=1,output_root=tmp_path) as s:r=s.solve(graph,targets=[target])
    assert r.report["backend"]=="analytic_symbolic_product_path"
    assert r.report["d_min"]==n
    word=list(r.iter_paths())[0]["generator_ids"]
    q=graph.start
    for label in word:q=graph.successor(q,label)
    assert q==target and len(word)==n
    print("public symbolic path",3*2**n,perf_counter()-start,
          {k:v for k,v in r.report.items() if k.startswith("symbolic_path")})


def test_symbolic_target_stops_before_complete_reachable_domain():
    n=18;rows,moves=_nonabelian(n)
    labels=tuple(range(n));state=(0,)*n
    length=n//2
    for g in range(length):state=tuple(m[x] for m,x in zip(moves[g],state))
    p=symbolic_nearest(rows,moves,labels,[(0,state,state)],ProofStorage(None))
    assert p is not None and p[0][0]==length
    assert p[1]["symbolic_path_visited"]<3*2**n
    print("early symbolic",p[1])
