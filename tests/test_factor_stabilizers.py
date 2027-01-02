from itertools import product
from multigpubfs.factor_stabilizers import compile_tuple_orbit
from multigpubfs.structural_storage import ProofStorage


def test_full_pair_projections_with_nonfunctional_triple():
    rows=tuple(tuple((i,) for i in range(4)) for _ in range(3))
    inc=((1,1,0),(1,0,1),(0,1,1),(2,0,0),(0,2,0),(0,0,2))
    moves=tuple(tuple(tuple((x+a)%4 for x in range(4)) for a in d) for d in inc)
    full=compile_tuple_orbit(rows,moves,ProofStorage(None),lease=10**6)
    assert full is not None and full.conditional_orbit_sizes==(4,4,2)
    assert full.cardinality==32
    for x in product(range(4),repeat=3):assert full.contains(x)==(sum(x)%2==0)
    assert compile_tuple_orbit(rows,moves,ProofStorage(None),lease=0) is None


def test_nonabelian_random_reversible_products_and_irreversible_refusal():
    import random
    rng=random.Random(173)
    for widths in ((3,4,3),(2,3,4,2),(4,4)):
        rows=tuple(tuple((i,) for i in range(n)) for n in widths)
        for _ in range(6):
            moves=tuple(tuple(tuple(rng.sample(range(n),n)) for n in widths) for _ in range(3))
            root=(0,)*len(widths);seen={root};todo=[root]
            for x in todo:
                for m in moves:
                    y=tuple(a[v] for a,v in zip(m,x))
                    if y not in seen:seen.add(y);todo.append(y)
            p=compile_tuple_orbit(rows,moves,ProofStorage(None),lease=10**6)
            assert p is not None and p.cardinality==len(seen)
            for x in product(*(range(n) for n in widths)):assert p.contains(x)==(x in seen)
        bad=list(moves);bad[0]=((0,)*widths[0],*bad[0][1:])
        assert compile_tuple_orbit(rows,bad,ProofStorage(None),lease=10**6) is None


def _synchronized_nonabelian(n):
    from itertools import permutations
    from random import Random
    P=tuple(permutations(range(3)));index={p:i for i,p in enumerate(P)}
    def sign(p):return sum(p[i]>p[j] for i in range(3) for j in range(i+1,3))%2
    maps=tuple(tuple(index[tuple(p[v] for v in q)] for q in P) for p in P)
    even=[i for i,p in enumerate(P) if not sign(p)];odd=[i for i,p in enumerate(P) if sign(p)]
    rng=Random(114+n);moves=[]
    for _ in range(4):
        bits=[rng.randrange(2) for _ in range(n-1)];bits.append(sum(bits)%2)
        moves.append(tuple(maps[rng.choice(odd if b else even)] for b in bits))
    rows=tuple(tuple(tuple(int(i==j) for j in range(6)) for i in range(6)) for _ in range(n))
    target=(odd[0],)+(0,)*(n-1)
    return rows,tuple(moves),target


def test_dynamic_schreier_certifies_large_deficient_orbit_after_forward_refusal():
    from multigpubfs.symbolic_joined_layers import symbolic_nearest,_symbolic_nearest_forward
    n=12;rows,moves,t=_synchronized_nonabelian(n)
    e=[(0,t,t)];prior={}
    assert _symbolic_nearest_forward(rows,moves,tuple(range(len(moves))),e,ProofStorage(None),prior) is None
    p=symbolic_nearest(rows,moves,tuple(range(len(moves))),e,ProofStorage(None))
    assert p is not None and p[0] is None
    assert p[1]["commuting_path_method"]=="reversible_tuple_stabilizer_exclusion"
    assert p[1]["tuple_stabilizer_cardinality"]==2834352
    # A reachable root and one-hop target must still use shortest
    # path proof, never an arbitrary group expression.
    a=tuple(m[0] for m in moves[0])
    q=symbolic_nearest(rows,moves,tuple(range(len(moves))),[(0,t,t),(1,a,a)],ProofStorage(None))
    assert q[0][0]==1 and q[0][1]==1


def _physical_synchronized_nonabelian(n):
    from multigpubfs import GraphDefinition
    rows,moves,t=_synchronized_nonabelian(n);w=6;dim=n*w
    matrices=[]
    for move in moves:
        a=[0]*(dim*dim)
        for f,m in enumerate(move):
            for i,j in enumerate(m):a[(f*w+j)*dim+f*w+i]=1
        matrices.append((a,2))
    graph=GraphDefinition.matrix(dim,1,matrices,[1,0,0,0,0,0]*n)
    return graph,[x for r,i in zip(rows,t) for x in r[i]]


def test_public_stabilizer_nearest_and_zero_word_window(tmp_path):
    from multigpubfs import open_session
    g,t=_physical_synchronized_nonabelian(12)
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.solve(g,targets=[t])
        assert r.status=="UNREACHABLE"
        assert r.report["backend"]=="analytic_reversible_tuple_stabilizer_path"
        assert r.report["tuple_stabilizer_cardinality"]==2834352
        r=s.solve(g,targets=[t],goal_mode="window",extra_steps=2)
        assert r.status=="UNREACHABLE"
        assert r.report["backend"]=="analytic_reversible_tuple_stabilizer_window"
        assert r.report["exact_window_word_count"]==0
        assert r.report["tuple_stabilizer_cardinality"]==2834352


def test_public_huge_reversible_negative_target(tmp_path):
    from multigpubfs import open_session
    g,t=_physical_synchronized_nonabelian(40)
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.solve(g,targets=[t])
        assert r.status=="UNREACHABLE"
        assert r.report["backend"]=="analytic_reversible_tuple_stabilizer_path"
        # Independent SymPy permutation-group order on the disjoint
        # union of regular S3 blocks matches tuple cardinality.
        assert r.report["tuple_stabilizer_cardinality"]==9882774340543152


def test_faithful_base_extends_beyond_tuple_roots():
    # Independent natural S3 actions: the root stabilizer still
    # swaps the other points, so root coordinates are not a
    # faithful permutation-group base.
    rows=tuple(tuple((i,) for i in range(3)) for _ in range(2))
    I=(0,1,2);a=(1,0,2);b=(1,2,0)
    moves=((a,I),(b,I),(I,a),(I,b))
    receipt={}
    p=compile_tuple_orbit(rows,moves,ProofStorage(None),lease=10**5,receipt=receipt)
    assert p is not None and p.cardinality==9
    assert receipt["faithful_base_size"]>len(rows)
    assert all(p.contains(t) for t in product(range(3),repeat=2))
