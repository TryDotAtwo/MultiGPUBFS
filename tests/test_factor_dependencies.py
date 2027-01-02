from itertools import product
from random import Random
from time import perf_counter
from multigpubfs import GraphDefinition,open_session
from multigpubfs.factor_dependencies import compress_factors
from multigpubfs.commuting_profiles import compile_commuting_profiles
from multigpubfs.structural_storage import ProofStorage
from test_cross_orbit_layers import _oracle,_compare
from test_symbolic_nearest import _nonabelian


def _with_projections(n):
    rows,moves=_nonabelian(n)
    # Each regular S3 x C2 factor determines its private bit, and
    # an independently renumbered copy of itself. Place these
    # correlated factors far apart in physical state order.
    rng=Random(141)
    permutations=[]
    for r in rows:
        p=[0]+rng.sample(list(range(1,len(r))),len(r)-1)
        permutations.append(tuple(p))
    copies=[]
    for f,p in enumerate(permutations):
        inverse={v:i for i,v in enumerate(p)}
        copies.append(tuple(tuple(inverse[m[f][p[x]]] for x in range(len(p))) for m in moves))
    quotients=tuple(tuple(tuple((b^(g==f)) for b in range(2)) for f in range(n)) for g in range(n))
    full=tuple(tuple(move)+tuple(c[g] for c in copies)+quotients[g]
               for g,move in enumerate(moves))
    return rows+rows+[ ((0,),(1,)) for _ in rows],full


def test_rooted_isomorphism_and_strict_homomorphism_every_map():
    rows,moves=_with_projections(8)
    c=compress_factors(rows,moves,ProofStorage(None))
    assert c is not None
    assert len(c.representatives)==8
    assert c.facts["factor_dependency_isomorphic_removed"]==8
    assert c.facts["factor_dependency_strict_removed"]==8
    for f,(r,h) in enumerate(c.decoders):
        src=c.representatives[r]
        assert h[0]==0 and set(h)==set(range(len(rows[f])))
        for m in moves:
            assert all(h[m[src][x]]==m[f][h[x]] for x in range(len(rows[src])))
    ref=_oracle(moves,tuple(map(len,rows)))
    for layer in ref:
        for v in layer:assert c.decode(c.project_target(v))==v
    rows,moves=_with_projections(10)
    ref=_oracle(moves,tuple(map(len,rows)))
    plan=compile_commuting_profiles(rows,moves,lambda:None,exact_local_orbits=True)
    assert plan is not None
    _compare(plan,ref)
    print("dependency",plan.cross_orbit)


def test_single_factor_exact_redundant_images():
    # One actual source automaton with noninjective actions, plus
    # smaller deterministic quotients and renumbered copies.
    states=tuple(product(range(3),range(2)))
    ids={s:i for i,s in enumerate(states)}
    a=tuple(ids[((x+1)%3,y)] for x,y in states)
    b=tuple(ids[(x,1)] for x,y in states)
    c=tuple(ids[(0,1-y)] for x,y in states)
    rows=[tuple((i,) for i in range(6)),tuple((i,) for i in range(3)),
          tuple((i,) for i in range(2))]
    moves=((a,(1,2,0),(0,1)),(b,(0,1,2),(1,1)),(c,(0,0,0),(1,0)))
    p=compress_factors(rows,moves,ProofStorage(None))
    assert p is not None and p.representatives==(0,)
    # It must not infer an impossible target from separate local
    # membership; these target coordinates violate the homomorphism.
    assert p.project_target((0,1,0)) is None
    assert p.project_target((5,2,1))==(5,)


def test_public_noncommuting_redundant_factor_archive(tmp_path):
    rows,moves=_with_projections(10)
    offsets=[];offset=0
    for r in rows:offsets.append(offset);offset+=len(r)
    graph=GraphDefinition.permutation([[off+v for off,m in zip(offsets,move) for v in m]
                                        for move in moves],list(range(offset)))
    ref=graph.exact_layers(3*2**10)
    t=perf_counter()
    with open_session(gpus=1,output_root=tmp_path) as s:r=s.bfs(graph,save_all_states=True)
    assert r.execution_backend=="analytic_coupled_permutation"
    facts=r.report["coupled_permutation_cross_orbit"]
    assert facts["factor_dependency_original_factors"]==30
    assert facts["factor_dependency_retained_factors"]==10
    assert r.layer_sizes==list(map(len,ref))
    for d,layer in enumerate(ref):assert set(r.iter_states(d))==set(map(tuple,layer))
    print("public factor dependencies",sum(r.layer_sizes),perf_counter()-t,facts)


def _graph_with_projections(n,identity=False):
    rows,moves=_with_projections(n)
    offsets=[];width=0
    for r in rows:offsets.append(width);width+=len(r)
    generators=[[off+v for off,m in zip(offsets,move) for v in m] for move in moves]
    if identity:generators += [list(range(width))]*2
    return GraphDefinition.permutation(generators,list(range(width))),rows,offsets


def test_public_dependency_nearest_and_inconsistent_local_target(tmp_path):
    n=10;g,rows,offsets=_graph_with_projections(n)
    t=g.start
    for i in range(n):t=g.successor(t,i)
    # One copied physical factor is replaced with a locally possible
    # root value, yet its source factor is unchanged.
    bad=list(t);f=n
    bad[offsets[f]:offsets[f]+len(rows[f])]=g.start[offsets[f]:offsets[f]+len(rows[f])]
    assert bad!=t
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.solve(g,targets=[bad,t])
        assert r.report["backend"]=="analytic_symbolic_product_path"
        assert r.report["d_min"]==n and r.report["factor_dependency_inconsistent_targets"]==1
        assert r.report["factor_dependency_retained_factors"]==n
        word=list(r.iter_paths())[0]
        assert word["target_index"]==1
        x=g.start
        for label in word["generator_ids"]:x=g.successor(x,label)
        assert x==t
        a=s.solve(g,targets=[bad])
        assert a.report["status"]=="UNREACHABLE"
        assert a.report["factor_dependency_inconsistent_targets"]==1


def test_public_dependency_weighted_window_preserves_aliases(tmp_path):
    from test_symbolic_word_window import _aggregated_counts
    n=14;g,_,_=_graph_with_projections(n,identity=True)
    t=g.start
    for i in range(n):t=g.successor(t,i)
    hist=_aggregated_counts(n,n+2,2)
    start=perf_counter()
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.solve(g,targets=[t],goal_mode="window",extra_steps=2,max_paths=3)
    assert r.report["backend"]=="analytic_symbolic_product_window"
    assert r.report["factor_dependency_retained_factors"]==n
    assert r.report["exact_window_word_count"]==sum(hist.values())
    for word in r.iter_paths():
        x=g.start
        for label in word["generator_ids"]:x=g.successor(x,label)
        assert x==t
    print("dependency public window",sum(hist.values()),perf_counter()-start)


def test_single_retained_physical_matrix_all_contracts(tmp_path):
    from test_factor_word_window import _word_sets
    from multigpubfs.commuting_nearest import compile_commuting_nearest
    from multigpubfs.commuting_window import compile_commuting_window
    states=tuple(product(range(3),range(2)));ids={s:i for i,s in enumerate(states)}
    a=tuple(ids[((x+1)%3,y)] for x,y in states)
    b=tuple(ids[(x,1)] for x,y in states)
    c=tuple(ids[(0,1-y)] for x,y in states)
    rows=[tuple((i,) for i in range(6)),tuple((i,) for i in range(3)),tuple((i,) for i in range(2))]
    moves=((a,(1,2,0),(0,1)),(b,(0,1,2),(1,1)),(c,(0,0,0),(1,0)))
    ref=_oracle(moves,tuple(map(len,rows)))
    p=compile_commuting_profiles(rows,moves,lambda:None,exact_local_orbits=True)
    assert p.cross_orbit["method"]=="rooted_factor_homomorphism_single_orbit"
    _compare(p,ref)
    size=11;offsets=(0,6,9);matrices=[]
    for m in moves:
        M=[0]*(size*size)
        for off,local in zip(offsets,m):
            for i,j in enumerate(local):M[(off+j)*size+off+i]=1
        matrices.append((M,2))
    g=GraphDefinition.matrix(size,1,matrices,[1,0,0,0,0,0,1,0,0,1,0])
    t=g.start
    for label in (0,0,1):t=g.successor(t,label)
    p=compile_commuting_nearest(g,[(0,tuple(t))])
    assert p.witness[0]==3 and p.facts["factor_dependency_retained_factors"]==1
    w=compile_commuting_window(g,[(0,tuple(t))],2)
    expected=_word_sets(moves,((0,),(1,),(2,)),[(0,(5,2,1),(5,2,1))],5)
    assert w.exact_count==sum(map(len,expected.values()))
    for d in range(3,6):assert set(w.candidates(d,lambda:None))==expected.get(d,set())
