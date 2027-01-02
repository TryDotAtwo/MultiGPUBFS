from itertools import permutations,product
from math import comb
from time import perf_counter

from multigpubfs import GraphDefinition,open_session
from multigpubfs.coupled_layers import compile_coupled_layers
from multigpubfs.matrix_coupled_layers import compile_coupled_matrix_layers
from multigpubfs.cross_orbit_layers import compile_cross_orbit_layers
from multigpubfs.multi_quotient_layers import compile_multi_quotient
from multigpubfs.structural_storage import ProofStorage
from test_cross_orbit_layers import _oracle,_compare


def _hidden_actions(n,residual=False):
    S=tuple(permutations(range(3)));e=(0,1,2)
    x=(1,0,2);y=(0,2,1)
    C=S if residual else (e,)
    local=tuple(product(S,(0,1),C));ids={s:i for i,s in enumerate(local)}
    def mul(a,b):return tuple(a[j] for j in b)
    moves=[]
    for owner in range(n):
        for label in (x,y):
            move=[]
            for f in range(n):
                m=[]
                for a,b,c in local:
                    m.append(ids[(mul(label,a) if f==owner else a,b^1,c)])
                move.append(tuple(m))
            moves.append(tuple(move))
    if residual:
        for left in (True,False):
            for label in (x,y):
                move=tuple(ids[(a,b,mul(label,c) if left else mul(c,label))] for a,b,c in local)
                moves.append((move,)*n)
    rows=[tuple((i,) for i in range(len(local))) for _ in range(n)]
    return rows,tuple(moves)


def _physical_permutation(n):
    rows,moves=_hidden_actions(n)
    width=len(rows[0])
    return GraphDefinition.permutation([[f*width+v for f,m in enumerate(move) for v in m]
                                        for move in moves],list(range(n*width)))


def _hist(n,base):
    h=[1]
    for _ in range(n):
        after=[0]*(len(h)+len(base)-1)
        for i,a in enumerate(h):
            for j,b in enumerate(base):after[i+j]+=a*b
        h=after
    return tuple(h)


def test_hidden_latent_axes_all_shared_large_public(tmp_path):
    n=24;g=_physical_permutation(n)
    expected=_hist(n,(1,2,2,1))
    started=perf_counter()
    with open_session(gpus=1,output_root=tmp_path) as s:r=s.bfs(g)
    assert r.execution_backend=="analytic_coupled_permutation"
    assert r.layer_sizes==list(expected) and sum(expected)==6**n
    facts=r.report["coupled_permutation_cross_orbit"]
    assert facts["method"]=="local_quotient_components"
    assert facts["independent_components"]==n
    assert facts["component_orbits"]==[6]*n
    print("latent axes",sum(expected),"vertices",perf_counter()-started,facts)


def test_partial_independence_cancels_reversible_components():
    rows,moves=_hidden_actions(3,residual=True)
    ref=_oracle(moves,tuple(map(len,rows)))
    # This test supplies a fully checked cross-pair relation so the
    # two overlapping residual alphabets are distinct. The ordinary
    # selector may legitimately keep them merged under a cheaper
    # partial commutation proof.
    from multigpubfs.commuting_layers import ClassCommutation,alias_independence
    storage=ProofStorage(None)
    relation=ClassCommutation(moves,storage,alias_independence(moves,storage)).refine()
    p=compile_cross_orbit_layers(rows,moves,storage,exact_local_orbits=True,
                                 initial_certificate=relation)
    assert p is not None
    facts=p.cross_orbit
    assert facts["method"]=="local_quotient_components"
    assert facts["independent_components"]==3 and facts["residual_components"]==2
    assert facts["component_orbits"]==[6,6,6,6]
    assert p.layer_sizes()==_hist(4,(1,2,2,1))
    _compare(p,ref)
    print("partial quotient",facts)


def _irreversible_maps(n):
    rows=[((0,),(1,),(2,)) for _ in range(n)]
    moves=tuple(tuple((2,2,2) if f==g else (1,1,2) for f in range(n))
                for g in range(n))
    return rows,moves


def test_noninvertible_components_have_exact_product_without_cancellation():
    for n in (5,7,20):
        rows,moves=_irreversible_maps(n)
        p=compile_cross_orbit_layers(rows,moves,ProofStorage(None),exact_local_orbits=True)
        assert p is not None
        assert p.cross_orbit["method"]=="local_quotient_components"
        assert p.cross_orbit["independent_components"]==n
        assert p.layer_sizes()==tuple(comb(n,d) for d in range(n+1))
        if n<10:_compare(p,_oracle(moves,tuple(map(len,rows))))


def test_noninvertible_physical_matrix_public_and_archive(tmp_path):
    n=7;rows,moves=_irreversible_maps(n);width=3*n
    matrices=[]
    for g in moves:
        mx=[0]*(width*width)
        for f,m in enumerate(g):
            for x,y in enumerate(m):mx[(f*3+y)*width+f*3+x]=1
        matrices.append((mx,2))
    graph=GraphDefinition.matrix(width,1,matrices,[1,0,0]*n)
    ref=graph.exact_layers(2**n)
    p=compile_coupled_matrix_layers(graph)
    _compare(p,ref)
    with open_session(gpus=1,output_root=tmp_path) as s:r=s.bfs(graph,save_all_states=True)
    assert r.execution_backend=="analytic_coupled_matrix"
    assert r.report["coupled_matrix_group_cross_orbit"][0]["independent_components"]==n
    for d,layer in enumerate(ref):assert set(r.iter_states(d))==set(map(tuple,layer))


def test_pairwise_trivial_intersections_not_global_independence():
    # Three distinct involutions in C2 x C2. Each pair's root orbit
    # has trivial intersection but the third is the product of two.
    rows=[tuple((v,) for v in range(4))]*4
    moves=tuple((tuple(v^k for v in range(4)),)*4 for k in (1,2,3))
    p,_=compile_multi_quotient(rows,moves,((0,),(1,),(2,)),ProofStorage(None),0,
                               lambda:((True,True,True),0))
    assert p is None
