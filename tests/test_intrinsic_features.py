from itertools import product
from random import Random
from math import prod
import pytest
from multigpubfs.intrinsic_features import compile_local_features
from multigpubfs.intrinsic_quotients import decompose_local_maps
from multigpubfs.structural_storage import ProofStorage
from test_intrinsic_quotients import _regular_product


def check_features(f,moves):
    n=len(moves[0])
    assert prod(f.radices)==n
    assert set(f.lookup)==set(product(*(range(r) for r in f.radices)))
    for x in range(n):
        assert f.decode(f.encode(x))==x
        for m,g in zip(moves,range(len(moves))):
            for a in f.factors:
                row=a.rows[a.partition[x]]
                assert tuple(row[i] for i in a.gathers[g])==a.rows[a.partition[m[x]]]


@pytest.mark.parametrize("k",[1,2])
def test_coloring_full_stabilizer_and_cartesian_products(k):
    moves=_regular_product(k)
    q=decompose_local_maps(moves,ProofStorage(None),lease=20000)
    receipt={}
    f=compile_local_features(moves,q,ProofStorage(None),lease=10000,receipt=receipt)
    assert f.width==3*k and receipt["work"]==f.work<=10000
    check_features(f,moves)
    assert compile_local_features(moves,q,ProofStorage(None),lease=0,receipt=receipt) is None
    assert receipt["work"]==0
    with pytest.raises(ValueError,match="FEATURE_CHART_SOURCE"):
        compile_local_features(moves[::-1],q,ProofStorage(None),lease=10000)


def test_nonregular_product_action_cannot_invent_an_independent_colored_orbit():
    rng=Random(79)
    for a,b in ((3,4),(3,5),(4,4)):
        states=tuple(product(range(a),range(b)));ids={x:i for i,x in enumerate(states)}
        moves=[]
        for k,n in enumerate((a,b)):
            for local in (tuple((i+1)%n for i in range(n)),tuple(rng.sample(range(n),n))):
                moves.append(tuple(ids[tuple(local[v] if j==k else v for j,v in enumerate(x))] for x in states))
        moves=tuple(moves)
        q=decompose_local_maps(moves,ProofStorage(None),lease=100000)
        if q:
            f=compile_local_features(moves,q,ProofStorage(None),lease=100000)
            if f:
                assert f.width<sum(q.radices)
                check_features(f,moves)


def _alternating_four():
    from itertools import permutations
    A=tuple(p for p in permutations(range(4))
            if sum(p[i]>p[j] for i in range(4) for j in range(i+1,4))%2==0)
    ids={p:i for i,p in enumerate(A)}
    return tuple(tuple(ids[tuple(g[i] for i in p)] for p in A)
                 for g in ((1,2,0,3),(1,0,3,2)))


def test_incomplete_finest_orbit_can_have_full_coarsening():
    moves=_alternating_four()
    q=decompose_local_maps(moves,ProofStorage(None),lease=10000)
    assert q.radices==(4,3)
    assert compile_local_features(moves,q,ProofStorage(None),lease=10000) is None
    receipt={}
    f=compile_local_features(moves,q,ProofStorage(None),lease=10000,receipt=receipt,coarsen=True)
    assert f.width==4 and f.radices==(12,)
    assert sorted(f.factors[0].rows[0])==[0,0,1,2]
    check_features(f,moves)
    assert receipt["work"]<=10000


def test_actual_redundant_native_action_accepts_coarsening():
    from multigpubfs import GraphDefinition
    from multigpubfs.schreier_digits import compile_schreier_product_graph,restore_schreier_product_graph
    maps=_alternating_four();k=8;w=12*k;moves=[]
    for g in range(3):
        gather=[0]*(2*w)
        for f in range(2):
            for x in range(12):
                for z in range(k):
                    a=f*w+x*k+z
                    b=f*w+(maps[g][x]*k+z if g<2 else x*k+(z+1)%k)
                    gather[b]=a
        moves.append(gather)
    source=GraphDefinition.permutation(moves,([1]*k+[0]*(w-k))*2)
    old=compile_schreier_product_graph(source,ProofStorage(None),coarsen=False)
    new=compile_schreier_product_graph(source,ProofStorage(None),direct=False)
    assert old.graph.state_elements==7 and new.graph.state_elements==4
    assert new.hull_size==12 and new.proof()["kind"]=="schreier-product-v4"
    assert restore_schreier_product_graph(source,new.proof()).proof()==new.proof()
    for expected,actual in zip(source.exact_layers(12),new.graph.exact_layers(12),strict=True):
        assert set(map(tuple,expected))=={tuple(new.decode(x)) for x in actual}
        for x in actual:assert new.encode(new.decode(x))==list(x)


def test_coarsening_cannot_spend_shared_lease_needed_by_later_finest_chart():
    from types import SimpleNamespace
    from multigpubfs.schreier_digits import IntrinsicDigitBlocks,refine_feature_blocks
    locals_ = (_alternating_four(),_regular_product(1))
    charts=tuple(decompose_local_maps(m,ProofStorage(None),lease=10000) for m in locals_)
    base=SimpleNamespace(moves=tuple(zip(*locals_)),codec=SimpleNamespace(domain=72),
                         rows=tuple(tuple((j,) for j in range(len(m[0]))) for m in locals_))
    blocks=IntrinsicDigitBlocks(base,charts,(),(),{})
    baseline=[];work=0;wrapper=0
    for maps,chart in zip(locals_,charts):
        receipt={};f=compile_local_features(maps,chart,ProofStorage(None),lease=10000,receipt=receipt)
        work+=receipt["work"];baseline.append(f)
        wrapper+=2*sum(f.radices) if f is not None else sum(chart.radices)*(1+len(maps))
    assert baseline[0] is None and baseline[1].width==3
    lease=work+wrapper
    old=refine_feature_blocks(blocks,ProofStorage(None),lease=lease,coarsen=False)
    same=refine_feature_blocks(blocks,ProofStorage(None),lease=lease,coarsen=True)
    assert same.widths==old.widths==(4,3,3)
    assert same.facts["work"]==lease
    partial=refine_feature_blocks(blocks,ProofStorage(None),lease=lease+1,coarsen=True)
    assert partial.widths==same.widths and partial.facts["work"]<=lease+1
    improved=refine_feature_blocks(blocks,ProofStorage(None),lease=lease+1000,coarsen=True)
    assert improved.widths==(4,3) and improved.facts["work"]<=lease+1000
    for maps,chart in zip(locals_,improved.charts):check_features(chart,maps)


def test_coarsening_orders_by_certified_width_lower_bound():
    # Regular A5, natural five-position quotient and a twelve-position
    # quotient. A full multiset of five positions with one repeated
    # symbol has 60 rows; the optimistic width bound prioritizes it.
    gs=((1,2,3,4,0),(1,2,0,3,4));group=[tuple(range(5))];ids={group[0]:0}
    for x in group:
        for g in gs:
            y=tuple(g[i] for i in x)
            if y not in ids:ids[y]=len(group);group.append(y)
    moves=tuple(tuple(ids[tuple(g[i] for i in x)] for x in group) for g in gs)
    q=decompose_local_maps(moves,ProofStorage(None),lease=10**6)
    assert q.radices==(12,5)
    receipt={};f=compile_local_features(moves,q,ProofStorage(None),lease=10000,receipt=receipt,coarsen=True)
    assert f.width==5 and f.radices==(60,) and receipt["work"]<=10000
    check_features(f,moves)
