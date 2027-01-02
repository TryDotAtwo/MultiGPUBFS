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
