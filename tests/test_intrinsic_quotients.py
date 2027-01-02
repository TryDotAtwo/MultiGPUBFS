from itertools import permutations,product
from random import Random
from math import prod
from multigpubfs.intrinsic_quotients import decompose_local_maps
from multigpubfs.structural_storage import ProofStorage


def _validate(q,moves):
    n=len(moves[0]);assert q is not None and prod(q.radices)==n and sum(q.radices)<n
    tuples=set()
    for x in range(n):
        code=q.encode(x);tuples.add(code)
        assert q.decode(code)==x
        for label,m in enumerate(moves):
            child=tuple(a[v] for a,v in zip(q.moves[label],code))
            assert q.decode(child)==m[x]
    assert tuples==set(product(*(range(r) for r in q.radices)))


def _regular_product(k):
    S=tuple(permutations(range(3)));idx={p:i for i,p in enumerate(S)}
    a=tuple(idx[tuple((1,0,2)[v] for v in p)] for p in S)
    b=tuple(idx[tuple((1,2,0)[v] for v in p)] for p in S)
    states=tuple(product(range(6),repeat=k));ids={p:i for i,p in enumerate(states)}
    return tuple(tuple(ids[tuple(m[v] if j==f else v for j,v in enumerate(x))] for x in states)
                 for f in range(k) for m in (a,b))


def test_general_nonabelian_intrinsic_quotient_lattice():
    for k,lease in ((1,1000),(2,19440)):
        moves=_regular_product(k)
        q=decompose_local_maps(moves,ProofStorage(None),lease=lease)
        _validate(q,moves)
        assert sum(q.radices)==5*k==q.facts["arithmetic_lower_bound"]
        assert q.facts["proof_work"]<=lease
        if k==2:assert q.facts["join_trials"]>0
    receipt={};moves=_regular_product(2)
    q=decompose_local_maps(moves,ProofStorage(None),lease=5184,receipt=receipt)
    if q is not None:_validate(q,moves)
    assert receipt["work"]<=5184


def test_refuses_nested_nonproduct_and_nonreversible():
    cyclic=(tuple((x+1)%8 for x in range(8)),)
    assert decompose_local_maps(cyclic,ProofStorage(None),lease=10**5) is None
    assert decompose_local_maps(((0,)*6,),ProofStorage(None),lease=10**5) is None
    assert decompose_local_maps(((1,0,2,3,4,5),),ProofStorage(None),lease=10**5) is None
    assert decompose_local_maps(_regular_product(1),ProofStorage(None),lease=0) is None


def test_random_transitive_maps_no_false_product():
    rng=Random(293)
    for n in (6,8,9,10,12,15):
        for _ in range(5):
            cycle=tuple((i+1)%n for i in range(n))
            moves=(cycle,tuple(rng.sample(range(n),n)))
            q=decompose_local_maps(moves,ProofStorage(None),lease=n*n*len(moves)*4)
            if q is not None:_validate(q,moves)
