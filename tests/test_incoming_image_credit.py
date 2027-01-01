from collections import Counter
from itertools import product
from random import Random
from multigpubfs.graph_definition import GraphDefinition
from multigpubfs.incoming_image_credit import ResidueImage,compile_image_credit


def test_residue_image_membership_composite_and_prime():
    rng=Random(97)
    for q in range(2,8):
        for n in range(1,4):
            domain=list(product(range(q),repeat=n))
            for _ in range(10):
                a=[rng.randrange(-8,9) for i in range(n*n)]
                image={tuple(sum(a[i*n+j]*x[j] for j in range(n))%q for i in range(n)) for x in domain}
                proof=ResidueImage.compile(a,n,q)
                assert proof.cardinality==len(image)
                for y in domain:
                    assert proof.contains(y,1)==(y in image)


def test_source_cover_bounds_all_reachable_occurrences():
    rng=Random(71)
    for n,m in ((2,1),(2,2),(3,1)):
        for _ in range(20):
            q=rng.randrange(2,7)
            moves=[([rng.randrange(-3,4) for i in range(n*n)],q) for j in range(3)]
            root=[rng.randrange(-1,q+1) for i in range(n*m)]
            g=GraphDefinition.matrix(n,m,moves,root)
            reachable=set().union(*[set(map(tuple,layer)) for layer in g.exact_layers(2000)])
            counts=Counter(tuple(GraphDefinition._multiply(a,x,n,m,q)) for x in reachable for a,_ in moves)
            cheap=compile_image_credit(g,pair_products=False)
            plan=compile_image_credit(g)
            assert plan.upper<=cheap.upper<=plan.ambient_upper
            for y,count in counts.items():
                assert count<=plan.cap(y)<=plan.upper
                assert plan.cap(y)<=cheap.cap(y)


def test_projection_source_cover_tightens_bits_and_zero_cap():
    n=20
    moves=[]
    for i in range(n):
        a=[0]*(n*n);a[i*n+i]=1;moves.append((a,2))
    graph=GraphDefinition.matrix(n,1,moves,[1]*n)
    cheap=compile_image_credit(graph,pair_products=False)
    plan=compile_image_credit(graph)
    assert plan.ambient_upper==20*2**19
    assert plan.source_image_count==20
    assert plan.source_union_bound==21
    assert plan.upper==421
    assert cheap.cap([0]*n)==420
    assert plan.cap([0]*n)==400
    assert plan.upper.bit_length()==9
    assert plan.ambient_upper.bit_length()==24


def test_nonuniform_or_uncertified_wrap_stays_on_fallback():
    assert compile_image_credit(GraphDefinition.matrix(1,1,[([1],2),([1],3)],[1])) is None
    assert compile_image_credit(GraphDefinition.matrix(1,1,[([2**63-1],3)],[1])) is None


def test_exceptional_root_wrap_can_escape_linear_image_once():
    g=GraphDefinition.matrix(1,1,[([3],3)],[2**63-1])
    plan=compile_image_credit(g)
    reachable=set().union(*[set(map(tuple,layer)) for layer in g.exact_layers(20)])
    counts=Counter(tuple(GraphDefinition._multiply([3],x,1,1,3)) for x in reachable)
    assert reachable=={(2**63-1,),(2,),(0,)}
    for x,c in counts.items():
        assert plan.cap(x)>=c
    assert plan.cap((0,))==2
