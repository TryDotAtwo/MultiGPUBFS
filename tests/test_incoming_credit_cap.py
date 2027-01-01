from collections import Counter
from itertools import product
from random import Random
from multigpubfs.graph_definition import GraphDefinition
from multigpubfs.incoming_credit import incoming_credit_cap,modular_kernel_size


def test_kernel_cardinality_over_prime_and_composite_rings():
    rng=Random(31)
    for q in range(1,13):
        for n in range(1,4):
            for _ in range(20):
                a=[rng.randrange(-15,16) for i in range(n*n)]
                exact=sum(all(sum(a[i*n+j]*x[j] for j in range(n))%q==0 for i in range(n))
                          for x in product(range(q),repeat=n))
                assert modular_kernel_size(a,n,q)==exact
                assert modular_kernel_size(a,n,q,limit=10)==min(exact,11)


def test_mixed_domains_singular_wrap_and_exceptional_root():
    rng=Random(57)
    for n,m in ((2,1),(2,2),(3,1)):
        for _ in range(30):
            root=[rng.randrange(-3,6) for _ in range(n*m)]
            moves=[]
            for k in range(3):
                a=[rng.choice([-2**63,2**63-1,-3,-1,0,1,2,4])
                   for _ in range(n*n)]
                moves.append((a,rng.randrange(2,6)))
            graph=GraphDefinition.matrix(n,m,moves,root)
            maximum=max(q for _,q in moves)
            domain=list(product(range(maximum),repeat=n*m))
            if tuple(root) not in domain:
                domain.append(tuple(root))
            counts=Counter(tuple(GraphDefinition._multiply(a,x,n,m,q)) for x in domain for a,q in moves)
            certificate=incoming_credit_cap(graph)
            assert certificate.upper is not None
            assert max(counts.values())<=certificate.upper


def test_uniform_singular_and_duplicate_label_caps():
    # rank one mod 6, kernel 12 for two variables; two columns give 144.
    graph=GraphDefinition.matrix(2,2,[([2,0,0,0],6),([2,0,0,0],6)],[1,2,3,4])
    cert=incoming_credit_cap(graph)
    assert cert.per_label==(144,144)
    assert cert.upper==288
    assert cert.counter_bits==9
    assert incoming_credit_cap(graph,max_counter=255).upper is None


def test_word_ring_unimodular_and_singular():
    graph=GraphDefinition.matrix(2,1,[([1,2,0,1],0),([2,0,0,1],0)],[0,-1])
    cert=incoming_credit_cap(graph)
    assert cert.per_label==(1,2)
    assert cert.upper==3
    assert cert.modes==("word_ring","word_ring")
