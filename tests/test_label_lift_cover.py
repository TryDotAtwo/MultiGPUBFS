from itertools import product
from random import Random
from multigpubfs import GraphDefinition
from multigpubfs.label_lift_cover import LabelLiftCover
from multigpubfs.algebraic_page_reference import traverse_algebraic_pages
from multigpubfs.credit_page_envelope import CreditPageEnvelope


def physical(a,x,n,m,q):
    # Independent signed modulo-2^64 oracle, not the image algebra.
    def digit(i,j):
        value=sum(a[i*n+k]*x[k*m+j] for k in range(n))%(1<<64)
        if value>=1<<63:value-=1<<64
        return value%q if q else value
    return tuple(digit(i,j) for i in range(n) for j in range(m))


def test_lift_coprime_chain_and_auto_capacity():
    n=32
    a=[int(i==j+1) for i in range(n) for j in range(n)]
    graph=GraphDefinition.matrix(n,1,[(a,2),(a,3)],[1]+[0]*(n-1))
    base=traverse_algebraic_pages(graph,page_extent=1,future=False)
    assert base.complete and base.peak_reserved_rows==n+1
    plain=traverse_algebraic_pages(graph,page_extent=1,max_pages=3,future=False)
    assert not plain.complete
    result=traverse_algebraic_pages(graph,page_extent=1,max_pages=3,cover="auto")
    assert result.complete and result.layers==base.layers
    assert result.peak_reserved_rows==3 and result.retired_pages==n-2
    # Reusable page summaries must not use q as a physical upper bound.
    for strategy in ("gcd","affine"):
        current=traverse_algebraic_pages(graph,page_extent=1,max_pages=3,
            cover="lift",proof_strategy=strategy)
        assert current.complete and current.layers==base.layers


def test_label_ranges_even_when_global_gcd_is_one():
    graph=GraphDefinition.matrix(1,1,[([1],3),([2],4)],[3])
    p=LabelLiftCover(graph)
    s=p.advance()
    assert s.ring==12
    assert not s.may_receive([3],1)
    assert all(s.may_receive([v],1) for v in (0,1,2))
    assert CreditPageEnvelope.compile([(3,)]).future_dead(s,1)


def test_mixed_lifts_against_independent_word_oracle():
    rng=Random(39467)
    checks=0
    for mods in ((2,3),(3,4),(4,6),(5,7),(0,3),(0,4),(6,9),(0,0)):
        for trial in range(25):
            n=2;m=2
            moves=[(tuple(rng.randint(-3,3) if trial%2==0 else
                          rng.randint(-(1<<63),(1<<63)-1) for _ in range(n*n)),q) for q in mods]
            root=tuple(rng.randint(-4,4) if trial%3 else
                       rng.choice([-(1<<63),(1<<63)-1]) for _ in range(n*m))
            graph=GraphDefinition.matrix(n,m,[(list(a),q) for a,q in moves],list(root))
            builder=LabelLiftCover(graph)
            # Committed source depth must be old enough for the exact
            # suffix argument; check physical words at and beyond it.
            states={root}
            for step in range(1,6):
                states={physical(a,x,n,m,q) for x in states for a,q in moves}
                cert=builder.advance()
                depth=max(cert.earliest_next_depth,step-1)
                targets=states
                if depth>=step:
                    targets={physical(a,x,n,m,q) for x in states for a,q in moves}
                assert all(cert.may_receive(x,depth) for x in targets), (mods,trial,step)
                checks+=len(targets)
    assert checks>2000


def test_page_range_summary_conservative_on_mixed_branches():
    graph=GraphDefinition.matrix(2,1,[([0,0,1,0],3),([2,0,0,0],4)],[1,3])
    step=LabelLiftCover(graph).advance()
    states=list(product(range(-1,5),repeat=2))
    for a in states:
        for b in states:
            envelope=CreditPageEnvelope.compile([a,b])
            if envelope.future_dead(step,1):
                assert not step.may_receive(a,1) and not step.may_receive(b,1)
