from collections import Counter
from itertools import product
from random import Random
import pytest
from multigpubfs.graph_definition import GraphDefinition
from multigpubfs.future_image_credit import ModuleBasis,NestedImageCover,LinearModuleEnvelope
from multigpubfs.future_credit_reference import traverse_credit_reference


def test_rectangular_module_basis_exact_over_composite_rings():
    rng=Random(19)
    for q in range(2,8):
        for n in range(1,4):
            for c in range(5):
                for _ in range(10):
                    a=[rng.randrange(-10,11) for i in range(n*c)]
                    b=ModuleBasis.compile(a,n,c,q)
                    expected={tuple(sum(a[i*c+j]*x[j] for j in range(c))%q for i in range(n))
                              for x in product(range(q),repeat=c)}
                    actual={tuple(sum(b.values[i*b.columns+j]*x[j] for j in range(b.columns))%q for i in range(n))
                            for x in product(range(q),repeat=b.columns)}
                    assert actual==expected and b.image.cardinality==len(expected)
                    assert b.columns<=n


def test_nested_future_caps_against_independent_remaining_sources():
    rng=Random(41)
    for n,m in ((2,1),(2,2),(3,1)):
        for _ in range(12):
            q=rng.randrange(2,6)
            moves=[([rng.randrange(-2,3) for i in range(n*n)],q) for j in range(3)]
            g=GraphDefinition.matrix(n,m,moves,[rng.randrange(-1,q+1) for i in range(n*m)])
            layers=g.exact_layers(1000)
            for variant in (NestedImageCover,LinearModuleEnvelope):
                builder=variant(g)
                step=None
                for depth in range(1,len(layers)+1):
                    while not builder.fixed and builder.level+builder.offset<=depth:
                        step=builder.advance(fibers=True)
                    assert step is not None and step.earliest_next_depth<=depth
                    remaining=[tuple(x) for layer in layers[depth:] for x in layer]
                    counts=Counter(tuple(GraphDefinition._multiply(a,x,n,m,q)) for x in remaining for a,_ in moves)
                    for y,count in counts.items():
                        assert step.cap(y,10**9,depth)>=count
                    # For zero-only paths every query at an earlier
                    # inadmissible depth must explicitly reject.
                    if step.earliest_next_depth>1:
                        with pytest.raises(ValueError,match="CREDIT_FUTURE_DEPTH"):
                            step.cap((0,)*(n*m),10**9,step.earliest_next_depth-1)


def test_exceptional_wrapped_first_transition_offsets_future_depth():
    g=GraphDefinition.matrix(1,1,[([3],3)],[2**63-1])
    for variant in (NestedImageCover,LinearModuleEnvelope):
        b=variant(g)
        assert b.offset==1
        s=b.advance()
        assert s.earliest_next_depth==1
        assert s.cap((0,),100,1)>=1
        if not b.fixed:
            s=b.advance()
            with pytest.raises(ValueError,match="CREDIT_FUTURE_DEPTH"):
                s.cap((0,),100,1)
            assert s.cap((0,),100,2)>=1


def _shift(n):
    a=[0]*(n*n)
    for i in range(1,n):a[i*n+i-1]=1
    return GraphDefinition.matrix(n,1,[(a,2)],[1]+[0]*(n-1))


def test_capacity_admission_future_credit_chain():
    n=24;g=_shift(n)
    exact=tuple(frozenset(map(tuple,x)) for x in g.exact_layers(n+2))
    baseline=traverse_credit_reference(g)
    rejected=traverse_credit_reference(g,capacity=2)
    for kind in ("auto","span","union"):
        actual=traverse_credit_reference(g,capacity=2,future=True,cover=kind)
        assert actual.complete and actual.layers==exact
        assert actual.peak_detector<=2 and actual.retired_by_certificate>0
    assert baseline.peak_detector==n+1
    assert not rejected.complete


def test_span_refusal_then_union_exact_capacity_fallback():
    n=4;moves=[]
    for i in range(n):
        a=[0]*(n*n);a[i*n+i]=1;moves.append((a,2))
    g=GraphDefinition.matrix(n,1,moves,[1]*n)
    span=traverse_credit_reference(g,capacity=n+1,future=True,cover="span")
    auto=traverse_credit_reference(g,capacity=n+1,future=True)
    expected=tuple(frozenset(map(tuple,x)) for x in g.exact_layers(20))
    assert not span.complete
    assert auto.complete and auto.layers==expected
    assert auto.peak_detector==n+1
    assert any(x[0]=="span" and x[2]=="step" for x in auto.cover_decisions)
    assert any(x[0]=="union" and x[2]=="retired" for x in auto.cover_decisions)


def test_fixed_zero_cover_can_upgrade_fibers_without_depth_change():
    g=GraphDefinition.matrix(2,1,[([1,0,0,1],2)],[1,0])
    for variant in (NestedImageCover,LinearModuleEnvelope):
        b=variant(g)
        zero=b.advance(fibers=False)
        assert zero.fixed
        exact=b.advance(fibers=True)
        assert exact.fixed and exact.label_fibers is not None
        assert exact.earliest_next_depth==zero.earliest_next_depth
        assert exact.cap((1,0),100,1)==1
