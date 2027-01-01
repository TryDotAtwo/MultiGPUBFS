from itertools import product
from random import Random
from struct import iter_unpack
from multigpubfs.graph_definition import GraphDefinition
from multigpubfs.future_image_credit import NestedImageCover
from multigpubfs.future_cover_wire import compile_future_wire


def _wire_member(wire,x):
    if wire.modulus and any(v<0 or v>=wire.modulus for v in x):
        return False
    images=list(iter_unpack("<II",wire.image_bytes))
    constraints=list(iter_unpack("<QII",wire.constraint_bytes))
    terms=list(iter_unpack("<IIQ",wire.term_bytes))
    for begin,count in images:
        good=True
        for d,tbegin,tcount in constraints[begin:begin+count]:
            d=d or 1<<64
            for j in range(wire.columns):
                if sum(a*x[i*wire.columns+j] for i,reserved,a in terms[tbegin:tbegin+tcount])%d:
                    good=False;break
            if not good:break
        if good:return True
    return False


def test_wire_descriptors_reproduce_exact_membership():
    rng=Random(17)
    for q in range(2,8):
        n=2;m=2
        for _ in range(8):
            moves=[([rng.randrange(-3,4) for _ in range(n*n)],q) for _ in range(3)]
            g=GraphDefinition.matrix(n,m,moves,[1,0,0,1])
            step=NestedImageCover(g).advance(fibers=False)
            wire=compile_future_wire(step)
            assert len(wire.term_bytes)==16*wire.term_count
            for x in product(range(q),repeat=n*m):
                assert _wire_member(wire,x)==step.may_receive(x,1)


def test_word_ring_modulus_sentinel_preserves_full_divisor():
    g=GraphDefinition.matrix(2,1,[([0,0,0,1],0)],[1,-1])
    step=NestedImageCover(g).advance(fibers=False)
    wire=compile_future_wire(step)
    assert wire.modulus==0
    assert any(d==0 for d,_,_ in iter_unpack("<QII",wire.constraint_bytes))
    for x in ((0,-1),(1,0),(-2**63,2**63-1)):
        assert _wire_member(wire,x)==step.may_receive(x,1)
