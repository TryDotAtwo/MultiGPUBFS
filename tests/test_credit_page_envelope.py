from random import Random
from multigpubfs.credit_page_envelope import CreditPageEnvelope
from multigpubfs.incoming_image_credit import ResidueImage
from multigpubfs.future_image_credit import NestedImageCover
from multigpubfs.graph_definition import GraphDefinition


def test_page_gcd_certificate_never_excludes_a_member():
    rng=Random(31)
    for q in range(2,8):
        for n in range(1,4):
            for _ in range(200):
                a=[rng.randrange(-6,7) for i in range(n*n)]
                im=ResidueImage.compile(a,n,q)
                page=[tuple(rng.randrange(q) for i in range(n)) for t in range(rng.randrange(1,5))]
                env=CreditPageEnvelope.compile(page)
                if env.excludes(im,1):
                    assert not any(im.contains(x,1) for x in page)


def test_page_wide_future_zero_and_inconclusive_mixed_page():
    # Projection kills the first coordinate, so all states with x0=1
    # are excluded from every future target image after root expansion.
    g=GraphDefinition.matrix(2,1,[([0,0,0,1],2)],[1,1])
    step=NestedImageCover(g).advance(fibers=False)
    assert CreditPageEnvelope.compile([(1,0),(1,1)]).future_dead(step,1)
    assert not CreditPageEnvelope.compile([(0,0),(1,1)]).future_dead(step,1)


def test_coordinate_product_envelope_does_not_assume_correlation():
    # Image is the line x0=x1; page lies on the other affine coset.
    im=ResidueImage.compile([1,0,1,0],2,2)
    page=[(0,1),(1,0)]
    assert not any(im.contains(x,1) for x in page)
    # Coordinate differences permit both coordinates independently.
    assert not CreditPageEnvelope.compile(page).excludes(im,1)


def test_correlated_affine_page_certificate():
    from multigpubfs.credit_page_envelope import AffinePageEnvelope
    im=ResidueImage.compile([1,0,1,0],2,2)
    page=[(0,1),(1,0)]
    assert AffinePageEnvelope.compile(page,2,1,2).excludes(im,1)
    assert not AffinePageEnvelope.compile([*page,(0,0)],2,1,2).excludes(im,1)


def test_affine_page_certificates_against_individual_membership():
    from multigpubfs.credit_page_envelope import AffinePageEnvelope
    rng=Random(77)
    for q in range(2,7):
        for n in range(1,4):
            for _ in range(30):
                a=[rng.randrange(-6,7) for i in range(n*n)]
                im=ResidueImage.compile(a,n,q)
                page=[tuple(rng.randrange(q) for i in range(n)) for t in range(rng.randrange(1,7))]
                env=AffinePageEnvelope.compile(page,n,1,q)
                if env.excludes(im,1):
                    assert not any(im.contains(x,1) for x in page)


def test_monotone_cursor_never_rechecks_proven_dead_prefix():
    from multigpubfs.credit_page_envelope import MonotonePageProof
    from multigpubfs.future_image_credit import FutureCreditStep
    # Distinct valid future certificates, not necessarily nested as
    # ambient covers. Once a prior zero proof is valid it remains so.
    class Control:
        earliest_next_depth=1
        def __init__(self,live):self.live=set(live)
        def may_receive(self,target,depth,check=None):return target in self.live
    rows=((0,),(1,),(2,),(3,))
    p=MonotonePageProof(rows)
    a=Control({(2,),(3,)})
    assert not p.check(a,1)
    assert p.cursor==2 and p.row_queries==3
    assert not p.check(a,2) and p.row_queries==3
    # A later weaker cover may include 0 again, but actual future
    # arrivals cannot resurrect a previously certified zero.
    b=Control({(0,),(3,)})
    assert not p.check(b,3)
    assert p.cursor==3 and p.row_queries==5
    assert p.check(Control({(0,)}),4)
    assert p.row_queries==6
