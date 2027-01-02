from itertools import product
from math import prod
from random import Random

from multigpubfs.rooted_translation_bound import rooted_translation_bound


def step(x,rows,q):
    out=list(x)
    for i,b,terms in rows:out[i]=(x[i]+b+sum(a*x[j] for j,a in terms))%q
    return tuple(out)


def orbit(q,r,labels):
    visited={tuple([0]*r)};front=set(visited)
    while front:
        front={step(x,rows,q) for x in front for rows in labels}-visited
        visited|=front
    return visited


def pure(q,ds,rows):
    return all(a*ds[j]%q==0 for _,_,terms in rows for j,a in terms)


def test_translation_subgroup_and_exact_orbit_against_independent_bfs():
    # Arbitrary valid sparse affine maps on ideal products; compare the
    # claimed subgroup and closure to two separately enumerated orbits.
    rng=Random(8191);checks=closed=proper=0
    for q in range(2,9):
        ds_options=[d for d in range(1,q+1) if q%d==0]
        for case in range(32):
            r=3;ds=tuple(rng.choice(ds_options) for _ in range(r))
            labels=[]
            for label in range(4):
                rows=[]
                for i,d in enumerate(ds):
                    b=rng.randrange(q//d)*d
                    terms=[]
                    if label>=2 and case%3:
                        for j,e in enumerate(ds):
                            if rng.randrange(2):
                                a=rng.choice([k for k in range(q) if k*e%d==0])
                                if a:terms.append((j,a))
                    if b or terms:rows.append((i,b,tuple(terms)))
                labels.append(tuple(rows))
            translation=[rows for rows in labels if pure(q,ds,rows)]
            h=orbit(q,r,translation);full=orbit(q,r,labels)
            bound=rooted_translation_bound(q,ds,labels,mode="subgroup")
            assert bound.count==len(h)
            assert bound.exact_orbit==(h==full)
            assert bound.count<=prod(q//d for d in ds)
            adaptive=rooted_translation_bound(q,ds,labels)
            assert adaptive.count<=len(full)
            if adaptive.exact_orbit:assert adaptive.count==len(full)
            checks+=1;closed+=bound.exact_orbit;proper+=len(h)<len(full)
    assert checks==224 and closed and proper


def test_quotient_correlation_and_nonunit_identity():
    # First coordinate is a free axis; the second/third have an order-three
    # correlated generator. The nonzero delta term 3*z_1 is identically
    # zero on its even ideal, hence this label really IS translation.
    q=6;ds=(1,2,2)
    labels=(((0,1,()),),((1,2,()),(2,4,((1,3),))))
    p=rooted_translation_bound(q,ds,labels)
    assert p.count==18 and p.exact_orbit
    assert len(orbit(q,3,labels))==18
    # Nontranslation preserves the diagonal correlation under multiplying
    # both coordinates by two; dropping one breaks it.
    preserve=((1,0,((1,1),)),(2,0,((2,1),)))
    disrupt=((1,0,((1,1),)),)
    for extra,exact in ((preserve,True),(disrupt,False)):
        p=rooted_translation_bound(q,ds,labels+(extra,),mode="subgroup")
        assert p.count==18 and p.exact_orbit==exact


def test_axis_lower_without_expensive_correlation_when_no_decision_changes():
    # The nontranslation bias is outside the translation product ideal.
    # Correlated translation order cannot fill the box or cross u64.
    labels=(((0,2,()),(1,2,())),((2,1,((2,1),)),))
    p=rooted_translation_bound(6,(1,1,1),labels)
    assert p.mode=="axis" and p.count==1 and not p.exact_orbit
    full=rooted_translation_bound(6,(1,1,1),labels,mode="subgroup")
    assert full.count==3 and not full.exact_orbit


def test_existing_packed_proofs_prove_proper_orbit_without_new_discovery():
    from multigpubfs import GraphDefinition
    from multigpubfs.rooted_sparse_packed import compile_rooted_sparse_certificate
    from multigpubfs.matrix_residue import compile_matrix_residue
    from multigpubfs.affine_packed import certificate
    from multigpubfs.rooted_translation_bound import packed_translation_bound
    from test_rooted_sparse_packed import synchrony_graph
    q=5
    translate=[1,0,1,0,1,2,0,0,1]
    preserve=[2,0,0,0,2,0,0,0,1]
    disrupt=[2,0,0,0,1,0,0,0,1]
    for other,exact,count in ((preserve,True,5),(disrupt,True,25),([0,0,0,0,1,0,0,0,1],False,5)):
        g=GraphDefinition.matrix(3,1,[(translate,q),(other,q)],[0,0,1])
        for p in (compile_rooted_sparse_certificate(g),
                  certificate(g,compile_matrix_residue(g,packed=True,packed_extended=True))):
            x=packed_translation_bound(p)
            assert x.count==count and x.exact_orbit==exact
            if exact:assert x.count==sum(map(len,g.exact_layers(100)))
            assert packed_translation_bound(p,deadline=0) is None
    g=synchrony_graph(3,3,5)
    p=compile_rooted_sparse_certificate(g,synchronize=True)
    x=packed_translation_bound(p)
    assert x.exact_orbit and x.count==5**3
