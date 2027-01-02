from itertools import product
from math import gcd
from random import Random

from multigpubfs.rooted_cyclic_grade import (
    CyclicGrade,maximal_character,compile_grade,compile_short_returns,packed_grade)


def action(q,z,rows):
    out=list(z)
    for i,b,terms in rows:out[i]=(z[i]+b+sum(a*z[j] for j,a in terms))%q
    return tuple(out)


def exact_layers(q,root,labels):
    cur={root};seen=set(cur);out=[cur]
    while True:
        cur={action(q,z,rows) for z in cur for rows in labels}-seen
        if not cur:return out
        seen|=cur;out.append(cur)


def grade_layers(cert):
    g=cert.grade;n=len(g.divisors);w=n+1;root=(0,)*n
    m=g.period;planes=[0]*m;planes[0]=1;out=[{root}];color=0
    while True:
        target=(color+1)%m;old=planes[target];next_bits=0;next_states=set()
        for rank in range(g.class_size):
            if old>>rank&1:continue
            z=g.unrank(target,rank)
            for a in cert.inverse_matrices:
                parent=tuple((a[i*w+n]+sum(a[i*w+j]*z[j] for j in range(n)))%g.ring for i in range(n))
                p,i=g.rank(parent)
                assert p==color
                if planes[color]>>i&1:
                    next_bits|=1<<rank;next_states.add(z);break
        if not next_states:return out
        planes[target]=next_bits;out.append(next_states);color=target


def test_max_additive_character_against_exhaustive_candidates():
    rng=Random(73134);controls=nontrivial=0
    for q in range(2,10):
        for n in range(1,4):
            for _ in range(100):
                ds=[rng.choice([d for d in range(1,q+1) if q%d==0]) for i in range(n)]
                labels=[]
                for j in range(1+rng.randrange(4)):
                    rows=[]
                    for i,d in enumerate(ds):
                        b=rng.randrange(q//d)*d
                        terms=tuple((k,a) for k,e in enumerate(ds)
                             if (a:=rng.choice([a for a in range(q) if a*e%d==0])))
                        rows.append((i,b,terms))
                    labels.append(tuple(rows))
                result=maximal_character(q,ds,labels)
                vertices=tuple(product(*(range(0,q,d) for d in ds)))
                active=[rows for rows in labels if any(action(q,z,rows)!=z for z in vertices)]
                if not active:
                    assert result is None;continue
                step,c,ids=result
                assert [labels[i] for i in ids]==active
                # Independent actual action test across every admitted state,
                # then exhaustive characters on the effective finite box.
                differences={tuple((y-x)%q for x,y in zip(z,action(q,z,rows))) for z in vertices for rows in active}
                best=1
                for v in product(range(q),repeat=n):
                    increments={sum(x*y for x,y in zip(v,d))%q for d in differences}
                    if len(increments)==1:best=max(best,q//gcd(q,next(iter(increments))))
                assert q//step==best
                assert {sum(x*y for x,y in zip(c,d))%q for d in differences}=={step%q}
                controls+=1;nontrivial+=best>1
    print(controls,nontrivial)
    assert controls==1873 and nontrivial==216


def test_factor_free_grade_chart_actual_mixed_ideal_coordinates():
    rng=Random(7721);count=cases=0
    # No coefficient is a unit modulo six, yet together they are onto.
    g=CyclicGrade.from_character(6,(2,3,1),(1,1,0),1,(0,))
    assert g.period==6 and g.class_size==6 and g.quotient_steps==(3,2,1)
    for q in range(2,19):
        for _ in range(35):
            n=rng.randrange(1,5)
            ds=tuple(rng.choice([d for d in range(1,q+1) if q%d==0]) for i in range(n))
            c=tuple(rng.randrange(q) for i in range(n))
            step=gcd(q,*(a*d for a,d in zip(c,ds)))
            g=CyclicGrade.from_character(q,ds,c,step,(0,))
            if g is None:continue
            actual=set()
            for z in product(*(range(0,q,d) for d in ds)):
                p,i=g.rank(z);assert g.unrank(p,i)==z
                assert (p,i) not in actual;actual.add((p,i));count+=1
            assert len(actual)==g.class_size*g.period
            cases+=1
    print("grade class cases",cases,"rank controls",count)
    assert count>1000 and cases>100


def test_actual_directed_affine_bfs_with_short_inverse_words():
    # Actual source labels are not inverse-closed. Character and positive
    # return words are derived from their operators, not graph metadata.
    for q in (3,5,7,9,11,15):
        labels=(((0,1,()),(1,1,())),((0,1,()),(1,0,((0,1),))))
        g=compile_grade(q,(1,1),labels)
        assert g and g.period==q
        cert=compile_short_returns(g,labels)
        assert cert and cert.radius==q-1
        exact=exact_layers(q,(0,0),labels)
        assert grade_layers(cert)==exact
        assert sum(map(len,exact))==q*q
    # Identity labels on the entire admitted ideal are omitted exactly,
    # including a nonzero coefficient which vanishes on its ideal.
    q=6;ds=(2,3,1)
    rows=(((0,2,()),(1,3,())),((0,0,((1,2),)),),((0,2,()),(1,3,()),(2,1,())))
    g=compile_grade(q,ds,rows)
    assert g and g.period==6 and g.labels==(0,2)
    cert=compile_short_returns(g,rows)
    assert cert and grade_layers(cert)==exact_layers(q,(0,0,0),rows)


def test_packed_source_identity_and_full_nontrivial_return_certificate():
    from multigpubfs import GraphDefinition
    from multigpubfs.rooted_sparse_packed import compile_rooted_sparse_certificate
    q=5
    a=([1,0,1,0,1,1,0,0,1],q)
    b=([1,0,1,1,1,0,0,0,1],q)
    graph=GraphDefinition.matrix(3,1,[a,b],[0,0,1])
    proof=compile_rooted_sparse_certificate(graph)
    assert proof is not None
    cert=packed_grade(proof)
    assert cert and cert.grade.period==q and cert.grade.class_size==q
    assert sum(map(len,grade_layers(cert)))==q*q


def test_return_refusal_does_not_become_universal_impossibility():
    # In Z4, moves +1 and +3 preserve grade two and are direct inverses,
    # despite each individual generator having order four.
    labels=(((0,1,()),),((0,3,()),))
    g=compile_grade(4,(1,),labels)
    assert g and g.period==2
    cert=compile_short_returns(g,labels)
    assert cert and cert.radius==1 and all(w[0]=="word" for w in cert.witnesses)
    assert grade_layers(cert)==exact_layers(4,(0,),labels)
    # A prescribed weaker grade for the directed 4-cycle has no one-step
    # inverse, so overwriting its previous grade plane would be unsound.
    weak=CyclicGrade.from_character(4,(1,),(2,),2,(0,))
    assert compile_short_returns(weak,labels[:1]) is None

def test_normal_capacity_admission_and_physical_terminal_restore(monkeypatch):
    from multigpubfs import GraphDefinition,_topspin
    from multigpubfs.rooted_sparse_packed import compile_rooted_sparse_certificate
    q=5;a=([1,0,1,0,1,1,0,0,1],q);b=([1,0,1,1,1,0,0,0,1],q)
    graph=GraphDefinition.matrix(3,1,[a,b],[0,0,1])
    proof=compile_rooted_sparse_certificate(graph)
    caps={"graded_affine_pull_v1":True};inv=[dict(free_bytes=1<<30)]
    req=_topspin.graded_affine_capacity_request(graph,None,caps,{},[0],inv,deadline=None,
                                               witnessed_capacity_stop=True,proof=proof)
    assert req and req["affine_period"]==5 and req["rank_domain"]==25
    assert req["rotation_full_domain"] is False and req["orbit_reachable_states"] is None
    assert _topspin.graded_affine_capacity_request(graph,None,caps,{},[0],inv,deadline=None,proof=proof) is None
    cert=packed_grade(proof);g=cert.grade
    for z in product(range(q),repeat=2):
        raw=z[0]+q*z[1]
        state=_topspin._decode_ids([raw],1,graph.start,req["rank_layout"],req["rank_domain"],req)[0]
        assert state==[z[0],z[1],1]
    plan=req["graded_plan"];arena=4*5*plan["owner_word_ends"][0]
    receipt=dict(graded_affine=True,frontier_peak_bytes=arena,allocated_bytes=list(plan["allocation_bytes"]))
    observed=_topspin._observed_allocation(req,receipt,1)
    assert observed["arena_bytes_by_rank"]==[arena] and observed["bits"]==1
    other=GraphDefinition.matrix(3,1,[a,b],[0,1,1])
    assert _topspin.graded_affine_capacity_request(other,None,caps,{},[0],inv,deadline=None,
                            witnessed_capacity_stop=True,proof=proof) is None
