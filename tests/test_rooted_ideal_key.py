from itertools import product
from random import Random
from math import gcd
import pytest

from multigpubfs import GraphDefinition
from multigpubfs.rooted_ideal_key import least_ideal_key,idealize_rooted_certificate
from multigpubfs.rooted_sparse_packed import compile_rooted_sparse_certificate
from multigpubfs.affine_packed import validate_certificate,native_program_geometry


def ideal_graph(q=60,orders=(2,3,4,5,6,10)*4):
    n=len(orders)+2;root=[i%q for i in range(n-1)]+[1];moves=[]
    for i,o in enumerate(orders):
        a=[int(j==k) for j in range(n) for k in range(n)]
        a[i*n+n-1]=q//o;moves.append((a,q))
    # A nonzero dependency of the first coordinate is zero on its ideal:
    # simple support considers the last data row varying, but it is fixed.
    a=[int(j==k) for j in range(n) for k in range(n)]
    a[(n-2)*n]=orders[0]
    a[(n-2)*n+n-1]=(-orders[0]*root[0])%q
    moves.append((a,q))
    return GraphDefinition.matrix(n,1,moves,root)


def test_least_closed_ideal_box_vs_all_divisor_products():
    rng=Random(1949)
    for q in range(2,13):
        all_div=[d for d in range(1,q+1) if q%d==0]
        for _ in range(20):
            labels=[]
            for g in range(3):
                rows=[]
                for i in range(3):
                    b=rng.randrange(q);terms=tuple((j,a) for j in range(3)
                        if (a:=rng.randrange(q)) and rng.randrange(2))
                    if b or terms:rows.append((i,b,terms))
                labels.append(tuple(rows))
            key=least_ideal_key(q,3,labels);d=key.divisors
            def closed(ds):
                return all(b%ds[i]==0 and all(a*ds[j]%ds[i]==0 for j,a in terms)
                           for rows in labels for i,b,terms in rows)
            assert closed(d)
            for ds in product(all_div,repeat=3):
                if closed(ds):assert all(x%y==0 for x,y in zip(d,ds))
            for z in product(*(range(0,q,v) for v in d)):
                raw=key.pack(z);assert key.unpack(raw)==z
                for rows in labels:
                    target=list(z)
                    for i,b,terms in rows:target[i]=(z[i]+b+sum(a*z[j] for j,a in terms))%q
                    assert key.unpack(key.pack(target))==tuple(target)


def test_ideal_certificate_geometry_and_noncanonical_padding():
    g=ideal_graph();p=compile_rooted_sparse_certificate(g);ideal=idealize_rooted_certificate(p)
    assert ideal and ideal["schema"]==4 and ideal["key_bytes"]<p["key_bytes"]
    assert ideal["digit_divisors"][-1]==60 and validate_certificate(ideal)
    old=native_program_geometry(p,shared_output=True,allow_sparse_rows=True)
    new=native_program_geometry(ideal,shared_output=True,allow_sparse_rows=True)
    assert new["native_program_bytes"]==old["native_program_bytes"]+8*(p["rank_digits"]+1)
    bad=dict(ideal,digit_divisors=[60]*p["rank_digits"])
    from multigpubfs.affine_packed import program_digest
    bad["program_digest"]=program_digest(bad);assert not validate_certificate(bad)
    q=6;key=least_ideal_key(q,3,[((0,2,()),(1,3,()))])
    assert key.divisors==(2,3,6)
    with pytest.raises(ValueError):key.pack((1,0,0))
    with pytest.raises(ValueError):key.unpack(bytes([0xff]))
    with pytest.raises(ValueError):key.unpack(bytes([3]))


def synchrony_ideal_graph(q=60,orders=(2,3,5),copies=5):
    n=len(orders)*copies+1;root=[i%q for i in range(n-1)]+[1];moves=[]
    for g,o in enumerate(orders):
        a=[int(j==k) for j in range(n) for k in range(n)]
        for i in range(g*copies,(g+1)*copies):a[i*n+n-1]=q//o
        moves.append((a,q))
    return GraphDefinition.matrix(n,1,moves,root)


def test_ideal_composes_with_exact_synchrony():
    g=synchrony_ideal_graph()
    p=compile_rooted_sparse_certificate(g,synchronize=True)
    assert p["rank_digits"]==3
    ideal=idealize_rooted_certificate(p)
    assert ideal["schema"]==5 and ideal["digit_divisors"]==[30,20,12] and ideal["key_bytes"]==1
    assert validate_certificate(ideal)
    from multigpubfs.rooted_translation_bound import packed_translation_bound
    bound=packed_translation_bound(ideal)
    assert bound.exact_orbit and bound.count==30


def test_ideal_future_receipt_requires_matching_reader_capability():
    from test_affine_packed import _report
    from multigpubfs.affine_packed import execution_evidence
    p=idealize_rooted_certificate(compile_rooted_sparse_certificate(ideal_graph()))
    report=_report(p)
    for rank in report["segment_memory_by_rank"]:
        rank["banks"]=1
        rank["affine_packed_execution"].update(variable_ideal_key=True,packed_future_membership_supported=True)
        rank["future_history"]=dict(retired_rows=7,all_time_distinct_rows=20,retired_rows_all_methods=7,
            route_labels=None,cost=dict(model="packed-product-coset-v1",packed_program_digest=p["program_digest"],
            image_retired_rows=7,image_retired_pages=2,completed_pages=3,cover_generation=2,cover_earliest_depth=1,
            cover_shape=[p["rank_digits"]+1,1,p["prime"]],cover_informative=True,cover_branches=1))
    assert execution_evidence(report,p) is not None
    report["segment_memory_by_rank"][0]["affine_packed_execution"]["packed_future_membership_supported"]=False
    assert execution_evidence(report,p) is None
    for rank in report["segment_memory_by_rank"]:
        rank.pop("future_history");rank["affine_packed_execution"]["packed_future_membership_supported"]=False
    assert execution_evidence(report,p) is not None
    report["segment_memory_by_rank"][0]["affine_packed_execution"].pop("variable_ideal_key")
    assert execution_evidence(report,p) is None
