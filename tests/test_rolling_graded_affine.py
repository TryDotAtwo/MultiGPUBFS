from itertools import product
from random import Random
from math import gcd
import pytest

from multigpubfs.rooted_cyclic_grade import (
    compile_grade,compile_short_returns,compile_rolling_returns,
    _bounded_relative_order,_matrix,rolling_history_limit,packed_grade)
from multigpubfs.rolling_graded_permutation import radix_geometry,rolling_reference
from test_rooted_cyclic_grade import action,exact_layers


def test_order_search_matches_explicit_finite_maps():
    rng=Random(39551);controls=0
    for q in range(2,13):
        for _ in range(55):
            n=2;ds=tuple(rng.choice([d for d in range(1,q+1) if q%d==0]) for i in range(n))
            rows=[]
            for i,d in enumerate(ds):
                terms=tuple((j,a) for j,e in enumerate(ds)
                    if (a:=rng.choice([a for a in range(q) if a*e%d==0])))
                rows.append((i,rng.randrange(q//d)*d,terms))
            vertices=list(product(*(range(0,q,d) for d in ds)));index={z:i for i,z in enumerate(vertices)}
            mapping=tuple(index[action(q,z,rows)] for z in vertices)
            ident=tuple(range(len(vertices)));p=ident;expected=None
            limit=rng.randrange(1,26)
            for k in range(1,limit+1):
                p=tuple(mapping[i] for i in p)
                if p==ident:expected=k;break
            assert _bounded_relative_order(q,ds,_matrix(q,n,rows),limit,lambda:None)==expected
            controls+=1
    assert controls==605


def test_actual_directed_affine_rolling_layers():
    controls=0
    for q in range(4,19,2):
        # No direct inverse on these labels. An affine shear with a
        # translation in the other coordinate has order 2*q.
        for b in range(q):
            labels=(((0,1,()),(1,b,((0,1),))),((0,1,()),(1,(b+1)%q,((0,1),))))
            g=compile_grade(q,(1,1),labels)
            assert g.period==q and compile_short_returns(g,labels) is None
            cert=compile_rolling_returns(g,labels,2)
            assert cert and cert.history==2 and cert.radius==2*q-1
            vertices=list(product(range(q),repeat=2));index={z:i for i,z in enumerate(vertices)}
            neighbors=[[index[action(q,z,rows)] for rows in labels] for z in vertices]
            got=rolling_reference(neighbors,[g.rank(z)[0] for z in vertices],0,g.period,cert.radius)
            assert got==[{index[z] for z in l} for l in exact_layers(q,(0,0),labels)]
            assert sum(map(len,got))==q*q
            controls+=1
    assert controls==88


def test_larger_history_on_actual_mixed_ideals():
    for q in range(6,20,2):
        ds=(q//2,1)
        labels=(((0,q//2,()),(1,1,())),((0,q//2,()),(1,2,())))
        g=compile_grade(q,ds,labels)
        assert g.period==2
        assert compile_rolling_returns(g,labels,q//2-1) is None
        cert=compile_rolling_returns(g,labels,q//2)
        assert cert and cert.history==q//2
        vertices=list(product(*(range(0,q,d) for d in ds)));index={z:i for i,z in enumerate(vertices)}
        nb=[[index[action(q,z,rows)] for rows in labels] for z in vertices]
        assert rolling_reference(nb,[g.rank(z)[0] for z in vertices],0,2,cert.radius)==[
            {index[z] for z in layer} for layer in exact_layers(q,(0,0),labels)]


def test_exact_capacity_history_geometry():
    g=compile_grade(4,(1,1),(((0,1,()),(1,0,((0,1),))),))
    for words in range(1,8):
        cap=rolling_history_limit(g,words)
        if cap:
            assert (g.class_size+radix_geometry(cap+1)-1)//radix_geometry(cap+1)<=words
            if cap<2**32-2:
                slots=radix_geometry(cap+2)
                assert slots is None or (g.class_size+slots-1)//slots>words


def test_packed_normal_plan_and_native_witness_refusal():
    from multigpubfs import GraphDefinition,_topspin
    from multigpubfs.rooted_sparse_packed import compile_rooted_sparse_certificate
    q=4;a=([1,0,1,1,1,0,0,0,1],q);b=([1,0,1,1,1,1,0,0,1],q)
    graph=GraphDefinition.matrix(3,1,[a,b],[0,0,1])
    proof=compile_rooted_sparse_certificate(graph)
    assert proof is not None and packed_grade(proof) is None
    cap={"rolling_graded_affine_pull_v1":True};inv=[dict(free_bytes=1<<30)]
    req=_topspin.graded_affine_capacity_request(graph,None,cap,{},[0],inv,deadline=None,
                                                witnessed_capacity_stop=True,proof=proof)
    assert req and req["rolling_history"]==2 and req["affine_period"]==4
    assert req["affine_witnesses"]==(0,7,0,7) and req["orbit_kind"]=="rolling_graded_affine"
    assert req["rank_domain"]==16 and not req["rotation_full_domain"] and req["orbit_reachable_states"] is None
    for z in product(range(4),repeat=2):
        raw=z[0]+4*z[1]
        assert _topspin._decode_ids([raw],1,graph.start,req["rank_layout"],req["rank_domain"],req)[0]==[*z,1]
    plan=req["graded_plan"];arena=4*req["affine_period"]*plan["owner_word_ends"][0]
    receipt=dict(graded_affine=True,rolling_history=2,frontier_peak_bytes=arena,allocated_bytes=list(plan["allocation_bytes"]))
    assert _topspin._observed_allocation(req,receipt,1)["bits"]==1.6
    req["rolling_slots"]=16
    with pytest.raises(RuntimeError,match="GEOMETRY_RECEIPT"):
        _topspin._observed_allocation(req,receipt,1)
    import os
    from pathlib import Path
    path=Path(os.environ.get("MGBFS_CUDA_LIB_DIR",""))/"libmgbfs_cuda.so"
    if not path.is_file():return
    import ctypes as ct
    lib=ct.CDLL(str(path))
    if not hasattr(lib,"mgbfs_rolling_graded_affine_pull_v1"):return
    assert lib.mgbfs_rolling_graded_affine_pull_v1()==1
    req=dict(req,library=str(path),devices=[0],rolling_history=3,rolling_slots=20)
    with pytest.raises(RuntimeError,match="positive return witness"):
        _topspin._native_call(req)
    req.update(rolling_history=2,affine_witnesses=(0,3,0,7))
    with pytest.raises(RuntimeError,match="positive return witness"):
        _topspin._native_call(req)


def test_rolling_affine_sparse_plan_and_actual_native_proof():
    from multigpubfs import GraphDefinition,_topspin
    from multigpubfs.rooted_sparse_packed import compile_rooted_sparse_certificate
    import os,ctypes as ct
    from pathlib import Path
    q=4;a=([1,0,1,1,1,0,0,0,1],q);b=([1,0,1,1,1,1,0,0,1],q)
    graph=GraphDefinition.matrix(3,1,[a,b],[0,0,1])
    proof=compile_rooted_sparse_certificate(graph)
    cap={"rolling_graded_affine_pull_v1":True,"rolling_graded_affine_push_metadata_bytes":32}
    req=_topspin.graded_affine_capacity_request(graph,None,cap,{},[0],[dict(free_bytes=1<<30)],deadline=None,
                                                witnessed_capacity_stop=True,proof=proof)
    assert req and req["rolling_history"]==2 and req["graded_push_core"]==[48]
    assert req["graded_push_auxiliary"]==[4]
    path=Path(os.environ.get("MGBFS_CUDA_LIB_DIR",""))/"libmgbfs_cuda.so"
    if path.is_file():
        lib=ct.CDLL(str(path));assert lib.mgbfs_rolling_graded_affine_rolling_push_v1()==32
        req.update(library=str(path),devices=[2**32-1])
        with pytest.raises(RuntimeError,match="cudaGetDevice|invalid graded pull device"):
            _topspin._native_call(req)
        with pytest.raises(RuntimeError,match="positive return witness"):
            _topspin._native_call(dict(req,affine_witnesses=(0,3,0,7)))
