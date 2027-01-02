from random import Random
from itertools import permutations
from pathlib import Path
import importlib.util
import ctypes as ct
from types import SimpleNamespace
import pytest
from multigpubfs.graded_plane_push import reference_layers,lease,validate_receipt
from multigpubfs import _topspin


def exact(adj,root):
    seen={root};out=[seen.copy()];cur={root}
    while True:
        cur={v for u in cur for v in adj[u]}-seen
        if not cur:return out
        seen|=cur;out.append(cur)


def test_random_directed_grade_snapshot_push_exact():
    rng=Random(841302);cases=0;counts=[0,0,0]
    # Every label is a collection of directed m-cycles: grade increases
    # and its inverse is the actual positive power m-1.
    for m in range(2,11):
        for width in range(1,31):
            for _ in range(4):
                n=m*width;degree=rng.randrange(1,6);adj=[set() for v in range(n)]
                grades=[v//width for v in range(n)]
                for j in range(degree):
                    rows=[list(range(g*width,(g+1)*width)) for g in range(m)]
                    for row in rows:rng.shuffle(row)
                    for g in range(m):
                        for x,y in zip(rows[g],rows[(g+1)%m]):adj[x].add(y)
                root=rng.randrange(width);truth=exact(adj,root)
                for snapshot in (False,True):
                    def shuffled(xs):rng.shuffle(xs);return xs
                    actual,c=reference_layers(adj,grades,root,m,snapshot=snapshot,degree=degree,source_order=shuffled)
                    assert actual==truth
                    counts=[a+b for a,b in zip(counts,c)];cases+=1
    print("cases",cases,"zero-old/snapshot/pull",counts)
    assert all(counts)


def test_actual_small_m2_and_large_capacity_geometry(monkeypatch):
    path=Path(__file__).parents[1]/"benchmarks/preset-capacity/rapaport_auto.py"
    spec=importlib.util.spec_from_file_location("rapaport_auto",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    g=module.graph(7,1);vertices=sorted(permutations(g.start));idx={v:i for i,v in enumerate(vertices)}
    adj=[{idx[tuple(v[i] for i in row)] for row in g.action["generators"]} for v in vertices]
    def parity(v):return sum(x>y for i,x in enumerate(v) for y in v[i+1:])%2
    root=idx[tuple(g.start)];grades=[parity(v)^parity(g.start) for v in vertices]
    for snap in (False,True):
        got,stats=reference_layers(adj,grades,root,2,snapshot=snap,degree=3)
        assert got==exact(adj,root)
        print("M2(7,1)",snap,stats)
    graph=module.graph(15,1)
    caps={"graded_permutation_pull_v1":True,"graded_permutation_push_metadata_bytes":32}
    for memory in (160,256):
        req=_topspin.graded_permutation_capacity_request(graph,None,caps,{},[0],
            [dict(free_bytes=memory<<30)],reachable=None,deadline=None)
        assert req and req["graded_push_core"]==[0]
        assert bool(req["graded_push_snapshot"][0])==(memory==256)
        print("M2(15,1)",memory,req["graded_plan"]["guarded_bytes"],req["graded_push_snapshot"])
    from multigpubfs import gpu_memory
    monkeypatch.setattr(gpu_memory,"discover_arena_peers",lambda devices,*a:{(i,j):1 for i in devices for j in devices})
    inv=[dict(free_bytes=64<<30)]*4
    req=_topspin.graded_permutation_capacity_request(graph,None,caps,{},list(range(4)),inv,reachable=None,deadline=None)
    assert req and req["graded_push_core"]==[128]*4 and all(req["graded_push_snapshot"])
    for base,meta,snapshot in zip(req["graded_plan"]["guarded_bytes"],req["graded_push_core"],req["graded_push_snapshot"]):
        assert base+meta+snapshot<=64<<30


def test_affine_forward_descriptor_lease_and_receipt():
    from multigpubfs import GraphDefinition
    q=5;a=([1,0,1,0,1,1,0,0,1],q);b=([1,0,1,1,1,0,0,0,1],q)
    graph=GraphDefinition.matrix(3,1,[a,b],[0,0,1])
    req=_topspin.graded_affine_capacity_request(graph,None,
        {"graded_affine_pull_v1":True,"graded_affine_push_metadata_bytes":32},{},[0],[dict(free_bytes=1<<30)],
        deadline=None,witnessed_capacity_stop=True)
    assert req["graded_push_core"]==[48] and req["graded_push_snapshot"]==[4]
    base=req["graded_plan"]["allocation_bytes"][0]
    # One actual zero-old push: class size five, two labels, frontier one.
    rec=validate_receipt(req,[48],[4],3,[1,0,0,2,0,0,1,0],[1,2],[0,2],1,3,False)
    observed=_topspin._observed_allocation(req,dict(graded_affine=True,
        allocated_bytes=[base+52],frontier_peak_bytes=20+52,graded_plane_push=rec),1)
    assert observed["scratch_bytes_by_rank"]==[52]
    with pytest.raises(RuntimeError,match="GRADED_PUSH_RECEIPT"):
        validate_receipt(req,[48],[4],3,[1,0,0,3,0,0,1,0],[1,2],[0,2],1,3,False)


def test_actual_dynamic_push_dispatch_and_old_abi_fallback():
    from multigpubfs.graded_permutation_native import native_call
    req=dict(graded_permutation=True,n=4,rotation_moves=[[1,0,2,3]],devices=[0],
             owner_word_ends=[1],rank_domain=24,graded_push_metadata_bytes=32,
             graded_push_core=[0],graded_push_snapshot=[4],graded_push_headroom=[64])
    def old(*_):raise AssertionError("wrong ABI")
    def clock(*a):
        commits,modes,budget,stop=a[-4:]
        layers=a[6];layers[0]=1;layers[1]=1
        res=ct.cast(a[11],ct.POINTER(_topspin._Result)).contents
        res.layer_count=2;res.states=2;res.wall_ns=2000;res.status=1
        res.terminal_count=res.penultimate_count=2**32-1
        commits[0]=100;commits[1]=1000;modes[1]=1
        ct.cast(stop,ct.POINTER(ct.c_uint32))[0]=1
        return 0
    def push(*a):
        clock(*a[:-7])
        commits,modes,budget,stop=a[-11:-7];modes[1]=2
        actual_core,actual_snapshot,flag,stats=a[-4:];actual_snapshot[0]=4
        ct.cast(flag,ct.POINTER(ct.c_uint32))[0]=3
        for i,v in enumerate([1,0,0,1,0,0,1,0]):stats[i]=v
        return 0
    lib=SimpleNamespace(mgbfs_graded_permutation_pull_v1=lambda:1,mgbfs_graded_permutation_traverse_v1=old,
        mgbfs_graded_permutation_clock_v1=lambda:1,mgbfs_graded_permutation_traverse_clock_v1=clock,
        mgbfs_graded_permutation_push_v1=lambda:32,mgbfs_graded_permutation_traverse_push_v1=push)
    out=native_call(req,lib,_topspin._Result,_topspin._Cancel,8,8)
    assert out["graded_plane_push"]["snapshot_admitted"] and out["layer_commit_modes"]==[0,2]
    lib.mgbfs_graded_permutation_push_v1=lambda:31
    out=native_call(req,lib,_topspin._Result,_topspin._Cancel,8,8)
    assert out["graded_plane_push"]["statistics"] is None and not out["graded_plane_push"]["core_admitted"]
