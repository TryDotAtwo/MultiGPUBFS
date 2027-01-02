from copy import deepcopy
from itertools import product
import random

from multigpubfs import GraphDefinition
from multigpubfs.rooted_flat_module import compile_rooted_flat_module,restore_rooted_flat_module


def flat_row_correlation_graph(q,count):
    # Two fixed independent anchors. Every moving row has its own
    # one-dimensional line in the column space; the lines need not
    # coincide and cannot be removed by a common column transform.
    n=count+2;c=2;root=[0]*(2*count)+[1,0,0,1]
    ops=[]
    for i in range(count):
        u,v=(1,2) if i%2==0 else (2,1)
        a=[int(j//n==j%n) for j in range(n*n)]
        a[i*n+count]=u;a[i*n+count+1]=v
        ops.append((a,q))
        # Same actual label multiplicity, and nonlinear-in-time
        # state evolution through a scalar on this line.
        a=[int(j//n==j%n) for j in range(n*n)]
        a[i*n+i]=-1
        ops.append((a,q))
    return GraphDefinition.matrix(n,c,ops,root)


def check_chart(graph,plan,limit=10000):
    assert restore_rooted_flat_module(graph,plan.proof()).proof()==plan.proof()
    physical=graph.exact_layers(limit)
    native=plan.graph.exact_layers(limit)
    assert len(physical)==len(native)
    for a,b in zip(physical,native):
        assert {tuple(x) for x in a}=={tuple(plan.decode(z)) for z in b}
        for x in a:
            z=plan.encode(x)
            assert plan.decode(z)==x
            for g in range(graph.generator_count):
                assert plan.decode(plan.graph.successor(z,g))==graph.successor(x,g)
    forged=deepcopy(plan.proof())
    forged["decoder"][0][0][1]=(forged["decoder"][0][0][1]+1)%plan.modulus
    assert restore_rooted_flat_module(graph,forged) is None


def test_cross_column_independent_blocks_and_archive():
    for q,count in [(5,3),(6,3),(12,2),(8,3)]:
        g=flat_row_correlation_graph(q,count)
        p=compile_rooted_flat_module(g)
        assert p and p.hull_size==q**count and p.graph.state_elements==count+1
        check_chart(g,p)


def test_full_coordinate_hulls_no_unnecessary_offer():
    q=7;n=4;c=2;root=[0,0,0,0,1,0,0,1]
    ops=[]
    for i in range(2):
        for j in range(2):
            a=[int(k//n==k%n) for k in range(n*n)]
            a[i*n+2+j]=1
            ops.append((a,q))
    assert compile_rooted_flat_module(GraphDefinition.matrix(n,c,ops,root)) is None


def test_random_linked_affine_modules_exact_layers():
    rng=random.Random(727)
    certified=0
    for q in (4,5,6,7,8,9,12):
        # Three coupled residue coordinates over a composite ring.
        for case in range(12):
            n=4;root=[0,0,0,1];ops=[]
            v=[1,rng.randrange(1,q),rng.randrange(1,q)]
            for _ in range(3):
                k=rng.randrange(q)
                a=[int(j//n==j%n) for j in range(n*n)]
                for i in range(3):a[i*n+3]=v[i]*k%q
                ops.append((a,q))
            # Maps whose linear part preserves the line without
            # assuming scalar entries: I + v u^T.
            for _ in range(2):
                u=[rng.randrange(q) for _ in range(3)]
                a=[int(j//n==j%n) for j in range(n*n)]
                for i,j in product(range(3),repeat=2):a[i*n+j]=(a[i*n+j]+v[i]*u[j])%q
                ops.append((a,q))
            graph=GraphDefinition.matrix(n,1,ops,root)
            p=compile_rooted_flat_module(graph)
            if p is None:continue
            check_chart(graph,p);certified+=1
    print("flat module certified controls:",certified)
    assert certified


def test_ordinary_archive_native_and_count_only_offer(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace
    from multigpubfs.traversal_coordinates import compile_traversal_coordinates,restore_traversal_result
    from multigpubfs.traversal_receipt import (write_analytic_state_archive,write_state_archive,
                                               iter_archived_states)
    from tests.test_traversal_coordinates import _write_native
    g=flat_row_correlation_graph(5,3)
    offers=[]
    base,base_proof=compile_traversal_coordinates(g,preset="maxmemory",env={},deferred_projection=offers)
    assert any(p["kind"]=="matrix-rooted-flat-module-v1" and p["reachable_states"]==125 for _,p in offers)
    native,proof=compile_traversal_coordinates(g,preset="maxmemory",env={},save_all_states=True)
    assert proof["kind"]=="matrix-rooted-flat-module-v1" and native.state_elements==4
    layers=native.exact_layers(1000);sizes=list(map(len,layers))
    rank,current,previous,limited=write_analytic_state_archive(tmp_path,native,
        SimpleNamespace(iter_layer_states=lambda d:iter(layers[d])),sizes,None,count_complete=True,sample_limit=1000)
    assert not limited
    report=_write_native(tmp_path,native,sizes,current,previous)
    report.update(world=1,save_all_states=True)
    report["state_archive"]=write_state_archive(tmp_path,report,[rank])
    result=restore_traversal_result(g,native,tmp_path,report,proof,save_all_states=True)
    archive=json.loads(json.dumps(result["state_archive"]))
    monkeypatch.setattr("multigpubfs.rooted_flat_module.compile_rooted_flat_module",
                        lambda *_a,**_kw:(_ for _ in ()).throw(AssertionError("repeated discovery")))
    for depth,layer in enumerate(g.exact_layers(1000)):
        assert sorted(iter_archived_states(tmp_path,archive,depth))==sorted(map(tuple,layer))
    forged=deepcopy(proof);forged["translation_bound"]["lower_bound"]+=1
    assert restore_rooted_flat_module(g,forged) is None
