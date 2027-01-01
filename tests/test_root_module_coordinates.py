import json, random
from types import SimpleNamespace

import pytest

from multigpubfs.graph_definition import GraphDefinition, wrap_i64
from multigpubfs.root_module_coordinates import compile_root_module_graph, restore_root_module_graph
from multigpubfs.traversal_coordinates import compile_traversal_coordinates, restore_traversal_result
from tests.test_traversal_coordinates import _write_native


def _prod(a,b,n,m,k,q):
    return [sum(a[i*m+t]*b[t*k+j] for t in range(m))%q for i in range(n) for j in range(k)]


def _fixture(mod, divisor, seed, columns=1, n=5):
    # Independently conjure a root-supported nonfree submodule through an
    # arbitrary invertible row basis. Operators include noninvertible maps,
    # duplicate labels, and arbitrary behavior away from the reachable span.
    q=mod or 1<<64
    rng=random.Random(seed)
    S=[int(i==j) for i in range(n) for j in range(n)]
    inv=S.copy()
    for _ in range(n*n):
        i,j=rng.sample(range(n),2)
        a=rng.randrange(-3,4)
        for k in range(n):
            S[i*n+k]=(S[i*n+k]+a*S[j*n+k])%q
            inv[k*n+j]=(inv[k*n+j]-a*inv[k*n+i])%q
    assert _prod(S,inv,n,n,n,q)==[int(i==j) for i in range(n) for j in range(n)]
    # The two active coordinates are independent generators of order q/divisor.
    root=[divisor if i==0 else 0 for i in range(n)]
    root=[(x*(1+j))%q for x in root for j in range(columns)]
    matrices=[]
    for k in range(3):
        A=[rng.randrange(0,5) if j>=2 else 0 for i in range(n) for j in range(n)]
        A[0],A[1],A[n],A[n+1]=((0,1,1,0),(1,1,0,1),(0,0,0,1))[k]
        matrices.append(_prod(_prod(S,A,n,n,n,q),inv,n,n,n,q))
    root=_prod(S,root,n,n,columns,q)
    physical=lambda a: list(a) if mod else list(map(wrap_i64,a))
    return GraphDefinition.matrix(n,columns,[(physical(a),mod) for a in matrices+[matrices[0]]],
                                  physical(root),generator_names=["swap","shear","drop","duplicate"])


@pytest.mark.parametrize("mod,divisor",[(3,1),(6,2),(12,3),(0,1<<62)])
def test_arbitrary_nonfree_chart_exact_every_label(mod,divisor):
    for seed in range(25):
        for columns in (1,2):
            graph=_fixture(mod,divisor,seed,columns)
            plan=compile_root_module_graph(graph)
            assert plan is not None and plan.graph.state_elements==2*columns
            assert plan.graph.generator_names==graph.generator_names
            assert plan.hull_size==((mod or 1<<64)//divisor)**(2*columns)
            expected=graph.exact_layers(100)
            actual=plan.graph.exact_layers(100)
            assert [set(map(tuple,layer)) for layer in expected]==[
                {tuple(plan.decode(x)) for x in layer} for layer in actual]
            for layer in expected:
                for row in layer:
                    x=plan.encode(row)
                    assert plan.decode(x)==list(row)
                    for label in range(graph.generator_count):
                        assert plan.graph.successor(x,label)==plan.encode(graph.successor(list(row),label))
            restored=restore_root_module_graph(graph,json.loads(json.dumps(plan.proof())))
            assert restored is not None and restored.proof()==plan.proof()
            assert restored.graph.to_dict()==plan.graph.to_dict()


def test_closed_module_not_exact_orbit_and_public_archive(tmp_path,monkeypatch):
    from multigpubfs.traversal_receipt import (
        write_analytic_state_archive, write_state_archive, iter_archived_states, _column_graph,
    )
    # Pure rotations of a torsion basis: two reached states, nine possible.
    graph=GraphDefinition.matrix(4,1,[([0,1,0,0,1,0,0,0,0,0,0,0,0,0,0,0],6)],[2,0,0,0])
    native,proof=compile_traversal_coordinates(graph,preset="maxmemory",env={},save_all_states=True)
    assert proof["kind"]=="matrix-root-module-v1" and proof["hull_states"]==9
    assert "reachable_states" not in proof and native.state_elements==2
    layers=native.exact_layers(10)
    assert sum(map(len,layers))==2
    sizes=list(map(len,layers))
    rank,current,previous,limited=write_analytic_state_archive(
        tmp_path,native,SimpleNamespace(iter_layer_states=lambda d: iter(layers[d])),
        sizes,None,count_complete=True,sample_limit=1000)
    assert not limited
    report=_write_native(tmp_path,native,sizes,current,previous)
    report.update(world=1,save_all_states=True)
    report["state_archive"]=write_state_archive(tmp_path,report,[rank])
    result=restore_traversal_result(graph,native,tmp_path,report,proof,save_all_states=True)
    archive=json.loads(json.dumps(result["state_archive"]))
    assert archive["storage"]["state_width"]==2
    # Certificate replay must not depend on the current compiler's proposal.
    monkeypatch.setattr("multigpubfs.root_module_coordinates.compile_root_module_graph",
                        lambda *_a,**_kw:pytest.fail("archive search replay"))
    for depth,rows in enumerate(graph.exact_layers(10)):
        assert sorted(iter_archived_states(tmp_path,archive,depth))==sorted(map(tuple,rows))
    archive["coordinates"]["reconstruction"][0]+=1
    with pytest.raises(RuntimeError,match="STATE_ARCHIVE_COLUMN_CERTIFICATE"):
        _column_graph(graph,archive)


def test_fallback_and_no_unsafe_arithmetic():
    identity=[1,0,0,1]
    noncanonical=GraphDefinition.matrix(2,1,[(identity,3)],[9,0])
    mixed=GraphDefinition.matrix(2,1,[(identity,3),(identity,6)],[1,0])
    overflow=GraphDefinition.matrix(2,1,[([1<<62,0,0,1],5)],[1,0])
    for graph in (noncanonical,mixed,overflow):
        assert compile_root_module_graph(graph) is None
    assert compile_root_module_graph(_fixture(6,2,0),deadline=0) is None
    full=GraphDefinition.matrix(2,1,[([0,1,1,0],5)],[1,0])
    assert compile_root_module_graph(full) is None
    assert compile_traversal_coordinates(_fixture(6,2,0),preset="balanced",env={})[1] is None

def test_word_module_beyond_legacy_physical_coordinate_width():
    graph=_fixture(0,1<<62,7,n=65)
    native,proof=compile_traversal_coordinates(graph,preset="maxmemory",env={})
    assert proof["kind"]=="matrix-root-module-v1" and native.state_elements==2
    assert proof["hull_states"]==16
    plan=proof.plan
    assert [set(map(tuple,layer)) for layer in graph.exact_layers(100)]==[
        {tuple(plan.decode(x)) for x in layer} for layer in native.exact_layers(100)]


@pytest.mark.parametrize("mod,divisor",[(3,1),(6,2),(12,3),(0,1<<62)])
def test_joint_row_and_column_capacity(mod,divisor):
    # More original columns than rows ensures the joint proposal is not
    # pruned by the lower bound for a row-only transformation.
    graph=_fixture(mod,divisor,9,columns=9)
    native,proof=compile_traversal_coordinates(graph,preset="maxmemory",env={})
    assert proof["kind"]=="matrix-root-module-v1"
    assert "column_chart" in proof and native.state_elements==2
    assert graph.state_elements==45
    assert [set(map(tuple,layer)) for layer in graph.exact_layers(100)]==[
        {tuple(proof.plan.decode(x)) for x in layer} for layer in native.exact_layers(100)]
    restored=restore_root_module_graph(graph,json.loads(json.dumps(proof)))
    assert restored is not None and restored.proof()==dict(proof)


def test_unrepresentable_box_bound_keeps_factorization():
    graph=GraphDefinition.matrix(2,1,[([1,0,0,0],0)],[1,0])
    plan=compile_root_module_graph(graph)
    assert plan.hull_size==1<<64 and plan.proof()["hull_states"] is None
    assert restore_root_module_graph(graph,plan.proof()) is not None


def test_affine_column_offset_then_module_archive(tmp_path,monkeypatch):
    from multigpubfs.traversal_receipt import (
        write_analytic_state_archive, write_state_archive, iter_archived_states, _column_graph,
    )
    A=[0,1,0,0,1,0,0,0,0,0,1,0,0,0,0,1]
    B=[1,1,0,0,0,1,0,0,0,0,1,0,0,0,0,1]
    graph=GraphDefinition.matrix(4,4,[(A,6),(B,6)],
                                 [2,2,2,0,0,0,0,0,0,1,0,1,0,0,1,0])
    native,proof=compile_traversal_coordinates(graph,preset="maxmemory",env={},save_all_states=True)
    assert native.state_elements==2 and proof["hull_states"]==9
    assert any(proof["column_chart"]["offset"])
    layers=native.exact_layers(100)
    sizes=list(map(len,layers))
    rank,current,previous,limited=write_analytic_state_archive(
        tmp_path,native,SimpleNamespace(iter_layer_states=lambda d: iter(layers[d])),
        sizes,None,count_complete=True,sample_limit=1000)
    assert not limited
    report=_write_native(tmp_path,native,sizes,current,previous)
    report.update(world=1,save_all_states=True)
    report["state_archive"]=write_state_archive(tmp_path,report,[rank])
    restored=restore_traversal_result(graph,native,tmp_path,report,proof,save_all_states=True)
    archive=json.loads(json.dumps(restored["state_archive"]))
    monkeypatch.setattr("multigpubfs.path_coordinates.compile_path_coordinates",
                        lambda *_a,**_kw:pytest.fail("archive ran column search"))
    for d,layer in enumerate(graph.exact_layers(100)):
        assert sorted(iter_archived_states(tmp_path,archive,d))==sorted(map(tuple,layer))
    archive["coordinates"]["column_chart"]["offset"][1]=1
    with pytest.raises(RuntimeError,match="STATE_ARCHIVE_COLUMN_CERTIFICATE"):
        _column_graph(graph,archive)
