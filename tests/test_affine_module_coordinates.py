import json,random
from types import SimpleNamespace
import pytest

from multigpubfs.graph_definition import GraphDefinition,wrap_i64
from multigpubfs.affine_module_coordinates import (
    compile_affine_module_graph,restore_affine_module_graph,enables_existing_word_packing,
)
from multigpubfs.traversal_coordinates import compile_traversal_coordinates,restore_traversal_result
from tests.test_root_module_coordinates import _prod
from tests.test_traversal_coordinates import _write_native


def _fixture(mod,scale,seed,columns=1,n=5):
    q=mod or 1<<64
    rng=random.Random(seed)
    S=[int(i==j) for i in range(n) for j in range(n)]
    inverse=S.copy()
    for _ in range(n*n):
        i,j=rng.sample(range(n),2)
        a=rng.randrange(-3,4)
        for k in range(n):
            S[i*n+k]=(S[i*n+k]+a*S[j*n+k])%q
            inverse[k*n+j]=(inverse[k*n+j]-a*inverse[k*n+i])%q
    assert _prod(S,inverse,n,n,n,q)==[int(i==j) for i in range(n) for j in range(n)]
    # Stable anchor row and two movable rows. Root contains unit entries,
    # but the difference module has unequal torsion factors. Both rows
    # share one bias vector across every physical column.
    root=[(1+j if i in (0,1,n-1) else i+j)%q for i in range(n) for j in range(columns)]
    eye=[int(i==j) for i in range(n) for j in range(n)]
    A=eye.copy();A[n-1]=scale
    B=eye.copy();B[2*n-1]=2*scale
    C=eye.copy();C[0]=0;C[n-1]=1 # reset row 0 to the fixed anchor value
    ops=[A,B,C,A]
    ops=[_prod(_prod(S,a,n,n,n,q),inverse,n,n,n,q) for a in ops]
    root=_prod(S,root,n,n,columns,q)
    phys=lambda a:list(a) if mod else list(map(wrap_i64,a))
    return GraphDefinition.matrix(n,columns,[(phys(a),mod) for a in ops],phys(root),
        generator_names=["add","add twice","reset","duplicate"])


@pytest.mark.parametrize("mod,scale",[(12,3),(18,3),(0,1<<62)])
def test_general_affine_torsion_under_basis_changes(mod,scale):
    for seed in range(25):
        for columns in (1,2,3):
            graph=_fixture(mod,scale,seed,columns)
            plan=compile_affine_module_graph(graph)
            assert plan is not None and plan.scale==scale
            assert plan.graph.state_elements==3*columns
            assert len(plan.anchors)==columns
            assert plan.reduced_ring==(mod or 1<<64)//scale
            before=graph.exact_layers(100);after=plan.graph.exact_layers(100)
            assert [set(map(tuple,l)) for l in before]==[{tuple(plan.decode(x)) for x in l} for l in after]
            for layer in before:
                for row in layer:
                    x=plan.encode(row)
                    for label in range(graph.generator_count):
                        assert plan.graph.successor(x,label)==plan.encode(graph.successor(row,label))
            restored=restore_affine_module_graph(graph,json.loads(json.dumps(plan.proof())))
            assert restored is not None and restored.proof()==plan.proof()


def test_same_raw_width_exposes_existing_packed_kernel():
    q=1<<64;d=q//4;n=4
    eye=[int(i==j) for i in range(n) for j in range(n)]
    ops=[]
    for i in range(n-1):
        A=eye.copy();A[i*n+n-1]=d
        ops.append((A,0))
    graph=GraphDefinition.matrix(n,1,ops,[1]*n)
    g,proof=compile_traversal_coordinates(graph,preset="maxmemory",env={})
    assert proof["kind"]=="matrix-affine-module-v1" and proof["scale"]==d
    assert g.state_elements==graph.state_elements
    assert enables_existing_word_packing(graph,g,None)
    from multigpubfs.matrix_residue import compile_matrix_residue
    from multigpubfs.affine_packed import certificate
    coordinates=compile_matrix_residue(g,packed=True)
    packed=certificate(g,coordinates)
    assert packed["key_bytes"]==1 and packed["rank_digits"]==3
    from pathlib import Path
    fixture=json.loads((Path(__file__).parent/"fixtures/affine_module_word_packed.json").read_text())
    assert fixture==dict(original=graph.to_dict(),native=g.to_dict(),chart=dict(proof),
                         program_digest=packed["program_digest"],layer_sizes=list(map(len,graph.exact_layers(100))),
                         key_bytes=packed["key_bytes"])
    assert sum(map(len,g.exact_layers(100)))==64
    assert [set(map(tuple,l)) for l in graph.exact_layers(100)]==[
        {tuple(proof.plan.decode(x)) for x in l} for l in g.exact_layers(100)]


def test_affine_module_archive_joint_and_corruption(tmp_path,monkeypatch):
    from multigpubfs.traversal_receipt import (
        write_analytic_state_archive, write_state_archive, iter_archived_states, _column_graph,
    )
    graph=_fixture(0,1<<62,8,columns=8,n=6)
    native,proof=compile_traversal_coordinates(graph,preset="maxmemory",env={},save_all_states=True)
    assert proof["kind"]=="matrix-affine-module-v1" and native.state_elements<graph.state_elements
    layers=native.exact_layers(100);sizes=list(map(len,layers))
    rank,current,previous,limited=write_analytic_state_archive(
        tmp_path,native,SimpleNamespace(iter_layer_states=lambda d:iter(layers[d])),
        sizes,None,count_complete=True,sample_limit=1000)
    assert not limited
    report=_write_native(tmp_path,native,sizes,current,previous)
    report.update(world=1,save_all_states=True)
    report["state_archive"]=write_state_archive(tmp_path,report,[rank])
    result=restore_traversal_result(graph,native,tmp_path,report,proof,save_all_states=True)
    archive=json.loads(json.dumps(result["state_archive"]))
    monkeypatch.setattr("multigpubfs.affine_module_coordinates.compile_affine_module_graph",
                        lambda *_a,**_kw:pytest.fail("archive reran search"))
    for d,layer in enumerate(graph.exact_layers(100)):
        assert sorted(iter_archived_states(tmp_path,archive,d))==sorted(map(tuple,layer))
    inner=archive["coordinates"].get("module_chart",archive["coordinates"])
    inner["anchors"][0]=(inner["anchors"][0]+1)%4
    with pytest.raises(RuntimeError,match="STATE_ARCHIVE_COLUMN_CERTIFICATE"):
        _column_graph(graph,archive)


def test_unsupported_native_quotient_and_deadline():
    graph=_fixture(0,1<<20,1)
    # The reduced modulus 2**44 has no positive native matrix ABI;
    # a width-reducing affine chart may still use the exact word ring.
    plan=compile_affine_module_graph(graph)
    assert plan is not None and plan.scale==1 and plan.graph.action["generators"][0]["modulo"]==0
    assert compile_affine_module_graph(graph,deadline=0) is None


def test_two_independent_bias_rows_not_one_per_physical_column():
    q=12;n=7;c=3
    eye=[int(i==j) for i in range(n) for j in range(n)]
    A=eye.copy();A[n-2]=3
    B=eye.copy();B[2*n-1]=6
    start=[1,2,3, 3,2,1, 1,1,1, 4,5,6, 6,5,4, 1,0,1, 0,1,1]
    g=GraphDefinition.matrix(n,c,[(A,q),(B,q)],start)
    p=compile_affine_module_graph(g)
    assert p is not None and len(p.anchors)==2*c
    assert p.graph.state_elements==4*c
    assert [set(map(tuple,l)) for l in g.exact_layers(100)]==[
        {tuple(p.decode(x)) for x in l} for l in p.graph.exact_layers(100)]
    assert compile_affine_module_graph(g,max_native_rows=3) is None


def test_equal_width_projection_requires_live_packed_capabilities():
    from pathlib import Path
    from multigpubfs.traversal_coordinates import capacity_projection
    from multigpubfs.affine_packed import PACKED_RESIDUE_ABI,PACKED_AFFINE_ARCHIVE_ABI
    from tests.test_affine_packed import _features
    fixture=json.loads((Path(__file__).parent/"fixtures/affine_module_word_packed.json").read_text())
    graph=GraphDefinition.from_dict(fixture["original"])
    pending=[];bounds={}
    original,proof=compile_traversal_coordinates(graph,preset="maxmemory",env={},
                    deferred_projection=pending,orbit_bounds=bounds)
    assert original is graph and proof is None and len(pending)==1
    assert bounds=={"graph_digest":graph.digest()}
    projected,certificate=pending[0]
    assert projected.to_dict()==fixture["native"]
    inventory=[{"free_bytes":1<<30}]
    caps=_features()
    def admit(features,archive=False,ranks=inventory,env={}):
        return capacity_projection(pending[0],ranks,features,env,None,archive,
                                   baseline=graph,preset="maxmemory")
    assert not admit(caps)
    caps[PACKED_RESIDUE_ABI]=True
    assert admit(caps)
    assert not admit(caps,archive=True)
    caps.update({PACKED_AFFINE_ARCHIVE_ABI:True,"graph_save_all_states_v1":True})
    assert admit(caps,archive=True)
    assert admit(caps,ranks=inventory*3)
    assert not admit(dict(caps,segmented_packet_transport_v1=False),ranks=inventory*3)
    assert not admit(caps,env={"MGBFS_SEGMENT_HASH_SERIES":"0"})


@pytest.mark.parametrize("supported",[False,True])
def test_public_cluster_deferred_word_projection(tmp_path,monkeypatch,supported):
    from pathlib import Path
    from multigpubfs import api,cluster
    from multigpubfs.affine_packed import PACKED_RESIDUE_ABI
    from tests.test_affine_packed import _features
    fixture=json.loads((Path(__file__).parent/"fixtures/affine_module_word_packed.json").read_text())
    original=GraphDefinition.from_dict(fixture["original"])
    projected=GraphDefinition.from_dict(fixture["native"])
    monkeypatch.setattr(api,"_analytic_plan",lambda *_a,**_kw:None)
    caps=_features()
    if supported:caps[PACKED_RESIDUE_ABI]=True
    def remote(session,graph,output,preset,seconds,**options):
        assert graph.digest()==original.digest()
        assert options["_orbit_bounds"]=={"graph_digest":original.digest()}
        selected=options["_choose_projection"]([{"free_bytes":1<<30}]*2,caps,{},None,
                                               topology=(True,("node","node")))
        if supported:
            assert selected is not None
            graph,output=selected
            assert graph.digest()==projected.digest()
        else:
            assert selected is None
        output.mkdir()
        layers=graph.exact_layers(100)
        report=_write_native(output,graph,list(map(len,layers)),layers[-1],layers[-2])
        return dict(report,cluster_memory_backend="segmented24")
    peer=SimpleNamespace(traverse=remote,_validate_session=lambda _:None)
    monkeypatch.setattr(cluster,"current_cluster",lambda:peer)
    public=tmp_path/"result"
    with api.open_session(gpus=2) as session:
        result=session.bfs(original,preset="maxmemory",output=public)
    assert result.output==public and result.layer_sizes==fixture["layer_sizes"]
    assert result.report["graph_digest"]==original.digest()
    assert ("native_traversal_coordinates" in result.report)==supported
    attempts=result.report["session_policy"]["structural_selection_attempts"]
    live=next(a for a in attempts if a["stage"]=="live_projection")
    assert live["outcome"]==("CANDIDATE" if supported else "RETAINED_BASELINE")
    if supported:assert live["native_admission_required"] and live["key_bytes"]==1
    assert sorted(result.get_layer(result.completed_depth))==original.exact_layers(100)[-1]
