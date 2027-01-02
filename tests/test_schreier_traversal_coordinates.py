"""Exact native chart acquisition, live capacity screen and durable archive."""
from hashlib import sha256
from itertools import permutations,product
import json
from types import SimpleNamespace
import pytest
from multigpubfs import GraphDefinition
from multigpubfs.structural_storage import ProofStorage
from multigpubfs.schreier_digits import compile_schreier_product_graph,restore_schreier_product_graph
from multigpubfs.traversal_coordinates import (
    compile_traversal_coordinates,capacity_projection,restore_traversal_result,
    _SchreierProof,projection_publisher,
)
from multigpubfs.traversal_receipt import (
    write_analytic_state_archive,write_state_archive,iter_archived_states,
    completed_archive_rank_bytes,
)
from test_traversal_coordinates import _write_native


def _overlapping_graph():
    S=tuple(permutations(range(3)));index={p:i for i,p in enumerate(S)}
    a=tuple(index[tuple((1,0,2)[v] for v in p)] for p in S)
    b=tuple(index[tuple((1,2,0)[v] for v in p)] for p in S)
    pairs=((0,1),(1,2),(2,0));states=tuple(product(range(6),repeat=2));ids={x:i for i,x in enumerate(states)}
    moves=[]
    for f in range(3):
        for m in (a,b):
            moves.append(tuple(tuple(ids[tuple(m[v] if k==f else v for k,v in zip(pair,t))]
                                     for t in states) for pair in pairs))
    dim=108;matrices=[]
    for move in moves:
        M=[0]*(dim*dim)
        for f,m in enumerate(move):
            for i,j in enumerate(m):M[(f*36+j)*dim+f*36+i]=1
        matrices.append((M,2))
    return GraphDefinition.matrix(dim,1,matrices,([1]+[0]*35)*3)


def _caps():
    return dict.fromkeys(("permutation_bitmap_v1","bitmap_dense_frontier_v1",
                          "permutation_bitmap_position_orbits_v1"),True)


def test_maxmemory_defers_exact_schreier_chart_until_live_capacity():
    g=_overlapping_graph();pending=[];bounds={}
    baseline,old=compile_traversal_coordinates(g,preset="maxmemory",env={},
                    deferred_projection=pending,orbit_bounds=bounds)
    assert baseline.state_elements==91 and old["kind"]=="matrix-root-module-v1"
    candidate,=pending;n,p=candidate
    assert isinstance(p,_SchreierProof) and n.state_elements==9
    assert bounds==dict(graph_digest=baseline.digest(),certified_reachable_states=216)
    result={}
    assert capacity_projection(candidate,[{"free_bytes":1<<20}],_caps(),{},None,False,
                              baseline=baseline,preset="maxmemory",diagnostics=result)
    assert result["rank_domain"]==216 and result["native_admission_required"]
    assert result["baseline_coordinates"]["reason"]=="EXACT_RANK_DOMAIN_NOT_MATRIX_MODULUS_POWER"
    assert not capacity_projection(candidate,[{"free_bytes":95}],_caps(),{},None,False,
                              baseline=baseline,preset="maxmemory")
    assert not capacity_projection(candidate,[{"free_bytes":1<<20}],{}, {},None,False,
                              baseline=baseline,preset="maxmemory")
    assert not capacity_projection(candidate,[{"free_bytes":1<<20}],_caps(),{},None,True,
                              baseline=baseline,preset="maxmemory")
    assert not capacity_projection(candidate,[{"free_bytes":1<<20}],_caps(),{},None,False,
                              baseline=baseline,preset="balanced")
    # A wider but already comparable exact ranked baseline retains
    # priority. This is distinct from rejecting equal physical width.
    wider=GraphDefinition.permutation([m+[n.state_elements] for m in n.action["generators"]],
                                     n.start+[0])
    detail={}
    assert not capacity_projection(candidate,[{"free_bytes":1<<20}],_caps(),{},None,False,
                              baseline=wider,preset="maxmemory",diagnostics=detail)
    assert detail["reason"]=="BASELINE_ALREADY_ADMITS_COMPARABLE_RANK"
    assert not capacity_projection(candidate,[{"free_bytes":1<<20}],_caps(),{},None,False,
                              baseline=n,preset="maxmemory")
    pending=[]
    compile_traversal_coordinates(g,preset="balanced",env={},deferred_projection=pending)
    assert not pending


@pytest.mark.parametrize("version,width",[(1,42),(2,15),(3,9),(4,9)])
def test_reopened_schreier_archive_and_forged_decoder_rejected(tmp_path,version,width):
    parent=tmp_path;tmp_path=parent/"pending";tmp_path.mkdir()
    g=_overlapping_graph()
    plan=compile_schreier_product_graph(g,ProofStorage(None),intrinsic=version>=2,features=version>=3,coarsen=version>=4);assert plan is not None
    n=plan.graph;p=_SchreierProof(plan)
    layers=n.exact_layers(216);sizes=list(map(len,layers))
    rank,current,previous,limited=write_analytic_state_archive(
        tmp_path,n,SimpleNamespace(iter_layer_states=lambda d:iter(layers[d])),
        sizes,None,count_complete=True,sample_limit=1000)
    assert not limited
    report=_write_native(tmp_path,n,sizes,current,previous)
    report.update(world=1,save_all_states=True)
    report["state_archive"]=write_state_archive(tmp_path,report,[rank])
    restored=restore_traversal_result(g,n,tmp_path,report,p,save_all_states=True)
    archive=json.loads(json.dumps(restored["state_archive"]))
    published=parent/"published";tmp_path.rename(published);tmp_path=published
    assert archive["state_encoding"]=="schreier_product_i64_le_v1"
    assert archive["state_width"]==g.state_elements
    assert archive["storage"]["state_width"]==n.state_elements
    assert sum(x["states"]["bytes"] for x in archive["storage"]["ranks"])==8*width*216
    for depth,expected in enumerate(g.exact_layers(216)):
        assert set(iter_archived_states(tmp_path,archive,depth))==set(map(tuple,expected))
    assert completed_archive_rank_bytes(g,tmp_path,restored)
    assert restore_schreier_product_graph(g,archive["coordinates"]).proof()==archive["coordinates"]
    archive["coordinates"]["decoder_sha256"]="0"*64
    raw=json.dumps({k:v for k,v in archive.items() if k not in ("manifest","manifest_sha256")},
                   sort_keys=True,separators=(",",":")).encode()
    (tmp_path/"state-archive.json").write_bytes(raw)
    archive["manifest_sha256"]=sha256(raw).hexdigest()
    with pytest.raises(RuntimeError,match="STATE_ARCHIVE_COLUMN_CERTIFICATE"):
        list(iter_archived_states(tmp_path,archive,0))



def test_incomplete_schreier_prefix_and_unstarted_projection_replacement(tmp_path):
    g=_overlapping_graph();pending=[]
    baseline,old=compile_traversal_coordinates(g,preset="maxmemory",env={},deferred_projection=pending)
    native,proof=pending[0]
    final=tmp_path/"public"
    with projection_publisher(g,final,save_all_states=False) as select:
        before,_=select(baseline,old)
        assert not before.exists()
        output,release=select(native,proof)
        assert not before.parent.exists()
        output.mkdir()
        layers=native.exact_layers(216)[:3]
        report=_write_native(output,native,list(map(len,layers)),layers[-1],layers[-2],complete=False)
        release()
        restored=restore_traversal_result(g,native,output,report,proof)
        assert restored["status"]=="INCOMPLETE"
        assert restored["graph_digest"]==g.digest()
        assert restored["layer_sizes"]==[1,6,21]
        snapshot=json.loads((output/"states.json").read_bytes())
        assert set(map(tuple,snapshot["current"]))=={tuple(proof.plan.decode(x)) for x in layers[-1]}
    assert final.exists() and json.loads((final/"graph.json").read_bytes())==g.to_dict()


@pytest.mark.parametrize("supported",[False,True])
def test_ordinary_cluster_controller_live_schreier_selection(tmp_path,monkeypatch,supported):
    # Controller contract only; the stand-in reports independently
    # traversed CPU layers, not a physical GPU benchmark.
    from multigpubfs import api,cluster
    g=_overlapping_graph()
    monkeypatch.setattr(api,"_analytic_plan",lambda *_a,**_kw:None)
    caps=_caps() if supported else {}
    def remote(session,graph,output,preset,seconds,**opts):
        assert graph.state_elements==91
        assert opts["_orbit_bounds"]==dict(graph_digest=graph.digest(),certified_reachable_states=216)
        selected=opts["_choose_projection"]([{"free_bytes":1<<30}]*2,caps,{},None,
                                             topology=(True,("node","node")))
        if supported:
            assert selected is not None
            graph,output=selected
            assert graph.action_kind=="permutation" and graph.state_elements==9
        else:
            assert selected is None
        output.mkdir()
        layers=graph.exact_layers(216)
        report=_write_native(output,graph,list(map(len,layers)),layers[-1],layers[-2])
        return dict(report,cluster_memory_backend="segmented24")
    peer=SimpleNamespace(traverse=remote,_validate_session=lambda _:None)
    monkeypatch.setattr(cluster,"current_cluster",lambda:peer)
    public=tmp_path/"result"
    with api.open_session(gpus=2) as session:
        result=session.bfs(g,preset="maxmemory",output=public)
    assert result.output==public and result.report["graph_digest"]==g.digest()
    assert result.layer_sizes==[1,6,21,44,63,54,27]
    evidence=result.report["native_traversal_coordinates"]
    assert evidence["kind"]==("schreier-product-v4" if supported else "matrix-root-module-v1")
    live=next(a for a in result.report["session_policy"]["structural_selection_attempts"]
              if a["stage"]=="live_projection")
    assert live["outcome"]==("CANDIDATE" if supported else "RETAINED_BASELINE")
    assert set(map(tuple,result.get_layer(result.completed_depth)))==set(map(tuple,g.exact_layers(216)[-1]))



def test_arithmetic_domain_exclusion_is_codec_specific():
    from multigpubfs.memory_admission import uniform_matrix_rank_domain_possible
    for q in (2,3,6,11):
        g=GraphDefinition.matrix(1,1,[([1],q)],[0])
        assert all(uniform_matrix_rank_domain_possible(g,q**k) for k in range(6))
        assert uniform_matrix_rank_domain_possible(g,q**2+1) is False
    mixed=GraphDefinition.matrix(1,1,[([1],2),([1],3)],[0])
    assert uniform_matrix_rank_domain_possible(mixed,6) is None
    perm=GraphDefinition.permutation([[1,0]],[0,1])
    assert uniform_matrix_rank_domain_possible(perm,2) is None
