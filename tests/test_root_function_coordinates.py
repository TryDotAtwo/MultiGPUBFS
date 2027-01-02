from itertools import product
from multigpubfs.root_function_coordinates import compile_root_function
from multigpubfs.structural_storage import ProofStorage


def test_maximal_functional_source_handles_arbitrary_rooted_quotients():
    # One 12-state cyclic action and differently labelled dependent
    # quotients. The representative need not be first.
    sizes=(4,12,3)
    rows=tuple(tuple((i,) for i in range(q)) for q in sizes)
    maps=tuple(tuple(tuple((x+k)%q for x in range(q)) for q in sizes) for k in (1,3,0,1))
    receipt={};b=compile_root_function(rows,maps,ProofStorage(None),lease=10000,receipt=receipt)
    assert b.codec.representative==1 and b.codec.domain==12 and receipt["status"]=="CERTIFIED"
    assert b.moves[0]==b.moves[3]
    for x in range(12):
        state=(x%4,x,x%3);assert b.encode(state)==(x,);assert b.decode((x,))==state
        for g,m in enumerate(maps):assert b.decode((b.moves[g][0][x],))==tuple(a[v] for a,v in zip(m,state))
    assert b.encode((0,1,1)) is None


def test_root_function_collision_and_lease_do_not_claim_general_impossibility():
    rows=(tuple((i,) for i in range(3)),)*2
    id=(0,1,2);a=(1,2,0);b=(1,0,2)
    r={}
    assert compile_root_function(rows,((a,id),(a,b)),ProofStorage(None),lease=1000,receipt=r) is None
    assert r["status"]=="LABEL_COLLISION"
    assert compile_root_function(rows,((a,a),(b,a)),ProofStorage(None),lease=1000,receipt=r) is None
    assert r["status"]=="STATE_COLLISION"
    assert compile_root_function(rows,((a,a),),ProofStorage(None),lease=0,receipt=r) is None
    assert r["status"]=="DEFERRED" and r["work"]==0


def _matrix_source(degree,k):
    from test_incidence_features import _subset_action
    from multigpubfs import GraphDefinition
    moves,states=_subset_action(degree,k);n=len(states);width=2*n;mat=[]
    for m in moves:
        A=[0]*(width*width)
        for f in range(2):
            for i,j in enumerate(m):A[(f*n+j)*width+f*n+i]=1
        mat.append((A,2))
    return GraphDefinition.matrix(width,1,mat,([1]+[0]*(n-1))*2),n


def test_direct_native_matrix_incidence_and_exact_arithmetic_stop():
    from multigpubfs.schreier_digits import compile_schreier_product_graph,restore_schreier_product_graph
    from multigpubfs.traversal_coordinates import compile_traversal_coordinates,capacity_projection
    from test_schreier_traversal_coordinates import _caps
    for k in (2,3):
        source,n=_matrix_source(8,k)
        old=compile_schreier_product_graph(source,ProofStorage(None),direct=False)
        assert old is None
        p=compile_schreier_product_graph(source,ProofStorage(None))
        assert p.graph.state_elements==8 and p.hull_size==n
        assert p.proof()["kind"]=="root-function-product-v1"
        assert p.facts["root_function_portfolio"]["arithmetic"]["status"]=="EXCLUDED"
        assert p.facts["root_function_portfolio"]["legacy_refinement_work"]==0
        assert p.facts["root_function_portfolio"]["acquisition_work"]<=p.facts["input_lease"]
        assert restore_schreier_product_graph(source,p.proof()).proof()==p.proof()
        for a,b in zip(source.exact_layers(n),p.graph.exact_layers(n),strict=True):
            assert set(map(tuple,a))=={tuple(p.decode(x)) for x in b}
            for x in b:assert p.encode(p.decode(x))==list(x)
        pending=[];baseline,old=compile_traversal_coordinates(source,preset="maxmemory",env={},deferred_projection=pending)
        assert baseline.state_elements==n and pending[0][0].state_elements==8
        detail={}
        assert capacity_projection(pending[0],[{"free_bytes":1<<20}],_caps(),{},None,False,
                                    baseline=baseline,preset="maxmemory",diagnostics=detail)
        assert detail["rank_domain"]==n and detail["native_admission_required"]


def test_direct_root_function_new_archive_roundtrip(tmp_path):
    from types import SimpleNamespace
    import json
    from multigpubfs.schreier_digits import compile_schreier_product_graph
    from multigpubfs.traversal_coordinates import _SchreierProof,restore_traversal_result
    from multigpubfs.traversal_receipt import write_analytic_state_archive,write_state_archive,iter_archived_states
    from test_traversal_coordinates import _write_native
    source,n=_matrix_source(8,2)
    p=compile_schreier_product_graph(source,ProofStorage(None));native=p.graph;proof=_SchreierProof(p)
    path=tmp_path/"pending";path.mkdir();layers=native.exact_layers(n);sizes=list(map(len,layers))
    rank,current,previous,limited=write_analytic_state_archive(path,native,
        SimpleNamespace(iter_layer_states=lambda d:iter(layers[d])),sizes,None,count_complete=True,sample_limit=1000)
    assert not limited
    report=_write_native(path,native,sizes,current,previous)
    report.update(world=1,save_all_states=True)
    report["state_archive"]=write_state_archive(path,report,[rank])
    restored=restore_traversal_result(source,native,path,report,proof,save_all_states=True)
    archive=json.loads(json.dumps(restored["state_archive"]))
    final=tmp_path/"final";path.rename(final)
    assert archive["coordinates"]["kind"]=="root-function-product-v1"
    for i,a in enumerate(source.exact_layers(n)):
        assert set(iter_archived_states(final,archive,i))==set(map(tuple,a))
