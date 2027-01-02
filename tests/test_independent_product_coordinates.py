from itertools import product
from multigpubfs.independent_product_coordinates import compile_independent_product
from multigpubfs.structural_storage import ProofStorage


def _check(rows,moves,b):
    for x in product(*(range(len(r)) for r in rows)):
        assert b.decode(b.encode(x))==x
        for g,m in enumerate(moves):
            assert b.decode(tuple(a[v] for a,v in zip(b.moves[g],b.encode(x))))==tuple(a[v] for a,v in zip(m,x))


def test_direct_localized_product_preserves_shared_labels():
    A=(1,2,0);B=(1,2,3,0);I=tuple(range(3));J=tuple(range(4))
    moves=((A,J),(I,B),(A,B),(A,B),(I,J))
    rows=(tuple((i,) for i in I),tuple((i,) for i in J))
    r={};b=compile_independent_product(rows,moves,ProofStorage(None),lease=10000,receipt=r)
    assert b.codec.domain==12 and b.codec.local_words==((((0,1),),),(((1,1),),))
    assert r["status"]=="CERTIFIED" and r["powers"]==0
    _check(rows,moves,b)


def test_shared_powers_recover_crt_without_adding_edges():
    A=(1,2,0);B=(1,2,3,0);rows=(tuple((i,) for i in range(3)),tuple((i,) for i in range(4)))
    moves=((A,B),);r={};b=compile_independent_product(rows,moves,ProofStorage(None),lease=1000,receipt=r)
    assert b.codec.domain==12 and r["powers"]==2 and b.moves==moves
    assert b.codec.local_words==((("power",((0,1),),4),),(("power",((0,1),),3),))
    _check(rows,moves,b)


def test_commutator_localizes_only_actual_noncommuting_action():
    I=(0,1,2);A=(1,0,2);B=(0,2,1);t=(1,0)
    rows=(tuple((i,) for i in I),((0,),(1,)))
    moves=((A,t),(B,t),(I,t));r={}
    b=compile_independent_product(rows,moves,ProofStorage(None),lease=1000,receipt=r)
    assert b.codec.domain==6 and r["commutators"]>=1
    assert b.codec.local_words[0][0]==((0,1),(1,1),(0,-1),(1,-1))
    _check(rows,moves,b)


def test_diagonal_action_refusal_not_false_product():
    A=(1,2,0);B=(1,0,2);rows=(tuple((i,) for i in range(3)),)*2
    r={};assert compile_independent_product(rows,((A,A),(B,B)),ProofStorage(None),lease=10000,receipt=r) is None
    assert r["status"]=="LOCALIZED_ORBIT_INCOMPLETE"
    assert compile_independent_product(rows,((A,A),),ProofStorage(None),lease=0,receipt=r) is None
    assert r["work"]==0


def _product_moves():
    from test_incidence_features import _subset_action
    A,sa=_subset_action(8,2);B,sb=_subset_action(8,3);a,b=len(sa),len(sb)
    I=tuple(range(a));J=tuple(range(b))
    moves=((A[0],J),(A[1],J),(I,B[0]),(I,B[1]),(A[0],B[0]),(A[0],B[0]),(I,J))
    return (a,b),moves


def _matrix_product_source():
    from multigpubfs import GraphDefinition
    (a,b),moves=_product_moves();n=a+b;matrices=[]
    for move in moves:
        arr=[0]*(n*n)
        for offset,m in ((0,move[0]),(a,move[1])):
            for i,j in enumerate(m):arr[(offset+j)*n+offset+i]=1
        matrices.append((arr,2))
    return GraphDefinition.matrix(n,1,matrices,[1]+[0]*(a-1)+[1]+[0]*(b-1))


def test_localized_product_native_matrix_full_rank_and_width_proof():
    from multigpubfs.schreier_digits import compile_schreier_product_graph,restore_schreier_product_graph
    from multigpubfs.traversal_coordinates import compile_traversal_coordinates,capacity_projection
    from test_schreier_traversal_coordinates import _caps
    source=_matrix_product_source();(a,b),moves=_product_moves();n=a*b
    p=compile_schreier_product_graph(source,ProofStorage(None))
    assert p.graph.state_elements==16 and p.hull_size==n
    assert p.proof()["kind"]=="localized-product-v1"
    assert p.facts["localized_product_portfolio"]["arithmetic"]["status"]=="EXCLUDED"
    assert p.facts["localized_product_portfolio"]["legacy_refinement_work"]==0
    assert restore_schreier_product_graph(source,p.proof()).proof()==p.proof()
    # Independent labelled tuple BFS and original physical one-hot
    # realization. Do not enumerate a second dense matrix product.
    seen={(0,0)};layer={(0,0)};expected=[]
    while layer:
        expected.append({tuple(int(j==x) for j in range(a))+tuple(int(j==y) for j in range(b))
                         for x,y in layer})
        nxt={(g[x],h[y]) for x,y in layer for g,h in moves}-seen
        seen|=nxt;layer=nxt
    assert len(seen)==n
    native=p.graph.exact_layers(n)
    assert len(native)==len(expected)
    for X,Y in zip(expected,native):
        assert X=={tuple(p.decode(x)) for x in Y}
        for x in Y:assert p.encode(p.decode(x))==list(x)
    pending=[];base,_=compile_traversal_coordinates(source,preset="maxmemory",env={},deferred_projection=pending)
    assert pending[0][0].state_elements==16
    detail={}
    assert capacity_projection(pending[0],[{"free_bytes":1<<20}],_caps(),{},None,False,
                                baseline=base,preset="maxmemory",diagnostics=detail)
    assert detail["rank_domain"]==n


def test_incidence_failure_preserves_already_admitted_independent_factor():
    from multigpubfs.schreier_digits import refine_incidence_blocks
    (a,b),moves=_product_moves();rows=tuple(tuple((i,) for i in range(q)) for q in (a,b))
    lease=sum(q*q*len({m[i] for m in moves}) for i,q in enumerate((a,b)))
    base=compile_independent_product(rows,moves,ProofStorage(None),lease=lease)
    receipt={}
    selected=refine_incidence_blocks(base,ProofStorage(None),lease=lease-base.work,
                                     protect_fallback=True,receipt=receipt)
    assert selected.widths==(28,8)
    assert receipt["work"]<=lease-base.work


def test_mixed_direct_chart_selection_combines_distinct_exact_representations():
    from test_incidence_features import _subset_action
    from test_intrinsic_features import _alternating_four
    from multigpubfs.schreier_digits import refine_localized_product_blocks
    A=_alternating_four();B,states=_subset_action(8,2);a,b=len(A[0]),len(states)
    I=tuple(range(a));J=tuple(range(b));moves=tuple((m,J) for m in A)+tuple((I,m) for m in B)
    rows=tuple(tuple((i,) for i in range(q)) for q in (a,b))
    base=compile_independent_product(rows,moves,ProofStorage(None),lease=20000)
    p,receipt=refine_localized_product_blocks(base,ProofStorage(None),input_lease=20000)
    assert p.widths==(4,8) and p.facts["merged_direct_charts"]
    for x in product(range(a),range(b)):
        c=p.encode(x);assert p.decode(c)==x
        native=tuple(f.rows[i] for f,i in zip((f for chart in p.charts for f in chart.factors),c))
        for g,m in enumerate(moves):
            child=tuple(tuple(v[j] for j in gather) for v,gather in zip(native,p.gathers[g]))
            enc=p.encode(tuple(t[v] for t,v in zip(m,x)))
            assert child==tuple(f.rows[i] for f,i in zip((f for chart in p.charts for f in chart.factors),enc))


def test_localized_product_complete_archive_reopens(tmp_path):
    from types import SimpleNamespace
    from hashlib import sha256
    import json,pytest
    from multigpubfs.schreier_digits import compile_schreier_product_graph
    from multigpubfs.traversal_coordinates import _SchreierProof,restore_traversal_result
    from multigpubfs.traversal_receipt import write_analytic_state_archive,write_state_archive,iter_archived_states,completed_archive_rank_bytes
    from test_traversal_coordinates import _write_native
    source=_matrix_product_source();p=compile_schreier_product_graph(source,ProofStorage(None))
    native=p.graph;n=p.hull_size;proof=_SchreierProof(p)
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
    assert archive["coordinates"]["kind"]=="localized-product-v1"
    assert sum(x["states"]["bytes"] for x in archive["storage"]["ranks"])==8*16*n
    for d,layer in enumerate(layers):
        assert set(iter_archived_states(final,archive,d))=={tuple(p.decode(x)) for x in layer}
    assert completed_archive_rank_bytes(source,final,restored)
    archive["coordinates"]["decoder_sha256"]="0"*64
    raw=json.dumps({k:v for k,v in archive.items() if k not in ("manifest","manifest_sha256")},
                   sort_keys=True,separators=(",",":")).encode()
    (final/"state-archive.json").write_bytes(raw);archive["manifest_sha256"]=sha256(raw).hexdigest()
    with pytest.raises(RuntimeError,match="STATE_ARCHIVE_COLUMN_CERTIFICATE"):
        list(iter_archived_states(final,archive,0))
