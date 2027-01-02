from itertools import product
from random import Random
import pytest
from multigpubfs.separable_dependency_coordinates import compile_separable_dependency,compile_separable_coordinates
from multigpubfs.structural_storage import ProofStorage


def _family(k):
    from test_intrinsic_features import _alternating_four
    A=_alternating_four();n=len(A[0]);I=tuple(range(n));J=(0,1,2);C=(1,2,0)
    rows=(tuple((i,) for i in range(n)),)*k+(tuple((i,) for i in range(3)),)
    moves=tuple(tuple(A[j] if i==f else I for i in range(k))+(C if j==0 else J,)
                for f in range(k) for j in range(2))
    return rows,moves


def _matrix_source(k):
    from multigpubfs import GraphDefinition
    rows,moves=_family(k);sizes=tuple(map(len,rows));w=sum(sizes);mat=[]
    for move in moves:
        a=[0]*(w*w);off=0
        for m in move:
            for i,j in enumerate(m):a[(off+j)*w+off+i]=1
            off+=len(m)
        mat.append((a,2))
    return GraphDefinition.matrix(w,1,mat,[v for q in sizes for v in [1]+[0]*(q-1)]),moves


def test_separable_joint_dependency_exact_all_source_tuples():
    rows,moves=_family(2);r={}
    plan=compile_separable_coordinates(rows,moves,ProofStorage(None),lease=1000,receipt=r)
    assert plan.codec.domain==144 and plan.codec.target==2
    assert r["attempts"][-1]["pair_peak"]==3 and r["work"]<=1000
    for x in product(range(12),repeat=2):
        physical=plan.decode(x);assert plan.encode(physical)==x
        for g,m in enumerate(moves):
            child=tuple(t[v] for t,v in zip(m,physical))
            native=tuple(t[v] for t,v in zip(plan.moves[g],x))
            assert plan.decode(native)==child and plan.encode(child)==native
        bad=physical[:2]+((physical[2]+1)%3,)
        assert plan.encode(bad) is None


def test_finite_pair_automaton_refutes_noncommuting_target():
    I=(0,1);a=(1,0);rows=(((0,),(1,)),)*2+(((0,),(1,),(2,)),)
    # Source factors commute, these target swaps do not. No
    # joint function can have the proposed labelled equivariance.
    moves=((a,I,(1,0,2)),(I,a,(0,2,1)))
    r={};assert compile_separable_dependency(rows,moves,2,ProofStorage(None),lease=10000,receipt=r) is None
    assert r["status"]=="EQUIVARIANCE_REFUTED"
    r={};assert compile_separable_dependency(rows,((a,I,(1,0,2)),(a,I,(0,2,1))),
                                   2,ProofStorage(None),lease=10000,receipt=r) is None
    assert r["status"]=="LABEL_COLLISION"
    r={};assert compile_separable_dependency(rows,((a,I,(0,1,2)),(I,a,(0,1,2))),
                                   2,ProofStorage(None),lease=10000,receipt=r) is None
    assert r["status"]=="TARGET_NOT_SURJECTIVE"


def test_separable_source_word_order_with_nonabelian_target():
    from test_intrinsic_quotients import _regular_product
    A=_regular_product(1);n=len(A[0]);I=tuple(range(n));states=tuple(product(range(n),range(n)));idx={x:i for i,x in enumerate(states)}
    sources=tuple((m,I) for m in A)+tuple((I,m) for m in A)
    moves=tuple((a,b,tuple(idx[a[x],b[y]] for x,y in states)) for a,b in sources)
    rows=(tuple((i,) for i in range(n)),)*2+(tuple((i,) for i in range(n*n)),)
    r={};p=compile_separable_dependency(rows,moves,2,ProofStorage(None),lease=100000,receipt=r)
    assert p.codec.domain==n*n and r["pair_peak"]==n*n
    for x in states:
        assert p.decode(x)==x+(idx[x],)
        for g,m in enumerate(moves):
            assert p.decode(tuple(t[v] for t,v in zip(p.moves[g],x)))==tuple(t[v] for t,v in zip(m,p.decode(x)))


@pytest.mark.parametrize("k,expected",[(8,32),(12,48),(20,80)])
def test_large_separable_matrix_and_grouped_colored_coordinates(k,expected):
    from multigpubfs.schreier_digits import compile_schreier_product_graph,restore_schreier_product_graph
    source,moves=_matrix_source(k);p=compile_schreier_product_graph(source,ProofStorage(None),early_separable=False)
    assert p.proof()["kind"]=="separable-dependency-v1" and p.hull_size==12**k
    assert p.graph.state_elements==expected
    assert p.facts["separable_dependency"]["attempts"][-1]["pair_peak"]==3
    assert p.facts["grouped_local_refinement"]["groups"]==1
    assert p.facts["separable_total_acquisition_work"]<=4*p.facts["input_lease"]
    assert all(r is p.blocks.native_catalogues[0] for r in p.blocks.native_catalogues)
    assert restore_schreier_product_graph(source,p.proof()).proof()==p.proof()
    # The finite proof covers the whole product. Independently
    # exercise selected actual source vectors, not an exhaustive
    # enumeration of the exponential domain.
    rng=Random(8)
    for _ in range(10):
        x=tuple(rng.randrange(12) for _ in range(k))
        local=p.blocks.codec.decode(x)
        physical=list(source.start)
        for pos,rows,i in zip(p.positions,p.physical_rows,local):
            for j,v in zip(pos,rows[i]):physical[j]=v
        native=p.encode(physical);assert p.decode(native)==physical
        raw=[];off=0
        for q in [12]*k+[3]:raw.append(physical[off:off+q].index(1));off+=q
        for g,m in enumerate(moves):
            expected_vector=[j for i,q in zip((t[v] for t,v in zip(m,raw)),[12]*k+[3]) for j in (int(v==i) for v in range(q))]
            child=[native[j] for j in p.graph.action["generators"][g]]
            assert p.decode(child)==expected_vector


def test_exhausted_separable_source_probe_accounts_work():
    rows,moves=_family(8);r={}
    assert compile_separable_coordinates(rows,moves,ProofStorage(None),lease=80,receipt=r) is None
    assert r["work"]<=80 and r["work"]==sum(x["work"] for x in r["attempts"])


@pytest.mark.parametrize("early",[False,True])
def test_separable_complete_archive_and_original_layer_sets(tmp_path,early):
    from types import SimpleNamespace
    from hashlib import sha256
    import json
    from multigpubfs.schreier_digits import compile_schreier_product_graph
    from multigpubfs.traversal_coordinates import _SchreierProof,restore_traversal_result
    from multigpubfs.traversal_receipt import write_analytic_state_archive,write_state_archive,iter_archived_states,completed_archive_rank_bytes
    from test_traversal_coordinates import _write_native
    source,moves=_matrix_source(2);p=compile_schreier_product_graph(source,ProofStorage(None),early_separable=early)
    kind="separable-dependency-v2" if early else "separable-dependency-v1"
    assert p.proof()["kind"]==kind and p.hull_size==144
    native=p.graph;n=p.hull_size;proof=_SchreierProof(p);path=tmp_path/"pending";path.mkdir()
    layers=native.exact_layers(n);sizes=list(map(len,layers))
    # Independent source tuple oracle, every labelled transition.
    seen={(0,0,0)};layer={(0,0,0)};expected=[]
    while layer:
        expected.append({tuple(j for i,q in zip(x,(12,12,3)) for j in (int(v==i) for v in range(q))) for x in layer})
        nxt={tuple(t[i] for t,i in zip(m,x)) for m in moves for x in layer}-seen
        seen|=nxt;layer=nxt
    assert len(seen)==144
    rank,current,previous,limited=write_analytic_state_archive(path,native,
       SimpleNamespace(iter_layer_states=lambda d:iter(layers[d])),sizes,None,count_complete=True,sample_limit=1000)
    assert not limited
    report=_write_native(path,native,sizes,current,previous)
    report.update(world=1,save_all_states=True)
    report["state_archive"]=write_state_archive(path,report,[rank])
    restored=restore_traversal_result(source,native,path,report,proof,save_all_states=True)
    archive=json.loads(json.dumps(restored["state_archive"]));end=tmp_path/"final";path.rename(end)
    assert archive["coordinates"]["kind"]==kind
    assert sum(x["states"]["bytes"] for x in archive["storage"]["ranks"])==8*n*native.state_elements
    assert len(layers)==len(expected)
    for d,layer in enumerate(expected):assert set(iter_archived_states(end,archive,d))==layer
    assert completed_archive_rank_bytes(source,end,restored)
    archive["coordinates"]["decoder_sha256"]="0"*64
    raw=json.dumps({k:v for k,v in archive.items() if k not in ("manifest","manifest_sha256")},
                   sort_keys=True,separators=(",",":")).encode()
    (end/"state-archive.json").write_bytes(raw);archive["manifest_sha256"]=sha256(raw).hexdigest()
    with pytest.raises(RuntimeError,match="STATE_ARCHIVE_COLUMN_CERTIFICATE"):
        list(iter_archived_states(end,archive,0))


def test_early_omission_probe_uses_actual_support_and_preserves_v1_restore():
    from multigpubfs.schreier_digits import compile_schreier_product_graph,restore_schreier_product_graph
    for k in (4,8):
        source,_=_matrix_source(k)
        old=compile_schreier_product_graph(source,ProofStorage(None),early_separable=False)
        new=compile_schreier_product_graph(source,ProofStorage(None))
        assert new.proof()["kind"]=="separable-dependency-v2"
        assert new.graph.state_elements==4*k
        assert new.facts["separable_dependency"]["early_targets"]==(k,)
        assert new.facts["localized_product_attempt"]["status"]=="SEPARABLE_ACCEPTED"
        assert new.facts["separable_total_acquisition_work"]<old.facts["separable_total_acquisition_work"]
        assert restore_schreier_product_graph(source,new.proof()).proof()==new.proof()
        assert restore_schreier_product_graph(source,old.proof()).proof()==old.proof()


def test_refuted_early_omission_continues_same_projected_full_product():
    from test_incidence_features import _subset_action
    from multigpubfs import GraphDefinition
    from multigpubfs.schreier_digits import compile_schreier_product_graph,restore_schreier_product_graph
    (a,b),states=_subset_action(8,2);n=len(states);I=tuple(range(n));j=(0,1);t=(1,0)
    maps=((a,I,t),(b,I,t),(I,a,t),(I,b,t),(I,I,t),(I,I,j));sizes=(n,n,2);w=sum(sizes)
    matrices=[]
    for move in maps:
        M=[0]*(w*w);off=0
        for m in move:
            for x,y in enumerate(m):M[(off+y)*w+off+x]=1
            off+=len(m)
        matrices.append((M,2))
    g=GraphDefinition.matrix(w,1,matrices,[v for q in sizes for v in [1]+[0]*(q-1)])
    old=compile_schreier_product_graph(g,ProofStorage(None),early_separable=False)
    new=compile_schreier_product_graph(g,ProofStorage(None))
    assert old.proof()==new.proof() and new.proof()["kind"]=="triangular-product-v1"
    assert new.hull_size==n*n*2 and new.graph.state_elements==18
    r=new.facts["separable_dependency_attempt"]
    assert r["early_targets"]==(2,)
    assert r["attempts"][0]["status"]=="LABEL_COLLISION"
    assert new.facts["localized_product"]["work"]==old.facts["localized_product"]["work"]
    assert restore_schreier_product_graph(g,new.proof()).proof()==new.proof()
