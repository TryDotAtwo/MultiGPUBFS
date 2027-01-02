from itertools import product
from random import Random
import pytest
from multigpubfs.multi_separable_coordinates import compile_multi_separable_coordinates
from multigpubfs.structural_storage import ProofStorage


def _family(k,t):
    from test_intrinsic_features import _alternating_four
    A=_alternating_four();n=len(A[0]);I=tuple(range(n));J=(0,1,2);C=(1,2,0)
    rows=(tuple((i,) for i in range(n)),)*k+(tuple((i,) for i in range(3)),)*t
    moves=tuple(tuple(A[j] if i==f else I for i in range(k))+
                tuple(C if j==0 and (z==0 or f%t==z-1) else J for z in range(t))
                for f in range(k) for j in range(2))
    return rows,moves


def _matrix_source(k,t):
    from multigpubfs import GraphDefinition
    rows,moves=_family(k,t);sizes=tuple(map(len,rows));w=sum(sizes);mat=[]
    for move in moves:
        a=[0]*(w*w);off=0
        for m in move:
            for i,j in enumerate(m):a[(off+j)*w+off+i]=1
            off+=len(m)
        mat.append((a,2))
    return GraphDefinition.matrix(w,1,mat,[v for q in sizes for v in [1]+[0]*(q-1)]),moves,sizes


def test_multiple_joint_targets_share_source_product_and_preserve_correlations():
    rows,moves=_family(2,2);r={}
    p=compile_multi_separable_coordinates(rows,moves,(0,1),ProofStorage(None),lease=10000,receipt=r)
    assert p.codec.domain==144 and p.codec.sources==(0,1) and p.codec.targets==(2,3)
    assert len(r["target_proofs"])==2 and all(x["pair_peak"]==3 for x in r["target_proofs"])
    assert any(x["constant_layers"]>0 for x in r["target_proofs"])
    assert all(x["distinct_pair_actions"]>0 for x in r["target_proofs"])
    for x in product(range(12),repeat=2):
        local=p.decode(x);assert p.encode(local)==x
        for g,m in enumerate(moves):
            y=tuple(t[v] for t,v in zip(p.moves[g],x))
            assert p.decode(y)==tuple(t[v] for t,v in zip(m,local))
        bad=local[:-1]+((local[-1]+1)%3,)
        assert p.encode(bad) is None


def test_label_conflict_cover_augments_mandatory_sources_exactly():
    # A and B have witnessed singleton labels. C moves jointly
    # with D=C and E=parity(A)+C. The actual label conflict
    # forces retaining at least one of C,D,E.
    A=tuple(range(4));a=(1,2,3,0);aa=(2,3,0,1)
    B=(0,1,2);b=(1,2,0);I=(0,1);flip=(1,0)
    sizes=(4,3,2,2,2);rows=tuple(tuple((i,) for i in range(q)) for q in sizes)
    moves=((a,B,I,I,flip),(aa,B,I,I,I),(A,b,I,I,I),
           (A,B,flip,flip,flip),(A,B,I,I,I))
    r={};p=compile_multi_separable_coordinates(rows,moves,(0,1),ProofStorage(None),lease=10000,receipt=r)
    assert p.codec.sources==(0,1,2) and p.codec.targets==(3,4)
    assert r["label_constraints"]>=1 and p.codec.domain==24
    for a,b,c in product(range(4),range(3),range(2)):
        x=(a,b,c);assert p.decode(x)==x+(c,(a+c)%2)
        for g,m in enumerate(moves):assert p.decode(tuple(t[v] for t,v in zip(p.moves[g],x)))==tuple(t[v] for t,v in zip(m,p.decode(x)))


def test_multi_target_refutation_and_lease_never_claim_wrong_orbit():
    I=(0,1);a=(1,0);J=(0,1,2)
    rows=(((0,),(1,)),)*3+(((0,),(1,),(2,)),)
    # One target parity, one noncommuting target: the latter
    # cannot be a function of the commuting source bits.
    moves=((a,I,a,(1,0,2)),(I,a,a,(0,2,1)))
    r={};assert compile_multi_separable_coordinates(rows,moves,(0,1),ProofStorage(None),lease=10000,receipt=r) is None
    assert r["status"] in ("EQUIVARIANCE_REFUTED","TARGET_NOT_SURJECTIVE")
    rows,moves=_family(8,3);r={}
    assert compile_multi_separable_coordinates(rows,moves,tuple(range(8)),ProofStorage(None),lease=30,receipt=r) is None
    assert r["work"]<=30


@pytest.mark.parametrize("k,t",[(4,2),(8,3),(12,4),(20,4)])
def test_actual_multi_target_matrix_native_coordinates(k,t):
    from multigpubfs.schreier_digits import compile_schreier_product_graph,restore_schreier_product_graph
    source,moves,sizes=_matrix_source(k,t)
    p=compile_schreier_product_graph(source,ProofStorage(None))
    assert p.proof()["kind"]=="multi-separable-dependency-v1"
    assert p.graph.state_elements==4*k and p.hull_size==12**k
    assert p.facts["multi_separable_dependency"]["sources"]==tuple(range(k))
    assert p.facts["multi_separable_dependency"]["targets"]==tuple(range(k,k+t))
    assert p.facts["separable_total_acquisition_work"]<=4*p.facts["input_lease"]
    assert all(x["pair_peak"]==3 for x in p.facts["multi_separable_dependency"]["target_proofs"])
    assert all(r is p.blocks.native_catalogues[0] for r in p.blocks.native_catalogues)
    assert restore_schreier_product_graph(source,p.proof()).proof()==p.proof()
    rng=Random(18)
    for _ in range(5):
        x=tuple(rng.randrange(12) for _ in range(k));local=p.blocks.codec.decode(x)
        physical=list(source.start)
        for pos,rows,i in zip(p.positions,p.physical_rows,local):
            for j,v in zip(pos,rows[i]):physical[j]=v
        native=p.encode(physical);assert p.decode(native)==physical
        raw=[];off=0
        for q in sizes:raw.append(physical[off:off+q].index(1));off+=q
        for g,m in enumerate(moves):
            expected=[j for i,q in zip((a[v] for a,v in zip(m,raw)),sizes) for j in (int(v==i) for v in range(q))]
            child=[native[j] for j in p.graph.action["generators"][g]]
            assert p.decode(child)==expected


def test_multi_separable_durable_archive_matches_actual_source_layers(tmp_path):
    import json
    from types import SimpleNamespace
    from hashlib import sha256
    from multigpubfs.schreier_digits import compile_schreier_product_graph
    from multigpubfs.traversal_coordinates import _SchreierProof,restore_traversal_result
    from multigpubfs.traversal_receipt import write_analytic_state_archive,write_state_archive,iter_archived_states,completed_archive_rank_bytes
    from test_traversal_coordinates import _write_native
    source,moves,sizes=_matrix_source(2,2);p=compile_schreier_product_graph(source,ProofStorage(None))
    assert p.proof()["kind"]=="multi-separable-dependency-v1" and p.hull_size==144
    native=p.graph;n=p.hull_size;proof=_SchreierProof(p);path=tmp_path/"pending";path.mkdir()
    layers=native.exact_layers(n);lengths=list(map(len,layers))
    actual={(0,)*len(sizes)};seen=set(actual);expected=[]
    while actual:
        expected.append({tuple(j for i,q in zip(x,sizes) for j in (int(v==i) for v in range(q))) for x in actual})
        nxt={tuple(t[i] for t,i in zip(m,x)) for m in moves for x in actual}-seen
        seen|=nxt;actual=nxt
    assert len(seen)==144
    rank,current,previous,limited=write_analytic_state_archive(path,native,
       SimpleNamespace(iter_layer_states=lambda d:iter(layers[d])),lengths,None,count_complete=True,sample_limit=1000)
    assert not limited
    report=_write_native(path,native,lengths,current,previous)
    report.update(world=1,save_all_states=True)
    report["state_archive"]=write_state_archive(path,report,[rank])
    restored=restore_traversal_result(source,native,path,report,proof,save_all_states=True)
    archive=json.loads(json.dumps(restored["state_archive"]));end=tmp_path/"final";path.rename(end)
    assert archive["coordinates"]["kind"]=="multi-separable-dependency-v1"
    assert sum(x["states"]["bytes"] for x in archive["storage"]["ranks"])==8*n*native.state_elements
    assert len(layers)==len(expected)
    for d,x in enumerate(expected):assert set(iter_archived_states(end,archive,d))==x
    assert completed_archive_rank_bytes(source,end,restored)
    archive["coordinates"]["decoder_sha256"]="0"*64
    raw=json.dumps({k:v for k,v in archive.items() if k not in ("manifest","manifest_sha256")},
                   sort_keys=True,separators=(",",":")).encode()
    (end/"state-archive.json").write_bytes(raw);archive["manifest_sha256"]=sha256(raw).hexdigest()
    with pytest.raises(RuntimeError,match="STATE_ARCHIVE_COLUMN_CERTIFICATE"):
        list(iter_archived_states(end,archive,0))
