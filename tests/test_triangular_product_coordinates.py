from itertools import product
from random import Random
import pytest
from multigpubfs.independent_product_coordinates import compile_independent_product,TriangularProductCodec
from multigpubfs.structural_storage import ProofStorage


def _word_map(word,moves,i,n):
    ident=tuple(range(n))
    def mul(a,b):return tuple(a[x] for x in b)
    def power(m,e):
        if e<0:
            inv=[0]*n
            for x,y in enumerate(m):inv[y]=x
            m=tuple(inv);e=-e
        result=ident
        while e:
            if e&1:result=mul(result,m)
            e//=2
            if e:m=mul(m,m)
        return result
    if word and word[0]=="power":
        return power(_word_map(word[1],moves,i,n),word[2])
    result=ident
    for label,e in reversed(word):result=mul(power(moves[label][i],e),result)
    return result


def _verify_stages(codec,moves):
    active=tuple(range(len(codec.radix)))
    for present,finished,words in codec.stages:
        assert present==active and finished
        for i,local in zip(finished,words):
            maps=[]
            for word in local:
                for j in present:
                    m=_word_map(word,moves,j,codec.radix[j])
                    if i==j:maps.append(m)
                    else:assert m==tuple(range(codec.radix[j]))
            seen={0};todo=[0]
            for x in todo:
                for m in maps:
                    y=m[x]
                    if y not in seen:seen.add(y);todo.append(y)
            assert len(seen)==codec.radix[i]
        active=tuple(i for i in active if i not in finished)
    assert not active


@pytest.mark.parametrize("n",[5,12,30])
def test_pair_cancellation_and_reverse_elimination(n):
    a=tuple((i+1)%n for i in range(n));b=tuple((i+2)%n for i in range(n))
    rows=(tuple((i,) for i in range(n)),)*2;moves=((a,a),(a,b))
    old={}
    assert compile_independent_product(rows,moves,ProofStorage(None),lease=100000,receipt=old) is None
    r={};p=compile_independent_product(rows,moves,ProofStorage(None),lease=100000,receipt=r,triangular=True)
    assert isinstance(p.codec,TriangularProductCodec) and p.codec.domain==n*n
    assert r["cancellations"]==1 and r["work"]<=100000
    _verify_stages(p.codec,moves)
    for x in product(range(n),repeat=2):
        assert p.decode(p.encode(x))==x
        for g,m in enumerate(moves):
            assert p.decode(tuple(t[v] for t,v in zip(p.moves[g],p.encode(x))))==tuple(t[v] for t,v in zip(m,x))


def test_triangular_invalid_unvalidated_and_diagonal_actions_refuse():
    a=(1,2,0);i=(0,1,2);rows=(tuple((j,) for j in i),)*2
    r={};assert compile_independent_product(rows,((a,i),(a,(0,0,0))),ProofStorage(None),
                                       lease=10000,receipt=r,triangular=True) is None
    assert r["status"]=="NONREVERSIBLE"
    # No pure projection of a diagonal action can complete either
    # factor while fixing the other.
    r={};assert compile_independent_product(rows,((a,a),),ProofStorage(None),lease=10000,
                                       receipt=r,triangular=True) is None
    assert r["status"]=="PROJECTED_LOCAL_ORBIT_INCOMPLETE"
    assert compile_independent_product(rows,((a,i),(a,a)),ProofStorage(None),
                                       lease=0,receipt=r,triangular=True) is None
    assert r["work"]==0 and r["status"]=="DEFERRED"


def _matrix_triangular_source():
    from test_incidence_features import _subset_action
    from multigpubfs import GraphDefinition
    (a,b),states=_subset_action(8,2);n=len(states);I=tuple(range(n))
    moves=((a,I),(b,I),(a,a),(b,b),(a,a),(I,I));w=2*n;mat=[]
    for move in moves:
        arr=[0]*(w*w)
        for f,m in enumerate(move):
            for i,j in enumerate(m):arr[(f*n+j)*w+f*n+i]=1
        mat.append((arr,2))
    return GraphDefinition.matrix(w,1,mat,([1]+[0]*(n-1))*2),moves


def test_triangular_native_chart_and_exact_incidence_reuse():
    from multigpubfs.schreier_digits import compile_schreier_product_graph,restore_schreier_product_graph
    from multigpubfs.traversal_coordinates import compile_traversal_coordinates,capacity_projection
    from test_schreier_traversal_coordinates import _caps
    source,moves=_matrix_triangular_source();n=len(moves[0][0])
    assert compile_schreier_product_graph(source,ProofStorage(None),triangular=False) is None
    p=compile_schreier_product_graph(source,ProofStorage(None))
    assert p.graph.state_elements==16 and p.hull_size==n*n
    assert p.proof()["kind"]=="triangular-product-v1"
    assert p.facts["localized_product_portfolio"]["arithmetic"]["status"]=="EXCLUDED"
    assert p.facts["localized_product_portfolio"]["incidence"]["incidence_diagnostics"][1]["reuse_from"]==0
    assert p.blocks.native_catalogues[0] is p.blocks.native_catalogues[1]
    assert p.blocks.native_indices[0] is p.blocks.native_indices[1]
    _verify_stages(p.blocks.codec,moves)
    assert restore_schreier_product_graph(source,p.proof()).proof()==p.proof()
    seen={(0,0)};layer={(0,0)};expected=[]
    while layer:
        expected.append({tuple(int(j==x) for j in range(n))+tuple(int(j==y) for j in range(n))
                         for x,y in layer})
        nxt={(a[x],b[y]) for x,y in layer for a,b in moves}-seen
        seen|=nxt;layer=nxt
    assert len(seen)==n*n
    native=p.graph.exact_layers(n*n)
    assert len(native)==len(expected)
    for X,Y in zip(expected,native):
        assert X=={tuple(p.decode(y)) for y in Y}
        for y in Y:
            physical=p.decode(y);x0=physical[:n].index(1);x1=physical[n:].index(1)
            for g,(a,b) in enumerate(moves):
                child=tuple(y[j] for j in p.graph.action["generators"][g])
                assert tuple(p.decode(child))==tuple(int(j==a[x0]) for j in range(n))+tuple(int(j==b[x1]) for j in range(n))
    pending=[];base,_=compile_traversal_coordinates(source,preset="maxmemory",env={},deferred_projection=pending)
    detail={}
    assert capacity_projection(pending[0],[{"free_bytes":1<<20}],_caps(),{},None,False,
                                baseline=base,preset="maxmemory",diagnostics=detail)
    assert detail["rank_domain"]==n*n


def test_incidence_cache_requires_actual_map_set_not_domain():
    from test_incidence_features import _subset_action
    from multigpubfs.schreier_digits import refine_incidence_blocks
    A,states=_subset_action(8,2);n=len(states);I=tuple(range(n));rng=Random(27)
    perm=[0]+rng.sample(list(range(1,n)),n-1);inv=[0]*n
    for i,j in enumerate(perm):inv[j]=i
    B=tuple(tuple(perm[m[inv[x]]] for x in range(n)) for m in A)
    moves=tuple((m,I) for m in A)+tuple((I,m) for m in B)
    rows=(tuple((j,) for j in range(n)),)*2
    base=compile_independent_product(rows,moves,ProofStorage(None),lease=10000)
    r={};p=refine_incidence_blocks(base,ProofStorage(None),lease=10000,
                               protect_fallback=True,reuse_incidence=True,receipt=r)
    assert p.widths==(8,8)
    assert "reuse_from" not in r["incidence_diagnostics"][1]
    for chart,local in zip(p.charts,zip(*moves)):
        f=chart.factors[0]
        for x in range(n):
            for g,m in enumerate(local):
                assert tuple(f.rows[x][j] for j in f.gathers[g])==f.rows[m[x]]


def test_triangular_archive_reopens_and_tamper_rejects(tmp_path):
    import json
    from hashlib import sha256
    from types import SimpleNamespace
    from multigpubfs.schreier_digits import compile_schreier_product_graph
    from multigpubfs.traversal_coordinates import _SchreierProof,restore_traversal_result
    from multigpubfs.traversal_receipt import write_analytic_state_archive,write_state_archive,iter_archived_states,completed_archive_rank_bytes
    from test_traversal_coordinates import _write_native
    source,_=_matrix_triangular_source();p=compile_schreier_product_graph(source,ProofStorage(None))
    native=p.graph;n=p.hull_size;proof=_SchreierProof(p);path=tmp_path/"pending";path.mkdir()
    layers=native.exact_layers(n);sizes=list(map(len,layers))
    rank,current,previous,limited=write_analytic_state_archive(path,native,
        SimpleNamespace(iter_layer_states=lambda d:iter(layers[d])),sizes,None,count_complete=True,sample_limit=1000)
    assert not limited
    report=_write_native(path,native,sizes,current,previous)
    report.update(world=1,save_all_states=True)
    report["state_archive"]=write_state_archive(path,report,[rank])
    restored=restore_traversal_result(source,native,path,report,proof,save_all_states=True)
    archive=json.loads(json.dumps(restored["state_archive"]));end=tmp_path/"final";path.rename(end)
    assert archive["coordinates"]["kind"]=="triangular-product-v1"
    assert sum(x["states"]["bytes"] for x in archive["storage"]["ranks"])==8*16*n
    for d,layer in enumerate(layers):
        assert set(iter_archived_states(end,archive,d))=={tuple(p.decode(s)) for s in layer}
    assert completed_archive_rank_bytes(source,end,restored)
    archive["coordinates"]["decoder_sha256"]="0"*64
    raw=json.dumps({k:v for k,v in archive.items() if k not in ("manifest","manifest_sha256")},
                   sort_keys=True,separators=(",",":")).encode()
    (end/"state-archive.json").write_bytes(raw);archive["manifest_sha256"]=sha256(raw).hexdigest()
    with pytest.raises(RuntimeError,match="STATE_ARCHIVE_COLUMN_CERTIFICATE"):
        list(iter_archived_states(end,archive,0))
