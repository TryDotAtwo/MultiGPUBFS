from itertools import combinations
from random import Random
import pytest
from multigpubfs.incidence_features import compile_incidence
from multigpubfs.structural_storage import ProofStorage


def _subset_action(degree,k):
    states=tuple(combinations(range(degree),k));ids={p:i for i,p in enumerate(states)}
    gens=(tuple((x+1)%degree for x in range(degree)),(1,0)+tuple(range(2,degree)))
    moves=tuple(tuple(ids[tuple(sorted(g[x] for x in p))] for p in states) for g in gens)
    return moves,states


def _validate(f,moves):
    n=len(moves[0]);assert f.radix==n and f.width<n
    assert len(set(f.rows))==n and len(set(map(sum,f.rows)))==1
    for x in range(n):
        for i,m in enumerate(moves):
            assert tuple(f.rows[f.partition[x]][j] for j in f.gathers[i])==f.rows[f.partition[m[x]]]


@pytest.mark.parametrize("degree,k",[(5,2),(6,2),(8,2),(10,2),(8,3)])
def test_incidence_recovers_nonquotient_natural_positions(degree,k):
    moves,states=_subset_action(degree,k)
    moves=moves+(moves[0],tuple(range(len(states))))
    receipt={};f=compile_incidence(moves,ProofStorage(None),lease=100000,receipt=receipt)
    assert f is not None and f.width==degree
    assert receipt["work"]<=100000
    _validate(f,moves)
    assert f.gathers[0]==f.gathers[2] and f.gathers[3]==tuple(range(degree))


def test_incidence_arithmetic_excludes_only_this_format_and_lease_declines():
    rng=Random(6)
    for n in (7,14,17):
        moves=(tuple((x+1)%n for x in range(n)),tuple(rng.sample(range(n),n)))
        receipt={}
        assert compile_incidence(moves,ProofStorage(None),lease=100000,receipt=receipt) is None
        assert not receipt["arithmetic"] and not receipt["relations"]
    moves,_=_subset_action(8,2);receipt={}
    assert compile_incidence(moves,ProofStorage(None),lease=50,receipt=receipt) is None
    assert receipt["work"]<=50 and receipt["deferred"]


def test_random_transitive_nonquotient_proposals_never_change_label_semantics():
    rng=Random(130)
    for n in (10,15,20,21,28,35,56):
        moves=(tuple((x+1)%n for x in range(n)),tuple(rng.sample(range(n),n)))
        f=compile_incidence(moves,ProofStorage(None),lease=5000)
        if f is not None:_validate(f,moves)


def _tagged_source(degree,k,tag):
    from multigpubfs import GraphDefinition
    maps,states=_subset_action(degree,k)
    n=len(states);w=n*tag;gathers=[]
    for g in range(3):
        inv=[0]*(2*w)
        for f in range(2):
            for x in range(n):
                for z in range(tag):
                    a=f*w+x*tag+z
                    b=f*w+(maps[g][x]*tag+z if g<2 else x*tag+(z+1)%tag)
                    inv[b]=a
        gathers.append(inv)
    return GraphDefinition.permutation(gathers,([1]*tag+[0]*(w-tag))*2)


@pytest.mark.parametrize("k,tag,domain",[(2,32,28),(3,64,56)])
def test_incidence_native_schreier_coordinates_and_restore(k,tag,domain):
    from multigpubfs.schreier_digits import compile_schreier_product_graph,restore_schreier_product_graph
    source=_tagged_source(8,k,tag)
    old=compile_schreier_product_graph(source,ProofStorage(None),incidence=False)
    new=compile_schreier_product_graph(source,ProofStorage(None),direct=False)
    assert old.graph.state_elements==domain
    assert new.graph.state_elements==8 and new.hull_size==domain
    assert new.proof()["kind"]=="schreier-product-v5"
    assert restore_schreier_product_graph(source,new.proof()).proof()==new.proof()
    assert restore_schreier_product_graph(source,old.proof()).proof()==old.proof()
    assert new.facts["intrinsic_features"]["incidence_work"]>0
    for expected,actual in zip(source.exact_layers(domain),new.graph.exact_layers(domain),strict=True):
        assert set(map(tuple,expected))=={tuple(new.decode(x)) for x in actual}
        for x in actual:assert new.encode(new.decode(x))==list(x)


def test_incidence_archive_and_comparable_rank_baseline_retention(tmp_path):
    import json
    from hashlib import sha256
    from types import SimpleNamespace
    from multigpubfs.traversal_coordinates import (compile_traversal_coordinates,capacity_projection,
                                                  restore_traversal_result)
    from multigpubfs.traversal_receipt import (write_analytic_state_archive,write_state_archive,
                                              iter_archived_states,completed_archive_rank_bytes)
    from test_traversal_coordinates import _write_native
    from test_schreier_traversal_coordinates import _caps
    source=_tagged_source(8,2,32);pending=[]
    baseline,old=compile_traversal_coordinates(source,preset="maxmemory",env={},deferred_projection=pending)
    from multigpubfs.schreier_digits import compile_schreier_product_graph
    from multigpubfs.traversal_coordinates import _SchreierProof
    v5=compile_schreier_product_graph(source,ProofStorage(None),direct=False)
    native,proof=v5.graph,_SchreierProof(v5)
    pending=[(native,proof)]
    assert baseline.state_elements==28 and native.state_elements==8
    assert proof["kind"]=="schreier-product-v5"
    # The existing baseline already admits exactly the same ranked
    # domain; raw width alone must not misreport a capacity win.
    detail={}
    assert not capacity_projection(pending[0],[{"free_bytes":1<<20}],_caps(),{},None,False,
                                    baseline=baseline,preset="maxmemory",diagnostics=detail)
    assert detail["reason"]=="BASELINE_ALREADY_ADMITS_COMPARABLE_RANK"
    path=tmp_path/"pending";path.mkdir()
    layers=native.exact_layers(28);sizes=list(map(len,layers))
    rank,current,previous,limited=write_analytic_state_archive(path,native,
        SimpleNamespace(iter_layer_states=lambda d:iter(layers[d])),sizes,None,
        count_complete=True,sample_limit=1000)
    assert not limited
    report=_write_native(path,native,sizes,current,previous)
    report.update(world=1,save_all_states=True)
    report["state_archive"]=write_state_archive(path,report,[rank])
    restored=restore_traversal_result(source,native,path,report,proof,save_all_states=True)
    archive=json.loads(json.dumps(restored["state_archive"]))
    published=tmp_path/"published";path.rename(published)
    assert archive["state_encoding"]=="schreier_product_i64_le_v1"
    assert archive["storage"]["state_width"]==8
    assert sum(x["states"]["bytes"] for x in archive["storage"]["ranks"])==8*8*28
    for depth,expected in enumerate(source.exact_layers(28)):
        assert set(iter_archived_states(published,archive,depth))==set(map(tuple,expected))
    assert completed_archive_rank_bytes(source,published,restored)
    archive["coordinates"]["decoder_sha256"]="0"*64
    raw=json.dumps({k:v for k,v in archive.items() if k not in ("manifest","manifest_sha256")},
                   sort_keys=True,separators=(",",":")).encode()
    (published/"state-archive.json").write_bytes(raw);archive["manifest_sha256"]=sha256(raw).hexdigest()
    with pytest.raises(RuntimeError,match="STATE_ARCHIVE_COLUMN_CERTIFICATE"):
        list(iter_archived_states(published,archive,0))
