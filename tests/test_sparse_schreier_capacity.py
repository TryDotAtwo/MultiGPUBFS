"""Live compatibility (not physical GPU acceptance) of sparse exact charts."""
from time import monotonic

from multigpubfs import GraphDefinition
from multigpubfs.affine_packed import (PACKED_AFFINE_ABI, PACKED_AFFINE_OUTPUT_ABI,
    PACKED_AFFINE_ARCHIVE_ABI, PACKED_AFFINE_STRUCTURAL_ABI, PACKED_RESIDUE_ABI)
from multigpubfs.memory_admission import (TraversalOutput, TraversalRequest,
    automatic_coordinate_arms, preliminary_traversal_candidates)
from multigpubfs.traversal_coordinates import (capacity_projection,
    compile_traversal_coordinates, _SchreierProof)
from multigpubfs.schreier_digits import compile_schreier_product_graph
from multigpubfs.structural_storage import ProofStorage
from test_multi_separable_coordinates import _matrix_source


def _features():
    return dict.fromkeys((PACKED_AFFINE_ABI,PACKED_AFFINE_OUTPUT_ABI,
        PACKED_AFFINE_ARCHIVE_ABI,PACKED_AFFINE_STRUCTURAL_ABI,PACKED_RESIDUE_ABI,
        "graph_save_all_states_v1","segmented_hash_series_v1","segmented_packet_transport_v1",
        "bitmap_affine_resource_bounds_v1","bitmap_matrix_structure_flag_v2"),True) | {
        "segmented_strategies_v1":{"batch":True}}


def test_packed_screen_uses_certified_baseline_not_public_matrix_width():
    # Disable Dense capability here so two already-inline representations are
    # compared. Width alone is not evidence of a new route geometry.
    graph,_,_=_matrix_source(4,2);pending=[]
    baseline,_=compile_traversal_coordinates(graph,preset="maxmemory",env={},deferred_projection=pending)
    candidate,=pending
    assert 8*baseline.state_elements>24
    diag={};inventory=[{"free_bytes":1<<30}]*2
    assert not capacity_projection(candidate,inventory,_features(),{},None,False,
        baseline=baseline,preset="maxmemory",diagnostics=diag)
    assert diag["reason"]=="BASELINE_ALREADY_HAS_PACKED_HASH"
    assert diag["baseline_coordinates"]["hash_affine_packed_matrix"]["key_bytes"]<=24
    n,p=candidate
    wider=GraphDefinition.permutation([m+[n.state_elements] for m in n.action["generators"]],n.start+[0])
    assert not capacity_projection(candidate,inventory,_features(),{},None,False,
        baseline=wider,preset="maxmemory",diagnostics=diag)
    assert diag["reason"]=="BASELINE_ALREADY_HAS_INLINE_HASH"


def test_packed_screen_can_offer_exact_sparse_domain_beyond_scalar_rank():
    # The old optimised matrix chart is tested separately in the hardware ABI
    # reproduction. Here use the exact original matrix as a valid baseline.
    graph,_,_=_matrix_source(20,4)
    p=compile_schreier_product_graph(graph,ProofStorage(None));native=p.graph
    candidate=(native,_SchreierProof(p));assert p.hull_size>=1<<64
    caps=_features();inventory=[{"free_bytes":1<<30}]*2;diag={}
    assert capacity_projection(candidate,inventory,caps,{},None,False,
        baseline=graph,preset="maxmemory",diagnostics=diag)
    assert diag["reason"]=="SCHREIER_PACKED_HASH_CAPACITY_SCREEN"
    assert diag["key_bytes"]==15 and diag["scalar_rank_excluded"]
    assert diag["native_admission_required"] and "rank_domain" not in diag
    assert diag["baseline_coordinates"]["hash_affine_packed_matrix"]["reason"]=="AFFINE_PACKED_KEY_BYTES_LIMIT"
    assert diag["baseline_coordinates"]["hash_affine_packed_matrix-structural"]["reason"]=="SAME_CERTIFIED_MATRIX_HULL_KEY_BYTES_LIMIT"
    # The ordinary (not an explicit packed request) downstream candidate
    # catalogue has the identical native key and graph binding.
    for world,archive in [(1,False),(2,False),(3,True),(5,True)]:
        rows=[{"free_bytes":1<<30}]*world
        request=TraversalRequest.build(native,"maxmemory","auto",
            TraversalOutput.STATE_ARCHIVE if archive else TraversalOutput.LAYER_COUNTS,
            caps,{}, {},world=world,compact_allowed=world>1,inventory=rows)
        preliminary=preliminary_traversal_candidates(request,lambda:rows)
        packed=next(a for a in preliminary.coordinate_arms if a.recipe.candidate==diag["packed_candidate"])
        assert packed.recipe.certificate["key_bytes"]==15
        assert packed.recipe.certificate["source_graph_digest"]==native.digest()
        assert packed.recipe.archive==archive and packed.memory.backend=="segmented24"
        assert packed.memory.launch_options.get("transport")==("compact" if world>1 else None)
    assert not capacity_projection(candidate,inventory,{**caps,PACKED_AFFINE_ARCHIVE_ABI:False},{},None,True,
        baseline=graph,preset="maxmemory",diagnostics=diag)
    assert diag["reason"]=="SCHREIER_NO_PACKED_HASH_CANDIDATE"
    assert not capacity_projection(candidate,inventory,{**caps,"segmented_packet_transport_v1":False},{},None,False,
        baseline=graph,preset="maxmemory",diagnostics=diag)
    assert diag["reason"]=="SCHREIER_PACKED_HASH_ABI_UNAVAILABLE"
    assert not capacity_projection(candidate,inventory,caps,{"MGBFS_SEGMENT_STRATEGY":"batch"},None,False,
        baseline=graph,preset="maxmemory",diagnostics=diag)
    assert not capacity_projection(candidate,inventory,caps,{},monotonic()-1,False,
        baseline=graph,preset="maxmemory",diagnostics=diag)


def test_unverified_packed_baseline_does_not_prove_new_capacity(monkeypatch):
    from multigpubfs import memory_admission as ma
    graph,_,_=_matrix_source(4,2);p=compile_schreier_product_graph(graph,ProofStorage(None));n=p.graph
    original=ma.automatic_coordinate_arms
    def screen(g,*args,**kwargs):
        if g.digest()==graph.digest():
            kwargs["diagnostics"]["hash_affine_packed_matrix"]={"status":"ANALYSIS_UNVERIFIED","reason":"AFFINE_COMPILE_WORK_LIMIT"}
            return ()
        return original(g,*args,**kwargs)
    monkeypatch.setattr(ma,"automatic_coordinate_arms",screen)
    d={}
    assert not capacity_projection((n,_SchreierProof(p)),[{"free_bytes":1<<30}],_features(),{},None,False,
        baseline=graph,preset="maxmemory",diagnostics=d)
    assert d["reason"]=="BASELINE_PACKED_HASH_ANALYSIS_UNVERIFIED"


def test_public_controller_selects_sparse_projection_and_restores_original_layers(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from multigpubfs import api,cluster
    from test_traversal_coordinates import _write_native
    # The same actions over a larger valid prime genuinely need more bits
    # in the existing affine matrix codec. The semantic permutation chart
    # does not depend on that field representation.
    g,_,_=_matrix_source(2,2);a=g.action
    source=GraphDefinition.matrix(a["rows"],a["cols"],[(m["matrix"],257) for m in a["generators"]],g.start)
    monkeypatch.setattr(api,"_analytic_plan",lambda *_a,**_kw:None)
    caps=_features();ranks=[{"free_bytes":1<<30}]*2
    def remote(session,graph,output,preset,seconds,**opts):
        assert graph.action_kind=="matrix"
        native,output=opts["_choose_projection"](ranks,caps,{},None,topology=(True,("node","node")))
        catalog=preliminary_traversal_candidates(TraversalRequest.build(native,preset,"auto",
            TraversalOutput.LAYER_COUNTS,caps,{}, {},world=2,compact_allowed=True,inventory=ranks),lambda:ranks)
        assert any(getattr(x.recipe,"candidate",None)=="hash_affine_packed_permutation" for x in catalog.coordinate_arms)
        # CPU reference only, no physical native execution/timing claim.
        layers=native.exact_layers(144);output.mkdir()
        return dict(_write_native(output,native,list(map(len,layers)),layers[-1],layers[-2]),cluster_memory_backend="segmented24")
    monkeypatch.setattr(cluster,"current_cluster",lambda:SimpleNamespace(traverse=remote,_validate_session=lambda _:None))
    with api.open_session(gpus=2) as session:
        result=session.bfs(source,preset="maxmemory",output=tmp_path/"result")
    assert result.bfs_completed and result.report["graph_digest"]==source.digest()
    expected=source.exact_layers(144)
    assert result.layer_sizes==list(map(len,expected))
    assert set(map(tuple,result.get_layer(result.completed_depth)))==set(map(tuple,expected[-1]))
    live=next(a for a in result.report["session_policy"]["structural_selection_attempts"] if a["stage"]=="live_projection")
    assert live["reason"]=="SCHREIER_PACKED_HASH_CAPACITY_SCREEN" and live["key_bytes"]==3


def test_program_limit_recovers_sparse_chart_even_when_both_packed_keys_fit(monkeypatch):
    from multigpubfs import memory_admission as ma
    graph,_,_=_matrix_source(12,4);pending=[]
    baseline,_=compile_traversal_coordinates(graph,preset="maxmemory",env={},deferred_projection=pending)
    candidate,=pending;native,proof=candidate
    assert baseline.state_elements==141 and native.state_elements==48
    assert proof["reachable_states"] < 1<<64
    # No existing full ranked bitmap can fit even a single compulsory bit
    # per reachable state. Never re-probe ranked codecs on the baseline.
    original=ma.automatic_dense
    def dense(g,*args,**kwargs):
        assert g.digest()!=baseline.digest()
        return original(g,*args,**kwargs)
    monkeypatch.setattr(ma,"automatic_dense",dense)
    rows=[{"free_bytes":4<<30}]*3;d={}
    assert capacity_projection(candidate,rows,_features(),{},None,False,
        baseline=baseline,preset="maxmemory",diagnostics=d)
    assert d["dense_storage_excluded"] and not d["scalar_rank_excluded"]
    assert d["baseline"]["reason"]=="EXACT_ORBIT_VISITED_PLANE_EXCEEDS_AGGREGATE_VRAM"
    old=d["baseline_coordinates"]
    for name in ("matrix","matrix-structural"):
        a=old[f"hash_affine_packed_{name}"]
        assert (a["reason"],a["key_bytes"],a["native_program_bytes"])==("AFFINE_PACKED_PROGRAM_LIMIT",18,70912)
    assert d["key_bytes"]==9 and d["candidate_coordinates"]["hash_affine_packed_permutation"]["native_program_bytes"]==14576

    # On the new native capability the old 18-byte arms are not statically
    # invalid, but both need additional worker host admission. The new
    # legacy-sized 9-byte program has smaller exact resident/static charge.
    from multigpubfs.affine_packed import PACKED_DYNAMIC_PROGRAM_ABI,PACKED_MAX_PROGRAM_BYTES
    dynamic={**_features(),PACKED_DYNAMIC_PROGRAM_ABI:True,PACKED_MAX_PROGRAM_BYTES:0};d={}
    assert capacity_projection(candidate,rows,dynamic,{},None,False,baseline=baseline,preset="maxmemory",diagnostics=d)
    assert d["comparison"]=="LEGACY_PROGRAM_AVOIDS_EXTRA_HOST_ADMISSION_WITH_NO_LARGER_NATIVE_CHARGE"
    assert d["baseline_coordinates"]["hash_affine_packed_matrix"]["status"]=="CANDIDATE"
