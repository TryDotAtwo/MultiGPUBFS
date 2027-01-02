"""Actual packed proofs, controlled native admission receipts (not GPU timing)."""
from copy import deepcopy
import pytest
from time import monotonic
from multigpubfs.affine_packed import native_program_geometry
from multigpubfs.traversal_coordinates import compile_traversal_coordinates,capacity_projection
from test_multi_separable_coordinates import _matrix_source
from test_sparse_schreier_capacity import _features


def _receipt(graph,arm,inventory,capacities,history=1,cuts=None):
    certificate=arm.recipe.certificate;geometry=native_program_geometry(certificate);world=len(inventory)
    resident=dict(codec="affine-packed-v1",source_elements=certificate["original_elements"],
        key_bytes=certificate["key_bytes"],program_digest=certificate["program_digest"])
    ranks=[dict(capacity=n,elements=certificate["key_bytes"],state_bytes=1,
            device_bytes=geometry["native_generator_bytes"]+n*64,generator_bytes=geometry["native_generator_bytes"],
            queue_capacity=1024,batch=128,shards=1,history_layers=history,table_slots=2*n,world=world,
            history_algorithm="HASH",generator_backend="cuda",parent_transport=False,sort_candidates=False,
            table_layout="SHARD_HASH_REGIONS_SHARED_OVERFLOW",compact_transport=world>1,resident_state=resident)
        for n in capacities]
    return dict(graph_digest=graph.digest(),profile_status="MEMORY_ADMITTED_NOT_THROUGHPUT_TUNED",
        devices=[r["device"] for r in inventory],inventory=deepcopy(inventory),rank_plans=ranks,
        owner_cuts=cuts if cuts is not None else [i*(1<<32)//world for i in range(world+1)],affine_packed=certificate)


@pytest.fixture(scope="module")
def charts():
    g,_,_=_matrix_source(3,2);pending=[]
    b,_=compile_traversal_coordinates(g,preset="maxmemory",env={},deferred_projection=pending)
    return g,b,pending[0]


@pytest.mark.parametrize("case,reason,accepted,calls",[
    ("gain","SCHREIER_PACKED_HASH_CAPACITY_SCREEN",True,2),
    ("full","BASELINE_ADMITS_COMPLETE_ORBIT_ON_EACH_RANK",False,1),
    ("weaker","NO_STRICT_WORST_RANK_CAPACITY_GAIN",False,2),
    ("history","NATIVE_OWNER_OR_HISTORY_GEOMETRY_DIFFERS",False,2),
    ("cuts","NATIVE_OWNER_OR_HISTORY_GEOMETRY_DIFFERS",False,2),
    ("binding","CANDIDATE_NATIVE_PLAN_UNVERIFIED",False,2),
    ("inventory","CANDIDATE_NATIVE_PLAN_UNVERIFIED",False,2),
    ("missing","CANDIDATE_NATIVE_PLAN_UNVERIFIED",False,2),
])
def test_native_matched_comparison_selects_only_strict_worst_rank_gain(charts,case,reason,accepted,calls):
    _,baseline,candidate=charts;native,proof=candidate;inventory=[dict(device=i,free_bytes=1<<30,additional_reserve_bytes=0) for i in range(2)]
    observed=[]
    def query(graph,arm):
        observed.append((graph.digest(),arm.recipe.candidate))
        new=graph.digest()==native.digest()
        if new and case=="missing":return None
        capacities=([600,600] if new else [400,400])
        if case=="weaker" and new:capacities=[300,900]
        if case=="full" and not new:capacities=[proof["reachable_states"]]*2
        r=_receipt(graph,arm,inventory,capacities,history=3 if case=="history" and new else 1,
                   cuts=[0,1<<30,1<<32] if case=="cuts" and new else None)
        if case=="binding" and new:r["graph_digest"]="x"
        if case=="inventory" and new:r["inventory"][0]["free_bytes"]-=1
        return r
    d={}
    assert capacity_projection(candidate,inventory,_features(),{},None,False,baseline=baseline,
        preset="maxmemory",diagnostics=d,native_plan_query=query)==accepted
    assert d["reason"]==reason
    assert len(observed)==calls # Canonical & structural baseline same verified geometry.
    if accepted:
        p=d["native_capacity_comparison"]
        assert p["effective_minimum_rank_capacity"]==600 and p["speed_status"]=="UNVERIFIED"
        assert len(p["baseline_plans"])==2


def test_archive_does_not_use_unbound_default_native_capacity_comparison(charts):
    _,baseline,candidate=charts
    def query(*args):pytest.fail("archive buffer contract was not established by this default-count comparison")
    d={}
    assert not capacity_projection(candidate,[dict(device=0,free_bytes=1<<30)],_features(),{},None,True,
        baseline=baseline,preset="maxmemory",diagnostics=d,native_plan_query=query)
    assert d["reason"]=="BASELINE_ALREADY_HAS_PACKED_HASH"


def test_public_controller_publishes_exact_layers_after_native_packed_comparison(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from multigpubfs import api,cluster
    from test_traversal_coordinates import _write_native
    source,_,_=_matrix_source(3,2)
    monkeypatch.setattr(api,"_analytic_plan",lambda *_a,**_kw:None)
    caps=_features();ranks=[dict(device=i,free_bytes=1<<30,additional_reserve_bytes=0) for i in range(2)]
    from multigpubfs.affine_semantic_cache import active_scope
    from multigpubfs.memory_admission import TraversalRequest,TraversalOutput,preliminary_traversal_candidates
    compared={}
    def query(graph,arm):
        compared[(graph.digest(),arm.recipe.candidate)]=arm.recipe.evidence()
        return _receipt(graph,arm,ranks,[600,600] if graph.action_kind=="permutation" else [400,400])
    def remote(session,graph,output,preset,seconds,**opts):
        scope=active_scope()
        assert scope is not None and not scope.values
        n,path=opts["_choose_projection"](ranks,caps,{},None,topology=(True,("node","node")),native_plan_query=query)
        assert n.action_kind=="permutation"
        assert scope.values and all(key[0]==scope.selected for key in scope.values)
        request=TraversalRequest.build(n,preset,"auto",TraversalOutput.LAYER_COUNTS,caps,{}, {},
                   world=2,compact_allowed=True,same_host=True,rank_nodes=("node","node"),inventory=ranks)
        final=preliminary_traversal_candidates(request,lambda:pytest.fail("unchanged request inventory"))
        assert scope.consumed and not scope.values
        assert any(arm.recipe and compared.get((n.digest(),arm.recipe.candidate))==arm.recipe.evidence()
                   for arm in final.coordinate_arms)
        # Independently compare all states in every layer in the source
        # through the ordinary public result decoder. This is CPU only.
        layers=n.exact_layers(1728);path.mkdir()
        return dict(_write_native(path,n,list(map(len,layers)),layers[-1],layers[-2]),cluster_memory_backend="segmented24")
    monkeypatch.setattr(cluster,"current_cluster",lambda:SimpleNamespace(traverse=remote,_validate_session=lambda _:None))
    with api.open_session(gpus=2) as session:
        result=session.bfs(source,preset="maxmemory",output=tmp_path/"result")
    assert active_scope() is None
    expected=source.exact_layers(1728)
    assert result.bfs_completed and result.layer_sizes==list(map(len,expected))
    assert set(map(tuple,result.get_layer(result.completed_depth)))==set(map(tuple,expected[-1]))
    live=next(a for a in result.report["session_policy"]["structural_selection_attempts"] if a["stage"]=="live_projection")
    assert live["comparison"]=="MATCHED_NATIVE_DEFAULT_CAPACITY_GAIN"


def test_native_comparison_preserves_a_readmission_budget(charts,monkeypatch):
    from multigpubfs import packed_projection_admission as admission
    _,baseline,candidate=charts;native,_=candidate;rows=[dict(device=0,free_bytes=1<<30,additional_reserve_bytes=0)]
    now=[0.];observed=[]
    monkeypatch.setattr(admission,"monotonic",lambda:now[0])
    def query(graph,arm):
        observed.append(graph.digest());now[0]+=3.
        return _receipt(graph,arm,rows,[400])
    # The enclosing structural compiler uses its own ordinary real clock;
    # invoke the standalone policy with the same already-certified arms.
    from multigpubfs.memory_admission import automatic_coordinate_arms
    stats={};old=automatic_coordinate_arms(baseline,"maxmemory",_features(),{}, {},lambda:rows,packed_only=True,diagnostics=stats)
    new=automatic_coordinate_arms(native,"maxmemory",_features(),{}, {},lambda:rows,packed_only=True)[0]
    d=admission.compare_packed_projection(query,baseline,old,native,new,rows,1728,8.,stats)
    assert observed==[baseline.digest()] and d["status"]=="UNVERIFIED"
    assert d["admission_diagnostic"]=="NEXT_PLAN_QUERY_AND_MANDATORY_READMISSION_EXCEED_OBSERVED_REMAINING_BUDGET"
