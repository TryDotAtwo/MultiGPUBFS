import pytest
from multigpubfs.capacity_recovery import late_low_bit_recovery
from multigpubfs._topspin import FrontierUnavailable

def stopped():
    return dict(status="INCOMPLETE",reason="RESOURCE_10",graph_digest="g",
                layer_sizes=[1,2,3],bfs_seconds=2.,
                segment_memory_by_rank=[dict(resource_detail=dict(reason="segment_budget",completed_depth=2))])

def selection():
    return dict(selected="current",candidates=["current"],status="ADMISSION_ONLY_UNVERIFIED")

def stage(tmp_path):
    output=tmp_path/"result";output.mkdir();(output/"states.json").write_text("old")
    return output

def result_at(trial,sizes,status="INCOMPLETE"):
    trial.mkdir();(trial/"states.json").write_text("new")
    return dict(status=status,reason="TIME_LIMIT",layer_sizes=sizes,graph_digest="g",
                backend="ternary_permutation_dense_frontier",bfs_seconds=5.)

def test_finite_remainder_does_not_trigger_an_unpriced_restart(tmp_path):
    output=stage(tmp_path);report=stopped();calls=[]
    result,execution,accepted=late_low_bit_recovery(output,report,selection(),
        lambda:calls.append("offer"),lambda *_:calls.append("launch"),deadline=100.)
    assert not accepted and not calls and (output/"states.json").read_text()=="old"
    assert result["capacity_recovery"]["low_bit_restart"]["status"]=="DEFERRED"

@pytest.mark.parametrize("sizes,status,accepted",[
    ([1,2],"INCOMPLETE",False),([1,2,3],"INCOMPLETE",False),
    ([1,2,3,4],"INCOMPLETE",True),([1,2,3],"COMPLETE",True),
])
def test_private_attempt_only_publishes_longer_or_complete(tmp_path,sizes,status,accepted):
    output=stage(tmp_path);report=stopped()
    result,execution,done=late_low_bit_recovery(output,report,selection(),
        lambda:("ternary_permutation_dense",{}),
        lambda request,trial:result_at(trial,sizes,status),deadline=None)
    assert done==accepted and (output/"states.json").read_text()==("new" if accepted else "old")
    assert result["capacity_recovery"]["native_attempts_seconds"]==7.
    assert execution["selected"]==("ternary_permutation_dense" if accepted else "current")
    assert result["layer_sizes"]== (sizes if accepted else [1,2,3])

def test_mismatched_private_prefix_preserves_original(tmp_path):
    output=stage(tmp_path)
    with pytest.raises(RuntimeError,match="CAPACITY_RECOVERY_PREFIX_MISMATCH") as error:
        late_low_bit_recovery(output,stopped(),selection(),lambda:("ternary_permutation_dense",{}),
            lambda request,trial:result_at(trial,[1,3,3,4]),deadline=None)
    assert (output/"states.json").read_text()=="old"
    assert error.value.capacity_best_prefix["layer_sizes"]==[1,2,3]

def test_native_refusal_is_recorded_without_destroying_prefix(tmp_path):
    output=stage(tmp_path)
    def refuse(*_):raise FrontierUnavailable("changed live memory")
    result,execution,done=late_low_bit_recovery(output,stopped(),selection(),
        lambda:("ternary_permutation_dense",{}),refuse,deadline=None)
    assert not done and result["capacity_recovery"]["low_bit_restart"]["status"]=="NATIVE_ADMISSION_REFUSED"
    assert (output/"states.json").read_text()=="old"

def test_layer_count_limit_is_not_a_memory_witness(tmp_path):
    output=stage(tmp_path);record=stopped();record["reason"]="LAYER_CAPACITY_LIMIT"
    def nope():raise AssertionError("unjustified capacity retry")
    result,execution,done=late_low_bit_recovery(output,record,selection(),nope,nope,deadline=None)
    assert not done and result is record

@pytest.mark.parametrize("kind",["permutation","affine","rolling","rolling_affine","lifted"])
def test_ordinary_session_late_recovery_after_committed_memory_stop(monkeypatch,tmp_path,kind):
    affine=kind=="affine";rolling=kind in ("rolling","rolling_affine","lifted")
    import json
    import multigpubfs.api as api
    from multigpubfs import GraphDefinition,open_session,_topspin,distributed_launch,memory_admission,profile_selection
    from multigpubfs import capacity_recovery
    from multigpubfs.memory_admission import TraversalMemory
    if affine:
        q=5;g=GraphDefinition.matrix(3,1,[([1,0,1,0,1,1,0,0,1],q),([1,0,1,1,1,0,0,0,1],q)],[0,0,1])
        flag="graded_affine";domain=25
    elif kind=="lifted":
        g=GraphDefinition.permutation([[1,2,0,3],[3,0,2,1]],list(range(4)))
        flag="lifted_tuple_grade";domain=12
    elif kind=="rolling_affine":
        q=4;g=GraphDefinition.matrix(3,1,[([1,0,1,1,1,0,0,0,1],q),([1,0,1,1,1,1,0,0,1],q)],[0,0,1])
        flag="rolling_graded_affine";domain=16
    elif rolling:
        g=GraphDefinition.permutation([[1,0,2,3],[1,2,3,0]],list(range(4)))
        flag="rolling_graded_permutation";domain=24
    else:
        g=GraphDefinition.permutation([[1,0,2,3],[1,2,3,0],[3,0,1,2]],list(range(4)))
        flag="graded_permutation";domain=24
    exact=g.exact_layers(domain);sizes=list(map(len,exact))
    generic=TraversalMemory("segmented24","batch","DEFAULT_HASH",{})
    inventory=[dict(device=0,free_bytes=8<<30,physical_free_bytes=8<<30,
                    cold_additional_reserve_bytes=0,additional_reserve_bytes=0)]
    caps={flag+"_pull_v1":True,flag+"_push_metadata_bytes":32,flag+"_compact_push_metadata_bytes":32}
    calls=[]
    monkeypatch.setattr(api,"native_runtime",lambda *_a,**_k:("native",{}))
    monkeypatch.setattr(api,"_analytic_plan",lambda *_a,**_k:None)
    monkeypatch.setattr(api.BfsSession,"_live_inventory",lambda *_:inventory)
    monkeypatch.setattr(api.BfsSession,"_memory_policy",lambda *_a,**_k:(generic,caps))
    monkeypatch.setattr(memory_admission,"automatic_dense",lambda *_a,**_k:(None,None))
    monkeypatch.setattr(profile_selection,"registry_source",lambda *_:None)
    monkeypatch.setattr(distributed_launch,"_execution_graph_plan",lambda *a,**k:{"plan":{"shards":1}})
    monkeypatch.setattr(_topspin,"dihedral_request",lambda *_:None)
    monkeypatch.setattr(_topspin,"rotation_execution_candidates",lambda *_a,**_k:{})
    def launch(actual,output,*,memory_backend,**options):
        if options.get("_prepare_execution_env"):return {"backend":memory_backend}
        calls.append("ordinary")
        output.mkdir()
        (output/"states.json").write_text(json.dumps({"current":sorted(exact[1]),"previous_small":sorted(exact[0])}))
        return dict(status="INCOMPLETE",reason="RESOURCE_10",graph_digest=actual.digest(),
                    layer_sizes=sizes[:2],bfs_seconds=1.,
                    segment_memory_by_rank=[dict(resource_detail=dict(reason="segment_budget",completed_depth=1))])
    monkeypatch.setattr(api,"run_graph",launch)
    # Isolate the late branch from already-tested ordinary retry mechanics.
    monkeypatch.setattr(capacity_recovery,"local_recovery",lambda output,report,execution,*a,**k:(report,execution))
    from multigpubfs import execution_selection
    def choose(graph,candidates,preset,end,probe,**kw):
        return kw["fallback"],dict(selected=kw["fallback"],candidates=candidates,status="ADMISSION_ONLY_UNVERIFIED",
                                   speed_status="UNVERIFIED",attempts=[])
    monkeypatch.setattr(execution_selection,"choose_execution",choose)
    def lowbit(actual,output,native,env,devices,request):
        assert request["rank_domain"]==domain
        if rolling:
            assert request["rolling_graded"] and request["rolling_history"]==(1 if kind=="lifted" else 2)
            if kind=="lifted":
                assert request["graded_push_core"]==[4*len(request["lifted_forward_program"])]
            else:assert "graded_push_core" not in request
        else:
            assert request[flag]
            assert request["graded_push_snapshot"]==[4] and request["graded_push_auxiliary"]==[4]
            assert request["graded_push_core"]==([48] if affine else [0])
        calls.append("lowbit")
        output.mkdir()
        (output/"states.json").write_text(json.dumps({"current":sorted(exact[-1]),"previous_small":sorted(exact[-2])}))
        return dict(backend=flag+"_dense_frontier",status="COMPLETE",reason="FRONTIER_EXHAUSTED",
                    layer_sizes=sizes,graph_digest=actual.digest(),bfs_seconds=2.)
    monkeypatch.setattr(_topspin,"traverse",lowbit)
    with open_session(devices=(0,),output_root=tmp_path,tune="auto") as session:
        result=session.bfs(g,preset="maxmemory",max_seconds=None)
    assert result.bfs_completed and calls==["ordinary","lowbit"]
    assert result.report["execution_selection"]["selected"]==flag+"_dense"
    assert result.report["capacity_recovery"]["low_bit_restart"]["status"]=="PUBLISHED"
