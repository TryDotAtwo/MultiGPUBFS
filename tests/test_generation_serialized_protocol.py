from multigpubfs.memory_admission import TraversalMemory,adaptive_hash_generation,traversal_policy_environment
from multigpubfs.transport_evidence import _generation_transfers,_confirm_generation_work

def test_serialized_generation_uses_only_common_capability():
    base=TraversalMemory("segmented24","atomic","control",{})
    caps={"segmented_generation_transfer_v1":True,"segmented_hash_generation_receipt_v1":True}
    old=adaptive_hash_generation(base,caps,{},compact_allowed=True,save_all_states=False)
    key="MGBFS_SEGMENT_GENERATION_SERIALIZED"
    assert key not in old["hash_generation_adaptive"].compile_launch({})[1]
    caps["segmented_generation_serialized_v1"]=True
    new=adaptive_hash_generation(base,caps,{},compact_allowed=True,save_all_states=False)
    env=new["hash_generation_adaptive"].compile_launch({})[1]
    assert env[key]=="1" and traversal_policy_environment(env)[key]=="1"
    assert key not in new["hash_generation_control"].compile_launch({})[1]
    caps["segmented_generation_serialized_budget_v1"]=True
    budgeted=adaptive_hash_generation(base,caps,{},compact_allowed=True,save_all_states=False)
    assert budgeted["hash_generation_adaptive"].compile_launch({})[1][key]=="2"


def _report(model):
    transfer=[0,{"source":0,"helper":1,"rows":1}]
    ranks=[]
    for rank in range(2):
        row=dict(generation_parent_format="state-soa",generation_parent_row_bytes=8,
                 generation_transfer_depth_limit=65,generation_staging_rows=2,
                 generation_staging_bytes=16,generation_delegated_parents_sent=int(rank==0),
                 generation_delegated_parents_received=int(rank==1),
                 generation_first_delegated_depth=0 if rank==1 else None,
                 generation_parent_payload_bytes_sent=8 if rank==0 else 0,
                 generation_parent_payload_bytes_received=8 if rank==1 else 0,
                 generation_committed_transfers=[transfer])
        if model is not None:row["generation_cost_model"]=model
        ranks.append(row)
    return dict(world=2,segment_memory_by_rank=ranks)


def test_model_receipt_binds_pilot_and_production():
    model="route-locality-serialized-v3"
    report=_report(model)
    transfers=_generation_transfers(report,[2,3],False,dense=False)
    assert transfers["cost_model"]==model
    comparison=dict(expansion_checkpoints=[0,1],measured_transfers=transfers["rows"],generation_cost_model=model)
    assert _confirm_generation_work(comparison,report,[2,3],False,0,1,dense=False)==transfers["rows"]
    assert _confirm_generation_work(comparison,_report(None),[2,3],False,0,1,dense=False) is None
    report["segment_memory_by_rank"][1]["generation_cost_model"]="route-locality-v2"
    assert _generation_transfers(report,[2,3],False,dense=False) is None

def test_v4_receipt_does_not_reuse_v3_timing():
    model="route-locality-serialized-budget-v4"
    report=_report(model)
    transfer=_generation_transfers(report,[2,3],False,dense=False)
    comparison=dict(expansion_checkpoints=[0,1],measured_transfers=transfer["rows"],generation_cost_model=model)
    assert _confirm_generation_work(comparison,report,[2,3],False,0,1,dense=False)
    assert _confirm_generation_work(comparison,_report("route-locality-serialized-v3"),[2,3],False,0,1,dense=False) is None
