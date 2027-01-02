"""Bounded native capacity comparison for two exact packed charts.

Only the coordinator calls graph-plan; no rank is launched or GPU allocated.
The winner is an offered representation, not a measured throughput claim.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic


def native_packed_projection_query(native, capabilities, inventory, env, deadline, *,
                                   packet_address=None, external_device=None, scratch=None, orbit_bounds=None):
    """Prepare the exact ordinary launch environment, then ask graph-plan."""
    from .api import _traversal_exchange_env
    from .distributed_launch import _execution_graph_plan
    from .launch import run_graph
    from .traversal_coordinates import certified_orbit_environment
    from .process_control import NativeGraphAdmissionError, ProfileBudgetExpired, profile_budget

    world=len(inventory)
    def query(graph, arm):
        if deadline is not None and monotonic()>=deadline:
            return {"projection_admission_error":"CALLER_DEADLINE"}
        if (not inventory or any(type(row.get("device")) is not int or
                type(row.get("free_bytes")) is not int or row["free_bytes"]<=0 or
                type(row.get("additional_reserve_bytes")) is not int or
                row["additional_reserve_bytes"]<0 for row in inventory)
                or len({row["additional_reserve_bytes"] for row in inventory})!=1):
            return {"projection_admission_error":"LIVE_INVENTORY_UNVERIFIED"}
        try:
            with profile_budget(deadline),TemporaryDirectory(prefix="packed-projection-admit-",dir=scratch) as temporary:
                directory=Path(temporary);definition=directory/"graph.json"
                definition.write_text(graph.to_json(),encoding="utf-8")
                options,prepared=arm.memory.compile_launch(certified_orbit_environment(graph,env,orbit_bounds))
                prepared=_traversal_exchange_env(prepared,capabilities,world,options.pop("transport",None),
                    arm.preset,False,packet_address,packet_slots=options.pop("packet_slots",None),external=external_device is not None)
                if external_device is None:
                    placement={"devices":[row["device"] for row in inventory],"_prepare_execution_env":True}
                else:
                    placement={"device":external_device,"_prepare_external_env":True}
                prepared=run_graph(graph,None,executable=native,backend="generic",autotune=False,
                    memory_backend=arm.memory.backend,segment_strategy=arm.memory.strategy,
                    memory_preset=arm.preset,_native_env=prepared,**placement,**options)
                plan=_execution_graph_plan(native,prepared,definition,directory,inventory,options.get("shards",1),
                    options.get("_batch"),raise_refusal=True)
                if deadline is not None and monotonic()>=deadline:
                    return {"projection_admission_error":"CALLER_DEADLINE"}
                return plan
        except NativeGraphAdmissionError as error:
            return {"projection_admission_error":error.native_code}
        except ProfileBudgetExpired:
            return {"projection_admission_error":"CALLER_DEADLINE"}
        except (RuntimeError,ValueError,OSError) as error:
            # This optional comparator cannot turn a native incompatibility,
            # timeout or unavailable environment into a false capacity proof.
            return {"projection_admission_error":type(error).__name__}
    return query


def _plan_geometry(plan, graph, arm, inventory):
    if not isinstance(plan,dict) or plan.get("graph_digest")!=graph.digest():return None
    if plan.get("profile_status")!="MEMORY_ADMITTED_NOT_THROUGHPUT_TUNED":return None
    if plan.get("devices")!=[row["device"] for row in inventory] or plan.get("inventory")!=inventory:return None
    from .affine_packed import check_admission
    try:storage=check_admission(plan,arm.recipe.certificate,reduced=arm.recipe.reduced,sparse_rows=arm.recipe.sparse_rows)
    except (RuntimeError,ValueError,KeyError,TypeError):return None
    ranks=plan.get("rank_plans");cuts=plan.get("owner_cuts")
    if not isinstance(ranks,list) or len(ranks)!=len(inventory) or not isinstance(cuts,list) or len(cuts)!=len(ranks)+1:
        return None
    if cuts[0]!=0 or cuts[-1]!=1<<32 or any(type(x) is not int for x in cuts) or any(a>=b for a,b in zip(cuts,cuts[1:])):
        return None
    fields=("capacity","elements","state_bytes","device_bytes","generator_bytes","queue_capacity","batch","shards","history_layers","table_slots","world")
    result=[]
    for row,live in zip(ranks,inventory):
        if any(type(row.get(key)) is not int or row[key]<=0 for key in fields):return None
        if (row["device_bytes"]>live["free_bytes"]-live.get("additional_reserve_bytes",0)
                or row["generator_bytes"]!=storage["native_generator_bytes"]):return None
        if (row["history_layers"] not in (1,3) or row["shards"]!=1 or row["world"]!=len(inventory)
                or row.get("history_algorithm")!="HASH" or row.get("generator_backend")!="cuda"
                or row.get("parent_transport") is not False or row.get("sort_candidates") is not False
                or (row.get("table_layout")!="SHARD_HASH_REGIONS_SHARED_OVERFLOW"
                    and not (row["history_layers"]==3 and row.get("table_layout")=="THREE_BANK_SHARED_TOMBSTONE_HISTORY"))):return None
        if len(inventory)>1 and row.get("compact_transport") is not True:return None
        result.append(dict({key:row[key] for key in fields},history_algorithm=row["history_algorithm"],table_layout=row["table_layout"]))
    geometry=dict(owner_cuts=cuts,ranks=result)
    # The native common-resource envelope evaluates the exact
    # maximum history at a one-parent batch before choosing its tile.
    # It is an upper bound on any chosen tile, not another admission.
    note=plan.get("batch_admission")
    if isinstance(note,dict) and note.get("method")=="COMMON_RESOURCE_ENVELOPE_V1" and note.get("scope")=="PLAN_ONLY":
        floor=note.get("max_history_rows_by_rank");batch=note.get("batch")
        if (isinstance(floor,list) and len(floor)==len(result)
                and type(batch) is int and batch>0
                and type(note.get("largest_common_batch")) is int and note["largest_common_batch"]>=batch
                and all(type(x) is int and row["capacity"]<=x<=0x7fff_fffe and row["batch"]==batch
                        for x,row in zip(floor,result))):
            geometry["one_parent_capacity_ceiling"]=floor
    return geometry


def compare_packed_projection(query, baseline, old_arms, candidate, new_arm, inventory, reachable, deadline, old_stats):
    """Robust capacity gain of the admitted default packed plan.

    Compare per-rank capacity clipped by the exact rooted orbit. Same
    owner cut and retention policy are mandatory. No assumption of evenly
    distributed states, generation speed or queue throughput is made.
    A missing competing plan is an unverified decision, not a refusal.
    """
    start=monotonic();slowest=0.;observed={};old=[];failure=None
    def probe(graph,arm):
        nonlocal slowest,failure
        # Another optional comparison plus the mandatory ordinary native
        # re-admission must fit the slowest already observed query case.
        # No time estimate is invented before the first real query.
        if deadline is not None and deadline-monotonic()<=2*slowest:
            failure="NEXT_PLAN_QUERY_AND_MANDATORY_READMISSION_EXCEED_OBSERVED_REMAINING_BUDGET";return None
        began=monotonic();receipt=query(graph,arm);ended=monotonic();slowest=max(slowest,ended-began)
        if deadline is not None and ended>=deadline:
            failure="CALLER_DEADLINE";return None
        geometry=_plan_geometry(receipt,graph,arm,inventory)
        if geometry is None:
            failure=receipt.get("projection_admission_error","PLAN_RECEIPT_UNVERIFIED") if isinstance(receipt,dict) else "PLAN_RECEIPT_UNAVAILABLE"
        return geometry
    def finish(status,reason,**fields):
        if failure is not None:fields["admission_diagnostic"]=failure
        return dict(status=status,reason=reason,baseline_plans=old,seconds=monotonic()-start,**fields)
    for arm in old_arms:
        stats=old_stats[arm.recipe.candidate]
        # For the same physical baseline graph and the same validated inline
        # key width + immutable program charge, native default admission
        # consumes the same geometry. One successful plan suffices; a
        # refused adapter is never reused as evidence against another.
        identity=(stats["resident_elements"],stats["native_generator_bytes"],arm.recipe.sparse_rows,len(stats.get("route_labels",[])) if arm.recipe.reduced else baseline.generator_count,arm.preset,arm.memory.strategy,
                  tuple(sorted(arm.memory.launch_options.items())))
        geometry=observed.get(identity)
        if geometry is None:
            geometry=probe(baseline,arm)
            if geometry is None:return finish("UNVERIFIED","BASELINE_NATIVE_PLAN_UNVERIFIED")
            observed[identity]=geometry
        old.append(dict(candidate=arm.recipe.candidate,geometry=geometry))
        if min(row["capacity"] for row in geometry["ranks"])>=reachable:
            return finish("RETAINED_BASELINE","BASELINE_ADMITS_COMPLETE_ORBIT_ON_EACH_RANK")
    new=probe(candidate,new_arm)
    if new is None:return finish("UNVERIFIED","CANDIDATE_NATIVE_PLAN_UNVERIFIED")
    new_caps=[min(reachable,row["capacity"]) for row in new["ranks"]]
    for item in old:
        previous=item["geometry"];old_caps=[min(reachable,row["capacity"]) for row in previous["ranks"]]
        if (previous["owner_cuts"]!=new["owner_cuts"] or
                [(row["history_layers"],row["table_layout"]) for row in previous["ranks"]]!=[(row["history_layers"],row["table_layout"]) for row in new["ranks"]]):
            return finish("RETAINED_BASELINE","NATIVE_OWNER_OR_HISTORY_GEOMETRY_DIFFERS",candidate_plan=new)
        if any(a<b for a,b in zip(new_caps,old_caps)) or min(new_caps)<=min(old_caps):
            return finish("RETAINED_BASELINE","NO_STRICT_WORST_RANK_CAPACITY_GAIN",candidate_plan=new)
    return finish("CANDIDATE","MATCHED_NATIVE_DEFAULT_CAPACITY_GAIN",candidate_plan=new,
                  effective_minimum_rank_capacity=min(new_caps),speed_status="UNVERIFIED")
