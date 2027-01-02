"""Use real native admission, not state width alone, to select a box chart."""
from time import monotonic


def compare_finite_domain_projection(baseline,native,chart,inventory,capabilities,env,deadline,topology,query):
    from .memory_admission import (automatic_coordinate_arms,automatic_dense,
        bounded_hash_available,TraversalMemory,TraversalArm)
    from .packed_projection_admission import _plan_geometry
    world=len(inventory);start=monotonic();prior=[];new=[];slowest=0
    common=dict(compact_allowed=world>1,save_all_states=False)
    upper=chart.hull_size
    def done(status,reason,**extra):
        return dict(status=status,reason=reason,baseline=prior,candidate=new,
                    bounded_box_states=upper if upper<1<<64 else None,reachable_lower_bound=chart.lower_bound,
                    seconds=monotonic()-start,**extra)
    if not bounded_hash_available(capabilities,env) or (world>1 and capabilities.get("segmented_packet_transport_v1") is not True):
        return done("RETAINED_BASELINE","FINITE_DOMAIN_HASH_ABI_UNAVAILABLE")
    options={"shards":1}
    if world>1:options["transport"]="compact"
    raw=TraversalArm(TraversalMemory("segmented24","batch","FINITE_DOMAIN_RAW_CONTROL",options),"maxmemory")
    def arms(graph):
        diag={}
        candidates=automatic_coordinate_arms(graph,"maxmemory",capabilities,env,{},lambda:inventory,
            diagnostics=diag,deadline=deadline,topology=topology,packed_only=True,**common)
        return [raw,*[a for root in candidates for a in (root,*root.alternatives)]],diag
    def examine(graph,arm,output):
        nonlocal slowest
        if deadline is not None and deadline-monotonic()<=2*slowest:return None
        began=monotonic();report=query(graph,arm);slowest=max(slowest,monotonic()-began)
        if deadline is not None and monotonic()>=deadline:return None
        if arm.recipe is not None:
            geometry=_plan_geometry(report,graph,arm,inventory)
            if geometry is None:return None
        else:
            if (not isinstance(report,dict) or report.get("graph_digest")!=graph.digest()
                    or report.get("profile_status")!="MEMORY_ADMITTED_NOT_THROUGHPUT_TUNED"
                    or report.get("devices")!=[r["device"] for r in inventory] or report.get("inventory")!=inventory
                    or report.get("affine_packed") is not None):return None
            ranks=report.get("rank_plans");cuts=report.get("owner_cuts")
            if (not isinstance(ranks,list) or len(ranks)!=world or not isinstance(cuts,list) or len(cuts)!=world+1
                    or cuts[0]!=0 or cuts[-1]!=1<<32 or any(type(x) is not int for x in cuts)
                    or any(a>=b for a,b in zip(cuts,cuts[1:]))):return None
            if any(type(v.get("capacity")) is not int or v["capacity"]<=0
                   or type(v.get("device_bytes")) is not int or not 0<v["device_bytes"]<=r["free_bytes"]-r.get("additional_reserve_bytes",0)
                   or v.get("elements")!=graph.state_elements or v.get("state_bytes")!=8
                   or v.get("world")!=world or v.get("shards")!=1 or v.get("history_layers") not in (1,3)
                   or v.get("history_algorithm")!="HASH" or v.get("parent_transport") is not False
                   or (v.get("table_layout")!="SHARD_HASH_REGIONS_SHARED_OVERFLOW" and not (
                       v.get("history_layers")==3 and v.get("table_layout")=="THREE_BANK_SHARED_TOMBSTONE_HISTORY"))
                   or v.get("sort_candidates") is not False or world>1 and v.get("compact_transport") is not True
                   for v,r in zip(ranks,inventory)):return None
            geometry=dict(owner_cuts=cuts,ranks=ranks)
        entry=dict(candidate=arm.recipe.candidate if arm.recipe else "raw",geometry=geometry)
        output.append(entry)
        return entry
    # A verified raw plan admitting the entire upper bound already
    # settles this capacity-only decision. Do not buy affine proofs.
    raw_evidence=examine(baseline,raw,prior)
    if raw_evidence is None:return done("UNVERIFIED","FINITE_DOMAIN_BASELINE_RAW_UNVERIFIED")
    if all(v["capacity"]>=upper for v in raw_evidence["geometry"]["ranks"]):
        return done("RETAINED_BASELINE","FINITE_DOMAIN_BASELINE_ADMITS_ENTIRE_PROVED_BOX")
    # Do not exclude an existing admissible Dense representation merely by
    # making a raw-vs-packed contrast. A complete matching comparison with
    # it is a separate decision.
    if chart.lower_bound<1<<64:
        base_dense,base_rank=automatic_dense(baseline,capabilities,env,{},lambda:inventory,
            rank_nodes=topology[1] if topology else None,**common)
        if base_dense is not None and base_rank is not None:
            return done("RETAINED_BASELINE","FINITE_DOMAIN_BASELINE_DENSE_AVAILABLE")
        status={}
        dense=automatic_coordinate_arms(baseline,"maxmemory",capabilities,env,{},lambda:inventory,
            diagnostics=status,deadline=deadline,topology=topology,dense_only=True,stop_after_first=True,**common)
        if dense or any(v.get("status")=="ANALYSIS_UNVERIFIED" for v in status.values()):
            return done("RETAINED_BASELINE","FINITE_DOMAIN_BASELINE_DENSE_OR_UNVERIFIED")
    # A proved translation subgroup with >=2^64 distinct actual vertices
    # excludes the current scalar-u64 ranked catalog, not abstract quotient
    # counting or other potential representations.
    baseline_arms,baseline_diag=arms(baseline)
    if any(v.get("status")=="ANALYSIS_UNVERIFIED" for v in baseline_diag.values()):
        return done("UNVERIFIED","FINITE_DOMAIN_BASELINE_PACKED_UNVERIFIED")
    for arm in baseline_arms[1:]:
        evidence=examine(baseline,arm,prior)
        if evidence is None:return done("UNVERIFIED","FINITE_DOMAIN_BASELINE_NATIVE_UNVERIFIED")
        if all(v["capacity"]>=upper for v in evidence["geometry"]["ranks"]):
            return done("RETAINED_BASELINE","FINITE_DOMAIN_BASELINE_ADMITS_ENTIRE_PROVED_BOX")
    candidate_arms,candidate_diag=arms(native)
    # A smaller layout is an offer. Require one actual candidate to beat
    # every admitted comparable baseline on worst-rank capacity, no claims
    # about uniform ownership, graph orbit equality to the box or speed.
    for arm in (*candidate_arms[1:],raw):
        evidence=examine(native,arm,new)
        if evidence is None:continue
        geo=evidence["geometry"];caps=[min(upper,v["capacity"]) for v in geo["ranks"]]
        success=True
        for old in prior:
            b=old["geometry"];old_caps=[min(upper,v["capacity"]) for v in b["ranks"]]
            if (geo["owner_cuts"]!=b["owner_cuts"] or [(v["history_layers"],v["table_layout"]) for v in geo["ranks"]]!=[(v["history_layers"],v["table_layout"]) for v in b["ranks"]]
                    or any(x<y for x,y in zip(caps,old_caps)) or min(caps)<=min(old_caps)):
                success=False;break
        if success:return done("CANDIDATE","FINITE_DOMAIN_MATCHED_NATIVE_CAPACITY_GAIN",selected=evidence["candidate"],
                               effective_minimum_rank_capacity=min(caps),speed_status="UNVERIFIED")
    return done("RETAINED_BASELINE","FINITE_DOMAIN_NO_VERIFIED_CAPACITY_GAIN")
