"""Use real native admission, not state width alone, to select a box chart."""
from time import monotonic


def _unavailable_dense_twin_bound(arm,observed,capabilities):
    """A capacity-only ceiling, never a fabricated native admission.

    Only the exact sparse changed-row twin of the same rooted program is
    used. Its actual one-parent plan maximizes history before the batch
    selector. Increasing immutable program bytes cannot increase that
    one-parent maximum; every possible dense batch is bounded by it.
    """
    from dataclasses import replace
    from .affine_packed import native_program_geometry,PACKED_SHARED_OUTPUT_ABI
    recipe=arm.recipe
    if recipe is None or recipe.sparse_rows or recipe.certificate.get("schema") not in (2,3,4,5):return None
    for other,evidence in observed:
        if (other.recipe is None or not other.recipe.sparse_rows
                or replace(other.recipe,sparse_rows=False)!=recipe
                or other.preset!=arm.preset or other.memory.backend!=arm.memory.backend
                or other.memory.strategy!=arm.memory.strategy or other.memory.launch_options!=arm.memory.launch_options
                or replace(other.memory.workers,affine_sparse_rows=None)!=arm.memory.workers):continue
        geo=evidence["geometry"];ceil=geo.get("one_parent_capacity_ceiling")
        if ceil is None or any(x["history_layers"]!=1 for x in geo["ranks"]):continue
        shared=capabilities.get(PACKED_SHARED_OUTPUT_ABI) is True
        dense=native_program_geometry(recipe.certificate,shared_output=shared,reduced=recipe.reduced,allow_sparse_rows=False)
        sparse=native_program_geometry(other.recipe.certificate,shared_output=shared,reduced=recipe.reduced,allow_sparse_rows=True)
        d,s=dense["native_generator_bytes"],sparse["native_generator_bytes"]
        if d<=s or any(row["generator_bytes"]!=s for row in geo["ranks"]):continue
        return dict(method="EXACT_ROOTED_TWIN_ONE_PARENT_UPPER_V1",witness=other.recipe.candidate,
                    capacity_upper_by_rank=list(ceil),dense_generator_bytes=d,sparse_generator_bytes=s,
                    admission="UNVERIFIED",comparison_scope="CAPACITY_ONLY")
    return None


def compare_finite_domain_projection(baseline,native,chart,inventory,capabilities,env,deadline,topology,query):
    return compare_finite_domain_portfolio(baseline,((native,chart),),inventory,capabilities,env,deadline,topology,query)


def compare_finite_domain_portfolio(baseline,charts,inventory,capabilities,env,deadline,topology,query):
    from .memory_admission import (automatic_coordinate_arms,automatic_dense,automatic_packed_affine_hash,
        bounded_hash_available,TraversalMemory,TraversalArm,permutation_state_bytes)
    from .packed_projection_admission import _plan_geometry
    world=len(inventory);start=monotonic();prior=[];new=[];slowest=0
    common=dict(compact_allowed=world>1,save_all_states=False)
    if not charts:raise ValueError("FINITE_DOMAIN_EMPTY_PORTFOLIO")
    # All charts exactly encode the same reachable graph. The tightest
    # certified upper bound and largest certified lower bound may originate
    # in different representations; their boxes need not be identical.
    upper=min(getattr(chart,"reachable_upper_bound",chart.hull_size) for _,chart in charts)
    binding=charts[0][1].source_digest
    if any(chart.source_digest!=binding or graph.digest()!=chart.graph.digest()
           for graph,chart in charts):raise ValueError("FINITE_DOMAIN_PORTFOLIO_BINDING")
    lower=max(chart.lower_bound for _,chart in charts)
    if not 0<lower<=upper:raise ValueError("FINITE_DOMAIN_PORTFOLIO_BOUNDS")
    attempts=[];unavailable=[];equivalent=[]
    def done(status,reason,**extra):
        return dict(status=status,reason=reason,baseline=prior,candidate=new,portfolio=attempts,
                    bounded_box_states=upper if upper<1<<64 else None,reachable_lower_bound=lower,
                    unavailable_baseline=unavailable,equivalent_baseline=equivalent,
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
    last_error=None
    def examine(graph,arm,output):
        nonlocal slowest,last_error
        last_error=None
        if deadline is not None and deadline-monotonic()<=2*slowest:return None
        began=monotonic();report=query(graph,arm);slowest=max(slowest,monotonic()-began)
        if deadline is not None and monotonic()>=deadline:return None
        if arm.recipe is not None:
            geometry=_plan_geometry(report,graph,arm,inventory)
            if geometry is None:
                last_error=report.get("projection_admission_error") if isinstance(report,dict) else None
                return None
        else:
            if (not isinstance(report,dict) or report.get("graph_digest")!=graph.digest()
                    or report.get("profile_status")!="MEMORY_ADMITTED_NOT_THROUGHPUT_TUNED"
                    or report.get("devices")!=[r["device"] for r in inventory] or report.get("inventory")!=inventory
                    or report.get("affine_packed") is not None):return None
            ranks=report.get("rank_plans");cuts=report.get("owner_cuts")
            if (not isinstance(ranks,list) or len(ranks)!=world or not isinstance(cuts,list) or len(cuts)!=world+1
                    or cuts[0]!=0 or cuts[-1]!=1<<32 or any(type(x) is not int for x in cuts)
                    or any(a>=b for a,b in zip(cuts,cuts[1:]))):return None
            raw_state_bytes=permutation_state_bytes(graph) if graph.action_kind=="permutation" else 8
            if any(type(v.get("capacity")) is not int or v["capacity"]<=0
                   or type(v.get("device_bytes")) is not int or not 0<v["device_bytes"]<=r["free_bytes"]-r.get("additional_reserve_bytes",0)
                   or v.get("elements")!=graph.state_elements or v.get("state_bytes")!=raw_state_bytes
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
    if lower<1<<64:
        base_dense,base_rank=automatic_dense(baseline,capabilities,env,{},lambda:inventory,
            rank_nodes=topology[1] if topology else None,**common)
        if base_dense is not None and base_rank is not None:
            return done("RETAINED_BASELINE","FINITE_DOMAIN_BASELINE_DENSE_AVAILABLE")
        status={}
        dense=automatic_coordinate_arms(baseline,"maxmemory",capabilities,env,{},lambda:inventory,
            diagnostics=status,deadline=deadline,topology=topology,dense_only=True,stop_after_first=True,**common)
        if dense or any(v.get("status")=="ANALYSIS_UNVERIFIED" for v in status.values()):
            return done("RETAINED_BASELINE","FINITE_DOMAIN_BASELINE_DENSE_OR_UNVERIFIED")
    # A proved lower bound with >=2^64 distinct actual vertices
    # excludes the current scalar-u64 ranked catalog, not abstract quotient
    # counting or other potential representations.
    baseline_arms,baseline_diag=arms(baseline)
    if any(v.get("status")=="ANALYSIS_UNVERIFIED" for v in baseline_diag.values()):
        return done("UNVERIFIED","FINITE_DOMAIN_BASELINE_PACKED_UNVERIFIED")
    from .rooted_sparse_packed import residue_support_wire
    from .affine_packed import native_program_geometry,PACKED_SHARED_OUTPUT_ABI
    shared=capabilities.get(PACKED_SHARED_OUTPUT_ABI) is True
    from .packed_plan_equivalence import same_planner_options,exact_schema_one_alias
    aliases=[];cached_wires={};schema_one=[]
    def alias(arm):
        if arm.recipe.adapter!="matrix-rooted-sparse" or not aliases:return None
        proof=arm.recipe.certificate;wire=bytes.fromhex(proof["rooted_program"])
        geometry=native_program_geometry(proof,shared_output=shared,
            reduced=arm.recipe.reduced,allow_sparse_rows=arm.recipe.sparse_rows)
        for other,evidence,op,ow in aliases:
            if (same_planner_options(arm,other)
                    and all(proof[k]==op[k] for k in ("prime","key_bytes","rank_digits","original_elements",
                        "original_generators","source_graph_digest")) and wire==ow
                    and all(v["generator_bytes"]==geometry["native_generator_bytes"]
                            for v in evidence["geometry"]["ranks"])):
                return other.recipe.candidate
        return None
    # A residue receipt may establish one-bank geometry for its exact
    # compact support alias, but not vice versa: residue can independently
    # justify rolling history. Acquire that richer evidence first when
    # both representations are offered. No duplicate native query is
    # needed once full program, planner inputs and history agree.
    candidates=baseline_arms[1:]
    has_compact=any(a.recipe.adapter=="matrix-rooted-sparse" for a in candidates)
    if has_compact:
        candidates=sorted(candidates,key=lambda a:a.recipe.adapter!="matrix-residue")
    observed=[];pending_unverified=[]
    for arm in candidates:
        match=alias(arm)
        if deadline is not None and monotonic()>=deadline:
            return done("UNVERIFIED","FINITE_DOMAIN_BASELINE_NATIVE_UNVERIFIED",admission_diagnostic="CALLER_DEADLINE")
        if match is not None:
            equivalent.append(dict(candidate=arm.recipe.candidate,
                reason="EXACT_ONE_BANK_DEVICE_PROGRAM_EQUIVALENCE",
                equivalent_admitted_device_program=match,admission="NOT_ACQUIRED"))
            continue
        proof=arm.recipe.certificate
        duplicate=None
        if proof.get("schema")==1:
            comparable=[x for x in schema_one if same_planner_options(arm,x[0]) and
                        all(proof.get(k)==x[1].get(k) for k in
                            ("prime","rank_digits","digit_bits","key_bytes","original_elements"))]
            # One optional comparison lease for the entire list, priced
            # by the fastest completed comparable current query.
            stop=monotonic()+min((x[3] for x in comparable),default=0)
            if deadline is not None:stop=min(stop,deadline)
            for other,other_proof,other_evidence,query_seconds in comparable:
                if monotonic()>=stop:break
                duplicate=exact_schema_one_alias(arm,proof,other,other_proof,other_evidence,
                                                 capabilities,stop,query_seconds)
                if duplicate is not None:break
        if duplicate is not None:
            equivalent.append(duplicate);continue
        began=monotonic()
        evidence=examine(baseline,arm,prior)
        query_seconds=monotonic()-began
        if evidence is None:
            missing=dict(candidate=arm.recipe.candidate,reason=last_error)
            unavailable.append(missing)
            if last_error=="AFFINE_PACKED_PROGRAM_HOST_MEMORY_UNVERIFIED":
                pending_unverified.append((arm,missing));continue
            return done("UNVERIFIED","FINITE_DOMAIN_BASELINE_NATIVE_UNVERIFIED",
                        admission_diagnostic=last_error)
        observed.append((arm,evidence))
        if proof.get("schema")==1 and all(v["history_layers"]==1 for v in evidence["geometry"]["ranks"]):
            schema_one.append((arm,proof,evidence,query_seconds))
        if all(v["capacity"]>=upper for v in evidence["geometry"]["ranks"]):
            return done("RETAINED_BASELINE","FINITE_DOMAIN_BASELINE_ADMITS_ENTIRE_PROVED_BOX")
        if (has_compact and arm.recipe.adapter=="matrix-residue"
                and all(v["history_layers"]==1 for v in evidence["geometry"]["ranks"])):
            key=arm.recipe.certificate_json
            if key not in cached_wires:
                proof=arm.recipe.certificate;cached_wires[key]=(proof,residue_support_wire(proof,deadline))
            proof,wire=cached_wires[key]
            if wire is not None:aliases.append((arm,evidence,proof,wire))
    for arm,missing in pending_unverified:
        bound=_unavailable_dense_twin_bound(arm,observed,capabilities)
        if bound is None and callable(getattr(query,"capacity_geometry",None)):
            # No model compilation or actual admission is substituted.
            # This is a replay of the default batch selector conditional
            # on checked immutable geometry, not an all-tiles ceiling.
            if deadline is None or deadline-monotonic()>2*slowest:
                began=monotonic();bound=query.capacity_geometry(baseline,arm,lower)
                slowest=max(slowest,monotonic()-began)
        if bound is None:
            return done("UNVERIFIED","FINITE_DOMAIN_BASELINE_NATIVE_UNVERIFIED",
                        admission_diagnostic=missing["reason"])
        missing.update(bound)
    # A smaller layout is an offer. Require one actual candidate to beat
    # every admitted comparable baseline on worst-rank capacity, no claims
    # about uniform ownership, graph orbit equality to the box or speed.
    from .affine_packed import PACKED_ROOTED_BOX_ABI,PACKED_ROOTED_SPARSE_ABI,PACKED_ROOTED_SYNCHRONY_ABI,PACKED_IDEAL_ABI
    winner=None;winner_score=None
    for native,chart in charts:
        if deadline is not None and monotonic()>=deadline:
            attempts.append(dict(mode=chart.mode,graph_digest=native.digest(),status="DEFERRED_DEADLINE"))
            continue
        checked=[];diagnostics={}
        def offer(arm):
            nonlocal winner,winner_score
            evidence=examine(native,arm,new)
            if evidence is None:return False
            evidence["chart_mode"]=chart.mode;evidence["chart_digest"]=native.digest()
            checked.append(evidence["candidate"])
            geo=evidence["geometry"];caps=[min(upper,v["capacity"]) for v in geo["ranks"]]
            for old in prior:
                b=old["geometry"];old_caps=[min(upper,v["capacity"]) for v in b["ranks"]]
                if (geo["owner_cuts"]!=b["owner_cuts"] or
                    [(v["history_layers"],v["table_layout"]) for v in geo["ranks"]]!=
                    [(v["history_layers"],v["table_layout"]) for v in b["ranks"]] or
                    any(x<y for x,y in zip(caps,old_caps)) or min(caps)<=min(old_caps)):
                    return False
            # Unknown ownership is not claimed to match. Require strict
            # domination on every rank even at the unavailable plan's
            # most optimistic legal one-parent memory floor.
            for missing in unavailable:
                bound=missing.get("capacity_upper_by_rank")
                if bound is None or len(bound)!=len(caps) or any(x<=min(upper,y) for x,y in zip(caps,bound)):return False
                if (missing.get("comparison_scope")=="CONDITIONAL_DEFAULT_CAPACITY_ONLY"
                        and geo["owner_cuts"]!=missing.get("conditional_owner_cuts")):return False
            # Maximize sorted rank capacities lexicographically: robust
            # worst-rank capacity, then the next possible bottleneck.
            # For identical capacities prefer lower actual allocation.
            score=(tuple(sorted(caps)),-max(v["device_bytes"] for v in geo["ranks"]),
                   -sum(v["device_bytes"] for v in geo["ranks"]))
            if winner_score is None or score>winner_score:
                winner_score=score;winner=(native,chart,evidence,min(caps))
            return True
        direct_gain=False
        for flag,adapter in ((PACKED_IDEAL_ABI,"matrix-rooted-ideal"),(PACKED_IDEAL_ABI,"matrix-rooted-synchrony-ideal"),(PACKED_ROOTED_SPARSE_ABI,"matrix-rooted-sparse"),(PACKED_ROOTED_SYNCHRONY_ABI,"matrix-rooted-synchrony"),(PACKED_ROOTED_BOX_ABI,"matrix-residue")):
            if capabilities.get(flag) is not True:continue
            direct=automatic_packed_affine_hash(native,"maxmemory",capabilities,env,{},lambda:inventory,
                adapter=adapter,deadline=deadline,diagnostics=diagnostics,
                compact_allowed=world>1,save_all_states=False)
            if direct is not None:
                for arm in (direct,*direct.alternatives):
                    direct_gain=offer(arm) or direct_gain
            if direct_gain:break
        if direct_gain:
            # This is a live capacity offer, not an exclusion of
            # smaller affine hulls. The chosen worker graph still enters
            # the ordinary native portfolio; avoid reacquiring those
            # expensive proofs here merely to rediscover admission.
            attempts.append(dict(mode=chart.mode,graph_digest=native.digest(),status="CANDIDATE",
                checked=checked,rooted_box=diagnostics,broader_catalog="DEFERRED_TO_NATIVE_SELECTION"))
            continue
        candidate_arms,candidate_diag=arms(native)
        gain=False
        for arm in (*candidate_arms[1:],raw):
            name=arm.recipe.candidate if arm.recipe else "raw"
            if name in checked:continue
            gain=offer(arm) or gain
        attempts.append(dict(mode=chart.mode,graph_digest=native.digest(),
            status="CANDIDATE" if gain else "NO_VERIFIED_GAIN",checked=checked,
            rooted_box=diagnostics,catalog=candidate_diag))
    if winner is not None:
        native,chart,evidence,capacity=winner
        reason=("FINITE_DOMAIN_CONDITIONAL_DEFAULT_CAPACITY_GAIN" if any(
            x.get("comparison_scope")=="CONDITIONAL_DEFAULT_CAPACITY_ONLY" for x in unavailable) else
            "FINITE_DOMAIN_CAPACITY_GAIN_WITH_PROVED_UNAVAILABLE_UPPER" if unavailable else
            "FINITE_DOMAIN_MATCHED_NATIVE_CAPACITY_GAIN")
        return done("CANDIDATE",reason,selected=evidence["candidate"],
                    selected_chart_digest=native.digest(),selected_chart_mode=chart.mode,
                    effective_minimum_rank_capacity=capacity,speed_status="UNVERIFIED")
    if unavailable:
        return done("UNVERIFIED","FINITE_DOMAIN_UNAVAILABLE_CEILING_NOT_DOMINATED",
                    admission_diagnostic="AFFINE_PACKED_PROGRAM_HOST_MEMORY_UNVERIFIED")
    return done("RETAINED_BASELINE","FINITE_DOMAIN_NO_VERIFIED_CAPACITY_GAIN")
