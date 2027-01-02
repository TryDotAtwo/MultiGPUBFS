"""Missing host admission must remain distinct from a proved capacity upper."""
from copy import deepcopy
from dataclasses import replace
from multigpubfs.finite_domain_projection import _unavailable_dense_twin_bound
from multigpubfs.memory_admission import automatic_packed_affine_hash
from multigpubfs.affine_packed import (PACKED_ROOTED_SPARSE_ABI,PACKED_IDEAL_ABI,PACKED_RESIDUE_ABI,
    PACKED_SHARED_OUTPUT_ABI,PACKED_SPARSE_ROWS_ABI,PACKED_WIDE_PAYLOAD_ABI,PACKED_MAX_KEY_BYTES,
    native_program_geometry)
from test_affine_packed import _features
from test_rooted_flat_module import flat_row_correlation_graph


def test_exact_twin_ceiling_does_not_assume_equal_selected_batch():
    graph=flat_row_correlation_graph(12,16)
    caps=dict(_features(),**{x:True for x in (PACKED_ROOTED_SPARSE_ABI,PACKED_IDEAL_ABI,PACKED_RESIDUE_ABI,
              PACKED_SHARED_OUTPUT_ABI,PACKED_SPARSE_ROWS_ABI,PACKED_WIDE_PAYLOAD_ABI)})
    caps[PACKED_MAX_KEY_BYTES]=1024
    inv=[dict(device=0,free_bytes=4<<30,total_bytes=4<<30,additional_reserve_bytes=2<<30)]
    arm=automatic_packed_affine_hash(graph,"maxmemory",caps,{}, {},lambda:inv,adapter="matrix-rooted-ideal")
    assert arm and arm.recipe.sparse_rows
    dense=next(a for a in arm.alternatives if a.recipe.reduced==arm.recipe.reduced and not a.recipe.sparse_rows)
    geometry=native_program_geometry(arm.recipe.certificate,shared_output=True,
                                    reduced=arm.recipe.reduced,allow_sparse_rows=True)
    evidence={"candidate":arm.recipe.candidate,"geometry":{"one_parent_capacity_ceiling":[550],
        "ranks":[{"capacity":370,"history_layers":1,"generator_bytes":geometry["native_generator_bytes"]}]}}
    bound=_unavailable_dense_twin_bound(dense,[(arm,evidence)],caps)
    assert bound["admission"]=="UNVERIFIED" and bound["capacity_upper_by_rank"]==[550]
    assert bound["dense_generator_bytes"]>bound["sparse_generator_bytes"]
    # The chosen sparse batch's 370 is deliberately not used as an
    # upper bound: a different batch might hold more than 370.
    for change in ("no_floor","rolling","generator","worker","recipe"):
        other=arm;bad=deepcopy(evidence)
        if change=="no_floor":bad["geometry"].pop("one_parent_capacity_ceiling")
        if change=="rolling":bad["geometry"]["ranks"][0]["history_layers"]=3
        if change=="generator":bad["geometry"]["ranks"][0]["generator_bytes"]+=1
        if change=="worker":other=replace(arm,memory=replace(arm.memory,workers=replace(arm.memory.workers,hash_full_history="1")))
        if change=="recipe":other=replace(arm,recipe=replace(arm.recipe,reduced=not arm.recipe.reduced))
        assert _unavailable_dense_twin_bound(dense,[(other,bad)],caps) is None


def test_comparator_requires_strict_domination_of_unavailable_floor(monkeypatch):
    from multigpubfs.finite_domain_projection import compare_finite_domain_portfolio
    from multigpubfs.rooted_flat_module import compile_rooted_flat_module
    from multigpubfs import memory_admission as policy
    from multigpubfs import packed_projection_admission as admission
    graph=flat_row_correlation_graph(12,32);chart=compile_rooted_flat_module(graph)
    assert chart.lower_bound>1<<64
    caps=dict(_features(),**{x:True for x in (PACKED_ROOTED_SPARSE_ABI,PACKED_IDEAL_ABI,PACKED_RESIDUE_ABI,
              PACKED_SHARED_OUTPUT_ABI,PACKED_SPARSE_ROWS_ABI,PACKED_WIDE_PAYLOAD_ABI)})
    caps[PACKED_MAX_KEY_BYTES]=1024
    inv=[dict(device=0,free_bytes=4<<30,total_bytes=4<<30,additional_reserve_bytes=2<<30)]
    base=automatic_packed_affine_hash(graph,"maxmemory",caps,{}, {},lambda:inv,adapter="matrix-rooted-ideal")
    assert base and base.recipe.sparse_rows
    dense=next(a for a in base.alternatives if a.recipe.reduced==base.recipe.reduced and not a.recipe.sparse_rows)
    base=replace(base,alternatives=(dense,))
    candidate=automatic_packed_affine_hash(chart.graph,"maxmemory",caps,{}, {},lambda:inv,adapter="matrix-rooted-sparse")
    candidate=replace(candidate,alternatives=())
    monkeypatch.setattr(policy,"automatic_coordinate_arms",lambda g,*a,**k:[base] if g.digest()==graph.digest() else [candidate])
    monkeypatch.setattr(policy,"automatic_packed_affine_hash",lambda g,*a,**k:candidate if k["adapter"]=="matrix-rooted-sparse" else None)
    monkeypatch.setattr(admission,"_plan_geometry",lambda plan,*a:plan.get("geometry"))
    key_bytes=native_program_geometry(base.recipe.certificate,shared_output=True,
                                     reduced=base.recipe.reduced,allow_sparse_rows=True)["native_generator_bytes"]
    raw=dict(capacity=100,device_bytes=1000,elements=graph.state_elements,state_bytes=8,
             world=1,shards=1,history_layers=1,history_algorithm="HASH",parent_transport=False,
             table_layout="SHARD_HASH_REGIONS_SHARED_OVERFLOW",sort_candidates=False)
    def compare(cap,include_floor=True,conditional=None):
        def query(g,a):
            if a.recipe is None:
                return dict(graph_digest=g.digest(),profile_status="MEMORY_ADMITTED_NOT_THROUGHPUT_TUNED",
                            devices=[0],inventory=inv,rank_plans=[dict(raw,elements=g.state_elements)],
                            owner_cuts=[0,1<<32])
            if g.digest()==graph.digest():
                if not a.recipe.sparse_rows:return {"projection_admission_error":"AFFINE_PACKED_PROGRAM_HOST_MEMORY_UNVERIFIED"}
                geometry=dict(owner_cuts=[0,1<<32],ranks=[dict(raw,capacity=370,generator_bytes=key_bytes)])
                if include_floor:geometry["one_parent_capacity_ceiling"]=[550]
            else:
                geometry=dict(owner_cuts=[0,1<<32],ranks=[dict(raw,capacity=cap,generator_bytes=100)])
            return dict(geometry=geometry)
        if conditional is not None:
            query.capacity_geometry=lambda g,a,lower:dict(method="ROOTED_DEFAULT_HASH_GEOMETRY_V1",
                admission="UNVERIFIED",comparison_scope="CONDITIONAL_DEFAULT_CAPACITY_ONLY",
                capacity_upper_by_rank=[450],conditional_owner_cuts=conditional)
        return compare_finite_domain_portfolio(graph,[(chart.graph,chart)],inv,caps,{},None,None,query)
    good=compare(551)
    assert good["status"]=="CANDIDATE" and good["reason"]=="FINITE_DOMAIN_CAPACITY_GAIN_WITH_PROVED_UNAVAILABLE_UPPER"
    assert good["unavailable_baseline"][0]["admission"]=="UNVERIFIED"
    assert compare(550)["status"]=="UNVERIFIED"
    assert compare(1000,False)["status"]=="UNVERIFIED"
    assert compare(451,False,[0,1<<32])["reason"]=="FINITE_DOMAIN_CONDITIONAL_DEFAULT_CAPACITY_GAIN"
    assert compare(450,False,[0,1<<32])["status"]=="UNVERIFIED"
    assert compare(1000,False,[0,(1<<32)-1])["status"]=="UNVERIFIED"


def test_conditional_geometry_requires_inactive_bound_and_no_admission():
    from multigpubfs.packed_projection_admission import _conditional_capacity_geometry
    inventory=[dict(device=0,free_bytes=5000,total_bytes=6000,additional_reserve_bytes=1000)]
    threshold=0x7fff_fffe+1
    request=dict(schema=1,source_graph_digest="a"*64,program_digest="b"*64,
        adapter="matrix-rooted-ideal",key_bytes=5,generator_bytes=100,route_generators=3,
        reachable_lower_bound=threshold)
    report=dict(schema=1,status="CONDITIONAL_GEOMETRY_ONLY",admission="NOT_ADMITTED",
        method="ROOTED_DEFAULT_HASH_GEOMETRY_V1",request=request,devices=[0],
        inventory=inventory,reserve=1000,conditional_capacity_by_rank=[40],
        conditional_owner_cuts=[0,1<<32],conditional_batch_by_rank=[5],
        upper_inactive_threshold=threshold,batch_geometry=dict(
            method="COMMON_RESOURCE_ENVELOPE_V1",scope="PLAN_ONLY",
            domain_fits_each_minimum_queue_plan=False,domain_fits_total_minimum_queue_storage=False,
            batch=5,max_history_rows_by_rank=[55]))
    bound=_conditional_capacity_geometry(report,request,inventory)
    assert bound["admission"]=="UNVERIFIED"
    assert bound["capacity_upper_by_rank"]==[40] and bound["one_parent_capacity_ceiling"]==[55]
    for field,value in (("admission","ADMITTED"),("reserve",1001),("upper_inactive_threshold",threshold-1),
                        ("conditional_batch_by_rank",[6]),("conditional_capacity_by_rank",[56]),
                        ("conditional_owner_cuts",[1,1<<32])):
        bad=dict(report,**{field:value})
        assert _conditional_capacity_geometry(bad,request,inventory) is None
    low=dict(request,reachable_lower_bound=threshold-1)
    assert _conditional_capacity_geometry(dict(report,request=low),low,inventory) is None
