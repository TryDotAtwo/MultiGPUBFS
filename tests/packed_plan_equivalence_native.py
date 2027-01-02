"""Matched actual native host planning on synthetic inventories only."""
import json,os,subprocess
from time import monotonic
from test_rooted_flat_module import flat_row_correlation_graph
from multigpubfs.rooted_flat_module import compile_rooted_flat_module
from multigpubfs.finite_domain_projection import compare_finite_domain_portfolio
from multigpubfs.packed_projection_admission import native_packed_projection_query
from multigpubfs.affine_semantic_cache import affine_semantic_scope
from multigpubfs import packed_plan_equivalence as alias

g=flat_row_correlation_graph(7,16)
chart=compile_rooted_flat_module(g)
assert chart and chart.lower_bound==chart.hull_size==7**16
env=dict(os.environ);exe=env["MGBFS_EXECUTABLE"]
caps=json.loads(subprocess.check_output([exe,"key-info"],env=env))
actual=alias.exact_schema_one_alias
for world in (1,2,3,5):
    inv=[dict(device=i,free_bytes=4<<30,total_bytes=4<<30,additional_reserve_bytes=2<<30,sm_count=80,
              compute_major=8,compute_minor=0,l2_bytes=4<<20,warp_size=32,
              threads_per_sm=2048,threads_per_block=1024,shared_bytes_per_sm=102400) for i in range(world)]
    results=[]
    for mode in ("prior","new"):
        alias.exact_schema_one_alias=actual if mode=="new" else lambda *a,**k:None
        deadline=monotonic()+90
        native=native_packed_projection_query(exe,caps,inv,env,deadline,packet_address=lambda:"127.0.0.1:31371")
        calls=[]
        def query(graph,arm):
            calls.append(arm.recipe.candidate if arm.recipe else "raw")
            return native(graph,arm)
        query.capacity_geometry=native.capacity_geometry
        began=monotonic()
        with affine_semantic_scope():
            result=compare_finite_domain_portfolio(g,((chart.graph,chart),),inv,caps,env,deadline,None,query)
        elapsed=monotonic()-began
        print(world,mode, len(calls),round(elapsed,6),result["status"],result["reason"],result.get("selected"),
              result.get("effective_minimum_rank_capacity"),result["equivalent_baseline"],flush=True)
        results.append((result,calls))
    prior,calls=results[0];new,new_calls=results[1]
    assert new["status"]==prior["status"]=="CANDIDATE"
    assert all(new[k]==prior[k] for k in ("selected","selected_chart_digest","effective_minimum_rank_capacity","speed_status"))
    observed={x["candidate"]:x["geometry"] for x in prior["baseline"]}
    skipped=[x for x in new["equivalent_baseline"] if x["reason"]=="EXACT_ONE_BANK_AFFINE_PROGRAM_EQUIVALENCE"]
    assert skipped and len(calls)-len(new_calls)==len(skipped)
    for x in skipped:
        assert observed[x["candidate"]]==observed[x["equivalent_admitted_device_program"]]
alias.exact_schema_one_alias=actual
