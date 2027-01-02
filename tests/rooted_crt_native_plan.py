"""Compare actual CUDA-linked host plans, with synthetic GPU inventories."""
import os,json,subprocess,time
from test_rooted_crt_coordinates import disjoint_primary_graph
from multigpubfs.rooted_crt_coordinates import compile_rooted_crt_graph
from multigpubfs.finite_domain_projection import compare_finite_domain_portfolio
from multigpubfs.packed_projection_admission import native_packed_projection_query
from multigpubfs.affine_semantic_cache import affine_semantic_scope
from multigpubfs.traversal_coordinates import compile_traversal_coordinates

exe=os.environ["MGBFS_EXECUTABLE"];env=dict(os.environ)
caps=json.loads(subprocess.check_output([exe,"key-info"],env=env))
g=disjoint_primary_graph(30,(20,20,20));p=compile_rooted_crt_graph(g)
assert p and p.graph.state_elements==21 and p.chart.key_bytes==13
print("chart",p.mode,p.bits,p.graph.state_elements,p.hull_size,flush=True)
offers=[]
baseline,receipt=compile_traversal_coordinates(g,preset="maxmemory",env={},deferred_projection=offers)
assert any(proof.get("kind")=="matrix-rooted-crt-v1" for _,proof in offers)
print("ordinary catalog",baseline.state_elements,receipt and receipt.get("kind"),[(x.state_elements,y.get("kind")) for x,y in offers],flush=True)
with affine_semantic_scope():
    for world in (1,2,3,5):
        inv=[dict(device=i,free_bytes=4<<30,total_bytes=4<<30,additional_reserve_bytes=2<<30,sm_count=80,
                  compute_major=8,compute_minor=0,l2_bytes=4<<20,warp_size=32,threads_per_sm=2048,
                  threads_per_block=1024,shared_bytes_per_sm=102400) for i in range(world)]
        deadline=time.monotonic()+90
        query=native_packed_projection_query(exe,caps,inv,env,deadline,packet_address=lambda:"127.0.0.1:31371")
        result=compare_finite_domain_portfolio(baseline,tuple((x,y.plan) for x,y in offers),inv,caps,env,deadline,None,query)
        def summarize(entries):
            return [(x["candidate"],[(v["elements"],v["capacity"],v["device_bytes"],v["generator_bytes"]) for v in x["geometry"]["ranks"]]) for x in entries]
        print(world,result["status"],result["reason"],result.get("selected_chart_mode"),result.get("selected"),result["seconds"],"old",summarize(result["baseline"]),"new",summarize(result["candidate"]),flush=True)
        print("aliases",result["equivalent_baseline"],"portfolio",[(x["mode"],x["status"]) for x in result["portfolio"]],flush=True)
        assert result["status"]=="CANDIDATE" and result["selected_chart_mode"]=="primary-crt"
        assert len(result["equivalent_baseline"])==4 and not result["unavailable_baseline"]
