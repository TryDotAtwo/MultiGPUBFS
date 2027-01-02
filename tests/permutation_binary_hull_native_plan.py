"""Actual native host-planner controls with synthetic inventories, no GPU."""
import json,os,subprocess,time
from test_permutation_binary_hull import truth_table_graph
from multigpubfs.permutation_binary_hull import compile_permutation_binary_hull
from multigpubfs.finite_domain_projection import compare_finite_domain_projection
from multigpubfs.packed_projection_admission import native_packed_projection_query
from multigpubfs.memory_admission import TraversalMemory,TraversalArm,automatic_packed_affine_hash

exe=os.environ["MGBFS_EXECUTABLE"];env=dict(os.environ)
caps=json.loads(subprocess.check_output([exe,"key-info"],env=env))
source=truth_table_graph(5,blocks=6);chart=compile_permutation_binary_hull(source)
assert chart.lower_bound==1<<30
from multigpubfs.traversal_coordinates import compile_traversal_coordinates
offers=[];bounds={}
g,_=compile_traversal_coordinates(source,preset="maxmemory",deadline=time.monotonic()+15,
                                   deferred_projection=offers,orbit_bounds=bounds)
assert any(p["kind"]=="permutation-rooted-binary-span-v1" and native.digest()==chart.graph.digest()
           for native,p in offers)
print("ACTUAL BASELINE",g.state_elements,"ORIGINAL",source.state_elements,"NATIVE",chart.graph.state_elements,
      "BOUND",bounds["certified_reachable_states"],flush=True)
for world in (1,2,3,5):
    inv=[dict(device=i,free_bytes=4<<30,total_bytes=4<<30,additional_reserve_bytes=2<<30,
              sm_count=80,compute_major=8,compute_minor=0,l2_bytes=4<<20,warp_size=32,
              threads_per_sm=2048,threads_per_block=1024,shared_bytes_per_sm=102400) for i in range(world)]
    deadline=time.monotonic()+25
    query=native_packed_projection_query(exe,caps,inv,env,deadline,packet_address=lambda:"127.0.0.1:31371")
    options={"shards":1}
    if world>1:options["transport"]="compact"
    raw=TraversalArm(TraversalMemory("segmented24","batch","BINARY_HULL_RAW_CONTROL",options),"maxmemory")
    base=query(g,raw)
    print("RAW",world,base.get("projection_admission_error"),[(r["state_bytes"],r["capacity"]) for r in base.get("rank_plans",[])],flush=True)
    arm=automatic_packed_affine_hash(chart.graph,"maxmemory",caps,env,{},lambda:inv,adapter="matrix-rooted-sparse",
        deadline=deadline,compact_allowed=world>1)
    assert arm is not None
    new=query(chart.graph,arm)
    print("NEW",world,new.get("projection_admission_error"),arm.recipe.certificate["key_bytes"],
          [r["capacity"] for r in new.get("rank_plans",[])],flush=True)
    result=compare_finite_domain_projection(g,chart.graph,chart,inv,caps,env,deadline,None,query)
    print("SELECT",world,result["status"],result["reason"],flush=True)
