"""Conditional host replay vs actual native plans: no physical GPU devices."""
import json,os,subprocess,time
from test_rooted_flat_module import flat_row_correlation_graph
from multigpubfs.rooted_flat_module import compile_rooted_flat_module
from multigpubfs.packed_projection_admission import native_packed_projection_query,_plan_geometry
from multigpubfs.memory_admission import automatic_packed_affine_hash

exe=os.environ["MGBFS_EXECUTABLE"];env=dict(os.environ)
caps=json.loads(subprocess.check_output([exe,"key-info"],env=env))
assert caps["rooted_default_hash_geometry_v1"] is True
count=32;g=flat_row_correlation_graph(12,count);chart=compile_rooted_flat_module(g)
assert chart.lower_bound==12**count
for world,heterogeneous in ((1,False),(2,False),(3,False),(5,False),(3,True)):
    inv=[dict(device=i,free_bytes=(4<<30)-(i*(256<<20) if heterogeneous else 0),total_bytes=4<<30,additional_reserve_bytes=2<<30,
              sm_count=80-(i*8 if heterogeneous else 0),compute_major=8,compute_minor=0,l2_bytes=4<<20,warp_size=32,
              threads_per_sm=2048,threads_per_block=1024,shared_bytes_per_sm=102400) for i in range(world)]
    deadline=time.monotonic()+90
    query=native_packed_projection_query(exe,caps,inv,env,deadline,packet_address=lambda:"127.0.0.1:31371")
    for graph,adapter in ((g,"matrix-rooted-ideal"),(chart.graph,"matrix-rooted-sparse")):
        arm=automatic_packed_affine_hash(graph,"maxmemory",caps,env,{},lambda:inv,
            adapter=adapter,deadline=deadline,compact_allowed=world>1)
        assert arm
        for a in (arm,*arm.alternatives):
            bound=query.capacity_geometry(graph,a,chart.lower_bound)
            assert bound is not None,(world,a.recipe.candidate)
            assert query.capacity_geometry(graph,a,1) is None
            report=query(graph,a);geo=_plan_geometry(report,graph,a,inv)
            if geo is not None:
                assert bound["conditional_owner_cuts"]==geo["owner_cuts"]
                assert bound["capacity_upper_by_rank"]==[v["capacity"] for v in geo["ranks"]]
                assert bound["conditional_batch_by_rank"]==[v["batch"] for v in geo["ranks"]]
                assert bound["one_parent_capacity_ceiling"]==geo["one_parent_capacity_ceiling"]
            else:
                assert report.get("projection_admission_error")=="AFFINE_PACKED_PROGRAM_HOST_MEMORY_UNVERIFIED"
            print(world,"heterogeneous" if heterogeneous else "homogeneous",graph.state_elements,a.recipe.candidate,bound["capacity_upper_by_rank"],
                "matched" if geo is not None else "not admitted",flush=True)
