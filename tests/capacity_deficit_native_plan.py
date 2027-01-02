"""Readmission of odd and even shard counts on synthetic native inventories."""
import json, os, subprocess, time
from multigpubfs.memory_admission import TraversalArm, TraversalMemory
from multigpubfs.packed_projection_admission import native_packed_projection_query
from test_rooted_flat_module import flat_row_correlation_graph

if __name__ == "__main__":
    exe=os.environ["MGBFS_EXECUTABLE"]
    env=dict(os.environ)
    caps=json.loads(subprocess.check_output([exe,"key-info"],env=env))
    graph=flat_row_correlation_graph(12,4)
    for world in (1,2,3,5):
        inventory=[dict(device=i,free_bytes=4<<30,total_bytes=4<<30,
            additional_reserve_bytes=2<<30,sm_count=80,compute_major=8,
            compute_minor=0,l2_bytes=4<<20,warp_size=32,threads_per_sm=2048,
            threads_per_block=1024,shared_bytes_per_sm=102400) for i in range(world)]
        query=native_packed_projection_query(exe,caps,inventory,env,
            time.monotonic()+90,packet_address=lambda:"127.0.0.1:31371")
        for shards in (8,3,2):
            opts=dict(shards=shards,_batch=1,queue_capacity=8)
            if world>1:opts["transport"]="exact"
            arm=TraversalArm(TraversalMemory("segmented24","batch","test",opts),"maxmemory")
            result=query(graph,arm)
            assert result.get("projection_admission_error") is None
            assert len(result["rank_plans"])==world
            assert all(x["shards"]==shards and x["batch"]==1 and x["queue_capacity"]==8
                       for x in result["rank_plans"])
            print(world,shards,[x["capacity"] for x in result["rank_plans"]],flush=True)
