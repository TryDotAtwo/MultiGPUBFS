"""Real native graph-plan with synthetic inventory; no physical GPU execution."""
import os,json,subprocess,time
from test_rooted_ideal_key import ideal_graph,synchrony_ideal_graph
from multigpubfs.memory_admission import automatic_packed_affine_hash,automatic_coordinate_arms
from multigpubfs.packed_projection_admission import native_packed_projection_query,_plan_geometry
from multigpubfs.affine_semantic_cache import affine_semantic_scope
from multigpubfs.rooted_sparse_packed import compile_rooted_sparse_certificate
from multigpubfs.rooted_ideal_key import idealize_rooted_certificate

exe=os.environ["MGBFS_EXECUTABLE"];env=dict(os.environ)
caps=json.loads(subprocess.check_output([exe,"key-info"],env=env))
assert caps["segmented_affine_packed_ideal_v1"] is True
g=ideal_graph();plain=compile_rooted_sparse_certificate(g);ideal=idealize_rooted_certificate(plain)
print("proof",plain["rank_digits"],plain["key_bytes"],ideal["key_bytes"],ideal["digit_divisors"],ideal["program_digest"],flush=True)
with affine_semantic_scope():
    for world in (1,2,3,5):
        inv=[dict(device=i,free_bytes=4<<30,total_bytes=4<<30,additional_reserve_bytes=2<<30,sm_count=80,
                  compute_major=8,compute_minor=0,l2_bytes=4<<20,warp_size=32,threads_per_sm=2048,
                  threads_per_block=1024,shared_bytes_per_sm=102400) for i in range(world)]
        deadline=time.monotonic()+90
        query=native_packed_projection_query(exe,caps,inv,env,deadline,packet_address=lambda:"127.0.0.1:31371")
        results={}
        for adapter in ("matrix-rooted-sparse","matrix-rooted-ideal"):
            d={};arm=automatic_packed_affine_hash(g,"maxmemory",caps,env,{},lambda:inv,adapter=adapter,
                compact_allowed=world>1,diagnostics=d,deadline=deadline)
            assert arm,d
            out=query(g,arm);geo=_plan_geometry(out,g,arm,inv)
            assert geo,out
            results[adapter]=geo
            print(world,adapter,arm.recipe.candidate,[(v["elements"],v["capacity"],v["device_bytes"],v["generator_bytes"],v["history_layers"]) for v in geo["ranks"]],flush=True)
        assert min(v["capacity"] for v in results["matrix-rooted-ideal"]["ranks"])>min(v["capacity"] for v in results["matrix-rooted-sparse"]["ranks"])
        if world==1:
            arms=automatic_coordinate_arms(g,"maxmemory",caps,env,{},lambda:inv,deadline=deadline,packed_only=True)
            assert any(a.recipe.adapter=="matrix-rooted-ideal" for a in arms if a.recipe)
            sync=synchrony_ideal_graph()
            a=automatic_packed_affine_hash(sync,"maxmemory",caps,env,{},lambda:inv,
                adapter="matrix-rooted-synchrony-ideal",deadline=deadline)
            out=query(sync,a);assert _plan_geometry(out,sync,a,inv),out
            assert a.recipe.certificate["key_bytes"]==1
            print("schema5",a.recipe.certificate["program_digest"],flush=True)
