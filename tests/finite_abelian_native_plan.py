"""Actual native host planner on synthetic inventories, not a GPU run."""
import json,os,subprocess,time
from test_finite_domain_coordinates import noncyclic_scalar_product
from multigpubfs.finite_domain_coordinates import compile_finite_domain_portfolio
from multigpubfs.finite_domain_projection import compare_finite_domain_portfolio
from multigpubfs.memory_admission import automatic_packed_affine_hash
from multigpubfs.packed_projection_admission import native_packed_projection_query,_plan_geometry

g=noncyclic_scalar_product(32);t=time.monotonic();portfolio=compile_finite_domain_portfolio(g)
p=next(c for c in portfolio.charts if c.mode=="abelian-index")
assert p.prime==12 and p.bits==160 and p.lower_bound==p.hull_size==24**32
assert p.lowering_admission and p.lowering_admission["literal_translation_lower"]==p.hull_size
print("chart",p.bits,p.hull_size,p.lowering_admission,"seconds",time.monotonic()-t,flush=True)
env=dict(os.environ);exe=env["MGBFS_EXECUTABLE"];caps=json.loads(subprocess.check_output([exe,"key-info"],env=env))
for world in (1,2,3,5):
    inv=[dict(device=i,free_bytes=4<<30,total_bytes=4<<30,additional_reserve_bytes=2<<30,sm_count=80,
              compute_major=8,compute_minor=0,l2_bytes=4<<20,warp_size=32,
              threads_per_sm=2048,threads_per_block=1024,shared_bytes_per_sm=102400) for i in range(world)]
    deadline=time.monotonic()+90
    query=native_packed_projection_query(exe,caps,inv,env,deadline,packet_address=lambda:"127.0.0.1:31371")
    evidence=[]
    for name,graph,adapter in (("physical",g,"matrix-rooted-sparse"),("abelian",p.graph,"matrix-rooted-ideal")):
        arm=automatic_packed_affine_hash(graph,"maxmemory",caps,env,{},lambda:inv,adapter=adapter,
             deadline=deadline,compact_allowed=world>1)
        assert arm is not None
        geo=_plan_geometry(query(graph,arm),graph,arm,inv);assert geo is not None
        key=arm.recipe.certificate["key_bytes"];capacities=[r["capacity"] for r in geo["ranks"]]
        evidence.append((key,capacities));print(world,name,key,capacities,flush=True)
    assert evidence[1][0]<evidence[0][0]
    assert all(a>b for a,b in zip(evidence[1][1],evidence[0][1]))
    if world==1:
        result=compare_finite_domain_portfolio(g,tuple((c.graph,c) for c in portfolio.charts),
                  inv,caps,env,deadline,None,query)
        print("selector",result["status"],result["reason"],result.get("selected_chart_mode"),
              result.get("effective_minimum_rank_capacity"),result.get("speed_status"),flush=True)
        assert result["status"]=="CANDIDATE" and result["selected_chart_mode"]=="abelian-index"
        assert result["speed_status"]=="UNVERIFIED"
