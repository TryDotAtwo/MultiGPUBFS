"""Actual native allocator contrast; synthetic inventory, no device execution.
Requires MGBFS_EXECUTABLE and the matching native shared library.
"""
import os,json,subprocess,time
from multigpubfs import GraphDefinition
from multigpubfs.finite_domain_coordinates import compile_finite_domain_graph
from multigpubfs.finite_domain_projection import compare_finite_domain_projection
from multigpubfs.packed_projection_admission import native_packed_projection_query
exe=os.environ['MGBFS_EXECUTABLE']
env=dict(os.environ)
caps=json.loads(subprocess.check_output([exe,'key-info'],env=env))
from multigpubfs.affine_semantic_cache import affine_semantic_scope
with affine_semantic_scope():
 for n in (7,64):
  q=2147483647;g=GraphDefinition.matrix(n,1,[([(-1 if i==axis else 1) if i==j else 0 for i in range(n) for j in range(n)],q) for axis in range(n)],[1]*n)
  chart=compile_finite_domain_graph(g);assert chart
  print('chart',n,chart.bits,chart.hull_size,chart.graph.state_elements,flush=True)
  for world in ((1,) if n==7 else (1,2,3,5)):
   inv=[{'device':i,'free_bytes':4<<30,'total_bytes':4<<30,'additional_reserve_bytes':2<<30,'sm_count':80,'compute_major':8,'compute_minor':0,'l2_bytes':4<<20,'warp_size':32,'threads_per_sm':2048,'threads_per_block':1024,'shared_bytes_per_sm':102400} for i in range(world)]
   deadline=time.monotonic()+90
   query=native_packed_projection_query(exe,caps,inv,env,deadline,packet_address=lambda:'127.0.0.1:31371')
   result=compare_finite_domain_projection(g,chart.graph,chart,inv,caps,env,deadline,None,query)
   if n==7:
    assert result["status"]=="RETAINED_BASELINE" and result["reason"]=="FINITE_DOMAIN_BASELINE_ADMITS_ENTIRE_PROVED_BOX"
   else:
    assert chart.lower_bound==chart.hull_size==1<<64
    assert result["status"]=="CANDIDATE",result
   def summarize(entries):
    return [(x['candidate'],[(v['elements'],v['state_bytes'],v['capacity'],v['device_bytes'],v['history_layers'],v['generator_bytes']) for v in x['geometry']['ranks']]) for x in entries]
   print('world',world,result['status'],result['reason'],'old',summarize(result['baseline']),'new',summarize(result['candidate']),flush=True)
