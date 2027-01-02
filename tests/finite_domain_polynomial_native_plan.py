"""Exact native allocator comparison for a nonlinear mixed-modulus action.
Synthetic inventory only; no device execution or rental.
"""
import os,json,subprocess,time
from test_finite_domain_polynomial import or_blocks
from multigpubfs.finite_domain_coordinates import compile_finite_domain_graph
from multigpubfs.finite_domain_projection import compare_finite_domain_projection
from multigpubfs.packed_projection_admission import native_packed_projection_query
from multigpubfs.affine_semantic_cache import affine_semantic_scope
exe=os.environ['MGBFS_EXECUTABLE']
env=dict(os.environ)
caps=json.loads(subprocess.check_output([exe,'key-info'],env=env))
g=or_blocks(22);chart=compile_finite_domain_graph(g);assert chart and chart.mode=='binary-polynomial'
assert chart.proof()['reachable_states']==chart.hull_size
print('chart',chart.bits,chart.hull_size,chart.graph.state_elements,flush=True)
with affine_semantic_scope():
 for world in (1,2,3,5):
  inv=[{'device':i,'free_bytes':4<<30,'total_bytes':4<<30,'additional_reserve_bytes':2<<30,'sm_count':80,'compute_major':8,'compute_minor':0,'l2_bytes':4<<20,'warp_size':32,'threads_per_sm':2048,'threads_per_block':1024,'shared_bytes_per_sm':102400} for i in range(world)]
  deadline=time.monotonic()+120
  query=native_packed_projection_query(exe,caps,inv,env,deadline,packet_address=lambda:'127.0.0.1:31371')
  result=compare_finite_domain_projection(g,chart.graph,chart,inv,caps,env,deadline,None,query)
  assert result["status"]=="CANDIDATE",result
  assert result["effective_minimum_rank_capacity"]>min(row["capacity"] for row in result["baseline"][0]["geometry"]["ranks"])
  def summarize(entries):
   return [(x['candidate'],[(v['elements'],v['state_bytes'],v['capacity'],v['device_bytes'],v['history_layers'],v['generator_bytes']) for v in x['geometry']['ranks']]) for x in entries]
  print(world,result['status'],result['reason'], 'seconds',result['seconds'],'old',summarize(result['baseline']),'new',summarize(result['candidate']),flush=True)
