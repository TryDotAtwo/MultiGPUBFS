import os,json,subprocess,time
from test_rooted_packed_box import ternary_blocks
from multigpubfs.finite_domain_coordinates import compile_finite_domain_portfolio
from multigpubfs.finite_domain_projection import compare_finite_domain_portfolio
from multigpubfs.packed_projection_admission import native_packed_projection_query
from multigpubfs.affine_semantic_cache import affine_semantic_scope
exe=os.environ['MGBFS_EXECUTABLE'];env=dict(os.environ)
caps=json.loads(subprocess.check_output([exe,'key-info'],env=env))
if os.environ.get("MGBFS_TEST_LEGACY_ROOTED_BOX")=="1":caps["segmented_affine_packed_rooted_box_v1"]=False
g=ternary_blocks(8,extra=24);p=compile_finite_domain_portfolio(g)
assert p and len(p.charts)==2,p
print('charts',[(q.mode,q.bits,q.graph.state_elements,q.lower_bound) for q in p.charts], p.attempts,flush=True)
with affine_semantic_scope():
 for world in (1,2,3,5):
  inv=[{'device':i,'free_bytes':4<<30,'total_bytes':4<<30,'additional_reserve_bytes':2<<30,'sm_count':80,'compute_major':8,'compute_minor':0,'l2_bytes':4<<20,'warp_size':32,'threads_per_sm':2048,'threads_per_block':1024,'shared_bytes_per_sm':102400} for i in range(world)]
  deadline=time.monotonic()+60
  query=native_packed_projection_query(exe,caps,inv,env,deadline,packet_address=lambda:'127.0.0.1:31371')
  result=compare_finite_domain_portfolio(g,tuple((q.graph,q) for q in p.charts),inv,caps,env,deadline,None,query)
  def summarize(entries):
   return [(x.get("chart_mode"),x['candidate'],[(v['elements'],v['state_bytes'],v['capacity'],v['device_bytes'],v['history_layers'],v['generator_bytes']) for v in x['geometry']['ranks']]) for x in entries]
  print(world,result['status'],result['reason'],result.get('selected_chart_mode'),result['seconds'],'old',summarize(result['baseline']),'new',summarize(result['candidate']),flush=True)
  print('diagnostics',[(a['mode'],a['status'],a.get('rooted_box',{}).get('reason'),a.get('broader_catalog')) for a in result['portfolio']],flush=True)
