import os,json,subprocess,time
from multigpubfs import GraphDefinition
from multigpubfs.memory_admission import automatic_packed_affine_hash,TraversalArm,TraversalMemory
from multigpubfs.packed_projection_admission import native_packed_projection_query,_plan_geometry
from multigpubfs.affine_semantic_cache import affine_semantic_scope
from multigpubfs.rooted_sparse_packed import compile_rooted_sparse_certificate,compact_shape
from multigpubfs.affine_packed import native_program_geometry
exe=os.environ['MGBFS_EXECUTABLE'];env=dict(os.environ)
caps=json.loads(subprocess.check_output([exe,'key-info'],env=env))
print('flags',caps['segmented_affine_packed_rooted_sparse_v2'],caps['segmented_affine_packed_dynamic_program_v1'],flush=True)
r=80;n=r+1;ops=[]
for i in range(r):
 a=[int(j==k) for j in range(n) for k in range(n)];a[i*n+i]=0;a[i*n+n-1]=1;ops.append((a,2))
g=GraphDefinition.matrix(n,1,ops,[0]*r+[1])
p=compile_rooted_sparse_certificate(g);print('compact',p['rank_digits'],p['key_bytes'],compact_shape(p)[1:],native_program_geometry(p,shared_output=True,allow_sparse_rows=True),flush=True)
with affine_semantic_scope():
 for world in (1,2,3,5):
  inv=[{'device':i,'free_bytes':4<<30,'total_bytes':4<<30,'additional_reserve_bytes':2<<30,'sm_count':80,'compute_major':8,'compute_minor':0,'l2_bytes':4<<20,'warp_size':32,'threads_per_sm':2048,'threads_per_block':1024,'shared_bytes_per_sm':102400} for i in range(world)]
  deadline=time.monotonic()+60
  query=native_packed_projection_query(exe,caps,inv,env,deadline,packet_address=lambda:'127.0.0.1:31371')
  opts={'shards':1}
  if world>1:opts['transport']='compact'
  for adapter in (('matrix-residue','matrix-rooted-sparse') if world==1 else ('matrix-rooted-sparse',)):
    diag={};arm=automatic_packed_affine_hash(g,'maxmemory',caps,env,{},lambda:inv,adapter=adapter,compact_allowed=world>1,diagnostics=diag,deadline=deadline)
    if not arm:print(world,adapter,'no arm',diag.get('reason'),flush=True);continue
    out=query(g,arm);geo=_plan_geometry(out,g,arm,inv)
    print(world,adapter,arm.recipe.candidate,'admission',out.get('projection_admission_error'), 'geometry',None if geo is None else [(x['capacity'],x['device_bytes'],x['generator_bytes'],x['elements'],x['history_layers']) for x in geo['ranks']],flush=True)
