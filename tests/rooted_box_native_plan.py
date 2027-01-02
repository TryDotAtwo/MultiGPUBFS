"""Real native allocator/host proof, synthetic hardware inventory only.
No CUDA device allocation, no rental. Requires built MGBFS_EXECUTABLE.
"""
import os,json,subprocess,time,sys
from multigpubfs import GraphDefinition
from multigpubfs.memory_admission import TraversalMemory,TraversalArm,automatic_packed_affine_hash
from multigpubfs.packed_projection_admission import native_packed_projection_query
exe=os.environ['MGBFS_EXECUTABLE']
env=dict(os.environ)
caps=json.loads(subprocess.check_output([exe,'key-info'],env=env))
n=7;q=2147483647
reflection=GraphDefinition.matrix(n,1,[( [(-1 if i==axis else 1) if i==j else 0 for i in range(n) for j in range(n)],q) for axis in range(n)],[1]*n)
n=8; ops=[]
for toggle in (0,1):
 a=[int(i==j) for i in range(n) for j in range(n)]
 a[toggle*n+toggle]=-1;a[toggle*n+3]=1
 a[2*n:3*n]=[1,1]+[0]*(n-2)
 ops.append((a,65537))
coupled=GraphDefinition.matrix(n,1,ops,[0,0,0,1,0,0,0,0])
n=8
mixed=GraphDefinition.matrix(n,2,[([0]*(n*n),0),([0]*(n*n),3)],[-1]+[0]*(n*2-1))
for name,g,bound in (('reflection',reflection,128),('coupled-dense',coupled,12),('mixed',mixed,2)):
 exact=g.exact_layer_sizes(1000)
 print(name,'exact',sum(exact),exact,flush=True)
 for world in (1,2,3,5):
  inv=[{'device':i,'free_bytes':4<<30,'total_bytes':4<<30,'additional_reserve_bytes':2<<30,'sm_count':80,'compute_major':8,'compute_minor':0,'l2_bytes':4<<20,'warp_size':32,'threads_per_sm':2048,'threads_per_block':1024,'shared_bytes_per_sm':102400} for i in range(world)]
  raw=TraversalArm(TraversalMemory('segmented24','batch','RAW_CONTROL',{'shards':1,**({'transport':'compact'} if world>1 else {})}),'maxmemory')
  query=native_packed_projection_query(exe,caps,inv,env,time.monotonic()+60,packet_address=lambda:'127.0.0.1:31371')
  arms=[raw]
  if name=='reflection':
   p=automatic_packed_affine_hash(g,'maxmemory',caps,{}, {},lambda:inv,adapter='matrix',compact_allowed=world>1)
   if p:arms.append(p)
  for a in arms:
   p=query(g,a)
   assert 'rank_plans' in p,p
   receipt=p['rooted_state_space_bound']
   assert receipt['upper_bound']==bound and sum(exact)<=bound
   assert receipt['scope']=='rooted-all-reachable-upper-bound-not-cardinality'
   assert all(v['capacity']==bound for v in p['rank_plans'])
   print(name,world,a.recipe.candidate if a.recipe else 'raw','bound',p.get('rooted_state_space_bound'),
         'plans',[(v['capacity'],v['device_bytes'],v['queue_capacity']) for v in p['rank_plans']],flush=True)
