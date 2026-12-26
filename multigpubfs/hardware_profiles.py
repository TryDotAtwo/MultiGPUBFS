"""Startup-only hardware-derived exact-admission candidate geometry."""
def shard_candidates(inventory,plan):
 if not inventory or any(int(i.get('sm_count',0))<1 for i in inventory):return [1,4,16]
 sm=min(int(i['sm_count']) for i in inventory);l2=max(1,min(int(i.get('l2_bytes',1)) for i in inventory))
 working=int(plan['capacity'])*(int(plan['elements'])*int(plan['state_bytes'])+16)
 target=max(1,min(sm,(working+l2-1)//l2));target=1<<(target-1).bit_length()
 target=min(4096,target);values=[1,max(1,target//2),target,min(4096,target*2)]
 return list(dict.fromkeys(values))

def startup_policy(inventory,plan):
 shards=shard_candidates(inventory,plan)
 sm=min((int(i.get('sm_count',1)) for i in inventory),default=1)
 return {'shards':shards,'size_threshold_per_rank':max(1024,sm*512),'probe_capacity_per_rank':min(int(plan['capacity']),max(32768,sm*16384)),'scope':'real selected-device SM,L2,VRAM and exact admitted state bytes; configuration candidates require GPU measurement'}

def _one_wave(inventory):
 # This is an upper bound on simultaneous threads, not measured throughput
 # or achieved occupancy. Old inventories may omit the device limit.
 if not inventory:return 0
 if any(type(rank.get(k)) is not int or rank[k]<1
        for rank in inventory for k in ('sm_count','threads_per_sm')):return 0
 return sum(rank['sm_count']*rank['threads_per_sm'] for rank in inventory)

def small_permutation_workload(graph,inventory):
 """Bound the entire orbit, not the current layer or admitted VRAM capacity."""
 limit=_one_wave(inventory)
 if graph.action['kind']!='permutation' or not limit:return False
 from collections import Counter
 from math import comb
 bound=1;used=0
 for count in Counter(graph.start).values():
  bound*=comb(used+count,count);used+=count
  if bound>limit:return False
 return bound<=limit

def small_matrix_workload(graph,inventory):
 """Use the same work bound for a canonical, common-modulus action."""
 if graph.action['kind']!='matrix':return False
 limit=_one_wave(inventory)
 if not limit:return False
 moduli={g['modulo'] for g in graph.action['generators']}
 if len(moduli)!=1:return False
 modulus=moduli.pop()
 if not modulus or any(not 0<=v<modulus for v in graph.start):return False
 bound=1
 for _ in graph.start:
  bound*=modulus
  if bound>limit:return False
 return True
