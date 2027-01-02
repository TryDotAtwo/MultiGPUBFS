"""Native host graph-plan comparison for a root-relative quotient, no GPU execution."""
import os,json,subprocess,time,sys
from test_rooted_sparse_packed import synchrony_graph
from multigpubfs.memory_admission import automatic_packed_affine_hash,automatic_coordinate_arms
from multigpubfs.packed_projection_admission import native_packed_projection_query,_plan_geometry
from multigpubfs.affine_semantic_cache import affine_semantic_scope
from multigpubfs.rooted_sparse_packed import compile_rooted_sparse_certificate,compact_shape
from multigpubfs.affine_packed import native_program_geometry
exe=os.environ['MGBFS_EXECUTABLE'];env=dict(os.environ)
caps=json.loads(subprocess.check_output([exe,'key-info'],env=env))
assert caps['segmented_affine_packed_rooted_synchrony_v3'] is True
print('flags',caps['segmented_affine_packed_rooted_synchrony_v3'],caps['segmented_affine_packed_dynamic_program_v1'],flush=True)
g=synchrony_graph(*(map(int,sys.argv[1:]) if len(sys.argv)>1 else (8,10,3,1)))
for sync in (False,True):
 p=compile_rooted_sparse_certificate(g,synchronize=sync)
 print('proof',p['adapter'],p['rank_digits'],p['key_bytes'],compact_shape(p,decode_nnz=True),native_program_geometry(p,shared_output=True,allow_sparse_rows=True),flush=True)
with affine_semantic_scope():
 for world in (1,2,3,5):
  inv=[{'device':i,'free_bytes':4<<30,'total_bytes':4<<30,'additional_reserve_bytes':2<<30,'sm_count':80,'compute_major':8,'compute_minor':0,'l2_bytes':4<<20,'warp_size':32,'threads_per_sm':2048,'threads_per_block':1024,'shared_bytes_per_sm':102400} for i in range(world)]
  deadline=time.monotonic()+90
  query=native_packed_projection_query(exe,caps,inv,env,deadline,packet_address=lambda:'127.0.0.1:31371')
  # Compare the two actual workers without buying unrelated affine
  # proofs for this measured host-plan decision.
  selected={};diag={}
  for adapter in ('matrix-rooted-sparse','matrix-rooted-synchrony'):
    d={};arm=automatic_packed_affine_hash(g,'maxmemory',caps,env,{},lambda:inv,adapter=adapter,compact_allowed=world>1,diagnostics=d,deadline=deadline)
    if arm:selected[adapter]=arm
    diag['hash_affine_packed_'+adapter]=d
  assert 'matrix-rooted-synchrony' in selected
  if world==1:
    small=synchrony_graph(3,3,3,1)
    from unittest.mock import patch
    def direct_only(graph,deadline=None,*,synchronize=False):
        assert not synchronize,'catalog rescanned physical matrices despite existing support proof'
        return compile_rooted_sparse_certificate(graph,deadline,synchronize=synchronize)
    with patch('multigpubfs.rooted_sparse_packed.compile_rooted_sparse_certificate',direct_only):
        catalog=automatic_coordinate_arms(small,'maxmemory',caps,env,{},lambda:inv,diagnostics={},deadline=deadline,packed_only=True)
    assert any(a.recipe and a.recipe.adapter=='matrix-rooted-synchrony' for a in catalog)
  for adapter in ('matrix-rooted-sparse','matrix-rooted-synchrony'):
    arm=selected.get(adapter)
    if not arm:print(world,adapter,'no arm',diag.get('hash_affine_packed_'+adapter),flush=True);continue
    out=query(g,arm);geo=_plan_geometry(out,g,arm,inv)
    print(world,adapter,arm.recipe.candidate,'admission',out.get('projection_admission_error'),'geometry',None if geo is None else [(x['capacity'],x['device_bytes'],x['generator_bytes'],x['elements'],x['history_layers']) for x in geo['ranks']],flush=True)
    if adapter=='matrix-rooted-synchrony':assert geo is not None
