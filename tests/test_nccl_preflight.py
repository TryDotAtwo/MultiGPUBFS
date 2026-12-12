import unittest
from multigpubfs.nccl_preflight import reserve_bytes, alternatives
class ReserveTests(unittest.TestCase):
 def test_b200_measured_over_two_gib(self):
  self.assertEqual(reserve_bytes([dict(verified=True,nccl_device_bytes=3<<30)]), (3<<30)+(512<<20))
 def test_no_percentage_and_no_lowering_override(self):
  self.assertEqual(reserve_bytes([dict(verified=True,nccl_device_bytes=1)],'1'),2<<30)
 def test_unverified_rejected(self):
  with self.assertRaises(RuntimeError):reserve_bytes([dict(verified=False)])
 def test_explicit_transport_is_respected(self):
  self.assertEqual(list(alternatives({'NCCL_IB_DISABLE':'0'})),[('inherited',{})])
 def test_fallbacks_are_ordered(self):
  self.assertEqual([n for n,p in alternatives({})],['inherited','host-staged-ib','local-shm'])


class CoordinatorTests(unittest.TestCase):
 def test_two_bit_rehearsal_keeps_both_time_and_layer_limits_without_a_row_cap(self):
  self._check_fixed_arena_rehearsal({'MGBFS_DENSE_COLOR_BITS':'2'})

 def test_weighted_rehearsal_keeps_both_time_and_layer_limits_without_a_row_cap(self):
  self._check_fixed_arena_rehearsal({'MGBFS_SEGMENT_DENSE_WEIGHTED_INTERVAL':'1'})

 def _check_fixed_arena_rehearsal(self, env):
  import json, os, tempfile
  from pathlib import Path
  from types import SimpleNamespace
  from unittest.mock import patch
  from multigpubfs import GraphDefinition
  from multigpubfs.nccl_preflight import _cached_prefix, _run_graph_prefix

  graph=GraphDefinition.permutation([[1,0]],[0,1])
  devices=[0,1]
  backend='permutation_bitmap'
  report=dict(status='COMPLETE',reason='EXHAUSTED',layer_sizes=[1,1])
  with tempfile.TemporaryDirectory() as d, patch('multigpubfs.launch.run_graph',return_value=report) as run:
   root=Path(d)
   (root/'graph.json').write_text(graph.to_json())
   (root/'request.json').write_text(json.dumps(dict(devices=devices,memory_backend=backend)))
   with patch.dict(os.environ,env):
    self.assertEqual(_run_graph_prefix(root),report)
   with patch('multigpubfs.generic_session._active',SimpleNamespace(workers=[object()])):
    self.assertEqual(_cached_prefix(root,'fake',devices,env,{},dict(policy={}),graph,backend),report)
   self.assertEqual(run.call_count,2)
   for call in run.call_args_list:
    self.assertIsNone(call.kwargs['capacity'])
    self.assertEqual(call.kwargs['max_seconds'],20)
    self.assertEqual(call.kwargs['_profile_layers'],4)
    self.assertEqual(call.kwargs['memory_backend'],backend)

 def test_verified_transport_is_not_retried_after_cold_headroom_refusal(self):
  import json, subprocess, tempfile
  from pathlib import Path
  from unittest.mock import patch
  from multigpubfs import GraphDefinition
  from multigpubfs.nccl_preflight import prepare, _run_graph_prefix
  from multigpubfs.process_control import check_graph_admission

  graph=GraphDefinition.permutation([[1,0]],[0,1])
  error_record=json.dumps({'status':'ERROR','error':'GENERIC_DISTRIBUTED_HEADROOM'})
  def failed_launch(*args,**kwargs):
   check_graph_admission(subprocess.CompletedProcess(['mgbfs','graph-info'],1,error_record,''))
  class Process:
   def __init__(self,code):self.returncode=code
   def poll(self):return self.returncode
   def wait(self,timeout=None):return self.returncode
  def start(args,**kwargs):
   root=Path(args[-2]);self.assertEqual(root.name,'inherited')
   if args[-1]=='--prefix':
    with self.assertRaisesRegex(RuntimeError,'GENERIC_DISTRIBUTED_HEADROOM'):
     _run_graph_prefix(root)
    return Process(1)
   rank=int(args[-1]);(root/f'rank-{rank}.json').write_text(json.dumps(
    dict(verified=True,rank=rank,device=rank,nccl_device_bytes=100<<20)))
   return Process(0)
  with tempfile.TemporaryDirectory() as d, patch('multigpubfs.nccl_preflight._identity',return_value='test'), patch('multigpubfs.nccl_preflight.subprocess.Popen',side_effect=start), patch('multigpubfs.launch.run_graph',side_effect=failed_launch):
   with self.assertRaisesRegex(RuntimeError,'NCCL_PREFLIGHT_BFS_PREFIX_HEADROOM'):
    prepare('fake',[0,1],{},Path(d)/'run',graph)
   report=json.loads((Path(d)/'run-communication-evidence/report.json').read_text())
   self.assertEqual(len(report['attempts']),1)
   self.assertEqual(report['failure']['transport_status'],'VERIFIED')
   self.assertEqual(report['failure']['reserve_bytes'],2<<30)

 def test_failed_transport_is_not_accepted(self):
  import tempfile, json
  from pathlib import Path
  from unittest.mock import patch
  from multigpubfs.nccl_preflight import prepare
  class Failed:
   returncode=1
   def poll(self): return 1
   def wait(self,timeout=None): return 1
  with tempfile.TemporaryDirectory() as d, patch('multigpubfs.nccl_preflight._identity',return_value='test'), patch('multigpubfs.nccl_preflight.subprocess.Popen',return_value=Failed()):
   with self.assertRaisesRegex(RuntimeError,'NO_VERIFIED_TRANSPORT'):
    prepare('fake',[0,1],{},Path(d)/'run')
   r=json.loads((Path(d)/'run-communication-evidence/report.json').read_text())
   self.assertEqual(len(r['attempts']),3)
   self.assertEqual(r['status'],'FAILED')
 def test_cached_bitmap_memory_refusal_survives_only_matching_policy_failures(self):
  import json, tempfile
  from pathlib import Path
  from types import SimpleNamespace
  from unittest.mock import patch
  from multigpubfs import GraphDefinition
  from multigpubfs.nccl_preflight import _run_graph_prefix, prepare
  from multigpubfs.process_control import NativeGraphAdmissionError

  class Process:
   def __init__(self,code):self.returncode=code
   def poll(self):return self.returncode
   def wait(self,timeout=None):return self.returncode

  graph=GraphDefinition.permutation([[1,0]],[0,1])
  code='BITMAP_DOMAIN_NO_VRAM'
  rejection=NativeGraphAdmissionError('native graph memory phase',code)
  env={'MGBFS_EXPERIMENTAL_SEGMENTED24':'1','MGBFS_EXPERIMENTAL_BITMAP':'1'}
  for outcome in ('memory','transport','fallback'):
   def run_graph(graph, output, **kwargs):
    if outcome=='fallback' and output.parent.name=='host-staged-ib':
     receipt=dict(status='COMPLETE',reason='FRONTIER_EXHAUSTED',layer_sizes=[1,1])
     output.mkdir()
     (output/'report.json').write_text(json.dumps(receipt))
     return receipt
    raise rejection

   def start(args, **kwargs):
    root=Path(args[-2])
    if args[-1]=='--prefix':
     try:_run_graph_prefix(root)
     except NativeGraphAdmissionError:return Process(1)
     return Process(0)
    if outcome=='transport' and root.name=='host-staged-ib':return Process(1)
    rank=int(args[-1])
    (root/f'rank-{rank}.json').write_text(json.dumps(
     dict(verified=True,rank=rank,device=rank,nccl_device_bytes=100<<20)))
    return Process(0)

   key=('test','segmented24','old-graph')
   pool=SimpleNamespace(prepare_family=lambda env:None,communication_profiles={
    key:({},dict(status='VERIFIED',reserve_bytes=2<<30,policy={}))})
   with (self.subTest(outcome=outcome), tempfile.TemporaryDirectory() as d,
         patch('multigpubfs.generic_session._active',pool),
         patch('multigpubfs.nccl_preflight._bound_cache',return_value=pool.communication_profiles),
         patch('multigpubfs.nccl_preflight._identity',return_value='test'),
         patch('multigpubfs.nccl_preflight._cached_prefix',side_effect=rejection),
         patch('multigpubfs.nccl_preflight.subprocess.Popen',side_effect=start),
         patch('multigpubfs.launch.run_graph',side_effect=run_graph)):
    output=Path(d)/'run'
    if outcome=='fallback':
     _,receipt=prepare('fake',[0,1],env,output,graph)
     self.assertEqual(receipt['status'],'VERIFIED')
     self.assertEqual(receipt['selected'],'host-staged-ib')
     self.assertEqual([row.get('native_code') for row in receipt['prior_attempts']],[code,code])
    else:
     message='NCCL_PREFLIGHT_BFS_PREFIX_MEMORY' if outcome=='memory' else 'NO_VERIFIED_TRANSPORT'
     error=NativeGraphAdmissionError if outcome=='memory' else RuntimeError
     with self.assertRaisesRegex(error,message) as failure:
      prepare('fake',[0,1],env,output,graph)
     self.assertEqual(getattr(failure.exception,'native_code',None),code if outcome=='memory' else None)
     report=json.loads((Path(d)/'run-communication-evidence/report.json').read_text())
     self.assertEqual(report['status'],'FAILED')
     self.assertEqual([row.get('native_code') for row in report['attempts']],
                      [code,code,code if outcome=='memory' else None,code])
     self.assertEqual(set(pool.communication_profiles),{key})

 def test_successful_retry_requires_readback_and_records_failure(self):
  import tempfile,json
  from pathlib import Path
  from unittest.mock import patch
  from multigpubfs.nccl_preflight import prepare
  class Process:
   def __init__(self,code):self.returncode=code
   def poll(self):return self.returncode
   def wait(self,timeout=None):return self.returncode
  def start(args,**kwargs):
   root=Path(args[-2]);rank=int(args[-1]);failed=root.name=='inherited'
   if not failed:(root/f'rank-{rank}.json').write_text(json.dumps(dict(verified=True,rank=rank,device=rank,nccl_device_bytes=3<<30)))
   return Process(1 if failed else 0)
  with tempfile.TemporaryDirectory() as d,patch('multigpubfs.nccl_preflight._identity',return_value='test'),patch('multigpubfs.nccl_preflight.subprocess.Popen',side_effect=start):
   env,r=prepare('fake',[0,1],{'MGBFS_EXPERIMENTAL_SEGMENTED24':'1',
                             'MGBFS_GENERIC_VRAM_RESERVE_BYTES':str(640<<20)},Path(d)/'run')
   self.assertEqual(r['selected'],'host-staged-ib')
   self.assertEqual(len(r['prior_attempts']),1)
   self.assertEqual(env['NCCL_NET_GDR_LEVEL'],'LOC')
   self.assertEqual(int(env['MGBFS_GENERIC_VRAM_RESERVE_BYTES']),(3<<30)+(512<<20))
   self.assertEqual(int(env['MGBFS_GENERIC_VRAM_WARM_FLOOR_BYTES']),640<<20)
 def test_explicit_transport_failure_does_not_override_operator(self):
  import tempfile,json
  from pathlib import Path
  from unittest.mock import patch
  from multigpubfs.nccl_preflight import prepare
  class Failed:
   returncode=1
   def poll(self):return 1
   def wait(self,timeout=None):return 1
  with tempfile.TemporaryDirectory() as d,patch('multigpubfs.nccl_preflight._identity',return_value='test'),patch('multigpubfs.nccl_preflight.subprocess.Popen',return_value=Failed()):
   with self.assertRaisesRegex(RuntimeError,'NO_VERIFIED_TRANSPORT'):prepare('fake',[0,1],{'NCCL_IB_DISABLE':'0'},Path(d)/'run')
   r=json.loads((Path(d)/'run-communication-evidence/report.json').read_text())
   self.assertEqual(len(r['attempts']),1)
 def test_all_rank_memory_must_be_nonnegative(self):
  with self.assertRaises(ValueError):reserve_bytes([dict(verified=True,nccl_device_bytes=-1),dict(verified=True,nccl_device_bytes=100)])

 def test_exchange_success_does_not_mask_bfs_prefix_failure(self):
  import tempfile,json
  from pathlib import Path
  from unittest.mock import patch
  from multigpubfs.nccl_preflight import prepare
  class Graph:
   def to_json(self):return '{}'
   def digest(self):return 'fixture'
  class Process:
   def __init__(self,code):self.returncode=code
   def poll(self):return self.returncode
   def wait(self,timeout=None):return self.returncode
  devices=[0,1]
  detail=dict(reason='user_capacity',rank=0,shard=0,completed_depth=1,target_depth=2,
              limit_states=20_000,observed_states=20_000)
  def capped(detail):
   return dict(status='INCOMPLETE',reason='RESOURCE_10',layer_sizes=[1,256],
               segment_memory_by_rank=[
                dict(rank=rank,device=device,capacity_limit_per_rank=20_000,capacity_limit_is_hard=True,
                     capacity_limit_scope='one next layer per rank',resource_detail=detail if rank==0 else None)
                for rank,device in enumerate(devices)])

  for name,rehearsal,expected_failure in (
   ('controlled cap',capped(detail),None),
   ('failed worker',None,'NCCL_PREFLIGHT_BFS_PREFIX_FAILED'),
   ('unproven resource',capped(dict(detail,reason='hash_lookup_series_limit')),
    'NCCL_PREFLIGHT_INSUFFICIENT_BFS_PREFIX'),
   ('different cap',capped(dict(detail,limit_states=19_999)),'NCCL_PREFLIGHT_INSUFFICIENT_BFS_PREFIX'),
   ('no completed expansion',dict(capped(dict(detail,completed_depth=0,target_depth=1)),layer_sizes=[1]),
    'NCCL_PREFLIGHT_INSUFFICIENT_BFS_PREFIX'),
   ('deadline',dict(status='INCOMPLETE',reason='DEADLINE',layer_sizes=[1,2,3,4]),
    'NCCL_PREFLIGHT_INSUFFICIENT_BFS_PREFIX'),
  ):
   def start(args,**kwargs):
    root=Path(args[-2])
    if args[-1]=='--prefix':
     if rehearsal is None:return Process(1)
     prefix=root/'prefix'
     prefix.mkdir()
     (prefix/'report.json').write_text(json.dumps(rehearsal))
    else:
     rank=int(args[-1])
     (root/f'rank-{rank}.json').write_text(json.dumps(
      dict(verified=True,rank=rank,device=devices[rank],nccl_device_bytes=0)))
    return Process(0)
   env={'MGBFS_EXPERIMENTAL_SEGMENTED24':'1','MGBFS_EXPERIMENTAL_BITMAP':'1'}
   with self.subTest(name=name), tempfile.TemporaryDirectory() as d,patch('multigpubfs.nccl_preflight._identity',return_value='test'),patch('multigpubfs.nccl_preflight.subprocess.Popen',side_effect=start):
    if expected_failure is None:
     _,receipt=prepare('fake',devices,env,Path(d)/'run',Graph())
     self.assertEqual(receipt['status'],'VERIFIED')
     self.assertEqual(receipt['production_geometry_status'],'NOT_VERIFIED_BY_PREFLIGHT')
     self.assertEqual(receipt['bfs_prefix'],dict(status='INCOMPLETE',reason='RESOURCE_10',
       layer_sizes=[1,256],coverage='DIAGNOSTIC_RANK_CAP',completed_depth=1,limited_ranks=[0],
       capacity_limit_per_rank=20_000))
    else:
     with self.assertRaisesRegex(RuntimeError,'NO_VERIFIED_TRANSPORT'):
      prepare('fake',devices,env,Path(d)/'run',Graph())
     r=json.loads((Path(d)/'run-communication-evidence/report.json').read_text())
     self.assertEqual(len(r['attempts']),3)
     self.assertTrue(all(v['error']==expected_failure for v in r['attempts']))
