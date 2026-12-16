import unittest
from multigpubfs.nccl_preflight import reserve_bytes, alternatives
class ReserveTests(unittest.TestCase):
 def test_b200_measured_over_two_gib(self):
  self.assertEqual(reserve_bytes([dict(verified=True,nccl_device_bytes=3<<30)]), (3<<30)+(512<<20))
 def test_no_percentage_and_no_lowering_override(self):
  self.assertEqual(reserve_bytes([dict(verified=True,nccl_device_bytes=1)],'1'),2<<30)
 def test_unverified_rejected(self):
  with self.assertRaises(RuntimeError):reserve_bytes([dict(verified=False)])
 def test_only_inherited_transport_is_allowed(self):
  for env in ({},{'NCCL_IB_DISABLE':'0'}):
   self.assertEqual(list(alternatives(env)),[('inherited',{})])


class _CompletedProbe:
 def __init__(self,code):self.returncode=code
 def poll(self):return self.returncode
 def wait(self,timeout=None):return self.returncode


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
  def start(args,**kwargs):
   root=Path(args[-2]);self.assertEqual(root.name,'inherited')
   if args[-1]=='--prefix':
    with self.assertRaisesRegex(RuntimeError,'GENERIC_DISTRIBUTED_HEADROOM'):
     _run_graph_prefix(root)
    return _CompletedProbe(1)
   rank=int(args[-1]);(root/f'rank-{rank}.json').write_text(json.dumps(
    dict(verified=True,rank=rank,device=rank,nccl_device_bytes=100<<20)))
   return _CompletedProbe(0)
  with tempfile.TemporaryDirectory() as d, patch('multigpubfs.nccl_preflight._identity',return_value='test'), patch('multigpubfs.nccl_preflight.subprocess.Popen',side_effect=start), patch('multigpubfs.launch.run_graph',side_effect=failed_launch):
   with self.assertRaisesRegex(RuntimeError,'NCCL_PREFLIGHT_BFS_PREFIX_HEADROOM'):
    prepare('fake',[0,1],{},Path(d)/'run',graph)
   report=json.loads((Path(d)/'run-communication-evidence/report.json').read_text())
   self.assertEqual(len(report['attempts']),1)
   self.assertEqual(report['failure']['transport_status'],'VERIFIED')
   self.assertEqual(report['failure']['reserve_bytes'],2<<30)

 def test_failed_transport_is_not_retried_or_overridden(self):
  import tempfile, json
  from pathlib import Path
  from unittest.mock import patch
  from multigpubfs.nccl_preflight import prepare

  for env in ({},{'NCCL_IB_DISABLE':'0'}):
   with (self.subTest(env=env), tempfile.TemporaryDirectory() as d,
         patch('multigpubfs.nccl_preflight._identity',return_value='test'),
         patch('multigpubfs.nccl_preflight.subprocess.Popen',return_value=_CompletedProbe(1))):
    with self.assertRaisesRegex(RuntimeError,'NO_VERIFIED_TRANSPORT'):
     prepare('fake',[0,1],env,Path(d)/'run')
    report=json.loads((Path(d)/'run-communication-evidence/report.json').read_text())
    self.assertEqual(report['status'],'FAILED')
    self.assertEqual([row['mode'] for row in report['attempts']],['inherited'])

 @staticmethod
 def _pool():
  from types import SimpleNamespace
  from unittest.mock import Mock

  workers=[SimpleNamespace(process=SimpleNamespace(pid=pid,poll=lambda:None),job=None)
           for pid in (41,42)]
  return SimpleNamespace(workers=workers, generation=1, identity=('gpu',), communication_profiles={},
                         prepare_family=lambda env:None, close_workers=Mock())

 def test_cached_prefix_failure_is_preserved_without_recalibration(self):
  import json, tempfile
  from pathlib import Path
  from unittest.mock import patch
  from multigpubfs import GraphDefinition
  from multigpubfs.nccl_preflight import bind_communication_group, prepare
  from multigpubfs.process_control import NativeGraphAdmissionError

  graph=GraphDefinition.permutation([[1,0]],[0,1])
  env={'MGBFS_EXPERIMENTAL_SEGMENTED24':'1','MGBFS_EXPERIMENTAL_BITMAP':'1'}
  code='BITMAP_DOMAIN_NO_VRAM'
  for rejection,message in (
   (NativeGraphAdmissionError('native graph memory phase',code),'NCCL_PREFLIGHT_BFS_PREFIX_MEMORY'),
   (RuntimeError('rank launch failed'),'NO_VERIFIED_TRANSPORT'),
  ):
   pool=self._pool()
   pool.communication_profiles[('test','permutation_bitmap','old-graph')]=(
    {},dict(status='VERIFIED',reserve_bytes=2<<30,policy={}))
   bind_communication_group(pool)
   with (self.subTest(message=message), tempfile.TemporaryDirectory() as d,
         patch('multigpubfs.generic_session._active',pool),
         patch('multigpubfs.nccl_preflight._identity',return_value='test'),
         patch('multigpubfs.nccl_preflight.subprocess.Popen',side_effect=AssertionError('unexpected retry')),
         patch('multigpubfs.launch.run_graph',side_effect=rejection) as run):
    with self.assertRaisesRegex(type(rejection),message) as failure:
     prepare('fake',[0,1],env,Path(d)/'run',graph)
    run.assert_called_once()
    report=json.loads((Path(d)/'run-communication-evidence/report.json').read_text())
    self.assertEqual(report['status'],'FAILED')
    self.assertEqual([row['mode'] for row in report['attempts']],['cached-transport-prefix'])
    attempt=report['attempts'][0]
    self.assertIn(str(rejection),attempt['error'])
    self.assertEqual(attempt.get('native_code'),getattr(rejection,'native_code',None))
    self.assertEqual(getattr(failure.exception,'native_code',None),attempt.get('native_code'))

 def test_cold_calibration_uses_resident_prefix_then_reuses_exact_receipt(self):
  import tempfile,json
  from pathlib import Path
  from unittest.mock import patch
  from multigpubfs import GraphDefinition
  from multigpubfs.nccl_preflight import bind_communication_group, prepare

  def start(args,**kwargs):
   root=Path(args[-2])
   self.assertEqual(root.name,'inherited')
   self.assertNotEqual(args[-1],'--prefix')
   rank=int(args[-1])
   (root/f'rank-{rank}.json').write_text(json.dumps(
    dict(verified=True,rank=rank,device=rank,nccl_device_bytes=(rank+2)<<30)))
   return _CompletedProbe(0)

  pool=self._pool()
  graph=GraphDefinition.permutation([[1,0]],[0,1])
  prefix=dict(status='COMPLETE',reason='FRONTIER_EXHAUSTED',layer_sizes=[1,1])
  env={'MGBFS_EXPERIMENTAL_SEGMENTED24':'1','NCCL_IB_DISABLE':'0',
       'MGBFS_GENERIC_VRAM_RESERVE_BYTES':str(640<<20)}
  with (tempfile.TemporaryDirectory() as d, patch('multigpubfs.generic_session._active',pool),
        patch('multigpubfs.nccl_preflight._identity',return_value='test'),
        patch('multigpubfs.nccl_preflight.subprocess.Popen',side_effect=start) as spawn,
        patch('multigpubfs.launch.run_graph',return_value=prefix) as run):
   selected,receipt=prepare('fake',[0,1],env,Path(d)/'run',graph)
   self.assertEqual(receipt['selected'],'inherited')
   self.assertFalse(receipt['cache_hit'])
   self.assertEqual(receipt['bfs_prefix'],prefix)
   self.assertEqual(int(selected['MGBFS_GENERIC_VRAM_RESERVE_BYTES']),(3<<30)+(512<<20))
   self.assertEqual(int(selected['MGBFS_GENERIC_VRAM_WARM_FLOOR_BYTES']),640<<20)
   self.assertEqual(selected['NCCL_IB_DISABLE'],'0')
   self.assertNotIn('NCCL_NET_GDR_LEVEL',selected)
   bind_communication_group(pool)
   repeated,hit=prepare('fake',[0,1],env,Path(d)/'repeat',graph)
   self.assertEqual(repeated,selected)
   self.assertTrue(hit['cache_hit'])
   self.assertEqual(hit['seconds'],0.0)
   self.assertEqual(spawn.call_count,2)
   run.assert_called_once()
   opts=run.call_args.kwargs
   self.assertEqual(opts['devices'],[0,1])
   self.assertEqual(opts['_profile_layers'],4)
   self.assertEqual(opts['capacity'],20_000)
   self.assertEqual(opts['max_seconds'],20)
   self.assertEqual(opts['_native_env'],selected)
   self.assertNotIn('NCCL_DEBUG_FILE',opts['_native_env'])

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
     if rehearsal is None:return _CompletedProbe(1)
     prefix=root/'prefix'
     prefix.mkdir()
     (prefix/'report.json').write_text(json.dumps(rehearsal))
    else:
     rank=int(args[-1])
     (root/f'rank-{rank}.json').write_text(json.dumps(
      dict(verified=True,rank=rank,device=devices[rank],nccl_device_bytes=0)))
    return _CompletedProbe(0)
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
     self.assertEqual(len(r['attempts']),1)
     self.assertEqual(r['attempts'][0]['error'],expected_failure)
