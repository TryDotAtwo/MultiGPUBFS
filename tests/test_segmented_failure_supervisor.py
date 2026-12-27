import tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from multigpubfs.launch import _native_log_faults, _raise_native_rank_failure, _stop_rank_jobs
from multigpubfs.process_control import NativeGraphAdmissionError
from multigpubfs.generic_session import Pool
class FailureSupervisorTests(unittest.TestCase):
 def test_log_is_independent_of_phase_and_ignores_previous_job(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);log=root/'worker.log';old=b'MGBFS_NATIVE_ERROR {"code":17}\n';log.write_bytes(old)
   job=SimpleNamespace(worker=SimpleNamespace(root=root),log_offset=len(old));cursors={}
   self.assertEqual(_native_log_faults([job],root,cursors),[])
   with log.open('ab') as f:f.write(b'prefix MGBFS_NATIVE_ERROR {"code":999,"rank":0')
   self.assertEqual(_native_log_faults([job],root,cursors),[])
   with log.open('ab') as f:f.write(b',"call":"cudaMemcpy"}\n')
   self.assertEqual(_native_log_faults([job],root,cursors),[(0,{'code':999,'rank':0,'call':'cudaMemcpy'})])
   self.assertEqual(_native_log_faults([job],root,cursors),[])
 def test_teardown_deadline_is_for_whole_group(self):
  import subprocess,time
  class Job:
   def __init__(self,pid,unkillable=False):self.pid=pid;self.code=None;self.unkillable=unkillable
   def poll(self):return self.code
   def terminate(self):pass
   def kill(self):
    if not self.unkillable:self.code=-9
   def wait(self,timeout=None):
    if self.code is not None:return self.code
    time.sleep(timeout or 0);raise subprocess.TimeoutExpired('fixture',timeout)
  jobs=[Job(i) for i in range(8)];jobs[-1].unkillable=True
  start=time.monotonic();survivors=_stop_rank_jobs(jobs,grace=.03,kill_grace=.03);elapsed=time.monotonic()-start
  self.assertEqual(survivors,[7]);self.assertLess(elapsed,.2)
 def test_backend_family_transition_retires_legacy_communicator(self):
  from unittest.mock import Mock
  pool=Pool()
  try:
   pool.identity=(None,None,None,None,'segmented');pool.close_workers=Mock()
   pool.prepare_family({'MGBFS_EXPERIMENTAL_SEGMENTED24':'1'})
   pool.close_workers.assert_not_called()
   pool.prepare_family({'MGBFS_EXPERIMENTAL_SEGMENTED24':'1','MGBFS_EXPERIMENTAL_BITMAP':'1'})
   pool.close_workers.assert_not_called()
   pool.prepare_family({});pool.close_workers.assert_called_once()
  finally:pool.temporary.cleanup()
 def test_poisoned_pool_cannot_silently_restart(self):
  pool=Pool();pool.poisoned=True
  try:
   with self.assertRaisesRegex(RuntimeError,'FAILED_GROUP_NO_RESTART'):pool.select('unused',[0],{})
  finally:pool.close()
 def test_preseed_refusal_retires_generation_before_allowing_retry(self):
  from unittest.mock import Mock,patch
  from multigpubfs import generic_session
  for stop_result,returncode in (([],1),([10],None),([],None)):
   with self.subTest(survivors=stop_result,returncode=returncode), tempfile.TemporaryDirectory() as d:
    worker=SimpleNamespace(root=Path(d),process=SimpleNamespace(pid=10,poll=lambda:returncode))
    pool=SimpleNamespace(generation=3,workers=[worker],poisoned=False,close_workers=Mock())
    selection=(pool,3,(worker,),'native',(0,))
    expected=[] if returncode is not None else [10]
    with patch.object(generic_session,'_active',pool), patch('multigpubfs.launch._stop_rank_jobs',return_value=stop_result):
     self.assertEqual(generic_session.invalidate_launch_group(selection,recover_preseed=True),expected)
    self.assertEqual(pool.poisoned,returncode is None)
    self.assertEqual(pool.close_workers.call_count,int(not expected))
 def test_dense_allocation_refusal_is_typed_only_before_seed(self):
  message='peer readiness failed error=DENSE_BITMAP_NO_VRAM'
  with self.assertRaises(NativeGraphAdmissionError) as caught:
   _raise_native_rank_failure([(0,1)],[(0,dict(phase='segmented-host-memory',message=message))])
  self.assertEqual(caught.exception.native_code,'DENSE_BITMAP_NO_VRAM')
  with self.assertRaises(RuntimeError) as caught:
   _raise_native_rank_failure([(0,1)],[(0,dict(phase='segmented-host-seed',message=message))])
  self.assertNotIsInstance(caught.exception,NativeGraphAdmissionError)
 def test_tmpfs_history_is_private_and_only_cleaned_after_rank_retirement(self):
  import json
  from contextlib import ExitStack
  from subprocess import CompletedProcess, TimeoutExpired
  from unittest.mock import patch
  from multigpubfs import generic_session, launch, nccl_preflight
  from multigpubfs.graph_definition import GraphDefinition

  directory_key='MGBFS_SEGMENT_HISTORY_DIRECTORY'
  quota_key='MGBFS_SEGMENT_HISTORY_TMPFS_BYTES'
  graph=GraphDefinition.permutation([[1,0]], [0,1])
  admission={'graph_digest':graph.digest(),'devices':[0,1],'plan':{'world':2}}
  capabilities={'segmented_exact_cold_history_v1':True,launch.COLD_HISTORY_TMPFS_ABI:True,
                'segmented_exact_exchange_v1':True,'segmented_hash_series_v1':True,
                'segmented_strategies_v1':{'batch':True}}

  for isolated,survives in ((True,False),(True,True),(False,True)):
   with self.subTest(isolated=isolated,survives=survives), tempfile.TemporaryDirectory() as d, ExitStack() as mocks:
    root=Path(d)/'tmpfs';root.mkdir();sibling=root/'other-job';sibling.mkdir()
    clock=[0.0];directories=[]
    # The ordinary temporary directory models a private tmpfs mount. Supply
    # its inventory separately so the real quota recheck precedes submission.
    mocks.enter_context(patch('multigpubfs.host_memory.cold_history_inventory',
        return_value=dict(tmpfs_cgroup_identity=None,tmpfs_page_reserve_bytes=0,
                          tmpfs_bytes=4096*len(admission['devices']))))
    base_env={directory_key:str(root),quota_key:'4096','MGBFS_SEGMENT_HISTORY_RAM_BYTES':'2048'}

    class Child:
     def __init__(self,rank):self.pid=rank+11;self.returncode=None
     def poll(self):return self.returncode
     def terminate(self):
      if not survives or self.pid==11:self.returncode=-15
     def kill(self):pass
     def wait(self,timeout):raise TimeoutExpired('fixture',timeout)

    children=[Child(0),Child(1)]
    selection=(object(),1,tuple(SimpleNamespace(process=child) for child in children),'fixture-native',(0,1))

    def probe(*_args,env,**_kwargs):
     self.assertEqual(env[directory_key],str(root))
     self.assertEqual(list(root.iterdir()),[sibling])
     return CompletedProcess([],0,json.dumps(admission),'')

    def write_history(env):
     private=Path(env[directory_key]);directories.append(private)
     self.assertEqual(private.parent,root)
     self.assertEqual(env[quota_key],base_env[quota_key])
     self.assertEqual(env['MGBFS_SEGMENT_HISTORY_RAM_BYTES'],base_env['MGBFS_SEGMENT_HISTORY_RAM_BYTES'])
     (private/f'cold-{env["RANK"]}.run').write_bytes(b'live history')

    def spawn(_argv,*,env,**_kwargs):
     write_history(env)
     rank=int(env['RANK'])
     if rank==1:clock[0]=1.0
     return children[rank]

    def submit(_argv,env,_log,_devices,*,_selection):
     self.assertIs(_selection,selection)
     write_history(env)
     raise RuntimeError('SUBMISSION_LOG_FAILED')

    mocks.enter_context(patch.dict('os.environ',{'WORLD_SIZE':'1'}))
    mocks.enter_context(patch.object(launch,'native_runtime',return_value=('fixture-native',{})))
    mocks.enter_context(patch.object(launch,'_require_memory_backend',return_value=capabilities))
    mocks.enter_context(patch.object(launch,'native_query',side_effect=probe))
    mocks.enter_context(patch.object(nccl_preflight,'prepare',side_effect=lambda _n,_g,env,*_:(env,None)))
    mocks.enter_context(patch.object(launch,'time',SimpleNamespace(monotonic=lambda:clock[0],time=lambda:clock[0])))
    mocks.enter_context(patch.object(launch,'subprocess',SimpleNamespace(Popen=spawn,STDOUT=-2,TimeoutExpired=TimeoutExpired)))
    select=mocks.enter_context(patch.object(generic_session,'launch_group_selection',return_value=selection))
    mocks.enter_context(patch.object(generic_session,'launch',side_effect=submit))
    invalidate=mocks.enter_context(patch.object(generic_session,'invalidate_launch_group',return_value=[]))

    profile=dict(_profile_layers=3,_profile_isolated=True,_profile_deadline=1.0) if isolated else {}
    original_error='AUTOTUNE_PILOT_WALL_DEADLINE' if isolated else 'SUBMISSION_LOG_FAILED'
    with self.assertRaisesRegex(RuntimeError,original_error) as caught:
     launch.run_graph(graph,Path(d)/'job',devices=[0,1],shards=1,autotune=False,
                      backend='generic',_native_env=base_env,**profile)

    self.assertEqual(len(directories),2 if isolated else 1)
    self.assertEqual(len(set(directories)),1)
    self.assertTrue(sibling.is_dir())
    self.assertEqual(base_env[directory_key],str(root))
    self.assertEqual(directories[0].exists(),survives)
    if survives:self.assertIn(str(directories[0]),str(caught.exception))
    else:self.assertEqual(str(caught.exception),original_error)
    if not isolated:
     self.assertEqual(select.call_args.args[2][directory_key],str(root))
     invalidate.assert_called_once_with(selection,recover_preseed=False)
if __name__=='__main__':unittest.main()
