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
if __name__=='__main__':unittest.main()
