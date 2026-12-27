"""Resident generic ranks. CPU handles only job boundaries, never BFS states."""
import contextlib,json,os,subprocess,tempfile,time
from pathlib import Path
from .process_control import NativeGraphAdmissionError, ProfileBudgetExpired, profile_budget, profile_timeout, startup_timeout
from .pilot_timing import ControlTimes, ensure_time
_active=None
_NEAREST_CANCEL_GRACE_SECONDS=5
_JOB_POLL_SECONDS=.001  # Existing resident file-IPC polling cadence.

def _expected_plan_rejection(job):
 if job is None or getattr(job,'command',None) not in ('graph-plan','graph-local-plan'):return False
 response=getattr(job,'response',None);sequence=getattr(job,'sequence',None)
 return (isinstance(response,dict) and type(sequence) is int and sequence>=0
         and type(response.get('schema')) is int and response['schema']==1
         and type(response.get('sequence')) is int and response['sequence']==sequence
         and response.get('ok') is False
         and response.get('error') in ('REQUESTED_CAPACITY_EXCEEDS_SORTED_ADMISSION',
                                      'REQUESTED_CAPACITY_EXCEEDS_ADMISSION',
                                      'REQUESTED_BATCH_EXCEEDS_ADMISSION',
                                      'REQUESTED_BATCH_EXCEEDS_SORTED_ADMISSION',
                                      'GEMM_BATCH_EXCEEDS_ADMISSION',
                                      'GENERIC_DISTRIBUTED_HEADROOM',
                                      'GENERIC_DISTRIBUTED_NO_CAPACITY',
                                      'NATIVE_PATH_WORKSPACE_HEADROOM'))

def _job_failed(job):
 if job is None or job.returncode in (None,0):return False
 response=getattr(job,'response',None);result=response.get('result') if isinstance(response,dict) else None
 query_only=isinstance(result,dict) and bool(result.get('query_only'))
 return not (query_only or _expected_plan_rejection(job))


from .metadata_io import read_json

def path_workspace(job):
    cache = (getattr(job, "response", None) or {}).get("cache")
    if not isinstance(cache, dict):
        return None
    return {
        "worker_pid": job.pid,
        "buffer_hits": cache["buffer_hits"],
        "comm_hits": cache["comm_hits"],
        "owned_raw_complete": cache["owned_raw_complete"],
    }


class Job:
 def __init__(self,worker,sequence):self.worker=worker;self.sequence=sequence;self.pid=worker.process.pid;self.returncode=None;self.response=None;self.command=None;self.receipt_log=None;self.log_offset=0;self.logged=False
 def poll(self):
  path=self.worker.root/f'response-{self.sequence:08}.json'
  if self.returncode is None:
   response=read_json(path)
   if response is None:
    exited=self.worker.process.poll()
    if exited is not None:
     # The worker atomically renames its response before exiting on a fault.
     # A first read may precede that rename. Exit is the final write barrier.
     response=read_json(path)
     if response is None:self.returncode=exited or 1
   if response is not None:
    if (not isinstance(response,dict) or type(response.get('schema')) is not int or response['schema']!=1
        or type(response.get('sequence')) is not int or response['sequence']!=self.sequence):
     raise RuntimeError('GENERIC_SESSION_RESPONSE_IDENTITY')
    self.response=response
    if response.get('ok') is True:
     result=response.get('result')
     if not isinstance(result,dict) or type(result.get('exit_code',0)) is not int:
      raise RuntimeError('GENERIC_SESSION_RESPONSE_INVALID')
     self.returncode=result.get('exit_code',0)
    else:self.returncode=1
  if self.returncode is not None and self.receipt_log is not None and not self.logged:
   with (self.worker.root/'worker.log').open() as stream:
    stream.seek(self.log_offset);self.receipt_log.write(stream.read())
   if self.returncode:self.receipt_log.write('GENERIC_SESSION_ERROR '+repr(self.response)+'\n')
   self.receipt_log.flush();self.logged=True
  return self.returncode
 def wait(self,timeout=None):
  end=None if timeout is None else time.monotonic()+timeout
  while self.poll() is None:
   left=_JOB_POLL_SECONDS if end is None else end-time.monotonic()
   if left<=0:raise subprocess.TimeoutExpired('generic resident job',timeout)
   time.sleep(min(_JOB_POLL_SECONDS,left))
  return self.returncode
 def phase(self):
  path=self.worker.root/f'phase-{self.sequence:08}.json'
  value=read_json(path)
  if value is None:return None
  if value.get('schema')!=1 or value.get('pid')!=self.pid or value.get('sequence')!=str(self.sequence):raise RuntimeError('GENERIC_SESSION_PHASE_IDENTITY')
  return value
 def request_cancel(self):(self.worker.root/f'cancel-{self.sequence:08}').touch()
 def terminate(self):self.worker.process.terminate()
 def kill(self):self.worker.process.kill()

class Worker:
 def __init__(self,native,env,rank,device,root,kind):
  self.rank=rank;self.device=device;self.root=root;root.mkdir();self.sequence=0;self.job=None;self.log=(root/'worker.log').open('w')
  startup={k:v for k,v in env.items() if not k.startswith('MGBFS_') or k in ('MGBFS_CUDART_LIBRARY','MGBFS_CUDA_LIB_DIR','MGBFS_EXECUTABLE')}
  startup.update(RANK=str(rank),LOCAL_RANK=str(device),MGBFS_SESSION_KIND=kind)
  self.process=subprocess.Popen([str(native),'graph-session',str(root),str(rank),str(device)],env=startup,stdout=self.log,stderr=subprocess.STDOUT)
 def submit(self,command,args,env):
  if self.job is not None and self.job.poll() is None:raise RuntimeError('GENERIC_SESSION_CONCURRENT_JOB')
  if self.process.poll() is not None or _job_failed(self.job):raise RuntimeError('GENERIC_SESSION_FAILED_NO_RESTART')
  job=Job(self,self.sequence);job.command=command
  if command=='inventory' and self.sequence:
   # Sequence zero owns startup, including failures before job publication.
   # Later inventories must not attribute an old held-worker log to this job.
   try:job.log_offset=(self.root/'worker.log').stat().st_size
   except FileNotFoundError:pass
  path=self.root/f'job-{self.sequence:08}.json';tmp=path.with_suffix('.tmp')
  env=dict(env,MGBFS_JOB_PHASE_PATH=str(self.root/f'phase-{self.sequence:08}.json'),MGBFS_JOB_SEQUENCE=str(self.sequence),MGBFS_JOB_CANCEL_PATH=str(self.root/f'cancel-{self.sequence:08}'))
  tmp.write_text(json.dumps(dict(schema=1,sequence=self.sequence,command=command,args=args,env={k:v for k,v in env.items() if k.startswith(('MGBFS_','NCCL_'))})));os.replace(tmp,path)
  self.job=job;self.sequence+=1
  return job
 def close(self):
  (self.root/'shutdown').touch()
  try:self.process.wait(timeout=5)
  except subprocess.TimeoutExpired:
   self.process.terminate()
   try:self.process.wait(timeout=10)
   except subprocess.TimeoutExpired:self.process.kill();self.process.wait(timeout=5)
  self.log.close()

# Native field names from generic_session.rs, generic_pool.rs and native_fault.rs.
# Evidence is a public projection. Never retain a free-form log line, native
# message, filename or environment in the exception payload.
_POOL_ACTIVATION_CALLS = {
    "cudaSetDevice", "cudaDeviceGetDefaultMemPool", "cudaMemGetInfo", "cudaMemPoolSetAttribute",
}
_INVENTORY_CALLS = _POOL_ACTIVATION_CALLS | {
    "mgbfs_generic_hardware_info", "generic_pool_sticky_error",
    "cudaStreamSynchronize", "cudaMemPoolGetAttribute",
}
_INVENTORY_PHASES = {
    "preparing", "control-thread-start", "control-thread-ready", "inventory-cudaSetDevice",
    "inventory-cudaMemGetInfo", "inventory-hardware-info", "inventory-pool-accounting", "failed", "done",
}
_INVENTORY_CODES = {
    "GENERIC_VRAM_RESERVE_BYTES", "GENERIC_VRAM_WARM_FLOOR_BYTES",
    "GENERIC_SESSION_ENV", "GENERIC_SESSION_SEQUENCE", "GENERIC_SESSION_PATH_COMMAND",
    "CUDA_LOADING_EXEC", "CUDA_LOADING_QUERY", "CUDA_LOADING_POLICY",
}


def _inventory_message(value):
    """Decode only the terminal grammar, also used for a negative response."""
    if not isinstance(value, str):
        return {}
    head, _, rest = value.partition(" ")
    name = head.removesuffix(":")
    if name in _INVENTORY_CODES:
        return {"native_code": name}
    import re
    match = re.fullmatch(r"GENERIC_CUDA_(-?[0-9]+)", head)
    if not match:
        return {}
    try:
        code = int(match.group(1))
    except ValueError:
        return {}
    if not -(1 << 31) <= code < (1 << 31) or not code:
        return {}
    detail = {"code": code, "native_code": f"GENERIC_CUDA_{code}"}
    call = rest.partition(" ")[0].removeprefix("call=")
    if call in _INVENTORY_CALLS:
        detail["call"] = call
    return detail


def _inventory_fault(event, worker, sequence):
    if not isinstance(event, dict):
        return {}
    code, call, phase = (event.get(key) for key in ("code", "call", "phase"))
    if (type(code) is not int or not -(1 << 31) <= code < (1 << 31) or not code
            or not isinstance(call, str) or call not in _INVENTORY_CALLS):
        return {}
    # Activation happens before native_fault::reset binds a rank and ordinal.
    # In that one case identity comes from the per-worker directory.
    if (sequence == 0 and call in _POOL_ACTIVATION_CALLS and phase == "preparing"
            and event.get("rank") is None and event.get("device") is None
            and str(event.get("source", "")).endswith("/generic_pool.rs")):
        phase = "pool-activation"
    elif event.get("rank") != worker.rank or event.get("device") != worker.device:
        return {}
    detail = {"code": code, "native_code": f"GENERIC_CUDA_{code}", "call": call}
    if isinstance(phase, str) and (phase in _INVENTORY_PHASES or phase == "pool-activation"):
        detail["phase"] = phase
    return detail


def _inventory_log(worker, sequence, offset):
    """Read the failed job's bytes only, before temporary files are retired."""
    fallback = {}
    try:
        with (worker.root / "worker.log").open("rb") as stream:
            end = os.fstat(stream.fileno()).st_size
            stream.seek(offset)
            while stream.tell() < end:
                line = stream.readline(end - stream.tell())
                if not line:
                    break
                _, marker, payload = line.partition(b"MGBFS_NATIVE_ERROR ")
                if not marker and (b": error while loading shared libraries: " in line
                                   or b": symbol lookup error: " in line):
                    fallback = dict(native_code="NATIVE_DYNAMIC_LINK_FAILURE", source="dynamic_loader")
                try:
                    event = json.loads(payload if marker else line)
                except (ValueError, RecursionError):
                    continue
                if marker:
                    detail = _inventory_fault(event, worker, sequence)
                    if detail:
                        return dict(detail, source="worker_log")
                elif isinstance(event, dict) and event.get("status") == "ERROR":
                    detail = _inventory_message(event.get("error"))
                    if detail:
                        fallback = dict(detail, source="terminal_log")
    except OSError:
        pass
    return fallback


def _inventory_failure(worker, job, reason):
    sequence = job.sequence if job is not None else worker.sequence
    exit_code = worker.process.poll()
    row = dict(rank=worker.rank, device=worker.device, sequence=sequence,
               reason=reason, exit_code=exit_code, source="process")
    if exit_code is not None and exit_code < 0:
        row["signal"] = -exit_code
    if job is not None:
        if isinstance(job.response, dict) and job.response.get("ok") is False:
            row.update(_inventory_message(job.response.get("error")), source="response")
        try:
            phase = job.phase()
        except (OSError, RuntimeError, ValueError, AttributeError, RecursionError):
            phase = None
        if (phase and phase.get("rank") == worker.rank and phase.get("device") == worker.device):
            name = phase.get("phase")
            if isinstance(name, str) and name in _INVENTORY_PHASES:
                row["phase"] = name
            detail = _inventory_fault(phase.get("native_error"), worker, sequence)
            if detail:
                row.update(detail, source="phase")
                return row
    if job is not None or sequence == 0:
        row.update(_inventory_log(worker, sequence, job.log_offset if job is not None else 0))
    return row


def _inventory_error(failure, rows):
    error = RuntimeError(f"{failure}: {json.dumps(rows, sort_keys=True)}")
    error.inventory_failures = rows
    return error


def resident_inventory(workers, env, seconds, *, failure="GENERIC_SESSION_INVENTORY_FAILED", deadline=None):
    """One submission per worker. A stalled rank must not mask a failed peer."""
    bounded = deadline is not None
    if not bounded:
        deadline = time.monotonic() + seconds
    jobs = []
    for worker in workers:
        if bounded and time.monotonic() >= deadline:
            if not jobs:
                raise ProfileBudgetExpired("AUTOTUNE_STARTUP_DEADLINE")
            raise subprocess.TimeoutExpired("generic resident job", seconds)
        try:
            jobs.append(worker.submit("inventory", [], env))
        except RuntimeError as error:
            if str(error) != "GENERIC_SESSION_FAILED_NO_RESTART" or worker.process.poll() is None:
                raise
            raise _inventory_error(failure, [_inventory_failure(worker, None, "EXIT_BEFORE_SUBMIT")]) from None

    pending = list(jobs)
    while pending:
        waiting, failures = [], []
        for job in pending:
            reason = None
            try:
                status = job.poll()
            except (ValueError, OSError, RecursionError):
                reason = "UNREADABLE_RESPONSE"
            except RuntimeError as error:
                if str(error) not in ("GENERIC_SESSION_RESPONSE_IDENTITY", "GENERIC_SESSION_RESPONSE_INVALID"):
                    raise
                reason = str(error)
            else:
                if status is None:
                    waiting.append(job)
                elif status:
                    reason = "EXIT_WITHOUT_RESPONSE" if job.response is None else "NEGATIVE_RESPONSE"
                elif (type(job.response["result"].get("device")) is not int
                      or job.response["result"]["device"] != job.worker.device):
                    reason = "INVENTORY_DEVICE_MISMATCH"
                elif job.worker.process.poll() is not None:
                    reason = "EXIT_AFTER_RESPONSE"
            if reason:
                failures.append(_inventory_failure(job.worker, job, reason))
        if failures:
            raise _inventory_error(failure, failures)
        if waiting:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                # Preserve TimeoutExpired for API and resident retirement
                # handlers. The original cause carries the structured data.
                error = subprocess.TimeoutExpired("generic resident job", seconds)
                error.inventory_failures = [_inventory_failure(job.worker, job, "TIMEOUT") for job in waiting]
                raise error
            time.sleep(min(_JOB_POLL_SECONDS, remaining))
        pending = waiting
    return [job.response["result"] for job in jobs]


def _control_end(seconds):
 # Stamp before resolving workers or reading the inventory. profile_timeout
 # can shorten the transport's RPC deadline, never extend its caller's.
 return time.monotonic()+profile_timeout(seconds)


def _control_group(pool, command, requests, env, end, error):
 """Submit a single collective control phase and use one shared deadline.

 A completed capacity rejection is reusable only after all peers reply.
 An unfinished group can still access the caller's temporary files. Retire
 that generation before returning a timeout to the selector.
 """
 jobs=[]
 started=time.monotonic()
 try:
  for worker,args in requests:
   if time.monotonic()>=end:
    if not jobs:raise ProfileBudgetExpired('AUTOTUNE_STARTUP_DEADLINE')
    raise subprocess.TimeoutExpired('generic resident job',end-started)
   jobs.append(worker.submit(command,args,env))
  refusal=None
  for job in jobs:
   if job.wait(max(0.,end-time.monotonic())):
    if command=='release-memory':raise RuntimeError(error)
    if not _expected_plan_rejection(job):raise RuntimeError(error+' '+repr(job.response))
    if refusal is None:refusal=job.response
 except subprocess.TimeoutExpired:
  _invalidate_generation(pool,pool.generation,tuple(pool.workers),deadline=end)
  raise
 if refusal is not None:
  raise NativeGraphAdmissionError(error+' '+repr(refusal),refusal['error'])
 ensure_time(end,time.monotonic())
 return jobs


class Pool:
 def __init__(self,kind='generic',owner=None):
  self.kind=kind;self.owner=owner;self.active_kind='generic';self.special=None
  self.temporary=tempfile.TemporaryDirectory(prefix='mgbfs-generic-session-',dir=os.environ.get('MGBFS_GENERIC_SESSION_LOG_ROOT'))
  self.root=Path(self.temporary.name);self.visible_counts={};self.workers=[];self.identity=None;self.generation=0;self.poisoned=False
  self.nearest=None;self.nearest_identity=None;self.nearest_active=False
  self.control_times=ControlTimes()
 def release_traversal_memory(self):
  if not self.workers:return
  _control_group(self,'release-memory',((w,[]) for w in self.workers),{},
                 _control_end(startup_timeout()),'RESIDENT_MEMORY_HANDOFF_FAILED')
 def release_nearest_memory(self):
  if not self.nearest_active:return
  if self.nearest.process.poll() is not None:
   self.close_nearest()
   return
  try:
   end=_control_end(startup_timeout())
   job=self.nearest.submit('release-memory',[],{})
   if job.wait(max(0.,end-time.monotonic())):
    raise RuntimeError('RESIDENT_PATH_MEMORY_HANDOFF_FAILED '+repr(job.response))
  except BaseException:
   self.close_nearest()
   raise
  self.nearest_active=False
 def release_memory(self):
  self.release_nearest_memory()
  self.release_traversal_memory()
 def select_nearest(self,native,env,device):
  from .autotune import _dependency_identity,_stat_identity
  from .native_assets import DRIVER_ENV_KEYS
  dependency=_dependency_identity(str(native),env)
  stamps=tuple((entry[0],entry[1],_stat_identity(entry[1])) for entry in (dependency or {}).get('resolved_dependencies',[]))
  startup_keys=(*DRIVER_ENV_KEYS,'CUDA_MODULE_LOADING','CUDA_MODULE_DATA_LOADING',
                'MGBFS_CUDART_LIBRARY','MGBFS_CUDA_LIB_DIR')
  identity=(_stat_identity(native),stamps,str(native),device,tuple((key,env.get(key)) for key in startup_keys))
  if identity!=self.nearest_identity:self.close_nearest()
  if not self.nearest_active:
   # Keep traversal ranks and certified communicators parked after giving up
   # their buffers. Their identity and all-rank certification are unchanged.
   self.release_traversal_memory()
   if self.special is not None:self.special.release_memory()
   if self.nearest is None:
    directory=Path(tempfile.mkdtemp(prefix='nearest-',dir=self.root))
    self.nearest=Worker(native,env,0,device,directory/'0','path-nearest')
    self.nearest_identity=identity
   self.nearest_active=True
  return self.nearest
 def close_nearest(self):
  worker=self.nearest
  self.nearest=None;self.nearest_identity=None;self.nearest_active=False
  if worker is not None:worker.close()
 def activate(self):
  root=self.owner or self
  if root.active_kind!=self.kind:
   previous=root if root.active_kind=='generic' else root.special
   if previous is not None:previous.release_memory()
   root.active_kind=self.kind
 def prepare_family(self,env):
  family='segmented' if env.get('MGBFS_EXPERIMENTAL_SEGMENTED24')=='1' else 'legacy'
  if self.identity is not None and self.identity[4]!=family:self.close_workers()
 @staticmethod
 def worker_identity(native,devices,env):
  from .autotune import _dependency_identity,_stat_identity
  from .native_assets import DRIVER_ENV_KEYS
  dependency=_dependency_identity(str(native),env)
  stamps=tuple((x[0],x[1],_stat_identity(x[1])) for x in (dependency or {}).get('resolved_dependencies',[]))
  # A legacy communicator lacks segmented all-rank commit certification.
  # Retire that worker generation on family changes; both segmented memory
  # backends share a family and continue reusing a healthy group.
  comm_family='segmented' if env.get('MGBFS_EXPERIMENTAL_SEGMENTED24')=='1' else 'legacy'
  startup=tuple((key,env.get(key)) for key in (*DRIVER_ENV_KEYS,'CUDA_MODULE_LOADING','CUDA_MODULE_DATA_LOADING'))
  return (_stat_identity(native),stamps,str(native),tuple(devices),comm_family,startup,tuple(sorted((k,v) for k,v in env.items() if k.startswith('NCCL_'))))
 def select(self,native,devices,env):
  if self.poisoned:raise RuntimeError('GENERIC_SESSION_FAILED_GROUP_NO_RESTART')
  self.activate()
  self.release_nearest_memory()
  key=self.worker_identity(native,devices,env)
  if key==self.identity and any(w.process.poll() is not None or _job_failed(w.job) for w in self.workers):raise RuntimeError('GENERIC_SESSION_FAILED_GROUP_NO_RESTART')
  if key!=self.identity:
   self.close_workers();root=self.root/str(self.generation);root.mkdir();self.generation+=1
   try:
    for rank,device in enumerate(devices):self.workers.append(Worker(native,env,rank,device,root/str(rank),self.kind))
    self.identity=key
   except BaseException:self.close_workers();raise
 def inventory(self,native,devices,env,seconds):
  end=_control_end(seconds)
  with profile_budget(end):
   self.select(native,devices,env)
  # Do not charge process creation to an already resident RPC.
  warmed=all(getattr(w,'sequence',0)>0 for w in self.workers)
  started=time.monotonic()
  try:
   rows=resident_inventory(self.workers,env,ensure_time(end,started),deadline=end)
  except subprocess.TimeoutExpired:
   _invalidate_generation(self,self.generation,tuple(self.workers),deadline=end)
   raise
  finished=time.monotonic()
  if warmed:self.control_times.observe('inventory',finished-started)
  ensure_time(end,finished)
  return rows
 def close_workers(self):
  self.control_times=ControlTimes()
  for worker in self.workers:(worker.root/'shutdown').touch()
  for worker in self.workers:worker.close()
  self.workers=[];self.identity=None
 def close(self):
  if self.special is not None:self.special.close()
  self.close_nearest();self.close_workers();self.temporary.cleanup()

def invalidate_launch_group(selection,deadline=None,*,recover_preseed=False):
 """Retire every worker when a native job or its receipt invalidates the group."""
 if selection is None:return []
 pool,generation,workers,_,_=selection
 return _invalidate_generation(pool,generation,workers,deadline=deadline,recover_preseed=recover_preseed)

def _invalidate_generation(pool,generation,workers,*,deadline=None,recover_preseed=False):
 if pool is not _active or generation!=pool.generation or tuple(pool.workers)!=workers:return []
 pool.poisoned=True
 getattr(pool,'communication_profiles',{}).clear()
 # A native job can write its error response while the worker remains alive.
 # Tear down OS processes under one group deadline, including responded ranks.
 from .launch import _stop_rank_jobs
 for worker in workers:
  try:(worker.root/'shutdown').touch()
  except OSError:pass
 try:
  processes=[worker.process for worker in workers]
  if deadline is None:
   survivors=_stop_rank_jobs(processes)
  else:
   survivors=_stop_rank_jobs(processes,deadline=deadline)
  if recover_preseed and not survivors:
   survivors=[process.pid for process in processes if process.poll() is None]
  if not survivors:
   pool.close_workers()
   # A known allocation refusal preceded seeding. The failed generation
   # stays retired, and the caller may start a new exact plan.
   if recover_preseed:pool.poisoned=False
  return survivors
 except Exception as error:
  print('GENERIC_SESSION_POISON_CLEANUP_FAILED '+str(error),flush=True)
  return [worker.process.pid for worker in workers if worker.process.poll() is None]

@contextlib.contextmanager
def nearest_receipt_generation(*, distributed):
 """Retire the local workers that supplied an invalid nearest result."""
 from .path_search import _NativeNearestReceiptError
 pool=_active
 if pool is None:
  yield
  return
 generation=pool.generation
 workers=tuple(pool.workers) if distributed else ()
 worker=None if distributed else pool.nearest
 try:yield
 except _NativeNearestReceiptError:
  if workers:
   _invalidate_generation(pool,generation,workers)
  elif worker is not None and pool is _active and worker is pool.nearest:
   try:pool.close_nearest()
   except Exception as error:print('GENERIC_SESSION_POISON_CLEANUP_FAILED '+str(error),flush=True)
  raise

@contextlib.contextmanager
def persistent_graph_workers():
 global _active
 if _active is not None:raise RuntimeError('GENERIC_SESSION_NESTED')
 pool=Pool();_active=pool
 try:yield pool
 finally:_active=None;pool.close()

def resident_nearest(native,env,device,query,deadline):
 """Run one native nearest job through the dedicated session rank."""
 if _active is None:return None
 worker=_active.select_nearest(native,env,device)
 if deadline is not None and time.perf_counter()>=deadline:
  return dict(status='INCOMPLETE',stop_reason='TIME_LIMIT',d_min=None,target_index=None,generator_ids=[])
 timed_out=False
 try:
  job=worker.submit('graph-path-nearest',[str(query)],env)
  try:
   remaining=None if deadline is None else max(0.0,deadline-time.perf_counter())
   status=job.wait(remaining)
  except (subprocess.TimeoutExpired, KeyboardInterrupt) as stopped:
   timed_out=isinstance(stopped,subprocess.TimeoutExpired)
   job.request_cancel()
   try:
    status=job.wait(_NEAREST_CANCEL_GRACE_SECONDS)
   except subprocess.TimeoutExpired:
    job.kill()
    _active.close_nearest()
    return dict(status='INCOMPLETE',stop_reason='TIME_LIMIT' if timed_out else 'CANCELLED',
                d_min=None,target_index=None,generator_ids=[])
  if status:raise RuntimeError('RESIDENT_PATH_SEARCH_FAILED '+repr(job.response))
  result=job.response['result']
 except BaseException:
  _active.close_nearest()
  raise
 if timed_out and result.get('status')=='INCOMPLETE' and result.get('stop_reason')=='CANCELLED':
  result=dict(result,stop_reason='TIME_LIMIT')
 return result

def negotiate_sorted_plans(requested,probe):
 """Use the same two native pricing rounds for sessions and remote ranks."""
 automatic=requested is None or requested=='auto'
 try:
  initial=probe('initial','auto' if automatic else str(requested))
 except RuntimeError as error:
  if automatic and 'CLI_GRAPH_BATCH' in str(error):
   raise RuntimeError('SORTED_AUTO_BATCH_REQUIRES_MATCHING_NATIVE_RUNTIME') from error
  raise
 widths=[part['plan']['batch'] for part in initial]
 if not automatic and any(width!=int(requested) for width in widths):
  raise RuntimeError('REQUESTED_BATCH_EXCEEDS_SORTED_ADMISSION')
 # Every smaller width fits the chosen capacity. Reprice the common width
 # to recover all additional feasible history on less constrained ranks.
 common=min(widths)
 parts=probe('matched',str(common))
 if len(parts)!=len(initial) or any(part['plan']['batch']!=common for part in parts):
  raise RuntimeError('LOCAL_SORTED_BATCH_CONSENSUS')
 return parts


def query(command,env,seconds,kwargs):
 if _active is None or len(command)<5 or command[1] not in ('graph-info','graph-plan'):return None
 end=_control_end(seconds)
 selected=command[3]
 if command[1]=='graph-plan':selected=','.join(str(x['device']) for x in json.loads(Path(selected).read_text()))
 if selected=='auto':
  key=(str(command[0]),env.get('CUDA_VISIBLE_DEVICES'),env.get('CUDA_DEVICE_ORDER'))
  if key not in _active.visible_counts:
   raw=subprocess.check_output([command[0],'graph-count'],env=env,text=True,timeout=ensure_time(end,time.monotonic()));_active.visible_counts[key]=int(raw.strip())
  devices=list(range(_active.visible_counts[key]))
 else:devices=[int(v) for v in selected.split(',')]
 inventory=_active.inventory(command[0],devices,env,ensure_time(end,time.monotonic()))
 ensure_time(end,time.monotonic())
 if env.get('MGBFS_GENERIC_HISTORY')=='sorted':
  capacity=command[5] if len(command)>5 else 'auto'
  def local_probe(stage,target):
   requests=((w,[command[2],str(device),str(len(devices)),command[4],capacity,target])
             for w,device in zip(_active.workers,devices))
   jobs=_control_group(_active,'graph-local-plan',requests,env,end,'GENERIC_SESSION_LOCAL_PLAN_FAILED')
   return [job.response['result'] for job in jobs]
  parts=negotiate_sorted_plans(command[6] if len(command)>6 else None,local_probe)
  for i,local in enumerate(parts):
   inventory[i]['free_bytes']=local['free_bytes'];inventory[i]['local_sorted_plan']=local['plan']
 with tempfile.TemporaryDirectory(prefix='mgbfs-live-inventory-') as d:
  path=Path(d)/'inventory.json';path.write_text(json.dumps(inventory))
  requests=[(_active.workers[0],[command[2],str(path),*command[4:]])]
  job,=_control_group(_active,'graph-plan',requests,env,end,'GENERIC_SESSION_PLAN_FAILED')
  return subprocess.CompletedProcess(command,0,json.dumps(job.response['result']), '')

def launch_group_selection(native,devices,env):
 if _active is None:return None
 _active.select(native,devices,env)
 return (_active,_active.generation,tuple(_active.workers),str(native),tuple(devices))

def resident_path_inventory(native, devices, env, seconds):
 """Inspect an existing segmented path group without creating or replacing it."""
 pool=_active
 if (pool is None or pool.active_kind!='generic' or pool.nearest_active
     or pool.poisoned or not pool.workers or len(pool.workers)!=len(devices)):
  return None
 # The public path request does not carry the internal family flag until
 # run_graph normalizes it. Only use observations from the same generation.
 segmented=dict(env,MGBFS_EXPERIMENTAL_SEGMENTED24='1')
 if pool.identity!=pool.worker_identity(native,devices,segmented):return None
 return pool.inventory(native,devices,segmented,seconds)


def owner_pilot_selection(native, devices, env, inventory, *, warmed=True):
 """Pin an idle group with uniform communicator state, without replacing it."""
 pool=_active
 if (pool is None or pool.poisoned or pool.active_kind!='generic' or pool.nearest_active
     or len(inventory)!=len(devices) or not devices
     or any(row.get('device')!=device or row.get('nccl_warmed') is not warmed
            for row,device in zip(inventory,devices))
     or pool.identity!=pool.worker_identity(native,devices,env)):
  return None
 workers=tuple(pool.workers)
 if len(workers)!=len(devices) or any(worker.process.poll() is not None
     or (worker.job is not None and (worker.job.poll() is None or _job_failed(worker.job))) for worker in workers):
  return None
 return (pool,pool.generation,workers,str(native),tuple(devices))

def owner_control_seconds(selection):
 """Most recent full inventory response on the exact selected generation."""
 pool=selection[0]
 times=getattr(pool,'control_times',None)
 if times is None or pool is not _active or selection[1]!=pool.generation:
  return None
 return times.inventory

def read_owner_pilot_inventory(selection, env, deadline, *, release_storage=False):
 """Read the pinned generation without renewing the lease during handoffs."""
 pool,generation,workers,_,_=selection
 if (_active is not pool or generation!=pool.generation or workers!=tuple(pool.workers)
     or getattr(pool,'poisoned',False)):
  raise RuntimeError('OWNER_LAYOUT_RESIDENT_GENERATION_CHANGED')
 timing=getattr(pool,'control_times',None)
 if timing is None:
  timing=ControlTimes()
  pool.control_times=timing
 timing.admit(deadline,time.monotonic(),release=release_storage)
 try:
  if release_storage:
   started=time.monotonic()
   jobs=[]
   for worker in workers:
    if time.monotonic()>=deadline:
     if not jobs:raise ProfileBudgetExpired('AUTOTUNE_STARTUP_DEADLINE')
     raise subprocess.TimeoutExpired('generic resident job',deadline-started)
    jobs.append(worker.submit('release-memory',[],env))
   while jobs:
    pending=[]
    for job in jobs:
     status=job.poll()
     if status is None:pending.append(job)
     elif status:raise RuntimeError('OWNER_LAYOUT_RESIDENT_INVENTORY_FAILED')
    jobs=pending
    if jobs:
     left=deadline-time.monotonic()
     if left<=0:raise subprocess.TimeoutExpired('generic resident job',deadline-started)
     time.sleep(min(_JOB_POLL_SECONDS,left))
   timing.observe('release',time.monotonic()-started)
  # A completed release leaves the group healthy if no inventory fits.
  started=time.monotonic()
  timing.admit(deadline,started)
  rows=resident_inventory(workers,env,deadline-started,deadline=deadline,
                          failure='OWNER_LAYOUT_RESIDENT_INVENTORY_FAILED')
  now=time.monotonic()
  timing.observe('inventory',now-started)
  ensure_time(deadline,now)
  return rows
 except ProfileBudgetExpired:
  # This signal is raised only before submission or after every reply.
  raise
 except BaseException as error:
  survivors=invalidate_launch_group(selection,deadline)
  if not isinstance(error,Exception):raise
  failure=RuntimeError('OWNER_LAYOUT_RESIDENT_INVENTORY_UNHEALTHY pids='+repr(survivors))
  if hasattr(error,'inventory_failures'):failure.inventory_failures=error.inventory_failures
  raise failure from error

def launch(command,env,log,devices,*,_selection=None):
 if _active is None:
  if _selection is not None:raise RuntimeError('GENERIC_LAUNCH_GROUP_SELECTION_CHANGED')
  return subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
 if _selection is None:_active.select(command[0],devices,env)
 elif _selection!=(_active,_active.generation,tuple(_active.workers),str(command[0]),tuple(devices)):raise RuntimeError('GENERIC_LAUNCH_GROUP_SELECTION_CHANGED')
 elif any(w.process.poll() is not None for w in _active.workers):raise RuntimeError('GENERIC_SESSION_FAILED_GROUP_NO_RESTART')
 return _submit_rank(int(command[4]),'graph-rank',command[2:],env,log)

def launch_csr(command,env,log,devices,*,selection):
 """Submit CSR to the exact worker group selected before the first rank."""
 if (_active is None or selection!=(_active,_active.generation,tuple(_active.workers),str(command[0]),tuple(devices))):
  raise RuntimeError('GENERIC_LAUNCH_GROUP_SELECTION_CHANGED')
 if any(worker.process.poll() is not None for worker in _active.workers):
  raise RuntimeError('GENERIC_SESSION_FAILED_GROUP_NO_RESTART')
 return _submit_rank(int(command[3]),'csr-rank',command[2:],env,log)

def _submit_rank(rank,command,args,env,log):
 worker=_active.workers[rank];offset=(worker.root/'worker.log').stat().st_size
 job=worker.submit(command,args,env);job.receipt_log=log;job.log_offset=offset
 log.write(json.dumps({'resident_pid':job.pid,'sequence':job.sequence,'worker_log':str(job.worker.root/'worker.log')})+'\n');log.flush()
 return job

def launch_specialized(command,env,log,devices):
 if _active is None:return subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
 if env.get('MGBFS_TRANSPORT_BACKEND')=='NCCL_LSA':
  _active.release_memory()
  if _active.special is not None:_active.special.release_memory()
  return subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
 pool=_active;pool.select(command[0],devices,env);rank=int(env['RANK']);worker=pool.workers[rank];offset=(worker.root/'worker.log').stat().st_size
 job_env=dict(env)
 if command[-1]=='--search-only':job_env.update(MGBFS_SEARCH_ONLY='1',MGBFS_BENCH_SKIP_ARCHIVE='1',MGBFS_ARCHIVE_STREAM='0')
 else:job_env.pop('MGBFS_SEARCH_ONLY',None)
 job=worker.submit('bench',['resident-bench',*command[3:8]],job_env);job.receipt_log=log;job.log_offset=offset
 log.write(json.dumps({'resident_pid':job.pid,'sequence':job.sequence})+'\n');log.flush();return job


def _admission_transaction_key(pool,graph,native,env,devices,capacity,shards,batch):
 from .autotune import _configuration_digest,_stat_identity
 return (pool.generation,pool.identity,str(native),_stat_identity(native),graph.to_json(),None if devices is None else tuple(devices),capacity,shards,batch,_configuration_digest(env),tuple((w.process.pid,w.sequence) for w in pool.workers))

def remember_launch_admission(graph,native,env,devices,capacity,shards,batch,admission):
 if _active is None or not getattr(_active,'workers',[]):return
 if admission.get('plan',{}).get('batch')!=batch:return
 import copy
 key=_admission_transaction_key(_active,graph,native,env,devices,capacity,shards,batch)
 _active.launch_admission=(key,copy.deepcopy(admission))

def take_launch_admission(graph,native,env,devices,capacity,shards,batch):
 if _active is None:return None
 ticket=getattr(_active,'launch_admission',None);_active.launch_admission=None
 if ticket is None:return None
 saved,admission=ticket
 # Selection checks native/dependency identity and all-rank health; it does
 # not query memory or submit a native job. Any job/release consumes the epoch.
 _active.select(native,admission['devices'],env)
 if saved!=_admission_transaction_key(_active,graph,native,env,devices,capacity,shards,batch):return None
 return admission


def owned_resource_admission(graph,native,env,geometry):
 """Use physically parked raw buffers; fresh private workspaces check VRAM natively."""
 if _active is None or not getattr(_active,'workers',[]):return None
 plan=geometry.get('plan',{})
 if plan.get('history_algorithm')!='HASH':return None
 devices=geometry.get('devices',[]);plans=geometry.get('rank_plans') or [plan]*len(devices)
 if len(plans)!=len(devices):return None
 _active.select(native,devices,env)
 if len(_active.workers)!=len(plans):return None
 for worker,expected in zip(_active.workers,plans):
  job=worker.job
  if job is None or job.poll()!=0 or (job.response or {}).get('ok') is not True:return None
  cache=job.response.get('cache',{})
  sync_count=1+expected.get('shards',1)
  if cache.get('cached_streams',0)<sync_count or cache.get('cached_events',0)<sync_count:return None
  if cache.get('owned_raw_complete') is not True or cache.get('owned_raw_plan')!=expected or cache.get('owned_raw_generator')!=env.get('MGBFS_GENERIC_GENERATOR','cuda'):return None
 import copy
 admitted=copy.deepcopy(geometry);admitted.update(graph_digest=graph.digest(),owned_resource_admission=True,admission_scope='physically owned exact raw extents and healthy rank group; private workspace headroom revalidated natively before allocation')
 return admitted
