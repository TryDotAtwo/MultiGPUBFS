"""Single-host native launch. CPU control never generates or deduplicates states."""
import hashlib,json,os,secrets,shutil,socket,subprocess,tempfile,time,signal
from pathlib import Path
from .process_control import PilotWallDeadline, check_graph_admission, query as native_query, run as native_run
from .graph_definition import _normalize_graph
from .host_memory import (HISTORY_TMPFS_CGROUP_ENV, HISTORY_TMPFS_ENV, HISTORY_TMPFS_GROUPS_ENV,
                          STATE_ARCHIVE_DISK_ENV, archive_finalization_reserve, cold_history_inventory,
                          local_tmpfs_refusal, parse_archive_disk_budget)
from .memory_admission import (
 BITMAP_AFFINE_ABI, BITMAP_AFFINE_INTERVAL_ABI, BITMAP_AFFINE_INTERVAL_LAYOUT_ABI, BITMAP_AFFINE_LAYOUT_ABI, BITMAP_AFFINE_CYCLIC_LAYOUT_ABI,
 DENSE_AFFINE_ENV, DENSE_AFFINE_LAYOUT_ENV, DENSE_AFFINE_PROGRAM_ENV, check_affine_generation_request,
 BITMAP_BINARY_MATRIX_ABI, BITMAP_BINARY_MATRIX_WIDE_ABI, BITMAP_MIXED_INTERVAL_ABI, BITMAP_MIXED_INTERVAL_COLOR_ABI,
 BITMAP_MIXED_INTERVAL_GENERATION_V2_ABI,
 BITMAP_MULTISET_INTERVAL_ABI, BITMAP_OWNER_LAYOUT_ENV,
 BITMAP_RELATIVE_ADJACENT_ABI, BITMAP_WEIGHTED_ADJACENT_ABI, BITMAP_WEIGHTED_INTERVAL_ABI, BITMAP_WEIGHTED_ORDINAL_ABI,
 BITMAP_WEIGHTED_GENERATION_ABI,
 BITMAP_WEIGHTED_ROTATION_ARCHIVE_ABI,
 COLD_HISTORY_TMPFS_ABI, COLD_HISTORY_TMPFS_ARCHIVE_ABI, COLD_HISTORY_TMPFS_CGROUP_ABI, COLD_HISTORY_TMPFS_GROUPS_ABI,
 DENSE_COLOR_BITS_ENV, DENSE_GROUPED_COLOR_ABI, MIXED_INTERVAL_ENV, MIXED_INTERVAL_GENERATION_ENV,
 WEIGHTED_INTERVAL_ENV, WEIGHTED_ORDINAL_ENV, WEIGHTED_ROTATION_ENV, WEIGHTED_ROTATION_MULTISET_ENV,
 BitmapOwnerLayout, TraversalOutput,
 WIDE_SENDER_FILTER_AUTO_ABI, WIDE_SENDER_FILTER_ENV,
 bitmap_owner_interval_kind, bitmap_owner_interval_suffix, bitmap_pack4_bits, bounded_hash_available,
 mixed_interval_generation_version,
 require_bitmap_owner_interval_capability, weighted_generation_requested, weighted_interval_action, weighted_rotation_admitted,
 weighted_rotation_max_degree,
)
from .native_distribution import native_runtime

_LEGACY_ARENA_CAPACITY = 0x7fff_fffe
_LEGACY_ROLLING_CAPACITY = (0xffff_ffff - 3) // 3
_PATH_COMPACT = 'MGBFS_GENERIC_PATH_COMPACT'
_PATH_SEGMENTED_NEAREST = 'MGBFS_SEGMENT_NEAREST_V1'
_PATH_SEGMENTED_WINDOW = 'MGBFS_SEGMENT_WINDOW_V1'
_SEGMENTED_NEAREST_CAPABILITY = 'graph_path_segmented_nearest_v1'
_PACKET_ADDR = 'MGBFS_SEGMENT_PACKET_CONTROL_ADDR'
_PACKET_BIND = 'MGBFS_SEGMENT_PACKET_BIND_ADDR'
_PACKET_RING = 'MGBFS_SEGMENT_PACKET_RING_SLOTS'
_PACKET_RX = 'MGBFS_SEGMENT_PACKET_RX_SLOTS'
_PACKET_ENV = (_PACKET_ADDR,_PACKET_BIND,_PACKET_RING,_PACKET_RX)
_MAXMEMORY_QUEUE_ROWS = 2048
_RANK_MEMORY_REFUSALS = frozenset((
 'SEGMENTED_BATCH_ROUTE_ADMISSION', 'SEGMENTED_LANE_ADMISSION_FAILED', 'BITMAP_DOMAIN_NO_VRAM',
 'DENSE_BITMAP_NO_VRAM', 'DENSE_BITMAP_PARENT_NO_VRAM',
))
_COLD_HISTORY_ENV = ('MGBFS_SEGMENT_HISTORY_DIRECTORY', 'MGBFS_SEGMENT_HISTORY_RAM_BYTES',
                     'MGBFS_SEGMENT_HISTORY_DISK_BYTES')
_COLD_HISTORY_RANK_BUDGET = '_MGBFS_EXACT_HISTORY_RANK_BUDGET_CAPABLE'
_PROFILE_SOFT_DEADLINE_ENV = 'MGBFS_PROFILE_SOFT_DEADLINE_MS'

def _pin_segmented_owner_weights(admission, weights):
 if (not 2<=len(weights)<=128 or len(weights)!=len(admission['rank_plans'])
     or any(type(weight) is not int or not 0<weight<1<<64 for weight in weights)):
  raise ValueError('SEGMENTED_OWNER_PIN_WEIGHTS')
 total=sum(weights)
 domain=1<<32
 cuts=[0]
 prefix=0
 for index,weight in enumerate(weights):
  prefix+=weight
  nominal=(prefix*domain+total-1)//total
  cuts.append(min(domain-len(weights)+index+1,max(cuts[-1]+1,nominal)))
 return dict(admission,owner_cuts=cuts,segmented_owner_weights=weights)


def _rank_launch_config(admission, digest, *, bitmap=False, depth=None, path_targets=None,
                        path_bidirectional=False, path_window=None, path_max_depth=None, save_all_states=False,
                        hash_row_ceiling=None):
 if admission['graph_digest']!=digest:raise RuntimeError('GRAPH_ADMISSION_IDENTITY')
 config=dict(admission)
 if bitmap:
  # The admission planner returns hash cut points. Bitmap uses the
  # exact rank partition and cannot use those cuts.
  config['owner_cuts']=None
 if depth is not None:config['profile_max_layers']=depth
 if hash_row_ceiling is not None:
  if (not bitmap or not depth or save_all_states or path_targets is not None or path_window is not None
      or type(hash_row_ceiling) is not int or not 0 < hash_row_ceiling < 1 << 64):
   raise ValueError('HASH_FOOTPRINT_REQUIRES_BITMAP_COUNT_PILOT')
  config['profile_hash_row_ceiling']=hash_row_ceiling
 if path_targets is not None:config.update(path_targets=path_targets,path_bidirectional=path_bidirectional)
 if path_window is not None:config['path_window']=path_window
 if path_max_depth is not None:config['path_max_depth']=path_max_depth
 if save_all_states:config['save_all_states']=True
 if save_all_states and not bitmap and path_targets is None and depth is None:
  from .capacity_recovery import bind_archive_checkpoint
  bind_archive_checkpoint(config)
 return config

def _check_weighted_bitmap_owner_receipt(report, admitted_ends, *, action, admitted_rotation=None,
                                         require_generation=False):
 from .execution_selection import _weighted_interval_geometry
 ranks=report.get('segment_memory_by_rank')
 domain=ranks[0].get('bitmap_domain') if isinstance(ranks,list) and ranks and isinstance(ranks[0],dict) else None
 if admitted_ends:domain=admitted_ends[-1]
 geometry=_weighted_interval_geometry(report,domain)
 if (geometry is None or geometry['action']!=action
     or admitted_ends is not None and geometry['ends']!=admitted_ends
     or admitted_rotation is not None and geometry.get('rotation')!=admitted_rotation):
  raise RuntimeError('BITMAP_OWNER_WEIGHTED_INTERVAL_RECEIPT_MISMATCH')
 if require_generation and (len(ranks)!=2 or any(
     type(rank.get('bitmap_weighted_generation_version')) is not int
     or rank['bitmap_weighted_generation_version']!=1
     or rank.get('generation_parent_format')!='dense-local-rank-u64' for rank in ranks
 )):
  raise RuntimeError('BITMAP_WEIGHTED_GENERATION_RECEIPT_MISMATCH')

def _with_packet_job_token(config,env):
 plan=config['plan']
 if config.get('path_targets') is not None and any(
     env.get(key)=='1' for key in (_PATH_COMPACT,_PATH_SEGMENTED_NEAREST,_PATH_SEGMENTED_WINDOW)):
  if (plan.get('compact_transport') is not True or plan.get('compact_packet_slots')!=3
      or plan.get('compact_receive_slots')!=3 or plan['world']<2 or not env.get(_PACKET_ADDR)):
   raise RuntimeError('NATIVE_PATH_COMPACT_PLAN_MISMATCH')
 uses_packets=plan.get('compact_transport') or env.get('MGBFS_EXPERIMENTAL_SEGMENTED24')=='1'
 if uses_packets and _PACKET_ADDR in env and plan['world']>1:
  # The communicator may be parked and reused by a later launch.
  return dict(config,packet_job_token=secrets.token_hex(16))
 return config

def _normalize_memory_backend(name):
 # Keep the previous spelling as an alias for existing clients and receipts;
 # it is no longer the width of the local index.
 if name in ('segmented','segmented32','segmented24'):
  return 'segmented24'
 if name in ('legacy','permutation_bitmap'):
  return name
 raise ValueError('INVALID_MEMORY_BACKEND')

def _normalize_segment_strategy(name):
 if name not in ('atomic','warp','batch'):raise ValueError('INVALID_SEGMENT_STRATEGY')
 return name

def _apply_memory_preset(env,backend,preset):
 if preset not in ('balanced','max_capacity'):raise ValueError('INVALID_MEMORY_PRESET')
 selected=dict(env,MGBFS_MEMORY_PRESET=preset)
 if preset=='max_capacity':
  if backend not in ('segmented24','permutation_bitmap'):raise ValueError('MEMORY_PRESET_UNSUPPORTED_FOR_LEGACY')
  # Keep the conservative values without treating them as user constraints.
  # The scoped markers survive nested pilot launches, but do not modify
  # os.environ or change the user's explicit geometry.
  # The larger window still uses one bounded producer tile and one TX/RX
  # pair. Pack4 keeps their footprint small even on the heavy S13 layers.
  pack4_packets = (backend=='permutation_bitmap'
                   and env.get('MGBFS_SEGMENT_PACK4')=='1'
                   and 'MGBFS_SEGMENT_PACKET_CONTROL_ADDR' in env)
  queue_default = '32768' if pack4_packets else str(_MAXMEMORY_QUEUE_ROWS)
  for key,value,marker in (
   ('MGBFS_SEGMENT_OWNER_LANES','1','_MGBFS_PRESET_IMPLICIT_LANES'),
   ('MGBFS_SEGMENT_QUEUE_CAP',queue_default,'_MGBFS_PRESET_IMPLICIT_QUEUE')):
   if key not in selected:
    selected[key]=value;selected[marker]='1'
  layout_key,layout_value=('MGBFS_SEGMENT_COMPACT_POS','1') if backend=='segmented24' else ('MGBFS_BITMAP_BANKS','2')
  if layout_key not in selected:
   selected[layout_key]=layout_value;selected['_MGBFS_PRESET_IMPLICIT_LAYOUT']='1'
 else:
  # Private settings supplied by the user remain explicit; defaults do not
  # contaminate a later balanced job in a persistent Python process.
  pass
 return selected

# Cache only successful capability queries. The key follows the executable
# identity and loader search path, so replacing a binary or library path
# cannot silently reuse a capability learned from a different installation.
_memory_backend_capabilities={}
def _native_key_info(native,env):
 resolved=shutil.which(native) or native
 st=os.stat(resolved)
 # A wheel may update its CUDA library without changing the executable or
 # loader path. Never reuse capabilities from different dependency bytes.
 # In persistent mode the resolver checks file stamps and caches the digest.
 from .autotune import _dependency_identity
 dependency=_dependency_identity(str(resolved),env)
 dependency_key=None if dependency is None else (
  dependency.get('cuda_library_sha256'),
  tuple(tuple(item) for item in dependency.get('resolved_dependencies',())))
 loader=tuple(env.get(k,'') for k in ('LD_LIBRARY_PATH','LD_PRELOAD','LD_AUDIT'))
 test_options=tuple(env.get(k,'') for k in ('MGBFS_SEGMENT_TEST_BATCH','MGBFS_SEGMENT_TEST_BATCH_ABI_MISSING'))
 identity=(str(Path(resolved).resolve()),st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,loader,test_options,dependency_key)
 if dependency is not None and identity in _memory_backend_capabilities:return _memory_backend_capabilities[identity]
 result=native_query([str(native),'key-info'],env=env,capture_output=True,text=True)
 try: info=json.loads(result.stdout)
 except (TypeError,ValueError):info={}
 if result.returncode or not isinstance(info,dict) or info.get('schema')!=1:return {}
 if dependency is not None:
  if len(_memory_backend_capabilities)>=64:_memory_backend_capabilities.clear()
  _memory_backend_capabilities[identity]=info
 return info

def _require_memory_backend(native,env,backend):
 key_name={'segmented24':'segmented24_v1','permutation_bitmap':'permutation_bitmap_v1'}[backend]
 info=_native_key_info(native,env)
 if info.get(key_name) is not True or info.get('segmented32_v2') is not True or info.get('segmented_memory_presets_v1') is not True:
  raise RuntimeError('NATIVE_MEMORY_BACKEND_UNAVAILABLE: '+backend+' requires a matching native executable and CUDA library built from the segmented backend source')
 return info

def _compact_path_capability(bidirectional):
 return 'graph_path_compact_bidirectional_v1' if bidirectional else 'graph_path_compact_forward_v1'


def _segmented_nearest_capability(bidirectional):
 return 'graph_path_segmented_nearest_bidirectional_v1' if bidirectional else _SEGMENTED_NEAREST_CAPABILITY


def _segmented_window_capability(bidirectional):
 return 'graph_path_segmented_window_bidirectional_v1' if bidirectional else 'graph_path_segmented_window_v1'


def _supports_segmented_path(info,bidirectional,*,window=False):
 return (info.get(_segmented_nearest_capability(bidirectional)) is True
         and (not window or info.get(_segmented_window_capability(bidirectional)) is True))


def _require_segmented_path_capabilities(info,bidirectional,*,window=False):
 mode='SEGMENTED_WINDOW' if window else 'SEGMENTED_NEAREST'
 if not _supports_segmented_path(info,bidirectional,window=window):
  raise RuntimeError(f'NATIVE_PATH_{mode}_UNAVAILABLE: rebuild the native executable and CUDA library')


def _require_segmented_nearest_world(world):
 if world is not None and world<2:
  raise ValueError('NATIVE_PATH_SEGMENTED_NEAREST_REQUIRES_MULTIPLE_GPUS')


def _window_shards(env):
 if env.get(_PATH_SEGMENTED_WINDOW) != '1':
  return 1
 text=env.get('MGBFS_SEGMENT_WINDOW_SHARDS','1')
 if not text.isascii() or not text.isdecimal() or len(text)>4 or not 1<=int(text)<=4096:
  raise ValueError('INVALID_NATIVE_SEGMENTED_WINDOW_SHARDS')
 return int(text)


def _fresh_loopback_packet_address():
 with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as probe:
  probe.bind(('127.0.0.1',0))
  return f'127.0.0.1:{probe.getsockname()[1]}'


def _compact_path_env(native,env,world,bidirectional,*,external):
 if world<2:raise ValueError('NATIVE_PATH_COMPACT_REQUIRES_MULTIPLE_GPUS')
 address=env.get(_PACKET_ADDR)
 if external and not address:raise ValueError('NATIVE_PATH_COMPACT_REQUIRES_EXTERNAL_PACKET_ADDR')
 if address=='':raise ValueError('NATIVE_PATH_COMPACT_PACKET_ADDR')
 info=_native_key_info(native,env)
 if env.get(_PATH_SEGMENTED_WINDOW)=='1' or env.get(_PATH_SEGMENTED_NEAREST)=='1':
  _require_segmented_path_capabilities(info,bidirectional,window=env.get(_PATH_SEGMENTED_WINDOW)=='1')
 elif info.get(_compact_path_capability(bidirectional)) is not True:
  raise RuntimeError('NATIVE_PATH_COMPACT_UNAVAILABLE: rebuild the native executable and CUDA library')
 if address is None:address=_fresh_loopback_packet_address()
 return dict(env,**{_PACKET_ADDR:address,_PACKET_RING:'3',_PACKET_RX:'3'})

def _check_memory_backend_receipt(report,backend):
 expected={'segmented24':'EXPERIMENTAL_SEGMENTED24','permutation_bitmap':'EXPERIMENTAL_PERMUTATION_BITMAP'}.get(backend)
 if expected is not None and report.get('backend')!=expected:
  raise RuntimeError('NATIVE_MEMORY_BACKEND_RECEIPT_MISMATCH: expected '+expected+', got '+str(report.get('backend')))

def _check_affine_delta_receipt(report, environment, generators):
 # An explicit native request may bypass automatic pilot selection entirely.
 from .memory_admission import (AFFINE_BINARY_DELTA_GENERATION, AFFINE_SPARSE_DELTA_GENERATION,
                                coordinate_generation_program)
 active,other=AFFINE_BINARY_DELTA_GENERATION,AFFINE_SPARSE_DELTA_GENERATION
 if environment.get(other.environment)=='1':active,other=other,active
 ranks=report.get('segment_memory_by_rank')
 if (not isinstance(ranks,list) or not ranks or type(report.get('world')) is not int
     or len(ranks)!=report['world'] or not all(isinstance(rank,dict) for rank in ranks)):
  raise RuntimeError('BITMAP_AFFINE_DELTA_RECEIPT_MISMATCH')
 proof=ranks[0].get('bitmap_affine_coordinates')
 expected=coordinate_generation_program(active,proof)
 def encoded(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)
 program,coordinates=encoded(expected),encoded(proof)
 if (expected is None or expected['original_generators']!=generators or any(
     encoded(rank.get('bitmap_affine_coordinates'))!=coordinates
     or encoded(rank.get(active.receipt_field))!=program or rank.get(other.receipt_field) is not None
     or type(rank.get('product_route_generators')) is not int or rank['product_route_generators']!=generators
     for rank in ranks)):
  raise RuntimeError('BITMAP_AFFINE_DELTA_RECEIPT_MISMATCH')


def _check_affine_matrix_receipt(graph, ranks, adapter, environment, capabilities, *, deadline=None):
 # Matrix AffineRank is a physical coordinate codec, independent of whether
 # generation materializes a state or sends a direct destination rank.
 from .matrix_native_bridge import _certificate, compile_matrix_structural_bridge
 from .affine_coordinates import AffineBudgetExceeded, compile_matrix_coordinates
 def check_time():
  if deadline is not None and time.monotonic() >= deadline:
   raise AffineBudgetExceeded("AFFINE_COMPILE_DEADLINE")
 check_time()
 def encoded(value):
  return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False)
 if adapter=='matrix-structural':
  bridge=compile_matrix_structural_bridge(graph,capabilities,deadline=deadline)
  if bridge is None:raise RuntimeError('BITMAP_AFFINE_MATRIX_CERTIFICATE_UNAVAILABLE')
  expected=bridge.certificate()
  codec='matrix-structural-affine-v1'
 elif adapter in ('matrix-residue','matrix-residue-span','matrix-quadratic'):
  from .matrix_residue import compile_matrix_residue,compile_quadratic_projection
  coordinates=(compile_quadratic_projection(graph,deadline=deadline,
               unit_steps=capabilities.get("bitmap_quadratic_unit_steps_v1") is True)
               if adapter=='matrix-quadratic'
               else compile_matrix_residue(graph,span=adapter=='matrix-residue-span',deadline=deadline))
  if coordinates is None:raise RuntimeError('BITMAP_MATRIX_RESIDUE_CERTIFICATE_UNAVAILABLE')
  expected=coordinates.certificate()
  codec=adapter+'-v1'
 else:
  coordinates=compile_matrix_coordinates(graph,precompress=False,deadline=deadline)
  if coordinates is None:raise RuntimeError('BITMAP_AFFINE_MATRIX_CERTIFICATE_UNAVAILABLE')
  expected=json.loads(encoded(_certificate(coordinates)))
  codec='affine-coordinates-v1'
 request=environment.get(DENSE_AFFINE_LAYOUT_ENV,'0')
 if request not in ('','0'):
  if adapter not in ('matrix','matrix-structural'):raise RuntimeError('BITMAP_AFFINE_LAYOUT_REQUIRES_CANONICAL_MATRIX')
  from .physical_coordinates import certify_affine_basis, native_layout_certificate
  value=json.loads(request)
  if not isinstance(value,dict) or (value.get('schema')==3)!=(environment.get(MIXED_INTERVAL_ENV)=='1'):
   raise RuntimeError('BITMAP_AFFINE_LAYOUT_OWNER_GEOMETRY')
  try:
   world=len(ranks) if isinstance(ranks,list) else 0
   if adapter=='matrix-structural':
    from .memory_admission import _structural_layout_certificate
    _,expected=_structural_layout_certificate(bridge,value,world,deadline=deadline)
   else:
    changed=certify_affine_basis(coordinates,value['transform'],deadline=deadline)
    expected=native_layout_certificate(expected,changed,value,world)
  except AffineBudgetExceeded:
   raise
  except ValueError as error:
   raise RuntimeError('BITMAP_AFFINE_LAYOUT_CANONICAL_BINDING') from error
  codec='affine-layout-v1'
 certificate=encoded(expected)
 if (not isinstance(ranks,list) or not ranks or any(
     not isinstance(rank,dict) or rank.get('bitmap_coordinate_codec')!=codec
     or encoded(rank.get('bitmap_affine_coordinates'))!=certificate
     or rank.get('bitmap_domain')!=expected['domain'] for rank in ranks)):
  raise RuntimeError('BITMAP_AFFINE_MATRIX_RECEIPT_MISMATCH')
 check_time()

def _receipt(output,digest):
 report=json.loads((output/'report.json').read_text(encoding='utf-8'))
 if report['graph_digest']!=digest:raise RuntimeError('GRAPH_RECEIPT_IDENTITY_MISMATCH')
 if report['status'] not in ('COMPLETE','INCOMPLETE'):raise RuntimeError('GRAPH_RECEIPT_STATUS')
 if hashlib.sha256((output/'states.json').read_bytes()).hexdigest()!=report['states_sha256']:raise RuntimeError('GRAPH_RECEIPT_CHECKSUM')
 return report

def _job_phase(job,output,rank,phase_path=None):
 if hasattr(job,'phase'):return job.phase()
 path=Path(output)/f'rank-{rank}.phase.json' if phase_path is None else phase_path
 try:
  from .metadata_io import read_json
  value=read_json(path)
 except ValueError:return None
 if not isinstance(value,dict) or value.get('schema')!=1 or value.get('pid')!=job.pid:return None
 if not isinstance(value.get('entered'),dict) or not isinstance(value.get('phase'),str):return None
 return value

def _pilot_rank_phases(jobs,output,devices,spawned_unix):
 """Diagnostic only: a child phase file cannot establish a group checkpoint."""
 rows=[]
 for rank,(job,device,spawned) in enumerate(zip(jobs,devices,spawned_unix)):
  row={'rank':rank,'phase':None}
  rows.append(row)
  try:phase=_job_phase(job,output,rank)
  except OSError:continue
  if phase is None or phase.get('rank')!=rank or phase.get('device')!=device:continue
  row['phase']=phase['phase'][:80]
  depth=phase.get('last_completed_layer')
  if type(depth) is int and 0<=depth<1<<64:row['last_reported_completed_depth']=depth
  observed=time.time()
  for event,field in (('bfs','bfs_ready_seconds'),('retiring','retiring_seconds')):
   stamp=phase['entered'].get(event)
   if type(stamp) in (int,float) and spawned<=stamp<=observed:row[field]=stamp-spawned
 return rows


def _phase_failures(phases):
 failures=[]
 for rank,phase in enumerate(phases):
  error=phase.get('native_error') if isinstance(phase,dict) else None
  if isinstance(error,dict) and type(error.get('code')) is int and error['code']!=0:failures.append((rank,1))
 return failures

def _native_log_faults(jobs,output,cursors):
 """Watch the separate native log even if writing the phase file fails.

 Each cursor begins at this job's offset in a resident worker, so an old
 fault cannot contaminate a later job. Read bounded increments only.
 """
 failures=[]
 for rank,job in enumerate(jobs):
  worker=getattr(job,'worker',None)
  path=worker.root/'worker.log' if worker is not None else Path(output)/f'rank-{rank}.log'
  offset,tail=cursors.get(rank,(getattr(job,'log_offset',0),b''))
  try:
   with path.open('rb') as stream:
    stream.seek(offset);chunk=stream.read(65536);offset=stream.tell()
  except OSError:
   continue
  pieces=(tail+chunk).split(b'\n');cursors[rank]=(offset,pieces.pop()[-8192:])
  for line in pieces:
   marker=b'MGBFS_NATIVE_ERROR ';pos=line.find(marker)
   if pos<0:continue
   try:fault=json.loads(line[pos+len(marker):])
   except (ValueError,UnicodeDecodeError):fault={'message':line[pos:][-4096:].decode('utf-8','replace')}
   failures.append((rank,fault))
 return failures


def _raise_native_rank_failure(failed,faults):
 from .process_control import NativeGraphAdmissionError

 if faults:
  message='NATIVE_DISTRIBUTED_RANK_FAILED '+repr(failed)+'; native_fault='+repr(faults)
  codes={str(fault.get('message') or '').partition(' error=')[2].partition(' ')[0]
         for _,fault in faults if fault.get('phase')=='segmented-host-memory'}
  if len(codes)==1 and all(fault.get('phase')=='segmented-host-memory' for _,fault in faults):
   code=codes.pop()
   if code in _RANK_MEMORY_REFUSALS:
    raise NativeGraphAdmissionError(message,code)
  raise RuntimeError(message)
 raise RuntimeError('NATIVE_DISTRIBUTED_RANK_FAILED '+repr(failed))

def _stop_rank_jobs(jobs,grace=10.0,kill_grace=5.0,*,deadline=None):
 """Terminate a failed group concurrently under shared teardown deadlines."""
 for job in jobs:
  if job.poll() is None:
   try:job.terminate()
   except ProcessLookupError:pass
 # Bounded trials have already had their cooperative window. Do not
 # grant a fresh grace interval after that lease has expired.
 term_end=time.monotonic()+grace if deadline is None else time.monotonic()
 for job in jobs:
  if job.poll() is None:
   try:job.wait(timeout=max(0.0,term_end-time.monotonic()))
   except subprocess.TimeoutExpired:pass
 for job in jobs:
  if job.poll() is None:
   try:job.kill()
   except ProcessLookupError:pass
 if deadline is None:deadline=time.monotonic()+kill_grace
 for job in jobs:
  if job.poll() is None:
   try:job.wait(timeout=max(0.0,deadline-time.monotonic()))
   except subprocess.TimeoutExpired:pass
 return [getattr(job,'pid',None) for job in jobs if job.poll() is None]

from .work_limits import normalize, wire, remaining as remaining_work, phase_expired


def _rank_environment(env,devices,rank,phase_path):
 return dict(env,RANK=str(rank),WORLD_SIZE=str(len(devices)),LOCAL_RANK=str(devices[rank]),
             MGBFS_JOB_PHASE_PATH=str(phase_path))


def _rank_stage_expired(phase,wall_now,max_seconds,setup_expired):
 # Detached CSR readiness votes change the current phase name. Its top-level
 # milestones remain in entered even while a readiness vote is in progress.
 entered={} if phase is None else phase['entered']
 for stage in ('retiring','bfs'):
  if stage in entered:
   return phase_expired({'phase':stage,'entered':entered},wall_now,max_seconds)
 return setup_expired


# Environmental rejections from TmpfsHistory::certify only. Bad manifests,
# mixed storage, runtime guard failures and I/O errors remain fatal.
_TMPFS_CONFIG_REFUSALS = frozenset((
 'EXACT_HISTORY_TMPFS_LIMIT', 'EXACT_HISTORY_TMPFS_CGROUP', 'EXACT_HISTORY_TMPFS_SWAP',
 'EXACT_HISTORY_TMPFS_PAGE_SIZE', 'EXACT_HISTORY_TMPFS_PAGE_POLICY',
 'EXACT_HISTORY_TMPFS_REQUIRED', 'EXACT_HISTORY_TMPFS_DIRECTORY',
 'EXACT_HISTORY_TMPFS_MOUNT', 'EXACT_HISTORY_TMPFS_LOCAL_GROUP',
))


def _tmpfs_configuration_refusal(jobs,output,devices,selection,bootstrap,deadline):
 """Certify a local pre-seed rejection even if another rank was ready."""
 from .metadata_io import read_json

 world=len(devices)
 if not world or len(jobs)!=world:return None
 votes=bootstrap.with_name(bootstrap.name+'.segmented-host')
 try:
  code=expected=None
  for rank in range(world):
   vote=read_json(votes/f'configuration-rank-{rank}.json')
   if (not isinstance(vote,dict) or vote.get('schema')!=1 or vote.get('world')!=world
       or vote.get('phase')!='configuration' or vote.get('rank')!=rank or 'error' not in vote):return None
   detail=vote['error']
   if detail is None:continue
   if detail not in _TMPFS_CONFIG_REFUSALS or code is not None and code!=detail:return None
   if code is None:
    code=detail
    expected=f'SEGMENTED_HOST_FAILURE phase=configuration rank={rank} error={code}'
  if code is None:return None
  # The log may precede exit. Never extend a pilot deadline or infer a vote
  # from a sibling terminated by the supervisor.
  if _failed_host_group(jobs,output,devices,selection,'segmented-host-configuration',expected,
                        time.monotonic() if deadline is None else deadline,time.monotonic):
   return code
 except (OSError,ValueError,RuntimeError,TypeError,AttributeError):
  pass
 return None


def _path_memory_agreement(jobs,output,devices,selection,bootstrap,code,deadline):
 """Verify this launch's pre-seed vote and failed job on every local path rank."""
 from .metadata_io import read_json
 from .path_capacity import DRAINED_PATH_CODES

 world=len(devices)
 if code not in DRAINED_PATH_CODES or world<2 or len(jobs)!=world:return False
 try:
  # HostAgreement reports the first failing rank to *all* peers. Inspect
  # their original votes as well, so a simultaneous different fault is fatal.
  votes=bootstrap.with_name(bootstrap.name+'.segmented-host')
  expected=None
  for rank in range(world):
   vote=read_json(votes/f'memory-rank-{rank}.json')
   if (not isinstance(vote,dict) or vote.get('schema')!=1 or vote.get('world')!=world
       or vote.get('phase')!='memory' or vote.get('rank')!=rank or 'error' not in vote):return False
   detail=vote['error']
   if not isinstance(detail,str) or detail.partition(' ')[0]!=code:return False
   if rank==0:expected=f'SEGMENTED_HOST_FAILURE phase=memory rank=0 error={detail}'

  # The log can precede the phase checkpoint and the resident response.
  # Never turn a killed sibling into a vote. Share one short grace period.
  until=time.perf_counter()+2
  if deadline is not None:until=min(until,deadline)
  return _failed_host_group(jobs,output,devices,selection,'segmented-host-memory',expected,until,time.perf_counter)
 except (OSError,ValueError,RuntimeError,TypeError,AttributeError):
  return False


def _failed_host_group(jobs,output,devices,selection,stage,expected,until,clock):
 """Require a clean exit and the exact host vote in every rank's first and last fault."""
 from . import generic_session

 world=len(devices)
 try:
  if selection is not None:
   pool,generation,workers,_,ordered=selection
   if (pool is not generic_session._active or pool.generation!=generation or pool.poisoned
       or tuple(pool.workers)!=workers or len(workers)!=world or ordered!=tuple(devices)
       or any(w.job is not job or job.worker is not w or w.process.pid!=job.pid
              for w,job in zip(workers,jobs))):return False
  while (any(job.poll() is None for job in jobs)
         or (selection is not None and any(w.process.poll() is None for w in workers))):
   left=until-clock()
   if left<=0:return False
   time.sleep(min(.002,left))
  if selection is not None and any(w.process.poll()!=1 for w in workers):return False
  if any((output/name).exists() for name in ('path.json','report.json','states.json')):return False
  for rank,(job,device) in enumerate(zip(jobs,devices)):
   if job.returncode!=1:return False
   phase=_job_phase(job,output,rank) or {}
   fault=phase.get('native_error')
   entered=phase.get('entered',{})
   if (phase.get('rank')!=rank or phase.get('device')!=device
       or phase.get('sequence')!=('' if selection is None else str(job.sequence))
       or phase.get('phase') not in (stage,'failed')
       or stage not in entered or any(s in entered for s in ('bfs','retiring','done'))
       or phase.get('layer') is not None or phase.get('last_completed_layer') is not None
       or phase.get('native_secondary_error_count')!=0 or not isinstance(fault,dict)
       or fault!=phase.get('native_last_error') or fault.get('kind')!='host'
       or fault.get('call')!='host-agreement' or fault.get('phase')!=stage
       or fault.get('rank')!=rank or fault.get('device')!=device or fault.get('code')!=-1
       or fault.get('layer') is not None or fault.get('last_completed_layer') is not None
       or fault.get('message')!=expected):return False
   if selection is not None and (not job.response or job.response.get('ok') is not False
                                 or job.response.get('error')!=expected):return False
   # Even an unfinished receipt or CSR prevents a replay.
   folder=output/f'rank-{rank}'
   if folder.is_symlink() or any(folder.iterdir()):return False
  return True
 except (OSError,ValueError,RuntimeError,TypeError,AttributeError):
  return False  # Preserve the original launch failure and invalidate as usual.


def _supervise_rank_jobs(jobs,output,started,max_seconds,*,deadline=None,deadline_error=None,
                         cancel_at=None,phase_files=None,setup_timeout=None,path_admission=False,
                         pilot_window=None,pilot_devices=()):
 """Wait for one local rank group, including resident jobs with a cancel signal."""
 def read_phases():
  return [_job_phase(job,output,rank,None if phase_files is None else phase_files[rank])
          for rank,job in enumerate(jobs)]

 next_phase_check=0.;log_cursors={};cancel_requested=False
 while any(job.poll() is None for job in jobs):
  failed=[(rank,job.returncode) for rank,job in enumerate(jobs) if job.poll() not in (None,0)]
  if failed:_raise_native_rank_failure(failed,_native_log_faults(jobs,output,log_cursors))
  now=time.monotonic()
  if deadline is not None and now>=deadline:raise deadline_error()
  if now>=next_phase_check:
   log_faults=_native_log_faults(jobs,output,log_cursors)
   if log_faults:_raise_native_rank_failure([(rank,1) for rank,_ in log_faults],log_faults)
   phases=read_phases()
   failed=_phase_failures(phases)
   if failed and path_admission:
    # A phase checkpoint can race the preceding log read.
    _raise_native_rank_failure(failed,[(r,phases[r]['native_error']) for r,_ in failed])
   if failed:raise RuntimeError('NATIVE_DISTRIBUTED_RANK_FAILED '+repr(failed))
   if setup_timeout is None:
    timed_out=any(phase_expired(phase,time.time(),max_seconds) for phase in phases if phase is not None)
    timed_out=timed_out or (not all(phases) and now-started>(max_seconds or 0)+1200)
   else:
    wall_now=time.time()
    timed_out=any(_rank_stage_expired(phase,wall_now,max_seconds,now-started>setup_timeout)
                  for job,phase in zip(jobs,phases) if job.poll() is None)
   if timed_out:raise RuntimeError('DISTRIBUTED_COMPLETION_TIMEOUT: worker state remains in rank logs; no restart')
   next_phase_check=now+.05
   if pilot_window is not None and not cancel_requested:
    pilot_window.observe_progress(phases,pilot_devices)
    cancel_at=min(cancel_at,pilot_window.cancel_at)
  # Polling cadence affects wakeup cost only. A shorter lease or a
  # measured collective stop is an earlier wakeup, not an admission veto.
  now=time.monotonic()
  if deadline is not None and now>=deadline:raise deadline_error()
  if cancel_at is not None and not cancel_requested and now>=cancel_at:
   if pilot_window is not None:pilot_window.sent_at=now
   for job in jobs:
    if job.poll() is None:job.request_cancel()
   cancel_requested=True
   if all(job.poll() is not None for job in jobs):break
  delay=.002
  if deadline is not None:delay=min(delay,deadline-now)
  if cancel_at is not None and not cancel_requested:delay=min(delay,cancel_at-now)
  time.sleep(max(0.,delay))
 failed=[(rank,job.returncode) for rank,job in enumerate(jobs) if job.returncode]
 if failed:_raise_native_rank_failure(failed,_native_log_faults(jobs,output,log_cursors))
 phases=read_phases()
 failed=_phase_failures(phases)
 if failed:raise RuntimeError('NATIVE_DISTRIBUTED_RANK_FAILED '+repr(failed))
 if setup_timeout is not None:
  failed=[(rank,1) for rank,phase in enumerate(phases) if phase is None or 'retiring' not in phase['entered']]
  if failed:raise RuntimeError('NATIVE_DISTRIBUTED_RANK_PHASE_MISSING '+repr(failed))
 return cancel_requested


def _capture_rank_failure(jobs,output,error,*,when):
 from .failure_evidence import preserve_native_failure
 capture=preserve_native_failure(jobs,output,error,when=when)
 if (when=='before_cleanup' and isinstance(error,RuntimeError)
     and str(error)!='AUTOTUNE_PILOT_WALL_DEADLINE'):
  error.args=(str(error)+'; evidence='+str(output/'failure-evidence'),)
 return capture


def launch_csr_workers(*,executable,executable_env,commands,devices,output,max_seconds,
                       packet_control_addr=None,phase_files=None,resident=False):
 """Launch local CSR ranks; callers validate rank reports separately.

 Each command contains the native arguments starting with 'csr-rank', ordered
 by rank. All ranks use the same manifest and a fresh attempt bootstrap path.
 The manifest owns the BFS limit, which must agree with max_seconds here. The
 launcher owns bounded setup and teardown, and creates a loopback packet
 endpoint for multi-rank jobs.
 """
 commands=tuple(tuple(map(str,command)) for command in commands)
 devices=tuple(devices)
 if not 1<=len(devices)<=128 or len(set(devices))!=len(devices) or len(commands)!=len(devices):
  raise ValueError('CSR_LOCAL_RANK_GEOMETRY')
 if any(len(command)!=6 or command[0]!='csr-rank' or command[2]!=str(rank)
        or command[1]!=commands[0][1] or command[4]!=commands[0][4]
        for rank,command in enumerate(commands)):
  raise ValueError('CSR_LOCAL_RANK_COMMANDS')
 output=Path(output)
 phase_files=tuple(map(Path,phase_files)) if phase_files is not None else tuple(
  output/f'rank-{rank}.phase.json' for rank in range(len(devices)))
 if len(phase_files)!=len(devices) or len(set(phase_files))!=len(devices):
  raise ValueError('CSR_LOCAL_RANK_PHASE_FILES')
 for path in phase_files:
  if path.exists():raise FileExistsError(path)
 max_seconds=normalize(max_seconds)
 env=dict(executable_env,MGBFS_EXPERIMENTAL_SEGMENTED24='1',MGBFS_SEGMENT_EXACT_EXCHANGE='1',
          MGBFS_SEGMENT_EXTERNAL_LINK='0',MGBFS_DENSE_LOCAL_DIRECT_RANK='0')
 if len(devices)==1:
  if packet_control_addr is not None:raise ValueError('CSR_SINGLE_GPU_PACKET_ADDRESS')
  for key in _PACKET_ENV:
   env.pop(key,None)
 else:
  address=_fresh_loopback_packet_address() if packet_control_addr is None else packet_control_addr
  host,_,port=address.rpartition(':')
  if host!='127.0.0.1' or not port.isascii() or not port.isdecimal() or not 0<int(port)<65536:
   raise ValueError('CSR_LOCAL_PACKET_ADDRESS')
  env.update({_PACKET_ADDR:address,_PACKET_BIND:address})
  env.setdefault(_PACKET_RING,'3')
  env.setdefault(_PACKET_RX,'3')
 jobs=[];logs=[];selection=None;started=time.monotonic()
 try:
  if resident:
   from .generic_session import launch_group_selection
   selection=launch_group_selection(str(executable),devices,env)
   if selection is None:raise RuntimeError('CSR_RESIDENT_SESSION_UNAVAILABLE')
  for rank,command in enumerate(commands):
   log=(output/f'rank-{rank}.log').open('x');logs.append(log)
   rank_env=_rank_environment(env,devices,rank,phase_files[rank])
   if resident:
    from .generic_session import launch_csr
    jobs.append(launch_csr([str(executable),*command],rank_env,log,devices,selection=selection))
   else:
    jobs.append(subprocess.Popen([str(executable),*command],
                env=rank_env,
                stdout=log,stderr=subprocess.STDOUT))
  _supervise_rank_jobs(jobs,output,started,max_seconds,
                       phase_files=None if resident else phase_files,setup_timeout=600)
 except BaseException as error:
  try:
   _capture_rank_failure(jobs,output,error,when='before_cleanup')
  finally:
   if selection is None:survivors=_stop_rank_jobs(jobs)
   else:
    from .generic_session import invalidate_launch_group
    survivors=invalidate_launch_group(selection)
   if survivors:error.args=(str(error)+'; DISTRIBUTED_TEARDOWN_INCOMPLETE pids='+repr(survivors),)
   _capture_rank_failure(jobs,output,error,when='after_cleanup')
  raise
 finally:
  for log in logs:log.close()
 return {'launch_wall_seconds':time.monotonic()-started,'rank_worker_pids':[job.pid for job in jobs],
         'csr_resident_workers':resident}


def run_graph(graph,output,*,device=None,devices=None,capacity=None,max_seconds=None,executable=None,shards=None,autotune=True,backend='auto',memory_backend=None,segment_rows=None,memory_preset='balanced',segment_strategy=None,peer_transport='auto',transport='auto',candidate_order='auto',bitmap_owner_page=None,bitmap_pack4=None,bitmap_frontier=None,bitmap_owner_layout:BitmapOwnerLayout|None=None,resident_alphabet8=None,queue_capacity=None,owner_lanes=None,save_all_states=False,_batch=None,_profile_layers=None,_native_env=None,_profile_options=None,_profile_deadline=None,_profile_isolated=False,_path_targets=None,_path_bidirectional=False,_path_window=None,_path_window_d_min=None,_path_max_depth=None,_path_deadline=None,_external_inventory=None,_external_admission=None,_external_profile_deadline=None,_external_recover_preseed=False,_external_attempt_token=None,_registry_recipe=None,_live_batch_retry=False,_resident_owner_pilot=None,_prepare_external_env=False,_prepare_execution_env=False,_owner_layout_plan=None,_segmented_owner_weights=None,_profile_soft_deadline=False,_profile_hash_row_ceiling=None,_profile_observations=None,_work_deadline=None):
 """Launch on all visible GPUs by default, or an explicit device/device list.

 Memory is admitted from actual free VRAM. With shards omitted, bounded
 GPU prefix measurements select a cached profile for substantial workloads.
 With WORLD_SIZE/RANK/LOCAL_RANK and MASTER_ADDR/MASTER_PORT it uses
 the external-rank network launcher; one process owns one local GPU.
 With storage unspecified, a requested capacity beyond the legacy index
 range selects segmented storage for generic traversal. A local automatic
 plan that reaches the legacy rolling index ceiling uses segmented storage
 when the native runtime supports it.
 bitmap_pack4 opts into the four-bit frontier for atomic permutation bitmap
 with a 64-bit word per state. Wider small-alphabet graphs use 1–3 bits
 per coordinate. None honors MGBFS_SEGMENT_PACK4.
 resident_alphabet8 selects exact byte labels for wide segmented permutations.
 """
 graph=_normalize_graph(graph)
 owner_suffix=bitmap_owner_interval_suffix(graph,bitmap_owner_layout)
 if device is not None and devices is not None:raise ValueError('DEVICE_SELECTION_CONFLICT')
 if device is not None:
  if type(device) is not int or device<0:raise ValueError('INVALID_DEVICE')
  devices=[device]
 if devices is not None and (not isinstance(devices,(list,tuple)) or not devices or any(type(v) is not int or v<0 for v in devices) or len(set(devices))!=len(devices)):raise ValueError('INVALID_DEVICES')
 max_seconds=normalize(max_seconds)
 if shards is not None and (type(shards) is not int or not 1<=shards<=4096):raise ValueError('INVALID_SHARDS')
 if type(autotune) is not bool:raise ValueError('INVALID_AUTOTUNE')
 if type(save_all_states) is not bool:raise TypeError('save_all_states must be a bool')
 if save_all_states and (_path_targets is not None or _prepare_external_env or _prepare_execution_env):
  raise ValueError('STATE_ARCHIVE_REQUIRES_PRODUCTION_TRAVERSAL')
 output_contract=TraversalOutput.requested(save_all_states)
 autotune=autotune and output_contract.allows_layer_count_pilots
 if bitmap_pack4 is not None and type(bitmap_pack4) is not bool:raise ValueError('BITMAP_PACK4_INVALID')
 if segment_rows is not None and (type(segment_rows) is not int or not 1<=segment_rows<=1<<32):raise ValueError('INVALID_SEGMENT_ROWS')
 if bitmap_owner_page is not None and (type(bitmap_owner_page) is not int or bitmap_owner_page<0 or bitmap_owner_page>1<<20 or (bitmap_owner_page and bitmap_owner_page&(bitmap_owner_page-1))):raise ValueError('INVALID_BITMAP_OWNER_PAGE')
 if backend not in ('auto','generic','shard_ab_hash','shard_ab_sort_merge'):raise ValueError('INVALID_BACKEND')
 external=os.environ.get('WORLD_SIZE','1')!='1'
 if _prepare_execution_env and (autotune or _path_targets is not None or _registry_recipe is not None):
  raise ValueError('INVALID_EXECUTION_PLAN_ENVIRONMENT')
 if _prepare_external_env and (not external or autotune or _path_targets is not None):
  raise ValueError('INVALID_EXTERNAL_TRIAL_ENVIRONMENT')
 strategy_source=_native_env if _native_env is not None else os.environ
 packed_affine=strategy_source.get('MGBFS_SEGMENT_AFFINE_PACKED') not in (None,'0')
 if packed_affine:
  if memory_backend not in (None,'segmented','segmented24','segmented32') or bitmap_frontier=='dense':
   raise ValueError('AFFINE_PACKED_REQUIRES_SEGMENTED_HASH')
  if _path_targets is not None:raise ValueError('AFFINE_PACKED_PATH_UNAVAILABLE')
  memory_backend='segmented24'
 cold_history=_COLD_HISTORY_ENV[0] in strategy_source
 tmpfs_history=HISTORY_TMPFS_ENV in strategy_source
 tmpfs_cgroup=HISTORY_TMPFS_CGROUP_ENV in strategy_source
 tmpfs_groups=HISTORY_TMPFS_GROUPS_ENV in strategy_source
 split_archive=tmpfs_history and save_all_states
 if tmpfs_cgroup and not tmpfs_history:
  raise ValueError('EXACT_HISTORY_TMPFS_CGROUP_REQUIRES_TMPFS')
 if tmpfs_groups and (not cold_history or not tmpfs_history or not tmpfs_cgroup):
  raise ValueError('EXACT_HISTORY_TMPFS_GROUPS_INVALID')
 if tmpfs_history and (not cold_history or split_archive and (external or tmpfs_groups or not tmpfs_cgroup)):
  raise ValueError('EXACT_HISTORY_TMPFS_REQUIRES_LAYER_COUNTS')
 if split_archive:
  archive_cap=parse_archive_disk_budget(strategy_source.get(STATE_ARCHIVE_DISK_ENV))
  if archive_cap is None:
   raise ValueError('EXACT_HISTORY_TMPFS_ARCHIVE_REQUIRES_DISK_BUDGET')
  if archive_cap<archive_finalization_reserve(graph.state_elements):
   raise ValueError('STATE_ARCHIVE_DISK_BUDGET: limit is below the finalization reserve')
 if cold_history:
  if (_path_targets is not None or backend not in ('auto','generic')
      or memory_backend is not None and _normalize_memory_backend(memory_backend)!='segmented24'
      or segment_strategy not in (None,'batch') or _PACKET_ADDR in strategy_source
      or strategy_source.get('MGBFS_SEGMENT_EXACT_EXCHANGE','1')!='1'
      or strategy_source.get('MGBFS_SEGMENT_STRATEGY','batch')!='batch'):
   raise ValueError('EXACT_HISTORY_REQUIRES_BATCH_EXACT_TRAVERSAL')
  memory_backend,segment_strategy='segmented24','batch'
 implicit_legacy=memory_backend is None and capacity is None
 requested_shards=shards
 frontier_format=strategy_source.get('MGBFS_BITMAP_FRONTIER','queue') if bitmap_frontier is None else bitmap_frontier
 if frontier_format not in ('queue','dense'):raise ValueError('BITMAP_FRONTIER_INVALID')
 if frontier_format=='dense':
  if memory_backend not in (None,'permutation_bitmap') or _path_targets is not None:
   raise ValueError('DENSE_BITMAP_REQUIRES_ATOMIC_BITMAP')
  memory_backend='permutation_bitmap'
 native_selection=None
 segmented_nearest=segmented_window=False
 requested_window=_path_window is not None and strategy_source.get(_PATH_SEGMENTED_WINDOW)=='1'
 requested_nearest=_path_window is None and strategy_source.get(_PATH_SEGMENTED_NEAREST)=='1'
 if _path_targets is not None and (requested_nearest or requested_window):
  if external:
   world=int(os.environ['WORLD_SIZE'])
  else:
   if devices is None:
    native_selection=native_runtime(executable)
    native,env=native_selection
    discovery_env=dict(_native_env if _native_env is not None else env)
    discovery_env.pop(_PATH_SEGMENTED_NEAREST,None)
    discovery_env.pop(_PATH_SEGMENTED_WINDOW,None)
    count=native_query([native,'graph-count'],env=discovery_env,capture_output=True,text=True)
    if count.returncode:raise RuntimeError('NATIVE_GPU_DISCOVERY_FAILED: '+count.stderr[-4000:])
    devices=list(range(int(count.stdout.strip())))
   world=len(devices)
  if requested_nearest:_require_segmented_nearest_world(world)
  segmented_nearest=requested_nearest
  if requested_window and world<2:raise ValueError('NATIVE_PATH_SEGMENTED_WINDOW_REQUIRES_MULTIPLE_GPUS')
  segmented_window=requested_window
 segmented_path=segmented_nearest or segmented_window
 path_admission=(segmented_path and not external and memory_preset=='maxmemory'
                 and capacity is None and _profile_layers is None)
 if segmented_path:
  if (memory_backend is not None and _normalize_memory_backend(memory_backend)!='segmented24'
      or segment_strategy not in (None,'batch') or bitmap_pack4 or resident_alphabet8
      or graph.generator_count>=0x7fff_ffff):
   raise ValueError('INVALID_NATIVE_SEGMENTED_PATH_LAUNCH')
  if strategy_source.get('MGBFS_NATIVE_DISTRIBUTED_NEAREST')=='0':
   raise ValueError('NATIVE_PATH_SEGMENTED_NEAREST_DISTRIBUTED_DISABLED')
  memory_backend,segment_strategy,bitmap_pack4,resident_alphabet8='segmented24','batch',False,False
 if _path_max_depth is not None and (
     not segmented_nearest or type(_path_max_depth) is not int or not 0<=_path_max_depth<=0xffff_ffff):
  raise ValueError('INVALID_NATIVE_PATH_MAX_DEPTH')
 if memory_backend is None:
  memory_backend='segmented24' if save_all_states else 'legacy'
  if (_path_targets is None and backend in ('auto','generic') and type(capacity) is int
      and capacity>_LEGACY_ROLLING_CAPACITY
      and (capacity>_LEGACY_ARENA_CAPACITY or graph.inverse_closed())):
   memory_backend='segmented24'
 memory_backend=_normalize_memory_backend(memory_backend)
 if save_all_states and (memory_backend=='legacy' or backend not in ('auto','generic')):
  raise ValueError('STATE_ARCHIVE_REQUIRES_SEGMENTED_BACKEND')
 if save_all_states:backend='generic'
 if resident_alphabet8 is not None and type(resident_alphabet8) is not bool:
  raise ValueError('INVALID_RESIDENT_ALPHABET8')
 if resident_alphabet8 and (memory_backend!='segmented24' or graph.action['kind']!='permutation'
                           or graph.state_elements<=24 or len(set(graph.start))>256):
  raise ValueError('RESIDENT_ALPHABET8_REQUIRES_WIDE_SEGMENTED_PERMUTATION')
 dictionary_requested = resident_alphabet8 and any(not 0<=value<=255 for value in graph.start)
 if queue_capacity is not None and (type(queue_capacity) is not int or not 1<=queue_capacity<=0xffffffff):
  raise ValueError('INVALID_SEGMENTED_QUEUE_CAPACITY')
 if owner_lanes is not None and (type(owner_lanes) is not int or not 1<=owner_lanes<=64):
  raise ValueError('INVALID_SEGMENTED_OWNER_LANES')
 if memory_backend=='legacy' and (queue_capacity is not None or owner_lanes is not None):
  raise ValueError('QUEUE_AND_OWNER_GEOMETRY_REQUIRES_SEGMENTED_BACKEND')
 if bitmap_owner_page and memory_backend!='permutation_bitmap':raise ValueError('BITMAP_OWNER_PAGE_REQUIRES_BITMAP')
 implicit_strategy=segment_strategy is None and 'MGBFS_SEGMENT_STRATEGY' not in strategy_source
 if segment_strategy is None:segment_strategy=strategy_source.get('MGBFS_SEGMENT_STRATEGY','atomic')
 segment_strategy=_normalize_segment_strategy(segment_strategy)
 if frontier_format=='dense' and (segment_strategy!='atomic' or segment_rows is not None):
  raise ValueError('DENSE_BITMAP_REQUIRES_ATOMIC_BITMAP_WITHOUT_SEGMENT_ROWS')
 packed=strategy_source.get('MGBFS_SEGMENT_PACK4','0')
 if bitmap_pack4 is not None:packed='1' if bitmap_pack4 else '0'
 if packed not in ('0','1'):raise ValueError('BITMAP_PACK4_INVALID')
 if packed=='1':
  if memory_backend!='permutation_bitmap':raise ValueError('BITMAP_PACK4_REQUIRES_BITMAP')
  if segment_strategy!='atomic':raise ValueError('BITMAP_PACK4_STRATEGY_UNSUPPORTED')
  if bitmap_pack4_bits(graph) is None:raise ValueError('BITMAP_PACK4_UNSUPPORTED_DEGREE')
  if frontier_format=='dense' and (graph.state_elements>16 or sorted(set(graph.start))!=list(range(len(set(graph.start))))):
   raise ValueError('DENSE_BITMAP_PACK4_REQUIRES_NIBBLE_ORDINALS')
 if memory_backend=='legacy' and segment_strategy!='atomic':raise ValueError('SEGMENT_STRATEGY_REQUIRES_SEGMENTED_BACKEND')
 if memory_preset=='maxmemory':memory_preset='max_capacity'
 if memory_preset not in ('balanced','max_capacity'):raise ValueError('INVALID_MEMORY_PRESET')
 binary_matrix_dense=False
 binary_matrix_wide=False
 affine_matrix_adapter=None
 if memory_backend=='permutation_bitmap':
  width_limit=64
  if graph.action['kind']=='matrix':
   from .permutation_coordinates import BINARY_MATRIX_RANK_MAX_WIDTH

   adapter=strategy_source.get(DENSE_AFFINE_ENV,'0')
   if adapter not in ('0','matrix','matrix-structural','matrix-residue','matrix-residue-span','matrix-quadratic'):
    raise ValueError('BITMAP_AFFINE_MATRIX_ADAPTER_MISMATCH')
   if adapter!='0':
    affine_matrix_adapter=adapter
    if frontier_format!='dense' or packed!='0':
     raise ValueError('BITMAP_AFFINE_REQUIRES_DENSE_EXACT_STATE_LAYOUT')
   else:
    binary_matrix_dense=(frontier_format=='dense' and packed=='0'
                         and strategy_source.get('MGBFS_DENSE_PRODUCT_RANK')=='1')
    if not binary_matrix_dense:raise ValueError('BITMAP_MATRIX_REQUIRES_BINARY_DENSE_RANK_ABI')
    binary_matrix_wide=graph.state_elements>64
   width_limit=BINARY_MATRIX_RANK_MAX_WIDTH
  elif graph.action['kind']!='permutation':raise ValueError('BITMAP_REQUIRES_PERMUTATION_ACTION')
  if not 1<=graph.state_elements<=width_limit:raise ValueError('BITMAP_UNSUPPORTED_DEGREE')
 if peer_transport not in ('auto','host','lsa'):raise ValueError('INVALID_PEER_TRANSPORT')
 if peer_transport=='lsa' and not backend.startswith('shard_ab_'):raise ValueError('LSA_REQUIRES_SPECIALIZED_BACKEND')
 if transport not in ('auto','full','parent'):raise ValueError('INVALID_TRANSPORT')
 if candidate_order not in ('auto','none','radix'):raise ValueError('INVALID_CANDIDATE_ORDER')
 if capacity is not None and (type(capacity) is not int or not 1<=capacity<=(0xffffffffffffffff if memory_backend in ('segmented24','permutation_bitmap') else _LEGACY_ARENA_CAPACITY)):raise ValueError('INVALID_CAPACITY')
 from .host_memory import admit
 host_memory=admit(graph,output=output) if not (external or _prepare_execution_env) else None
 native,native_env=native_selection or native_runtime(executable,devices=devices)
 if _native_env is not None:native_env=dict(_native_env)
 wide_filter_option=native_env.get(WIDE_SENDER_FILTER_ENV,'0')
 if wide_filter_option not in ('0','1','auto'):raise ValueError('SEGMENT_WIDE_SENDER_FILTER_OPTION')
 wide_sender_filter=wide_filter_option!='0'
 if wide_sender_filter and (memory_backend!='segmented24' or _path_targets is not None
                            or _PACKET_ADDR not in native_env or graph.action['kind']!='permutation'):
  raise ValueError('SEGMENT_WIDE_SENDER_FILTER_REQUIRES_COMPACT_I64_PERMUTATION_TRAVERSAL')
 mixed_interval=native_env.get(MIXED_INTERVAL_ENV)=='1'
 weighted_interval=native_env.get(WEIGHTED_INTERVAL_ENV)=='1'
 weighted_action=weighted_interval_action(native_env) if weighted_interval else None
 weighted_generation=weighted_generation_requested(native_env)
 if weighted_generation:
  if weighted_action!='mixed' or mixed_interval or memory_backend!='permutation_bitmap' or save_all_states or _path_targets is not None:
   raise ValueError('BITMAP_WEIGHTED_GENERATION_REQUIRES_TWO_RANK_MIXED_PUSH')
  explicit_world=int(os.environ['WORLD_SIZE']) if external else len(devices) if devices is not None else None
  if explicit_world is not None and explicit_world!=2:
   raise ValueError('BITMAP_WEIGHTED_GENERATION_REQUIRES_TWO_RANK_MIXED_PUSH')
  autotune=False
 rotation_multiset_option=native_env.get(WEIGHTED_ROTATION_MULTISET_ENV,'0')
 if rotation_multiset_option not in ('0','1'):
  raise ValueError('BITMAP_WEIGHTED_ROTATION_MULTISET_OPTION_INVALID')
 rotation_multiset=rotation_multiset_option=='1'
 if rotation_multiset and weighted_action!='rotation':
  raise ValueError('BITMAP_WEIGHTED_ROTATION_MULTISET_REQUIRES_WEIGHTED_ROTATION')
 if native_env.get(WEIGHTED_ROTATION_ENV)=='1' and (
     weighted_action!='rotation' or mixed_interval or native_env.get(WEIGHTED_ORDINAL_ENV)=='1'
     or memory_backend!='permutation_bitmap' or _path_targets is not None):
  raise ValueError('BITMAP_WEIGHTED_ROTATION_REQUIRES_WEIGHTED_DENSE_TRAVERSAL')
 if mixed_interval and (memory_backend!='permutation_bitmap' or _owner_layout_plan is not None
                        or bitmap_owner_layout not in (None,'auto')):
  raise ValueError('BITMAP_MIXED_INTERVAL_LAYOUT_CONFLICT')
 interval_generation=native_env.get(MIXED_INTERVAL_GENERATION_ENV,'0')
 if interval_generation not in ('0','2'):raise ValueError('BITMAP_MIXED_INTERVAL_GENERATION_VERSION')
 interval_generation_v2=interval_generation=='2'
 if interval_generation_v2:
  if not mixed_interval or save_all_states or _path_targets is not None:
   raise ValueError('BITMAP_MIXED_INTERVAL_GENERATION_V2_REQUIRES_MIXED_INTERVAL')
  explicit_world=int(os.environ['WORLD_SIZE']) if external else len(devices) if devices is not None else None
  if explicit_world is not None and not 3<=explicit_world<=128:
   raise ValueError('BITMAP_MIXED_INTERVAL_GENERATION_V2_GEOMETRY')
  autotune=False
 if cold_history:native_env=dict(native_env,MGBFS_SEGMENT_EXACT_EXCHANGE='1')
 if _PATH_SEGMENTED_NEAREST in native_env or _PATH_SEGMENTED_WINDOW in native_env:
  native_env=dict(native_env)
  native_env.pop(_PATH_SEGMENTED_NEAREST,None)
  native_env.pop(_PATH_SEGMENTED_WINDOW,None)
 if segmented_path:
  key=_PATH_SEGMENTED_WINDOW if segmented_window else _PATH_SEGMENTED_NEAREST
  native_env=dict(native_env,**{key:'1'},
                  MGBFS_SEGMENT_HASH_SERIES='1',MGBFS_SEGMENT_EXACT_EXCHANGE='0')
  native_env.pop(_PATH_COMPACT,None)
 for value,key,marker in (
  (queue_capacity,'MGBFS_SEGMENT_QUEUE_CAP','_MGBFS_PRESET_IMPLICIT_QUEUE'),
  (owner_lanes,'MGBFS_SEGMENT_OWNER_LANES','_MGBFS_PRESET_IMPLICIT_LANES'),
 ):
  if value is not None:
   native_env[key]=str(value)
   native_env.pop(marker,None)
 native_env.pop('MGBFS_SEGMENT_EXTERNAL_LINK',None)
 if _path_window is not None and _path_targets is None:raise ValueError('INVALID_NATIVE_WINDOW_LAUNCH')
 if _path_bidirectional and _path_targets is None:raise ValueError('INVALID_NATIVE_PATH_LAUNCH')
 if _path_targets is not None:
  native_env['MGBFS_GENERIC_PATH_MAXMEMORY']='1' if memory_preset=='max_capacity' else '0'
  native_env['MGBFS_GENERIC_PATH_WINDOW']='1' if _path_window is not None else '0'
  native_env['MGBFS_GENERIC_PATH_BIDIRECTIONAL']='1' if _path_bidirectional else '0'
  native_env['MGBFS_GENERIC_PATH_BYTE_TARGETS']='1' if (
   _path_bidirectional and all(0 <= value <= 255 for goal in _path_targets for value in goal)
  ) else '0'
  if (memory_backend!=('segmented24' if segmented_path else 'legacy') or backend!='generic'
      or autotune or _profile_layers is not None):raise ValueError('INVALID_NATIVE_PATH_LAUNCH')
  native_env.update(MGBFS_GENERIC_PATH_APPEND_ONLY='1',MGBFS_GENERIC_HISTORY='hash',MGBFS_GENERIC_GENERATOR='cuda',MGBFS_GENERIC_TRANSPORT='full',MGBFS_GENERIC_SORT='none')
 else:native_env.pop(_PATH_COMPACT,None)
 if bitmap_pack4 is not None:native_env['MGBFS_SEGMENT_PACK4']=packed
 if bitmap_frontier is not None:native_env['MGBFS_BITMAP_FRONTIER']=frontier_format
 native_env=_apply_memory_preset(native_env,memory_backend,'balanced' if _path_targets is not None else memory_preset)
 if resident_alphabet8 is not None:native_env['MGBFS_SEGMENT_RESIDENT_ALPHABET8']='1' if resident_alphabet8 else '0'
 if bitmap_owner_page is not None:native_env['MGBFS_SEGMENT_BITMAP_OWNER_PAGE']=str(bitmap_owner_page)
 owner_layout_selection=None
 if _owner_layout_plan is not None:
  from .owner_layout import (RELATIVE_ORDER, certified_relative_owner_plan, owner_layout_env,
                             relative_owner_rank_routes_compatible)
  if (autotune or _registry_recipe is not None or bitmap_owner_layout is not None
      or bitmap_owner_page is not None or frontier_format!='dense' or packed!='1'
      or not native_env.get(_PACKET_ADDR)
      or not relative_owner_rank_routes_compatible(native_env,allow_direct_adjacent=True)):
   raise ValueError('INVALID_BITMAP_OWNER_RELATIVE_ORDER_ARM')
  if external:
   from .cluster import current_cluster
   cluster=current_cluster()
   world=int(os.environ['WORLD_SIZE'])
   if cluster is None or cluster.placement.world!=world:
    raise ValueError('SEGMENTED_EXTERNAL_RANK_NOT_VERIFIED')
  else:world=len(devices or ())
  owner_layout_selection=certified_relative_owner_plan(graph,world)
  if owner_layout_selection is None or _owner_layout_plan!=owner_layout_selection:
   raise ValueError('BITMAP_OWNER_RELATIVE_ORDER_PLAN_IDENTITY')
  bitmap_owner_layout=RELATIVE_ORDER
  native_env=owner_layout_env(native_env,bitmap_owner_layout)
 elif bitmap_owner_layout not in (None,'auto'):
  if bitmap_owner_page:
   raise ValueError('BITMAP_OWNER_LAYOUT_CONFLICT: bitmap_owner_page')
  if owner_suffix is not None and (frontier_format!='dense' or packed!='1' or _PACKET_ADDR not in native_env):
   raise ValueError('BITMAP_OWNER_INTERVAL_REQUIRES_COMPACT_DENSE_PACK4')
  page_key,order_key,suffix_key=BITMAP_OWNER_LAYOUT_ENV
  native_env[page_key]='0'
  native_env.pop(order_key,None)
  native_env.pop(suffix_key,None)
  if owner_suffix is not None:native_env[suffix_key]=str(owner_suffix)
 segmented=(memory_backend in ('segmented24','permutation_bitmap'))
 if native_env.get(DENSE_AFFINE_PROGRAM_ENV,'auto') not in ('auto','delta'):
  raise ValueError('BITMAP_AFFINE_PROGRAM_OPTION')
 if native_env.get(DENSE_AFFINE_PROGRAM_ENV)=='delta':
  if memory_backend!='permutation_bitmap' or frontier_format!='dense' or native_env.get(DENSE_AFFINE_ENV,'0')=='0':
   raise ValueError('BITMAP_AFFINE_DELTA_REQUIRES_DENSE_AFFINE_CODEC')
 if not segmented:
  # An inherited private experiment flag must not override an explicit API choice.
  native_env.pop('MGBFS_EXPERIMENTAL_SEGMENTED24',None);native_env.pop('MGBFS_EXPERIMENTAL_BITMAP',None);native_env.pop('MGBFS_SEGMENT_MAX_RANK_STATES',None)
 if segmented:
  if native_env.get('MGBFS_GENERIC_GENERATOR','cuda')!='cuda':
   raise ValueError('SEGMENTED_BACKEND_REQUIRES_CUDA_GENERATOR')
  if external:
   from .cluster import current_cluster
   if current_cluster() is None:raise ValueError('SEGMENTED_EXTERNAL_RANK_NOT_VERIFIED')
  if segment_rows is not None:native_env['MGBFS_SEGMENT_MAX_ROWS']=str(segment_rows)
  else:native_env.setdefault('MGBFS_SEGMENT_MAX_ROWS',str(1<<32))
  if backend not in ('auto','generic') or peer_transport=='lsa' or transport not in ('auto','full') or candidate_order not in ('auto','none'):raise ValueError('SEGMENTED_BACKEND_OPTION_CONFLICT')
  capabilities=_require_memory_backend(native,native_env,memory_backend)
  if DENSE_AFFINE_PROGRAM_ENV in native_env:
   check_affine_generation_request(native_env,capabilities)
  if packed_affine:
   from .affine_packed import request_digest
   packed_affine_digest=request_digest(native_env,capabilities,archive=save_all_states,path=_path_targets is not None)
   if (not bounded_hash_available(capabilities,native_env) or not implicit_strategy and segment_strategy!='batch'
       or resident_alphabet8 or dictionary_requested or requested_shards not in (None,1)
       or _path_targets is not None):
    raise ValueError('AFFINE_PACKED_REQUIRES_BATCH_EXACT_TRAVERSAL')
   segment_strategy='batch'
   shards=1
  if cold_history and capabilities.get('segmented_exact_cold_history_v1') is not True:
   raise RuntimeError('EXACT_HISTORY_NATIVE_UNAVAILABLE: update the native runtime')
  if tmpfs_history and capabilities.get(COLD_HISTORY_TMPFS_ABI) is not True:
   raise RuntimeError('EXACT_HISTORY_TMPFS_NATIVE_UNAVAILABLE: update the native runtime')
  if tmpfs_cgroup and capabilities.get(COLD_HISTORY_TMPFS_CGROUP_ABI) is not True:
   raise RuntimeError('EXACT_HISTORY_TMPFS_CGROUP_NATIVE_UNAVAILABLE: update the native runtime')
  if tmpfs_groups and (not external or capabilities.get(COLD_HISTORY_TMPFS_GROUPS_ABI) is not True
                      or capabilities.get('segmented_exact_cold_history_rank_budget_v1') is not True):
   raise RuntimeError('EXACT_HISTORY_TMPFS_GROUPS_NATIVE_UNAVAILABLE')
  if split_archive and capabilities.get(COLD_HISTORY_TMPFS_ARCHIVE_ABI) is not True:
   raise RuntimeError('EXACT_HISTORY_TMPFS_ARCHIVE_NATIVE_UNAVAILABLE: update the native runtime')
  native_env.pop(_COLD_HISTORY_RANK_BUDGET,None)
  if external and cold_history and capabilities.get('segmented_exact_cold_history_rank_budget_v1') is True:
   native_env[_COLD_HISTORY_RANK_BUDGET]='1'
  if save_all_states and capabilities.get('graph_save_all_states_v1') is not True:
   raise RuntimeError('NATIVE_STATE_ARCHIVE_UNAVAILABLE: update the native runtime')
  if save_all_states and STATE_ARCHIVE_DISK_ENV in native_env and capabilities.get('graph_state_archive_rank_budget_v1') is not True:
   raise RuntimeError('NATIVE_STATE_ARCHIVE_DISK_BUDGET_UNAVAILABLE: update the native runtime')
  if save_all_states and _profile_layers is not None and capabilities.get('graph_profile_state_archive_v1') is not True:
   raise RuntimeError('NATIVE_PROFILE_STATE_ARCHIVE_UNAVAILABLE: update the native runtime')
  if implicit_strategy and memory_backend=='segmented24' and bounded_hash_available(capabilities,native_env):
   segment_strategy='batch'
  if dictionary_requested and capabilities.get('segmented_resident_alphabet8_v1') is not True:
   raise RuntimeError('SEGMENTED_RESIDENT_ALPHABET8_NATIVE_UNAVAILABLE')
  if 'MGBFS_SEGMENT_PACKET_CONTROL_ADDR' in native_env and capabilities.get('segmented_packet_transport_v1') is not True:
   raise RuntimeError('SEGMENT_PACKET_CUDA_ABI_UNAVAILABLE: rebuild the native executable and CUDA library')
  if wide_sender_filter and capabilities.get('segmented_wide_sender_filter_v1') is not True:
   raise RuntimeError('SEGMENT_WIDE_SENDER_FILTER_ABI_UNAVAILABLE')
  if wide_filter_option=='auto' and capabilities.get(WIDE_SENDER_FILTER_AUTO_ABI) is not True:
   raise RuntimeError('SEGMENT_WIDE_SENDER_FILTER_AUTO_ABI_UNAVAILABLE')
  if owner_suffix is not None:require_bitmap_owner_interval_capability(graph,capabilities)
  if mixed_interval and capabilities.get(BITMAP_MIXED_INTERVAL_ABI) is not True:
   raise RuntimeError('BITMAP_MIXED_INTERVAL_NATIVE_ABI_MISSING')
  if mixed_interval and native_env.get(DENSE_AFFINE_ENV,'0')!='0':
   if capabilities.get(BITMAP_AFFINE_INTERVAL_ABI) is not True:
    raise RuntimeError('BITMAP_AFFINE_INTERVAL_NATIVE_ABI_MISSING')
   if save_all_states or _path_targets is not None:
    raise ValueError('BITMAP_AFFINE_INTERVAL_REQUIRES_DIRECT_COUNTS')
  if interval_generation_v2 and capabilities.get(BITMAP_MIXED_INTERVAL_GENERATION_V2_ABI) is not True:
   raise RuntimeError('BITMAP_MIXED_INTERVAL_GENERATION_V2_NATIVE_ABI_MISSING')
  if weighted_action=='rotation':
   if save_all_states and capabilities.get(BITMAP_WEIGHTED_ROTATION_ARCHIVE_ABI) is not True:
    raise RuntimeError('BITMAP_WEIGHTED_ROTATION_ARCHIVE_NATIVE_UNAVAILABLE')
   limit=weighted_rotation_max_degree(capabilities,multiset=rotation_multiset)
   if not limit:
    raise RuntimeError('BITMAP_WEIGHTED_INTERVAL_NATIVE_ABI_MISSING')
   if not 3<=graph.state_elements<=limit:
    raise RuntimeError('BITMAP_ROTATION_RANK_DEGREE_UNAVAILABLE')
  elif weighted_interval:
   weighted_abi={
    'adjacent':BITMAP_WEIGHTED_ADJACENT_ABI,'mixed':BITMAP_WEIGHTED_INTERVAL_ABI,
    'ordinal':BITMAP_WEIGHTED_ORDINAL_ABI,
   }[weighted_action]
   if capabilities.get(weighted_abi) is not True:
    raise RuntimeError('BITMAP_WEIGHTED_INTERVAL_NATIVE_ABI_MISSING')
   if weighted_generation and capabilities.get(BITMAP_WEIGHTED_GENERATION_ABI) is not True:
    raise RuntimeError('BITMAP_WEIGHTED_GENERATION_NATIVE_ABI_MISSING')
  if (mixed_interval and native_env.get(DENSE_COLOR_BITS_ENV)=='2'
      and capabilities.get(BITMAP_MIXED_INTERVAL_COLOR_ABI) is not True):
   raise RuntimeError('BITMAP_MIXED_INTERVAL_COLOR_NATIVE_ABI_MISSING')
  if (native_env.get(DENSE_COLOR_BITS_ENV)=='2' and native_env.get('MGBFS_BITMAP_DENSE_PREFIX')=='grouped'
      and capabilities.get(DENSE_GROUPED_COLOR_ABI) is not True):
   raise RuntimeError('DENSE_COLOR_GROUPED_PREFIX_ABI_MISSING')
  if _owner_layout_plan is not None and capabilities.get('bitmap_dense_rank_interval_v1') is not True:
   raise RuntimeError('BITMAP_OWNER_RELATIVE_ORDER_NATIVE_ABI_MISSING')
  if (_owner_layout_plan is not None and native_env.get('MGBFS_DENSE_ADJACENT_RANK')=='1'
      and capabilities.get(BITMAP_RELATIVE_ADJACENT_ABI) is not True):
   raise RuntimeError('BITMAP_OWNER_RELATIVE_ADJACENT_RANK_NATIVE_ABI_MISSING')
  if frontier_format=='dense' and capabilities.get('bitmap_dense_frontier_v1') is not True:
   raise RuntimeError('DENSE_BITMAP_NATIVE_ABI_MISSING: rebuild the native executable and CUDA library')
  if affine_matrix_adapter is not None:
   if (capabilities.get(BITMAP_AFFINE_ABI) is not True
       or capabilities.get('permutation_bitmap_position_orbits_v1') is not True):
    raise RuntimeError('BITMAP_AFFINE_NATIVE_ABI_MISSING')
   if (affine_matrix_adapter=='matrix-structural'
       and capabilities.get('bitmap_dense_matrix_structural_v1') is not True):
    raise RuntimeError('BITMAP_MATRIX_STRUCTURAL_NATIVE_ABI_MISSING')
   if (affine_matrix_adapter=='matrix-residue'
       and capabilities.get('bitmap_dense_matrix_residue_v1') is not True):
    raise RuntimeError('BITMAP_MATRIX_RESIDUE_NATIVE_ABI_MISSING')
   if (affine_matrix_adapter=='matrix-quadratic'
       and capabilities.get('bitmap_dense_matrix_quadratic_v1') is not True):
    raise RuntimeError('BITMAP_MATRIX_QUADRATIC_NATIVE_ABI_MISSING')
   if (affine_matrix_adapter=='matrix-residue-span'
       and capabilities.get('bitmap_dense_matrix_residue_span_v1') is not True):
    raise RuntimeError('BITMAP_MATRIX_RESIDUE_SPAN_NATIVE_ABI_MISSING')
  layout_request=native_env.get(DENSE_AFFINE_LAYOUT_ENV,'0')
  if layout_request not in ('','0'):
   if capabilities.get(BITMAP_AFFINE_LAYOUT_ABI) is not True:
    raise RuntimeError('BITMAP_AFFINE_LAYOUT_NATIVE_ABI_MISSING')
   layout_value=json.loads(layout_request)
   if not isinstance(layout_value,dict):raise ValueError('BITMAP_AFFINE_LAYOUT_BINDING')
   layout_version=layout_value.get('schema')
   if type(layout_version) is not int or layout_version not in (1,2,3) or (layout_version==3)!=mixed_interval:
    raise ValueError('BITMAP_AFFINE_LAYOUT_OWNER_GEOMETRY')
   if layout_version in (2,3):
    if layout_version==3:
     if capabilities.get(BITMAP_AFFINE_INTERVAL_LAYOUT_ABI) is not True:
      raise RuntimeError('BITMAP_AFFINE_LAYOUT_INTERVAL_NATIVE_ABI_MISSING')
     if layout_value.get('owner_mode')!='interval_rank' or layout_value.get('owner_axes')!=[]:
      raise ValueError('BITMAP_AFFINE_LAYOUT_OWNER_GEOMETRY')
    elif capabilities.get(BITMAP_AFFINE_CYCLIC_LAYOUT_ABI) is not True:
     raise RuntimeError('BITMAP_AFFINE_LAYOUT_CYCLIC_NATIVE_ABI_MISSING')
    expected_world=int(os.environ['WORLD_SIZE']) if external else len(devices) if devices is not None else None
    if expected_world is not None and layout_value.get('owner_world')!=expected_world:
     raise ValueError('BITMAP_AFFINE_LAYOUT_OWNER_GEOMETRY')
  if binary_matrix_dense and capabilities.get(BITMAP_BINARY_MATRIX_ABI) is not True:
   raise RuntimeError('BITMAP_MATRIX_REQUIRES_BINARY_DENSE_RANK_ABI')
  if binary_matrix_wide and capabilities.get(BITMAP_BINARY_MATRIX_WIDE_ABI) is not True:
   raise RuntimeError('BITMAP_MATRIX_REQUIRES_WIDE_BINARY_DENSE_RANK_ABI')
  if packed=='1' and (capabilities.get('bitmap_pack4_experimental_v1') is not True or
      (graph.state_elements>16 and capabilities.get('bitmap_pack4_adaptive_v2') is not True)):
   raise RuntimeError('BITMAP_PACK4_NATIVE_ABI_MISSING: experimental executable and CUDA library must match')
  if external:
   if capabilities.get('segmented_network_agreement_v1') is not True:
    raise ValueError('SEGMENTED_EXTERNAL_RANK_NOT_VERIFIED')
   native_env['MGBFS_SEGMENT_EXTERNAL_LINK']='1'
  if memory_backend=='segmented24' and segment_strategy=='warp' and capabilities.get('segmented_warp_hash_safe_v1') is not True:raise RuntimeError('SEGMENT_WARP_SAFE_NATIVE_ABI_MISSING')
  if memory_backend=='permutation_bitmap' and native_env.get('MGBFS_SEGMENT_BITMAP_OWNER_PAGE','0') not in ('0','') and capabilities.get('bitmap_owner_immutable_v1') is not True:raise RuntimeError('BITMAP_OWNER_PAGE_NATIVE_ABI_MISSING')
  if segment_strategy!='atomic':
   supported=capabilities.get('segmented_strategies_v1')
   if not isinstance(supported,dict) or supported.get(segment_strategy) is not True:
    raise RuntimeError('NATIVE_SEGMENT_STRATEGY_UNAVAILABLE: '+segment_strategy+' requires a matching verified native executable and CUDA library')
  if memory_backend=='segmented24' and segment_strategy=='batch' and native_env.get('MGBFS_SEGMENT_HASH_SERIES')!='0':
   if capabilities.get('segmented_hash_series_v1') is not True:
    raise RuntimeError('SEGMENT_HASH_SERIES_CUDA_ABI_UNAVAILABLE: rebuild the native executable and CUDA library')
  native_env['MGBFS_SEGMENT_STRATEGY']=segment_strategy
  exchange_capable=capabilities.get('segmented_exact_exchange_v1') is True
  if native_env.get('MGBFS_SEGMENT_EXACT_EXCHANGE')=='1' and not exchange_capable:raise RuntimeError('NATIVE_SEGMENTED_EXCHANGE_UNAVAILABLE: update the native runtime before requesting exact exchange')
  native_env['_MGBFS_SEGMENT_EXCHANGE_CAPABLE']='1' if exchange_capable else '0'
  native_env=dict(native_env,MGBFS_EXPERIMENTAL_SEGMENTED24='1',MGBFS_GENERIC_HISTORY='hash',MGBFS_GENERIC_GENERATOR='cuda',MGBFS_GENERIC_TRANSPORT='full',MGBFS_GENERIC_SORT='none')
  if memory_backend=='permutation_bitmap':
   native_env['MGBFS_EXPERIMENTAL_BITMAP']='1'
   native_env['_MGBFS_BITMAP_POSITION_ORBITS_CAPABLE']='1' if capabilities.get('permutation_bitmap_position_orbits_v1') is True else '0'
   native_env['_MGBFS_BITMAP_MULTISET_INTERVAL_CAPABLE']='1' if capabilities.get(BITMAP_MULTISET_INTERVAL_ABI) is True else '0'
  else:native_env.pop('MGBFS_EXPERIMENTAL_BITMAP',None)
  if capacity is not None:
   prior=int(native_env.get('MGBFS_SEGMENT_MAX_RANK_STATES',str(capacity)))
   native_env['MGBFS_SEGMENT_MAX_RANK_STATES']=str(min(prior,capacity))
   # Legacy graph-info capacity is only used to size bounded transport; it
   # must not become an implicit rank-wide segment capacity.
   capacity=None
 if _prepare_execution_env:
  if not segmented:raise ValueError('INVALID_EXECUTION_PLAN_ENVIRONMENT')
  return dict(native_env,MGBFS_PEER_TRANSPORT=peer_transport)
 communication=None;selected=None
 archive_exchange_env=None
 if (save_all_states and memory_preset=='balanced' and memory_backend=='segmented24'
     and native_env.get('MGBFS_SEGMENT_EXACT_EXCHANGE')=='1' and _PACKET_ADDR not in native_env
     and transport=='auto' and candidate_order=='auto' and _registry_recipe is None
     and not external and _path_targets is None):
  archive_exchange_env=dict(native_env)
 if _profile_layers is None and not external and not backend.startswith('shard_ab_'):
  if Path(output).exists():raise FileExistsError(output)
  selected=devices
  if selected is None:
   count=native_query([native,'graph-count'],env=native_env,capture_output=True,text=True)
   if count.returncode:raise RuntimeError('NATIVE_GPU_DISCOVERY_FAILED: '+count.stderr[-4000:])
   selected=list(range(int(count.stdout.strip())))
 owner_auto_requested=bitmap_owner_layout=='auto' or (
     bitmap_owner_layout is None and autotune and frontier_format=='dense' and _registry_recipe is None)
 owner_kind=bitmap_owner_interval_kind(graph) if owner_auto_requested or owner_suffix is not None else None
 owner_world=int(os.environ['WORLD_SIZE']) if external else len(selected or devices or ())
 if split_archive:
  archive_space=cold_history_inventory(Path(output).absolute().parent)
  if archive_space is None:
   raise ValueError('EXACT_HISTORY_TMPFS_ARCHIVE_REQUIRES_LOCAL_DISK')
  archive_cap=parse_archive_disk_budget(native_env.get(STATE_ARCHIVE_DISK_ENV))
  if archive_cap is None or owner_world<1 or archive_cap*owner_world>archive_space['disk_bytes']:
   raise ValueError('EXACT_HISTORY_TMPFS_ARCHIVE_DISK_CAPACITY')
 if interval_generation_v2 and not 3<=owner_world<=128:
  raise ValueError('BITMAP_MIXED_INTERVAL_GENERATION_V2_GEOMETRY')
 if weighted_generation and owner_world!=2:
  raise ValueError('BITMAP_WEIGHTED_GENERATION_REQUIRES_TWO_RANK_MIXED_PUSH')
 owner_auto=(owner_auto_requested and not interval_generation_v2 and output_contract.allows_layer_count_pilots
             and _profile_layers is None and _path_targets is None
             and _registry_recipe is None and _external_admission is None
             and segmented and owner_world>1 and frontier_format=='dense' and packed=='1'
             and _PACKET_ADDR in native_env and capabilities.get('bitmap_dense_rank_interval_v1') is True
             and bitmap_owner_page is None and not any(key in strategy_source for key in BITMAP_OWNER_LAYOUT_ENV)
             and (owner_kind=='ordinal' or owner_kind=='multiset'
                  and capabilities.get(BITMAP_MULTISET_INTERVAL_ABI) is True))
 if owner_auto:
  # The owner comparison uses up to two trials from the same startup budget.
  autotune=False
 elif owner_auto_requested and _profile_layers is None and _path_targets is None:
  owner_layout_selection={'schema':1,'status':'OWNER_LAYOUT_NATIVE_OR_OVERRIDE_FALLBACK',
                          'chosen':None,'measured':False}
 if selected is not None:
  path_compact=_path_targets is not None and (segmented_path or native_env.get(_PATH_COMPACT)=='1')
  if path_compact:
   native_env=_compact_path_env(native,native_env,len(selected),_path_bidirectional,external=False)
   devices=selected
  from .nccl_preflight import prepare
  # The communication prefix uses its own admission. Request-local limits
  # belong to the actual search, where a resource stop preserves its prefix.
  preflight_env=dict(native_env)
  search_limits={}
  for key in (
   'MGBFS_SEGMENT_MAX_RANK_STATES',
   'MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES',
   'MGBFS_SEGMENT_HASH_HOST_BYTES',
   'MGBFS_PATH_PARENT_HOST_BYTES',
   'MGBFS_SEGMENT_TEST_MAX_LOOKUP_SERIES',
   *_COLD_HISTORY_ENV,
   HISTORY_TMPFS_ENV,
   HISTORY_TMPFS_CGROUP_ENV,
   HISTORY_TMPFS_GROUPS_ENV,
  ):
   if key in preflight_env:
    search_limits[key]=preflight_env.pop(key)
  if _path_targets is not None:
   for key in tuple(preflight_env):
    if (key.startswith('MGBFS_GENERIC_PATH_') or key in (_PATH_SEGMENTED_NEAREST,_PATH_SEGMENTED_WINDOW)
        or (path_compact and key in _PACKET_ENV)):
     search_limits[key]=preflight_env.pop(key)
  preflight_output=output if _registry_recipe is None else str(output)+'-registry-recipe'
  if _live_batch_retry: preflight_output=str(output)+'-live-batch'
  # Compare the complete request including index limits. Only the
  # standalone diagnostic prefix removes these limits from its own env.
  if archive_exchange_env is not None:
   from .nccl_preflight import resident_archive_exchange
   communication=resident_archive_exchange(native,selected,native_env,graph)
  if communication is None:
   native_env,communication=prepare(native,selected,preflight_env,preflight_output,graph)
  native_env.update(search_limits)
 geometry_bound=None;shard_geometry=None
 if _path_targets is None and capacity is None and _profile_layers is None and not segmented and not backend.startswith('shard_ab_'):
  from .workload_geometry import certified_frontier_bound
  geometry_bound=certified_frontier_bound(graph)
  if geometry_bound is not None and not external:
   from .autotune import _admit
   with tempfile.TemporaryDirectory(prefix='mgbfs-bound-') as bound_dir:
    bound_admission=_admit(graph,devices,None,shards or 1,native,native_env,bound_dir)
   capacity=min(geometry_bound['maximum_frontier'],bound_admission['plan']['capacity'])

 native_env=dict(native_env,MGBFS_PEER_TRANSPORT=peer_transport)
 def finish(report, weighted_ends=None, weighted_rotation=None):
  _check_memory_backend_receipt(report,memory_backend)
  if packed_affine:
   from .affine_packed import check_execution
   check_execution(report,packed_affine_digest,archive=save_all_states,reduced=native_env.get("MGBFS_SEGMENT_REDUCE_GENERATORS")=="1",sparse_rows=native_env.get("MGBFS_SEGMENT_AFFINE_SPARSE_ROWS")=="1")
  ranks=report.get('segment_memory_by_rank')
  if affine_matrix_adapter is not None:
   from .affine_coordinates import AffineBudgetExceeded
   deadline=_external_profile_deadline if external else _profile_deadline
   try:
    _check_affine_matrix_receipt(graph,ranks,affine_matrix_adapter,native_env,capabilities,deadline=deadline)
   except AffineBudgetExceeded as error:
    if str(error)=='AFFINE_COMPILE_DEADLINE':raise PilotWallDeadline() from error
    raise
  if native_env.get(DENSE_AFFINE_PROGRAM_ENV)=='delta':
   _check_affine_delta_receipt(report,native_env,graph.generator_count)
  matrix_codec='binary-matrix-wide-affine-v1' if binary_matrix_wide else 'binary-matrix-affine-v1'
  if binary_matrix_dense and (not isinstance(ranks,list) or not ranks or any(
   not isinstance(rank,dict) or rank.get('bitmap_coordinate_codec')!=matrix_codec
   for rank in ranks
  )):
   raise RuntimeError('BITMAP_MATRIX_DENSE_RECEIPT_MISMATCH')
  if wide_sender_filter and (not isinstance(ranks,list) or not ranks or any(
   not isinstance(rank,dict) or not isinstance(rank.get('packet_transport'),dict)
   or rank['packet_transport'].get('wide_sender_filter_enabled') is not True
   or wide_filter_option=='auto' and rank['packet_transport'].get('wide_sender_filter_policy')!='auto'
   for rank in ranks
  )):
   raise RuntimeError('SEGMENT_WIDE_SENDER_FILTER_RECEIPT_MISMATCH')
  if cold_history and (not isinstance(ranks,list) or not ranks
      or any(not isinstance(rank,dict) or not isinstance(rank.get('exact_cold_history'),dict)
             for rank in ranks)):
   raise RuntimeError('EXACT_HISTORY_RECEIPT_MISMATCH')
  if dictionary_requested:
   if not isinstance(ranks,list) or not ranks or any(not isinstance(rank,dict) or rank.get('resident_codec')!='alphabet8-v1' for rank in ranks):
    raise RuntimeError('RESIDENT_ALPHABET8_RECEIPT_MISMATCH')
  if frontier_format=='dense' or packed=='1':
   codec='dense-ranked-v1' if frontier_format=='dense' else 'pack4-v1'
   if not isinstance(ranks,list) or not ranks or any(not isinstance(rank,dict) or rank.get('resident_codec')!=codec for rank in ranks):
    raise RuntimeError('BITMAP_FRONTIER_RECEIPT_MISMATCH' if frontier_format=='dense' else 'BITMAP_PACK4_RECEIPT_MISMATCH')
  if owner_suffix is not None and owner_kind=='multiset':
   from .owner_layout import check_multiset_interval_receipts
   check_multiset_interval_receipts(graph,ranks,owner_suffix)
  elif owner_suffix is not None:
   expected='lex-rank-interval' if owner_suffix==0 else 'suffix-interval'
   if len(ranks)<2 or any(rank.get('bitmap_owner_layout')!=expected
                         or rank.get('bitmap_owner_suffix')!=owner_suffix for rank in ranks):
    raise RuntimeError('BITMAP_OWNER_INTERVAL_RECEIPT_MISMATCH')
  elif owner_layout_selection is not None and bitmap_owner_layout=='relative-order-high-pair':
   from .owner_layout import check_relative_owner_receipts
   check_relative_owner_receipts(ranks,owner_layout_selection['plan'],
                                 direct_adjacent=native_env.get('MGBFS_DENSE_ADJACENT_RANK')=='1')
  elif weighted_interval:
   _check_weighted_bitmap_owner_receipt(report,weighted_ends,action=weighted_action,
                                       admitted_rotation=weighted_rotation,require_generation=weighted_generation)
  elif mixed_interval:
   if not isinstance(ranks,list) or len(ranks)<2 or any(
    not isinstance(rank,dict) or rank.get('bitmap_owner_page')!=0
    or rank.get('bitmap_owner_layout')!='mixed-rank-interval' for rank in ranks
   ):
    raise RuntimeError('BITMAP_OWNER_MIXED_INTERVAL_RECEIPT_MISMATCH')
   if interval_generation_v2 and (report.get('world')!=len(ranks)
                                  or mixed_interval_generation_version(ranks)!=2):
    raise RuntimeError('BITMAP_MIXED_INTERVAL_GENERATION_V2_RECEIPT_MISMATCH')
  elif bitmap_owner_layout=='cyclic' and memory_backend=='permutation_bitmap':
   if not isinstance(ranks,list) or not ranks or any(
    not isinstance(rank,dict) or rank.get('bitmap_owner_page')!=0 or rank.get('bitmap_owner_layout')
    for rank in ranks
   ):
    raise RuntimeError('BITMAP_OWNER_CYCLIC_RECEIPT_MISMATCH')
  if owner_layout_selection is not None:
   report['owner_layout_selection']=owner_layout_selection
  if communication is not None:
   report['communication_preflight']=communication
   if communication.get('status')=='VERIFIED' and communication.get('source')!='COMPLETE_RESIDENT_ARCHIVE':
    from .generic_session import _active
    from .nccl_preflight import bind_communication_group
    bind_communication_group(_active)
  if geometry_bound is not None:report['workload_geometry_bound']=geometry_bound
  if shard_geometry is not None:report['shard_geometry']=shard_geometry
  from .size_profiles import save_online_profiles
  online_cache_status=save_online_profiles(report)
  if online_cache_status is not None:report['online_profile_cache_write_status']=online_cache_status
  from .native_distribution import runtime_identity
  report['runtime_identity']=runtime_identity(native,native_env)
  if host_memory is not None:report['host_memory']=[host_memory]
  path=Path(output)/'report.json';temporary=path.with_name('report.json.tmp');temporary.write_text(json.dumps(report,indent=2));temporary.replace(path)
  return report
 if transport!='auto':native_env=dict(native_env,MGBFS_GENERIC_TRANSPORT=transport)
 if candidate_order!='auto':native_env=dict(native_env,MGBFS_GENERIC_SORT=candidate_order)
 if external:
  if backend not in ('auto','generic') or peer_transport=='lsa':raise ValueError('SPECIALIZED_EXTERNAL_RANK_UNSUPPORTED')
  if _prepare_external_env:
   if not segmented:raise ValueError('INVALID_EXTERNAL_TRIAL_ENVIRONMENT')
   return native_env
  from .distributed_launch import run_external
  if _path_targets is not None:
   return run_external(graph,output,devices=devices,capacity=capacity,max_seconds=max_seconds,native=native,native_env=native_env,shards=shards,autotune=autotune,batch=_batch,path_targets=_path_targets,path_bidirectional=_path_bidirectional,path_window=_path_window,path_window_d_min=_path_window_d_min,path_max_depth=_path_max_depth)
  fixed_owner={'fixed_owner_selection':owner_layout_selection} if _owner_layout_plan is not None else {}
  recovery={'recover_preseed':True} if _external_recover_preseed else {}
  if _external_attempt_token is not None:recovery['attempt_token']=_external_attempt_token
  report=run_external(graph,output,devices=devices,capacity=capacity,max_seconds=max_seconds,native=native,native_env=native_env,shards=shards,autotune=autotune,batch=_batch,inventory_snapshot=_external_inventory,admitted_plan=_external_admission,profile_deadline=_external_profile_deadline,**({'owner_auto':True} if owner_auto else {}),**({'save_all_states':True} if save_all_states else {}),**fixed_owner,**recovery)
  pinned=(_external_admission or {}).get('plan',{})
  return finish(report,pinned.get('weighted_dense_owner_ends'),pinned.get('bitmap_rotation_rank'))
 output=Path(output).absolute()
 if output.exists():raise FileExistsError(output)
 profile=None
 if backend.startswith('shard_ab_'):
  if shards is not None or transport!='auto' or candidate_order!='auto':raise ValueError('SPECIALIZED_ADAPTIVE_GEOMETRY_OR_GENERIC_OPTION_CONFLICT')
  return finish(_run_specialized_admitted(graph,output,native,native_env,devices,capacity,max_seconds,backend,_batch,_profile_layers,None))
 fixed_segmented_tuning=segmented and autotune and shards is not None and _batch is None and _profile_layers is None
 if shards is None or fixed_segmented_tuning:
  if autotune:
   from .autotune import choose_size_profile,choose_profile
   # Absence of a deadline does not grant a fixed amount of tuning.
   # The older profile API does arithmetic on durations. Infinity stays
   # internal and is never sent as a worker lease or an integer work limit.
   tuning_budget=float("inf") if max_seconds is None else max_seconds
   if (ceiling:=(_profile_options or {}).get("pilot_wall_seconds")) is not None:
    tuning_budget=min(tuning_budget,ceiling)
   profile=(choose_profile(graph,devices,capacity,tuning_budget,native,native_env,allow_specialized=False,fixed_shards=shards if fixed_segmented_tuning else None,**(_profile_options or {})) if segmented else choose_size_profile(graph,devices,capacity,tuning_budget,native,native_env,allow_specialized=backend=='auto'))
   shards=profile['shards']
   if segmented:shard_geometry=profile.get('shard_geometry')
   if shards is None:
    from .autotune import _segmented_shard_plan
    with tempfile.TemporaryDirectory(prefix='mgbfs-segment-shards-') as shard_dir:
     shard_geometry,_=_segmented_shard_plan(graph,devices,capacity,native,native_env,shard_dir)
    shards=shard_geometry['admitted_shards']
   if profile.get('backend','generic')!='generic':
    remaining=remaining_work(max_seconds,profile['seconds'])
    return finish(_run_specialized_admitted(graph,output,native,native_env,devices,capacity,remaining,profile['backend'],_batch,_profile_layers,profile))
   from .autotune import _profile_environment
   native_env=_profile_environment(native_env,profile)
   if (profile.get('measured') or profile.get('apply_profile_batch') is True) and profile.get('backend','generic')=='generic':_batch=profile['batch']
   max_seconds=remaining_work(max_seconds,profile['seconds'])
  elif segmented:
   from .autotune import _segmented_shard_plan
   with tempfile.TemporaryDirectory(prefix='mgbfs-segment-shards-') as shard_dir:
    shard_geometry,_=_segmented_shard_plan(graph,devices,capacity,native,native_env,shard_dir)
   shards=shard_geometry['admitted_shards']
  else:shards=1
 output=Path(output).absolute()
 if output.exists():raise FileExistsError(output)
 output.parent.mkdir(parents=True,exist_ok=True);digest=graph.digest()
 with tempfile.TemporaryDirectory(prefix='mgbfs-definition-',dir=output.parent) as temporary:
  definition=Path(temporary)/'graph.json';definition.write_text(graph.to_json(),encoding='utf-8')
  selection='auto' if devices is None else ','.join(map(str,devices));command=[str(native),'graph-info',str(definition),selection,str(shards)]
  # A bounded pilot may reuse the exclusive startup's inventory. Real runs
  # always query live VRAM again; no shared inventory on production admission.
  if _profile_layers is not None and native_env.get('_MGBFS_PROFILE_INVENTORY'):
   cached_inventory=Path(temporary)/'inventory.json';cached_inventory.write_text(native_env['_MGBFS_PROFILE_INVENTORY'])
   command=[str(native),'graph-plan',str(definition),str(cached_inventory),str(shards)]
  if capacity is not None:command.append(str(capacity))
  if _batch is None and profile and profile.get('batch_fraction',1.0)!=1.0:
   initial=native_query(command,capture_output=True,text=True,env=native_env)
   check_graph_admission(initial)
   _batch=max(1,int(json.loads(initial.stdout)['plan']['batch']*profile['batch_fraction']))
  if _batch is not None:
   if capacity is None:command.append('auto')
   command.append(str(_batch))
  from .generic_session import take_launch_admission
  accepted=take_launch_admission(graph,native,native_env,devices,capacity,shards,_batch) if profile is not None and _profile_layers is None else None
  if _resident_owner_pilot is not None:
   archive_pilot=_resident_owner_pilot.save_all_states
   # A proved exhaustion depth and a bounded trial are distinct contracts.
   depth=getattr(_resident_owner_pilot,'enumerated_archive_depth',None)
   bounded_cold=(_resident_owner_pilot.communicator_warm is False and type(depth) is int
                 and depth==_profile_layers and depth>0 and memory_preset=='balanced')
   trial_depth=getattr(_resident_owner_pilot,'cold_archive_probe_depth',None)
   if trial_depth is not None:
    from .execution_selection import _cold_archive_probe
    if (not archive_pilot or depth is not None or memory_preset!='balanced'
        or _resident_owner_pilot.communicator_warm is not False
        or trial_depth!=_profile_layers or type(trial_depth) is not int
        or not _cold_archive_probe(graph,json.loads(native_env.get('_MGBFS_PROFILE_INVENTORY','[]')),trial_depth)):
     raise RuntimeError('OWNER_LAYOUT_RESIDENT_PILOT_CONTRACT')
    bounded_cold=True
   direct_archive=getattr(_resident_owner_pilot,'direct_archive',False)
   if direct_archive and (not archive_pilot or depth is not None or memory_preset!='balanced'
                          or _resident_owner_pilot.communicator_warm is not True or len(devices or ())<2
                          or frontier_format!='dense' or not native_env.get(_PACKET_ADDR)):
    raise RuntimeError('OWNER_LAYOUT_RESIDENT_PILOT_CONTRACT')
   exact_archive=archive_pilot and not direct_archive
   exact_counts=getattr(_resident_owner_pilot,'exact_counts',False)
   if exact_counts and (archive_pilot or memory_preset!='balanced' or depth is not None
                        or _resident_owner_pilot.communicator_warm is not True):
    raise RuntimeError('OWNER_LAYOUT_RESIDENT_PILOT_CONTRACT')
   exact_hash=exact_archive or exact_counts
   if (_profile_isolated or _profile_layers is None or _path_targets is not None
       or _profile_deadline is None or save_all_states!=archive_pilot
       or memory_backend!=('segmented24' if exact_hash else 'permutation_bitmap')
       or exact_hash and ((_resident_owner_pilot.communicator_warm is not True and not bounded_cold)
                             or len(devices or ())<2 or native_env.get(_PACKET_ADDR)
                             or native_env.get('MGBFS_SEGMENT_EXACT_EXCHANGE')!='1')):
    raise RuntimeError('OWNER_LAYOUT_RESIDENT_PILOT_CONTRACT')
   accepted=_resident_owner_pilot.admission
   if accepted is None and command[1]!='graph-plan':
    raise RuntimeError('OWNER_LAYOUT_RESIDENT_PILOT_INVENTORY_REQUIRED')
  from .process_control import NativeGraphAdmissionError
  admission_started=time.monotonic()
  try:
   if accepted is not None:
    probe=subprocess.CompletedProcess(command,0,json.dumps(accepted),'')
   else:
    isolated_admission=_profile_isolated or _resident_owner_pilot is not None
    probe=native_query(command,capture_output=True,text=True,env=native_env,
                       **({'resident':False} if isolated_admission else {}))
   check_graph_admission(probe)
  except NativeGraphAdmissionError as error:
   if _registry_recipe is None:raise
   from .profile_selection import RegistryAdmissionRefused
   raise RegistryAdmissionRefused('RECIPE_REJECTED_BY_LIVE_ADMISSION') from error
  admission_seconds=time.monotonic()-admission_started
  if profile is not None:profile['launch_admission_reused']=accepted is not None
  raw_admission=json.loads(probe.stdout)
  if not segmented and _path_targets is None:
   from .generation import require_generator_plan
   require_generator_plan(raw_admission['plan'],native_env)
  if packed_affine:
   from .affine_packed import check_admission
   check_admission(raw_admission,packed_affine_digest,reduced=native_env.get("MGBFS_SEGMENT_REDUCE_GENERATORS")=="1",sparse_rows=native_env.get("MGBFS_SEGMENT_AFFINE_SPARSE_ROWS")=="1")
  if (implicit_legacy and not segmented and _path_targets is None and _profile_layers is None
      and strategy_source.get('MGBFS_GENERIC_GENERATOR')!='gemm'
      and _registry_recipe is None and peer_transport!='lsa' and transport in ('auto','full')
      and candidate_order in ('auto','none') and (max_seconds is None or max_seconds>0)
      and raw_admission['plan'].get('history_layers')==3
      and raw_admission['plan']['capacity']==_LEGACY_ROLLING_CAPACITY):
   info=_native_key_info(native,native_env)
   if all(info.get(key) is True for key in ('segmented24_v1','segmented32_v2','segmented_memory_presets_v1')):
    from .execution_selection import EXECUTION_MEMORY_REFUSALS
    try:
     return run_graph(graph,output,devices=raw_admission['devices'],max_seconds=max_seconds,executable=native,
                      shards=requested_shards,autotune=False,backend='generic',memory_backend='segmented24',
                      segment_rows=segment_rows,memory_preset=memory_preset,
                      segment_strategy=None if implicit_strategy else segment_strategy,peer_transport=peer_transport,
                      transport=transport,candidate_order=candidate_order,_native_env=_native_env,_work_deadline=_work_deadline)
    except NativeGraphAdmissionError as error:
     if error.native_code not in EXECUTION_MEMORY_REFUSALS or output.exists():raise
  if owner_auto:
   from .owner_layout import RELATIVE_ORDER, owner_response_deadline, select_local_owner
   owner_started=time.monotonic()
   owner_deadline=owner_response_deadline((_profile_options or {}).get('startup_deadline'),native_env,
                                          started=admission_started,max_seconds=max_seconds)
   native_env,owner_layout_selection,raw_admission=select_local_owner(
    graph,native,native_env,raw_admission,command,temporary,memory_preset,owner_deadline,
    relative_order=not external)
   owner_layout_selection['seconds']=time.monotonic()-owner_started
   bitmap_owner_layout=owner_layout_selection['chosen']
   owner_suffix=None if bitmap_owner_layout==RELATIVE_ORDER else bitmap_owner_interval_suffix(graph,bitmap_owner_layout)
  if _registry_recipe is not None:
   from .profile_selection import registry_launch_admission
   raw_admission=registry_launch_admission(raw_admission,_registry_recipe)
  if _segmented_owner_weights is not None:
   raw_admission=_pin_segmented_owner_weights(raw_admission,_segmented_owner_weights)
  if _profile_hash_row_ceiling is not None and capabilities.get('graph_profile_hash_footprint_v1') is not True:
   raise RuntimeError('HASH_FOOTPRINT_PILOT_ABI_UNAVAILABLE')
  admission=_rank_launch_config(
   raw_admission,digest,bitmap=memory_backend=='permutation_bitmap',depth=_profile_layers,
   hash_row_ceiling=_profile_hash_row_ceiling,
   path_targets=_path_targets,path_bidirectional=_path_bidirectional,path_window=_path_window,
   path_max_depth=_path_max_depth,save_all_states=save_all_states)
  devices=admission['devices']
  if weighted_action=='rotation' and not weighted_rotation_admitted(admission,len(devices),graph,multiset=rotation_multiset):
   raise RuntimeError('BITMAP_WEIGHTED_ROTATION_ADMISSION_UNVERIFIED')
  if segmented:
   # Scale a known maximum frontier per bank to the admitted GPU and shard
   # count. Other graph families are sized natively from their orbit bound.
   from .workload_geometry import coxeter_frontier_bound
   frontier=coxeter_frontier_bound(graph) if admission['plan'].get('history_layers',3)==3 else None
   if frontier:
    divisor=4*len(devices)*shards
    expected=(frontier['maximum_frontier']*5+divisor-1)//divisor
    native_env['MGBFS_SEGMENT_EXPECTED_ROWS']=str(max(32,expected))
  if admission.get('owned_resource_admission'):native_env=dict(native_env,MGBFS_REQUIRE_OWNED_RAW='1')
  if profile and profile.get('size_profiles'):admission.update(size_profiles=profile['size_profiles'],online_size_tuning=profile.get('online_size_tuning',False))
  from .work_limits import launch_seconds
  max_seconds=launch_seconds(max_seconds,_work_deadline)
  if _path_targets is None and not segmented and max_seconds is not None and admission['plan'].get('generator_backend','cuda')!='gemm' and admission['plan'].get('history_algorithm','HASH')=='HASH' and len(devices)==1 and shards==1 and _profile_layers is None and not (profile and profile.get('size_profiles')) and admission['plan'].get('history_layers',1)==1 and not admission['plan'].get('parent_transport',False) and not admission['plan'].get('sort_candidates',False):
   command=[str(native),'graph',str(definition),str(output),'--device',str(devices[0]),'--seconds',str(wire(max_seconds))]
   if capacity is not None:command+=['--capacity',str(capacity)]
   process=native_run(command,capture_output=True,text=True,env=native_env,timeout=None if max_seconds is None else max_seconds+180)
   if process.returncode:raise RuntimeError('NATIVE_GRAPH_FAILED: '+process.stderr[-4000:])
   result=_receipt(output,digest)
   if profile:
    result['autotune']=profile;(output/'report.json').write_text(json.dumps(result,indent=2))
   return finish(result)
  launch_config=_with_packet_job_token(admission,native_env)
  if owner_layout_selection is not None and owner_layout_selection.get('plan_sha256'):
   launch_config['owner_layout_selection']=owner_layout_selection
  soft_profile=(_profile_soft_deadline and _profile_isolated and _profile_deadline is not None
                and _profile_layers is not None and segmented
                and _path_targets is None and not save_all_states
                and capabilities.get('graph_profile_soft_deadline_v1') is True)
  def pilot_timeout_error():
   return PilotWallDeadline() if soft_profile else RuntimeError('AUTOTUNE_PILOT_WALL_DEADLINE')
  spawned_unix=[];soft_ms_by_rank=[]
  window=None
  if soft_profile or _resident_owner_pilot is not None:
   from .pilot_timing import PilotWindow,launch_geometry
   from .generic_session import owner_control_seconds
   geometry=launch_geometry(admission,_resident_owner_pilot,backend=memory_backend,
                            preset=memory_preset,strategy=segment_strategy,archive=save_all_states)
   history=[] if _profile_observations is None else _profile_observations.setdefault(geometry,[])
   if _resident_owner_pilot is None:
    # With no matching trial yet, the just completed isolated planning
    # process supplies an observable control turnaround, not a layer rate.
    control=admission_seconds if accepted is None else None
    source='current_native_query'
   else:
    control=owner_control_seconds(_resident_owner_pilot.selection)
    source='current_resident_inventory'
   window=PilotWindow(_profile_deadline,history,control=control,source=source)
   window.admit(time.monotonic())
  if _path_targets is not None and _path_deadline is not None:
   # Placement and fresh graph admission share the path query's deadline.
   # Decline before creating a rank directory. Zero on the wire is unlimited.
   seconds=int(_path_deadline-time.perf_counter())
   if seconds<=0:
    from .path_search import _path_preflight_stop
    return _path_preflight_stop('WORK_DEADLINE',len(devices),_path_window,reason='TIME_LIMIT')
   max_seconds=seconds if max_seconds is None else min(max_seconds,seconds)
  if tmpfs_history:
   refusal=local_tmpfs_refusal(native_env,len(devices))
   if refusal is not None:raise NativeGraphAdmissionError(refusal,refusal)
  output.mkdir();configuration=output/'launch.json';configuration.write_text(json.dumps(launch_config));bootstrap=Path(temporary)/'nccl-id';jobs=[];logs=[];failure=None;selection=None;started=time.monotonic()
  history_root=None
  submitting=False
  if _path_targets is not None:
   from contextlib import ExitStack
   from .gpu_memory import sample_local_peak
   path_sampling=ExitStack()
  try:
   if _profile_deadline is not None and time.monotonic()>=_profile_deadline:raise pilot_timeout_error()
   from .generic_session import launch_group_selection
   if _resident_owner_pilot is not None:selection=_resident_owner_pilot.selection
   elif not _profile_isolated:selection=launch_group_selection(str(native),devices,native_env)
   if tmpfs_history:
    # Preserve the shared mount in admission and recipe identity. Only the
    # submitted jobs use this private directory, including detached pilots.
    try:history_root=tempfile.mkdtemp(prefix='mgbfs-history-',dir=native_env[_COLD_HISTORY_ENV[0]])
    except OSError as error:
     import errno
     if error.errno in (errno.ENOSPC,errno.EDQUOT):code='EXACT_HISTORY_TMPFS_LIMIT'
     elif error.errno in (errno.EACCES,errno.ENOENT,errno.ENOTDIR,errno.EROFS):code='EXACT_HISTORY_TMPFS_DIRECTORY'
     else:raise
     raise NativeGraphAdmissionError(code,code) from error
   if _path_targets is not None:
    path_sample=path_sampling.enter_context(sample_local_peak(devices,native_env))
   # Convert once per cohort, after admission and worker setup. Every
   # rank must receive the same limit even across a clock tick.
   max_seconds=launch_seconds(max_seconds,_work_deadline)
   for rank in range(len(devices)):
    if _profile_deadline is not None and time.monotonic()>=_profile_deadline:raise pilot_timeout_error()
    log=(output/f'rank-{rank}.log').open('w');logs.append(log)
    env=_rank_environment(native_env,devices,rank,output/f'rank-{rank}.phase.json')
    # This variable belongs to one capability-checked count pilot only.
    env.pop(_PROFILE_SOFT_DEADLINE_ENV,None)
    if history_root is not None:env[_COLD_HISTORY_ENV[0]]=history_root
    from .generic_session import launch as launch_rank
    argv=[str(native),'graph-rank',str(definition),str(configuration),str(rank),str(bootstrap),str(output/f'rank-{rank}'),str(wire(max_seconds))]
    if _profile_isolated:
     if soft_profile:
      now=time.monotonic()
      if now>=_profile_deadline:raise PilotWallDeadline()
      soft_ms=window.native_milliseconds(now)
      if soft_ms is not None:env[_PROFILE_SOFT_DEADLINE_ENV]=str(soft_ms)
      soft_ms_by_rank.append(soft_ms);spawned_unix.append(time.time())
     jobs.append(subprocess.Popen(argv,env=env,stdout=log,stderr=subprocess.STDOUT))
    else:
     # Submission can fail after the worker has accepted its command
     # but before Python obtains the job handle.
     submitting=True
     jobs.append(launch_rank(argv,env,log,devices,_selection=selection))
   if _profile_layers is not None:submitted_at=time.monotonic()
   pilot_cancel_sent=_supervise_rank_jobs(jobs,output,started,max_seconds,deadline=_profile_deadline,
                        deadline_error=pilot_timeout_error,
                        cancel_at=None if _resident_owner_pilot is None else _resident_owner_pilot.cancel_at,
                        **({'pilot_window':window,'pilot_devices':devices} if _resident_owner_pilot is not None else {}),
                        **({'path_admission':True} if path_admission else {}))
   if _profile_layers is not None:joined_at=time.monotonic()
   if soft_profile and time.monotonic()>=_profile_deadline:raise PilotWallDeadline()

  except BaseException as error:
   failure=error
   if soft_profile and isinstance(error,PilotWallDeadline):
    error.diagnostics=dict(admission_wall_seconds=admission_seconds,launch_wall_seconds=time.monotonic()-started,
                           soft_deadline_ms_by_rank=soft_ms_by_rank,pilot_timing=window.evidence(),
                           rank_phases=_pilot_rank_phases(jobs,output,devices,spawned_unix))
   _capture_rank_failure(jobs,output,error,when='before_cleanup')
   if (tmpfs_history and isinstance(error,RuntimeError)
       and str(error).startswith('NATIVE_DISTRIBUTED_RANK_FAILED ')):
    code=_tmpfs_configuration_refusal(jobs,output,devices,selection,bootstrap,_profile_deadline)
    if code is not None:
     failure=NativeGraphAdmissionError(str(error),code)
     raise failure from error
   raise
  finally:
   if _path_targets is not None:path_sampling.close()
   portfolio_pilot=_resident_owner_pilot is not None and _resident_owner_pilot.communicator_warm is not None
   tmpfs_refusal=(tmpfs_history and isinstance(failure,NativeGraphAdmissionError)
                  and failure.native_code in _TMPFS_CONFIG_REFUSALS)
   preseed_refusal=(tmpfs_refusal or (isinstance(failure,NativeGraphAdmissionError)
                    and failure.native_code in _RANK_MEMORY_REFUSALS
                    and (_profile_layers is None or portfolio_pilot) and _path_targets is None))
   path_refusal=(path_admission and isinstance(failure,NativeGraphAdmissionError)
                 and _path_memory_agreement(jobs,output,devices,selection,bootstrap,failure.native_code,_path_deadline))
   if failure is not None and selection is not None and (jobs or submitting):
    from .generic_session import invalidate_launch_group
    if _resident_owner_pilot is not None:
     survivors=invalidate_launch_group(selection,_resident_owner_pilot.cleanup_deadline,
                                       recover_preseed=preseed_refusal)
     if isinstance(failure,RuntimeError) and str(failure)=='AUTOTUNE_PILOT_WALL_DEADLINE':
      # A resident pilot that did not acknowledge cancellation invalidated
      # the production group; the selector must not continue with cyclic.
      failure.args=('OWNER_LAYOUT_RESIDENT_PILOT_DRAIN_FAILED',)
    else:survivors=invalidate_launch_group(selection,recover_preseed=preseed_refusal or path_refusal)
    if history_root is not None:
     # A stale generation can decline invalidation, and launch may have
     # submitted work before returning a job handle. Check the captured ranks.
     survivors=sorted(set(survivors)|{w.process.pid for w in selection[2] if w.process.poll() is None})
    for job in jobs:
     try:job.poll() # Flush the last resident response and log to the failed receipt.
     except Exception:pass # Keep the reported failure if its response is unreadable.
   else:
    if _profile_isolated and _profile_deadline is not None:
     cleanup=(_profile_options or {}).get('startup_deadline')
     survivors=_stop_rank_jobs(jobs,deadline=_profile_deadline if cleanup is None else cleanup)
    else:survivors=_stop_rank_jobs(jobs)
   cleanup_error=None
   note=None
   if survivors:
    note='DISTRIBUTED_TEARDOWN_INCOMPLETE pids='+repr(survivors)
    if history_root is not None:note+='; tmpfs history retained at '+history_root
   elif history_root is not None:
    # A successful resident response follows the native job's history drop.
    # Detached jobs and failed resident generations must first exit.
    try:shutil.rmtree(history_root)
    except FileNotFoundError:pass
    except OSError as error:note=f'EXACT_HISTORY_TMPFS_CLEANUP_FAILED directory={history_root}: {error}'
   if note is not None:
    if failure is not None:failure.args=(str(failure)+'; '+note,)
    else:cleanup_error=RuntimeError(note)
   if failure is not None:capture=_capture_rank_failure(jobs,output,failure,when='after_cleanup')
   for log in logs:log.close()
   if (preseed_refusal and jobs and note is None
       and (selection is None or
            (not selection[0].poisoned and all(w.process.poll() is not None for w in selection[2])))):
    failure.drained_rank_output=output
   if (path_refusal and note is None and capture and capture.get('status')=='CAPTURED'
       and all('phase.json' in row['files'] and not row['capture_errors'] for row in capture['ranks'])
       and (selection is None or
       (not selection[0].poisoned and not selection[0].workers and selection[0].generation==selection[1]
        and all(w.process.poll() is not None for w in selection[2])))):
    failure.drained_rank_output=output
    failure.drained_path_devices=tuple(devices)
   if tmpfs_refusal and jobs and failure.drained_rank_output is None:
    raise RuntimeError('EXACT_HISTORY_TMPFS_TEARDOWN_UNVERIFIED') from failure
   if cleanup_error is not None:raise cleanup_error
  try:
   if _path_targets is not None:
    try:
     replies=[json.loads((output/f'rank-{rank}'/'path.json').read_text()) for rank in range(len(devices))]
    except (OSError, ValueError) as error:
     raise RuntimeError('NATIVE_DISTRIBUTED_PATH_RECEIPT_INVALID') from error
    if any(not isinstance(reply,dict) for reply in replies):
     raise RuntimeError('NATIVE_DISTRIBUTED_PATH_RECEIPT_INVALID')
    if _path_window is not None:
     from .path_search import _agree_window_receipts
     result=_agree_window_receipts(replies,bidirectional=_path_bidirectional,max_length=_path_window['max_length'])
    else:
     if not replies or any(reply!=replies[0] for reply in replies[1:]):
      raise RuntimeError('NATIVE_DISTRIBUTED_PATH_CONSENSUS_MISMATCH')
     result=replies[0]
     from .path_search import _validate_native_nearest_receipt
     _validate_native_nearest_receipt(result,len(_path_targets),graph.generator_count)
    if communication is not None and communication.get('status')=='VERIFIED':
     from .generic_session import _active
     from .nccl_preflight import bind_communication_group
     bind_communication_group(_active)
    from .generic_session import path_workspace
    from .distributed_launch import _with_local_path_peak
    result=dict(result, native_workspace={'ranks':[path_workspace(job) for job in jobs]})
    from .path_capacity import with_path_packet_geometry
    result=with_path_packet_geometry(result,launch_config,native_env,graph.generator_count)
    return _with_local_path_peak(result,path_sample,len(devices))
   if _profile_layers is not None:collect_at=time.monotonic()
   parts=[_receipt(output/f'rank-{rank}',digest) for rank in range(len(devices))]
   from .traversal_receipt import (merge_rank_traversal, merge_terminal_evidence,
                                  read_terminal_evidence, write_terminal_evidence)
   snapshots=[json.loads((output/f'rank-{rank}'/'states.json').read_text()) for rank in range(len(devices))]
   receipt_plan=dict(devices=devices,rank_plans=admission.get('rank_plans',[admission['plan']]*len(devices)),
                     owner_cuts=admission.get('owner_cuts'))
   report,states=merge_rank_traversal(parts,snapshots,receipt_plan,error_prefix='DISTRIBUTED',
      segmented=segmented,bitmap=native_env.get('MGBFS_EXPERIMENTAL_BITMAP')=='1',sample_limit_field=True)
   if any(part.get('terminal_states_sha256') is not None for part in parts):
    evidence=[read_terminal_evidence(output/f'rank-{rank}',part) for rank,part in enumerate(parts)]
    write_terminal_evidence(output,merge_terminal_evidence(report,evidence))
   if save_all_states:
    from .traversal_receipt import read_rank_state_archive, write_state_archive
    archive_budget=native_env.get(STATE_ARCHIVE_DISK_ENV)
    rank_archives=[read_rank_state_archive(output/f'rank-{rank}',part,disk_budget=archive_budget)
                   for rank,part in enumerate(parts)]
    write_state_archive(output,report,rank_archives)
   (output/'states.json').write_bytes(json.dumps(states).encode())
   merged_at=time.monotonic()
   report.update(rank_receipts=[f'rank-{r}/report.json' for r in range(len(devices))],
                 launch_wall_seconds=merged_at-started,rank_worker_pids=[p.pid for p in jobs],
                 scope='single host general exact retained-history path; bounded profile evidence in autotune receipt when enabled; larger hardware not verified')
   if _profile_layers is not None:
    # Parent intervals partition launch_wall_seconds. Child clocks overlap
    # these intervals and never establish committed work or a speed ranking.
    report['pilot_launch_phases']=dict(submit_seconds=submitted_at-started,
     supervise_seconds=joined_at-submitted_at,cleanup_seconds=collect_at-joined_at,
     merge_seconds=merged_at-collect_at)
    if soft_profile:
     report['pilot_launch_phases']['rank_milestones']=_pilot_rank_phases(jobs,output,devices,spawned_unix)
   if _profile_isolated:
    report.update(pilot_admission_wall_seconds=admission_seconds,pilot_launch_mode='isolated')
   if soft_profile:
    report.update(pilot_soft_deadline_ms_by_rank=soft_ms_by_rank,pilot_native_setup_seconds=report['setup_seconds'])
   if _resident_owner_pilot is not None:
    hits=[(job.response or {}).get('cache',{}).get('comm_hits') for job in jobs]
    expected=_resident_owner_pilot.communicator_warm
    if expected is not None and any(type(hit) is not int or hit!=int(expected) for hit in hits):
     raise RuntimeError('OWNER_LAYOUT_RESIDENT_COMMUNICATOR_MISMATCH')
    report.update(pilot_admission_wall_seconds=admission_seconds,pilot_launch_mode='resident',
                  pilot_communicator_reused_by_rank=[hit==1 for hit in hits])
    if pilot_cancel_sent and report.get('reason')=='CANCELLED':
     report['pilot_cancel_at_budget']=True
   if window is not None:report['pilot_timing']=window.evidence()
   if profile:report['autotune']=profile;report['profile_status']=profile['status']
   (output/'report.json.tmp').write_text(json.dumps(report,indent=2));(output/'report.json.tmp').replace(output/'report.json')
   result=finish(_receipt(output,digest),admission.get('weighted_dense_owner_ends'),admission.get('bitmap_rotation_rank'))
   if archive_exchange_env is not None and getattr(_resident_owner_pilot,'cold_archive_probe_depth',None) is not None:
    from .nccl_preflight import remember_archive_exchange
    remember_archive_exchange(selection,archive_exchange_env,graph,result)
  except BaseException:
   from .generic_session import invalidate_launch_group
   if _resident_owner_pilot is not None:invalidate_launch_group(selection,_resident_owner_pilot.cleanup_deadline)
   else:invalidate_launch_group(selection)
   raise
  if window is not None:
   finished=time.monotonic()
   window.record(parts,started,finished,archive=save_all_states)
   if finished>=_profile_deadline:
    # All replies were verified. A late receipt is not usable evidence
    # for this lease, but a healthy acknowledged group remains reusable.
    raise PilotWallDeadline()
  return result


def _run_specialized_admitted(graph,output,native,env,devices,capacity,max_seconds,backend,batch,profile_layers,profile):
 from .specialized import admit_specialized,match_lrx,run_specialized,exact_specialized_supported
 if not exact_specialized_supported(graph):raise RuntimeError('SPECIALIZED_LOSSLESS_KEY_DOMAIN_UNSUPPORTED: no proved injective key for this graph')
 if match_lrx(graph) is None:raise ValueError('SPECIALIZED_GRAPH_UNSUPPORTED')
 output=Path(output).absolute();output.parent.mkdir(parents=True,exist_ok=True)
 if output.exists():raise FileExistsError(output)
 started=time.monotonic()
 with tempfile.TemporaryDirectory(prefix='mgbfs-specialized-admit-',dir=output.parent) as temporary:
  definition=Path(temporary)/'definition.json';definition.write_text(graph.to_json());selection='auto' if devices is None else ','.join(map(str,devices))
  probe=native_query([native,'graph-info',str(definition),selection,'1'],capture_output=True,text=True,env=env)
  check_graph_admission(probe)
  inventory=json.loads(probe.stdout)
  if inventory['graph_digest']!=graph.digest():raise RuntimeError('GRAPH_ADMISSION_IDENTITY')
  selected=inventory['devices'];mode='HASH' if backend=='shard_ab_hash' else 'SORT_MERGE'
  from .transport import select_peer_transport
  request=('lsa' if profile['specialized_transport']=='NCCL_LSA' else 'host') if profile and profile.get('specialized_transport') else env.get('MGBFS_PEER_TRANSPORT','auto')
  decision=select_peer_transport(native,env,selected,Path(temporary)/'transport',request=request,seconds=60 if max_seconds is None else max_seconds)
  env=dict(env,MGBFS_SPECIALIZED_TRANSPORT=decision['selected'])
  if decision['selected']=='NCCL_LSA':env['NCCL_CUMEM_ENABLE']='1'
  plan=admit_specialized(graph,native,env,selected,Path(temporary)/'queries',capacity=capacity,mode=mode,seconds=60 if max_seconds is None else max(1,max_seconds-(time.monotonic()-started)))
  actual_batch=plan['batch'] if batch is None else batch
  if actual_batch!=plan['batch']:raise ValueError('SPECIALIZED_BATCH_REQUIRES_MATCHED_ADMISSION')
  report=run_specialized(graph,output,native=native,env=env,devices=selected,capacity=plan['capacity'],batch=actual_batch,max_seconds=remaining_work(max_seconds,time.monotonic()-started),mode=mode,profile_layers=profile_layers)
  report['plan'].update(plan);report['startup_admission_seconds']=time.monotonic()-started-report['launch_wall_seconds']
  report['transport_selection']=decision
  if profile:report['autotune']=profile
  (output/'report.json').write_text(json.dumps(report,indent=2));return _receipt(output,graph.digest())
