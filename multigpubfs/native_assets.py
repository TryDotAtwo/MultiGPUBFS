"""Pinned precompiled native components, with an atomic user-local cache.

This module never patches a driver, invokes a compiler or retries a BFS.
Only a native request prepares components; importing the library is offline.
"""
import contextlib,hashlib,json,os,platform,re,shutil,subprocess,sys,tarfile,tempfile,time,urllib.error,urllib.request
from http.client import IncompleteRead
import ssl
from pathlib import Path,PurePosixPath

LAYOUT_SCHEMA=1
class AssetError(RuntimeError):pass
class DriverCompatibilityError(AssetError):pass

DRIVER_ENV_KEYS=('CUDA_VISIBLE_DEVICES','NVIDIA_VISIBLE_DEVICES','CUDA_DEVICE_ORDER',
                 'CUDA_FORCE_PTX_JIT','CUDA_DISABLE_PTX_JIT','CUDA_FORCE_JIT','CUDA_DISABLE_JIT',
                 'LD_LIBRARY_PATH','LD_PRELOAD','LD_AUDIT')
_SYSTEM_DRIVER_DIR=Path('/usr/lib/x86_64-linux-gnu')

def toolkit_driver_api(version):
 match=re.match(r'^(\d+)\.(\d+)(?:\.|$)', version or '')
 return 1000*int(match[1])+10*int(match[2]) if match else None

def _driver_api(hardware,minimum):
 version=hardware.get('driver_api')
 if type(version) is not int:raise AssetError('NATIVE_ASSET_HARDWARE_RESPONSE')
 if version<minimum:
  raise DriverCompatibilityError(f'NATIVE_ASSET_DRIVER_UNSUPPORTED: CUDA driver API {version} is older than the required {minimum}')
 return version

def _device_architectures(hardware,selected=None):
 devices=hardware.get('devices',[])
 if not devices or len(devices)>128 or {d.get('logical_id') for d in devices}!=set(range(len(devices))):
  raise AssetError('NATIVE_ASSET_NO_VISIBLE_GPU: run inside the allocated CUDA GPU job')
 if selected is not None:
  if not selected or any(device not in range(len(devices)) for device in selected):
   raise AssetError(f'NATIVE_ASSET_DEVICE_NOT_VISIBLE: requested {selected!r}, {len(devices)} CUDA GPUs visible')
  devices=[d for d in devices if d['logical_id'] in selected]
 caps=[]
 for d in devices:
  cc=d.get('compute_capability')
  if not isinstance(cc,list) or len(cc)!=2 or any(type(v) is not int or v<0 for v in cc):
   raise AssetError('NATIVE_ASSET_COMPUTE_CAPABILITY')
  caps.append(10*cc[0]+cc[1])
 return sorted(set(caps))

def _jit_policy(env):
 force=env.get('CUDA_FORCE_PTX_JIT',env.get('CUDA_FORCE_JIT'))=='1'
 disable=env.get('CUDA_DISABLE_PTX_JIT',env.get('CUDA_DISABLE_JIT'))=='1'
 if force and disable:raise AssetError('NATIVE_ASSET_JIT_FLAGS_CONFLICT: enable or disable CUDA PTX JIT, or unset both settings')
 return force,disable

def check_cuda_images(build,caps,driver,toolkit,env):
 force,disable=_jit_policy(env)
 cubins=build.get('architectures',[])
 ptx=build.get('ptx_architectures',[])
 jit_api=toolkit_driver_api(build.get('cuda_toolkit') or toolkit)
 missing=[];requires_jit=[]
 for cc in caps:
  if not force and any(a//10==cc//10 and a<=cc for a in cubins):continue
  if not disable and any(a<=cc for a in ptx):requires_jit.append(cc)
  else:missing.append(cc)
 if missing:
  raise AssetError('NATIVE_ASSET_ARCHITECTURE_UNSUPPORTED: no compatible CUDA image under the current JIT settings for '+','.join(f'SM{cc}' for cc in missing))
 if requires_jit and jit_api is not None and driver<jit_api:
  raise DriverCompatibilityError(f'NATIVE_ASSET_PTX_DRIVER_UNSUPPORTED: CUDA driver API {driver}, PTX requires {jit_api} for '+','.join(f'SM{cc}' for cc in requires_jit))

def loader_with_driver(env,directory=None,*,after=None):
 result=dict(env)
 if directory is not None:
  inherited=result.get('LD_LIBRARY_PATH');paths=inherited.split(os.pathsep) if inherited else []
  if str(directory) in paths:paths.remove(str(directory))
  position=1 if paths and paths[0]==str(after) else 0
  paths.insert(position,str(directory))
  result['LD_LIBRARY_PATH']=os.pathsep.join(paths)
 return result

def driver_library_stamp(directory):
 if directory is None:return None
 try:
  path=(directory/'libcuda.so.1').resolve(strict=True)
  stamp=path.stat()
  return (path,stamp.st_dev,stamp.st_ino,stamp.st_size,stamp.st_mtime_ns)
 except OSError:return None

def _compat_directories(toolkit):
 candidates=[];seen=set()
 for root in Path('/usr/local').glob('cuda-*'):
  version=toolkit_driver_api(root.name.removeprefix('cuda-'))
  library=root/'compat/libcuda.so.1'
  if version is not None and library.is_file():
   candidates.append((version==toolkit_driver_api(toolkit),version,library.parent))
 for _,_,directory in sorted(candidates,reverse=True):
  identity=(directory/'libcuda.so.1').resolve()
  if identity not in seen:
   seen.add(identity)
   yield directory
 directory=Path('/usr/local/cuda/compat');library=directory/'libcuda.so.1'
 if library.is_file() and library.resolve() not in seen:yield directory

def _probe_command(*args):
 # The probe uses only ctypes, json and sys. Running it directly avoids
 # loading the package and its full scheduler in every diagnostic process.
 return [sys.executable,'-I','-S',str(Path(__file__).resolve().with_name('_native_hardware.py')),*args]

def compatible_driver(validate,env,toolkit,*,runtime=None,after=None):
 """Use the working host driver, or a preinstalled NVIDIA driver compatibility package."""
 deadline=time.monotonic()+20
 def probe(candidate):
  remaining=deadline-time.monotonic()
  if remaining<=0:raise AssetError('NATIVE_ASSET_PROBE_TIMEOUT: CUDA driver selection exceeded its deadline')
  command=None if runtime is None else _probe_command(str(runtime))
  hardware=run_hardware_probe(command,timeout=remaining,env=candidate)
  validate(hardware)
  return hardware
 try:return probe(env),None
 except DriverCompatibilityError as error:
  failure=error
 # A compat directory may already be present *behind* a rejected host
 # driver. Test the reordered search path, retaining the bundled runtime
 # first. Distinct installed candidates share the original probe deadline.
 for directory in _compat_directories(toolkit):
  candidate=loader_with_driver(env,directory,after=after)
  if candidate['LD_LIBRARY_PATH']==env.get('LD_LIBRARY_PATH'):continue
  try:return probe(candidate),directory
  except DriverCompatibilityError as error:failure=error
 raise DriverCompatibilityError(f'{failure}; update the host NVIDIA driver to one that supports the GPU and CUDA {toolkit}, or expose an NVIDIA-supported cuda-compat package on a compatible system') from failure

def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()
def canonical(value):return (json.dumps(value,sort_keys=True,separators=(',',':'))+'\n').encode()
def safe_path(name):
 p=PurePosixPath(name)
 if not name or not p.parts or p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name or p.as_posix()!=name:raise AssetError('NATIVE_ASSET_ARCHIVE_PATH '+name)
 return p
def checksum(value):return isinstance(value,str) and re.fullmatch('[0-9a-f]{64}',value) is not None
def _asset_file(root,name,info):
 safe_path(name);root=Path(root);path=root/name
 if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():raise AssetError('NATIVE_ASSET_ARCHIVE_SYMLINK '+name)
 if not path.is_file() or path.stat().st_size!=info['size']:raise AssetError('NATIVE_ASSET_SIZE '+name)
 return path
def checked_file(root,name,info,*,publish_as=None):
 path=_asset_file(root,name,info)
 if publish_as is None:actual=digest(path)
 else:
  from .native_distribution import _file_digest
  actual=_file_digest(path,publish_as=publish_as)
 if actual!=info['sha256']:raise AssetError('NATIVE_ASSET_CHECKSUM '+name)
 return path

_probe_blocked=False
def _stop_hardware_probe(process,owned_group):
 if owned_group:
  from .deep_diagnostics import bounded_stop
  return bounded_stop(process)['complete']
 # Nested probes inherit the diagnostic group; never kill that group here.
 for method in ('terminate','kill'):
  if process.poll() is not None:return True
  try:getattr(process,method)()
  except ProcessLookupError:return True
  try:process.wait(timeout=1)
  except subprocess.TimeoutExpired:pass
 return process.poll() is not None

def run_hardware_probe(command=None,timeout=20,*,env=None):
 global _probe_blocked
 if _probe_blocked:raise AssetError('OWNED_DIAGNOSTIC_PROCESS_COULD_NOT_BE_REAPED: no more hardware probes')
 command=command or _probe_command()
 owned_group=os.name=='posix' and not os.environ.get('MGBFS_DIAGNOSTIC_TRACE_FILE')
 p=subprocess.Popen(command,env=env,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,start_new_session=owned_group)
 try:
  try:out,err=p.communicate(timeout=timeout)
  except subprocess.TimeoutExpired as error:
   if not _stop_hardware_probe(p,owned_group):
    _probe_blocked=True;raise AssetError('NATIVE_ASSET_PROBE_TIMEOUT OWNED_DIAGNOSTIC_PROCESS_COULD_NOT_BE_REAPED') from error
   raise AssetError('NATIVE_ASSET_PROBE_TIMEOUT: CUDA hardware discovery exceeded its separate deadline') from error
  if p.returncode:
   try:failure=json.loads(out)
   except ValueError:failure=None
   if isinstance(failure,dict) and isinstance(failure.get('driver_error'),str):
    raise DriverCompatibilityError('NATIVE_ASSET_DRIVER_UNAVAILABLE: '+failure['driver_error'][-4000:])
   raise AssetError('NATIVE_ASSET_HARDWARE_UNAVAILABLE: '+(err or out)[-4000:])
  try:value=json.loads(out)
  except ValueError as error:raise AssetError('NATIVE_ASSET_HARDWARE_RESPONSE') from error
  if not isinstance(value,dict):raise AssetError('NATIVE_ASSET_HARDWARE_RESPONSE')
  return value
 finally:
  if p.poll() is None and not _stop_hardware_probe(p,owned_group):_probe_blocked=True
  for stream in (p.stdout,p.stderr):
   if stream:stream.close()

class AssetManager:
 def __init__(self,index,cache,*,opener=None,timeout=600):
  self.index=index;self.cache=Path(cache).expanduser().resolve();self.opener=opener or urllib.request.urlopen;self.timeout=timeout;self.events=[]
  if index.get('schema')!=1 or index.get('platform')!='linux_x86_64' or not re.fullmatch('[a-z0-9_-]+',index.get('id','')):raise AssetError('NATIVE_ASSET_INDEX_SCHEMA')
  if not isinstance(timeout,(int,float)) or not 0<timeout<=1800:raise AssetError('NATIVE_ASSET_TIMEOUT')
  components=index.get('components',{})
  for name,c in components.items():
   if not re.fullmatch('[a-z0-9_-]+',name):raise AssetError('NATIVE_ASSET_COMPONENT_ID')
   url=c.get('url','')
   if not re.fullmatch(r'https://github\.com/TryDotAtwo/MultiGPUBFS/releases/download/[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+\.tar\.gz',url):raise AssetError('NATIVE_ASSET_URL '+name)
   if not checksum(c.get('sha256')) or type(c.get('size')) is not int or not 0<c['size']<=1_500_000_000:raise AssetError('NATIVE_ASSET_INDEX_CHECKSUM '+name)
   if not c.get('files') or len(c['files'])>256:raise AssetError('NATIVE_ASSET_INDEX_FILES '+name)
   for path,f in c['files'].items():
    safe_path(path)
    if not checksum(f.get('sha256')) or type(f.get('size')) is not int or not 0<=f['size']<=2_000_000_000 or f.get('mode') not in (0o644,0o755):raise AssetError('NATIVE_ASSET_INDEX_FILE '+path)
  refs=[index.get('common'),*([index['executable']] if 'executable' in index else []),*index.get('production',{}).values(),*index.get('diagnostics',{}).values()]
  if not refs or any(x not in components for x in refs):raise AssetError('NATIVE_ASSET_INDEX_REFERENCE')
  core=components[index['common']]['files']
  if not {'bin/mgbfs','lib/libcudart.so.12','lib/libnccl.so.2'}<=set(core) or not any(p.startswith('licenses/') for p in core):raise AssetError('NATIVE_ASSET_COMMON_LAYOUT')
  # A newer target may need a newer CLI while other architectures retain their
  # existing verified pair. Never attach a different source's contrast library.
  self.profiles=index.get('runtime_profiles',{})
  if not isinstance(self.profiles,dict) or not set(self.profiles)<=set(index['production'].values()):raise AssetError('NATIVE_ASSET_RUNTIME_PROFILE')
  executable_refs=[index['executable']] if 'executable' in index else []
  for selected,profile in self.profiles.items():
   if not isinstance(profile,dict) or set(profile)-{'executable','native_metadata','diagnostics','universal'}:raise AssetError('NATIVE_ASSET_RUNTIME_PROFILE')
   executable=profile.get('executable');metadata=profile.get('native_metadata',{})
   if executable not in components or not isinstance(metadata,dict) or set(metadata)-{'native_binary_source_commit'}:raise AssetError('NATIVE_ASSET_RUNTIME_PROFILE_EXECUTABLE')
   origin=metadata.get('native_binary_source_commit')
   if not isinstance(origin,str) or not re.fullmatch('[0-9a-f]{40}',origin) or components[executable].get('build',{}).get('source_commit')!=origin:raise AssetError('NATIVE_ASSET_RUNTIME_PROFILE_PROVENANCE')
   executable_refs.append(executable)
   controls=profile.get('diagnostics',{})
   if not isinstance(controls,dict) or any(not re.fullmatch('[a-z0-9_-]+',name) or component not in components for name,component in controls.items()):raise AssetError('NATIVE_ASSET_RUNTIME_PROFILE_CONTROLS')
   if profile.get('universal') is not None and profile['universal'] not in components:raise AssetError('NATIVE_ASSET_RUNTIME_PROFILE_CONTROLS')
  for executable in executable_refs:
   cli=components[executable]['files']
   if set(cli)!={'bin/mgbfs'} or cli['bin/mgbfs']['mode']!=0o755:raise AssetError('NATIVE_ASSET_EXECUTABLE_LAYOUT')
  kernels=set()
  for target,name in index['production'].items():
   build=components[name].get('build',{})
   if build.get('runtime')!='Shared':raise AssetError('NATIVE_ASSET_NATIVE_TARGET_MISMATCH')
   if target!='universal':
    architectures=build.get('architectures')
    # A named SM may share the pinned universal pair only with native
    # coverage. A plausible PTX fallback does not satisfy an SM pin.
    alias=name==index['production'].get('universal') and name in self.profiles
    if architectures!=[int(target)] and not (alias and isinstance(architectures,list) and int(target) in architectures):
     raise AssetError('NATIVE_ASSET_NATIVE_TARGET_MISMATCH')
  for name in [*index['production'].values(),*index['diagnostics'].values()]:
   build=components[name].get('build',{});fingerprint=build.get('cuda_kernel_source_sha256')
   if not checksum(fingerprint) or 'libmgbfs_cuda.so' not in components[name]['files']:raise AssetError('NATIVE_ASSET_BUILD_PROVENANCE')
   if name not in self.profiles:kernels.add(fingerprint)
  if len(kernels)>1:raise AssetError('NATIVE_ASSET_KERNEL_INPUT_MISMATCH')
  for selected in set(index['production'].values()):
   fingerprint=components[selected]['build']['cuda_kernel_source_sha256']
   for name in self._controls(selected).values():
    build=components[name].get('build',{})
    if build.get('cuda_kernel_source_sha256')!=fingerprint or 'libmgbfs_cuda.so' not in components[name]['files']:raise AssetError('NATIVE_ASSET_RUNTIME_PROFILE_KERNEL_MISMATCH')
  self.identity=hashlib.sha256(canonical(index)).hexdigest()
 def _cached_inputs(self,selected):
  # Only a proposal hint. prepare() still verifies every selected file.
  if self._bundle(selected).is_dir():return True
  names=(self.index['common'],selected,self._executable(selected))
  return all((self.cache/'components'/self.index['components'][n]['sha256']).is_dir()
             for n in names if n)
 def _bundle(self,selected):
  return self.cache/'bundles'/(self.identity+'-v'+str(LAYOUT_SCHEMA)+'-'+selected)
 def _executable(self,selected):
  return self.profiles.get(selected,{}).get('executable',self.index.get('executable'))
 def _controls(self,selected):
  profile=self.profiles.get(selected)
  if profile is not None:
   return {**profile.get('diagnostics',{}),**({'shared-universal':profile['universal']} if profile.get('universal') else {})}
  controls=dict(self.index['diagnostics']);universal=self.index['production'].get('universal')
  if universal and self.index['components'][universal]['build']['cuda_kernel_source_sha256']==self.index['components'][selected]['build']['cuda_kernel_source_sha256']:
   controls['shared-universal']=universal
  return controls
 def _remaining(self,deadline):
  remaining=deadline-time.monotonic()
  if remaining<=0:raise AssetError('NATIVE_ASSET_DOWNLOAD_TIMEOUT: component preparation exceeded its separate deadline')
  return remaining
 @contextlib.contextmanager
 def _lock(self,name,deadline):
  import fcntl
  folder=self.cache/'locks';folder.mkdir(parents=True,exist_ok=True);path=folder/(name+'.lock')
  if path.is_symlink():raise AssetError('NATIVE_ASSET_CACHE_SYMLINK')
  with path.open('a+b') as f:
   while True:
    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);break
    except BlockingIOError:self._remaining(deadline);time.sleep(.05)
   try:yield
   finally:fcntl.flock(f,fcntl.LOCK_UN)
 def compatible_groups(self,hardware,requested):
  """Maximal ordinal pools sharing a published image, without any download."""
  driver=_driver_api(hardware,self.index.get('driver_minimum',12000))
  caps=[_device_architectures(hardware,(i,))[0] for i in range(len(hardware['devices']))]
  force,_=_jit_policy(os.environ)
  groups=set()
  for key,name in self.index['production'].items():
   if key=='universal':
    build=self.index['components'][name]['build']
    visible=[]
    for i,cc in enumerate(caps):
     try:check_cuda_images(build,[cc],driver,self.index['native_metadata'].get('cuda_toolkit'),os.environ)
     except AssetError as error:
      if not str(error).startswith(('NATIVE_ASSET_ARCHITECTURE_UNSUPPORTED:', 'NATIVE_ASSET_PTX_DRIVER_UNSUPPORTED:')):raise
     else:visible.append(i)
    group=tuple(visible)
   elif not force:
    target=int(key)
    group=tuple(i for i,cc in enumerate(caps) if target//10==cc//10 and target<=cc)
   else:continue
   if len(group)>=requested:groups.add(group)
  return tuple(sorted(g for g in groups if not any(set(g)<set(h) for h in groups)))

 def select(self,hardware,*,universal=False,devices=None):
  driver=_driver_api(hardware,self.index.get('driver_minimum',12000))
  caps=_device_architectures(hardware,devices)
  force,_=_jit_policy(os.environ)
  if not universal and not force:
   candidates=[]
   for key,name in self.index['production'].items():
    if key=='universal':continue
    target=int(key)
    if all(target//10==cc//10 and target%10<=cc%10 for cc in caps):candidates.append((target,name))
   if candidates:return max(candidates)[1]
  name=self.index['production'].get('universal');build=self.index['components'].get(name,{}).get('build',{})
  if name:
   try:check_cuda_images(build,caps,driver,self.index['native_metadata'].get('cuda_toolkit'),os.environ)
   except DriverCompatibilityError:raise
   except AssetError as error:
    if not universal:raise
    raise AssetError('NATIVE_ASSET_CLUSTER_UNIVERSAL_UNSUPPORTED: '+str(error)) from error
   return name
  if universal:
   raise AssetError('NATIVE_ASSET_CLUSTER_UNIVERSAL_UNAVAILABLE: the package has no pinned universal component')
  raise AssetError('NATIVE_ASSET_ARCHITECTURE_UNSUPPORTED: no compatible published cubin/PTX component')
 def _download(self,name,c,part,offset,deadline,events):
  """Retry interrupted bodies under the component lock and original preparation deadline."""
  size=c['size']
  for attempt in range(3):
   headers={'User-Agent':'MultiGPUBFS/native-components','Accept-Encoding':'identity'}
   if offset:headers['Range']=f'bytes={offset}-'
   request=urllib.request.Request(c['url'],headers=headers)
   try:
    opened=self.opener(request,timeout=min(30,self._remaining(deadline)))
   except OSError as error:
    # A dropped connection before headers leaves the previous prefix intact.
    # Do not retry certificate failures, denied access or missing releases.
    cause=getattr(error,'reason',error)
    transient=(error.code in (408,502,503,504) if isinstance(error,urllib.error.HTTPError)
               else isinstance(cause,(ConnectionError,TimeoutError,ssl.SSLEOFError)))
    if not transient or attempt==2:raise
    if isinstance(error,urllib.error.HTTPError):error.close()
    time.sleep(min(.25*(2**attempt),self._remaining(deadline)))
    continue
   with opened as response:
    status=getattr(response,'status',200)
    headers=getattr(response,'headers',{})
    if status==206 and offset:
     if headers.get('Content-Range')!=f'bytes {offset}-{size-1}/{size}':
      raise AssetError('NATIVE_ASSET_RANGE '+name)
    elif status==200:
     if headers.get('Content-Range') is not None:raise AssetError('NATIVE_ASSET_RANGE '+name)
     offset=0  # A server ignoring Range sent a fresh body. Never append it.
    else:raise AssetError('NATIVE_ASSET_HTTP '+str(status)+' '+name)
    if headers.get('Content-Length') not in (None,str(size-offset)):
     raise AssetError('NATIVE_ASSET_SIZE '+name)
    with part.open('ab' if offset else 'wb') as out:
     interrupted=False
     while not interrupted:
      self._remaining(deadline)
      try:chunk=response.read(1<<20)
      except IncompleteRead as error:
       chunk=error.partial;interrupted=True
      except OSError:
       if attempt==2:raise
       break
      if not chunk:break
      if out.tell()+len(chunk)>size:raise AssetError('NATIVE_ASSET_SIZE '+name)
      out.write(chunk)
     out.flush();os.fsync(out.fileno())
     end=out.tell()
    events.append({'component':name,'downloaded_bytes':end-offset,'resumed_from_bytes':offset,'sha256':c['sha256']})
    self._remaining(deadline)
    if end==size:return
    # HTTPResponse.read(n) may signal a broken transfer with a short EOF.
    offset=end
  raise AssetError('NATIVE_ASSET_SIZE '+name)
 def _component(self,name,deadline,*,events=None,verify_in_bundle=()):
  c=self.index['components'][name];folder=self.cache/'components'/c['sha256']
  with self._lock('component-'+c['sha256'],deadline):
   if folder.is_symlink():raise AssetError('NATIVE_ASSET_CACHE_SYMLINK')
   if folder.exists():
    for p,f in c['files'].items():
     # A prefetched input used in this assembly is hashed after linking,
     # before publication. Validate its path, type and size before use.
     if p in verify_in_bundle:_asset_file(folder,p,f)
     else:checked_file(folder,p,f)
    return folder
   if os.environ.get('MGBFS_NATIVE_OFFLINE')=='1':raise AssetError('NATIVE_ASSET_OFFLINE_MISSING '+name)
   downloads=self.cache/'downloads';downloads.mkdir(parents=True,exist_ok=True);part=downloads/(c['sha256']+'.part')
   if part.is_symlink():raise AssetError('NATIVE_ASSET_CACHE_SYMLINK')
   offset=part.stat().st_size if part.exists() else 0
   if offset>c['size']:part.unlink();offset=0
   if offset<c['size']:
    print('NATIVE ASSET download '+name+' ('+str(c['size'])+' bytes)',flush=True)
    try:
     self._download(name,c,part,offset,deadline,self.events if events is None else events)
    except (OSError,urllib.error.URLError) as error:raise AssetError('NATIVE_ASSET_DOWNLOAD '+name+': '+str(error)) from error
   if part.stat().st_size!=c['size']:raise AssetError('NATIVE_ASSET_SIZE '+name)
   if digest(part)!=c['sha256']:part.unlink();raise AssetError('NATIVE_ASSET_CHECKSUM '+name)
   folder.parent.mkdir(parents=True,exist_ok=True)
   stage=Path(tempfile.mkdtemp(prefix='extract-',dir=folder.parent))
   try:
    seen=set()
    with tarfile.open(part,'r:gz') as archive:
     for member in archive:
      safe_path(member.name)
      if not member.isfile() or member.name in seen or member.name not in c['files']:raise AssetError('NATIVE_ASSET_ARCHIVE_MEMBER '+member.name)
      seen.add(member.name);f=c['files'][member.name]
      if member.size!=f['size']:raise AssetError('NATIVE_ASSET_ARCHIVE_SIZE '+member.name)
      target=stage/member.name;target.parent.mkdir(parents=True,exist_ok=True)
      with archive.extractfile(member) as src,target.open('wb') as dst:shutil.copyfileobj(src,dst,1<<20)
      checked_file(stage,member.name,f);target.chmod(f['mode'])
    if seen!=set(c['files']):raise AssetError('NATIVE_ASSET_ARCHIVE_MISSING '+name)
    os.replace(stage,folder);part.unlink()
   except (tarfile.TarError,EOFError) as error:raise AssetError('NATIVE_ASSET_ARCHIVE '+name+': '+str(error)) from error
   finally:
    if stage.exists():shutil.rmtree(stage)
  return folder
 def _components(self,names,deadline,*,transfers=None,verify_in_bundle=None):
  """Overlap independent cold downloads. Each component keeps its own lock and hash."""
  ready={};cold=[];events={name:[] for name in names}
  for name in dict.fromkeys(names):
   component=self.index['components'][name]
   folder=self.cache/'components'/component['sha256']
   if folder.is_symlink():raise AssetError('NATIVE_ASSET_CACHE_SYMLINK')
   if folder.exists() or os.environ.get('MGBFS_NATIVE_OFFLINE')=='1':
    ready[name]=self._component(name,deadline,events=events[name],
                                verify_in_bundle=(verify_in_bundle or {}).get(name,()))
   else:cold.append(name)
  def fetch(name):
   self._remaining(deadline)
   return self._component(name,deadline,events=events[name])
  try:
   if len(cold)>1:
    from concurrent.futures import ThreadPoolExecutor
    # No nested component locks. Another rank may win a download between
    # the existence check and the locked check in _component.
    with ThreadPoolExecutor(max_workers=min(3,len(cold))) as workers:
     ready.update(zip(cold,workers.map(fetch,cold)))
   elif cold:ready[cold[0]]=fetch(cold[0])
  finally:
   # Join before publishing. Keep the requested order in the receipt, and
   # never bill another concurrent prefetch on this manager to this call.
   completed=[item for batch in events.values() for item in batch]
   self.events.extend(completed)
   if transfers is not None:transfers.extend(completed)
  return ready
 def prefetch(self,sm=None,*,all_architectures=False,dry_run=False):
  """Verify/cache production components without discovery or invented hardware."""
  if type(all_architectures) is not bool or type(dry_run) is not bool:raise AssetError('NATIVE_PREFETCH_OPTIONS: flags must be boolean')
  values=[] if sm is None else [sm] if isinstance(sm,(str,int)) else list(sm)
  if all_architectures and values:raise AssetError('NATIVE_PREFETCH_SELECTION: choose --sm or --all')
  targets=list(self.index['production']) if all_architectures else [part.strip() for value in values for part in str(value).split(',')]
  if not targets or any(t not in self.index['production'] for t in targets):raise AssetError('NATIVE_PREFETCH_TARGET: choose '+','.join(self.index['production']))
  targets=sorted(set(targets),key=lambda t:(t=='universal',int(t) if t!='universal' else 0))
  names=[self.index['common']]
  for target in targets:
   selected=self.index['production'][target];executable=self._executable(selected)
   if executable:names.append(executable)
   names.append(selected)
  names=list(dict.fromkeys(names));rows=[];deadline=time.monotonic()+self.timeout
  for name in names:
   self._remaining(deadline);c=self.index['components'][name];folder=self.cache/'components'/c['sha256']
   if folder.is_symlink():raise AssetError('NATIVE_ASSET_CACHE_SYMLINK')
   cached=folder.exists()
   if cached:
    for p,f in c['files'].items():checked_file(folder,p,f)
   rows.append({'component':name,'archive_bytes':c['size'],'sha256':c['sha256'],'cached_before':cached})
  transfers=[]
  if not dry_run:
   self._components(names,deadline,transfers=transfers)
  return {'schema':1,'status':'PLAN_ONLY' if dry_run else 'PREFETCHED','targets':targets,'cache':str(self.cache),'index_id':self.index['id'],'index_sha256':self.identity,'components':rows,'total_component_bytes':sum(r['archive_bytes'] for r in rows),'maximum_additional_download_bytes':sum(r['archive_bytes'] for r in rows if not r['cached_before']),'downloaded_bytes':sum(e['downloaded_bytes'] for e in transfers),'transfers':transfers,'gpu_accessed':False,'environment':{'MGBFS_NATIVE_CACHE':str(self.cache),'MGBFS_NATIVE_OFFLINE':'1'},'scope':'Files and hashes only; no GPU discovery, library loading, compilation or BFS acceptance. All means production SM components plus universal; optional diagnostic controls are separate.'}

 def _layout(self,selected):
  components=self.index['components'];production=components[selected];core=components[self.index['common']]
  files=dict(core['files'])
  executable=self._executable(selected)
  if executable:files['bin/mgbfs']=components[executable]['files']['bin/mgbfs']
  files['lib/libmgbfs_cuda.so']=production['files']['libmgbfs_cuda.so'];metadata={};rows=[]
  choices={'shared-sm120':selected,**self._controls(selected)}
  for identifier,name in choices.items():
   c=components[name];build=dict(c['build']);library='lib/libmgbfs_cuda.so' if identifier=='shared-sm120' else 'diagnostic_variants/'+identifier+'/libmgbfs_cuda.so'
   proof=dict(build,id=identifier,packaged_sha256=c['files']['libmgbfs_cuda.so']['sha256'])
   receipt='diagnostic_variants/'+identifier+'/build-receipt.json';data=canonical(proof);metadata[receipt]=data
   rows.append({'id':identifier,'runtime':proof['runtime'],'architectures':proof['architectures'],'ptx_architectures':proof.get('ptx_architectures',[]),'library':library,'sha256':proof['packaged_sha256'],'receipt':receipt,'receipt_sha256':hashlib.sha256(data).hexdigest(),'source_commit':proof['source_commit'],'cuda_source_tree':proof['cuda_source_tree'],'cuda_kernel_source_sha256':proof['cuda_kernel_source_sha256'],'component_id':name})
  variants='diagnostic_variants/variants.json';metadata[variants]=canonical({'schema':1,'production_default':'shared-sm120','variants':rows,'unavailable_variants':[r['id'] for r in self.index.get('retired_diagnostic_controls',[]) if isinstance(r,dict) and 'id' in r],'scope':'Pinned components; explicitly retired controls are unavailable, other absent libraries are declarations until downloaded and verified'})
  build=production['build'];manifest=dict(self.index['native_metadata'])
  manifest.update(self.profiles.get(selected,{}).get('native_metadata',{}))
  manifest.pop('package_source_commit',None)
  manifest.update(schema=1,architectures=build['architectures'],ptx_architectures=build.get('ptx_architectures',[]),production_build='shared-sm120',cuda_runtime_linkage='Shared',cuda_library_source_commit=build['source_commit'],cuda_source_tree=build['cuda_source_tree'],cuda_kernel_source_sha256=build['cuda_kernel_source_sha256'],native_delivery={'schema':1,'index_sha256':self.identity,'layout_schema':LAYOUT_SCHEMA,'selected_component':selected,'index_id':self.index['id']})
  manifest['sha256']={p:f['sha256'] for p,f in files.items()};manifest['sha256'][variants]=hashlib.sha256(metadata[variants]).hexdigest()
  return files,metadata,manifest
 def _verify(self,root,selected,*,publish_as=None):
  files,metadata,manifest=self._layout(selected)
  if (root/'manifest.json').is_symlink() or (root/'manifest.json').read_bytes()!=canonical(manifest):raise AssetError('NATIVE_ASSET_MANIFEST_CHECKSUM')
  for p,f in files.items():checked_file(root,p,f,publish_as=(publish_as or root)/p)
  for p,b in metadata.items():
   if (root/p).is_symlink() or not (root/p).is_file() or (root/p).read_bytes()!=b:raise AssetError('NATIVE_ASSET_METADATA_CHECKSUM '+p)
  return root
 @staticmethod
 def _link(source,destination):
  destination.parent.mkdir(parents=True,exist_ok=True)
  try:os.link(source,destination)
  except OSError:shutil.copyfile(source,destination);destination.chmod(source.stat().st_mode&0o777)
 def prepare(self,hardware,*,universal=False,devices=None):
  selected=self.select(hardware,universal=universal,devices=devices);deadline=time.monotonic()+self.timeout;root=self._bundle(selected)
  # Publication is an atomic rename. Once published, ranks can verify
  # independently without serializing full reads under the writer lock.
  if not root.exists():
   with self._lock('bundle-'+root.name,deadline):
    if not root.exists():return self._assemble(root,selected,deadline)
  return self._verify(root,selected)
 def _assemble(self,root,selected,deadline):
  common=self.index['common'];executable=self._executable(selected)
  links={p:(common,p) for p in self.index['components'][common]['files']}
  if executable:links['bin/mgbfs']=(executable,'bin/mgbfs')
  links['lib/libmgbfs_cuda.so']=(selected,'libmgbfs_cuda.so')
  inputs={common:set(),selected:set()}
  for name,p in links.values():inputs.setdefault(name,set()).add(p)
  parts=self._components(inputs,deadline,verify_in_bundle=inputs)
  root.parent.mkdir(parents=True,exist_ok=True);stage=Path(tempfile.mkdtemp(prefix='assemble-',dir=root.parent))
  try:
   _,metadata,manifest=self._layout(selected)
   for target,(name,p) in links.items():self._link(parts[name]/p,stage/target)
   for p,b in metadata.items():(stage/p).parent.mkdir(parents=True,exist_ok=True);(stage/p).write_bytes(b)
   (stage/'manifest.json').write_bytes(canonical(manifest));self._verify(stage,selected,publish_as=root);os.replace(stage,root)
  finally:
   if stage.exists():shutil.rmtree(stage)
  return root
 def ensure_variant(self,root,identifier,timeout=None):
  if identifier=='shared-sm120':return Path(root)/'lib/libmgbfs_cuda.so'
  root=Path(root).resolve();manifest=json.loads((root/'manifest.json').read_text());selected=manifest.get('native_delivery',{}).get('selected_component')
  if selected not in self.index['production'].values() or root!=self.cache/'bundles'/(self.identity+'-v'+str(LAYOUT_SCHEMA)+'-'+selected):raise AssetError('NATIVE_ASSET_ROOT_IDENTITY')
  controls=self._controls(selected)
  if identifier not in controls:raise AssetError('NATIVE_ASSET_DIAGNOSTIC_VARIANT')
  self._verify(root,selected);name=controls[identifier];c=self.index['components'][name];target=root/'diagnostic_variants'/identifier/'libmgbfs_cuda.so';deadline=time.monotonic()+min(self.timeout,self.timeout if timeout is None else max(.001,timeout))
  with self._lock('variant-'+self.identity+'-'+identifier,deadline):
   if target.exists():return checked_file(target.parent,'libmgbfs_cuda.so',c['files']['libmgbfs_cuda.so'])
   folder=self._component(name,deadline)
   fd,temp=tempfile.mkstemp(prefix='native-',dir=target.parent);os.close(fd);temporary=Path(temp);temporary.unlink()
   try:self._link(folder/'libmgbfs_cuda.so',temporary);os.replace(temporary,target)
   finally:temporary.unlink(missing_ok=True)
  return target

_roots={}
def index_path():return Path(__file__).with_name('native_assets.json')
def cache_path():return Path(os.environ.get('MGBFS_NATIVE_CACHE') or Path(os.environ.get('XDG_CACHE_HOME') or Path.home()/'.cache')/'multigpubfs/native')
def _key(path,universal,devices):
 path=Path(path)
 try:st=path.stat();revision=(st.st_size,st.st_mtime_ns)
 except OSError:revision=None
 return (str(path.resolve()),revision,str(cache_path().expanduser().resolve()),
         tuple(os.environ.get(k) for k in DRIVER_ENV_KEYS),universal,devices)
def current_root(path=None,*,universal=False,devices=None):
 key=_key(path or index_path(),universal,devices)
 if value:=_prepared(key):return value[0]
 if devices is None:
  for candidate in reversed(_roots):
   if candidate[:-1]==key[:-1] and (value:=_prepared(candidate)):return value[0]
 return None
def _prepared(key):
 value=_roots.get(key)
 if value and (value[0]/'bin/mgbfs').is_file() and value[4]==driver_library_stamp(value[3]):return value
 return None
def same_prepared_image(native,devices,proposed):
 """Reject a different cache bundle before any speculative download.

 A monolithic wheel or a PATH executable has no per-architecture
 asset map. Its ordinary runtime validation remains authoritative.
 """
 path=index_path()
 if not path.is_file():return True
 entry=_prepared(_key(path,False,tuple(devices)))
 if not entry or entry[0]/'bin/mgbfs'!=Path(native):
  return Path(native)==path.parent/'_native'/'bin'/'mgbfs'
 root,manager,hardware,_,_=entry
 return manager._bundle(manager.select(hardware,devices=proposed))==root

def prepared_driver_directory(root,path=None,*,universal=False,devices=None):
 value=_prepared(_key(path or index_path(),universal,devices))
 return value[3] if value and value[0]==root else None
def ensure_runtime(path=None,*,universal=False,devices=None):
 if _probe_blocked:raise AssetError('OWNED_DIAGNOSTIC_PROCESS_COULD_NOT_BE_REAPED: native launch is blocked')
 path=Path(path or index_path());key=_key(path,universal,devices)
 if value:=_prepared(key):return value[0]
 if platform.system()!='Linux' or platform.machine() not in ('x86_64','AMD64'):raise AssetError('NATIVE_ASSET_PLATFORM_UNSUPPORTED: Linux x86_64 NVIDIA execution is required')
 if not path.is_file():raise AssetError('NATIVE_ASSET_INDEX_NOT_INSTALLED')
 index=json.loads(path.read_text());manager=AssetManager(index,cache_path())
 toolkit=index['native_metadata'].get('cuda_toolkit')
 driver_env=loader_with_driver(os.environ,_SYSTEM_DRIVER_DIR if _SYSTEM_DRIVER_DIR.is_dir() else None)
 def validate(data):
  try:manager.select(data,universal=universal,devices=devices)
  except AssetError as error:
   if not universal and str(error).startswith('NATIVE_ASSET_ARCHITECTURE_UNSUPPORTED:'):
    error.compatible_groups=manager.compatible_groups(data,1 if devices is None else len(devices))
   raise
 hardware,driver=compatible_driver(validate,driver_env,toolkit)
 root=manager.prepare(hardware,universal=universal,devices=devices);_roots[key]=(root,manager,hardware,driver,driver_library_stamp(driver));return root

def prepare_cluster_runtime(path,device,agree):
 """Agree on a published pair before downloading any component."""
 if _probe_blocked:raise AssetError('OWNED_DIAGNOSTIC_PROCESS_COULD_NOT_BE_REAPED')
 devices=(device,)
 path=Path(path)
 key=_key(path,False,devices)
 previous=_prepared(key)
 if previous:
  _,manager,hardware,driver,_=previous
 else:
  manager=AssetManager(json.loads(path.read_text()),cache_path())
  driver_env=loader_with_driver(os.environ,_SYSTEM_DRIVER_DIR if _SYSTEM_DRIVER_DIR.is_dir() else None)
  hardware,driver=compatible_driver(lambda data:manager.select(data,devices=devices),driver_env,
                                    manager.index['native_metadata'].get('cuda_toolkit'))
 selected=manager.select(hardware,devices=devices)
 if os.environ.get('MGBFS_NATIVE_OFFLINE')=='1' and not previous and not manager._cached_inputs(selected):
  universal=manager.index['production'].get('universal')
  if universal and manager._cached_inputs(universal):selected=universal
 common=agree(dict(index=manager.identity,component=selected))
 if common is None or selected==manager.index['production'].get('universal'):
  ensure_runtime(path,universal=True,devices=devices)
  return True
 if common!=selected:raise AssetError('NATIVE_CLUSTER_COMPONENT_MISMATCH')
 if not previous:
  root=manager.prepare(hardware,devices=devices)
  _roots[key]=(root,manager,hardware,driver,driver_library_stamp(driver))
 return False
def ensure_variant(root,identifier,*,deadline=None):
 root=Path(root).resolve()
 for prepared,manager,_,_,_ in _roots.values():
  if prepared==root:return manager.ensure_variant(root,identifier,timeout=None if deadline is None else deadline-time.monotonic())
 ensure_runtime()
 for prepared,manager,_,_,_ in _roots.values():
  if prepared==root:return manager.ensure_variant(root,identifier,timeout=None if deadline is None else deadline-time.monotonic())
 raise AssetError('NATIVE_ASSET_ROOT_IDENTITY')
def status(root=None):
 for prepared,manager,hardware,driver,_ in _roots.values():
  if root is None or Path(root).resolve()==prepared:
   manifest=json.loads((prepared/'manifest.json').read_text())
   declared={k:manifest.get(k) for k in ('architectures','ptx_architectures','cuda_toolkit','cuda_runtime_linkage','production_build','native_binary_source_commit','cuda_library_source_commit','cuda_source_tree','cuda_kernel_source_sha256','elf_runtime_requirements')}
   info=Path(__file__).with_name('_package_info.json')
   if info.is_file():declared['package_source_commit']=json.loads(info.read_text()).get('source_commit')
   declared['declared_artifact_sha256']={k:manifest['sha256'].get(k) for k in ('bin/mgbfs','lib/libmgbfs_cuda.so','lib/libcudart.so.12','lib/libnccl.so.2')}
   return {'status':'READY','native_build_declaration':declared,'root':str(prepared),'index_id':manager.index['id'],'index_sha256':manager.identity,'hardware':hardware,'driver_compatibility_directory':str(driver) if driver is not None else None,'selected_component':manifest['native_delivery']['selected_component'],'transfers':list(manager.events),'downloaded_bytes':sum(x['downloaded_bytes'] for x in manager.events),'scope':'Verified files only; transfers are cumulative in this Python process; actual GPU/BFS acceptance is separate'}
 return {'status':'NOT_PREPARED','scope':'Import is offline; explicit GPU activation or a native request can prepare the runtime'}
