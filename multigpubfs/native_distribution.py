"""Resolve an installed native bundle, with no dependency on the source checkout."""
import hashlib,json,os,shutil,subprocess,sys,sysconfig
from pathlib import Path

def _digest_stream(stream):
 digest=hashlib.sha256()
 for chunk in iter(lambda:stream.read(4<<20),b''):digest.update(chunk)
 return digest.hexdigest()

def _stream_digest(path):
 with Path(path).open('rb') as stream:return _digest_stream(stream)

def _digest_owner():
 from .generic_session import _active
 from .cluster import current_cluster
 return _active if _active is not None else current_cluster()

def _verified_stream(path,stream,stamp,*,publish_as=None):
 """Reuse a read only for the same opened file in this rank's live session."""
 from .autotune import _stat_identity
 owner=_digest_owner()
 cache=getattr(owner,'file_digests',None)
 if owner is not None and cache is None:cache={};owner.file_digests=cache
 # Always hash the assembled asset. Renaming its enclosing directory
 # publishes the very same inode at the destination, checked on next open.
 key=(str(publish_as or Path(path).resolve()),stamp)
 digest=None if publish_as is not None or cache is None else cache.get(key)
 if digest is None:digest=_digest_stream(stream)
 if stamp is None or _stat_identity(stream.fileno())!=stamp or _stat_identity(path)!=stamp:
  raise RuntimeError('NATIVE_ARTIFACT_CHANGED_DURING_VERIFICATION')
 if cache is not None and key not in cache:
  if len(cache)>=64:cache.clear()
  cache[key]=digest
 return digest

def _file_digest(path,*,publish_as=None):
 from .autotune import _stat_identity
 with Path(path).open('rb') as stream:
  return _verified_stream(path,stream,_stat_identity(stream.fileno()),publish_as=publish_as)

def _external_ranks():
 from .cluster import current_cluster
 cluster=current_cluster()
 if cluster is not None and hasattr(cluster,'_delivery_universal'):
  return cluster._delivery_universal
 # The cluster launcher exports WORLD_SIZE for both torchrun and SLURM.
 world=os.environ.get('WORLD_SIZE','1')
 return world.isdecimal() and int(world)>1

def native_root(*,prepare=False,devices=None):
 """Resolve a full installed bundle or this package's verified user cache."""
 root=Path(__file__).resolve().parent/'_native'
 if (root/'bin/mgbfs').is_file():return root
 index=Path(__file__).resolve().parent/'native_assets.json'
 if not index.is_file():return root
 from .native_assets import ensure_runtime,current_root
 universal=_external_ranks()
 if prepare:return ensure_runtime(index,universal=universal,devices=devices)
 return current_root(index,universal=universal,devices=devices) or root

def prepare_for_activation(devices=None):
 """Prefetch outside the first BFS budget, when a GPU node is present."""
 from .cluster import current_cluster
 cluster=current_cluster()
 if cluster is not None and getattr(cluster,'_managed_delivery',False):
  # The coordinator cannot use a remote rank's ordinal for local probing.
  if cluster.placement.rank==0 and cluster.placement.world>1:
   cluster._prepare_delivery(None)
   return
 package=Path(__file__).resolve().parent;index=package/"native_assets.json"
 if os.environ.get("MGBFS_EXECUTABLE") or (package/"_native/bin/mgbfs").is_file() or not index.is_file() or not os.path.exists("/dev/nvidiactl"):return
 from .native_assets import current_root
 requested=tuple(devices) if devices is not None else None
 if current_root(index,universal=_external_ranks(),devices=requested) is None:native_runtime(devices=requested)

_BUNDLE_NCCL='lib/libnccl.so.2'
_PROFILE_NCCL_MAX_BYTES=1<<30
_nccl_profile_digests={}

def _remember_nccl_digest(key,digest):
 if len(_nccl_profile_digests)>=8:_nccl_profile_digests.clear()
 _nccl_profile_digests[key]=digest

def _verify_bundled_nccl(path,expected):
 from .autotune import _stat_identity
 resolved=path.resolve()
 with resolved.open('rb') as library:
  stamp=_stat_identity(library.fileno())
  key=(str(resolved),stamp)
  digest=_nccl_profile_digests.get(key)
  if digest is None:digest=_verified_stream(path,library,stamp)
  if (digest!=expected or stamp is None or _stat_identity(library.fileno())!=stamp
      or _stat_identity(path)!=stamp):
   raise RuntimeError('NATIVE_BUNDLE_CHECKSUM_'+_BUNDLE_NCCL)
  if 0<stamp[2]<=_PROFILE_NCCL_MAX_BYTES and key not in _nccl_profile_digests:
   _remember_nccl_digest(key,digest)

_packaged_driver_choices={}

def _configure_packaged_driver(root,manifest,env,devices):
 from .native_assets import (DRIVER_ENV_KEYS,_device_architectures,_driver_api,
                             check_cuda_images,compatible_driver,driver_library_stamp,loader_with_driver,
                             prepared_driver_directory,toolkit_driver_api)
 toolkit=manifest.get('cuda_toolkit')
 api=toolkit_driver_api(toolkit)
 if api is None or not os.path.exists('/dev/nvidiactl'):return env
 lib=root/'lib'
 index=Path(__file__).resolve().with_name('native_assets.json')
 preferred=prepared_driver_directory(root,index,universal=_external_ranks(),devices=devices) if 'native_delivery' in manifest else None
 env=loader_with_driver(env,preferred,after=lib)
 key=(root,devices,tuple(sorted(manifest['sha256'].items())),toolkit,tuple(manifest.get('architectures',[])),
      tuple(manifest.get('ptx_architectures',[])),tuple(env.get(name) for name in DRIVER_ENV_KEYS))
 choice=_packaged_driver_choices.get(key)
 if choice is None or choice[1]!=driver_library_stamp(choice[0] or preferred):
  def validate(hardware):
   driver=_driver_api(hardware,api//1000*1000)
   caps=_device_architectures(hardware,devices)
   if manifest.get('architectures'):check_cuda_images(manifest,caps,driver,toolkit,env)
  runtime=lib/f"libcudart.so.{api//1000}"
  _,directory=compatible_driver(validate,env,toolkit,runtime=runtime if runtime.is_file() else None,after=lib)
  if len(_packaged_driver_choices)>=32:_packaged_driver_choices.clear()
  choice=directory,driver_library_stamp(directory or preferred)
  _packaged_driver_choices[key]=choice
 return loader_with_driver(env,choice[0],after=lib)

def native_runtime(explicit=None,*,devices=None):
 env=dict(os.environ)
 override=explicit or env.get('MGBFS_EXECUTABLE')
 if override:return str(override),env
 requested=tuple(devices) if devices is not None and not isinstance(devices,range) else devices
 root=native_root(prepare=True,devices=requested);binary=root/'bin/mgbfs'
 if binary.is_file():
  manifest=json.loads((root/'manifest.json').read_text())
  if manifest.get('schema')!=1:raise RuntimeError('NATIVE_BUNDLE_MANIFEST_SCHEMA')
  for name,expected in manifest['sha256'].items():
   if name==_BUNDLE_NCCL:
    _verify_bundled_nccl(root/name,expected)
   elif _file_digest(root/name)!=expected:
    raise RuntimeError('NATIVE_BUNDLE_CHECKSUM_'+name)
  libraries=[str(root/'lib')];pure=Path(sysconfig.get_paths()['purelib'])
  toolkit=None if manifest.get('bundled_runtime') else manifest.get('cuda_toolkit')
  if toolkit:
   major=int(toolkit.split('.')[0]);location=pure/'nvidia'/('cu'+str(major))/'lib'
   if location.is_dir():libraries.append(str(location))
  for name in (() if manifest.get('bundled_runtime') else ('cuda_runtime','nccl')):
   location=pure/'nvidia'/name/'lib'
   if location.is_dir():libraries.append(str(location))
  # Packaged NCCL/runtime must precede unrelated system versions.
  # Keep the real host driver directory before inherited toolkit stubs.
  driver=Path('/usr/lib/x86_64-linux-gnu')
  if driver.is_dir():libraries.append(str(driver))
  inherited=env.get('LD_LIBRARY_PATH','')
  if inherited:libraries.append(inherited)
  env['LD_LIBRARY_PATH']=':'.join(libraries)
  return str(binary),_configure_packaged_driver(root,manifest,env,requested)
 binary=shutil.which('mgbfs')
 if binary:return binary,env
 raise RuntimeError('MGBFS_EXECUTABLE_NOT_FOUND: install a Linux CUDA native wheel or build scripts/build_native_wheel.py and install its wheel')

def _with_profile_nccl(identity,dependency,env):
 # An external config or loader interposition cannot be attested by a library digest.
 if dependency is None or 'NCCL_CONF_FILE' in env or env.get('LD_PRELOAD') or env.get('LD_AUDIT'):
  return identity
 paths={path for library,path,*_ in dependency['resolved_dependencies']
        if library=='libnccl.so' or library.startswith('libnccl.so.')}
 if len(paths)!=1:return identity
 path=paths.pop()
 from .autotune import _stat_identity
 from .process_control import profile_timeout
 stamp=_stat_identity(path)
 if stamp is None or not 0<stamp[2]<=_PROFILE_NCCL_MAX_BYTES or not Path(path).is_file():return identity
 key=(path,stamp)
 digest=_nccl_profile_digests.get(key)
 if digest is None:
  code="""import hashlib, sys
digest = hashlib.sha256()
with open(sys.argv[1], 'rb') as library:
    for block in iter(lambda: library.read(4 << 20), b''):
        digest.update(block)
print(digest.hexdigest())
"""
  try:
   result=subprocess.run([sys.executable,'-I','-c',code,path],capture_output=True,text=True,
                         timeout=profile_timeout(1))
  except (OSError,subprocess.TimeoutExpired):return identity
  digest=result.stdout.strip()
  if (result.returncode or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest)
      or _stat_identity(path)!=stamp):return identity
  _remember_nccl_digest(key,digest)
 return dict(identity,nccl_library_sha256=digest)

def _runtime_identity_uncached(native,env,*,profile_nccl=False):
 """Cold provenance for the artifacts actually resolved by the launcher."""
 binary=Path(native);digest=_file_digest(binary)
 python_root=Path(__file__).resolve().parent
 python_digest=hashlib.sha256()
 for path in sorted(python_root.glob('*.py')):
  python_digest.update(path.name.encode());python_digest.update(b'\0');python_digest.update(path.read_bytes());python_digest.update(b'\0')
 identity={'native_sha256':digest,'python_runtime_sha256':python_digest.hexdigest(),'source_commit':None,'cuda_library_sha256':None,'cuda_toolkit':None,'architectures':None}
 from .autotune import _dependency_identity
 dependency=_dependency_identity(str(binary),env)
 if dependency is not None:identity['cuda_library_sha256']=dependency['cuda_library_sha256']
 root=binary.parent.parent;manifest_path=root/'manifest.json'
 if manifest_path.is_file():
  manifest=json.loads(manifest_path.read_text());library=root/'lib/libmgbfs_cuda.so'
  if manifest.get('schema')==1 and manifest.get('sha256',{}).get('bin/mgbfs')==digest and library.is_file():
   library_digest=_file_digest(library)
   if library_digest!=manifest['sha256'].get('lib/libmgbfs_cuda.so'):raise RuntimeError('NATIVE_IDENTITY_LIBRARY_CHECKSUM')
   # Package provenance applies only if the actual loader resolves its bytes.
   if dependency is not None and dependency['cuda_library_sha256']==library_digest:
    identity.update(source_commit=manifest.get('native_binary_source_commit',manifest.get('source_commit')),cuda_library_source_commit=manifest.get('cuda_library_source_commit',manifest.get('source_commit')),ptx_architectures=manifest.get('ptx_architectures'),cuda_toolkit=None if manifest.get('bundled_runtime') else manifest.get('cuda_toolkit'),architectures=manifest.get('architectures'))
 return _with_profile_nccl(identity,dependency,env) if profile_nccl else identity

_runtime_identity_cache={}
def runtime_identity(native,env,*,profile_nccl=False):
 if _digest_owner() is None:return _runtime_identity_uncached(native,env,profile_nccl=profile_nccl)
 from .autotune import _dependency_identity,_stat_identity
 dependency=_dependency_identity(native,env)
 if dependency is None:return _runtime_identity_uncached(native,env)
 root=Path(__file__).resolve().parent
 bundle=Path(native).parent.parent
 files=[Path(native),*sorted(root.glob('*.py')),bundle/'manifest.json',bundle/'lib/libmgbfs_cuda.so']
 key=(tuple((str(p),_stat_identity(p)) for p in files),dependency['cuda_library_sha256'])
 if key not in _runtime_identity_cache:
  _runtime_identity_cache.clear();_runtime_identity_cache[key]=_runtime_identity_uncached(native,env)
 identity=dict(_runtime_identity_cache[key])
 return _with_profile_nccl(identity,dependency,env) if profile_nccl else identity
