"""Build trace-only CLI changes against immutable compatible CUDA ABI, on CI."""
import hashlib,json,os,subprocess,sys,time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from multigpubfs.native_assets import AssetManager, index_path
from scripts.package_diagnostic_variants import cuda_source_identity

work = Path('/tmp/mgbfs-portable')
index = json.loads(index_path().read_bytes())
manager = AssetManager(index, work / 'assets')
common, target = index['common'], index['production']['86']
component = index['components'][target]
identity = cuda_source_identity(root, 'HEAD')
if component['build']['cuda_kernel_source_sha256'] != identity['cuda_kernel_source_sha256']:
    raise RuntimeError('TRACE_CLI_CUDA_SOURCE_MISMATCH')
components = manager._components([common, target], time.monotonic() + 600)
cuda = components[target]
vendor = work / 'cli-link-vendor'
vendor.mkdir()
for name in ('libcudart.so.12', 'libnccl.so.2'):
    (vendor / name).symlink_to(components[common] / 'lib' / name)
(vendor / 'libcudart.so').symlink_to('libcudart.so.12')
env = dict(os.environ, MGBFS_CUDA_LIB_DIR=str(cuda), MGBFS_CUDART_LIB_DIR=str(vendor),
           CARGO_TARGET_DIR=str(work / 'cli-target'), LD_LIBRARY_PATH=f'{cuda}:{vendor}')
subprocess.run(['cargo','+1.75.0','build','--locked','--release','-p','mgbfs-cli','--features','cuda'],cwd=root,env=env,check=True)
binary=work/'cli-target/release/mgbfs';out=work/'cli-artifact';out.mkdir();import shutil;shutil.copy2(binary,out/'mgbfs')
trace=work/'count-startup.log';probe_env=dict(env,MGBFS_DIAGNOSTIC_TRACE_FILE=str(trace))
probe=subprocess.run([str(binary),'graph-count'],env=probe_env,text=True,capture_output=True,timeout=30)
text=trace.read_text()
assert 'cli-main-enter' in text and 'cli-policy-ready' in text
assert text.index('graph-count-cudaGetDeviceCount-enter')<text.index('graph-count-cudaGetDeviceCount-returned')
value={'schema':1,'cuda_component':target,'cuda_sha256':component['files']['libmgbfs_cuda.so']['sha256'],'sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),'cuda_source_tree':subprocess.check_output(['git','rev-parse','HEAD:cuda'],cwd=root,text=True).strip(),'trace_probe_exit_code':probe.returncode,'trace':text,'scope':'Compiled CLI and exact count-call logging on CPU runner; no GPU acceptance'}
(out/'cli-receipt.json').write_text(json.dumps(value,indent=2));print('COMPILED_NATIVE_COUNT_TRACE_VERIFIED_NO_GPU',value['sha256'],flush=True)
