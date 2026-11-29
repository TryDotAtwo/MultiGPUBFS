"""Private runtime resolution and integrity contracts; no GPU claims."""
import hashlib, json, subprocess, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import multigpubfs.native_distribution as distribution

class PrivateRuntime(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.package=Path(self.temp.name)/'multigpubfs';self.root=self.package/'_native'
        self.files={'bin/mgbfs':b'exe','lib/libmgbfs_cuda.so':b'cuda','lib/libnccl.so.2':b'nccl','lib/libcudart.so.12':b'runtime'}
        for name,data in self.files.items():
            path=self.root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
        manifest=dict(schema=1,bundled_runtime=[{'wheel':'fixture'}],sha256={name:hashlib.sha256(data).hexdigest() for name,data in self.files.items()})
        (self.root/'manifest.json').write_text(json.dumps(manifest))
    def resolve(self):
        with patch.object(distribution,'__file__',str(self.package/'native_distribution.py')),patch.dict('os.environ',{},clear=True):
            return distribution.native_runtime()
    def test_private_lib_directory_precedes_system_and_excludes_torch(self):
        native,env=self.resolve();self.assertEqual(native,str(self.root/'bin/mgbfs'))
        self.assertEqual(env['LD_LIBRARY_PATH'].split(':')[0],str(self.root/'lib'))
        self.assertNotIn('nvidia/nccl',env['LD_LIBRARY_PATH'])
    def test_corrupt_private_nccl_is_rejected(self):
        (self.root/'lib/libnccl.so.2').write_bytes(b'changed')
        with self.assertRaisesRegex(RuntimeError,'NATIVE_BUNDLE_CHECKSUM_lib/libnccl.so.2'):self.resolve()
    def test_missing_private_cudart_is_rejected(self):
        (self.root/'lib/libcudart.so.12').unlink()
        with self.assertRaises(FileNotFoundError):self.resolve()

    def test_profile_reuses_bundle_nccl_digest_only_for_the_verified_file(self):
        name = 'lib/libnccl.so.2'
        library = (self.root / name).resolve()
        dependency = {
            'cuda_library_sha256': hashlib.sha256(self.files['lib/libmgbfs_cuda.so']).hexdigest(),
            'resolved_dependencies': [['libnccl.so.2', str(library)]],
        }
        with (
            patch.dict(distribution._nccl_profile_digests, {}, clear=True),
            patch('multigpubfs.autotune._dependency_identity', return_value=dependency),
            patch.object(distribution.subprocess, 'run', side_effect=subprocess.TimeoutExpired('hash', 1)) as child,
        ):
            native, env = self.resolve()
            identity = distribution.runtime_identity(native, env, profile_nccl=True)
            self.assertEqual(identity['nccl_library_sha256'], hashlib.sha256(self.files[name]).hexdigest())
            for flag in ('NCCL_CONF_FILE', 'LD_PRELOAD', 'LD_AUDIT'):
                identity = distribution.runtime_identity(native, dict(env, **{flag: 'override'}), profile_nccl=True)
                self.assertNotIn('nccl_library_sha256', identity)
            child.assert_not_called()

            replacement = library.with_suffix('.replacement')
            replacement.write_bytes(b'other')
            replacement.replace(library)
            identity = distribution.runtime_identity(native, env, profile_nccl=True)
            self.assertNotIn('nccl_library_sha256', identity)
            child.assert_called_once()

if __name__=='__main__':unittest.main()
