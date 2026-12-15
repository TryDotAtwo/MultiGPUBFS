"""Exercise the normal component consumer with different matched runtime pairs."""
import copy
import json
import os
import threading
import unittest
from unittest.mock import patch

import test_native_assets_diagnostics as fixture


class RuntimeProfiles(unittest.TestCase):
    setUp = fixture.Assets.setUp
    manager = fixture.Assets.manager

    def paired_index(self):
        index = copy.deepcopy(self.index)
        for name, files in (
            ('new-cli', {'bin/mgbfs': b'current executable'}),
            ('new-sm86', {'libmgbfs_cuda.so': b'current cuda 86'}),
        ):
            data = fixture.archive(files)
            self.payload[name + '.tar.gz'] = data
            index['components'][name] = dict(
                url=fixture.BASE + name + '.tar.gz', size=len(data), sha256=fixture.h(data),
                files={path: dict(size=len(raw), sha256=fixture.h(raw),
                    mode=0o755 if path == 'bin/mgbfs' else 0o644) for path, raw in files.items()})
        index['components']['new-cli']['build'] = {'source_commit': 'e' * 40}
        build = copy.deepcopy(index['components']['cuda-sm86']['build'])
        build.update(source_commit='f' * 40, cuda_kernel_source_sha256='1' * 64)
        index['components']['new-sm86']['build'] = build
        index['production']['86'] = 'new-sm86'
        index['runtime_profiles'] = {'new-sm86': dict(executable='new-cli',
            native_metadata={'native_binary_source_commit': 'e' * 40}, diagnostics={})}
        return index

    def test_normal_resolution_loads_the_exact_current_pair_and_provenance(self):
        # A serialized loader deadlocks the first request until this barrier
        # times out. The fixture checks files and provenance after the join.
        entered = threading.Barrier(3, timeout=5)
        def open_together(request, timeout):
            entered.wait()
            return self.opener(request, timeout=timeout)
        manager = self.manager(self.paired_index(), opener=open_together)
        root = manager.prepare(fixture.hardware(86))
        self.assertEqual((root / 'bin/mgbfs').read_bytes(), b'current executable')
        self.assertEqual((root / 'lib/libmgbfs_cuda.so').read_bytes(), b'current cuda 86')
        self.assertEqual({name for name, _ in self.calls},
                         {'common.tar.gz', 'new-cli.tar.gz', 'new-sm86.tar.gz'})
        manifest = json.loads((root / 'manifest.json').read_text())
        self.assertEqual(manifest['native_binary_source_commit'], 'e' * 40)
        self.assertEqual(manifest['cuda_library_source_commit'], 'f' * 40)
        self.assertEqual(manifest['cuda_kernel_source_sha256'], '1' * 64)
        variants = json.loads((root / 'diagnostic_variants/variants.json').read_text())
        self.assertEqual([row['id'] for row in variants['variants']], ['shared-sm120'])
        with self.assertRaisesRegex(self.module.AssetError, 'DIAGNOSTIC_VARIANT'):
            manager.ensure_variant(root, 'shared-universal')

    def test_prefetch_reuses_common_and_offline_activation_keeps_new_pair(self):
        self.manager().prefetch([86])
        before = len(self.calls)
        index = self.paired_index()
        report = self.manager(index).prefetch([86])
        self.assertCountEqual([name for name, _ in self.calls[before:]],
                         ['new-cli.tar.gz', 'new-sm86.tar.gz'])
        self.assertEqual([event['component'] for event in report['transfers']], ['new-cli', 'new-sm86'])
        self.assertEqual(report['downloaded_bytes'], sum(index['components'][name]['size']
            for name in ('new-cli', 'new-sm86')))
        with patch.dict(os.environ, {'MGBFS_NATIVE_OFFLINE': '1'}):
            root = self.manager(index).prepare(fixture.hardware(86))
        self.assertEqual((root / 'bin/mgbfs').read_bytes(), b'current executable')
        self.assertEqual((root / 'lib/libcudart.so.12').read_bytes(), b'private runtime')

    def test_older_targets_and_external_universal_keep_their_compatible_cohort(self):
        manager = self.manager(self.paired_index())
        for hardware, universal in ((fixture.hardware(75), False), (fixture.hardware(86), True)):
            root = manager.prepare(hardware, universal=universal)
            self.assertEqual((root / 'bin/mgbfs').read_bytes(), b'fixture executable')
            manifest = json.loads((root / 'manifest.json').read_text())
            self.assertEqual(manifest['native_binary_source_commit'], 'a' * 40)
            self.assertEqual(manifest['cuda_library_source_commit'], 'b' * 40)
        self.assertFalse(any(name == 'new-cli.tar.gz' for name, _ in self.calls))

    def test_profile_cannot_change_toolkit_or_invent_executable_origin(self):
        for change in ({'cuda_toolkit': '13.0'}, {'native_binary_source_commit': '9' * 40}):
            index = self.paired_index()
            index['runtime_profiles']['new-sm86']['native_metadata'].update(change)
            with self.assertRaisesRegex(self.module.AssetError, 'RUNTIME_PROFILE'):
                self.manager(index)
        self.assertEqual(self.calls, [])

    def test_incompatible_diagnostic_kernel_is_not_attached_to_the_new_cli(self):
        index = self.paired_index()
        index['runtime_profiles']['new-sm86']['universal'] = 'cuda-universal'
        with self.assertRaisesRegex(self.module.AssetError, 'PROFILE_KERNEL_MISMATCH'):
            self.manager(index)
        self.assertEqual(self.calls, [])

    def test_unprofiled_kernel_mismatch_remains_an_error(self):
        index = self.paired_index()
        index['components']['cuda-sm75']['build']['cuda_kernel_source_sha256'] = '2' * 64
        with self.assertRaisesRegex(self.module.AssetError, 'KERNEL_INPUT_MISMATCH'):
            self.manager(index)
        self.assertEqual(self.calls, [])
