"""CayleyPy dispatch and compact-output semantics; no hardware claims."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from cayleypy import CayleyGraph, PermutationGroups
import multigpubfs.cayleypy_backend as api


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.graph = CayleyGraph(PermutationGroups.lrx(3), device='cpu')
        self.original = CayleyGraph.bfs
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        api.disable_native()
        self.temp.cleanup()

    def native(self, definition, output, **kwargs):
        self.definition, self.options = definition, kwargs
        output.mkdir(parents=True)
        (output/'states.json').write_text(json.dumps(dict(current=[[2,1,0]], previous_small=[[0,2,1]])))
        return dict(status='COMPLETE', layer_sizes=[1,2,3])

    def traversal(self, definition, output=None, **kwargs):
        self.definition = definition
        self.options = kwargs
        return SimpleNamespace(
            output=output or self.root / "session-result",
            report=dict(status="COMPLETE", layer_sizes=[1,2,3]),
            layer_samples={2:[[2,1,0]], 1:[[0,2,1]]},
        )

    def test_simple_call_and_compact_samples(self):
        api.enable_native(api.NativeOptions(output_root=self.root))
        with patch("multigpubfs.api.BfsSession.bfs", side_effect=self.traversal), \
             patch.object(api, "run_graph", side_effect=AssertionError("legacy dispatch")):
            result = self.graph.bfs()
        self.assertTrue(result.bfs_completed)
        self.assertEqual(result.layer_sizes, [1,2,3])
        self.assertEqual(result.diameter(), 2)
        self.assertEqual(result.num_vertices(), 6)
        self.assertEqual(set(result.layer_samples), {1,2})
        self.assertEqual(result.layers, {})
        self.assertEqual(self.options, {"max_seconds": None, "preset": "balanced"})
        with self.assertRaises(KeyError): result.last_layer()

    def test_disable_and_reenable(self):
        api.enable_native(); api.enable_native(); api.disable_native()
        self.assertIs(CayleyGraph.bfs, self.original)

    def test_public_archive_reports_physical_rows_and_execution(self):
        from cayleypy import CayleyGraphDef

        graph = CayleyGraph(CayleyGraphDef.create(
            [[1, 0, 2, 3], [0, 1, 3, 2]], central_state=[0, 1, 2, 3]),
            device="cpu", bit_encoding_width=None)
        api.enable_native()
        result = graph.bfs(gpus=2, preset="maxmemory", output=self.root/"out", save_all_states=True)
        self.assertEqual(result.backend, "native")
        self.assertEqual(result.execution_backend, result.report["backend"])
        self.assertTrue(result.execution_backend.startswith("analytic_"))
        self.assertEqual(result.archived_through_depth, 2)
        self.assertEqual(list(result.iter_states(2)), [(1, 0, 3, 2)])

    def test_cayleypy_borrows_open_session_without_taking_ownership(self):
        from multigpubfs import open_session
        api.enable_native()
        with open_session(devices=(1, 0)) as session:
            with patch.object(session, "bfs", side_effect=self.traversal) as calls:
                with self.assertRaisesRegex(ValueError, "GPU_COUNT_MISMATCH"):
                    self.graph.bfs(session=session, gpus=1)
                with self.assertRaisesRegex(ValueError, "DEVICE_ORDER_MISMATCH"):
                    self.graph.bfs(session=session, native_options=api.NativeOptions(devices=(0, 1)))
                for preset in ("balanced", "maxmemory"):
                    result = self.graph.bfs(session=session, gpus=2, preset=preset, save_all_states=True)
                    self.assertEqual(result.layer_sizes, [1, 2, 3])
                    self.assertEqual(self.options["preset"], preset)
                    self.assertTrue(self.options["save_all_states"])
                self.assertEqual(calls.call_count, 2)
        with self.assertRaisesRegex(ValueError, "SESSION_NOT_OPEN"):
            self.graph.bfs(session=session)

    def test_recovery_ordinals_match_session_count_and_reuse(self):
        from multigpubfs import open_session, recovery_registry

        api.enable_native(recovery=False)
        with open_session(gpus=2) as session, patch.object(session, "bfs", side_effect=self.traversal) as calls:
            with patch.object(recovery_registry, "_applied", {"devices": [0, 1]}):
                self.graph.bfs(gpus=2, preset="maxmemory")
                self.assertEqual(self.options["preset"], "maxmemory")
                self.graph.bfs(session=session)
            with patch.object(recovery_registry, "_applied", {"devices": [1, 0]}):
                with self.assertRaisesRegex(ValueError, "DEVICE_ORDER_MISMATCH"):
                    self.graph.bfs()
            self.assertEqual(calls.call_count, 2)

    def test_count_session_preserves_first_explicit_ordinal_order(self):
        from multigpubfs import open_session

        api.enable_native(recovery=False)
        with open_session(gpus=2) as session, patch.object(session, "bfs", side_effect=self.traversal):
            self.graph.bfs(session=session, gpus=2, native_options=api.NativeOptions(devices=(2, 0)))
            self.assertEqual(session._local_devices, (2, 0))
            self.assertEqual(session._devices, (2, 0))
            with self.assertRaisesRegex(ValueError, "DEVICE_ORDER_MISMATCH"):
                self.graph.bfs(session=session, native_options=api.NativeOptions(devices=(0, 1)))

    def test_unresolved_session_binds_request_before_discovery(self):
        from multigpubfs import open_session

        api.enable_native(recovery=False)
        session = open_session()
        with session, patch.object(session, "bfs", side_effect=self.traversal), patch.object(
                session, "_native_runtime", side_effect=AssertionError("premature device discovery")):
            self.graph.bfs(session=session, native_options=api.NativeOptions(devices=(3, 1)))
            self.assertEqual(session._native_devices(None, {}), (3, 1))
            self.assertEqual(session._devices, (3, 1))
        with session, patch.object(session, "bfs", side_effect=self.traversal):
            self.assertIsNone(session._devices)
            self.graph.bfs(session=session, gpus=2)
            self.assertEqual(session._gpus, 2)
            self.assertIsNone(session._devices)
        self.assertIsNone(session._gpus)

    def test_implicit_session_does_not_cross_threads(self):
        from concurrent.futures import ThreadPoolExecutor
        from multigpubfs import open_session

        api.enable_native(recovery=False)
        with open_session(gpus=2) as session, patch.object(session, "bfs", side_effect=self.traversal) as calls:
            with ThreadPoolExecutor(max_workers=1) as pool:
                with self.assertRaisesRegex(RuntimeError, "BFS_SESSION_ALREADY_OPEN"):
                    pool.submit(self.graph.bfs).result()
                with self.assertRaisesRegex(ValueError, "SESSION_CONTEXT_MISMATCH"):
                    pool.submit(self.graph.bfs, session=session).result()
            calls.assert_not_called()
            self.graph.bfs()
            calls.assert_called_once()

    def test_one_shot_does_not_patch(self):
        with patch("multigpubfs.api.BfsSession.bfs", side_effect=self.traversal):
            api.bfs(self.graph, output=self.root/'one',
                    native_options=api.NativeOptions(memory_preset="maxmemory"))
        self.assertEqual(self.options["preset"], "maxmemory")
        self.assertIs(CayleyGraph.bfs, self.original)

    def test_torch_preserves_kwargs(self):
        received = {}
        def original(graph, **kwargs): received.update(kwargs); return 'torch'
        with patch.object(CayleyGraph, 'bfs', original):
            api.enable_native()
            self.assertEqual(self.graph.bfs(backend='torch', max_diameter=2), 'torch')
            api.disable_native()
        self.assertEqual(received, dict(max_diameter=2))

    def test_unsupported_before_launch(self):
        api.enable_native()
        for kwargs in (dict(return_all_edges=True), dict(max_diameter=2),
                       dict(max_layer_size_to_store=None), dict(misspelled=True)):
            with patch.object(api, 'run_graph') as run:
                with self.assertRaises(NotImplementedError): self.graph.bfs(**kwargs)
                run.assert_not_called()

    def test_single_decoded_start(self):
        with patch("multigpubfs.api.BfsSession.bfs", side_effect=self.traversal):
            api.bfs(self.graph, output=self.root/'start', start_states=[[2,1,0]])
        self.assertEqual(self.definition.start, [2,1,0])

    def test_multisource_rejected(self):
        with self.assertRaises(NotImplementedError):
            api.bfs(self.graph, start_states=[[0,1,2],[2,1,0]])

    def test_incomplete_not_diameter(self):
        def incomplete(*args, **kwargs):
            result = self.traversal(*args, **kwargs)
            result.report['status'] = 'INCOMPLETE'
            return result
        with patch("multigpubfs.api.BfsSession.bfs", side_effect=incomplete):
            result = api.bfs(self.graph, output=self.root/'partial')
        self.assertFalse(result.bfs_completed)
        with self.assertRaises(RuntimeError): result.diameter()

    def test_runtime_failure_no_cpu_restart(self):
        with patch("multigpubfs.api.BfsSession.bfs", side_effect=RuntimeError("GPU failed")), \
             patch.object(api, "run_graph", side_effect=AssertionError("legacy restart")):
            with self.assertRaisesRegex(RuntimeError, 'GPU failed'):
                api.bfs(self.graph, backend='auto', output=self.root/'failed')

    def test_auto_rejects_unsupported_calls_without_dispatching(self):
        def original(graph, **kwargs):
            self.fail("auto dispatched to the original CayleyPy backend")
        with patch.object(CayleyGraph, 'bfs', original):
            api.enable_native(default_backend='auto')
            with patch.object(api, 'run_graph') as run:
                for kwargs in (dict(return_all_edges=True), dict(start_states=[[0,1,2],[2,1,0]])):
                    with self.subTest(kwargs=kwargs), self.assertRaises(NotImplementedError):
                        self.graph.bfs(**kwargs)
                run.assert_not_called()
            api.disable_native()

    def test_full_retained_layer_is_available(self):
        def full(*args, **kwargs):
            result = self.traversal(*args, **kwargs)
            result.report["layer_sizes"] = [1,1,1]
            return result
        with patch("multigpubfs.api.BfsSession.bfs", side_effect=full):
            result=api.bfs(self.graph, output=self.root/'full')
        self.assertEqual(result.last_layer().tolist(), [[2,1,0]])

    def test_explicit_devices_and_budget_forwarded(self):
        with patch.object(api, 'run_graph', side_effect=self.native):
            api.bfs(self.graph, output=self.root/'devices',
                    native_options=api.NativeOptions(devices=(1,0),max_seconds=12,autotune=False))
        self.assertEqual(self.options, dict(devices=(1,0),max_seconds=12,autotune=False,memory_backend='legacy',segment_rows=1<<32,memory_preset='balanced',segment_strategy='atomic',bitmap_owner_page=None))

    def test_legacy_pin_preserves_device_order_and_preset(self):
        options = api.NativeOptions(devices=(1,0), memory_backend="legacy")
        with patch.object(api, "run_graph", side_effect=self.native):
            api.bfs(self.graph, gpus=2, preset="maxmemory", native_options=options, output=self.root/"legacy")
        self.assertEqual(self.options["devices"], (1,0))
        self.assertEqual(self.options["memory_backend"], "legacy")
        self.assertEqual(self.options["memory_preset"], "maxmemory")
        with self.assertRaisesRegex(ValueError, "STATE_ARCHIVE_REQUIRES_SEGMENTED_BACKEND"):
            api.bfs(self.graph, native_options=options, save_all_states=True)

    def test_explicit_memory_backend_is_forwarded(self):
        for backend in ('segmented24', 'permutation_bitmap'):
            with self.subTest(backend=backend):
                with patch.object(api, 'run_graph', side_effect=self.native):
                    api.bfs(self.graph, output=self.root/backend,
                            native_options=api.NativeOptions(memory_backend=backend))
                self.assertEqual(self.options['memory_backend'],backend)

    def test_collision_with_other_integration(self):
        api.enable_native()
        installed = CayleyGraph.bfs
        CayleyGraph.bfs = lambda graph: None
        try:
            with self.assertRaises(RuntimeError): api.disable_native()
        finally: CayleyGraph.bfs = installed

if __name__ == '__main__': unittest.main()
