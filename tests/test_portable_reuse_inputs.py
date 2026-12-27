"""The real repack classifier must distinguish validation from native inputs."""

import unittest
from pathlib import PurePosixPath

from scripts.reuse_portable_native import changed_package


class RepackInputs(unittest.TestCase):
    def test_runtime_index_is_replaced_in_the_wheel(self):
        path = PurePosixPath("multigpubfs/native_assets.json")
        changes = b"A\0scripts/package_runtime_pair.py\0M\0" + bytes(path) + b"\0"
        self.assertEqual(changed_package(lambda *args: changes, "old", "new", rebuild_cli=True),
                         ([(b"M", path)], None))

    def test_delivery_paths_and_native_boundaries(self):
        cases = (
            (".github/bfs-ledger.json", True, True),
            (".github/bfs-portability.json", True, True),
            ("benchmarks/portability/observe.py", True, True),
            ("scripts/segmented_benchmark_gpu.py", True, True),
            ("benchmarks/preset-capacity/heisenberg_auto.py", True, True),
            ("scripts/build_count_trace_cli.py", True, True),
            (".github/workflows/check-native-runtime-pairs.yml", False, True),
            ("scripts/validation/installed_affine_packed_consumer.py", False, True),
            ("crates/mgbfs-runtime/src/permutation_bitmap/affine_packed.rs", False, False),
            ("crates/mgbfs-runtime/src/permutation_bitmap/affine_packed.rs", True, True),
            ("cuda/dense_bitmap.cu", True, False),
            ("scripts/build_portable_native.py", True, False),
            ("multigpubfs/artifact_metadata.py", True, False),
        )
        for path, rebuild, accepted in cases:
            with self.subTest(path=path, rebuild=rebuild):
                def git(*args):
                    self.assertEqual(args[0], "diff")
                    return b"M\0" + path.encode() + b"\0"

                if accepted:
                    self.assertEqual(changed_package(git, "old", "new", rebuild_cli=rebuild), ([], None))
                else:
                    with self.assertRaisesRegex(ValueError, "Cannot reuse"):
                        changed_package(git, "old", "new", rebuild_cli=rebuild)


if __name__ == "__main__":
    unittest.main()
