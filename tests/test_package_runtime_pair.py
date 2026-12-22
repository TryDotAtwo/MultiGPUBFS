"""Small producer fixtures; no native compilation, loading or GPU discovery."""

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts import package_runtime_pair as producer
from test_native_assets_diagnostics import fixture


PACKAGE = "1" * 40
NATIVE = "2" * 40
CUDA = "3" * 40
IDENTITY = {"cuda_source_tree": "4" * 40, "cuda_cmake_blob": "5" * 40,
            "cuda_kernel_source_sha256": "6" * 64}


class RuntimePairProducer(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.base, _ = fixture()
        self.base["executable"] = "old-executable"
        old_cli = copy.deepcopy(self.base["components"]["common"])
        old_cli["files"] = {"bin/mgbfs": old_cli["files"]["bin/mgbfs"]}
        self.base["components"]["old-executable"] = old_cli
        self.base_path = self.root / "base-index.json"
        self.base_path.write_text(json.dumps(self.base))
        self.artifact = self.root / "artifact"
        self.artifact.mkdir()
        self.files = {"bin/mgbfs": b"new CLI bytes", "lib/libmgbfs_cuda.so": b"unchanged CUDA bytes",
                      "lib/libcudart.so.12": b"private runtime", "lib/libnccl.so.2": b"private nccl",
                      "licenses/notice.txt": b"fixture"}
        self.manifest = {"schema": 1, "platform": "linux_x86_64", "source_commit": CUDA,
                         "package_source_commit": PACKAGE, "native_binary_source_commit": NATIVE,
                         "cuda_library_source_commit": CUDA, "architectures": [86], "ptx_architectures": [],
                         "cuda_runtime_linkage": "Shared", "cuda_toolkit": "12.9.86",
                         "bundled_runtime": self.base["native_metadata"]["bundled_runtime"]}
        self.binding = {"repository": producer.REPOSITORY, "workflow": producer.WORKFLOW,
                        "package_source_commit": PACKAGE, "run_id": 123, "artifact_id": 456}

    def wheel(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["sha256"] = {name: hashlib.sha256(data).hexdigest() for name, data in self.files.items()}
        path = self.artifact / "multigpubfs-fixture.whl"
        with zipfile.ZipFile(path, "w") as archive:
            for name, data in {**self.files, "manifest.json": json.dumps(manifest).encode()}.items():
                entry = zipfile.ZipInfo("multigpubfs/_native/" + name)
                entry.external_attr = (0o100755 if name == "bin/mgbfs" else 0o100644) << 16
                archive.writestr(entry, data)
            archive.writestr(zipfile.ZipInfo("multigpubfs/_package_info.json"),
                             json.dumps({"source_commit": PACKAGE}))
        producer.write_json(self.artifact / "manifest.json",
                            {"schema": 1, "wheel": path.name, "sha256": producer.digest_file(path),
                             "size": path.stat().st_size, "manifest": manifest})

    def assemble(self, name="output", *, target=86):
        self.wheel()
        with patch.object(producer, "cuda_source_identity", return_value=IDENTITY):
            result = producer.assemble_pair(self.artifact, self.root / name, self.base_path, self.binding,
                                            package_source=PACKAGE, native_source=NATIVE, cuda_source=CUDA,
                                            release_tag=f"runtime-pair-{target}", target=target)
        return result, json.loads((self.root / name / "native-assets.json").read_text())

    def test_exact_target_pair_preserves_common_and_other_cohorts(self):
        result, index = self.assemble()
        selected = index["production"]["86"]
        cli = index["runtime_profiles"][selected]["executable"]
        self.assertEqual(index["components"][cli]["build"]["source_commit"], NATIVE)
        self.assertEqual(index["components"][selected]["build"]["source_commit"], CUDA)
        self.assertEqual(index["components"][selected]["build"]["cuda_kernel_source_sha256"], IDENTITY["cuda_kernel_source_sha256"])
        self.assertEqual(index["components"][selected]["files"]["libmgbfs_cuda.so"]["sha256"], hashlib.sha256(self.files["lib/libmgbfs_cuda.so"]).hexdigest())
        self.assertEqual(index["components"][index["common"]], self.base["components"][self.base["common"]])
        self.assertEqual(index["executable"], self.base["executable"])
        self.assertEqual(index["diagnostics"], self.base["diagnostics"])
        self.assertEqual({key: value for key, value in index["production"].items() if key != "86"},
                         {key: value for key, value in self.base["production"].items() if key != "86"})
        manager = producer.AssetManager(index, self.root / "cache")
        self.assertEqual(manager._controls(selected), {})
        self.assertEqual(manager._executable(selected), cli)
        self.assertEqual(manager._executable(index["production"]["75"]), "old-executable")
        self.assertEqual(manager._layout(selected)[2]["native_binary_source_commit"], NATIVE)
        repeated, _ = self.assemble("second-output")
        self.assertEqual(result["files"], repeated["files"])

    def test_parallel_release_merge_preserves_both_profiles_and_checks_manifest(self):
        from scripts.merge_runtime_indexes import merge

        _, single = self.assemble("sm86")
        self.files["bin/mgbfs"] = b"universal CLI"
        self.files["lib/libmgbfs_cuda.so"] = b"universal CUDA"
        self.manifest.update(architectures=producer.NATIVE_ARCHITECTURES,
                             ptx_architectures=producer.PTX_ARCHITECTURES)
        self.manifest["fatbinary_inventory"] = {
            "modules": ["rank", "route"],
            "native_module_counts": {str(sm): 2 for sm in producer.NATIVE_ARCHITECTURES},
            "ptx_module_counts": {str(sm): 2 for sm in producer.PTX_ARCHITECTURES},
        }
        _, wide = self.assemble("wide", target="universal")
        args = self.base_path, self.root / "wide", self.root / "sm86", "merged-pair"
        merged = merge(*args)
        for key, index in (("86", single), ("universal", wide)):
            cuda = index["production"][key]
            self.assertEqual(merged["production"][key], cuda)
            self.assertEqual(merged["runtime_profiles"][cuda], index["runtime_profiles"][cuda])
        receipt = self.root / "sm86" / "runtime-pair-manifest.json"
        row = json.loads(receipt.read_text())
        row["base_index_sha256"] = "0" * 64
        producer.write_json(receipt, row)
        with self.assertRaisesRegex(ValueError, "MERGE_MANIFEST"):
            merge(*args)

    def test_universal_uses_its_own_cli_and_requires_every_module(self):
        _, single = self.assemble()
        self.base_path.write_text(json.dumps(single))
        self.files["bin/mgbfs"] = b"linked against universal CUDA"
        self.files["lib/libmgbfs_cuda.so"] = b"universal CUDA"
        self.manifest.update(architectures=producer.NATIVE_ARCHITECTURES,
                             ptx_architectures=producer.PTX_ARCHITECTURES)
        self.manifest["fatbinary_inventory"] = {
            "modules": ["rank", "route"],
            "native_module_counts": {str(sm): 2 for sm in producer.NATIVE_ARCHITECTURES},
            "ptx_module_counts": {str(sm): 2 for sm in producer.PTX_ARCHITECTURES},
        }
        _, index = self.assemble("cluster", target="universal")
        manager = producer.AssetManager(index, self.root / "cache")
        from test_native_assets_diagnostics import hardware
        local = manager.select(hardware(86))
        external = manager.select(hardware(86), universal=True)
        self.assertEqual(local, single["production"]["86"])
        self.assertNotEqual(manager._executable(local), manager._executable(external))
        for sm in producer.NATIVE_ARCHITECTURES:
            if sm != 86:
                self.assertEqual(manager.select(hardware(sm)), external)
        planned = manager.prefetch([70, 75, 103], dry_run=True)
        self.assertEqual([row["component"] for row in planned["components"]],
                         [single["common"], manager._executable(external), external])
        missing = copy.deepcopy(index)
        missing["components"][external]["build"]["architectures"].remove(103)
        from multigpubfs.native_assets import AssetError
        with self.assertRaisesRegex(AssetError, "NATIVE_TARGET_MISMATCH"):
            producer.AssetManager(missing, self.root / "cache")
        files, _, metadata = manager._layout(external)
        self.assertEqual(files["bin/mgbfs"]["sha256"], hashlib.sha256(self.files["bin/mgbfs"]).hexdigest())
        self.assertEqual(metadata["architectures"], producer.NATIVE_ARCHITECTURES)
        self.assertEqual(metadata["ptx_architectures"], producer.PTX_ARCHITECTURES)
        self.manifest["fatbinary_inventory"]["native_module_counts"]["70"] = 1
        with self.assertRaisesRegex(ValueError, "UNIVERSAL_INVENTORY"):
            self.assemble("missing", target="universal")

    def test_changed_shared_bytes_or_provenance_cannot_be_relabelled(self):
        original_files, original_manifest = copy.deepcopy(self.files), copy.deepcopy(self.manifest)
        for field in ("runtime-bytes", "native-source", "toolkit"):
            with self.subTest(field=field):
                self.files, self.manifest = copy.deepcopy(original_files), copy.deepcopy(original_manifest)
                if field == "runtime-bytes":
                    self.files["lib/libnccl.so.2"] = b"different runtime with self-consistent wheel manifest"
                elif field == "native-source":
                    self.manifest["native_binary_source_commit"] = "7" * 40
                else:
                    self.manifest["cuda_toolkit"] = "13.0"
                with self.assertRaisesRegex(ValueError, "RUNTIME_PAIR_(COMMON_CHECKSUM|NATIVE_SOURCE|TOOLKIT)"):
                    self.assemble(field)

    def test_existing_cuda_fingerprint_must_match_source_identity(self):
        self.manifest["cuda_kernel_source_sha256"] = "7" * 64
        with self.assertRaisesRegex(ValueError, "RUNTIME_PAIR_CUDA_SOURCE_IDENTITY"):
            self.assemble()

    def test_artifact_must_belong_to_successful_expected_package_run(self):
        run = {"id": 123, "path": producer.WORKFLOW, "conclusion": "success", "status": "completed",
               "head_repository": {"full_name": producer.REPOSITORY}, "head_sha": PACKAGE}
        artifact = {"id": 456, "name": "native-pip-wheel", "expired": False, "size_in_bytes": 100,
                    "workflow_run": {"id": 123, "head_sha": PACKAGE}}
        self.assertEqual(producer.artifact_binding(run, artifact, 123, 456, PACKAGE)["artifact_id"], 456)
        artifact["workflow_run"]["id"] = 999
        with self.assertRaisesRegex(ValueError, "PACKAGE_ACTIONS_ARTIFACT_BINDING"):
            producer.artifact_binding(run, artifact, 123, 456, PACKAGE)


if __name__ == "__main__":
    unittest.main()
