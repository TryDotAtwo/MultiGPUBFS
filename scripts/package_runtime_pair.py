"""Split one pinned Actions wheel into an exact CLI/CUDA target runtime pair.

This copies checked bytes only. It never builds, patches or loads a native file,
and leaves the index's common runtime and all other target cohorts unchanged.
"""

import argparse
import copy
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from multigpubfs.architecture_support import NATIVE_ARCHITECTURES, PTX_ARCHITECTURES
from multigpubfs.native_assets import AssetManager
from scripts.package_diagnostic_variants import cuda_source_identity

REPOSITORY = "TryDotAtwo/MultiGPUBFS"
WORKFLOW = ".github/workflows/package-native.yml"
SOURCE = re.compile(r"[0-9a-f]{40}")
CHECKSUM = re.compile(r"[0-9a-f]{64}")
NATIVE_PREFIX = re.compile(r"(?:[^/]+\.data/(?:platlib|purelib)/)?multigpubfs/_native/(.+)")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest_file(path):
    with Path(path).open("rb") as stream:
        return digest_stream(stream)


def digest_stream(stream, destination=None):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
        digest.update(block)
        if destination is not None:
            destination.write(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def artifact_binding(run, artifact, run_id, artifact_id, package_source):
    require(SOURCE.fullmatch(package_source), "PACKAGE_SOURCE_COMMIT")
    require(run.get("id") == run_id and run.get("path") == WORKFLOW
            and run.get("conclusion") == "success" and run.get("status") == "completed"
            and run.get("head_repository", {}).get("full_name") == REPOSITORY
            and run.get("head_sha") == package_source, "PACKAGE_ACTIONS_RUN_BINDING")
    workflow_run = artifact.get("workflow_run", {})
    require(artifact.get("id") == artifact_id and artifact.get("name") == "native-pip-wheel"
            and artifact.get("expired") is False and artifact.get("size_in_bytes", 0) > 0
            and workflow_run.get("id") == run_id
            and workflow_run.get("head_sha") == package_source, "PACKAGE_ACTIONS_ARTIFACT_BINDING")
    return {"repository": REPOSITORY, "workflow": WORKFLOW, "run_id": run_id,
            "artifact_id": artifact_id, "artifact_name": artifact["name"],
            "package_source_commit": package_source,
            "artifact_digest": artifact.get("digest"),
            "artifact_size_in_bytes": artifact["size_in_bytes"]}


def download_artifact(run_id, artifact_id, package_source, folder):
    def api(path):
        return json.loads(subprocess.check_output(["gh", "api", "repos/" + REPOSITORY + path], timeout=120))

    binding = artifact_binding(api("/actions/runs/" + str(run_id)),
                               api("/actions/artifacts/" + str(artifact_id)),
                               run_id, artifact_id, package_source)
    archive_path = folder / "actions-artifact.zip"
    with archive_path.open("wb") as output:
        subprocess.run(["gh", "api", "repos/" + REPOSITORY + "/actions/artifacts/"
                        + str(artifact_id) + "/zip"], stdout=output, check=True, timeout=600)
    binding["download_sha256"] = digest_file(archive_path)
    binding["download_size"] = archive_path.stat().st_size
    declared = binding["artifact_digest"]
    if declared is not None:
        require(declared == "sha256:" + binding["download_sha256"], "PACKAGE_ACTIONS_DOWNLOAD_CHECKSUM")
    with zipfile.ZipFile(archive_path) as archive:
        files = [entry for entry in archive.infolist() if not entry.is_dir()]
        require(len(files) <= 256, "PACKAGE_ACTIONS_ARCHIVE_FILE_COUNT")
        wheels = [entry for entry in files if entry.filename.endswith(".whl")]
        receipts = [entry for entry in files if entry.filename == "manifest.json"]
        require(len(wheels) == 1 and len(receipts) == 1, "PACKAGE_ACTIONS_ARCHIVE_LAYOUT")
        for entry in (wheels[0], receipts[0]):
            require(PurePosixPath(entry.filename).name == entry.filename
                    and not stat.S_ISLNK(entry.external_attr >> 16), "PACKAGE_ACTIONS_ARCHIVE_PATH")
            limit = 1_500_000_000 if entry is wheels[0] else 2_000_000
            require(0 < entry.file_size <= limit, "PACKAGE_ACTIONS_ARCHIVE_SIZE")
            with archive.open(entry) as source, (folder / entry.filename).open("wb") as output:
                shutil.copyfileobj(source, output, 4 * 1024 * 1024)
    return binding


def emit_component(output, name, member, payload, mode, build, release_tag):
    path = output / (name + ".tar.gz")
    with path.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as archive, payload.open("rb") as source:
            entry = tarfile.TarInfo(member)
            entry.mode, entry.size, entry.mtime = mode, payload.stat().st_size, 0
            archive.addfile(entry, source)
    return {"url": "https://github.com/" + REPOSITORY + "/releases/download/"
                   + release_tag + "/" + path.name,
            "sha256": digest_file(path), "size": path.stat().st_size,
            "files": {member: {"sha256": digest_file(payload), "size": payload.stat().st_size, "mode": mode}},
            "build": build}


def assemble_pair(artifact_dir, output, base_index_path, binding, *, package_source,
                  native_source, cuda_source, release_tag, target="universal"):
    for source in (package_source, native_source, cuda_source):
        require(SOURCE.fullmatch(source), "RUNTIME_PAIR_SOURCE_COMMIT")
    require(re.fullmatch(r"[a-z0-9_-]+", release_tag), "RUNTIME_PAIR_RELEASE_TAG")
    require(target == "universal" or type(target) is int and target in NATIVE_ARCHITECTURES,
            "RUNTIME_PAIR_SUPPORTED_TARGET")
    universal = target == "universal"
    architectures = list(NATIVE_ARCHITECTURES) if universal else [target]
    ptx = list(PTX_ARCHITECTURES) if universal else []
    require(binding.get("repository") == REPOSITORY and binding.get("workflow") == WORKFLOW
            and binding.get("package_source_commit") == package_source
            and type(binding.get("run_id")) is int and binding["run_id"] > 0
            and type(binding.get("artifact_id")) is int and binding["artifact_id"] > 0,
            "RUNTIME_PAIR_ARTIFACT_BINDING")
    receipt = json.loads((artifact_dir / "manifest.json").read_text(encoding="utf-8"))
    wheel_name = receipt["wheel"]
    require(receipt.get("schema") == 1 and PurePosixPath(wheel_name).name == wheel_name
            and wheel_name.endswith(".whl"), "RUNTIME_PAIR_WHEEL_RECEIPT")
    wheel = artifact_dir / wheel_name
    require(wheel.stat().st_size == receipt["size"] and digest_file(wheel) == receipt["sha256"],
            "RUNTIME_PAIR_WHEEL_CHECKSUM")
    base = json.loads(base_index_path.read_text(encoding="utf-8"))
    AssetManager(base, output.parent / "unused-schema-cache")
    require(base["id"] != release_tag, "RUNTIME_PAIR_INDEX_ID")
    shared = base["components"][base["common"]]["files"]
    common_files = {name: row for name, row in shared.items() if name != "bin/mgbfs"}
    require(all(name.startswith(("lib/", "licenses/")) for name in common_files), "RUNTIME_PAIR_COMMON_LAYOUT")

    with zipfile.ZipFile(wheel) as archive, tempfile.TemporaryDirectory(prefix="mgbfs-runtime-pair-") as temporary:
        entries = {}
        package_infos = []
        for entry in archive.infolist():
            if entry.is_dir():
                continue
            match = NATIVE_PREFIX.fullmatch(entry.filename)
            if match:
                name = match[1]
                require(name not in entries and ".." not in PurePosixPath(name).parts
                        and not name.startswith("/") and "\\" not in name
                        and not stat.S_ISLNK(entry.external_attr >> 16), "RUNTIME_PAIR_NATIVE_MEMBER")
                entries[name] = entry
            if re.fullmatch(r"(?:[^/]+\.data/(?:platlib|purelib)/)?multigpubfs/_package_info\.json", entry.filename):
                package_infos.append(entry)
        require("manifest.json" in entries and len(package_infos) == 1, "RUNTIME_PAIR_EMBEDDED_METADATA")
        manifest = json.loads(archive.read(entries["manifest.json"]))
        package_info = json.loads(archive.read(package_infos[0]))
        require(manifest == receipt["manifest"] and package_info.get("source_commit") == package_source
                and manifest.get("package_source_commit") == package_source, "RUNTIME_PAIR_PACKAGE_SOURCE")
        require(manifest.get("native_binary_source_commit", manifest.get("source_commit")) == native_source
                and manifest.get("cuda_library_source_commit", manifest.get("source_commit")) == cuda_source,
                "RUNTIME_PAIR_NATIVE_SOURCE")
        require(manifest.get("platform", "linux_x86_64") == "linux_x86_64"
                and manifest.get("architectures") == architectures and manifest.get("ptx_architectures") == ptx
                and manifest.get("cuda_runtime_linkage") == "Shared", "RUNTIME_PAIR_NATIVE_TARGET")
        if universal:
            inventory = manifest.get("fatbinary_inventory") or {}
            modules = inventory.get("modules", [])
            require(bool(modules) and len(set(modules)) == len(modules)
                    and inventory.get("native_module_counts") == {str(sm): len(modules) for sm in architectures}
                    and inventory.get("ptx_module_counts") == {str(sm): len(modules) for sm in ptx},
                    "RUNTIME_PAIR_UNIVERSAL_INVENTORY")
        require(manifest.get("cuda_toolkit") == base["native_metadata"]["cuda_toolkit"], "RUNTIME_PAIR_TOOLKIT")
        require(manifest.get("bundled_runtime") == base["native_metadata"].get("bundled_runtime"),
                "RUNTIME_PAIR_BUNDLED_RUNTIME")
        hashes = manifest.get("sha256", {})
        require({"bin/mgbfs", "lib/libmgbfs_cuda.so", *common_files} <= set(hashes)
                and set(hashes) <= set(entries), "RUNTIME_PAIR_NATIVE_INVENTORY")
        # A newly introduced runtime or notice cannot disappear from the reused common.
        actual_common = {name for name in entries if name.startswith(("lib/", "licenses/"))
                         and name != "lib/libmgbfs_cuda.so"}
        require(actual_common == set(common_files), "RUNTIME_PAIR_COMMON_FILE_SET")
        scratch = Path(temporary)
        payloads = {"bin/mgbfs": scratch / "mgbfs", "lib/libmgbfs_cuda.so": scratch / "libmgbfs_cuda.so"}
        for name, expected in hashes.items():
            require(isinstance(expected, str) and CHECKSUM.fullmatch(expected), "RUNTIME_PAIR_MANIFEST_CHECKSUM")
            with archive.open(entries[name]) as source:
                if name in payloads:
                    with payloads[name].open("wb") as destination:
                        actual = digest_stream(source, destination)
                else:
                    actual = digest_stream(source)
            require(actual == expected, "RUNTIME_PAIR_NATIVE_CHECKSUM " + name)
            if name in common_files:
                pinned = common_files[name]
                require(actual == pinned["sha256"] and entries[name].file_size == pinned["size"],
                        "RUNTIME_PAIR_COMMON_CHECKSUM " + name)
        require(stat.S_IMODE(entries["bin/mgbfs"].external_attr >> 16) == 0o755,
                "RUNTIME_PAIR_EXECUTABLE_MODE")
        identity = cuda_source_identity(ROOT, cuda_source)
        for field, value in identity.items():
            require(field not in manifest or manifest[field] == value, "RUNTIME_PAIR_CUDA_SOURCE_IDENTITY " + field)
        # Two wheels from one checkout can link different executables. Keep
        # both byte identities when adding the second target to the index.
        variant = "universal" if universal else f"sm{target}"
        cuda_id = f"cuda-{variant}-{cuda_source[:12]}-{native_source[:12]}"
        cli_id = f"native-executable-{variant}-{native_source[:12]}"
        require(cuda_id not in base["components"] and cli_id not in base["components"], "RUNTIME_PAIR_COMPONENT_ID_EXISTS")
        require(not output.exists() or not any(output.iterdir()), "RUNTIME_PAIR_OUTPUT_NOT_EMPTY")
        output.mkdir(parents=True, exist_ok=True)
        provenance = dict(binding, wheel=wheel_name, wheel_sha256=receipt["sha256"], wheel_size=receipt["size"])
        common_build = {"package_source_commit": package_source, "cuda_toolkit": manifest["cuda_toolkit"],
                        "actions_wheel": provenance,
                        "scope": "Unmodified checked Actions-wheel bytes; GPU execution acceptance is separate"}
        cli_build = dict(common_build, source_commit=native_source,
                         packaged_sha256=hashes["bin/mgbfs"])
        cuda_build = dict(common_build, **identity, source_commit=cuda_source, runtime="Shared",
                          architectures=architectures, ptx_architectures=ptx,
                          packaged_sha256=hashes["lib/libmgbfs_cuda.so"])
        index = copy.deepcopy(base)
        index["id"] = release_tag
        index["components"][cli_id] = emit_component(output, cli_id, "bin/mgbfs", payloads["bin/mgbfs"],
                                                     0o755, cli_build, release_tag)
        index["components"][cuda_id] = emit_component(output, cuda_id, "libmgbfs_cuda.so",
                                                      payloads["lib/libmgbfs_cuda.so"], 0o644, cuda_build, release_tag)
        index["production"][str(target)] = cuda_id
        profiles = index.setdefault("runtime_profiles", {})
        old_selected = base["production"].get(str(target))
        if universal:
            # Cover old standalone libraries that still share the legacy CLI.
            # Leave separately versioned SM pairs alone. Named prefetch and
            # live selection must resolve to exactly the same component.
            for sm in architectures:
                previous = base["production"].get(str(sm))
                if previous == old_selected or previous not in profiles:
                    index["production"][str(sm)] = cuda_id
        if old_selected not in index["production"].values():
            profiles.pop(old_selected, None)
        profiles[cuda_id] = {"executable": cli_id,
                             "native_metadata": {"native_binary_source_commit": native_source},
                             "diagnostics": {}}
        AssetManager(index, output.parent / "unused-schema-cache")
        write_json(output / "native-assets.json", index)
        result = {"schema": 1, "status": "CHECKED_RUNTIME_PAIR_NEEDS_GPU_ACCEPTANCE", "target": target,
                  "base_index_id": base["id"], "base_index_sha256": digest_file(base_index_path),
                  "index_id": index["id"], "artifact": provenance,
                  "package_source_commit": package_source, "native_binary_source_commit": native_source,
                  "cuda_library_source_commit": cuda_source, "cuda_identity": identity,
                  "common_component": base["common"], "common_unchanged": True,
                  "runtime_files_checked": sorted(common_files),
                  "new_components": [cli_id, cuda_id],
                  "files": {path.name: {"sha256": digest_file(path), "size": path.stat().st_size}
                            for path in sorted(output.iterdir())}}
        write_json(output / "runtime-pair-manifest.json", result)
        (output / "SHA256SUMS").write_text("".join(digest_file(path) + "  " + path.name + "\n"
                                                    for path in sorted(output.iterdir())), encoding="utf-8")
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-run", type=int, required=True)
    parser.add_argument("--artifact-id", type=int, required=True)
    parser.add_argument("--package-source", required=True)
    parser.add_argument("--native-source", required=True)
    parser.add_argument("--cuda-source", required=True)
    parser.add_argument("--release-tag", required=True)
    parser.add_argument("--target", default="universal", choices=["universal", *(f"sm{sm}" for sm in NATIVE_ARCHITECTURES)])
    parser.add_argument("--base-index", type=Path, default=ROOT / "multigpubfs/native_assets.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(args.package_run > 0 and args.artifact_id > 0, "PACKAGE_ACTIONS_INPUT")
    for source in (args.package_source, args.native_source, args.cuda_source):
        require(SOURCE.fullmatch(source), "RUNTIME_PAIR_SOURCE_COMMIT")
    with tempfile.TemporaryDirectory(prefix="mgbfs-package-artifact-") as temporary:
        folder = Path(temporary)
        binding = download_artifact(args.package_run, args.artifact_id, args.package_source, folder)
        exists = subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", args.cuda_source + ":cuda"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
        if not exists:
            subprocess.run(["git", "-C", str(ROOT), "-c", "credential.helper=!gh auth git-credential",
                            "fetch", "--no-tags", "--depth=1", "origin", args.cuda_source], check=True, timeout=180)
        result = assemble_pair(folder, args.output, args.base_index, binding,
                               package_source=args.package_source, native_source=args.native_source,
                               cuda_source=args.cuda_source, release_tag=args.release_tag,
                               target="universal" if args.target == "universal" else int(args.target[2:]))
        print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
