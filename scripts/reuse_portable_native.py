"""Reuse checksummed native artifacts from an immutable Release or Actions build."""

import argparse
import base64
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.request
import zipfile


def reuse_release(tag):
    base = "https://github.com/TryDotAtwo/MultiGPUBFS/releases/download/" + tag + "/"
    receipt = json.loads(urllib.request.urlopen(base + "manifest.json", timeout=120).read())
    work = Path("/tmp/mgbfs-portable")
    (work / "target/release").mkdir(parents=True)
    (work / "native-build").mkdir()
    wheel = work / "accepted.whl"
    urllib.request.urlretrieve(base + receipt["wheel"], wheel)
    assert hashlib.sha256(wheel.read_bytes()).hexdigest() == receipt["sha256"]
    with zipfile.ZipFile(wheel) as archive:
        names = {
            name[name.index("multigpubfs/_native/"):]: name
            for name in archive.namelist()
            if "multigpubfs/_native/" in name and not name.endswith("/")
        }
        manifest = json.loads(archive.read(names["multigpubfs/_native/manifest.json"]))
        for name, target in (
            ("bin/mgbfs", work / "target/release/mgbfs"),
            ("lib/libmgbfs_cuda.so", work / "native-build/libmgbfs_cuda.so"),
        ):
            data = archive.read(names["multigpubfs/_native/" + name])
            assert hashlib.sha256(data).hexdigest() == manifest["sha256"][name]
            target.write_bytes(data)
    (work / "target/release/mgbfs").chmod(0o755)
    (work / "native-manifest.json").write_text(json.dumps(manifest))


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def changed_package(git, source, target, *, rebuild_cli=False):
    changes = git("diff", "--no-ext-diff", "--no-renames", "--name-status", "-z", source, target, "--")
    entries = iter(changes.split(b"\0")[:-1])
    modules = []
    version = None
    for status, raw_path in zip(entries, entries):
        path = PurePosixPath(os.fsdecode(raw_path))
        # CI definitions and validation consumers do not enter the wheel or
        # alter its native build. Classify their directories rather than keep
        # a list that breaks whenever an independent check is added.
        # Controller requests live directly under .github. They describe
        # remote jobs, never package inputs. Keep native checks independent.
        if path.parent == PurePosixPath(".github") and path.name.startswith("bfs-") and path.suffix == ".json":
            continue
        if (len(path.parts) > 1 and path.parts[0] in {"docs", "kaggle", "tests"}) or path.parts[:2] in {
            (".github", "workflows"), ("scripts", "validation"),
            ("benchmarks", "preset-capacity"), ("benchmarks", "portability"),
            ("scripts", "vast_bfs"),
        } or path.as_posix() in {
            # Run requests and the remote observation consumer do not
            # contribute Python modules, the Rust CLI or CUDA sources.
            ".github/native-package.json",
            "scripts/bfs_accounting.py",
            "README.md",
            "scripts/benchmark_segmented_presets.py",
            "scripts/segmented_benchmark_gpu.py",
            "scripts/build_count_trace_cli.py",
            "scripts/package_runtime_pair.py",
            "scripts/merge_runtime_indexes.py",
            "scripts/reuse_portable_native.py",
        }:
            continue
        if rebuild_cli and (path.parts[0] == "crates" or path.as_posix() in {"Cargo.toml", "Cargo.lock"}):
            continue
        if status == b"M" and path.as_posix() == "pyproject.toml":
            previous, current = (git("show", f"{commit}:{path}") for commit in (source, target))
            assignment = rb'^version = "([0-9]+\.[0-9]+\.[0-9]+(?:\.dev[0-9]+)?)"$'
            old, new = (re.search(assignment, data, re.MULTILINE) for data in (previous, current))
            if old is None or new is None or previous[:old.start(1)] + new[1] + previous[old.end(1):] != current:
                raise ValueError("Only a package version change is supported in pyproject.toml during repack")
            version = old[1].decode(), new[1].decode()
            continue
        # The default download index is package data. Repack its exact Git
        # bytes alongside the Python modules, even for a bundled CLI rebuild.
        if status == b"M" and path.as_posix() == "multigpubfs/native_assets.json":
            modules.append((status, path))
            continue
        if (
            status in (b"A", b"M")
            and path.parent == PurePosixPath("multigpubfs")
            and path.suffix == ".py"
            and path.name not in {"architecture_support.py", "artifact_metadata.py"}
        ):
            modules.append((status, path))
            continue
        raise ValueError(f"Cannot reuse the portable wheel with a source change to {path}")
    return modules, version


NATIVE_BUILD_INPUTS = (
    "Cargo.toml", "Cargo.lock", "crates", "cuda",
    "scripts/build_portable_native.py", "scripts/native_build_targets.py",
    "scripts/fatbinary_inventory.py", "scripts/package_github_wheel.py",
    "multigpubfs/architecture_support.py", "multigpubfs/artifact_metadata.py",
    "kaggle/library-owner/kernel.py", "kaggle/native-primitives/kernel.py",
)


def check_auto_source(git, source, target):
    """The push resolver may only reuse a source accepted by the normal repacker."""
    changed_package(git, source, target)
    if git("diff", "--no-ext-diff", "--no-renames", "--name-only", source, target,
           "--", *NATIVE_BUILD_INPUTS):
        raise ValueError("Native build inputs changed since the package run")


def check_auto_manifest(git, manifest, target, auto_target):
    runtimes = manifest.get("bundled_runtime")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from multigpubfs.architecture_support import NATIVE_ARCHITECTURES, PTX_ARCHITECTURES
    if (auto_target != "universal" or manifest.get("architectures") != NATIVE_ARCHITECTURES
            or manifest.get("ptx_architectures") != PTX_ARCHITECTURES
            or manifest.get("production_build") != "shared-sm120"
            or manifest.get("cuda_runtime_linkage") != "Shared"
            or manifest.get("platform") != "linux_x86_64"
            or not isinstance(runtimes, list) or not runtimes):
        raise ValueError("Auto reuse requires the full shared native and PTX architecture inventory")
    for field in ("native_binary_source_commit", "cuda_library_source_commit"):
        source = manifest.get(field, manifest.get("source_commit"))
        if not isinstance(source, str) or not re.fullmatch("[0-9a-f]{40}", source):
            raise ValueError("Auto reuse needs immutable native source revisions")
        if field == "native_binary_source_commit":
            check_auto_source(git, source, target)
        else:
            # The CUDA library is compiled by cmake -S cuda. A later
            # independently rebuilt Rust executable has its own source
            # proof above. Retain the binding crate and shared build tools.
            inputs = ("crates/mgbfs-cuda", *(p for p in NATIVE_BUILD_INPUTS if p != "crates"))
            if git("diff", "--no-ext-diff", "--no-renames", "--name-only", source, target,
                   "--", *inputs):
                raise ValueError("CUDA build inputs changed since the library build")


def update_wheel_version(tree, version):
    old, new = version
    source = tree / f"multigpubfs-{old}.dist-info"
    metadata = source / "METADATA"
    body, count = re.subn(rb"^Version: " + re.escape(old.encode()) + rb"$",
                          b"Version: " + new.encode(), metadata.read_bytes(), flags=re.MULTILINE)
    if count != 1:
        raise ValueError("The original wheel metadata does not match the source package version")
    metadata.write_bytes(body)
    source.rename(tree / f"multigpubfs-{new}.dist-info")
    data_dir = tree / f"multigpubfs-{old}.data"
    if data_dir.exists():
        data_dir.rename(tree / f"multigpubfs-{new}.data")


def native_records(path, prefix):
    # Wheel unpack verifies these hashes and wheel pack generates a fresh RECORD.
    # Comparing them covers the executable, runtimes and licenses without another
    # pass decompressing the full native payload.
    with zipfile.ZipFile(path) as archive:
        record, = (name for name in archive.namelist() if name.endswith(".dist-info/RECORD"))
        rows = csv.reader(archive.read(record).decode("utf-8").splitlines())
        native = {
            name.removeprefix(prefix): (digest, size, archive.getinfo(name).external_attr >> 16)
            for name, digest, size in rows
            if name.startswith(prefix) and name != prefix + "manifest.json"
        }
    executable = native.get("bin/mgbfs")
    if executable is None or not executable[2] & 0o111:
        raise ValueError("The portable wheel has no executable native CLI")
    if any(not digest or not size for digest, size, _ in native.values()):
        raise ValueError("The portable wheel has native files without checksummed records")
    return native


def rebuild_native_cli(repo, native, scratch, manifest, target):
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all", "--", "Cargo.toml", "Cargo.lock", "crates"],
        cwd=repo,
    )
    if dirty:
        raise ValueError("The Rust CLI build requires the checked-out Git sources")

    libraries = (native / "lib").resolve(strict=True)
    scratch = scratch.resolve(strict=True)
    linker = scratch / "link"
    linker.mkdir()
    (linker / "libcudart.so").symlink_to((libraries / "libcudart.so.12").resolve(strict=True))
    build = scratch / "cargo-target"
    env = dict(os.environ, CARGO_TARGET_DIR=str(build), MGBFS_CUDA_LIB_DIR=str(libraries),
               MGBFS_CUDART_LIB_DIR=str(linker), LD_LIBRARY_PATH=str(libraries))
    subprocess.run(
        ["cargo", "+1.75.0", "build", "--locked", "--release", "-p", "mgbfs-cli", "--features", "cuda"],
        check=True, cwd=repo, env=env,
    )
    executable = native / "bin/mgbfs"
    shutil.copyfile(build / "release/mgbfs", executable)
    subprocess.run(["patchelf", "--set-rpath", "$ORIGIN/../lib", str(executable)], check=True)

    sys.path.insert(0, str(repo))
    from multigpubfs.artifact_metadata import elf_runtime_requirements
    manifest["elf_runtime_requirements"] = elf_runtime_requirements(
        [executable, *sorted(libraries.glob("*.so*")), *sorted(native.glob("diagnostic_variants/*/*.so"))]
    )
    digest = sha256_file(executable)
    manifest["sha256"]["bin/mgbfs"] = digest
    manifest["native_binary_source_commit"] = target
    record_digest = base64.urlsafe_b64encode(bytes.fromhex(digest)).decode().rstrip("=")
    return f"sha256={record_digest}", str(executable.stat().st_size)


def repack_artifact(artifact_dir, source, output, *, rebuild_cli=False, auto_target=None):
    repo = Path(__file__).resolve().parents[1]

    def git(*args):
        return subprocess.check_output(("git", *args), cwd=repo)

    source = git("rev-parse", "--verify", "--end-of-options", source + "^{commit}").decode().strip()
    target = git("rev-parse", "HEAD").decode().strip()
    modules, version = changed_package(git, source, target, rebuild_cli=rebuild_cli)

    receipt = json.loads((artifact_dir / "manifest.json").read_text(encoding="utf-8"))
    name = receipt["wheel"]
    if receipt["schema"] != 1 or Path(name).name != name or not name.endswith(".whl"):
        raise ValueError("Invalid Actions wheel receipt")
    original = artifact_dir / name
    if original.stat().st_size != receipt["size"] or sha256_file(original) != receipt["sha256"]:
        raise ValueError("Actions wheel does not match the receipt size and SHA-256")
    if receipt["manifest"].get("package_source_commit") != source:
        raise ValueError("Actions wheel package source does not match --source")
    if auto_target is not None:
        if rebuild_cli:
            raise ValueError("Auto reuse cannot rebuild the native CLI")
        check_auto_source(git, source, target)
        check_auto_manifest(git, receipt["manifest"], target, auto_target)

    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Wheel output directory must be empty: {output}")
    with tempfile.TemporaryDirectory(prefix="mgbfs-wheel-", dir=output.parent) as scratch:
        unpacked = Path(scratch) / "unpacked"
        packed = Path(scratch) / "packed"
        packed.mkdir()
        subprocess.run([sys.executable, "-m", "wheel", "unpack", "-d", str(unpacked), str(original)], check=True)
        tree, = unpacked.iterdir()
        package_info, = (
            candidate for candidate in tree.rglob("_package_info.json") if candidate.parent.name == "multigpubfs"
        )
        package = package_info.parent
        metadata = json.loads(package_info.read_text(encoding="utf-8"))
        manifest_path = package / "_native" / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest != receipt["manifest"] or metadata.get("source_commit") != source:
            raise ValueError("The embedded package metadata does not match the Actions wheel receipt")

        original_prefix = manifest_path.parent.relative_to(tree).as_posix() + "/"
        expected_native = native_records(original, original_prefix)
        # Older wheel unpack releases extract regular files without their ZIP
        # permissions. Restore from the checked archive before calculating RECORD.
        for file, (_, _, mode) in expected_native.items():
            (manifest_path.parent / file).chmod(stat.S_IMODE(mode))

        if rebuild_cli:
            cuda_source = manifest.get("cuda_library_source_commit", manifest.get("source_commit"))
            if not isinstance(cuda_source, str) or not re.fullmatch("[0-9a-f]{40}", cuda_source):
                raise ValueError("The bundled CUDA library needs an immutable source revision")
            cuda_tree = git("rev-parse", f"{cuda_source}:cuda").decode().strip()
            if git("rev-parse", f"{target}:cuda").decode().strip() != cuda_tree:
                raise ValueError("The CUDA build inputs changed since the bundled library was built")
            if manifest.get("cuda_source_tree", cuda_tree) != cuda_tree:
                raise ValueError("The bundled CUDA tree differs from its recorded revision")
            manifest["cuda_library_source_commit"] = cuda_source
            manifest["cuda_source_tree"] = cuda_tree
            digest, size = rebuild_native_cli(repo, manifest_path.parent, Path(scratch), manifest, target)
            expected_native["bin/mgbfs"] = digest, size, expected_native["bin/mgbfs"][2]
            receipt["status"] = "BUILT_NEEDS_GPU_ACCEPTANCE"

        for status, path in modules:
            destination = package / path.name
            if status == b"A":
                if destination.exists() or destination.is_symlink():
                    raise ValueError(f"New module already exists in the wheel: {path}")
            elif not destination.is_file() or destination.read_bytes() != git("show", f"{source}:{path}"):
                raise ValueError(f"Wheel module differs from the recorded source: {path}")
            destination.write_bytes(git("show", f"{target}:{path}"))

        metadata["source_commit"] = target
        manifest["package_source_commit"] = target
        write_json(package_info, metadata)
        write_json(manifest_path, manifest)

        prefix = original_prefix
        if version is not None:
            update_wheel_version(tree, version)
            old, new = version
            if prefix.startswith(f"multigpubfs-{old}.data/"):
                prefix = prefix.replace(f"multigpubfs-{old}.data/", f"multigpubfs-{new}.data/", 1)
        subprocess.run([sys.executable, "-m", "wheel", "pack", "-d", str(packed), str(tree)], check=True)
        wheel, = packed.glob("*.whl")
        if expected_native != native_records(wheel, prefix):
            raise ValueError("Native payload or file modes changed during wheel repack")
        receipt.update(wheel=wheel.name, size=wheel.stat().st_size, sha256=sha256_file(wheel), manifest=manifest)
        write_json(packed / "manifest.json", receipt)
        (packed / "SHA256SUMS").write_text(f"{receipt['sha256']}  {wheel.name}\n", encoding="utf-8")
        for artifact in packed.iterdir():
            artifact.replace(output / artifact.name)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--check-auto-source":
        repo = Path(__file__).resolve().parents[1]

        def git(*args):
            return subprocess.check_output(("git", *args), cwd=repo)

        source = git("rev-parse", "--verify", "--end-of-options", sys.argv[2] + "^{commit}").decode().strip()
        target = git("rev-parse", "HEAD").decode().strip()
        try:
            check_auto_source(git, source, target)
        except ValueError as error:
            print(f"AUTO_REUSE_SOURCE_INAPPLICABLE {error}")
            raise SystemExit(3) from error
        print(f"AUTO_REUSE_SOURCE_MATCH {source}")
        return
    if len(sys.argv) == 2 and not sys.argv[1].startswith("-"):
        reuse_release(sys.argv[1])
        return
    parser = argparse.ArgumentParser(description=__doc__, epilog="Pass a single release tag to extract Release binaries.")
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--source", required=True, help="Git commit used to build the Actions wheel.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rebuild-cli", action="store_true", help="Rebuild Rust against the unchanged bundled CUDA library.")
    parser.add_argument("--auto-target", choices=("universal",), help="Require exact production build inputs for push-only auto reuse.")
    args = parser.parse_args()
    repack_artifact(args.artifact_dir, args.source, args.output,
                    rebuild_cli=args.rebuild_cli, auto_target=args.auto_target)


if __name__ == "__main__":
    main()
