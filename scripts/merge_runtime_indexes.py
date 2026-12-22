"""Merge two parallel package_runtime_pair releases without fetching native binaries.

Each input directory contains native-assets.json and runtime-pair-manifest.json
from the corresponding trusted release. Archive checksums are cross-checked
against those receipts. AssetManager verifies downloaded bytes at installation.
"""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.package_runtime_pair import (
    AssetManager, NATIVE_ARCHITECTURES, REPOSITORY, SOURCE, WORKFLOW, require,
)


def _read(path):
    raw = path.read_bytes()
    return json.loads(raw), {"sha256": hashlib.sha256(raw).hexdigest(), "size": len(raw)}


def _apply(index, candidate, target, cli, cuda):
    for name in (cli, cuda):
        require(name not in index["components"], "MERGE_COMPONENT_EXISTS")
        index["components"][name] = candidate["components"][name]
    production = index["production"]
    profiles = index.setdefault("runtime_profiles", {})
    old = production.get(str(target))
    production[str(target)] = cuda
    if target == "universal":
        for sm in NATIVE_ARCHITECTURES:
            previous = production.get(str(sm))
            if previous == old or previous not in profiles:
                production[str(sm)] = cuda
    if old not in production.values():
        profiles.pop(old, None)
    profiles[cuda] = candidate["runtime_profiles"][cuda]


def _same_inputs(left, right, paths):
    """Compare tracked trees, modes and blob IDs, without checkout or fetching."""
    if left == right:
        return True

    def inventory(commit):
        raw = subprocess.check_output(
            ["git", "-C", str(ROOT), "ls-tree", "-z", commit, "--", *paths], timeout=30)
        entries = raw.rstrip(b"\0").split(b"\0")
        require({entry.split(b"\t", 1)[-1].decode() for entry in entries} == set(paths),
                "MERGE_SOURCE_INPUT_MISSING")
        return raw

    return inventory(left) == inventory(right)


def merge(base_path, universal, sm86, index_id):
    base, fingerprint = _read(base_path)
    cache = base_path.parent / "unused-schema-cache"
    AssetManager(base, cache)
    merged = copy.deepcopy(base)
    ids = {base["id"]}
    cohort = None
    for target, folder in (("universal", universal), (86, sm86)):
        manifest, _ = _read(folder / "runtime-pair-manifest.json")
        candidate, receipt = _read(folder / "native-assets.json")
        tag = manifest["index_id"]
        require(manifest["schema"] == 1 and manifest["target"] == target
                and manifest["status"] == "CHECKED_RUNTIME_PAIR_NEEDS_GPU_ACCEPTANCE"
                and manifest["base_index_id"] == base["id"]
                and manifest["base_index_sha256"] == fingerprint["sha256"]
                and manifest["common_component"] == base["common"]
                and manifest["common_unchanged"] is True
                and manifest["files"]["native-assets.json"] == receipt
                and tag not in ids and re.fullmatch(r"[a-z0-9_-]+", tag), "MERGE_MANIFEST")
        ids.add(tag)
        package, native, source = (manifest[key] for key in (
            "package_source_commit", "native_binary_source_commit", "cuda_library_source_commit"))
        current = (package, native, source, manifest["cuda_identity"])
        require(all(SOURCE.fullmatch(commit) for commit in current[:3]), "MERGE_SOURCE_MISMATCH")
        if cohort is not None:
            require(package == cohort[0] and manifest["cuda_identity"] == cohort[3]
                    and _same_inputs(native, cohort[1], ("Cargo.toml", "Cargo.lock", "crates", "cuda"))
                    and _same_inputs(source, cohort[2], ("cuda", "crates/mgbfs-cuda")),
                    "MERGE_SOURCE_MISMATCH")
        cohort = current
        artifact = manifest["artifact"]
        require(artifact["repository"] == REPOSITORY and artifact["workflow"] == WORKFLOW
                and artifact["package_source_commit"] == package
                and all(type(artifact[k]) is int and artifact[k] > 0 for k in ("run_id", "artifact_id")),
                "MERGE_ARTIFACT")
        variant = "universal" if target == "universal" else "sm86"
        cli = f"native-executable-{variant}-{native[:12]}"
        cuda = f"cuda-{variant}-{source[:12]}-{native[:12]}"
        require(manifest["new_components"] == [cli, cuda] and
                candidate["runtime_profiles"][cuda] == {
                    "executable": cli, "native_metadata": {"native_binary_source_commit": native},
                    "diagnostics": {}}, "MERGE_PROFILE")
        for name, commit, member in ((cli, native, "bin/mgbfs"), (cuda, source, "libmgbfs_cuda.so")):
            component = candidate["components"][name]
            build = component["build"]
            filename = name + ".tar.gz"
            require(component["url"] == f"https://github.com/{REPOSITORY}/releases/download/{tag}/{filename}"
                    and manifest["files"][filename] == {k: component[k] for k in ("size", "sha256")}
                    and build["source_commit"] == commit and build["package_source_commit"] == package
                    and build["actions_wheel"] == artifact and set(component["files"]) == {member}
                    and build["packaged_sha256"] == component["files"][member]["sha256"],
                    "MERGE_COMPONENT_BINDING")
        cuda_build = candidate["components"][cuda]["build"]
        require(all(cuda_build[k] == v for k, v in manifest["cuda_identity"].items())
                and cuda_build["architectures"] == (list(NATIVE_ARCHITECTURES) if target == "universal" else [86]),
                "MERGE_CUDA_IDENTITY")
        expected = copy.deepcopy(base)
        expected["id"] = tag
        _apply(expected, candidate, target, cli, cuda)
        require(expected == candidate, "MERGE_UNEXPECTED_INDEX_CHANGE")
        AssetManager(candidate, cache)
        _apply(merged, candidate, target, cli, cuda)
    require(index_id not in ids and re.fullmatch(r"[a-z0-9_-]+", index_id), "MERGE_INDEX_ID")
    merged["id"] = index_id
    AssetManager(merged, cache)
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-index", type=Path, default=ROOT / "multigpubfs/native_assets.json")
    parser.add_argument("--universal", type=Path, required=True)
    parser.add_argument("--sm86", type=Path, required=True)
    parser.add_argument("--index-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    index = merge(args.base_index, args.universal, args.sm86, args.index_id)
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(index, output, sort_keys=True, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
