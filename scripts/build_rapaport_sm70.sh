#!/usr/bin/env bash
set -euo pipefail

source_repository=$(realpath "${1:?expected a frozen Git source repository}")
destination=$(realpath -m "${2:?expected an artifact directory outside the source}")
revision=${3:-HEAD}
portable=/tmp/mgbfs-portable
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]]
[[ "$destination" != "$source_repository" && "$destination" != "$source_repository/"* ]]
[[ ! -e "$portable" ]] || { echo "Use an isolated Linux runner with no /tmp/mgbfs-portable" >&2; exit 1; }
[[ ! -e "$destination" ]] || { echo "Artifact directory already exists: $destination" >&2; exit 1; }
mkdir -p "$destination"
commit=$(git -C "$source_repository" rev-parse --verify "$revision^{commit}")
scratch=$(mktemp -d "${TMPDIR:-/tmp}/mgbfs-sm70.XXXXXX")
git clone --quiet --no-hardlinks --no-checkout -- "$source_repository" "$scratch/source"
git -C "$scratch/source" checkout --quiet --detach "$commit"
cd "$scratch/source"

env -u MGBFS_DIAGNOSTIC_VARIANT MGBFS_TARGET_ARCH=70 \
    python3 -u scripts/build_portable_native.py 2>&1 | tee "$destination/build.log"
cp "$portable/native-manifest.json" "$destination/native-manifest.json"
python3 scripts/package_github_wheel.py --output "$destination" \
    --binary "$portable/target/release/mgbfs" \
    --library "$portable/native-build/libmgbfs_cuda.so" \
    --native-manifest "$portable/native-manifest.json" 2>&1 | tee "$destination/package.log"

python3 -m venv "$scratch/install"
wheel=("$destination"/multigpubfs-*.whl)
[[ ${#wheel[@]} == 1 && -f "${wheel[0]}" ]]
"$scratch/install/bin/pip" install --no-deps "${wheel[0]}"
cd "$scratch"
env -u PYTHONPATH -u LD_LIBRARY_PATH -u LD_PRELOAD -u MGBFS_EXECUTABLE \
    -u MGBFS_CUDA_LIB_DIR -u MGBFS_CUDART_LIB_DIR "$scratch/install/bin/python" - \
    "$commit" "$destination" "$portable/cuda/bin/cuobjdump" <<'PY'
import json
from pathlib import Path
import re
import subprocess
import sys

import multigpubfs
from multigpubfs.native_distribution import native_runtime

source_commit, destination, cuobjdump = sys.argv[1:]
native, env = native_runtime()
root = Path(multigpubfs.__file__).resolve().parent / "_native"
assert Path(native).resolve() == root / "bin/mgbfs", native
manifest = json.loads((root / "manifest.json").read_text())
assert manifest["architectures"] == [70] and manifest["ptx_architectures"] == [], manifest
assert manifest["source_commit"] == manifest["package_source_commit"] == source_commit, manifest
assert manifest["bundled_runtime"], manifest
linked = subprocess.check_output(["ldd", native], env=env, text=True)
for library in ("libmgbfs_cuda.so", "libcudart.so.12", "libnccl.so.2"):
    assert any(line.split()[:3] == [library, "=>", str(root / "lib" / library)]
               for line in linked.splitlines()), linked
nccl_images = subprocess.check_output([cuobjdump, "--list-elf", root / "lib/libnccl.so.2"], text=True)
nccl_sm70 = [line for line in nccl_images.splitlines() if re.search(r"(?:^|[._ ])sm_70(?:[._ ]|$)", line)]
assert nccl_sm70, "The bundled NCCL lacks Volta SM70 native code"
capabilities = json.loads(subprocess.check_output([native, "key-info"], env=env, text=True))
required = ("dihedral_frontier_v2", "bitmap_dense_wide_index_v1", "segmented_memory_presets_v1")
assert all(capabilities.get(key) is True for key in required), capabilities
receipt = {"source_commit": source_commit, "architectures": [70], "capabilities": capabilities,
           "bundled_nccl_sm70_images": nccl_sm70,
           "scope": "clean Linux wheel installation and native ABI; no GPU acceptance"}
Path(destination, "clean-install.json").write_text(json.dumps(receipt, indent=2) + "\n")
print("VERIFIED_CLEAN_SM70_WHEEL_ABI")
PY
