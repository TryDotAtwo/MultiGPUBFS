#!/usr/bin/env bash
# Run from a clean directory on the allocated two-device host. One invocation per pair.
set -euo pipefail
driver="$(cd "$(dirname "$0")" && pwd)/paired.py"
rev=5a73c0bd144d1dab1116eb8a81c34ab816fd0624
export PYTHONNOUSERSITE=1
unset PYTHONPATH
test ! -e before && test ! -e after || exit 2
git init -q sources
git -C sources fetch --depth=1 https://github.com/TryDotAtwo/MultiGPUBFS.git "$rev"

install_arm() {
    local arm=$1 rev=$2
    git -C sources worktree add --detach "../src-$arm" "$rev"
    python3 -m venv --system-site-packages "env-$arm"
    "env-$arm/bin/python" -m pip install --no-deps "./src-$arm"

    "env-$arm/bin/python" - "$rev" <<'PY'
import json, sys
from importlib.resources import files
source = json.loads(files("multigpubfs").joinpath("_package_info.json").read_text())["source_commit"]
if source != sys.argv[1]:
    raise RuntimeError("installed source mismatch")
PY
}
old=$rev
rev=734af384ab7dcdb74fde3d14cd84025f80db315f
git -C sources fetch --depth=1 https://github.com/TryDotAtwo/MultiGPUBFS.git "$rev"
install_arm before "$old"
install_arm after "$rev"
env-after/bin/python -m multigpubfs prefetch --sm 86 --timeout 1200
for arm in before after; do
    env-$arm/bin/python -m pip install pyarrow
    env-$arm/bin/python -u "$driver" "$arm"
done
