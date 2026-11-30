#!/usr/bin/env bash
set -euo pipefail
download() {
    curl --fail --silent --show-error --location --proto '=https' --proto-redir '=https' \
        --retry 2 --connect-timeout 15 --max-time 240 "$@"
}
mkdir -p inputs
archive="$RUNNER_TEMP/rapaport-sm103.zip"
download -o "$archive" https://nightly.link/TryDotAtwo/MultiGPUBFS/actions/runs/46481797181/rapaport-sm103-wheel.zip
printf '%s  %s\n' 5e672133352efdcb677a8852dbb18042c6642270a0a50f1b2fe63e4c59ebfbda "$archive" | sha256sum -c -
python3 - "$archive" <<'PY'
import json
from pathlib import Path
import shutil
import sys
import zipfile

wheel = "multigpubfs-0.2.0.dev45-py3-none-linux_x86_64.whl"
checksum = "244197222e6eac49c94f211371affdab63963f31a779b16b8df0601ceacd3771"
output = Path("inputs")
with zipfile.ZipFile(sys.argv[1]) as artifact:
    receipt = json.loads(artifact.read("clean-install.json"))
    assert receipt["source_commit"] == "d7fae4741a5729a7162b171abed5c412fad0e5f0"
    assert receipt["architectures"] == [103] and receipt["capabilities"]["dihedral_frontier_v2"] is True
    with artifact.open(wheel) as source, (output / wheel).open("wb") as target:
        shutil.copyfileobj(source, target)
    (output / "clean-install.json").write_bytes(artifact.read("clean-install.json"))
    (output / "wheel.sha256").write_text(f"{checksum}  {wheel}\n")
PY
(cd inputs && sha256sum -c wheel.sha256)
download -o inputs/run_b300.py https://raw.githubusercontent.com/TryDotAtwo/MultiGPUBFS/395c60152b6362cbf4206f975813101803aab153/scripts/run_rapaport_m2_b300.py
download -o inputs/run_auto_v100.py https://raw.githubusercontent.com/TryDotAtwo/MultiGPUBFS/93a08c24587ce8898fc9da653a8fc4f286d6f9b5/scripts/run_rapaport_m2_v100.py
download -o inputs/rapaport-m2-layers.csv https://huggingface.co/datasets/TryDotAtwo/graph-bfs-atlas/resolve/37e33cd46a33fdb7060abbd203cc25bf00ba0933/rapaport-m2-layers.csv
( cd inputs && sha256sum -c - <<'END'
9a625cae58d026046353031f9456a1166facc6d762ff9b27c6c2d11086a50af1  run_b300.py
2b168116888270f7e546d5f2cec480d342cba9d5a2ec1a5531eb3dc4d237a368  run_auto_v100.py
381aceebdc3fcf72f8128a2d681f453a3d17b058cff66aeb4deec98b736c3524  rapaport-m2-layers.csv
END
)
