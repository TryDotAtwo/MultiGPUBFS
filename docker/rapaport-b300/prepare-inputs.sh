#!/usr/bin/env bash
set -euo pipefail
download() {
    curl --fail --silent --show-error --location --proto '=https' --proto-redir '=https' \
        --retry 2 --connect-timeout 15 --max-time 240 "$@"
}
github_api() {
    local endpoint=$1
    printf 'header = "Authorization: Bearer %s"\n' "$GH_TOKEN" |
        curl --config - --fail --silent --show-error --proto '=https' --connect-timeout 15 --max-time 30 \
          --header 'Accept: application/vnd.github+json' \
          "https://api.github.com/repos/TryDotAtwo/MultiGPUBFS/actions/$endpoint"
}
export BUILD_SOURCE=69f3efd7fe53aaa478d3aa43f1c2b5562274319d
wrapper=a02a4454323325fd8a75203ae311e087ad05b381
run_id=46490952067
artifact_name=rapaport-sm103-active-wheel
archive="$RUNNER_TEMP/rapaport-sm103-active.zip"
complete=0
for attempt in $(seq 1 150); do
    if job=$(github_api "runs/$run_id"); then
        jq -e --arg wrapper "$wrapper" '.head_sha == $wrapper and .run_attempt == 1' <<<"$job" >/dev/null
        if [[ $(jq -r .status <<<"$job") == completed ]]; then
            jq -e '.conclusion == "success"' <<<"$job" >/dev/null
            complete=1
            break
        fi
    fi
    sleep 15
done
(( complete == 1 )) || { echo 'Timed out waiting for the native SM103 active-tile artifact' >&2; exit 1; }
artifacts=$(github_api "runs/$run_id/artifacts")
checksum=$(jq -er --arg name "$artifact_name" --arg wrapper "$wrapper" '
 [.artifacts[] | select(.name == $name and (.expired | not) and .workflow_run.head_sha == $wrapper)] |
 if length == 1 then .[0].digest else error("Expected one exact wheel archive") end
' <<<"$artifacts")
[[ $checksum =~ ^sha256:[a-f0-9]{64}$ ]]
mkdir -p inputs
download -o "$archive" "https://nightly.link/TryDotAtwo/MultiGPUBFS/actions/runs/$run_id/$artifact_name.zip"
printf '%s  %s\n' "${checksum#sha256:}" "$archive" | sha256sum -c -
python3 - "$archive" <<'PY'
import json
import os
from pathlib import Path
import re
import shutil
import sys
import zipfile

wheel = "multigpubfs-0.2.0.dev45-py3-none-linux_x86_64.whl"
output = Path("inputs")
with zipfile.ZipFile(sys.argv[1]) as artifact:
    receipt = json.loads(artifact.read("clean-install.json"))
    assert receipt["source_commit"] == os.environ["BUILD_SOURCE"]
    assert receipt["architectures"] == [103] and receipt["capabilities"]["dihedral_frontier_v2"] is True
    entries = {name: digest for digest, name in
               (row.split() for row in artifact.read("SHA256SUMS").decode().splitlines() if row.strip())}
    assert re.fullmatch(r"[a-f0-9]{64}", entries[wheel])
    with artifact.open(wheel) as source, (output / wheel).open("wb") as target:
        shutil.copyfileobj(source, target)
    (output / "clean-install.json").write_bytes(artifact.read("clean-install.json"))
    (output / "wheel.sha256").write_text(f"{entries[wheel]}  {wheel}\n")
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
