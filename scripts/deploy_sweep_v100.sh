#!/usr/bin/env bash
set -euo pipefail
umask 077

source_commit=${1:?expected pinned build commit}
archive_sha=${2:?expected GitHub artifact digest}
runner_url=${3:?expected pinned runner URL}
runner_sha=${4:?expected runner digest}
roster_sha=${5:?expected roster digest}
deadline=${6:?expected lease deadline epoch}
[[ $source_commit =~ ^[a-f0-9]{40}$ && $archive_sha =~ ^[a-f0-9]{64}$ && $runner_sha =~ ^[a-f0-9]{64}$ ]]
[[ $roster_sha =~ ^[a-f0-9]{64}$ && $deadline =~ ^[0-9]{10}$ ]]
[[ $runner_url =~ ^https://raw\.githubusercontent\.com/TryDotAtwo/MultiGPUBFS/[a-f0-9]{40}/scripts/run_(rapaport_m2_sweep|sweep_v100)\.py$ ]]
test -s github-download-url
test -s roster.json

trap 'rc=$?; printf "%s\n" "$rc" > runner.exit.tmp; mv -f runner.exit.tmp runner.exit' EXIT
step() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1" | tee -a phases.log; }
download() {
    curl --fail --silent --show-error --location --proto '=https' --proto-redir '=https' \
        --connect-timeout 12 --max-time 180 "$@"
}
sha_check() { printf '%s  %s\n' "$1" "$2" | sha256sum -c -; }

step github-wheel
sha_check "$roster_sha" roster.json
signed_url=$(cat github-download-url)
rm -f github-download-url
[[ $signed_url == https://* && $signed_url != *\"* && $signed_url != *\\* && $signed_url != *$'\n'* ]]
printf 'url = "%s"\n' "$signed_url" | download --config - --output artifact.zip
unset signed_url
sha_check "$archive_sha" artifact.zip
download --output run_sweep_v100.py "$runner_url"
sha_check "$runner_sha" run_sweep_v100.py
download --output run_auto_v100.py 'https://raw.githubusercontent.com/TryDotAtwo/MultiGPUBFS/93a08c24587ce8898fc9da653a8fc4f286d6f9b5/scripts/run_rapaport_m2_v100.py'
sha_check '2b168116888270f7e546d5f2cec480d342cba9d5a2ec1a5531eb3dc4d237a368' run_auto_v100.py
nvidia-smi topo -m > gpu-topology.txt

wheel=$(python3 - "$source_commit" <<'PY'
import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile

with zipfile.ZipFile("artifact.zip") as artifact:
    names = [item for item in artifact.namelist() if re.fullmatch(r"multigpubfs-[^/]+\.whl", item)]
    assert len(names) == 1, names
    name, = names
    receipt = json.loads(artifact.read("clean-install.json"))
    assert receipt["source_commit"] == sys.argv[1] and receipt["architectures"] == [70], receipt
    assert receipt["capabilities"]["dihedral_frontier_v2"] is True, receipt
    entries = dict(tuple(entry.split(maxsplit=1)[::-1]) for entry in
                   artifact.read("SHA256SUMS").decode().splitlines() if entry.strip())
    digest = hashlib.sha256()
    with artifact.open(name) as source, Path(name).open("xb") as destination:
        while chunk := source.read(1 << 20):
            digest.update(chunk)
            destination.write(chunk)
    assert entries[name] == digest.hexdigest(), name
    Path("clean-install.json").write_text(json.dumps(receipt, indent=2) + "\n")
    Path("wheel.sha256").write_text(f"{digest.hexdigest()}  {name}\n")
    print(name)
PY
)
step install
python3 -m venv .venv
.venv/bin/python -m pip --isolated --disable-pip-version-check install --index-url https://pypi.org/simple 'pip==25.3'
torch_wheel='https://download-r2.pytorch.org/whl/cpu/torch-2.6.0%2Bcpu-cp310-cp310-linux_x86_64.whl#sha256=35a9e78b7e4096968b54c1a198687b981569c50ae93e661aa430f9fd208da102'
.venv/bin/python -m pip --isolated --disable-pip-version-check install --index-url https://pypi.org/simple \
    --only-binary=:all: "$torch_wheel" "./$wheel" 'cayleypy==0.2.0'
export MGBFS_ARTIFACT_ROOT="$PWD/autotune"
unset PYTHONPATH LD_PRELOAD MGBFS_EXECUTABLE MGBFS_CUDA_LIB_DIR MGBFS_CUDART_LIB_DIR

step cayleypy-balanced-sweep
remaining=$((deadline - $(date +%s) - 120))
if (( remaining <= 0 )); then
    echo 'Insufficient lease time after installation' >&2
    exit 1
fi
# The per-case native deadline is softer and reserves time to return exact completed layers.
timeout --signal=TERM --kill-after=15s "${remaining}s" .venv/bin/python -Bu run_sweep_v100.py \
    --roster roster.json --output result --lease-deadline "$deadline"
