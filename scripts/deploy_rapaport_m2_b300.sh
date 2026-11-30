#!/usr/bin/env bash
set -euo pipefail
umask 077

source_commit=${1:?expected pinned source commit}
archive_sha=${2:?expected GitHub artifact checksum}
deadline=${3:?expected outer lease deadline in Unix seconds}
expected_commit=d7fae4741a5729a7162b171abed5c412fad0e5f0
runner_url=https://raw.githubusercontent.com/TryDotAtwo/MultiGPUBFS/93a08c24587ce8898fc9da653a8fc4f286d6f9b5/scripts/run_rapaport_m2_v100.py
runner_sha=2b168116888270f7e546d5f2cec480d342cba9d5a2ec1a5531eb3dc4d237a368
[[ $source_commit == "$expected_commit" && $archive_sha =~ ^[a-f0-9]{64}$ && $deadline =~ ^[0-9]{10}$ ]]
[[ -s run_b300.py && ! -e result && ! -e runner.exit && ! -e phases.log ]]
(( deadline - $(date +%s) > 120 ))

step() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1" | tee -a phases.log; }
finalize() {
    local rc=$?
    trap - EXIT
    printf '%s\n' "$rc" > runner.exit.tmp
    local files=(phases.log run_b300.py deploy_b300.sh)
    local path
    for path in driver.log gpu-topology.txt gpu-nvlink-p2p.txt gpu-inventory.csv clean-install.json wheel.sha256 terminal-overlay.json progress.jsonl result; do
        if [[ -e $path ]]; then files+=("$path"); fi
    done
    if tar -C "$PWD" --transform='s/^runner.exit.tmp$/runner.exit/' -cf - runner.exit.tmp "${files[@]}" |
            gzip -1 > final.tgz.tmp; then
        mv -f final.tgz.tmp final.tgz
        sha256sum final.tgz > final.sha256.tmp
        mv -f final.sha256.tmp final.sha256
    else
        printf '%s\n' 'Cannot create final.tgz' >&2
        rc=1
        printf '%s\n' "$rc" > runner.exit.tmp
    fi
    mv -f runner.exit.tmp runner.exit
    exit "$rc"
}
trap finalize EXIT
trap 'exit 124' TERM INT

download() {
    curl --fail --silent --show-error --location --proto '=https' --proto-redir '=https' \
        --connect-timeout 10 --max-time 120 "$@"
}
sha_check() { printf '%s  %s\n' "$1" "$2" | sha256sum -c -; }

step b300-nvlink-preflight
python3 -B run_b300.py --topology-only

step github-sm103-wheel
if [[ -f artifact.zip ]] && sha_check "$archive_sha" artifact.zip 2>/dev/null; then
    rm -f github-download-url
else
    # Keep the authenticated GitHub redirect out of argv and logs. The operator
    # creates the protected URL file and the guest removes it after reading it.
    test -s github-download-url
    signed_url=$(cat github-download-url)
    rm -f github-download-url
    [[ $signed_url == https://* && $signed_url != *\"* && $signed_url != *\\* && $signed_url != *$'\n'* ]]
    printf 'url = "%s"\n' "$signed_url" |
        download --config - --max-time 330 --continue-at - --output artifact.zip
    unset signed_url
    sha_check "$archive_sha" artifact.zip
fi
download --output run_auto_v100.py "$runner_url"
sha_check "$runner_sha" run_auto_v100.py

wheel=$(python3 - "$source_commit" <<'PY'
import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile

with zipfile.ZipFile("artifact.zip") as artifact:
    names = [item for item in artifact.namelist() if re.fullmatch(r"multigpubfs-[^/]+\.whl", item)]
    if len(names) != 1:
        raise RuntimeError(f"Expected one wheel in the artifact: {names}")
    name, = names
    receipt = json.loads(artifact.read("clean-install.json"))
    if (receipt["source_commit"] != sys.argv[1] or receipt["architectures"] != [103] or
            receipt["capabilities"].get("dihedral_frontier_v2") is not True):
        raise RuntimeError("The artifact does not certify the pinned SM103 dihedral ABI")
    entries = {parts[1]: parts[0] for line in artifact.read("SHA256SUMS").decode().splitlines()
               if (parts := line.split(maxsplit=1))}
    digest = hashlib.sha256()
    with artifact.open(name) as source, Path(name).open("xb") as destination:
        while chunk := source.read(1 << 20):
            digest.update(chunk)
            destination.write(chunk)
    if entries.get(name) != digest.hexdigest():
        raise RuntimeError("Wheel does not match the CI manifest")
    Path("clean-install.json").write_text(json.dumps(receipt, indent=2) + "\n")
    Path("wheel.sha256").write_text(f"{digest.hexdigest()}  {name}\n")
    print(name)
PY
)

step install-pinned-wheel
python3 -c 'import sys; assert sys.version_info[:2] == (3, 10), sys.version'
python3 -m venv .venv
torch_wheel='https://download-r2.pytorch.org/whl/cpu/torch-2.6.0%2Bcpu-cp310-cp310-linux_x86_64.whl#sha256=35a9e78b7e4096968b54c1a198687b981569c50ae93e661aa430f9fd208da102'
run_before_output_margin=$((deadline - $(date +%s) - 100))
(( run_before_output_margin > 60 ))
timeout --kill-after=8 "$run_before_output_margin" .venv/bin/python -m pip --isolated --disable-pip-version-check \
    install --index-url https://pypi.org/simple --only-binary=:all: "$torch_wheel" "./$wheel" 'cayleypy==0.2.0'
package_dir=$(.venv/bin/python -c 'import importlib.util; print(importlib.util.find_spec("multigpubfs").submodule_search_locations[0])')
.venv/bin/python -B run_b300.py --overlay-package "$package_dir" > terminal-overlay.json

export MGBFS_ARTIFACT_ROOT="$PWD/autotune"
unset PYTHONPATH LD_PRELOAD MGBFS_EXECUTABLE MGBFS_CUDA_LIB_DIR MGBFS_CUDART_LIB_DIR
step cayleypy-auto-balanced
run_with_archive_margin=$((deadline - $(date +%s) - 30))
(( run_with_archive_margin > 90 ))
timeout --kill-after=8 "$run_with_archive_margin" .venv/bin/python -Bu run_b300.py --deadline "$deadline" --output result
step verified-complete
