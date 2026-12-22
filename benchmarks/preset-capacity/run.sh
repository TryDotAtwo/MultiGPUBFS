#!/bin/bash
set -euo pipefail
export PYTHONNOUSERSITE=1
unset PYTHONPATH
python3 -m venv --system-site-packages base
base/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.8.0+cpu"
base/bin/python -m pip install "multigpubfs[cayleypy,search] @ https://github.com/TryDotAtwo/MultiGPUBFS/releases/download/python-dev62-da6006f/multigpubfs-0.2.0.dev62-py3-none-any.whl#sha256=e0145e2f6727d1ca472edcd762ecfdd647942ab056d9f34ae58e4aa828cf6b23"
base/bin/python -m multigpubfs prefetch --sm 86 --timeout 1200
base/bin/python -u paired.py balanced before
base/bin/python -u paired.py maxmemory after
