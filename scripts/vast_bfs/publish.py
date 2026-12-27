"""Publish only the validated benchmark bundle, after both cleanup jobs finish."""
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tarfile
from urllib.request import urlopen

DATASET = "TryDotAtwo/MultiGPUBFS-results"


def publish(path, run_id, api, fetch=urlopen):
    run = str(int(run_id))
    with tarfile.open(path, "r:gz") as archive:
        if json.load(archive.extractfile("status.json")) != {"mode": "gpu", "phase": "finished"}:
            raise ValueError("only a finished GPU comparison is publishable")
        for required in ("comparison.json", "source.json", "hardware.json"):
            if not archive.getmember(required).isfile():
                raise ValueError("missing receipt")
        portable = json.load(archive.extractfile("source.json")).get("workload") == "portability"
    key = (f"runs/portability-{run}/observation.tar.gz" if portable
           else f"runs/capacity-controller-{run}/paired.tar.gz")
    commit = api.upload_file(path_or_fileobj=str(path), path_in_repo=key, repo_id=DATASET,
                             repo_type="dataset", commit_message=f"GPU observations from BFS Actions {run}")
    if not re.fullmatch(r"[0-9a-f]{40}", commit.oid):
        raise RuntimeError("missing immutable dataset revision")
    url = f"https://huggingface.co/datasets/{DATASET}/resolve/{commit.oid}/{key}"
    print("PUBLISHED", url, flush=True)
    expected = hashlib.sha256(path.read_bytes()).digest()
    with fetch(url, timeout=90) as response:
        observed = response.read(path.stat().st_size + 1)
    if hashlib.sha256(observed).digest() != expected:
        raise RuntimeError("published bytes differ")
    print("PUBLIC_READBACK_OK", len(observed), expected.hex())


if __name__ == "__main__":
    from huggingface_hub import HfApi

    publish(Path(sys.argv[1]), os.environ["GITHUB_RUN_ID"], HfApi(token=os.environ.pop("HF_TOKEN")))
