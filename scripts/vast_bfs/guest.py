"""Executed on the worker in its own process group. Never persist the signed link."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen
import zipfile


def fetch(link, size, digest, end):
    # Bound both the compressed response and the single expected member.
    # There is no access token on this host. A redirect issued by GitHub
    # grants read access to just this immutable public benchmark input.
    bound = size + (1 << 20)
    for delay in (1, 2, 4):
        try:
            with urlopen(link, timeout=max(.1, min(45, end-time.time()))) as r:
                body = r.read(bound+1)
            if len(body)>bound:
                raise ValueError("oversized input artifact")
            with zipfile.ZipFile(io.BytesIO(body)) as archive:
                member = archive.getinfo("payload.tgz")
                if member.file_size != size:
                    raise ValueError("wrong compressed bundle length")
                raw = archive.read(member)
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError("wrong compressed bundle digest")
            return raw
        except (HTTPError, URLError, OSError, zipfile.BadZipFile) as error:
            print("GITHUB_DOWNLOAD", type(error).__name__, getattr(error,"code",None), flush=True)
            if time.time()+delay >= end:
                break
            time.sleep(delay)
    raise RuntimeError("input artifact download failed")


def unpack(raw):
    with tarfile.open(fileobj=io.BytesIO(raw),mode="r:gz") as tf:
        for item in tf:
            path = Path(item.name)
            if not item.isfile() or path.is_absolute() or ".." in path.parts:
                raise ValueError("invalid input member")
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(tf.extractfile(item).read())
            path.chmod(0o755 if item.name=="mgbfs" else 0o644)


def main():
    digest, size, mode, end, collect_at, fetch_end = sys.argv[1:]
    deadline = int(end)
    raw = fetch(sys.stdin.readline().strip(), int(size), digest, min(deadline, float(fetch_end)))
    unpack(raw)
    Path("unpacked").touch()
    # The worker stops computation at end. Allow its cleanup and atomic
    # evidence writes until the controller starts collecting.
    subprocess.run([sys.executable, "-u", "worker.py", mode, end],
                   stdin=subprocess.DEVNULL, timeout=max(0, int(collect_at)-time.time()), check=True)


if __name__ == "__main__":
    import traceback
    code = 1
    try:
        main()
        code = 0
    except Exception:
        traceback.print_exc()
    finally:
        if not Path("evidence/status.json").exists():
            Path("evidence").mkdir(exist_ok=True)
            Path("evidence/status.json").write_text(json.dumps(dict(phase="start",mode=sys.argv[3])))
        Path("exit.tmp").write_text(str(code))
        os.replace("exit.tmp","exit")
    sys.exit(code)
