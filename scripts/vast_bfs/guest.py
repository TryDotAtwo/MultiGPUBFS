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
from urllib.request import Request, urlopen
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
import zipfile
import threading


class Progress:
    """Publish counters only when the existing controller poll requests them."""
    def __init__(self):
        self.lock = threading.Lock()
        self.received = 0
        self.stage = "CONNECT"

    def note(self, stage=None, n=0):
        with self.lock:
            self.received += n
            if stage is None and not os.path.exists("sample"):
                return
            if stage is not None:
                self.stage = stage
            Path("sample").unlink(missing_ok=True)
            Path("progress.tmp").write_text(f"{self.stage} {self.received}")
            os.replace("progress.tmp", "progress")


progress = Progress()


def download(link, bound, end):
    # Only the signed redirect is passed to the worker. Probe range
    # support in-band so a server returning 200 still needs one GET.
    def request(start, stop):
        remaining = end-time.time()
        if remaining <= 0:
            raise TimeoutError("input deadline")
        req = Request(link, headers={"Range": f"bytes={start}-{stop-1}"})
        return urlopen(req, timeout=min(45, remaining))

    progress.note("CONNECT")
    with request(0, 1) as response:
        if response.status == 200:
            progress.note("STREAM")
            data = bytearray()
            while len(data) <= bound:
                if time.time() >= end:
                    raise TimeoutError("input deadline")
                chunk = response.read1(min(io.DEFAULT_BUFFER_SIZE, bound+1-len(data)))
                if not chunk:
                    break
                data.extend(chunk)
                progress.note(n=len(chunk))
            return data
        interval, sep, length = response.headers.get("Content-Range", "").partition("/")
        if response.status != 206 or interval != "bytes 0-0" or not sep:
            raise ValueError("invalid artifact range")
        size = int(length)
        if not 0 < size <= bound or len(response.read(2)) != 1:
            raise ValueError("invalid artifact size")

    # Disjoint writes into one bounded buffer. A connection failure
    # reopens only the unfinished suffix. Verify the whole digest below.
    progress.note("RANGES")
    data = bytearray(size)
    def part(bounds):
        start, stop = bounds
        delay = 1
        while start < stop:
            try:
                with request(start, stop) as r:
                    expected = f"bytes {start}-{stop-1}/{size}"
                    if r.status != 206 or r.headers.get("Content-Range") != expected:
                        raise ValueError("mismatched artifact range")
                    while start < stop:
                        if time.time() >= end:
                            raise TimeoutError("input deadline")
                        chunk = r.read1(min(io.DEFAULT_BUFFER_SIZE, stop-start))
                        n = len(chunk)
                        if not n:
                            raise OSError("short artifact range")
                        data[start:start+n] = chunk
                        start += n
                        progress.note(n=n)
                        delay = 1
            except (URLError, OSError, IncompleteRead) as error:
                if isinstance(error, HTTPError) and error.code < 500 and error.code != 429:
                    raise
                if time.time()+delay >= end:
                    raise
                time.sleep(delay)
                delay *= 2

    lanes = min(size, len(os.sched_getaffinity(0)) or 1)
    with ThreadPoolExecutor() as pool:
        list(pool.map(part, ((i*size//lanes, (i+1)*size//lanes) for i in range(lanes))))
    return data


def fetch(link, size, digest, end):
    # Bound both the compressed response and the single expected member.
    # There is no access token on this host. A redirect issued by GitHub
    # grants read access to just this immutable public benchmark input.
    bound = size + (1 << 20)
    for delay in (1, 2, 4):
        try:
            body = download(link, bound, end)
            if len(body)>bound:
                raise ValueError("oversized input artifact")
            progress.note("VERIFY")
            with zipfile.ZipFile(io.BytesIO(body)) as archive:
                member = archive.getinfo("payload.tgz")
                if member.file_size != size:
                    raise ValueError("wrong compressed bundle length")
                raw = archive.read(member)
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError("wrong compressed bundle digest")
            return raw
        except (HTTPError, URLError, OSError, IncompleteRead, zipfile.BadZipFile) as error:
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
    fetching = time.monotonic()
    raw = fetch(sys.stdin.readline().strip(), int(size), digest, min(deadline, float(fetch_end)))
    progress.note("UNPACK")
    unpack(raw)
    os.environ["MGBFS_INPUT_SECONDS"] = str(time.monotonic() - fetching)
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
