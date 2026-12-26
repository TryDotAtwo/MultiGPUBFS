"""Transfer a small, bound workload and retrieve only the public benchmark output."""
import hashlib
import io
import json
from pathlib import Path
import re
import shlex
import subprocess
import tarfile
import time

from provider import seconds

MAX_RESULT = 32 << 20
PYTHON = "python3"
STAGE = r"""
import hashlib,io,os,pathlib,sys,tarfile
root=pathlib.Path(sys.argv[1])
instance,kill_at,expected=sys.argv[2:]
if instance!='fixture':
    owner,deadline,pid=pathlib.Path('/tmp/mgbfs-timer').read_text().split()
    if (owner,deadline)!=(instance,kill_at):raise RuntimeError('timer not armed')
    os.kill(int(pid),0)
root.mkdir(mode=0o700)
raw=sys.stdin.buffer.read()
if hashlib.sha256(raw).hexdigest()!=expected:raise RuntimeError('payload changed')
with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
    for m in tf:
        if not m.isfile() or m.name.startswith('/') or '..' in m.name.split('/'):raise ValueError(m.name)
        path=root/m.name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(tf.extractfile(m).read())
        path.chmod(0o755 if m.name=='mgbfs' else 0o644)
"""
COLLECT = r"""
import io,json,pathlib,sys,tarfile
root=pathlib.Path(sys.argv[1])
out=root/'evidence'
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as tf:
    for path in sorted(out.rglob('*.json')):
        name=str(path.relative_to(out))
        if not path.is_file() or path.is_symlink():continue
        if len(path.relative_to(out).parts)>2 and path.name not in ('states.json','report.json'):continue
        if path.name in ('states.json','report.json'):
            if path.parent.name!='result':continue
            report=json.loads((path.parent/'report.json').read_text())
            if len(report.get('layer_sizes',[]))<=1:continue
            trial=out/name.split('/')[0]/(name.split('/')[1]+'.json')
            if not trial.is_file():continue
            summary=json.loads(trial.read_text())
            if report.get('graph_digest')!=summary['graph'] or report.get('layer_sizes')!=summary['layer_sizes']:continue
            selected=({'current':json.loads(path.read_text())['current']} if path.name=='states.json' else
                      {k:report[k] for k in ('graph_digest','layer_sizes','status')})
            data=json.dumps(selected,separators=(',',':')).encode()
            entry=tarfile.TarInfo(name)
            entry.size=len(data)
            tf.addfile(entry,io.BytesIO(data))
        else:
            tf.add(path,arcname=name,recursive=False)
"""
ALLOWED = re.compile(
    r"(?:status|source|hardware|comparison)\.json|"
    r"(?:before|after)/ut-\d+-\d+-(?:balanced|maxmemory)(?:\.json|/run-[\w.-]+/result/(?:report|states)\.json)")
PRIVATE = re.compile(rb"(?i)(?:hf_[A-Za-z0-9]{20}|gh[pousr]_[a-z0-9]{18}|github_pat_|Bearer\s|PRIVATE KEY|"
                     rb"/root/|@vast|private_key|CONTAINER_API_KEY|VAST_API_KEY|[a-z0-9+-]+://|ssh-ed25519|GPU-[a-f0-9]{8}-)")


def write_evidence(raw, output, mode):
    """Never extract remote paths. Strip untrusted tar metadata and retain JSON only."""
    size, records = 0, {}
    if len(raw) > MAX_RESULT:
        raise ValueError("result too large")
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        for entry in archive:
            size += entry.size
            if (size > MAX_RESULT or not entry.isfile() or not ALLOWED.fullmatch(entry.name)
                    or entry.name in records or entry.size < 0):
                raise ValueError("invalid remote output")
            data = archive.extractfile(entry).read()
            if PRIVATE.search(data):
                raise ValueError("unexpected private fields in benchmark evidence")
            json.loads(data)
            records[entry.name] = data
    status = json.loads(records["status.json"])
    if status.get("mode") != mode or status.get("phase") not in ("start", "finished"):
        raise ValueError("wrong workload result")
    if mode == "gpu" and status["phase"] == "finished":
        manifest = json.loads(records["comparison.json"])
        for preset in ("maxmemory", "balanced"):
            for stage in ("before", "after"):
                key = f"{stage}-{preset}"
                if key not in manifest or f"{stage}/ut-4-53-{preset}.json" not in records:
                    raise ValueError("incomplete paired traversal evidence")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "x:gz") as tar:
        for name, data in records.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            tar.addfile(entry, io.BytesIO(data))
    if "comparison.json" in records:
        output.with_suffix(".json").write_bytes(records["comparison.json"])
    return status


class Remote:
    def __init__(self, user, address, key):
        host, port = address
        self.ssh = [
            "ssh", "-F", "/dev/null", "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
            "-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={key}.hosts",
            "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3",
            "-i", str(key), "-p", str(port), f"{user}@{host}",
        ]

    def call(self, command, end, *, data=b"", max_bytes=8192):
        # stdout and stderr can be controlled by a host. No raw workflow commands.
        import resource
        import tempfile

        def bound():
            resource.setrlimit(resource.RLIMIT_FSIZE, (max_bytes + 1, max_bytes + 1))

        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            response = subprocess.run(self.ssh + [shlex.join(command)], input=data,
                                      stdout=out, stderr=err, timeout=seconds(end), preexec_fn=bound)
            out.seek(0)
            result = out.read(max_bytes + 1)
            if response.returncode or len(result) > max_bytes:
                err.seek(0)
                tail = err.read(8192).splitlines()[-10:]
                if any(b"open terminal failed: not a terminal" in line for line in tail):
                    raise ValueError("non-interactive SSH command intercepted by the login shell")
                for line in tail:
                    if not PRIVATE.search(line):
                        safe = re.sub(rb"(?:[0-9]{1,3}\.){3}[0-9]{1,3}", b"[address]", line[:200])
                        print("Remote diagnostic:", ascii(safe), flush=True)
                raise RuntimeError(f"remote exit {response.returncode}")
            return result

    def ready(self, end):
        return self.call([PYTHON, "-c", "print('ready')"], end) == b"ready\n"

    def execute(self, stage, output, label, instance, kill_at, end, mode):
        root = f"/tmp/{label}"
        binding = json.loads((stage / "binding.json").read_text())
        src = (stage / "payload.tgz").read_bytes()
        if hashlib.sha256(src).hexdigest() != binding["payload_sha256"]:
            raise ValueError("payload binding mismatch")
        self.call([PYTHON, "-c", STAGE, root, str(instance), str(kill_at), binding["payload_sha256"]],
                  min(end, time.time() + 180), data=src)
        try:
            self.call([PYTHON, "-u", root + "/worker.py", mode, str(int(end) - 10)], end, max_bytes=1 << 20)
        finally:
            raw = self.call([PYTHON, "-c", COLLECT, root], kill_at, max_bytes=MAX_RESULT)
            status = write_evidence(raw, output, mode)
            print("RETRIEVED", mode, status["phase"], output.stat().st_size, flush=True)
        if status["phase"] != "finished":
            raise RuntimeError("incomplete workload")
