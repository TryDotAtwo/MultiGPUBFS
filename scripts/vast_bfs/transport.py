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
START = r"""
import json,os,pathlib,subprocess,sys
root=pathlib.Path(sys.argv[1])
instance,kill_at,digest,size,mode,end,collect_at,fetch_end=sys.argv[2:]
if instance!="fixture":
    owner,deadline,pid=pathlib.Path("/tmp/mgbfs-timer").read_text().split()
    if (owner,deadline)!=(instance,kill_at):raise RuntimeError("timer not armed")
    os.kill(int(pid),0)
request=json.load(sys.stdin)
marker=root/"request"
identity=json.dumps(sys.argv[2:])
try:
    root.mkdir(mode=0o700)
except FileExistsError:
    if not root.is_symlink() and marker.read_text()==identity:
        print("RESUMED")
        sys.exit(0)
    raise RuntimeError("job root belongs to another request")
with (root/"guest.log").open("wb") as log:
    p=subprocess.Popen([sys.executable,"-u","-c",request["guest"],digest,size,mode,end,collect_at,fetch_end],cwd=root,
                       stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    p.stdin.write((request["url"]+"\n").encode("ascii"))
    p.stdin.close()
marker.write_text(identity)
print("STARTED")
"""
CHECK = r"""
import pathlib,sys
root=pathlib.Path(sys.argv[1])
if (root/"exit").exists():
    if int((root/"exit").read_text())!=0:
        with (root/"guest.log").open("rb") as stream:
            stream.seek(max(0,(root/"guest.log").stat().st_size-4096))
            sys.stderr.buffer.write(stream.read())
        sys.exit(1)
    print("FINISHED")
elif (root/"unpacked").is_file():
    print("RUNNING")
else:
    (root/"sample").touch()
    progress=root/"progress"
    print("FETCHING",progress.read_text() if progress.is_file() else "CONNECT 0")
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
    r"(?:before|after)/(?:ut-\d+-\d+|permutation|path)-(?:balanced|maxmemory)(?:\.json|/run-[\w.-]+/result/(?:report|states)\.json)")
PRIVATE = re.compile(rb"(?i)(?:hf_[A-Za-z0-9]{20}|gh[pousr]_[a-z0-9]{18}|github_pat_|Bearer\s|PRIVATE KEY|"
                     rb"/root/|@vast|private_key|CONTAINER_API_KEY|VAST_API_KEY|[a-z0-9+-]+://|ssh-ed25519|GPU-[a-f0-9]{8}-)")


def write_evidence(raw, output, mode, binding):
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
    if mode == "gpu" and status["phase"] == "finished" and binding.get("workload") == "portability":
        if set(records) != {"status.json", "source.json", "hardware.json", "comparison.json"}:
            raise ValueError("unexpected portability payload")
        source = json.loads(records["source.json"])
        if any(source.get(k) != binding.get(k) for k in ("source", "cases", "case_plan", "next_revision", "stand", "wheel_sha256", "seconds")):
            raise ValueError("wrong installation or workload")
        manifest = json.loads(records["comparison.json"])
        plan = binding.get("case_plan") or {
            k: dict(case=k, gpus=binding["stand"]["gpus"]) for k in binding["cases"]}
        if set(manifest) != set(binding["cases"]) or set(plan) != set(manifest) or any(
                row.get("case") != plan[name]["case"] or row.get("gpus") != plan[name]["gpus"]
                or row.get("observation_id", row.get("case")) != name
                or ("next_revision" in binding and row.get("status") in ("COMPLETE", "INCOMPLETE") and
                    any(row.get(k) != (binding["next_revision"] if plan[name]["revision"] == "next"
                                       else binding)[k] for k in ("source", "wheel_sha256")))
                or row.get("status") not in ("COMPLETE", "INCOMPLETE", "ERROR", "INTERRUPTED")
                for name, row in manifest.items()):
            # Only bounded public JSON after identity and privacy checks.
            # Never publish a rejected receipt as a verified paired run.
            output.parent.mkdir(parents=True, exist_ok=True)
            output.with_suffix(".unverified.json").write_bytes(records["comparison.json"])
            raise ValueError("incomplete portability observations")
    elif mode == "gpu" and status["phase"] == "finished":
        manifest = json.loads(records["comparison.json"])
        from worker import BOTH, PRESETS, result_key
        workload = binding["workload"]
        for preset in (("maxmemory",) if workload == "paths" else PRESETS):
            filename = result_key(binding, preset) + ".json"
            for stage in BOTH:
                if f"{stage}-{preset}" not in manifest or f"{stage}/{filename}" not in records:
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


class LostSSH(RuntimeError):
    pass


def signed_input(gh, artifact_id, end):
    from urllib.error import HTTPError
    from urllib.parse import urlsplit
    from urllib.request import Request
    from provider import GITHUB

    request = Request(f"{GITHUB}artifacts/{int(artifact_id)}/zip",
                      headers={"Authorization": "Bearer " + gh.token, "User-Agent": "MultiGPUBFS"})
    # The API opener disables automatic redirects. Only the artifact link
    # goes to the worker, through standard input. Do not forward headers.
    try:
        with gh.opener.open(request, timeout=min(30,seconds(end))):
            pass
    except HTTPError as error:
        location = error.headers.get("Location","")
        target = urlsplit(location)
        if (error.code == 302 and target.scheme == "https" and target.hostname
                and not target.username and not target.password and gh.token not in location):
            return location
        raise RuntimeError(f"input artifact redirect HTTP {error.code}") from None
    raise RuntimeError("missing GitHub input redirect")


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
                error = LostSSH if response.returncode == 255 else RuntimeError
                raise error(f"remote exit {response.returncode}")
            return result

    def ready(self, end):
        return self.call([PYTHON, "-c", "print('ready')"], end) == b"ready\n"

    def exchange(self, command, end, *, data=b"", max_bytes=8192):
        # Only idempotent operations. A lost acknowledgement after START
        # reattaches to the existing worker. Never run the benchmark twice.
        while True:
            try:
                return self.call(command, min(end,time.time()+90), data=data, max_bytes=max_bytes)
            except (LostSSH, subprocess.TimeoutExpired):
                print("RECONNECT", flush=True)
                time.sleep(min(5,seconds(end)))

    def execute(self, stage, output, label, instance, kill_at, end, mode, *, download):
        root = f"/tmp/{label}"
        binding = json.loads((stage / "binding.json").read_text())
        src = (stage / "payload.tgz").read_bytes()
        if hashlib.sha256(src).hexdigest() != binding["payload_sha256"]:
            raise ValueError("payload binding mismatch")
        # Use unspent setup time for input delivery, preserving the
        # requested per-case work, guest cleanup and controller collection.
        worker_end = int(end) - 10
        provision_end = (worker_end - binding["seconds"] * len(binding["cases"])
                         if binding.get("workload") == "portability" else min(worker_end, time.time()+180))
        seconds(provision_end)
        data = json.dumps({"guest": Path(__file__).with_name("guest.py").read_text(),
                           "url": download(provision_end)}).encode()
        request = [PYTHON, "-c", START, root, str(instance), str(kill_at), binding["payload_sha256"],
                   str(len(src)), mode, str(worker_end), str(int(end)), str(provision_end)]
        outcome = self.exchange(request, provision_end, data=data)
        if outcome.strip() not in (b"STARTED",b"RESUMED"):
            raise RuntimeError("unrecognized worker start")
        print("DETACHED",mode,outcome.decode().strip(),"signed bundle",len(src),flush=True)
        last = None
        try:
            while True:
                state = self.exchange([PYTHON,"-c",CHECK,root],min(end,time.time()+180)).strip()
                if re.fullmatch(rb"FETCHING (CONNECT|STREAM|RANGES|VERIFY|UNPACK) [0-9]+", state):
                    print("INPUT_PROGRESS", state.decode(), flush=True)
                    state = b"FETCHING"
                if state not in (b"FETCHING", b"RUNNING", b"FINISHED"):
                    raise RuntimeError("unknown worker state")
                if state != last:
                    print("WORKER", mode, state.decode(), flush=True)
                    last = state
                if state == b"FINISHED":
                    break
                remaining = seconds(provision_end if state == b"FETCHING" else end)
                time.sleep(min(15 if mode=="gpu" else 1,remaining))
        except TimeoutError:
            # The last poll can straddle the collection deadline. Never
            # suppress provisioning failures or early transport timeouts.
            if last != b"RUNNING" or time.time() < end:
                raise
        finally:
            # An unfinished download cannot contain a benchmark receipt.
            # Preserve the transport failure instead of masking it with a
            # missing status.json while the downloader is still running.
            if last != b"FETCHING" or time.time() < provision_end:
                raw = self.exchange([PYTHON, "-c", COLLECT, root], kill_at, max_bytes=MAX_RESULT)
                status = write_evidence(raw, output, mode, binding)
                print("RETRIEVED", mode, status["phase"], output.stat().st_size, flush=True)
        if last != b"FINISHED":
            # Preserve the archive before checking the final exit code.
            if self.exchange([PYTHON, "-c", CHECK, root], kill_at).strip() != b"FINISHED":
                raise RuntimeError("worker did not exit before collection")
        if status["phase"] != "finished":
            raise RuntimeError("incomplete workload")
