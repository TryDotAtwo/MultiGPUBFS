"""One ready update from a trusted Actions run within the original lease."""
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from provider import REPO, seconds
from transport import PYTHON, COLLECT, MAX_RESULT, write_evidence

CHECK_REUSE = """
import json, os, sys
os.chdir(sys.argv[1])
sys.path.insert(0, os.getcwd())
import worker
saved = json.loads((worker.OUT / 'comparison.json').read_text())
machine = json.loads((worker.OUT / 'hardware.json').read_text())
worker.reusable_base(saved, machine, float(sys.argv[2]))
print('READY')
"""

APPLY = """
import json, os, pathlib, sys
os.chdir(sys.argv[1])
sys.path.insert(0, os.getcwd())
import worker
binding = json.loads(sys.stdin.buffer.readline())
pathlib.Path('update.delta').write_bytes(sys.stdin.buffer.read())
worker.resume(binding, float(sys.argv[2]))
print('APPLIED')
"""


def bind(binding, request, lease):
    item = request["next_revision"]
    if (request["lease_run"] != lease or request["source"] != binding["source"]
            or request["wheel_sha256"] != binding["wheel_sha256"]
            or request["gpus"] != binding["stand"]["gpus"]
            or request.get("auto_count", False) != binding["auto_count"]
            or not re.fullmatch(r"multigpubfs-[0-9a-z.]+-py3-none-linux_x86_64\.whl", item["wheel"])
            or not re.fullmatch("[0-9a-f]{64}", item["wheel_sha256"])):
        raise ValueError("incompatible base or target")
    plan = dict(binding["case_plan"])
    cases = request["cases"]
    if cases[:len(plan)] != binding["cases"] or len(cases) == len(plan):
        raise ValueError("wrong series")
    for key in cases[len(plan):]:
        if not key.endswith(":next") or key in plan:
            raise ValueError("invalid update observation")
        name, sep, width = key[:-5].partition(":")
        count = int(width) if sep else request["gpus"]
        if not 1 <= count <= request["gpus"] or (sep and not binding["auto_count"]):
            raise ValueError("invalid visibility")
        plan[key] = dict(case=name, gpus=count, revision="next")
    return dict(binding, cases=cases, case_plan=plan, next_revision={
        k: item[k] for k in ("wheel", "wheel_sha256", "package_run", "source")})


def follow(gh, client, stage, output, label, binding, end, *, live=None):
    lease = int(os.environ["GITHUB_RUN_ID"])
    name = f"bfs-update-{lease}"
    latest = end - binding["seconds"]
    if latest <= time.time():
        return dict(status="NO_WORK_WINDOW")
    # Check a failed observer before spending idle rent. The guest
    # repeats the check at apply time, after any wait for a build.
    if live is not None:
        rows = json.loads((output / "paired.json").read_text())
        if any(r.get("status") not in ("COMPLETE", "INCOMPLETE") for r in rows.values()):
            ready = client.call([PYTHON, "-c", CHECK_REUSE, "/tmp/" + label, str(latest)], latest)
            if ready.strip() != b"READY":
                return dict(status="BASE_NOT_REUSABLE")
    listing = gh.call("artifacts?name=" + name, latest)
    for artifact in listing["artifacts"]:
        if artifact["expired"] or artifact["name"] != name:
            continue
        run = artifact["workflow_run"]["id"]
        record = gh.call(f"runs/{run}", latest)
        if (record["path"] != ".github/workflows/check-bfs-wheel-reuse.yml"
                or record["event"] != "push" or record["head_branch"] != os.environ["GITHUB_REF_NAME"]
                or record["head_repository"]["full_name"] != REPO
                or record["actor"]["login"] != REPO.split("/")[0]
                or record["conclusion"] != "success"):
            continue
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["gh", "run", "download", str(run), "--repo", REPO, "--name", name,
                            "--dir", tmp], check=True, env=dict(os.environ, GH_TOKEN=gh.token),
                           timeout=seconds(latest))
            updated = bind(binding, json.loads((Path(tmp)/"update.json").read_text()), lease)
            delta = (Path(tmp)/"update.delta").read_bytes()
        work = (len(updated["cases"]) - len(binding["cases"])) * binding["seconds"]
        if time.time() + work >= end or len(delta) >= (stage/"payload.tgz").stat().st_size:
            return dict(status="NO_REUSE_WINDOW")
        root = "/tmp/" + label
        data = json.dumps(updated).encode() + b"\n" + delta
        # Never retry an update on a lost SSH acknowledgement. A verified
        # base archive remains available until collection fully succeeds.
        client.call([PYTHON, "-c", APPLY, root, str(end)], end, data=data)
        raw = client.exchange([PYTHON, "-c", COLLECT, root], end, max_bytes=MAX_RESULT)
        fresh = output / "updated.tgz"
        write_evidence(raw, fresh, "gpu", updated)
        fresh.replace(output / "paired.tgz")
        fresh.with_suffix(".json").replace(output / "paired.json")
        return dict(status="UPDATED", run=run, bytes=len(delta))
    if live is not None:
        from retention import wait_ready
        if wait_ready(gh, binding, output, live, end):
            return follow(gh, client, stage, output, label, binding, end)
    return dict(status="NO_READY_JOB")
