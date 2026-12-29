"""Stage one checked public wheel and an unforced, finite portability run."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import os
import re
import subprocess
import sys
import tarfile
import time
from urllib.request import urlopen
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "scripts/vast_bfs"), str(ROOT)]
from controller import FETCH, LEASE_SECONDS, PROVISION
from multigpubfs.native_assets import toolkit_driver_api
from pack import image
from provider import REPO, number
from request import BRANCH
from observe import PROBLEMS

TICKET = ".github/bfs-portability.json"


def case_plan(req):
    """One ordered list of requested observations, never a Cartesian sweep."""
    plan = {}
    orders = req.get("device_orders", {})
    if not isinstance(orders, dict) or set(orders) - set(req["cases"]):
        raise ValueError("unbound device order")
    for key in req["cases"]:
        name, sep, width = key.removesuffix(":next").partition(":")
        if name not in PROBLEMS or (sep and (not width.isascii() or not width.isdecimal())):
            raise ValueError("invalid portability case")
        count = int(width) if sep else req["gpus"]
        if not 1 <= count <= req["gpus"] or (sep and str(count) != width):
            raise ValueError("invalid visible GPU count")
        if sep and req.get("auto_count") is not True and req.get("fixed_counts") is not True:
            raise ValueError("specify automatic visibility or fixed production counts")
        plan[key] = dict(case=name, gpus=count, revision="next" if key.endswith(":next") else "base")
        if key in orders:
            devices = orders[key]
            if (req.get("auto_count") or not isinstance(devices, list) or len(devices) != count
                    or any(type(d) is not int or not 0 <= d < req["gpus"] for d in devices)
                    or len(set(devices)) != count):
                raise ValueError("invalid ordered GPU placement")
            plan[key]["device_order"] = devices
    if len({(v["case"], v["gpus"], v["revision"], tuple(v.get("device_order", ()))) for v in plan.values()}) != len(req["cases"]):
        raise ValueError("duplicate portability observation")
    revisions = list(dict.fromkeys(row["revision"] for row in plan.values()))
    expected = ["base", "next"] if "next_revision" in req else ["base"]
    if revisions != expected or [r["revision"] for r in plan.values()] != sorted(r["revision"] for r in plan.values()):
        raise ValueError("group compatible cases by revision")
    return plan


def authorize(env, event, req, parent, changes):
    if (env["GITHUB_REPOSITORY"] != REPO or env["GITHUB_REF"] != BRANCH
            or env["GITHUB_EVENT_NAME"] != "push" or env["GITHUB_RUN_ATTEMPT"] != "1"
            or env["GITHUB_ACTOR"] != REPO.split("/")[0]
            or event.get("deleted") or event.get("forced") or event.get("created")
            or event.get("after") != env["GITHUB_SHA"] or changes != [TICKET]
            or event["before"] != parent or req.get("parent") != parent
            or req.get("mode") != "portability" or type(req.get("expires")) is not int
            or req["expires"] <= time.time()):
        raise ValueError("not a fresh owner ticket")
    if not all(env.get(key) == "true" for key in ("HF_AVAILABLE", "VAST_AVAILABLE")):
        raise RuntimeError("remote integrations unavailable")
    cases = req["cases"]
    run = req.get("package_run")
    if run is not None and (type(run) is not int or run <= 0 or req["tag"] != f"native-runtime-actions-{run}"):
        raise ValueError("invalid package run")
    if (not isinstance(cases, list) or not cases or len(cases) != len(set(cases))
            or any(type(req[k]) is not int or req[k] <= 0 for k in ("gpus", "seconds", "lease_seconds"))
            or not case_plan(req)
            or not PROVISION + FETCH + req["seconds"]*len(cases) <= req["lease_seconds"] <= LEASE_SECONDS
            or not 0 < number(req["allocation_usd"]) <= number(req["available_usd"]) <= 30
            or not re.fullmatch(r"[0-9a-f]{40}", req["source"])
            or not re.fullmatch(r"native-runtime-[a-z0-9-]+", req["tag"])
            or not re.fullmatch(r"multigpubfs-[0-9a-z.]+-py3-none-" + (r"linux_x86_64\.whl" if run else r"any\.whl"), req["wheel"])
            or ((run is None or "wheel_sha256" in req)
                and not re.fullmatch(r"[0-9a-f]{64}", req["wheel_sha256"]))):
        raise ValueError("invalid workload or budget")


def verified_wheel(req, dest):
    tag, wheel = req["tag"], req["wheel"]
    if req.get("package_run") is not None:
        run = str(req["package_run"])
        record = json.loads(subprocess.check_output(["gh", "api", f"repos/{REPO}/actions/runs/{run}"]))
        if (record["path"] != ".github/workflows/package-native.yml" or record["conclusion"] != "success"
                or record["head_repository"]["full_name"] != REPO or record["head_sha"] != req["source"]):
            raise ValueError("unverified package source")
        directory = dest / "package"
        subprocess.run(["gh", "run", "download", run, "--repo", REPO, "--name", "native-pip-wheel",
                        "--dir", str(directory)], check=True)
        receipt = json.loads((directory / "manifest.json").read_text())
        raw = (directory / wheel).read_bytes()
        if receipt["wheel"] != wheel or receipt["size"] != len(raw):
            raise ValueError("package receipt")
        req.setdefault("wheel_sha256", receipt["sha256"])
    else:
        with urlopen(f"https://github.com/{REPO}/releases/download/{tag}/{wheel}", timeout=90) as r:
            raw = r.read()
    if sha256(raw).hexdigest() != req["wheel_sha256"]:
        raise ValueError("wheel digest")
    with ZipFile(BytesIO(raw)) as z:
        if req.get("package_run") is None:
            index = json.loads(z.read("multigpubfs/native_assets.json"))
        else:
            from multigpubfs.architecture_support import NATIVE_ARCHITECTURES, PTX_ARCHITECTURES
            relative = "multigpubfs/_native/manifest.json"
            member, = (path for path in z.namelist() if path == relative or path.endswith("/" + relative))
            build = json.loads(z.read(member))
            if (build != receipt["manifest"] or not build["bundled_runtime"]
                    or build["package_source_commit"] != req["source"]
                    or build["architectures"] != NATIVE_ARCHITECTURES
                    or build["ptx_architectures"] != PTX_ARCHITECTURES):
                raise ValueError("universal runtime mismatch")
            index = dict(id=tag, production={"universal": "bundled"},
                         components={"bundled": {"build": build}},
                         driver_minimum=toolkit_driver_api(build["cuda_toolkit"]))
            print("VERIFIED_BUNDLED_WHEEL", wheel, req["wheel_sha256"], req["source"])
    if index["id"] != tag:
        raise ValueError("mismatched release")
    build = index["components"][index["production"]["universal"]]["build"]
    return raw, index, build


def prepare(dest):
    env = os.environ
    event = json.loads(Path(env["GITHUB_EVENT_PATH"]).read_text())
    req = json.loads(Path(TICKET).read_text())
    parent = subprocess.check_output(["git", "rev-parse", "HEAD^"], text=True).strip()
    changes = subprocess.check_output(["git", "diff", "--name-only", "HEAD^", "HEAD"], text=True)
    authorize(env, event, req, parent, changes.splitlines())
    dest.mkdir(parents=True, exist_ok=True)
    tag, wheel = req["tag"], req["wheel"]
    raw, index, build = verified_wheel(req, dest)
    stand = dict(gpus=req["gpus"], cubins=build["architectures"], ptx=build["ptx_architectures"],
                 jit_minimum=toolkit_driver_api(build["cuda_toolkit"]), allowed_sm=req.get("allowed_sm"))
    if req.get("allow_subset") is True:
        stand["allow_subset"] = True
    if type(req.get("auto_count", False)) is not bool:
        raise ValueError("invalid GPU count selection mode")
    manifest = dict(auto_count=req.get("auto_count", False), source=req["source"], wheel_sha256=req["wheel_sha256"], tag=tag,
                    observer=env["GITHUB_SHA"], cases=req["cases"], case_plan=case_plan(req), stand=stand,
                    seconds=req["seconds"], image=image(), workload="portability",
                    driver_minimum=index["driver_minimum"])
    if req.get("accept_update") is True:
        if not req.get("package_run") or "next_revision" in req or "consumer" in req:
            raise ValueError("late update requires one bundled base")
        manifest["accept_update"] = True
    # A native cubin can run with CUDA minor compatibility. A deployment
    # experiment may explicitly require a driver covering the whole linked
    # runtime after a symbol lookup failed. Never change selector policy.
    # One request may exclude exact rejected marketplace listings. No
    # charge retry, model filter, or relaxation of live admission is implied.
    rejected = req.get("rejected_offers", [])
    if not isinstance(rejected, list) or any(type(v) is not int or v <= 0 for v in rejected):
        raise ValueError("invalid rejected offers")
    if rejected:
        stand["rejected_offers"] = rejected
    if "full_runtime_api" in req and type(req["full_runtime_api"]) is not bool:
        raise ValueError("invalid driver contrast")
    if req.get("full_runtime_api"):
        targets = ({index["production"].get(str(sm), index["production"]["universal"])
                    for sm in stand["allowed_sm"]} if stand["allowed_sm"] else set(index["production"].values()))
        manifest["driver_minimum"] = max(manifest["driver_minimum"], *(
            toolkit_driver_api(index["components"][target]["build"]["cuda_toolkit"]) for target in targets))
        print("LINKED_RUNTIME_API", manifest["driver_minimum"])
    payload = dest / "payload.tgz"
    with tarfile.open(payload, "w:gz") as tar:
        for name in ("worker.py", "observe.py"):
            tar.add(HERE / name, arcname=name, recursive=False)
        blobs = {wheel: raw}
        if manifest.get("accept_update"):
            tar.add(HERE / "wheel_delta.py", arcname="wheel_delta.py", recursive=False)
        if "next_revision" in req:
            from wheel_delta import encode
            item = req["next_revision"]
            if (not req.get("package_run") or "consumer" in req or type(item.get("package_run")) is not int
                    or item["package_run"] <= 0 or item["tag"] != f'native-runtime-actions-{item["package_run"]}'
                    or not re.fullmatch(r"multigpubfs-[0-9a-z.]+-py3-none-linux_x86_64\.whl", item["wheel"])
                    or item["wheel"] == wheel or not re.fullmatch("[0-9a-f]{40}", item["source"])):
                raise ValueError("invalid next revision")
            other, _, other_build = verified_wheel(item, dest / "next")
            if other_build["cuda_toolkit"] != build["cuda_toolkit"]:
                raise ValueError("incompatible runtime")
            blobs["update.delta"] = encode(raw, other)
            tar.add(HERE / "wheel_delta.py", arcname="wheel_delta.py", recursive=False)
            manifest["next_revision"] = {k: item[k] for k in ("source", "wheel", "wheel_sha256", "package_run")}
            manifest["next_revision"]["transfer_bytes"] = len(blobs["update.delta"])
            print("REVISION_DELTA", len(blobs["update.delta"]), len(other))
        if "consumer" in req:
            consumer = req["consumer"]
            if type(consumer["run"]) is not int or consumer["run"] <= 0:
                raise ValueError("consumer source")
            subprocess.run(["gh", "run", "download", str(consumer["run"]), "--repo", REPO,
                            "--name", "partition-consumer", "--dir", str(dest)], check=True)
            name = "mgbfs-segmented-batch-route-test"
            data = (dest / name).read_bytes()
            if sha256(data).hexdigest() != consumer["sha256"]:
                raise ValueError("consumer identity")
            blobs[name] = data
            manifest["consumer"] = consumer
        blobs["inputs.json"] = json.dumps(manifest).encode()
        for name, data in blobs.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, BytesIO(data))
    manifest["payload_sha256"] = sha256(payload.read_bytes()).hexdigest()
    (dest / "binding.json").write_text(json.dumps(manifest))
    print("BOUND_INPUT", manifest["cases"], stand["gpus"], manifest["tag"], manifest["payload_sha256"])
    with open(env["GITHUB_OUTPUT"], "a") as out:
        print("authorized=true", "publish=true", "allocation="+str(req["allocation_usd"]),
              "kill_at="+str(int(time.time())+req["lease_seconds"]), sep="\n", file=out)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
