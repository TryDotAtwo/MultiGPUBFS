"""Run the installed API on the rented host. No provider credentials are needed."""
from hashlib import sha256
from pathlib import Path
from threading import Thread
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
import time

ROOT = Path.cwd()
OUT = ROOT / "evidence"
CONFIG = json.loads(Path("inputs.json").read_text())
FIELDS = ["index", "utilization.gpu", "utilization.memory", "memory.used", "memory.total",
          "power.draw", "power.limit", "clocks.sm", "clocks.mem"]


def record(name, data):
    OUT.mkdir(exist_ok=True)
    destination = OUT / (name + ".json")
    temp = destination.with_suffix(".writing")
    temp.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
    temp.replace(destination)


def run(command, end):
    left = end - time.time()
    if left <= 0:
        raise TimeoutError
    return subprocess.run(command, check=True, timeout=left, capture_output=True, text=True).stdout


def install(end):
    wheel, = ROOT.glob("*.whl")
    if sha256(wheel.read_bytes()).hexdigest() != CONFIG["wheel_sha256"]:
        raise ValueError("wheel identity")
    pip = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-cache-dir"]
    run([*pip, "--no-deps", "--no-index", str(wheel)], end)
    dependencies = time.monotonic()
    # The frontend is CPU-only. The selected native component owns CUDA.
    run([*pip, "--extra-index-url", "https://download.pytorch.org/whl/cpu",
         "torch==2.8.0+cpu", "cayleypy==0.2.0"], end)
    return time.monotonic() - dependencies


def hardware(end):
    fields = ["index", "pci.bus_id", "name", "memory.total", "compute_cap", "driver_version", "power.limit"]
    raw = run(["nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"], end)
    devices = [dict(zip(fields, (v.strip() for v in row), strict=True))
               for row in csv.reader(raw.splitlines())]
    # Preserve the physical inventory independently of the requested session count.
    required = CONFIG["stand"]["gpus"]
    if len(devices) < required or (len(devices) != required and not CONFIG["stand"].get("allow_subset")):
        raise ValueError("physical device count")
    topology = []
    try:
        for line in run(["nvidia-smi", "topo", "-m"], end).splitlines():
            fields = line.split()
            if fields and re.fullmatch("GPU[0-9]+", fields[0]):
                topology.append(fields[1:1+len(devices)])
    except subprocess.CalledProcessError:
        pass
    return dict(gpus=devices, topology=topology, python=sys.version.split()[0],
                monitoring=dict(fields=["unix_ns", *FIELDS], units="native_nvidia_smi_nounits"))


def monitor(stream, samples):
    # One observation per nvidia-smi reporting interval. A missing counter
    # stays null. Neither samples nor the benchmark oracle enter the policy.
    for line in stream:
        row = line.split(",")
        if len(row) != len(FIELDS):
            continue
        values = [float(v) if re.fullmatch(r"[0-9]+(?:[.][0-9]+)?", v.strip()) else None for v in row]
        if values[0] is not None:
            samples.append([time.time_ns(), *values])


def experiment(name, row, end):
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "observation.json"
        args = [sys.executable, "observe.py", "--case", row["case"], "--observation-id", name, "--devices", str(row["gpus"]),
                "--seconds", str(CONFIG["seconds"]), "--output", tmp, "--checkpoint", str(OUT / "comparison.json")]
        env = os.environ.copy()
        if "device_order" in row:
            args.extend(["--device-order", *map(str, row["device_order"])])
        if CONFIG.get("auto_count"):
            args.append("--auto-count")
            # The lease may be wider than the experiment. Preserve an
            # inherited CUDA ordering (including UUIDs), never widen it.
            width = row["gpus"]
            mask = env.get("CUDA_VISIBLE_DEVICES")
            slots = mask.split(",") if mask is not None else list(map(str, range(width)))
            if len(slots) < width or not all(slot.strip() for slot in slots[:width]):
                raise ValueError("insufficient CUDA visibility")
            env["CUDA_VISIBLE_DEVICES"] = ",".join(slots[:width])
        samples = []
        row["external_budget_s"] = max(0, end - time.time())
        process = subprocess.Popen(["nvidia-smi", "--query-gpu=" + ",".join(FIELDS),
                                    "--format=csv,noheader,nounits", "--loop=1"],
                                   stdout=subprocess.PIPE, text=True)
        reader = Thread(target=monitor, args=(process.stdout, samples), daemon=True)
        reader.start()
        try:
            with subprocess.Popen(args, env=env, start_new_session=True) as worker:
                try:
                    code = worker.wait(timeout=max(0, end - time.time()))
                except subprocess.TimeoutExpired:
                    import signal
                    row["supervisor_kill"] = "JOB_WALL_LIMIT"
                    try:
                        os.killpg(worker.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    code = worker.wait()
        finally:
            process.terminate()
            process.wait()
            reader.join()
        if target.is_file():
            row.update(json.loads(target.read_text()))
        row["exit"] = code
        row.pop("observer_retired", None)
        # wait() reaped the observer. A surviving descendant still owns
        # the process group and makes this installation unsafe to reuse.
        if code > 0 and not row.get("supervisor_kill"):
            try:
                os.killpg(worker.pid, 0)
            except ProcessLookupError:
                row["observer_retired"] = True
            except OSError:
                pass
            if row.get("status") == "INTERRUPTED":
                row["status"] = "ERROR"
        row["external_remaining_s"] = max(0, end - time.time())
        row["monitor"] = samples


def check_consumer(end):
    from multigpubfs.native_distribution import native_runtime
    test = ROOT / "mgbfs-segmented-batch-route-test"
    if sha256(test.read_bytes()).hexdigest() != CONFIG["consumer"]["sha256"]:
        raise ValueError("consumer identity")
    test.chmod(0o700)
    _, env = native_runtime(devices=tuple(range(CONFIG["stand"]["gpus"])))
    result = subprocess.run([str(test), "--product-partition-only"], capture_output=True,
                            env=env, text=True, timeout=max(0, end - time.time()))
    return dict(exit=result.returncode, verified=result.returncode == 0
                and "PRODUCT_PARTITION_PASS" in result.stdout.splitlines())


def update_installation(machine, end):
    from wheel_delta import restore
    change = CONFIG["next_revision"]
    original, = ROOT.glob("*.whl")
    target = ROOT / change["wheel"]
    since = time.time()
    restore(original, ROOT / "update.delta", target, change["wheel_sha256"])
    run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps",
         "--force-reinstall", str(target)], end)
    machine["update_seconds"] = time.time() - since
    record("hardware", machine)


def reusable_base(saved, machine, end):
    """A failed measurement is evidence, never a request to rerun it."""
    if set(saved) != set(CONFIG["cases"]):
        raise ValueError("incomplete base")
    failures = [row for row in saved.values() if row.get("status") not in ("COMPLETE", "INCOMPLETE")]
    if not failures:
        return
    if (machine.get("failed_stage") or "dependency_seconds" not in machine
            or any(row.get("status") != "ERROR" or row.get("observer_retired") is not True
                   or row.get("supervisor_kill") or row.get("exit", 0) <= 0
                   or row.get("source") != CONFIG["source"]
                   or row.get("wheel_sha256") != CONFIG["wheel_sha256"] for row in failures)):
        raise ValueError("unconfirmed observer retirement")
    current = hardware(end)
    if any(machine.get(k) != current[k] for k in ("gpus", "topology")):
        raise ValueError("changed host after observation error")
    if run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], end).strip():
        raise ValueError("GPU still in use")


def resume(binding, end):
    """Consume one pre-authorized delta without repeating base jobs."""
    if not CONFIG.get("accept_update") or CONFIG.get("next_revision"):
        raise ValueError("not a reusable installation")
    saved = json.loads((OUT / "comparison.json").read_text())
    machine = json.loads((OUT / "hardware.json").read_text())
    reusable_base(saved, machine, end)
    pending = [key for key in binding["cases"] if key not in saved]
    CONFIG.update(binding)
    update_installation(machine, end)
    record("source", CONFIG)
    for key in pending:
        row = dict(CONFIG["case_plan"][key], observation_id=key, status="INTERRUPTED")
        row.update(source=CONFIG["next_revision"]["source"],
                   wheel_sha256=CONFIG["next_revision"]["wheel_sha256"])
        saved[key] = row
        record("comparison", saved)
        experiment(key, row, min(end, time.time() + CONFIG["seconds"]))
        record("comparison", saved)


def main(mode, end):
    assert mode == "gpu"
    record("status", dict(phase="start", mode=mode))
    record("source", CONFIG)
    stage = "hardware"
    started = time.time()
    cases = list(CONFIG["cases"])
    plan = CONFIG.get("case_plan") or {k: dict(case=k, gpus=CONFIG["stand"]["gpus"]) for k in cases}
    result = {k: dict(**plan[k], observation_id=k, status="INTERRUPTED") for k in cases}
    machine = {}
    try:
        record("comparison", result)
        machine = hardware(end)
        record("hardware", machine)
        stage = "install"
        machine["input_seconds"] = float(os.environ.pop("MGBFS_INPUT_SECONDS", "0"))
        machine["dependency_seconds"] = install(end)
        machine["installation_seconds"] = time.time() - started
        record("hardware", machine)
        active = "base"
        for index, case in enumerate(cases):
            revision = plan[case].get("revision", "base")
            if revision != active:
                stage = "update"
                update_installation(machine, end)
                active = revision
            origin = CONFIG if active == "base" else CONFIG["next_revision"]
            result[case].update(source=origin["source"], wheel_sha256=origin["wheel_sha256"])
            record("comparison", result)
            stage = "observe"
            now = time.time()
            if now >= end:
                break
            # Hard job envelope only. The selector sees the caller's
            # traversal limit, with the same inputs on every tested host.
            experiment(case, result[case], now + (end - now) / (len(cases) - index))
            record("comparison", result)
        # Run after BFS to avoid priming either the driver or the asset cache.
        if "consumer" in CONFIG and time.time() < end:
            stage = "consumer"
            machine["consumer"] = check_consumer(end)
    except Exception as failure:
        machine["failed_stage"] = stage
        machine["failure_type"] = type(failure).__name__
        # The child may already have saved a verified result or diagnostic
        # while the parent was waiting for monitoring or process cleanup.
        saved = OUT / "comparison.json"
        if saved.is_file():
            for key, latest in json.loads(saved.read_text()).items():
                if result[key]["status"] == "INTERRUPTED":
                    result[key].update(latest)
        for row in result.values():
            if row["status"] == "INTERRUPTED":
                row.setdefault("stage", stage)
                row.update(status="ERROR", failure_type=type(failure).__name__)
        if isinstance(failure, subprocess.CalledProcessError):
            machine["stage_exit_code"] = failure.returncode
    record("hardware", machine)
    record("comparison", result)
    record("status", dict(phase="finished", mode=mode))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
