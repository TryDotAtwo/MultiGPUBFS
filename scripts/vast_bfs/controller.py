"""One run, one lease. A second GitHub runner owns the cleanup deadline."""
from decimal import Decimal
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

from provider import (API, GITHUB, VAST, POLL, RESERVE, REPO, choose, cost, endpoint, launch_body,
                      number, owned, posted_charge, release, seconds, shape)
from transport import Remote, signed_input

FETCH = 180
PROVISION = 600
# Operations only. The owner job has 74 minutes. Leave two provider
# cleanup windows for the independent watcher and final reconciliation.
LEASE_SECONDS = 74 * 60 - 2 * RESERVE
OBSERVE_LATE_CREATE = 90
MAX_RUN_USD = Decimal("1")
ARMED = "Hold the independent cleanup deadline"
CLEANUP = "Verify absence independently of benchmark exit"


def job(gh, run, name, end):
    jobs = gh.call(f"runs/{run}/jobs?per_page=100", end)["jobs"]
    return next((j for j in jobs if j["name"] == name), {})


def guard_ready(gh, run, end):
    while True:
        guard = job(gh, run, "watch", end)
        if guard.get("status") == "completed":
            raise RuntimeError("cleanup guard exited before create")
        if any(step["name"] == ARMED and step["status"] == "in_progress" for step in guard.get("steps", [])):
            return
        time.sleep(min(5, seconds(end)))


def watch(api, gh, run, label, kill_at, *, pause=time.sleep):
    # A single PUT is allowed for this immutable run label. Seeing its ID
    # once distinguishes deletion after a worker error from a lost create
    # response. Never infer that distinction from an empty first inventory.
    contract = None
    while time.time() < kill_at:
        try:
            owner = job(gh, run, "owner", min(kill_at, time.time() + 60))
            if owner.get("status") == "completed":
                checked = contract is not None and any(
                    step.get("name") == CLEANUP and step.get("conclusion") == "success"
                    for step in owner.get("steps", [])
                )
                uncertain = not checked and owner.get("conclusion") != "success"
                return release(api, label, kill_at + RESERVE, contract=contract,
                               discovery_until=kill_at if uncertain else 0, pause=pause)
            if contract is None:
                live = owned(api, label, min(kill_at, time.time() + POLL))
                if live:
                    contract = live["id"]
        except (OSError, RuntimeError, KeyError):
            pass  # Keep the provider deadline even if GitHub is temporarily unavailable.
        pause(min(30, max(0, kill_at - time.time())))
    return release(api, label, kill_at + RESERVE, contract=contract,
                   discovery_until=kill_at + OBSERVE_LATE_CREATE, pause=pause)


def atomic(folder, filename, evidence):
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / (filename + ".part")
    tmp.write_text(json.dumps(evidence, indent=2))
    tmp.replace(folder / filename)


def check_live(row, offer, horizon, limit):
    expected = dict(name=offer["gpu_name"], gpus=offer["num_gpus"])
    if not shape(row, expected) or row.get("machine_id") != offer["machine_id"] or row.get("is_bid") is True:
        raise RuntimeError("provider substituted a machine or instance type")
    # The v1 instance response can omit the bandwidth prices. Keep the
    # accepted offer's transfer terms and check the live rental and disk.
    quote = dict(offer, dph_total=row["dph_total"], storage_cost=row["storage_cost"])
    for field in ("inet_down_cost", "inet_up_cost"):
        if row.get(field) is not None:
            quote[field] = row[field]
    if cost(quote, horizon) > limit:
        raise RuntimeError("live price exceeds reserved amount")


def previous_machine(folder, run):
    """Exclude a failed provision only for the explicitly linked retry."""
    folder = Path(folder)
    receipt = json.loads((folder / "lease.json").read_text())
    machine = receipt.get("machine")
    if (type(machine) is not int or machine <= 0 or (folder / "paired.tgz").exists()
            or not re.fullmatch(rf"mgbfs-{run}-[0-9a-f]{{12}}", receipt.get("label", ""))
            or not receipt.get("contract") or not receipt.get("absent_at")):
        raise RuntimeError("retry requires an identified, closed attempt without a payload")
    return machine


def retry_exclusions(request, gh):
    failed = set()
    for run in request.get("retry_of", ()):
        if type(run) is not int or run <= 0:
            raise ValueError("invalid retry run")
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["gh", "run", "download", str(run), "--repo", REPO, "--name", "bfs-capacity-results",
                            "--dir", tmp], check=True, timeout=60, env=dict(os.environ, GH_TOKEN=gh.token))
            failed.add(previous_machine(tmp, run))
    if failed:
        print("EXCLUDED_PRIOR_FAILED_MACHINES", len(failed), flush=True)
    return failed


def connect(api, label, contract, offer, key, started, kill_at, limit, trace):
    end = min(kill_at - FETCH, started + PROVISION)
    while True:
        trace["connect_stage"] = "inventory"
        row = owned(api, label, end, contract)
        status = row.get("actual_status") if row else "not_listed"
        if status not in ("not_listed", "creating", "created", "starting", "scheduling", "loading",
                          "downloading", "running", "offline", "exited", "stopped", "error"):
            status = "pending"
        if trace.get("provider_phase") != status:
            trace.setdefault("phase_history", []).append([status, time.time() - started])
            trace["provider_phase"] = status
            print("PROVISION", status, int(time.time()) - started, flush=True)
        if row and row.get("actual_status") in ("offline", "exited", "stopped", "error"):
            raise RuntimeError("lease failed to start")
        if row and row.get("actual_status") == "running":
            check_live(row, offer, kill_at + RESERVE - started, limit)
            trace["live_hourly_usd"] = str(number(row["dph_total"]))
            try:
                trace["connect_stage"] = "endpoint"
                client = Remote("root", endpoint(row), key)
                trace["connect_stage"] = "ssh"
                trace["ssh_attempts"] = trace.get("ssh_attempts", 0) + 1
                if client.ready(min(end, time.time() + POLL)):
                    trace["connect_stage"] = "ready"
                    return client
                trace["last_connect_error"] = "unexpected_readiness_response"
            except (TimeoutError, RuntimeError, subprocess.TimeoutExpired, KeyError, TypeError, IndexError) as error:
                trace["last_connect_error"] = type(error).__name__
        trace["connect_stage"] = "poll"
        time.sleep(min(POLL, seconds(end)))


def provision(api, label, stage, output, kill_at, limit, key, public, expires=None, *, download=None,
              failed_machines=(), authorized_limit=MAX_RUN_USD, updates=None):
    if not 0 < limit <= authorized_limit:
        raise ValueError("allocation outside the authorized trial")
    begin = int(time.time())
    if not PROVISION < kill_at - begin <= LEASE_SECONDS:
        raise RuntimeError("invalid or stale deadline")
    request_end = min(kill_at - FETCH, begin + 120, expires if expires is not None else kill_at)
    seconds(request_end)
    if owned(api, label, request_end) is not None:
        raise RuntimeError("already provisioned")
    horizon = kill_at + RESERVE - begin
    binding = json.loads((stage / "binding.json").read_text())
    estimate, offer = choose(api, request_end, horizon, limit, binding["driver_minimum"],
                             failed_machines=failed_machines, stand=binding.get("stand"))
    image = binding["image"]
    body = launch_body(image, label, public, kill_at)
    trace = dict(label=label, offer=offer["id"], machine=offer["machine_id"], image=image,
                 driver_minimum=binding["driver_minimum"], cuda_max_good=offer["cuda_max_good"],
                 hourly_usd=str(number(offer["dph_total"])), estimated_max_usd=str(estimate),
                 reserved_usd=str(limit), start=begin, destroy_by=kill_at, billing="NOT_RECONCILED")
    atomic(output, "lease.json", trace)
    contract = None
    try:
        creating = time.monotonic()
        result = api.call(f'v0/asks/{offer["id"]}/', request_end, "PUT", body)
        value = result.get("new_contract")
        if type(value) is not int or value <= 0:
            raise RuntimeError("create not confirmed")
        contract = value
        trace["contract"] = contract
        atomic(output, "lease.json", trace)
        try:
            client = connect(api, label, contract, offer, key, begin, kill_at, limit, trace)
        finally:
            trace["inventory_retries"] = {k: dict(v) for k, v in getattr(api, "inventory_retries", {}).items()}
            print("PROVISION_REPORT", json.dumps({k: trace[k] for k in (
                "phase_history", "connect_stage", "ssh_attempts", "last_connect_error",
                "inventory_retries") if k in trace}), flush=True)
        print("BOUND", label, contract, trace["live_hourly_usd"], flush=True)
        live = owned(api, label, min(kill_at - FETCH, time.time() + 45), contract)
        if not live or live["actual_status"] != "running":
            raise RuntimeError("lost instance before dispatch")
        check_live(live, offer, horizon, limit)
        trace["provision_seconds"] = time.monotonic() - creating
        client.execute(stage, output / "paired.tgz", label, contract, kill_at, kill_at - FETCH, "gpu",
                       download=download)
        if binding.get("accept_update") and updates is not None:
            from warm import follow
            try:
                trace["followup"] = follow(updates, client, stage, output, label, binding, kill_at - FETCH,
                                           live=dict(live, provision_seconds=trace["provision_seconds"]))
            except Exception as exc:
                trace["followup"] = dict(status="BASE_PRESERVED", error=type(exc).__name__)
            print("FOLLOWUP", json.dumps(trace["followup"]), flush=True)
    finally:
        identity = release(api, label, kill_at + RESERVE, contract=contract,
                           discovery_until=time.time() + OBSERVE_LATE_CREATE)
        trace.update(contract=identity, absent_at=int(time.time()))
        atomic(output, "lease.json", trace)


def record_billing(api, output, label, recovered):
    # This runs only after release and cannot delay lease termination.
    path = output / "lease.json"
    if not path.is_file():
        return
    trace = json.loads(path.read_text())
    contract = trace.get("contract") or recovered
    if (trace.get("label") != label or type(contract) is not int or contract <= 0
            or recovered not in (None, contract)):
        return
    now = int(time.time())
    trace.update(contract=contract, billing_checked_at=now)
    trace.setdefault("absent_at", now)
    try:
        amount = posted_charge(api, label, contract, trace["start"], now, time.time() + 30)
    except (OSError, RuntimeError, ArithmeticError, ValueError, KeyError, TypeError, AttributeError):
        trace["billing"] = "UNAVAILABLE"
    else:
        trace["billing"] = "PENDING" if amount is None else "POSTED_TO_DATE"
        if amount is not None:
            trace["posted_usd"] = str(amount)
            trace["posted_over_reservation"] = amount > number(trace["reserved_usd"])
    atomic(output, "lease.json", trace)
    print("BILLING", label, trace["billing"], trace.get("posted_usd", "unknown"), flush=True)


def main(command):
    run = int(os.environ["GITHUB_RUN_ID"])
    revision = os.environ["GITHUB_SHA"]
    label = f"mgbfs-{run}-{revision[:12]}"
    if (os.environ["GITHUB_REPOSITORY"] != REPO or os.environ["GITHUB_RUN_ATTEMPT"] != "1"
            or os.environ["GITHUB_REF"] != "refs/heads/codex/prime-orders-delivery"
            or os.environ["GITHUB_EVENT_NAME"] != "push" or os.environ.get("AUTHORIZED") != "true"):
        raise RuntimeError("not an authorized launch")
    api = API(VAST, os.environ.pop("VAST_API_KEY"))
    gh = API(GITHUB, os.environ.pop("GH_TOKEN"))
    kill_at = int(os.environ["KILL_AT"])
    if command == "preflight":
        if owned(api, label, time.time() + 60):
            raise RuntimeError("duplicate run label")
    elif command == "watch":
        watch(api, gh, run, label, kill_at)
    elif command == "owner":
        request = json.loads(Path(os.environ.get("BFS_TICKET", ".github/vast-bfs.json")).read_text())
        failed = retry_exclusions(request, gh)
        guard_ready(gh, run, min(kill_at - PROVISION, time.time() + 300))
        root = Path(os.environ["RUNNER_TEMP"])
        with tempfile.TemporaryDirectory() as tmp:
            key = Path(tmp) / "id"
            subprocess.run(["ssh-keygen", "-q", "-N", "", "-t", "ed25519", "-f", str(key)], check=True)
            public = " ".join(key.with_suffix(".pub").read_text().split()[:2])
            provision(api, label, root / "bundle", root / "trial", kill_at,
                      number(os.environ["ALLOCATION"]), key, public,
                      request["expires"], failed_machines=failed,
                      authorized_limit=(number(request["allocation_usd"])
                                        if os.environ.get("BFS_TICKET") == ".github/bfs-portability.json"
                                        else MAX_RUN_USD),
                      updates=gh, download=lambda end: signed_input(gh, os.environ["INPUT_ARTIFACT"], end))
    elif command == "cleanup":
        # Backup for a killed controller. The independent watcher also
        # reconciles late visibility if the charge was not acknowledged.
        recovered = release(api, label, time.time() + RESERVE)
        record_billing(api, Path(os.environ["RUNNER_TEMP"]) / "trial", label, recovered)
    else:
        raise ValueError("unknown operation")


if __name__ == "__main__":
    main(sys.argv[1])
