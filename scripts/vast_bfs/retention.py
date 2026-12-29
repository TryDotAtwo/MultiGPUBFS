"""Price waiting only for an identified, compatible build on this lease."""
from datetime import datetime
import json
import math
import os
import subprocess
import tarfile
import time

from provider import DISK_GB, POLL, REPO, seconds


def decide(history, age, window, cold, hourly, disk):
    """Conditional Bayesian bootstrap over completed update workflow durations.

    Each compatible past run contributes one atom. Condition on still being
    active at age. Keep failed or cancelled outcomes, including their wall.
    The latest surviving episode is a sensitivity check, not a veto.
    Conditioning on survival already removes all incompatible durations.
    """
    episodes = [(duration - age, ok) for duration, ok in history if duration > age]
    if not episodes or min(cold, hourly, window) <= 0:
        return dict(action="release", reason="NO_SUPPORTED_WAIT", break_even_seconds=cold)
    # A build is only observed at controller polls. No benefit accrues for
    # completion after the last usable deadline or after cancellation.
    rows = [(math.ceil(delay / POLL) * POLL, ok) for delay, ok in episodes]
    best = dict(action="release", net_seconds=0., break_even_seconds=cold)
    for cap in sorted({d for d, ok in rows if ok and d <= window and d < cold}):
        models = []
        for sample in (rows, rows[-1:]):
            wait = sum(min(cap, d) for d, _ in sample) / len(sample)
            ready = sum(ok and d <= cap for d, ok in sample) / len(sample)
            # A released host pays for rebuilding only if work materializes.
            # A stopped host still owes storage. Without comparable restart
            # evidence report both instant recovery and no GPU on return.
            release = ready * cold
            models.append(dict(ready=ready, idle_seconds=wait,
                release_setup_seconds=release, idle_usd=hourly * wait / 3600,
                release_setup_usd=hourly * release / 3600,
                stop_storage_usd=disk * wait / 3600,
                stop_net_usd_before_restart_cost=[-disk * wait / 3600, (hourly * release - disk * wait) / 3600],
                net_seconds=release - wait))
        net = models[0]["net_seconds"]
        if net > best["net_seconds"]:
            best = dict(action="keep", net_seconds=net, wait_limit=cap, models=models,
                        stop="UNIDENTIFIED_RESTART_AVAILABILITY", support=len(rows))
    return best


def timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def pipeline(builds, updates, elapsed):
    """Predict residual build then restore. Failed builds never start restore.

    Use the empirical product conditional on the build still running. Repeat
    failure atoms to preserve their mass. The last pair is the recency model.
    """
    return [(duration - elapsed + (wall if built else 0), built and restored)
            for duration, built in builds if duration > elapsed
            for wall, restored in updates]


def pending(gh, binding, end):
    branch = os.environ["GITHUB_REF_NAME"]
    lease = int(os.environ["GITHUB_RUN_ID"])
    runs = gh.call("workflows/check-bfs-wheel-reuse.yml/runs?event=push&branch=" + branch, end)
    history, active = [], []
    for row in sorted(runs["workflow_runs"], key=lambda r: r["created_at"]):
        if (row["head_repository"]["full_name"] != REPO or row["actor"]["login"] != REPO.split("/")[0]
                or row["head_branch"] != branch or row["event"] != "push"):
            continue
        start = timestamp(row["created_at"])
        if row["status"] == "completed":
            # Never include a build wait twice in the restore distribution.
            if row.get("display_title") == "BFS pending package":
                continue
            history.append((timestamp(row["updated_at"]) - start, row["conclusion"] == "success"))
        else:
            active.append((row["id"], start, row["head_sha"], row.get("display_title")))
    for run, start, revision, title in reversed(active):
        raw = subprocess.check_output(
            ["gh", "api", f"repos/{REPO}/contents/.github/bfs-wheel-reuse.json?ref={revision}",
             "-H", "Accept: application/vnd.github.raw+json"], timeout=seconds(end),
            env=dict(os.environ, GH_TOKEN=gh.token))
        ticket = json.loads(raw)
        if (ticket.get("lease_run") == lease and ticket["source"] == binding["source"]
                and ticket["gpus"] == binding["stand"]["gpus"]
                and ticket.get("auto_count", False) == binding["auto_count"]
                and ticket["cases"][:len(binding["cases"])] == binding["cases"]):
            count = len(ticket["cases"]) - len(binding["cases"])
            if title != "BFS pending package":
                return run, start, history, count
            target = ticket["next_revision"]
            package = target["package_run"]
            if type(package) is not int or package <= 0:
                return None
            current = gh.call(f"runs/{package}", end)
            if (current["path"] != ".github/workflows/package-native.yml"
                    or current["head_sha"] != target["source"]
                    or current["head_repository"]["full_name"] != REPO):
                return None
            if current["status"] == "completed":
                if current["conclusion"] != "success":
                    return None
                return run, max(start, timestamp(current["updated_at"])), history, count
            prior = gh.call("workflows/package-native.yml/runs?branch=" + branch
                            + "&event=push&status=completed&per_page=100", end)
            builds = [(timestamp(r["updated_at"]) - timestamp(r["created_at"]),
                       r["conclusion"] == "success")
                      for r in sorted(prior["workflow_runs"], key=lambda r: r["created_at"])
                      if r["conclusion"] != "skipped" and r["head_repository"]["full_name"] == REPO
                      and r["head_commit"] and r["head_commit"]["message"].startswith("[package-native] ")]
            now = time.time()
            return run, now, pipeline(builds, history, now - timestamp(current["created_at"])), count
    return None


def wait_ready(gh, binding, output, live, end):
    job = pending(gh, binding, end - binding["seconds"])
    if not job:
        return False
    run, start, history, count = job
    if count <= 0:
        return False
    with tarfile.open(output / "paired.tgz", "r:gz") as archive:
        hardware = json.load(archive.extractfile("hardware.json"))
    # Disjoint clocks. Updating the wheel also requires pip and a delta
    # transfer. Do not credit the old wheel install or assume SSH savings.
    setup = [float(live["provision_seconds"]), float(hardware["dependency_seconds"]),
             float(hardware["input_seconds"])]
    if not all(math.isfinite(x) and x >= 0 for x in setup):
        return False
    provision, dependencies, transfer = setup
    cold = provision + dependencies
    print("LEASE_SETUP", json.dumps(dict(provision=provision, dependencies=dependencies,
          input_seconds=transfer, gross_credit_range=[cold, cold + transfer])), flush=True)
    disk = DISK_GB * float(live["storage_cost"]) / (28 * 24)
    hourly = float(live["dph_total"]) + disk
    if not all(math.isfinite(x) and x >= 0 for x in (disk, hourly, cold)):
        return False
    latest = end - count * binding["seconds"]
    # Only the contract deadline and the remaining jobs constrain the
    # horizon. The cold setup credit prices FUTURE wait at every poll.
    # A phase change can justify further waiting after a long build.
    while time.time() < latest:
        now = time.time()
        choice = decide(history, now-start, latest-now, cold, hourly, disk)
        print("LEASE_DECISION", run, json.dumps(choice), flush=True)
        if choice["action"] != "keep":
            return False
        time.sleep(min(POLL, seconds(latest)))
        row = gh.call(f"runs/{run}", latest)
        if row["status"] == "completed":
            return row["conclusion"] == "success"
        # Recondition on observed package state. A still-running build rules
        # out episodes that would already have moved on to reconstruction.
        refresh = pending(gh, binding, latest)
        if not refresh or refresh[0] != run:
            return gh.call(f"runs/{run}", latest)["conclusion"] == "success"
        _, start, history, refreshed_count = refresh
        if refreshed_count != count:
            return False
    return False
