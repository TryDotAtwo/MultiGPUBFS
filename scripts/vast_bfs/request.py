"""A paid request is a fresh, explicit change to the request file alone."""
import json
import os
from pathlib import Path
import subprocess
import time

from controller import LEASE_SECONDS, MAX_RUN_USD
from provider import API, VAST, REPO, inventory, number

REQUEST = ".github/vast-bfs.json"
BRANCH = "refs/heads/codex/prime-orders-delivery"


def authorize(event, env, changed, request):
    if changed != [REQUEST]:
        return None
    if (env["GITHUB_REPOSITORY"] != REPO or env["GITHUB_REF"] != BRANCH
            or env["GITHUB_EVENT_NAME"] != "push" or env["GITHUB_RUN_ATTEMPT"] != "1"
            or event.get("created") or event.get("deleted") or event.get("forced")
            or event.get("after") != env["GITHUB_SHA"] or env["GITHUB_ACTOR"] != REPO.split("/")[0]):
        raise ValueError("paid requests require a first, non-forced owner push on the delivery branch")
    if request.get("mode") != "paired":
        return None
    allocation = number(request["allocation_usd"])
    if (request.get("parent") != event["before"] or not 0 < allocation <= MAX_RUN_USD
            or request.get("before") != env["BEFORE_SHA"] or request.get("after") != env["AFTER_SHA"]
            or type(request.get("expires")) is not int or request["expires"] <= time.time()):
        raise ValueError("invalid or stale lease authorization")
    return allocation


def main():
    token = os.environ.pop("VAST_API_KEY", "")
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    revision = os.environ["GITHUB_SHA"]
    changed = []
    if not event.get("created") and not event.get("forced"):
        parent = subprocess.check_output(["git", "rev-parse", "HEAD^"], text=True).strip()
        if parent == event["before"]:
            changed = subprocess.check_output(["git", "diff", "--name-only", parent, revision],
                                              text=True).splitlines()
    request = json.loads(Path(REQUEST).read_text()) if changed == [REQUEST] else {}
    allocation = authorize(event, os.environ, changed, request)
    print("VAST_CONFIGURED", bool(token), "PAID_REQUEST", bool(allocation), "ACTOR", os.environ["GITHUB_ACTOR"])
    if token:
        # Exercise the authenticated, read-only route without reporting account data.
        list(inventory(API(VAST, token), time.time() + 60))
        print("VAST_INVENTORY_READ_OK")
    elif allocation is not None:
        raise RuntimeError("no Vast access in this repository")
    with open(os.environ["GITHUB_OUTPUT"], "a") as f:
        print("authorized=" + ("true" if allocation else "false"), file=f)
        print("allocation=" + str(allocation or 0), file=f)
        print("publish=" + str(os.getenv("HF_AVAILABLE") == "true").lower(), file=f)
        print("kill_at=" + str(int(time.time()) + LEASE_SECONDS), file=f)


if __name__ == "__main__":
    main()
