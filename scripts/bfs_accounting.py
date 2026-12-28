"""GET-only snapshot. Unmatched leases are never treated as free."""
from datetime import datetime
from decimal import Decimal
import json
import os
import time
from urllib.parse import urlencode

from vast_bfs.provider import API, GITHUB, VAST, number


def pages(gh, path, field, end):
    page = 1
    while True:
        rows = gh.call(f"{path}?per_page=100&page={page}", end)[field]
        yield from rows
        if len(rows) < 100:
            return
        page += 1


def main():
    end = time.time() + 540  # leave one minute of the job for reporting
    gh = API(GITHUB, os.environ.pop("GH_TOKEN"))
    vast = API(VAST, os.environ.pop("VAST_API_KEY"))
    labels = {}
    paths = {}
    starts = []
    for workflow in pages(gh, "workflows", "workflows", end):
        path = workflow["path"]
        if "vast" not in path.lower():
            continue
        for run in pages(gh, f"workflows/{workflow['id']}/runs", "workflow_runs", end):
            label = f"mgbfs-{run['id']}-{run['head_sha'][:12]}"
            labels[label] = run["id"]
            paths[run["id"]] = path
            starts.append(int(datetime.fromisoformat(run["created_at"].replace("Z", "+00:00")).timestamp()))
    print("CONTROLLER_RUNS", len(labels), flush=True)
    if not starts:
        raise RuntimeError("No controller history")
    filters = {"day": {"gte": min(starts) // 86400 * 86400, "lte": int(time.time())},
               "type": {"in": ["instance"]}}
    params = {"select_filters": json.dumps(filters), "format": "table"}
    cursors, seen = set(), set()
    totals = {}
    while True:
        result = vast.call("v0/charges/?" + urlencode(params), end)
        if result.get("success") is not True or not isinstance(result.get("results"), list):
            raise RuntimeError("Invalid charge response")
        for row in result["results"]:
            label = (row.get("metadata") or {}).get("label")
            if row.get("type") != "instance" or label not in labels:
                continue
            key = (label, row["source"], row.get("day"))
            if key in seen:
                raise RuntimeError("Duplicate parent charge")
            seen.add(key)
            run = labels[label]
            totals[run] = totals.get(run, Decimal(0)) + number(row["amount"])
        cursor = result.get("next_token")
        if not cursor:
            break
        if not isinstance(cursor, str) or cursor in cursors:
            raise RuntimeError("Invalid charge cursor")
        cursors.add(cursor)
        params["after_token"] = cursor
    for run, amount in sorted(totals.items()):
        print("POSTED", run, amount)
    print("MATCHED_RUNS", len(totals), "POSTED_TO_DATE_USD", sum(totals.values()))
    from collections import Counter
    counts = Counter()
    for run in sorted(set(paths) - totals.keys()):
        jobs = []
        # Inspect every attempt, including jobs superseded by reruns.
        page = 1
        while True:
            batch = gh.call(f"runs/{run}/jobs?filter=all&per_page=100&page={page}", end)["jobs"]
            jobs.extend(batch)
            if len(batch) < 100:
                break
            page += 1
        owners = [j for j in jobs if j["name"] == "owner"]
        state = "UNKNOWN"
        if owners and all(j["conclusion"] == "skipped" for j in owners):
            state = "OWNER_SKIPPED"
        elif owners:
            steps = [(j["id"], step["conclusion"]) for j in owners
                     for step in j.get("steps", []) if "owner-scoped lease" in step["name"]]
            if steps and all(result == "skipped" for _, result in steps) and len(steps) == len(owners):
                state = "LEASE_SKIPPED"
            else:
                state = "REVIEW"
                print("OWNER_JOBS", run, [(j["id"], j["conclusion"]) for j in owners], steps)
        if state == "UNKNOWN":
            print("OTHER", run, paths[run], [(j["name"], j["conclusion"]) for j in jobs])
        counts[state] += 1
    print("UNMATCHED", dict(counts))
    print("Partial snapshot only. Keep reservations for unverified contracts.")


if __name__ == "__main__":
    main()
