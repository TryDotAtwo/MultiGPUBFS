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
    starts = []
    for workflow in pages(gh, "workflows", "workflows", end):
        path = workflow["path"]
        print("WORKFLOW", path, flush=True)
        if "vast" not in path.lower():
            continue
        for run in pages(gh, f"workflows/{workflow['id']}/runs", "workflow_runs", end):
            label = f"mgbfs-{run['id']}-{run['head_sha'][:12]}"
            labels[label] = run["id"]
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
    print("Partial snapshot only. Keep reservations for unverified contracts.")


if __name__ == "__main__":
    main()
