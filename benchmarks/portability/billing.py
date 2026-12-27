"""Read only this project's leases and cumulative posted instance charges."""
import json
from os import environ
from pathlib import Path
import re
import sys
import time
from urllib.parse import urlencode

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/vast_bfs"))
from provider import API, VAST, inventory, number, choose


def project(label):
    return re.fullmatch(r"mgbfs-[0-9]+-[0-9a-f]{12}", label or "")


def main():
    now = int(time.time())
    end = now + 180
    api = API(VAST, environ.pop("VAST_API_KEY"))
    live = [r for r in inventory(api, end) if project(r.get("label"))]
    print("LIVE_PROJECT", len(live), now, flush=True)
    for row in live:
        details = {k: row.get(k) for k in ("num_gpus", "compute_cap", "gpu_util", "gpu_ram",
                   "gpu_temp", "disk_usage", "duration", "dph_total")
                   if type(row.get(k)) in (float, int)}
        for k in ("gpu_name", "actual_status"):
            if re.fullmatch(r"[a-zA-Z0-9 ._+-]+", str(row.get(k))):
                details[k] = row[k]
        print("ACTIVE", row["label"], json.dumps(details), flush=True)
    params = {"select_filters": json.dumps({"day": {"gte": 1798070400, "lte": now},
              "type": {"in": ["instance"]}}), "format": "table"}
    counts = {}
    while True:
        data = api.call("v0/charges/?" + urlencode(params), end)
        if data.get("success") is not True:
            raise ValueError("no billing result")
        for row in data["results"]:
            label = (row.get("metadata") or {}).get("label")
            if project(label) and row.get("type") == "instance":
                counts[label] = counts.get(label, 0) + number(row["amount"])
        if not data.get("next_token"):
            break
        params["after_token"] = data["next_token"]
    print("POSTED_PROJECT", len(counts), str(sum(counts.values())))
    with open(".github/bfs-ledger.json") as f:
        request = json.load(f)
    for label in request["labels"]:
        if project(label):
            print("POSTED_BY_LABEL", label, str(counts.get(label, "NOT_YET_LISTED")))

    if "contrast" in request:
        from provider import RESERVE, cuda_api_version
        from decimal import Decimal

        # Read-only quotes for a driver/worker failure. Report capabilities
        # and the all-in quote only, with no seller or machine identifiers.
        contrast = request["contrast"]
        slots = contrast["workers"]
        lease = contrast["lease_seconds"]
        if not all(type(n) is int and n > 0 for n in (slots, lease)):
            raise ValueError("bad deployment contrast")
        index = json.loads(Path("multigpubfs/native_assets.json").read_text())
        linked = index["components"][index["production"]["universal"]]["build"]
        version = linked["cuda_toolkit"].split(".")
        api_floor = cuda_api_version(".".join(version[:2]))
        stand = dict(gpus=slots, cubins=linked["architectures"], ptx=linked["ptx_architectures"],
                     jit_minimum=api_floor)
        try:
            amount, offer = choose(api, end, lease + RESERVE, Decimal("Infinity"), api_floor, stand=stand)
        except RuntimeError as error:
            if str(error) != "no eligible offer in this lease budget":
                raise
            print("QUOTE_NONE", slots, api_floor)
        else:
            print("QUOTE", slots, api_floor, int(offer["compute_cap"]), cuda_api_version(offer["cuda_max_good"]), str(amount))


if __name__ == "__main__":
    main()
