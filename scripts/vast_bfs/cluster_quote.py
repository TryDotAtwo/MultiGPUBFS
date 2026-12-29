"""Read-only joint offer screen. No reservation, overlay or rental calls."""
from collections import defaultdict
from itertools import combinations
import json
import os
from pathlib import Path
import time

from provider import API, VAST, RESERVE, number, priced_offers
from architecture_support import NATIVE_ARCHITECTURES, PTX_ARCHITECTURES


class OfferInventory:
    def __init__(self, api):
        self.api = api

    def call(self, path, end, method, query):
        if path != "v0/bundles/" or method != "POST":
            raise ValueError("only offer search is supported")
        result = self.api.call(path, end, method, query)
        print("CLUSTER_FILTER", len(result["offers"]), sum(bool(r.get("cluster_id")) for r in result["offers"]))
        if not any(r.get("cluster_id") for r in result["offers"]):
            # Some API versions do not recognize null comparisons.
            result = self.api.call(path, end, method, dict(query, cluster_id={"gt": 0}))
            print("POSITIVE_IDS", len(result["offers"]), sum(bool(r.get("cluster_id")) for r in result["offers"]))
        if not any(r.get("cluster_id") for r in result["offers"]):
            # Do not let the cheapest unclustered hosts hide a feasible
            # pair. Even ignoring disk and traffic no member can exceed
            # the entire remaining budget by itself.
            broad = {k: v for k, v in query.items() if k != "cluster_id"}
            broad.update(order=[["cluster_id", "desc"], ["dph_total", "asc"]],
                         dph_total={"lte": float(budget * 3600 / horizon)})
            result = self.api.call(path, end, method, broad)
        rows = result["offers"]
        print("RAW", len(rows), "CLUSTER_IDS", sum(bool(r.get("cluster_id")) for r in rows),
              "DRIVER_API", sorted({str(r.get("cuda_max_good")) for r in rows}))
        return result


def pairs(offers):
    groups = defaultdict(dict)
    for price, row in offers:
        cluster = row.get("cluster_id")
        if not cluster:
            continue
        machines = groups[cluster]
        machine = row["machine_id"]
        if machine not in machines or price < machines[machine][0]:
            machines[machine] = price, row
    for machines in groups.values():
        for (a, left), (b, right) in combinations(machines.values(), 2):
            yield a + b, left, right


if __name__ == "__main__":
    request = json.loads(Path(".github/bfs-cluster-quote.json").read_text())
    budget = number(request["remaining_usd"])
    driver = request["linked_driver"]
    horizon = request["lease_seconds"] + RESERVE
    stand = dict(gpus=1, allow_subset=True, cubins=NATIVE_ARCHITECTURES,
                 ptx=PTX_ARCHITECTURES, jit_minimum=driver)
    api = API(VAST, os.environ.pop("VAST_API_KEY"))
    offers = priced_offers(OfferInventory(api), time.time() + 60, horizon, float("inf"),
                           driver, stand=stand, clustered=True)
    options = list(pairs(offers))
    print("SAMPLE", len(offers), "WITH_CLUSTER", sum(bool(o.get("cluster_id")) for _, o in offers),
          "DISTINCT_MACHINE_PAIRS", len(options), "WITHIN_BUDGET", sum(p <= budget for p, *_ in options))
    if options:
        price, a, b = min(options, key=lambda r: r[0])
        print("LOWEST_QUOTE", str(price), "GPU_COUNTS", a["num_gpus"], b["num_gpus"],
              "DRIVER", driver, "HORIZON", horizon)
