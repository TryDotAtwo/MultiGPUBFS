"""Vast lease operations. Only immutable run labels identify our resources."""
import base64
from decimal import Decimal
from email.utils import parsedate_to_datetime
import ipaddress
import json
from pathlib import Path
import re
import shlex
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, HTTPRedirectHandler, build_opener

VAST = "https://console.vast.ai/api/"
REPO = "TryDotAtwo/MultiGPUBFS"
GITHUB = "https://api.github.com/repos/" + REPO + "/actions/"
DISK_GB = 12
# The historical paired benchmark requested a particular physical stand.
# A portability request specifies its own size and installed image support.
PAIRED_STAND = {"name": "RTX 3060", "gpus": 2}
RESERVE = 300
TRANSFER_ALLOWANCE_GB = 2 * DISK_GB
POLL = 15


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def seconds(end):
    remaining = end - time.time()
    if remaining <= 0:
        raise TimeoutError("phase deadline")
    return remaining


def number(value):
    n = Decimal(str(value))
    if not n.is_finite() or n < 0:
        raise ValueError("missing or invalid price")
    return n


def retry_seconds(header):
    if header:
        try:
            return max(0, int(header))
        except ValueError:
            try:
                return max(0, parsedate_to_datetime(header).timestamp() - time.time())
            except (ValueError, TypeError, OverflowError):
                pass
    return 0


class API:
    def __init__(self, root, token, opener=None):
        if not token:
            raise RuntimeError("missing credentials for " + root)
        self.root, self.token = root, token
        self.opener = opener or build_opener(NoRedirect)
        self.inventory_retries = {}

    def call(self, path, end, method="GET", data=None):
        request = Request(self.root + path, method=method, headers={
            "Authorization": "Bearer " + self.token, "Content-Type": "application/json",
            "User-Agent": "MultiGPUBFS-Vast", "Accept": "application/json",
        }, data=json.dumps(data).encode() if data is not None else None)
        delay = 2
        while True:
            minimum = 0
            try:
                with self.opener.open(request, timeout=min(20, seconds(end))) as reply:
                    body = reply.read()
                    if method == "DELETE" and not body:
                        return {}
                    return json.loads(body)
            except HTTPError as e:
                if method == "DELETE" and e.code == 404:
                    return {}
                if method == "PUT" or e.code not in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"{method} {path.split('?')[0]} HTTP {e.code}") from None
                minimum = retry_seconds(e.headers.get("Retry-After"))
                reason = f"HTTP_{e.code}"
            except (URLError, OSError, json.JSONDecodeError) as error:
                # Never retry a charge after a lost reply. The owner and
                # independent guard recover by the original label.
                if method == "PUT":
                    raise RuntimeError("create response uncertain") from None
                reason = type(error).__name__
            wait = min(max(delay, minimum), seconds(end))
            if method == "GET" and path.split("?")[0] == "v1/instances/":
                stats = self.inventory_retries.setdefault(reason, dict(count=0, waited_s=0.0))
                stats["count"] += 1
                before = time.monotonic()
                time.sleep(wait)
                stats["waited_s"] += time.monotonic() - before
            else:
                time.sleep(wait)
            delay = min(60, delay * 2)


def inventory(api, end):
    after = None
    visited = set()
    while True:
        path = "v1/instances/"
        if after:
            path += "?" + urlencode({"after_token": after})
        response = api.call(path, end)
        if not isinstance(response.get("instances"), list) or response.get("success") is False:
            raise RuntimeError("incomplete provider inventory")
        yield from response["instances"]
        after = response.get("next_token")
        if not after:
            return
        if not isinstance(after, str) or after in visited:
            raise RuntimeError("invalid inventory cursor")
        visited.add(after)


def owned(api, label, end, contract=None):
    if not re.fullmatch(r"mgbfs-[0-9]+-[0-9a-f]{12}", label):
        raise ValueError("invalid run label")
    rows = []
    for item in inventory(api, end):
        if "id" not in item or "label" not in item:
            raise RuntimeError("inventory omits ownership fields")
        if contract is not None and item["id"] == contract and item["label"] != label:
            raise RuntimeError("lease label changed")
        if item["label"] == label:
            rows.append(item)
    if not rows:
        return None
    if len(rows) != 1 or type(rows[0].get("id")) is not int or rows[0]["id"] <= 0:
        raise RuntimeError("ambiguous contract identity")
    row = rows[0]
    if contract is not None and row["id"] != contract:
        raise RuntimeError("contract changed ownership")
    return row


def release(api, label, end, *, contract=None, discovery_until=0, pause=None):
    """Confirm disappearance, including lost creation replies and late visibility."""
    pause = pause or time.sleep
    sent = False
    while True:
        row = owned(api, label, end, contract)
        if row is None:
            if sent or time.time() >= discovery_until:
                print("ABSENT", label, contract, flush=True)
                return contract
        else:
            contract = row["id"]
            print("DESTROY", label, contract, flush=True)
            api.call(f"v0/instances/{contract}/", end, "DELETE")
            sent = True
        pause(min(POLL if not sent else 4, seconds(end)))


def posted_charge(api, label, contract, start, now, end):
    """Read only the aggregate for our contract. Never log or save other account rows."""
    day = start - start % 86400
    filters = {"day": {"gte": day, "lte": now}, "type": {"in": ["instance"]}}
    params = {"select_filters": json.dumps(filters), "format": "table"}
    seen, amount = set(), None
    while True:
        result = api.call("v0/charges/?" + urlencode(params), end)
        if result.get("success") is not True or not isinstance(result.get("results"), list):
            raise RuntimeError("invalid charge response")
        for row in result["results"]:
            if row.get("type") != "instance" or row.get("source") != f"instance-{contract}":
                continue
            if amount is not None or (row.get("metadata") or {}).get("label") not in (None, "", label):
                raise RuntimeError("ambiguous contract charge")
            # This parent already includes GPU, storage and network items.
            amount = number(row["amount"])
        cursor = result.get("next_token")
        if not cursor:
            return amount
        if not isinstance(cursor, str) or cursor in seen:
            raise RuntimeError("invalid charge cursor")
        seen.add(cursor)
        params["after_token"] = cursor


def cost(row, horizon):
    # dph_total can already include the default disk. Overcount the
    # requested disk for admission instead of subtracting the default.
    base = number(row["dph_total"])
    extra = DISK_GB * number(row["storage_cost"]) / (28 * 24)
    transfer = TRANSFER_ALLOWANCE_GB * (number(row["inet_down_cost"]) + number(row["inet_up_cost"]))
    if not base:
        raise ValueError("zero machine price")
    return (base + extra) * number(horizon) / 3600 + transfer


def shape(row, stand=None):
    stand = stand or PAIRED_STAND
    count = row.get("num_gpus")
    if type(count) is not int or count < stand["gpus"] or (
            count != stand["gpus"] and not stand.get("allow_subset")):
        return False
    if "name" in stand:
        return str(row.get("gpu_name")).replace("_", " ") == stand["name"].replace("_", " ")
    # The offer API reports compute_cap = 10 * the native SM identifier.
    # Do not guess a GPU's capabilities from its marketing name.
    cc = int(row.get("compute_cap", 0))
    if not cc or cc % 10:
        return False
    sm = cc // 10
    if stand.get("allowed_sm") and sm not in stand["allowed_sm"]:
        return False
    native = any(a <= sm and a // 10 == sm // 10 for a in stand["cubins"])
    jit = (any(a <= sm for a in stand["ptx"])
           and cuda_api_version(row["cuda_max_good"]) >= stand["jit_minimum"])
    return native or jit


def cuda_api_version(value):
    # Offers encode major.minor, the native index uses CUDA's integer API version.
    major, _, minor = str(value).partition(".")
    if not major.isdecimal() or (minor and not minor.isdecimal()) or int(minor or 0) >= 100:
        raise ValueError("invalid CUDA offer version")
    return int(major) * 1000 + int(minor or 0) * 10


def priced_offers(api, end, horizon, limit, minimum_driver, *, failed_machines=(), stand=None, clustered=False):
    if type(minimum_driver) is not int or minimum_driver <= 0:
        raise ValueError("missing package driver requirement")
    stand = stand or PAIRED_STAND
    query = {"type": "on-demand", "verified": {"eq": True}, "rentable": {"eq": True},
             "rented": {"eq": False}, "num_gpus": {("gte" if stand.get("allow_subset") else "eq"): stand["gpus"]}, "cuda_max_good": {"gte": minimum_driver // 1000},
             "direct_port_count": {"gte": 1}, "disk_space": {"gte": DISK_GB},
             "allocated_storage": DISK_GB, "duration": {"gte": horizon},
             "order": [["dph_total", "asc"]], "limit": 100}
    if "name" in stand:
        query["gpu_name"] = {"in": [stand["name"], stand["name"].replace(" ", "_")]}
    elif stand.get("allowed_sm"):
        query["compute_cap"] = {"in": [cc * 10 for cc in stand["allowed_sm"]]}
    if clustered:
        query["cluster_id"] = {"neq": None}
    offers = api.call("v0/bundles/", end, "POST", query)["offers"]
    admitted = []
    for row in offers:
        try:
            if (not shape(row, stand) or row.get("verification", row.get("verified")) not in ("verified", True)
                    or row.get("rented") or row.get("is_bid") or cuda_api_version(row["cuda_max_good"]) < minimum_driver
                    or not row.get("rentable") or row["direct_port_count"] < 1
                    or row["disk_space"] < DISK_GB or row["duration"] < horizon
                    or row.get("cpu_arch", "amd64") not in ("x86_64", "amd64")
                    or type(row["id"]) is not int or row["id"] <= 0
                    or type(row["machine_id"]) is not int or row["machine_id"] <= 0
                    or row["machine_id"] in failed_machines
                    or row["id"] in stand.get("rejected_offers", ())):
                continue
            quoted = cost(row, horizon)
            if quoted <= limit:
                admitted.append((quoted, row))
        except (KeyError, ValueError, ArithmeticError, TypeError):
            continue
    return admitted


def choose(api, end, horizon, limit, minimum_driver, *, failed_machines=(), stand=None):
    admitted = priced_offers(api, end, horizon, limit, minimum_driver,
                             failed_machines=failed_machines, stand=stand)
    if not admitted:
        raise RuntimeError("no eligible offer in this lease budget")
    return min(admitted, key=lambda pair: pair[0])


def endpoint(row):
    host = ipaddress.ip_address(row["public_ipaddr"])
    mapping = row["ports"]["22/tcp"]
    port = int(mapping[0]["HostPort"])
    if not host.is_global or host.is_multicast or host.version != 4 or not 1 <= port <= 65535:
        raise ValueError("invalid direct SSH endpoint")
    return str(host), port


def launch_body(image, label, public, kill_at):
    if not re.fullmatch(r"python@sha256:[a-f0-9]{64}", image):
        raise ValueError("unbound image")
    if not re.fullmatch(r"ssh-ed25519 [A-Za-z0-9+/=]+", public):
        raise ValueError("invalid ephemeral key")
    timer = Path(__file__).with_name("timer.py").read_bytes()
    loader = "import base64;exec(base64.b64decode(" + repr(base64.b64encode(timer)) + "))"
    start = (
        # The controller uses non-interactive SSH, including binary streams.
        # Vast's auto-tmux otherwise consumes the command before Python runs.
        "set -eu\numask 077\n: > /root/.no_auto_tmux\nmkdir -p /root/.ssh\n"
        "printf '\\n%s\\n' " + shlex.quote(public) + " >>/root/.ssh/authorized_keys\n"
        "nohup /usr/local/bin/python3 -c " + shlex.quote(loader) + " " + str(int(kill_at))
        + " </dev/null >/tmp/mgbfs-timer.log 2>&1 &\n"
    )
    return dict(client_id="me", image=image, disk=DISK_GB, label=label,
                runtype="ssh_direct", target_state="running", cancel_unavail=True,
                onstart=start, env="-e NVIDIA_DRIVER_CAPABILITIES=compute,utility")
