"""Optional device-wide NVML sampling in CUDA-visible rank order."""

from contextlib import contextmanager
import ctypes as ct
import os
import threading


_VISIBILITY = ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "NVIDIA_VISIBLE_DEVICES")
_NVML_NOT_SUPPORTED = 3


def physical_work_identity(graph_digest, report, *, save_all_states=False):
    """Bind a physical sample to the actual request and returned committed work."""
    sizes = report.get("layer_sizes")
    if (not isinstance(graph_digest, str) or not graph_digest
            or report.get("status") not in ("COMPLETE", "INCOMPLETE")
            or not isinstance(report.get("reason"), str) or not report["reason"]
            or not isinstance(sizes, (list, tuple)) or not sizes
            or any(type(size) is not int or size < 1 for size in sizes)):
        return None
    return dict(graph_digest=graph_digest, status=report["status"], reason=report["reason"],
                layer_sizes=list(sizes), result_contract="STATE_ARCHIVE" if save_all_states else "LAYER_COUNTS")


class _NvmlMemory(ct.Structure):
    _fields_ = [("total", ct.c_ulonglong), ("free", ct.c_ulonglong), ("used", ct.c_ulonglong)]


def _call(library, name, *arguments):
    status = getattr(library, name)(*arguments)
    if status:
        raise RuntimeError(f"{name} returned driver status {status}")


def _pci_id(value):
    domain, location = value.strip().lower().split(":", 1)
    return f"{int(domain, 16):04x}:{location}"


def _cuda_device_pci(driver, ordinal):
    device = ct.c_int()
    pci = ct.create_string_buffer(32)
    _call(driver, "cuDeviceGet", ct.byref(device), ordinal)
    _call(driver, "cuDeviceGetPCIBusId", pci, len(pci), device)
    return device, _pci_id(pci.value.decode("ascii"))


def _shutdown(nvml, result):
    try:
        _call(nvml, "nvmlShutdown")
    except (AttributeError, OSError, RuntimeError) as error:
        result.setdefault("error", str(error))


def _physical_handles(nvml, pci_ids):
    handles = []
    for pci in pci_ids:
        device = ct.c_void_p()
        _call(nvml, "nvmlDeviceGetHandleByPciBusId_v2", ct.c_char_p(pci.encode("ascii")), ct.byref(device))
        current, pending = ct.c_uint(), ct.c_uint()
        status = nvml.nvmlDeviceGetMigMode(device, ct.byref(current), ct.byref(pending))
        if status not in (0, _NVML_NOT_SUPPORTED) or current.value:
            raise RuntimeError("no physical memory sample for an enabled or indeterminate MIG mode")
        handles.append(device)
    handle_ids = {handle.value for handle in handles}
    if None in handle_ids or len(handle_ids) != len(pci_ids):
        raise RuntimeError("CUDA devices must resolve to distinct physical NVML handles")

    return handles


def _visible_free_bytes(available, env, discovery=None):
    """Bind live free memory and optional peer discovery to the same CUDA ordinals."""
    if (any(env.get(k) != os.environ.get(k) for k in _VISIBILITY)
            or os.environ.get("NVML_MPS_DEVICE_ENUMERATION") == "1"):
        return None
    driver = ct.CDLL("libcuda.so.1")
    _call(driver, "cuInit", 0)
    count = ct.c_int()
    _call(driver, "cuDeviceGetCount", ct.byref(count))
    if available is None:
        available = count.value
    if count.value != available or available <= 0:
        return None
    pci_ids, devices = [], []
    for ordinal in range(available):
        device, pci = _cuda_device_pci(driver, ordinal)
        major, minor = ct.c_int(), ct.c_int()
        _call(driver, "cuDeviceComputeCapability", ct.byref(major), ct.byref(minor), device)
        if major.value <= 0:
            return None
        devices.append(device)
        pci_ids.append(pci)
    if len(set(pci_ids)) != available:
        return None
    nvml = ct.CDLL("libnvidia-ml.so.1")
    _call(nvml, "nvmlInit_v2")
    try:
        free = []
        for handle in _physical_handles(nvml, pci_ids):
            info = _NvmlMemory()
            _call(nvml, "nvmlDeviceGetMemoryInfo", handle, ct.byref(info))
            if not info.total or info.free > info.total or info.used > info.total - info.free:
                return None
            free.append(info.free)
        if discovery is not None:
            discovery.update(driver=driver, devices=devices)
        return tuple(free)
    finally:
        _call(nvml, "nvmlShutdown")


def _placement_score(free, group, edges):
    # The capacity floor is fixed across all surviving pools. Compare
    # directed reachability, then remaining headroom, then CUDA order.
    links = sum(edges[i, j] for i in group for j in group if i != j) if edges else 0
    return links, sorted(free[i] for i in group), tuple(-i for i in group)


def _peer_subset(free, requested, pools, baseline, driver, devices):
    """Compare every viable image pool under one directed peer snapshot.

    No cross-pool link is needed unless both endpoints can run the same
    image. Cache overlap by ordered pair. No peer access is enabled.
    """
    edges = {}
    for eligible in pools:
        for i in eligible:
            for j in eligible:
                if i == j or (i, j) in edges:
                    continue
                access = ct.c_int()
                _call(driver, "cuDeviceCanAccessPeer", ct.byref(access), devices[i], devices[j])
                if access.value not in (0, 1):
                    return baseline
                edges[i, j] = access.value
    if len(set(edges.values())) == 1:
        return baseline

    choices = [baseline]
    for pool in pools:
        if len(pool) == requested:
            choices.append(pool)
        else:
            choices.append(_connected_placement(free, requested, pool, edges))
    return max(choices, key=lambda group: _placement_score(free, group, edges))


def _connected_placement(free, requested, pool, edges):
    """Combine peer components without assuming that connectivity is speed.

    There are no direct edges in either direction between components.
    Their directed link counts add. The sorted memory and ordinal tie
    breaks are preserved by merging the same suffix into equal-size sets.
    Thus a single best prefix per cardinality suffices for the merge.
    Within an irregular component the seeded proposals remain approximate.
    """
    def score(group):
        return _placement_score(free, group, edges)

    unseen = set(pool)
    best = {0: ()}
    while unseen:
        pending = [unseen.pop()]
        component = []
        while pending:
            i = pending.pop()
            component.append(i)
            neighbors = {j for j in unseen if edges[i, j] or edges[j, i]}
            unseen.difference_update(neighbors)
            pending.extend(neighbors)

        # Every decomposition of the requested count must satisfy both
        # the residual pool size and the number of already available GPUs.
        low = max(0, requested - len(pool) + len(component))
        high = min(requested, len(component))
        local = {0: ()} if not low else {}
        weights = {edges[i, j] + edges[j, i] for i in component for j in component if i < j}
        if len(weights) <= 1:
            # All subsets of a given size have the same directed count.
            order = sorted(component, key=lambda i: (-free[i], i))
            for n in range(max(1, low), high + 1):
                local[n] = tuple(sorted(order[:n]))
        else:
            for seed in component:
                group = []
                connected = dict.fromkeys(component, 0)
                i = seed
                while True:
                    group.append(i)
                    n = len(group)
                    if n >= low:
                        proposal = tuple(sorted(group))
                        if n not in local or score(proposal) > score(local[n]):
                            local[n] = proposal
                    if n == high:
                        break
                    del connected[i]
                    for j in connected:
                        connected[j] += edges[i, j] + edges[j, i]
                    i = max(connected, key=lambda j: (connected[j], free[j], -j))
        merged = {}
        for used, prefix in best.items():
            for count, suffix in local.items():
                total = used + count
                if total <= requested <= total + len(unseen):
                    candidate = tuple(sorted(prefix + suffix))
                    if total not in merged or score(candidate) > score(merged[total]):
                        merged[total] = candidate
        best = merged
    return best[requested]


def _arena_edges(peers, driver, devices):
    edges = {}
    for i in peers:
        for j in peers:
            if i == j:
                continue
            access = ct.c_int()
            _call(driver, "cuDeviceCanAccessPeer", ct.byref(access), devices[i], devices[j])
            if access.value not in (0, 1):
                return None
            edges[i, j] = access.value
    return edges


def discover_arena_peers(current, env, deadline):
    """Read directed access once, without opening a CUDA context in the caller."""
    from .process_control import ProfileBudgetExpired, profile_budget
    import subprocess

    if any(env.get(k) != os.environ.get(k) for k in _VISIBILITY):
        return None
    try:
        with profile_budget(deadline):
            return discover_subset(len(current), dict(arena_peers=current))
    except (ProfileBudgetExpired, subprocess.TimeoutExpired, OSError, ValueError):
        return None


def _arena_peer_group(free, current, required, driver, devices):
    """Propose a peer-connected alternative, without assuming its speed.

    The per-rank budgets include the existing context and reserve. A
    matching exists iff sorted requirements fit sorted capacities.
    Query directed reachability once, including the incumbent, and
    retain its rank order unless a different set improves connectivity.
    """
    current = tuple(current)
    world = len(current)
    if (world < 2 or len(free) <= world or len(required) != world
            or not set(current) <= set(range(len(free))) or min(required) <= 0):
        return None
    pool = tuple(i for i, n in enumerate(free) if n >= min(required))
    if len(pool) < world or not set(pool).difference(current):
        return None
    # Keep the seed available even if free memory changed during planning.
    peers = tuple(sorted(set(pool).union(current)))
    edges = _arena_edges(peers, driver, devices)
    if edges is None:
        return None
    incumbent = _placement_score(free, current, edges)[0]
    if incumbent == world * (world - 1):
        return None
    # A topology optimum on the broadest pool may fail a large owner's
    # constraint. Also consider each stricter capacity breakpoint.
    choices = []
    for floor in sorted(set(required)):
        eligible = tuple(i for i in pool if free[i] >= floor)
        if len(eligible) < world:
            break
        group = _connected_placement(free, world, eligible, edges)
        score = _placement_score(free, group, edges)
        if score[0] <= incumbent:
            continue
        assignment = [None] * world
        for rank, device in zip(sorted(range(world), key=required.__getitem__),
                                sorted(group, key=free.__getitem__)):
            if free[device] < required[rank]:
                break
            assignment[rank] = device
        else:
            choices.append((score, tuple(assignment)))
    return max(choices)[1] if choices else None


def _arena_exchanges(free, current, required, discovery):
    """Keep a topology proposal and all feasible single-device exchanges.

    An exchange is a controlled change of membership. Keep ranks stable
    when possible. Otherwise sorted matching is complete for scalar capacities.
    Peer access is not a lower bound on the time of an exact traversal.
    """
    current = tuple(current)
    if (not current or len(required) != len(current) or min(required) <= 0
            or not set(current) <= set(range(len(free)))):
        return ()
    options = {}
    if discovery and len(current) > 1:
        try:
            peer = _arena_peer_group(free, current, required, **discovery)
        except (AttributeError, OSError, RuntimeError, ValueError):
            peer = None
        if peer:
            options[peer] = None
    ranks = sorted(range(len(current)), key=required.__getitem__)
    for incoming, capacity in enumerate(free):
        if incoming in current or capacity < required[ranks[0]]:
            continue
        for rank in ranks:
            group = list(current)
            group[rank] = incoming
            if any(free[d] < n for d, n in zip(group, required)):
                ordered = sorted(group, key=free.__getitem__)
                if any(free[d] < required[r] for r, d in zip(ranks, ordered)):
                    continue
                for r, d in zip(ranks, ordered):
                    group[r] = d
            options[tuple(group)] = None
    return tuple(options)


def capacity_subset(available, requested, env, groups=None):
    """Maximize minimum free memory, then seek direct peer paths.

    The session verifies the proposed subset against the installed
    runtime before pinning it, including heterogeneous architectures.
    """
    discovery = {}
    try:
        free = _visible_free_bytes(available, env, discovery)
    except (AttributeError, OSError, RuntimeError, ValueError):
        return None
    if available is None and free:
        available = len(free)
    if not free or len(free) != available or not 1 <= requested <= available:
        return None
    if isinstance(groups, dict) and "arena_peers" in groups:
        peers = groups["arena_peers"]
        if (not discovery or len(peers) != requested or len(set(peers)) != requested
                or any(type(d) is not int or not 0 <= d < available for d in peers)):
            return None
        try:
            edges = _arena_edges(peers, **discovery)
        except (AttributeError, OSError, RuntimeError, ValueError):
            return None
        return list(edges.values()) if edges else None
    if isinstance(groups, dict) and "arena_demands" in groups:
        if len(groups["current"]) != requested:
            return None
        return _arena_exchanges(free, groups["current"], groups["arena_demands"], discovery)
    if isinstance(groups, dict) and "arena_bytes" in groups:
        if not discovery or len(groups["current"]) != requested:
            return None
        try:
            return _arena_peer_group(free, groups["current"], groups["arena_bytes"], **discovery)
        except (AttributeError, OSError, RuntimeError, ValueError):
            return None
    pools = groups if groups is not None else (range(available),)
    ranked = []
    for pool in pools:
        if any(type(i) is not int or i not in range(available) for i in pool):
            continue
        order = sorted(set(pool), key=lambda i: (-free[i], i))
        if len(order) >= requested:
            ranked.append(order)
    if not ranked:
        return None
    floor = max(free[order[requested - 1]] for order in ranked)
    eligible = set()
    choices = []
    for order in ranked:
        if free[order[requested - 1]] == floor:
            eligible.add(tuple(sorted(i for i in order if free[i] >= floor)))
            choices.append(tuple(sorted(order[:requested])))
    baseline = max(choices, key=lambda group: _placement_score(free, group, None))
    if requested == 1 or not discovery or eligible == {baseline}:
        return baseline
    try:
        return _peer_subset(free, requested, sorted(eligible), baseline, **discovery)
    except (AttributeError, OSError, RuntimeError, ValueError):
        # Never compare a partially observed pool with a fully observed one.
        return baseline


def _start_sampling(pci_ids, interval):
    nvml = ct.CDLL("libnvidia-ml.so.1")
    _call(nvml, "nvmlInit_v2")
    result = {}
    try:
        handles = _physical_handles(nvml, pci_ids)

        def read():
            used = []
            for handle in handles:
                info = _NvmlMemory()
                _call(nvml, "nvmlDeviceGetMemoryInfo", handle, ct.byref(info))
                used.append(info.used)
            return used

        result.update(
            scope="device-wide NVML used bytes, including the pressure holder and CUDA contexts",
            pci_bus_ids_by_rank=list(pci_ids), sample_interval_seconds=interval, samples=0,
            baseline_bytes_by_rank=read(), peak_bytes_by_rank=[0] * len(handles), peak_sum_bytes_in_one_poll=0,
        )
        stop = threading.Event()

        def sample():
            try:
                while not stop.wait(interval):
                    used = read()
                    if stop.is_set():
                        break
                    result["samples"] += 1
                    result["peak_bytes_by_rank"] = [max(a, b) for a, b in zip(result["peak_bytes_by_rank"], used)]
                    result["peak_sum_bytes_in_one_poll"] = max(result["peak_sum_bytes_in_one_poll"], sum(used))
            except (AttributeError, OSError, RuntimeError) as error:
                result.setdefault("error", str(error))
            finally:
                _shutdown(nvml, result)

        worker = threading.Thread(target=sample, name="mgbfs-memory-sampling", daemon=True)
        worker.start()
    except BaseException:
        _shutdown(nvml, result)
        raise
    return result, stop, worker


@contextmanager
def _sample_physical_peak(pci_ids, *, interval):
    if not pci_ids or len(set(pci_ids)) != len(pci_ids) or os.environ.get("NVML_MPS_DEVICE_ENUMERATION") == "1":
        yield {}
        return
    try:
        result, stop, worker = _start_sampling(pci_ids, interval)
    except (AttributeError, OSError, RuntimeError, ValueError):
        yield {}
        return
    try:
        yield result
    finally:
        stop.set()
        worker.join(timeout=0.1)
        if worker.is_alive():
            result["error"] = "NVML memory sampler did not stop promptly"


@contextmanager
def sample_local_peak(devices, env, *, interval=0.01):
    """Yield sampled physical peaks for local launch ordinals, or an empty receipt.

    Read the receipt after the body. A valid receipt includes the pre-run device
    baseline, observed peaks by rank, and the number of successful polls.
    """
    if any(env.get(key) != os.environ.get(key) for key in _VISIBILITY):
        yield {}
        return
    if not devices:
        yield {}
        return
    try:
        cuda = ct.CDLL("libcuda.so.1")
        _call(cuda, "cuInit", 0)
        pci_ids = tuple(_cuda_device_pci(cuda, ordinal)[1] for ordinal in devices)
    except (AttributeError, OSError, RuntimeError, ValueError):
        yield {}
        return
    with _sample_physical_peak(pci_ids, interval=interval) as result:
        yield result


def discover_subset(requested, groups=None):
    """Choose before CUDA image preparation without loading a driver into the caller."""
    import sys
    import json
    from .native_assets import AssetError, run_hardware_probe
    from .process_control import profile_remaining

    if not os.path.exists("/dev/nvidiactl"):
        return None
    try:
        command = [sys.executable, "-I", "-S", os.path.abspath(__file__), str(requested), json.dumps(groups)]
        left = profile_remaining() if isinstance(groups, dict) else None
        result = run_hardware_probe(command) if left is None else run_hardware_probe(command, timeout=left)
    except AssetError as error:
        if "OWNED_DIAGNOSTIC_PROCESS_COULD_NOT_BE_REAPED" in str(error):
            raise
        return None
    except OSError:
        return None
    group = result.get("devices")
    if isinstance(groups, dict) and "arena_peers" in groups:
        peers = groups["arena_peers"]
        if (not isinstance(group, list) or len(group) != requested * (requested - 1)
                or any(type(bit) is not int or bit not in (0, 1) for bit in group)):
            return None
        return dict(zip(((i, j) for i in peers for j in peers if i != j), group, strict=True))
    if isinstance(groups, dict) and "arena_demands" in groups:
        if not isinstance(group, list) or any(
                not isinstance(row, list) or len(row) != requested
                or any(type(i) is not int or i < 0 for i in row) or len(set(row)) != requested
                for row in group):
            return None
        return tuple(map(tuple, group))
    if (not isinstance(group, list) or len(group) != requested
            or any(type(i) is not int or i < 0 for i in group) or len(set(group)) != requested):
        return None
    return tuple(group)


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps({"devices": capacity_subset(None, int(sys.argv[1]), os.environ, json.loads(sys.argv[2]))}))
