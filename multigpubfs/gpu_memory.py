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


def _visible_free_bytes(available, env):
    """A single CUDA-ordinal snapshot, only for interchangeable CUDA images."""
    if (any(env.get(k) != os.environ.get(k) for k in _VISIBILITY)
            or os.environ.get("NVML_MPS_DEVICE_ENUMERATION") == "1"):
        return None
    driver = ct.CDLL("libcuda.so.1")
    _call(driver, "cuInit", 0)
    count = ct.c_int()
    _call(driver, "cuDeviceGetCount", ct.byref(count))
    if count.value != available:
        return None
    pci_ids, capabilities = [], set()
    for ordinal in range(available):
        device, pci = _cuda_device_pci(driver, ordinal)
        major, minor = ct.c_int(), ct.c_int()
        _call(driver, "cuDeviceComputeCapability", ct.byref(major), ct.byref(minor), device)
        capabilities.add((major.value, minor.value))
        pci_ids.append(pci)
    if len(capabilities) != 1 or major.value <= 0 or len(set(pci_ids)) != available:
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
        return tuple(free)
    finally:
        _call(nvml, "nvmlShutdown")


def capacity_subset(available, requested, env):
    """Maximize the minimum observed free capacity, preserving ordinal order.

    Taking the largest values also maximizes each remaining order statistic.
    A tie stays in CUDA order. Native admission still owns feasibility.
    """
    try:
        free = _visible_free_bytes(available, env)
    except (AttributeError, OSError, RuntimeError, ValueError):
        return None
    if not free or len(free) != available:
        return None
    return tuple(sorted(sorted(range(available), key=free.__getitem__, reverse=True)[:requested]))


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
