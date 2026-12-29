"""Explicit, reversible CayleyPy BFS integration, analogous to beam search."""
from dataclasses import dataclass, field
from functools import wraps
import json
import os
from pathlib import Path
import tempfile
import threading

from .artifact_paths import artifact_path
from .graph_definition import GraphDefinition, _flatten, _normalize_graph
from .launch import run_graph, _normalize_segment_strategy


@dataclass(frozen=True)
class NativeOptions:
    output_root: str | Path | None = None
    devices: tuple[int, ...] | None = None
    max_seconds: int | None = None
    autotune: bool = True
    # None delegates placement to the session. An explicit legacy pin
    # must remain distinguishable from the ordinary graph.bfs() call.
    memory_backend: str | None = None
    memory_preset: str = "balanced"
    segment_rows: int = 1 << 32
    segment_strategy: str = field(default_factory=lambda: os.environ.get("MGBFS_SEGMENT_STRATEGY", "atomic"))
    bitmap_owner_page: int | None = None

    def __post_init__(self):
        _normalize_segment_strategy(self.segment_strategy)
        if self.memory_preset not in ("balanced", "max_capacity", "maxmemory"):
            raise ValueError("INVALID_MEMORY_PRESET")
        if type(self.segment_rows) is not int or not 1 <= self.segment_rows <= 1 << 32:
            raise ValueError("INVALID_SEGMENT_ROWS")
        page=self.bitmap_owner_page
        if page is not None and (type(page) is not int or page<0 or page>1<<20 or (page and page&(page-1))):
            raise ValueError("INVALID_BITMAP_OWNER_PAGE")
        if page and self.memory_backend!="permutation_bitmap":
            raise ValueError("BITMAP_OWNER_PAGE_REQUIRES_BITMAP")


@dataclass(frozen=True)
class NativeBfsResult:
    """Exact layer counts with explicitly separated compact state samples.

    Use iter_states() to stream a committed layer when a state archive was saved.
    """
    bfs_completed: bool
    layer_sizes: list[int]
    graph: object
    report: dict
    output: Path
    layers: dict = field(default_factory=dict)
    layer_samples: dict = field(default_factory=dict)
    backend: str = field(default="native", init=False)
    _traversal: object = field(default=None, repr=False, compare=False)
    # Keep .graph compatible with CayleyPy. Only the executed definition
    # includes a caller's start_states override of the original centre.
    graph_definition: GraphDefinition | None = field(default=None, repr=False, compare=False)

    def num_vertices(self):
        return sum(self.layer_sizes)

    def diameter(self):
        if not self.bfs_completed:
            raise RuntimeError("BFS_INCOMPLETE: only completed_depth is known")
        return self.completed_depth

    @property
    def completed_depth(self):
        return len(self.layer_sizes) - 1

    @property
    def state_archive(self):
        return self._traversal.state_archive if self._traversal is not None else None

    @property
    def archived_through_depth(self):
        """Return the last fully written depth, independent of search coverage."""
        archive = self.state_archive
        return None if archive is None else archive.get("completed_through_depth")

    @property
    def execution_backend(self):
        """The actual execution reported by the session, including analytic solvers."""
        return self.report.get("backend")

    @property
    def atlas_publication(self):
        return self._traversal.atlas_publication if self._traversal is not None else None

    def iter_states(self, depth):
        """Yield tuples of integers from one committed layer of the state archive."""
        if self._traversal is None:
            raise RuntimeError("STATE_ARCHIVE_UNAVAILABLE")
        return self._traversal.iter_states(depth)

    def get_layer(self, layer_id):
        if layer_id not in self.layers:
            raise KeyError("Full layer not retained; use layer_samples for compact samples")
        return self.layers[layer_id].cpu().numpy()

    def last_layer(self):
        return self.get_layer(self.completed_depth)


_LOCK = threading.RLock()
_ORIGINAL = _INSTALLED = None
_SESSION_OPTIONS = ("session", "gpus", "preset", "save_all_states", "atlas_token", "atlas_author")


def _unsupported(kwargs):
    defaults = dict(max_layer_size_to_store=1000,
                    max_layer_size_to_explore=10**12, max_diameter=1000000,
                    return_all_edges=False, return_all_hashes=False,
                    stop_condition=None, disable_batching=False)
    for key, value in kwargs.items():
        if key == "start_states":
            continue
        if key not in defaults or value != defaults[key]:
            return key
    return None


def _native_result(graph, definition, output, report, layer_samples, traversal=None):
    import torch

    sizes = report["layer_sizes"]
    samples, layers = {}, {}
    for depth, rows in layer_samples.items():
        if depth < 0 or not rows:
            continue
        tensor = torch.tensor(rows, dtype=torch.int64)
        if definition.action["kind"] == "matrix":
            tensor = tensor.reshape(-1, definition.action["rows"], definition.action["cols"])
        samples[depth] = tensor
        if len(rows) == sizes[depth]:
            layers[depth] = tensor
    return NativeBfsResult(report["status"] == "COMPLETE", sizes,
                           getattr(graph, "definition", graph), report, output, layers, samples,
                           _traversal=traversal, graph_definition=definition)


def _search_session(graph, definition, options, output, session_options):
    from . import api
    from .api import open_session
    from .cluster import current_cluster

    gpus = session_options.pop("gpus", None)
    devices = options.devices
    if devices is not None and type(gpus) is int and gpus == len(devices):
        gpus = None  # Keep the GPU order chosen by the caller or recovery profile.
    session_options.setdefault("preset", options.memory_preset)
    manual = {}
    if options.memory_backend is not None:
        manual["memory_backend"] = options.memory_backend
    if options.segment_rows != 1 << 32:
        manual["segment_rows"] = options.segment_rows
    if options.segment_strategy != "atomic":
        manual["segment_strategy"] = options.segment_strategy
    if options.bitmap_owner_page is not None:
        manual["bitmap_owner_page"] = options.bitmap_owner_page
    if manual:
        session_options["native_options"] = manual
    borrowed = session_options.pop("session", None)
    cluster = current_cluster()
    active = api._active_session
    if (borrowed is None and active is not None and active._session_thread is threading.current_thread()
            and active._session_cluster is cluster):
        borrowed = active
    if borrowed is None:
        scope = open_session(gpus=gpus, devices=devices, output_root=options.output_root,
                             tune="auto" if options.autotune else "off")
    else:
        from contextlib import nullcontext
        if not isinstance(borrowed, api.BfsSession) or borrowed is not active:
            raise ValueError("CAYLEYPY_SESSION_NOT_OPEN")
        if borrowed._session_thread is not threading.current_thread() or borrowed._session_cluster is not cluster:
            raise ValueError("CAYLEYPY_SESSION_CONTEXT_MISMATCH")
        # A count alone permits local placement. An explicit request
        # pins an unresolved local session. A cluster count is never a list
        # of local ordinals, even when a recovery profile has that length.
        order = borrowed._devices or borrowed._local_devices
        count = borrowed._gpus
        if cluster is not None:
            count = cluster.placement.world
            order = None
        elif order is not None:
            count = len(order)
        elif devices is not None:
            order = tuple(devices)
            if (not order or any(type(d) is not int or d < 0 for d in order)
                    or len(set(order)) != len(order)):
                raise ValueError("INVALID_DEVICES")
            if count is not None and count != len(order):
                raise ValueError("CAYLEYPY_SESSION_DEVICE_ORDER_MISMATCH")
            count = len(order)
        elif count is None and gpus is not None:
            if type(gpus) is not int or gpus < 1:
                raise ValueError("INVALID_GPU_COUNT")
            count = gpus
        if devices is not None and tuple(devices) != order:
            raise ValueError("CAYLEYPY_SESSION_DEVICE_ORDER_MISMATCH")
        if gpus is not None and (type(gpus) is not int or gpus != count):
            raise ValueError("CAYLEYPY_SESSION_GPU_COUNT_MISMATCH")
        if not options.autotune and borrowed._tune != "off":
            raise ValueError("CAYLEYPY_SESSION_TUNING_MISMATCH")
        if options.output_root is not None and Path(options.output_root).absolute() != borrowed._output_root.absolute():
            raise ValueError("CAYLEYPY_SESSION_OUTPUT_ROOT_MISMATCH")
        if cluster is None and borrowed._devices is None:
            if devices is not None:
                # _local_devices is a movable placement seed. Only _devices
                # binds both the registry and the live placement selector.
                borrowed._devices = borrowed._local_devices = order
            elif gpus is not None and borrowed._gpus is None:
                borrowed._gpus = count
        scope = nullcontext(borrowed)
    with scope as session:
        result = session.bfs(definition, output=output, max_seconds=options.max_seconds, **session_options)
    return _native_result(graph, definition, result.output, result.report, result.layer_samples, result)


def _search(original, graph, backend, options, output, kwargs):
    if backend not in ("native", "torch", "auto"):
        raise ValueError("backend must be native, torch or auto")
    if not isinstance(options, NativeOptions):
        raise TypeError("native_options must be NativeOptions")
    session_options = {key: kwargs.pop(key) for key in _SESSION_OPTIONS if key in kwargs}
    if backend == "torch":
        if session_options or output is not None:
            native_only = next(iter(session_options), "output")
            raise ValueError(f"{native_only} belongs to the native backend")
        return original(graph, **kwargs)
    unsupported = _unsupported(kwargs)
    if unsupported:
        raise NotImplementedError(f"Native BFS does not support {unsupported}; use backend='torch'")
    from .recovery_registry import bind_options
    options = bind_options(options)
    definition = _normalize_graph(graph)
    if kwargs.get("start_states") is not None:
        start = _flatten(kwargs["start_states"])
        if len(start) != len(definition.start):
            raise NotImplementedError("Native BFS supports a single decoded start state")
        definition = _normalize_graph(definition, start)
    # An omitted preset means balanced, including when the caller does not
    # supply any of the newer session keywords. Legacy and low-level controls
    # still have their original direct launcher.
    if options.memory_backend == "legacy" and "session" in session_options:
        raise ValueError("CAYLEYPY_SESSION_LEGACY_UNSUPPORTED")
    if options.memory_backend == "legacy" and session_options:
        from dataclasses import replace
        from .cluster import current_cluster

        if current_cluster() is not None:
            raise ValueError("CLUSTER_LEGACY_BACKEND_UNAVAILABLE")
        if session_options.get("save_all_states", False) is not False:
            raise ValueError("STATE_ARCHIVE_REQUIRES_SEGMENTED_BACKEND")
        if any(session_options.get(k) is not None for k in ("atlas_author", "atlas_token")):
            raise ValueError("ATLAS_REQUIRES_SESSION_BACKEND")
        gpus = session_options.get("gpus")
        if gpus is not None:
            if type(gpus) is not int or gpus < 1:
                raise ValueError("INVALID_GPU_COUNT")
            if options.devices is not None and gpus != len(options.devices):
                raise ValueError("INVALID_DEVICES")
            if options.devices is None:
                options = replace(options, devices=tuple(range(gpus)))
        if "preset" in session_options:
            options = replace(options, memory_preset=session_options["preset"])
    elif session_options or (options.memory_backend is None and options.autotune):
        return _search_session(graph, definition, options, output, session_options)
    if output is None:
        root = Path(options.output_root or artifact_path("bfs-results"))
        root.mkdir(parents=True, exist_ok=True)
        # The parent persists for the receipt; run_graph creates its child.
        output = Path(tempfile.mkdtemp(prefix="run-", dir=root)) / "result"
    output = Path(output).absolute()
    from . import generic_session
    import contextlib
    # Share rank contexts between admission, pilots and the final BFS.
    # An existing sweep owns its pool; a single API call owns a scoped pool.
    scope = (generic_session.persistent_graph_workers()
             if options.autotune and generic_session._active is None
             else contextlib.nullcontext())
    with scope:
        report = run_graph(definition, output, devices=options.devices,
                           max_seconds=options.max_seconds, autotune=options.autotune,
                           memory_backend="legacy" if options.memory_backend is None else options.memory_backend,
                           segment_rows=options.segment_rows, memory_preset=options.memory_preset,
                           segment_strategy=options.segment_strategy, bitmap_owner_page=options.bitmap_owner_page)
    from .api import _record_graph
    _record_graph(output, definition)
    snapshot = json.loads((output / "states.json").read_text())
    depth = len(report["layer_sizes"]) - 1
    samples = {depth: snapshot.get("current", []), depth - 1: snapshot.get("previous_small", [])}
    return _native_result(graph, definition, output, report, samples)


def bfs(graph, *, backend="native", native_options=None, output=None, **kwargs):
    """Dispatch once without patching CayleyPy; accepts gpus, preset, and archive or Atlas options."""
    from cayleypy import CayleyGraph
    with _LOCK:
        original = _ORIGINAL or CayleyGraph.bfs
    return _search(original, graph, backend, native_options or NativeOptions(), output, kwargs)


def enable_native(options=None, *, default_backend="native", recovery=True):
    """Enable graph.bfs() explicitly; importing multigpubfs has no side effects."""
    from cayleypy import CayleyGraph
    global _ORIGINAL, _INSTALLED
    if default_backend not in ("native", "auto", "torch"):
        raise ValueError("Invalid default_backend")
    selected = options or NativeOptions()
    if not isinstance(selected, NativeOptions):
        raise TypeError("options must be NativeOptions")
    with _LOCK:
        if _ORIGINAL is not None and CayleyGraph.bfs is not _INSTALLED:
            raise RuntimeError("CayleyGraph.bfs was replaced by another integration")
        if default_backend == "native":
            from .native_distribution import prepare_for_activation
            from . import recovery_registry
            if recovery:selected = recovery_registry.activate(selected)
            else:recovery_registry.opt_out()
            try:
                prepare_for_activation(selected.devices)
            except BaseException:
                recovery_registry.restore()
                raise
        original = _ORIGINAL or CayleyGraph.bfs
        @wraps(original)
        def installed(graph, **kwargs):
            return _search(original, graph, kwargs.pop("backend", default_backend),
                           kwargs.pop("native_options", selected), kwargs.pop("output", None), kwargs)
        _ORIGINAL, _INSTALLED = original, installed
        CayleyGraph.bfs = installed


def disable_native():
    """Restore the original method without overwriting another integration."""
    from cayleypy import CayleyGraph
    global _ORIGINAL, _INSTALLED
    with _LOCK:
        if _ORIGINAL is not None:
            if CayleyGraph.bfs is not _INSTALLED:
                raise RuntimeError("CayleyGraph.bfs was replaced by another integration")
            CayleyGraph.bfs = _ORIGINAL
            _ORIGINAL = _INSTALLED = None
        from .recovery_registry import restore
        restore()
