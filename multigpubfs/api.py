"""Small public interface for repeated exact BFS and path searches."""

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import threading
import time

from . import generic_session
from .artifact_paths import artifact_path
from .graph_definition import GraphDefinition, _flatten, _normalize_graph
from .launch import (
    _PACKET_ADDR, _PACKET_BIND, _PACKET_ENV, _PACKET_RING, _PACKET_RX, _PATH_COMPACT,
    _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW,
    _compact_path_capability, _require_memory_backend, _require_segmented_path_capabilities,
    _supports_segmented_path, run_graph,
)
from .memory_admission import (
    automatic_dense, configure_bitmap_owner_layout, explicit_frontier_environment, resolve_traversal_memory,
)
from .native_distribution import native_runtime
from .process_control import query as native_query
from .process_control import startup_timeout, startup_timeout_error


_session_lock = threading.RLock()
_active_session = None

# These native planner statuses establish that the requested launch did not
# fit. A missing/broken planner response and an elapsed deadline do not.
def _preset(value):
    if value == "max_capacity":
        return "maxmemory"
    if value not in ("balanced", "maxmemory"):
        raise ValueError("INVALID_MEMORY_PRESET")
    return value


def _validate_compact_path_request(world, distributed_enabled):
    if world is not None and world < 2:
        raise ValueError("NATIVE_PATH_COMPACT_REQUIRES_MULTIPLE_GPUS")
    if not distributed_enabled:
        raise ValueError("NATIVE_PATH_COMPACT_DISTRIBUTED_DISABLED")


def _require_compact_path_capabilities(capabilities, *, direction, window):
    bidirectional = direction == "bidirectional"
    nearest = "graph_path_nearest_bidirectional_v1" if bidirectional else "graph_path_nearest_distributed_v1"
    required = (_compact_path_capability(bidirectional), nearest)
    if window:
        required += (f"graph_path_window_{direction}_v1",)
    if any(capabilities.get(key) is not True for key in required):
        raise RuntimeError("NATIVE_PATH_COMPACT_UNAVAILABLE: rebuild the native executable and CUDA library")


def _record_graph(output, graph):
    path = output / "graph.json"
    if not path.exists():
        path.write_text(graph.to_json(), encoding="utf-8")


def _record_capacity_policy(policy, report):
    registry = policy.get("profile_registry", {})
    bound = registry.get("capacity_slowdown_status", "UNVERIFIED")
    policy["capacity_slowdown_status"] = bound
    comparison = registry.get("capacity_comparison")
    if comparison and comparison["baseline_memory_backend"] != comparison["selected_memory_backend"]:
        policy["cross_backend_slowdown_status"] = bound
    elif policy["memory_backend"] == "permutation_bitmap":
        policy["cross_backend_slowdown_status"] = "UNVERIFIED"
    slowdown = report.get("autotune", {}).get("capacity_slowdown", {})
    if slowdown:
        policy["same_backend_pilot_slowdown_status"] = slowdown.get("status", "UNVERIFIED")
    execution = report.get("execution_selection", {})
    if execution.get("scope"):
        policy["execution_comparison_scope"] = execution["scope"]


@dataclass(frozen=True)
class TraversalResult:
    output: Path
    graph: GraphDefinition
    report: dict
    layers: dict[int, list[list[int]]]
    layer_samples: dict[int, list[list[int]]]

    @property
    def layer_sizes(self):
        return self.report["layer_sizes"]

    @property
    def bfs_completed(self):
        return self.report["status"] == "COMPLETE"

    @property
    def completed_depth(self):
        return len(self.layer_sizes) - 1

    def num_vertices(self):
        return sum(self.layer_sizes)

    @property
    def state_archive(self):
        return self.report.get("state_archive")

    @property
    def atlas_publication(self):
        receipt = self.output / "atlas-publication.json"
        return json.loads(receipt.read_bytes()) if receipt.is_file() else None

    def iter_states(self, depth):
        """Yield the archived states at one committed depth as tuples of integers."""
        from .traversal_receipt import iter_archived_states

        return iter_archived_states(self.output, self.state_archive, depth)

    def get_layer(self, depth):
        return self.layers[depth]

    def last_layer(self):
        return self.get_layer(self.completed_depth)


def _traversal_result(graph, output, report, policy):
    snapshot = json.loads((output / "states.json").read_text(encoding="utf-8"))
    sizes = report["layer_sizes"]
    layers, samples = {}, {}
    for depth, key in ((len(sizes) - 1, "current"), (len(sizes) - 2, "previous_small")):
        rows = snapshot.get(key, [])
        if depth >= 0 and rows:
            samples[depth] = rows
            if len(rows) == sizes[depth]:
                layers[depth] = rows
    _record_graph(output, graph)
    report["session_policy"] = policy
    temporary = output / "report.json.session-tmp"
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temporary.replace(output / "report.json")
    return TraversalResult(output, graph, report, layers, samples)


def _explicit_transport_env(env, capabilities, world, transport):
    if world < 2:
        raise ValueError("TRAVERSAL_TRANSPORT_REQUIRES_MULTIPLE_RANKS")
    feature = {
        "exact": "segmented_exact_exchange_v1",
        "compact": "segmented_packet_transport_v1",
    }[transport]
    if capabilities.get(feature) is not True:
        raise RuntimeError(f"TRAVERSAL_TRANSPORT_UNAVAILABLE: {transport}")
    env = dict(env, MGBFS_SEGMENT_EXACT_EXCHANGE="1")
    env.pop("_MGBFS_PRESET_IMPLICIT_PACKET", None)
    if transport == "exact":
        for key in _PACKET_ENV:
            env.pop(key, None)
    return env


def _traversal_exchange_env(env, capabilities, world, transport, preset, autotune, packet_address, *,
                            packet_slots=None, external=False):
    env = dict(env)
    if transport is not None:
        env = _explicit_transport_env(env, capabilities, world, transport)
    if packet_slots is not None:
        env.update({_PACKET_RING: str(packet_slots), _PACKET_RX: str(packet_slots)})
    implicit = (
        transport is None and preset == "maxmemory" and world > 1 and packet_address is not None
        and capabilities.get("segmented_packet_transport_v1") is True
        and all(key not in env for key in (
            _PACKET_ADDR, _PACKET_BIND, "MGBFS_SEGMENT_EXACT_EXCHANGE",
        ))
    )
    if (implicit or transport == "compact") and _PACKET_ADDR not in env:
        if packet_address is None:
            raise RuntimeError("CLUSTER_COMPACT_TRANSPORT_REQUIRES_PACKET_PORT")
        env[_PACKET_ADDR] = packet_address()
        env["MGBFS_SEGMENT_EXACT_EXCHANGE"] = "1"
        if implicit:
            env["_MGBFS_PRESET_IMPLICIT_PACKET"] = "1"
    if (external or not autotune) and world > 1 and capabilities.get("segmented_exact_exchange_v1") is True:
        env.setdefault("MGBFS_SEGMENT_EXACT_EXCHANGE", "1")
    return env


class BfsSession:
    """Reuse native ranks and their buffers across sequential calls in one context."""

    def __init__(self, *, gpus=None, devices=None, output_root=None, tune="auto",
                 executable=None, profile_registry=None, profile_registry_sha256=None):
        if gpus is not None and (type(gpus) is not int or gpus < 1):
            raise ValueError("INVALID_GPU_COUNT")
        if devices is not None:
            devices = tuple(devices)
            if (gpus is not None or not devices or len(set(devices)) != len(devices)
                    or any(type(device) is not int or device < 0 for device in devices)):
                raise ValueError("INVALID_DEVICES")
        if tune not in ("auto", "off", "full"):
            raise ValueError("INVALID_TUNING_POLICY")
        self._gpus = gpus
        self._devices = devices
        self._output_root = Path(output_root) if output_root is not None else artifact_path("bfs-results")
        self._tune = tune
        self._executable = executable
        self._profile_registry = profile_registry
        self._profile_registry_sha256 = profile_registry_sha256
        self._local_devices = None
        self._packet_address = None
        self._lock = threading.RLock()
        self._scope = None
        self._pool = None
        self._path_ran = False
        self._execution_profiles = {}

    def __enter__(self):
        global _active_session
        from .cluster import current_cluster

        with _session_lock:
            if _active_session is not None:
                raise RuntimeError("BFS_SESSION_ALREADY_OPEN")
            pool = generic_session._active
            scope = nullcontext(pool)
            if pool is None and current_cluster() is None:
                scope = generic_session.persistent_graph_workers()
            self._pool = scope.__enter__()
            self._scope = scope
            _active_session = self
        return self

    def __exit__(self, *exc):
        global _active_session
        with self._lock, _session_lock:
            scope, self._scope = self._scope, None
            self._pool = None
            self._local_devices = None
            self._packet_address = None
            self._execution_profiles.clear()
            try:
                return scope.__exit__(*exc)
            finally:
                _active_session = None

    def _release_path_memory(self):
        if self._path_ran:
            import torch

            torch.cuda.empty_cache()
            self._path_ran = False

    def _output(self, requested):
        if self._scope is None:
            raise RuntimeError("BFS_SESSION_REQUIRES_CONTEXT")
        if requested is not None:
            path = Path(requested).absolute()
            if path.exists():
                raise FileExistsError(path)
            return path
        self._output_root.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(prefix="run-", dir=self._output_root)).absolute() / "result"

    def _native_runtime(self):
        requested = self._devices if self._gpus is None else range(self._gpus)
        return native_runtime(self._executable, devices=requested)

    def _native_devices(self, native, env):
        if self._devices is not None:
            return self._devices
        if self._local_devices is None:
            count = native_query([native, "graph-count"], env=env, capture_output=True, text=True)
            if count.returncode:
                raise RuntimeError("NATIVE_GPU_DISCOVERY_FAILED: " + count.stderr[-4000:])
            available = int(count.stdout.strip())
            requested = available if self._gpus is None else self._gpus
            if not 1 <= requested <= available:
                raise ValueError(f"CUDA_GPU_COUNT_UNAVAILABLE: requested {requested}, visible {available}")
            self._local_devices = tuple(range(requested))
        return self._local_devices

    def _local_packet_address(self):
        if self._packet_address is None:
            with socket.socket() as reserve:
                reserve.bind(("127.0.0.1", 0))
                self._packet_address = f"127.0.0.1:{reserve.getsockname()[1]}"
        return self._packet_address

    def _live_inventory(self, native, devices, env):
        probe_env = dict(env, MGBFS_EXPERIMENTAL_SEGMENTED24="1", MGBFS_GENERIC_HISTORY="hash")
        timeout = startup_timeout(probe_env)
        try:
            return self._pool.inventory(native, devices, probe_env, timeout)
        except subprocess.TimeoutExpired as error:
            raise startup_timeout_error(error) from error

    def _memory_policy(self, graph, devices, native, env, preset, options, *, load_inventory=None):
        capabilities = _require_memory_backend(native, env, options.get("memory_backend", "segmented24"))
        memory = resolve_traversal_memory(
            graph, preset, capabilities, env, options,
            load_inventory if load_inventory is not None else lambda: self._live_inventory(native, devices, env),
        )
        return memory, capabilities

    def _native_nearest(self, devices, direction="forward", *, window=False, maxmemory=False):
        distributed_enabled = os.environ.get("MGBFS_NATIVE_DISTRIBUTED_NEAREST") != "0"
        compact = os.environ.get(_PATH_COMPACT) == "1"
        eligible = direction in ("forward", "bidirectional") and (devices is None or len(devices) > 1)
        setting = os.environ.get(_PATH_SEGMENTED_WINDOW if window else _PATH_SEGMENTED_NEAREST)
        segmented_window = window and setting == "1"
        segmented_nearest = not window and eligible and setting == "1"
        segmented = segmented_window or segmented_nearest
        if segmented_window:
            _validate_compact_path_request(None if devices is None else len(devices), distributed_enabled)
        elif compact and not segmented:
            _validate_compact_path_request(None if devices is None else len(devices), distributed_enabled)
        elif not segmented and not distributed_enabled and (
            direction == "bidirectional" or window or maxmemory or devices is not None and len(devices) != 1
        ):
            return None
        try:
            native, env = self._native_runtime()
            env = dict(env)
            env.pop(_PATH_SEGMENTED_NEAREST, None)
            env.pop(_PATH_SEGMENTED_WINDOW, None)
            compact = env.get(_PATH_COMPACT) == "1"
            capabilities = _require_memory_backend(native, env, "segmented24")
            preferred = (not compact and setting is None and eligible and distributed_enabled
                         and _supports_segmented_path(capabilities, direction == "bidirectional", window=window))
            if not (compact or segmented or preferred) and capabilities.get("graph_path_nearest_v1") is not True:
                return None
            devices = self._native_devices(native, env)
        except (OSError, RuntimeError):
            if compact or segmented:
                raise
            return None
        if preferred and len(devices) > 1:
            segmented = True
            segmented_window = window
        if segmented_window:
            _validate_compact_path_request(len(devices), distributed_enabled)
        if segmented and len(devices) > 1:
            if not distributed_enabled:
                raise ValueError("NATIVE_PATH_SEGMENTED_NEAREST_DISTRIBUTED_DISABLED")
            _require_segmented_path_capabilities(capabilities, direction == "bidirectional", window=segmented_window)
            env.pop(_PATH_COMPACT, None)
            env[_PATH_SEGMENTED_NEAREST] = "1"
            if segmented_window:
                env[_PATH_SEGMENTED_WINDOW] = "1"
            if _PACKET_ADDR not in env:
                env[_PACKET_ADDR] = self._local_packet_address()
            return native, env, tuple(devices), True
        if not compact and capabilities.get("graph_path_nearest_v1") is not True:
            return None
        if compact:
            _validate_compact_path_request(len(devices), distributed_enabled)
            _require_compact_path_capabilities(capabilities, direction=direction, window=window)
            if _PACKET_ADDR not in env:
                env = dict(env, **{_PACKET_ADDR: self._local_packet_address()})
            return native, env, tuple(devices), True
        if window:
            return (native, env, tuple(devices), True) if capabilities.get(f"graph_path_window_{direction}_v1") is True else None
        if direction == "bidirectional":
            return (native, env, tuple(devices), True) if capabilities.get("graph_path_nearest_bidirectional_v1") is True else None
        if len(devices) == 1 and not maxmemory:
            return native, env, devices[0], capabilities.get("graph_path_nearest_resident_v1") is True
        if distributed_enabled and capabilities.get("graph_path_nearest_distributed_v1") is True:
            return native, env, tuple(devices), True
        return None

    def traverse(self, graph, *, start=None, preset="balanced", output=None, max_seconds=None,
                 native_options=None, save_all_states=False, atlas_token=None, atlas_author=None):
        """Run an exact BFS and optionally archive all states or publish its local result."""
        if type(save_all_states) is not bool:
            raise TypeError("save_all_states must be a bool")
        if atlas_token is not None:
            from .atlas import _explicit_token, _publish_saved_traversal

            atlas_token = _explicit_token(atlas_token)
            if not isinstance(atlas_author, str) or not atlas_author.strip():
                raise ValueError("atlas_author must be nonempty when atlas_token is supplied")
        result = self._traverse(graph, start, preset, output, max_seconds, native_options, save_all_states)
        if atlas_token is not None:
            _publish_saved_traversal(result, atlas_token, atlas_author)
        return result

    def _traverse(self, graph, start, preset, output, max_seconds, native_options, save_all_states):
        with self._lock:
            graph = _normalize_graph(graph, start)
            preset = _preset(preset)
            allowed = {"memory_backend", "segment_strategy", "bitmap_pack4", "bitmap_frontier", "shards",
                       "capacity", "batch", "segment_rows", "bitmap_owner_page", "bitmap_owner_layout",
                       "queue_capacity", "owner_lanes", "resident_alphabet8", "transport", "packet_slots",
                       "topspin_frontier", "topspin_ring_capacity", "topspin_arena"}
            if native_options is not None and (not isinstance(native_options, dict)
                                              or native_options.keys() - allowed):
                raise ValueError("INVALID_TRAVERSAL_NATIVE_OPTIONS")
            manual = dict(native_options or {})
            if {"topspin_frontier", "topspin_ring_capacity", "topspin_arena"} & manual.keys():
                if save_all_states:
                    raise ValueError("STATE_ARCHIVE_REQUIRES_SEGMENTED_BACKEND")
                return self._traverse_topspin(graph, preset, output, max_seconds, manual)
            configure_bitmap_owner_layout(graph, manual)
            if "transport" in manual and manual["transport"] not in ("exact", "compact"):
                raise ValueError("INVALID_TRAVERSAL_TRANSPORT")
            if "packet_slots" in manual and (
                    manual.get("transport") != "compact" or type(manual["packet_slots"]) is not int
                    or manual["packet_slots"] not in (1, 3)):
                raise ValueError("TRAVERSAL_PACKET_SLOTS_REQUIRE_COMPACT_AND_1_OR_3")
            if manual.get("resident_alphabet8") is True:
                manual.setdefault("memory_backend", "segmented24")
            if "memory_backend" in manual and manual["memory_backend"] not in ("segmented24", "permutation_bitmap"):
                raise ValueError("INVALID_TRAVERSAL_MEMORY_BACKEND")
            if "batch" in manual:
                manual["_batch"] = manual.pop("batch")
            output = self._output(output)
            from .cluster import current_cluster

            cluster = current_cluster()
            if cluster is not None:
                settings = {"native_options": manual} if manual else {}
                if save_all_states:
                    settings["save_all_states"] = True
                report = cluster.traverse(self, graph, output, preset, max_seconds, **settings)
                policy = {"preset": preset, "memory_backend": report["cluster_memory_backend"], "placement": "external_ranks"}
                if "cluster_memory_selection_reason" in report:
                    policy["selection_reason"] = report["cluster_memory_selection_reason"]
                if "cluster_profile_registry" in report:
                    policy["profile_registry"] = report["cluster_profile_registry"]
                if preset == "maxmemory":
                    _record_capacity_policy(policy, report)
                return _traversal_result(graph, output, report, policy)
            if os.environ.get("WORLD_SIZE", "1") != "1":
                raise RuntimeError("BFS_SESSION_EXTERNAL_RANKS_REQUIRE_CLUSTER_RUNNER")
            self._release_path_memory()
            self._pool.release_nearest_memory()
            native, env = self._native_runtime()
            if _PATH_SEGMENTED_NEAREST in env or _PATH_SEGMENTED_WINDOW in env:
                env = dict(env)
                env.pop(_PATH_SEGMENTED_NEAREST, None)
                env.pop(_PATH_SEGMENTED_WINDOW, None)
            devices = self._native_devices(native, env)
            from .profile_selection import (RegistryAdmissionRefused, load_activated_catalog, local_profile_hardware,
                                            registry_run_receipt, registry_source, select_registry_recipe)

            registry = registry_source(self._profile_registry, self._profile_registry_sha256, env) if not manual else None
            catalog = discovery_budget = None
            if registry is not None and registry["source"] is None:
                catalog, discovery_budget = load_activated_catalog(registry, env, graph)
                if catalog is None:
                    registry = None
            deadline = None
            inventory = expected = None
            recipe, profile_status = None, None
            if registry is not None:
                capabilities = _require_memory_backend(native, env, "segmented24")
                # The worker inventory is required for native memory admission.
                inventory = self._live_inventory(native, devices, env)
                deadline = time.monotonic() + (5 if discovery_budget is None else discovery_budget)

                def hardware():
                    identity = local_profile_hardware(devices, env)
                    return (inventory, devices, *identity) if identity is not None else None

                recipe, profile_status = select_registry_recipe(
                    registry, graph, preset, native, env, capabilities, deadline,
                    hardware=hardware, inventory=lambda: inventory, packet_address=self._local_packet_address,
                    catalog=catalog,
                )

            specialization = None
            if self._tune != "off" and not manual and recipe is None and not save_all_states:
                report, specialization = self._automatic_rotation_frontier(
                    graph, output, max_seconds, native, env, devices)
                if report is not None:
                    reason = ("CERTIFIED_POSITIONAL_ROTATION_CODEC" if report["backend"] == "rotation_dense_frontier"
                              else "CERTIFIED_ROTATION_REVERSAL_CODEC")
                    return self._topspin_result(graph, output, preset, report, reason)
            tuning = {"capacity_slowdown_limit": 4.0}
            if self._tune == "auto":
                tuning.update(pilot_limit=3, pilot_wall_seconds=5, preserve_implicit_bitmap_banks=True)
                if deadline is None and discovery_budget is not None:
                    deadline = time.monotonic() + discovery_budget
                if deadline is not None:
                    tuning["startup_deadline"] = deadline

            execution_selection = None
            frontier_selection = None
            execution_cache_key = None
            pilot_attempted = False

            def record_execution(report):
                from .execution_selection import confirms_execution

                report["execution_selection"] = execution_selection
                confirmed = confirms_execution(execution_selection, report)
                if execution_cache_key is None:
                    return
                if confirmed:
                    if len(self._execution_profiles) >= 32:
                        self._execution_profiles.pop(next(iter(self._execution_profiles)))
                    self._execution_profiles[execution_cache_key] = deepcopy(execution_selection)
                elif execution_selection["status"] == "LIVE_ADMISSION_FALLBACK":
                    self._execution_profiles.pop(execution_cache_key, None)

            def launch(memory, capabilities, recipe=None, *, target=output, phase_end=None, probe_depth=None,
                       probe_inventory=None, preset_override=None, prepare_execution=False):
                chosen = (preset_override or preset) if recipe is None else recipe.preset
                options = dict(memory.launch_options)
                probing = phase_end is not None
                autotune = (self._tune != "off" and not manual and recipe is None and not probing
                            and not pilot_attempted and not prepare_execution)
                launch_env = env if recipe is None else dict(env, **recipe.settings)
                if (self._tune == "auto" and recipe is None
                        and not probing and not pilot_attempted
                        and options.get("bitmap_frontier", launch_env.get("MGBFS_BITMAP_FRONTIER")) == "dense"):
                    options.setdefault("bitmap_owner_layout", "auto")
                kwargs = {} if not probing else {"_profile_layers": probe_depth,
                                                  "_profile_deadline": phase_end,
                                                  "_profile_isolated": True}
                if prepare_execution:
                    kwargs["_prepare_execution_env"] = True
                if save_all_states and not probing and not prepare_execution:
                    kwargs["save_all_states"] = True
                if probing and probe_inventory is not None:
                    from .distributed_launch import _match_resident_reserve

                    launch_env = _match_resident_reserve(launch_env, probe_inventory)
                    launch_env["_MGBFS_PROFILE_INVENTORY"] = json.dumps(probe_inventory)
                launch_env = _traversal_exchange_env(
                    launch_env, capabilities, len(devices), options.pop("transport", None), chosen,
                    autotune, self._local_packet_address, packet_slots=options.pop("packet_slots", None),
                )
                return run_graph(
                    graph, target, devices=devices, executable=native, backend="generic",
                    autotune=autotune, max_seconds=None if probing else max_seconds,
                    memory_backend=memory.backend, segment_strategy=memory.strategy, memory_preset=chosen,
                    _native_env=launch_env, _profile_options=tuning, _registry_recipe=recipe, **kwargs, **options,
                )

            if recipe is not None:
                try:
                    memory = recipe.memory
                    report = launch(memory, capabilities, recipe)
                    expected = recipe.evidence
                except RegistryAdmissionRefused as error:
                    profile_status = {"status": str(error)}
                    recipe = inventory = None
            if recipe is None:
                def load_inventory():
                    nonlocal inventory
                    if inventory is None:
                        inventory = self._live_inventory(native, devices, env)
                    return inventory

                baseline, capabilities = self._memory_policy(
                    graph, devices, native, env, preset, manual, load_inventory=load_inventory)
                memory = baseline
                execution_preset = preset
                if self._tune != "off" and not manual:
                    from ._topspin import FrontierUnavailable, admit_frontier, dihedral_request, traverse as orbit_traverse
                    from .autotune import _configuration_digest
                    from .distributed_launch import _cold_profile_inventory, preflight_execution_candidates
                    from .execution_selection import choose_execution, prefer_admitted_orbit
                    from .gpu_memory import sample_local_peak
                    from .process_control import ProfileBudgetExpired

                    dense_status = {}
                    candidate, geometry = automatic_dense(
                        graph, capabilities, env, manual, load_inventory, compact_allowed=True,
                        certified_only=self._tune == "full", diagnostics=dense_status,
                    )
                    orbit = (dihedral_request(graph, max_seconds) if self._tune == "auto"
                             and not explicit_frontier_environment(env) else None)
                    excluded = {}
                    if candidate is None and dense_status:
                        excluded["ranked_dense"] = dense_status
                    if orbit is not None and save_all_states:
                        excluded["dihedral_dense"] = {"status": "UNSUPPORTED_ARCHIVE"}
                        orbit = None
                    domain, certified = geometry or (None, False)
                    if candidate is not None or orbit is not None:
                        phase_limit = min(time.monotonic() + 5, deadline or float("inf"))
                        probe_inventory = _cold_profile_inventory(load_inventory())
                        configurations = {"current": (baseline, preset)}
                        if preset == "maxmemory":
                            balanced, _ = self._memory_policy(graph, devices, native, env, "balanced", manual,
                                                              load_inventory=load_inventory)
                            configurations = {"current": (balanced, "balanced"), "capacity_default": (baseline, preset)}
                        default = "current" if preset == "balanced" else "capacity_default"
                        if candidate is not None:
                            configurations["ranked_dense"] = (candidate, preset if certified else "balanced")

                        prepare = {}
                        for key in ("ranked_dense", "current", "capacity_default"):
                            if key not in configurations:
                                continue
                            config, arm_preset = configurations[key]
                            if config.backend == "legacy":
                                excluded[key] = {"status": "LEGACY_EXECUTION_PREFLIGHT_UNAVAILABLE"}
                                continue
                            prepare[key] = lambda config=config, arm_preset=arm_preset: launch(
                                config, capabilities, target=None, prepare_execution=True, preset_override=arm_preset,
                            )
                        if orbit is not None:
                            try:
                                orbit = admit_frontier(graph, native, env, devices, orbit,
                                                       load_inventory(), deadline=phase_limit,
                                                       v2_available=capabilities.get("dihedral_frontier_v2") is True)
                            except (FrontierUnavailable, ProfileBudgetExpired, subprocess.TimeoutExpired) as error:
                                excluded["dihedral_dense"] = {
                                    "status": "NATIVE_ADMISSION_REFUSED" if isinstance(error, FrontierUnavailable)
                                    else "ADMISSION_UNVERIFIED", "reason": str(error),
                                }
                                orbit = None
                        admitted, generic_exclusions = preflight_execution_candidates(
                            graph, native, prepare, load_inventory(), phase_limit,
                        )
                        excluded.update(generic_exclusions)

                        candidates = [key for key in configurations if admitted.get(key)]
                        if orbit is not None:
                            candidates.append("dihedral_dense")
                        fallback = ("ranked_dense" if certified and admitted.get("ranked_dense") else default)
                        if admitted.get(fallback) is False and candidates:
                            fallback = candidates[0]
                        # Prefer distinct storage schemes when only three candidates can run.
                        if len(candidates) > 3:
                            candidates.remove("capacity_default")
                            excluded["capacity_default"] = {"status": "ADMITTED_OUTSIDE_PILOT_LIMIT"}
                        safe_fallback = fallback != default and admitted.get(default) is False
                        selected = fallback
                        time_for_probe = self._tune == "auto" and (max_seconds in (None, 0) or max_seconds >= 6)
                        if len(candidates) > 1 and time_for_probe and time.monotonic() < phase_limit:
                            self._pool.release_memory()
                            if any(row.get("cached_reusable_bytes") or row.get("pool_reusable_bytes")
                                   for row in load_inventory()):
                                probe_inventory = _cold_profile_inventory(self._live_inventory(native, devices, env))
                            pilot_attempted = True

                            def probe(key, target, depth, end):
                                sampler = sample_local_peak(devices, env) if preset == "maxmemory" else nullcontext({})
                                with sampler as measured:
                                    if key == "dihedral_dense":
                                        actual = orbit_traverse(graph, target, native, env, devices,
                                                                dict(orbit, max_seconds=None, pilot_layers=depth + 1),
                                                                pilot_deadline=end)
                                    else:
                                        config, arm_preset = configurations[key]
                                        actual = launch(config, capabilities, target=target, phase_end=end,
                                                        probe_depth=depth, probe_inventory=probe_inventory,
                                                        preset_override=arm_preset)
                                if measured.get("samples", 0) >= 3 and not measured.get("error"):
                                    actual["physical_peak_bytes_by_rank"] = measured["peak_bytes_by_rank"]
                                    actual["physical_baseline_bytes_by_rank"] = measured["baseline_bytes_by_rank"]
                                    actual["physical_peak_scope"] = measured["scope"]
                                    actual["physical_devices_by_rank"] = measured["pci_bus_ids_by_rank"]
                                return actual

                            if probe_inventory is not None:
                                pressure = tuple(row["free_bytes"] // (128 << 20) for row in probe_inventory)
                                orbit_identity = None if orbit is None else (
                                    tuple(orbit.get("owner_ends", ())), orbit.get("dihedral_abi"))
                                execution_cache_key = (graph.digest(), preset, tuple(candidates), pressure, orbit_identity,
                                                       self._pool.worker_identity(native, devices, env),
                                                       _configuration_digest(env))
                            saved = self._execution_profiles.get(execution_cache_key)
                            if saved is None:
                                selected, execution_selection = choose_execution(
                                    graph, candidates, preset, phase_limit, probe, fallback=fallback,
                                    first_probe="dihedral_dense" if preset == "balanced" else None,
                                    dense_domains={"ranked_dense": domain}, excluded=excluded,
                                    admitted_fallback=safe_fallback,
                                )
                            else:
                                execution_selection = dict(deepcopy(saved), reused=True, excluded=excluded)
                                selected = execution_selection["selected"]
                        else:
                            execution_selection = {
                                "status": "ADMISSION_ONLY_UNVERIFIED" if safe_fallback else "INCONCLUSIVE",
                                "selected": selected, "candidates": candidates, "excluded": excluded, "attempts": [],
                            }
                            if safe_fallback:
                                pilot_attempted = True
                                execution_selection["speed_status"] = "UNVERIFIED"
                        selected = prefer_admitted_orbit(preset, execution_selection, orbit, len(devices))
                        if selected == "dihedral_dense":
                            try:
                                self._pool.release_memory()
                                report = orbit_traverse(graph, output, native, env, devices, orbit)
                            except FrontierUnavailable as error:
                                selected = fallback if fallback != "dihedral_dense" else default
                                execution_selection.update(status="LIVE_ADMISSION_FALLBACK", selected=selected,
                                                           admission=str(error))
                            else:
                                record_execution(report)
                                return self._topspin_result(graph, output, preset, report, "EXACT_EXECUTION_SELECTION")
                        memory, execution_preset = configurations[selected]
                        fallback = default
                    elif excluded:
                        frontier_selection = {"status": "GENERIC_FALLBACK", "excluded": excluded}
                from .process_control import NativeGraphAdmissionError

                try:
                    report = launch(memory, capabilities, preset_override=execution_preset)
                except NativeGraphAdmissionError as error:
                    if memory is baseline or output.exists():
                        raise
                    memory = baseline
                    if execution_selection is not None:
                        execution_selection.update(status="LIVE_ADMISSION_FALLBACK", selected=fallback,
                                                   admission=str(error))
                    elif frontier_selection is not None:
                        frontier_selection.update(status="DENSE_LIVE_ADMISSION_FALLBACK", admission=str(error))
                    report = launch(memory, capabilities)
            if specialization is not None:
                report["rotation_frontier_selection"] = specialization
            if execution_selection is not None:
                record_execution(report)
            if frontier_selection is not None:
                report["frontier_selection"] = frontier_selection
            policy = {"preset": preset, "memory_backend": memory.backend, "selection_reason": memory.reason}
            if profile_status is not None:
                policy["profile_registry"] = registry_run_receipt(profile_status, expected, report)
            if preset == "maxmemory":
                _record_capacity_policy(policy, report)
            return _traversal_result(graph, output, report, policy)

    bfs = traverse

    def _automatic_rotation_frontier(self, graph, output, max_seconds, native, env, devices):
        from ._topspin import _MAX_DEVICES, FrontierUnavailable, automatic_requests, traverse

        if len(devices) > _MAX_DEVICES:
            return None, None
        requests = automatic_requests(graph, max_seconds, env)
        if not requests:
            return None, None
        self._pool.release_memory()
        refusal = []
        for request in requests:
            try:
                report = traverse(graph, output, native, env, devices, request)
            except FrontierUnavailable as error:
                refusal.append(str(error))
                if str(error).startswith("TOPSPIN_FRONTIER_NATIVE_ABI_UNAVAILABLE"):
                    break
                continue
            report["rotation_frontier_selection"] = {"status": "CERTIFIED_EXACT_CODEC",
                                                      "admission_refusals": refusal}
            return report, None
        return None, {"status": "EXACT_GENERIC_FALLBACK", "admission_refusals": refusal}

    def _traverse_topspin(self, graph, preset, output, max_seconds, options):
        from ._topspin import prepare, traverse
        from .cluster import current_cluster

        request = prepare(graph, max_seconds, options)
        if current_cluster() is not None or os.environ.get("WORLD_SIZE", "1") != "1":
            raise ValueError("TOPSPIN_FRONTIER_REQUIRES_LOCAL_GPUS")
        output = self._output(output)
        native, env = self._native_runtime()
        devices = self._native_devices(native, env)
        self._release_path_memory()
        self._pool.release_memory()
        report = traverse(graph, output, native, env, devices, request)
        return self._topspin_result(graph, output, preset, report, "EXPLICIT_TOPSPIN_FRONTIER")

    @staticmethod
    def _topspin_result(graph, output, preset, report, reason):
        policy = {"preset": preset, "memory_backend": report["backend"],
                  "selection_reason": reason}
        if preset == "maxmemory":
            _record_capacity_policy(policy, report)
        return _traversal_result(graph, output, report, policy)

    def solve(self, graph, *, start=None, targets, direction="forward", goal_mode="nearest",
              extra_steps=0, preset="balanced", output=None, max_seconds=None,
              max_paths=None, max_output_bytes=None, lineage_dir=None,
              lineage_cache_bytes=None, max_lineage_bytes=None):
        with self._lock:
            graph = _normalize_graph(graph, start)
            preset = _preset(preset)
            output = self._output(output)
            from .cluster import current_cluster
            cluster = current_cluster()
            options = {"direction": direction, "goal_mode": goal_mode, "extra_steps": extra_steps,
                       "preset": preset, "max_seconds": max_seconds, "max_paths": max_paths,
                       "max_output_bytes": max_output_bytes}
            if lineage_dir is not None:
                options["lineage_dir"] = os.fspath(lineage_dir)
            if lineage_cache_bytes is not None:
                options["lineage_cache_bytes"] = lineage_cache_bytes
            if max_lineage_bytes is not None:
                options["max_lineage_bytes"] = max_lineage_bytes
            if cluster is not None:
                options["targets"] = [_flatten(target) for target in targets]
                return cluster.solve(self, graph, output, options)
            if os.environ.get("WORLD_SIZE", "1") != "1":
                raise RuntimeError("BFS_SESSION_EXTERNAL_RANKS_REQUIRE_CLUSTER_RUNNER")
            from .path_search import solve

            devices = self._devices or self._local_devices
            if devices is None and self._gpus is not None:
                devices = tuple(range(self._gpus))
            native = None
            native_mode = goal_mode in ("nearest", "window")
            compact = os.environ.get(_PATH_COMPACT) == "1"
            segmented_nearest = (os.environ.get(_PATH_SEGMENTED_NEAREST) == "1"
                                 and direction in ("forward", "bidirectional") and goal_mode == "nearest"
                                 and devices is not None and len(devices) > 1)
            segmented_window = goal_mode == "window" and os.environ.get(_PATH_SEGMENTED_WINDOW) == "1"
            if (direction in ("forward", "bidirectional") and native_mode
                    and graph.generator_count < 0x7fff_ffff):
                native = self._native_nearest(devices, direction, window=goal_mode == "window",
                                              maxmemory=preset == "maxmemory")
                if native is not None:
                    options["native"] = native
            if native is None:
                if segmented_window:
                    raise RuntimeError("NATIVE_PATH_SEGMENTED_WINDOW_UNAVAILABLE_FOR_QUERY")
                if segmented_nearest:
                    raise RuntimeError("NATIVE_PATH_SEGMENTED_NEAREST_UNAVAILABLE_FOR_QUERY")
                if compact and direction in ("forward", "bidirectional") and native_mode:
                    raise RuntimeError("NATIVE_PATH_COMPACT_UNAVAILABLE_FOR_QUERY")
                if not self._path_ran:
                    self._pool.release_memory()
                self._path_ran = True
            else:
                self._release_path_memory()
                if isinstance(native[2], tuple):
                    self._pool.release_nearest_memory()
                if not native[3]:
                    self._pool.release_memory()
            result = solve(graph, targets=targets, devices=devices, output=output, **options)
            _record_graph(output, graph)
            return result


def open_session(*, gpus=None, devices=None, output_root=None, tune="auto",
                 executable=None, profile_registry=None, profile_registry_sha256=None):
    """Open a session with all visible GPUs, a count, or explicit device IDs."""
    return BfsSession(gpus=gpus, devices=devices, output_root=output_root, tune=tune,
                      executable=executable, profile_registry=profile_registry,
                      profile_registry_sha256=profile_registry_sha256)
