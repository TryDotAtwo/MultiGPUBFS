"""Run one coordinator script on a preallocated SLURM or torchrun job."""

import argparse
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
import json
import os
from pathlib import Path
import runpy
import secrets
import socket
import subprocess
import sys
import tempfile
import time

from .execution_cache import (
    archive_pilot_failed, cache_pressure_policy as _cache_pressure_policy, execution_pressure,
    coordinate_scope, record_pressure_replay, recovered_execution, remember_execution,
)
from .network_control import ControlStore


_active = ContextVar("multigpubfs_cluster", default=None)


def current_cluster():
    return _active.get()


def _local_cuda_device(local_rank, env):
    visible = env.get("CUDA_VISIBLE_DEVICES")
    return 0 if visible is not None and len(visible.split(",")) == 1 else local_rank


def _production_seconds(store, prefix, rank, requested, deadline):
    """Broadcast one remaining native budget, never the coordinator clock."""
    if not requested or deadline is None:
        return requested
    key = prefix + "production-seconds"
    if rank == 0:
        from .work_limits import launch_seconds
        try:
            remaining = launch_seconds(requested, deadline)
        except TimeoutError:
            # Publish refusal to all ranks. Zero at the native ABI means unlimited.
            remaining = None
        store.put(key, {"remaining": remaining})
    remaining = store.get(key)["remaining"]
    if not remaining:
        raise TimeoutError("WORK_DEADLINE")
    return remaining


def _execution_hardware_key(inventory):
    fields = ("hostname", "device", "uuid", "pci_bus_id", "total_bytes", "compute_major", "compute_minor",
              "sm_count", "l2_bytes", "cold_additional_reserve_bytes")
    return [tuple(row.get(field) for field in fields) for row in inventory]


def _history_cache_identity(rows, separate_limits):
    """Keep placement and capability changes in the key even for GPU winners."""
    if not rows or not separate_limits:
        return rows
    limits = {"ram_bytes", "disk_bytes", "tmpfs_bytes"}
    return [{key: value for key, value in row.items() if key not in limits} for row in rows]


def _history_group_identity(manifest, separate_limits):
    if not manifest or not separate_limits:
        return manifest
    groups = json.loads(manifest)
    groups["groups"] = _history_cache_identity(groups["groups"], True)
    return groups


def _external_recovery_cache_key(key, challengers):
    """Exclude only optional geometry probes from the recovery identity."""
    if not challengers:
        return key
    current = json.loads(key)
    current[7] = [row for row in current[7] if row[0] not in challengers]
    return json.dumps(current, sort_keys=True)


def _can_share_external_recovery(evidence, selected, challengers, *, save_all_states):
    from .execution_selection import _EXTERNAL_ARCHIVE_RECOVERY, _EXTERNAL_RECOVERY

    contract = "STATE_ARCHIVE" if save_all_states else "LAYER_COUNTS"
    reason = _EXTERNAL_ARCHIVE_RECOVERY if save_all_states else _EXTERNAL_RECOVERY
    return (evidence.get("final_round_skipped") == reason
            and evidence.get("requested_result_contract") == evidence.get("pilot_result_contract") == contract
            and evidence.get("completed_pilot_preset") == "maxmemory"
            and evidence.get("scope") == "FULL_BFS"
            and evidence.get("speed_status") == "UNVERIFIED"
            and evidence.get("selected") == selected and selected not in challengers)


def _profile_miss_fields(profiles, key):
    """Report changed dimensions without exposing paths or environment values."""
    fields = ("graph", "expected_states", "coordinates", "preset", "deadline", "default",
              "artifacts", "recipes", "output", "volumes", "features", "strategies",
              "environment", "rank_nodes", "mapped_budget", "disk", "tmpfs", "groups", "hardware")
    current = json.loads(key)
    for previous in reversed(profiles):
        old = json.loads(previous)
        if old[0] == current[0] and len(old) == len(current) == len(fields):
            return [name for name, a, b in zip(fields, old, current) if a != b]
    return []


def _archive_volume(directory, env):
    """Observe this rank's output mount, without treating a job name as its identity."""
    from shutil import disk_usage
    from .api import _archive_filesystem_identity
    from .host_memory import STATE_ARCHIVE_DISK_ENV, parse_archive_disk_budget

    limit = None
    if STATE_ARCHIVE_DISK_ENV in env:
        limit = parse_archive_disk_budget(env[STATE_ARCHIVE_DISK_ENV])
        if limit is None:
            return None
    try:
        directory = directory.resolve()
        while not directory.exists() and directory != directory.parent:
            directory = directory.parent
        identity = _archive_filesystem_identity(directory)
        if not identity or not directory.is_dir() or not os.access(directory, os.W_OK | os.X_OK):
            return None
        return dict(identity=list(identity), free=disk_usage(directory).free, limit=limit)
    except (OSError, ValueError, RuntimeError):
        return None


def _archive_replay_fits(required, volumes, history=None):
    """Recheck exact geometry exports. Different mount IDs can share one disk."""
    if (not required or len(required) != len(volumes)
            or any(type(n) is not int or n <= 0 for n in required)
            or history is not None and len(history) != len(required)):
        return False
    total = sum(required)
    for rank, (need, volume) in enumerate(zip(required, volumes)):
        if not volume or not volume.get("identity") or type(volume.get("free")) is not int:
            return False
        limit = volume["limit"]
        if history is not None:
            row = history[rank]
            disk, cap = row.get("disk_bytes"), row.get("archive_disk_bytes")
            if type(disk) is not int or disk < 0 or type(cap) is not int or cap < need:
                return False
            total += disk
        if limit is not None and (type(limit) is not int or limit < need):
            return False
    # A shared filesystem may be mounted by every worker, even across nodes.
    # Free space is an observation, never a reservation or a promise of completion.
    return all(volume["free"] >= total for volume in volumes)


def _same_dense_storage(balanced, capacity):
    # The Dense ABI fixes two frontier banks. These preset defaults can affect
    # sizing but leave the rank domain, representation, owner and transport intact.
    sizing = {"MGBFS_MEMORY_PRESET", "MGBFS_BITMAP_BANKS", "MGBFS_SEGMENT_OWNER_LANES",
              "MGBFS_SEGMENT_QUEUE_CAP", "_MGBFS_PRESET_IMPLICIT_LANES",
              "_MGBFS_PRESET_IMPLICIT_QUEUE", "_MGBFS_PRESET_IMPLICIT_LAYOUT"}
    return all(balanced.get(key) == capacity.get(key) for key in balanced.keys() | capacity.keys() if key not in sizing)


def _admit_balanced_dense(graph, native, env, inventory, scratch, *, deadline=None):
    from .distributed_launch import _execution_graph_plan
    from .process_control import ProfileBudgetExpired, profile_budget
    from .shard_policy import choose_segmented_shards

    with tempfile.TemporaryDirectory(prefix="execution-dense-admit-", dir=scratch) as temp:
        directory = Path(temp)
        definition = directory / "graph.json"
        definition.write_text(graph.to_json(), encoding="utf-8")
        try:
            with profile_budget(deadline):
                baseline = _execution_graph_plan(native, env, definition, directory, inventory, 1)
                if baseline is None:
                    return None
                shards = choose_segmented_shards(graph, baseline, bitmap=True, env=env,
                                                 target_rows=int(env["MGBFS_SEGMENT_MAX_ROWS"]))["target_shards"]
                while shards > 1:
                    plan = _execution_graph_plan(native, env, definition, directory, inventory, shards)
                    if plan is not None:
                        return plan
                    shards //= 2
                return baseline
        except ProfileBudgetExpired:
            return None


def _orbit_rank_devices(local_device, env, deadline):
    from .native_assets import AssetError, run_hardware_probe
    from .process_control import ProfileBudgetExpired, profile_budget, profile_response_timeout

    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
        with profile_budget(deadline):
            hardware = run_hardware_probe(timeout=profile_response_timeout(env), env=env)
        devices = {}
        for row in hardware["devices"]:
            pci = row["pci_bus_id"]
            if pci is not None:
                domain, address = pci.lower().split(":", 1)
                devices[row["logical_id"]] = f"{int(domain, 16):08x}:{address}"
        return {"boot": boot, "pci": devices[local_device], "visible": devices} if boot else None
    except (AssetError, ProfileBudgetExpired, KeyError, OSError, TypeError, ValueError):
        return None


def _same_host_orbit_devices(peers):
    if any(peer is None for peer in peers):
        return None, "ORBIT_PHYSICAL_GPU_IDENTITY_UNAVAILABLE"
    if len({peer["boot"] for peer in peers}) != 1:
        return None, "ORBIT_MULTI_NODE_TRANSPORT_UNAVAILABLE"
    visible = peers[0]["visible"]
    local = {pci: int(device) for device, pci in visible.items()}
    assigned = [peer["pci"] for peer in peers]
    if len(local) != len(visible) or len(set(assigned)) != len(assigned) or not set(assigned) <= local.keys():
        return None, "ORBIT_COORDINATOR_CANNOT_ADDRESS_EACH_ASSIGNED_GPU"
    return tuple(local[pci] for pci in assigned), None


def _preflight_execution_candidates(graph, native, env, arm_envs, inventory, orbit, devices, scratch, deadline,
                                    *, dihedral_v2=False, memory_preset="balanced", dihedral_modes=0,
                                    geometry_by_arm=None, resident_prefix_rows=None, resident_next_rows=None):
    from ._topspin import FrontierUnavailable, admit_frontier
    from .distributed_launch import preflight_execution_candidates
    from .process_control import ProfileBudgetExpired

    excluded = {}
    if orbit is not None and devices:
        try:
            orbit = admit_frontier(graph, native, env, devices, orbit, inventory, deadline=deadline,
                                   v2_available=dihedral_v2, memory_preset=memory_preset,
                                   dihedral_modes=dihedral_modes)
        except (FrontierUnavailable, ProfileBudgetExpired, subprocess.TimeoutExpired) as error:
            excluded["dihedral_dense"] = {
                "status": "NATIVE_ADMISSION_REFUSED" if isinstance(error, FrontierUnavailable)
                else "ADMISSION_UNVERIFIED",
                "reason": str(error),
            }
            orbit = None
    else:
        orbit = None
    prepare = {name: (lambda arm_env=arm_env: arm_env) for name, arm_env in arm_envs.items()}
    geometry_options = {"geometry_by_arm": geometry_by_arm} if geometry_by_arm else {}
    if resident_prefix_rows:
        geometry_options["resident_prefix_rows"] = resident_prefix_rows
    if resident_next_rows:
        geometry_options["resident_next_rows"] = resident_next_rows
    admitted, generic_exclusions = preflight_execution_candidates(
        graph, native, prepare, inventory, deadline, scratch=scratch, **geometry_options,
    )
    excluded.update(generic_exclusions)
    return {"generic": admitted, "orbit": orbit, "excluded": excluded}


def _path_native_runtime(job, device):
    from .launch import _PACKET_ADDR, _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW
    from .native_distribution import native_runtime

    native, env = native_runtime(job["executable"], devices=(device,))
    address = job.get("compact_path_packet_address")
    modes = (_PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW)
    if address is not None or any(mode in env for mode in modes):
        env = dict(env)
        for mode in modes:
            env.pop(mode, None)
        if address is not None:
            mode = _PATH_SEGMENTED_NEAREST if job.get("segmented_nearest") or job.get("segmented_window") else _PATH_COMPACT
            env.update({mode: "1", _PACKET_ADDR: address})
            if job.get("segmented_window"):
                env[_PATH_SEGMENTED_WINDOW] = "1"
    return native, env


@dataclass(frozen=True)
class Placement:
    rank: int
    local_rank: int
    world: int
    host: str
    coordinator_port: int
    native_port: int
    path_port: int
    session_id: str
    packet_port: int | None = None

    @classmethod
    def from_environment(cls, environment):
        if "RANK" in environment and "WORLD_SIZE" in environment:
            rank, local, world = (int(environment[name]) for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
            host = environment["MASTER_ADDR"]
            base_port = int(environment["MASTER_PORT"])
            identity = environment.get("TORCHELASTIC_RUN_ID", "torchrun")
        elif "SLURM_PROCID" in environment:
            rank, local, world = (int(environment[name]) for name in ("SLURM_PROCID", "SLURM_LOCALID", "SLURM_NTASKS"))
            host = environment.get("MASTER_ADDR") or environment.get("SLURM_LAUNCH_NODE_IPADDR")
            # Prefer the first task node over the srun launch host, which can be a login node.
            if "MASTER_ADDR" not in environment and "SLURM_JOB_NODELIST" in environment:
                output = subprocess.check_output(["scontrol", "show", "hostnames", environment["SLURM_JOB_NODELIST"]], text=True)
                host = output.splitlines()[0] if output.splitlines() else None
            identity = environment.get("SLURM_JOB_ID", "slurm") + "." + environment.get("SLURM_STEP_ID", "0")
            job_id = int(environment.get("SLURM_JOB_ID", "0"))
            base_port = int(environment.get("MASTER_PORT", 20000 + 5 * (job_id % 9000)))
        else:
            raise ValueError("CLUSTER_RUNNER_REQUIRES_TORCHRUN_OR_SLURM_TASKS")
        coordinator = int(environment.get("MGBFS_SESSION_PORT", base_port + 1))
        native = int(environment.get("MGBFS_CONTROL_PORT", base_port + 2))
        paths = int(environment.get("MGBFS_PATH_PORT", base_port + 3))
        packet = int(environment.get("MGBFS_SEGMENT_PACKET_PORT", base_port + 4))
        ports = base_port, coordinator, native, paths, packet
        if (not host or not 1 <= world <= 128 or not 0 <= rank < world or local < 0
                or len(set(ports)) != len(ports) or not all(1 <= port <= 65535 for port in ports)):
            raise ValueError("INVALID_CLUSTER_PLACEMENT")
        return cls(rank, local, world, host, coordinator, native, paths,
                   environment.get("MGBFS_RUN_ID", f"mgbfs-{identity}-{base_port}-{world}"), packet)


class Cluster:
    def __init__(self, placement, store, scratch):
        self.placement = placement
        self.store = store
        self.scratch = Path(scratch)
        self.sequence = 0
        self.worker = None
        self.worker_settings = None
        self._csr_resident_artifacts = None
        self._segmented_batch_profiles = {}
        self._execution_profiles = {}
        self.path_ran = False
        self.failure = None

    def _worker(self, native, env, device):
        from .autotune import _stat_identity
        from .generic_session import Worker
        from .native_assets import DRIVER_ENV_KEYS

        family = env.get("MGBFS_EXPERIMENTAL_SEGMENTED24") == "1"
        startup = tuple(env.get(key) for key in (
            *DRIVER_ENV_KEYS, "CUDA_MODULE_LOADING", "CUDA_MODULE_DATA_LOADING", "MGBFS_CUDART_LIBRARY", "MGBFS_CUDA_LIB_DIR",
        ))
        transport = tuple(sorted((key, value) for key, value in env.items() if key.startswith("NCCL_")))
        settings = native, _stat_identity(native), device, startup, transport, family
        if self.worker is not None and settings[:-1] == self.worker_settings[:-1] and family != self.worker_settings[-1]:
            self._close_worker()
        if self.worker is None:
            worker_root = Path(tempfile.mkdtemp(prefix="worker-", dir=self.scratch)) / "resident"
            self.worker = Worker(native, env, self.placement.rank, device, worker_root, "generic")
            self.worker_settings = settings
        elif settings != self.worker_settings:
            raise RuntimeError("CLUSTER_RESIDENT_RUNTIME_OR_DEVICE_CHANGED")
        return self.worker

    def _close_worker(self):
        worker, self.worker = self.worker, None
        self._csr_resident_artifacts = None
        if worker is not None:
            worker.close()

    def launch_rank(self, command, env, log):
        worker = self._worker(command[0], env, int(env["LOCAL_RANK"]))
        offset = (worker.root / "worker.log").stat().st_size
        job = worker.submit(command[1], command[2:], env)
        job.receipt_log = log
        job.log_offset = offset
        return job

    def inventory(self, native, env, device, *, timeout=60):
        from .generic_session import resident_inventory
        worker = self._worker(native, env, device)
        return resident_inventory([worker], env, timeout, failure="CLUSTER_RESIDENT_INVENTORY_FAILED")[0]

    def _local_device(self):
        return _local_cuda_device(self.placement.local_rank, os.environ)

    def _prepare_delivery(self, executable):
        if (not getattr(self, "_managed_delivery", False) or self.placement.world == 1
                or hasattr(self, "_delivery_universal") or executable or os.environ.get("MGBFS_EXECUTABLE")):
            return
        from .native_assets import index_path

        if index_path().is_file() and not (index_path().parent / "_native/bin/mgbfs").is_file():
            self._dispatch({"mode": "native-delivery"}, None)

    def _agree_delivery(self, proposal):
        key = f"job/{self.sequence}/delivery/"
        self.store.put(key + str(self.placement.rank), proposal)
        if self.placement.rank == 0:
            votes = [self.store.get(key + str(i)) for i in range(self.placement.world)]
            if any(v["index"] != proposal["index"] for v in votes):
                raise RuntimeError("NATIVE_CLUSTER_ASSET_INDEX_MISMATCH")
            self.store.put(key + "choice", {"component": proposal["component"]
                           if all(v == proposal for v in votes) else None})
        return self.store.get(key + "choice")["component"]

    def _packet_address(self):
        return f"{socket.gethostbyname(self.placement.host)}:{self.placement.packet_port}"

    def _run(self, job, output):
        from contextlib import ExitStack

        # The coordinator's held traversal must outlive portfolio selection,
        # including the final production admission and the rank rendezvous.
        with ExitStack() as pilots:
            return self._run_job(job, output, pilots)

    def _run_job(self, job, output, pilots):
        received = time.monotonic()
        if job["mode"] == "native-delivery":
            from .native_assets import index_path, prepare_cluster_runtime

            self._delivery_universal = prepare_cluster_runtime(
                index_path(), self._local_device(), self._agree_delivery)
            return
        if job["mode"] == "csr":
            from ._external_csr import run_external_csr_job

            return run_external_csr_job(self, job, output)
        # Inventory intentionally preserves a parked CSR shard. Release it
        # before admitting a different workload, including a native solve.
        released_csr = self._csr_resident_artifacts is not None
        if released_csr:
            self._release_traversal_memory()
        from .graph_definition import GraphDefinition
        graph = GraphDefinition.from_dict(job["graph"])
        if job["mode"] == "solve":
            from .path_search import solve

            native_window = job.get("native_window")
            native_nearest = job.get("native_nearest") or job.get("native_forward_nearest")
            if native_window:
                return self._run_external_window(job, graph, output)
            if native_nearest:
                return self._run_external_nearest(job, graph, output)
            if self.worker is not None and not self.path_ran and not released_csr:
                self._release_traversal_memory()
            placement = self.placement
            distributed = {"rank": placement.rank, "world_size": placement.world, "timeout_seconds": 120,
                           "init_method": f"tcp://{placement.host}:{placement.path_port}", "persistent": True}
            self.path_ran = True
            started = job.get("path_started") if placement.rank == 0 else None
            return solve(graph, devices=(self._local_device(),), output=output, distributed=distributed,
                         _started=started, **job["options"])

        from .execution_selection import initial_selection_deadline
        from .process_control import profile_request_deadline

        # Absolute clocks are local to the coordinator. Peers receive a relative
        # lease and later clamp it to the coordinator's remaining discovery time.
        startup = job.get("selection_budget")
        inherited = (None if startup is None else startup["coordinator_deadline"]
                     if self.placement.rank == 0 else received + startup["seconds"])
        selection_deadline = initial_selection_deadline(job["tune"], job["max_seconds"], deadline=inherited)
        registry_deadline = inherited if inherited is not None else selection_deadline
        if registry_deadline is None and job.get("profile_registry") is not None:
            registry_deadline = profile_request_deadline(None, job["max_seconds"])
        self.close_path()
        if job.get("release_idle_traversal") and not released_csr:
            # The coordinator made the same handoff request for every rank.
            # The regular inventory collective follows all release ACKs.
            self._release_traversal_memory()
        from .api import _traversal_exchange_env
        from .traversal_receipt import completed_archive_rank_bytes
        from .autotune import _configuration_digest
        from .distributed_launch import _native_artifact_hashes, _owner_node_boot_id
        from .host_memory import (
            ColdHistoryBudget, HISTORY_TMPFS_CGROUP_ENV, HISTORY_TMPFS_ENV, HISTORY_TMPFS_GROUPS_ENV,
            STATE_ARCHIVE_DISK_ENV,
            cold_history_budgets, cold_history_inventory, grouped_tmpfs_history, parse_archive_disk_budget,
            tmpfs_history_budgets,
        )
        from .launch import (
            _COLD_HISTORY_ENV, _PACKET_ADDR, _PACKET_BIND, _PACKET_RING, _PACKET_RX,
            _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW,
            _require_memory_backend, run_graph,
        )
        from .memory_admission import (BITMAP_MIXED_INTERVAL_ABI, BITMAP_MIXED_INTERVAL_GENERATION_ABI,
                                       BITMAP_MIXED_INTERVAL_GENERATION_V2_ABI,
                                       BITMAP_OWNER_LAYOUT_ENV,
                                       BITMAP_WEIGHTED_GENERATION_ABI,
                                       BITMAP_WEIGHTED_ROTATION_ABI, BITMAP_WEIGHTED_ROTATION_MAX_DEGREE,
                                       BITMAP_WEIGHTED_ROTATION_MULTISET_MAX_DEGREE,
                                       COLD_HISTORY_TMPFS_ABI, COLD_HISTORY_TMPFS_CGROUP_ABI,
                                       COLD_HISTORY_TMPFS_GROUPS_ABI,
                                       DENSE_COLOR_BITS_ENV, LOCAL_DIRECT_RANK_ABI,
                                       DENSE_COLOR_ARMS, LOCAL_DIRECT_RANK_ARM, LOCAL_PULL_ARMS,
                                       DENSE_CYCLIC_PHASE_ENV, DENSE_PRIME_PHASE_ENV, DENSE_AFFINE_ENV, DENSE_AFFINE_LAYOUT_ENV, DENSE_AFFINE_BINARY_ENV, DENSE_AFFINE_SPARSE_ENV,
                                       DENSE_WEIGHTED_ROTATION_ARM,
                                       LOCAL_DIRECT_RANK_ENV, MIXED_INTERVAL_ENV, MIXED_INTERVAL_GENERATION_ENV,
                                       TraversalOutput,
                                       WEIGHTED_INTERVAL_ENV, WEIGHTED_ORDINAL_ENV, WEIGHTED_ROTATION_ENV,
                                       WEIGHTED_ROTATION_MULTISET_ENV,
                                       TraversalRequest, preliminary_traversal_candidates,
                                       cold_history_available, cold_history_coordinate_bytes,
                                       explicit_frontier_environment, mapped_hash_index_available,
                                       resolve_traversal_memory, weighted_generation_requested, weighted_interval_action,
                                       traversal_policy_environment, weighted_rotation_max_degree)
        from .native_distribution import native_runtime
        from .affine_packed import (PACKED_AFFINE_ABI, PACKED_DYNAMIC_PROGRAM_ABI, PACKED_WIDE_PAYLOAD_ABI,
                                   packed_limit_record, intersect_packed_limit_records)

        native, env = native_runtime(job["executable"], devices=(self._local_device(),))
        from .traversal_coordinates import certified_orbit_environment, CERTIFIED_ORBIT_BOUND_ENV
        env = certified_orbit_environment(graph, env, job.get("orbit_bounds"))
        if _PATH_SEGMENTED_NEAREST in env or _PATH_SEGMENTED_WINDOW in env:
            env = dict(env)
            env.pop(_PATH_SEGMENTED_NEAREST, None)
            env.pop(_PATH_SEGMENTED_WINDOW, None)
        try:
            capabilities = _require_memory_backend(native, env, "segmented24")
        except RuntimeError as error:
            if not str(error).startswith("NATIVE_MEMORY_BACKEND_UNAVAILABLE:"):
                raise
            capabilities = {}
        rank, world = self.placement.rank, self.placement.world
        prefix = f"job/{self.sequence}/memory-policy/"
        explicit_orbit = job.get("orbit_request")
        manual = dict(job.get("native_options") or {})
        transport = manual.pop("transport", None)
        packet_slots = manual.pop("packet_slots", None)
        policy_env = traversal_policy_environment(env)
        # Native generation V2 is an explicit protocol version, not a
        # WorkerPlan lowering. Agree it even when no automatic arm is built.
        if MIXED_INTERVAL_GENERATION_ENV in env:
            policy_env[MIXED_INTERVAL_GENERATION_ENV] = env[MIXED_INTERVAL_GENERATION_ENV]
        interval_generation_v2 = env.get(MIXED_INTERVAL_GENERATION_ENV) == "2"
        weighted_generation = weighted_generation_requested(env)
        if interval_generation_v2 or weighted_generation:
            generation_keys = ("MGBFS_SEGMENT_GENERATION_TRANSFER_ROWS", "MGBFS_SEGMENT_GENERATION_LINK_NS",
                               "MGBFS_SEGMENT_GENERATION_OVERLAP")
            policy_env.update((key, env[key]) for key in generation_keys if key in env)
        policy_env["exact_cold_history"] = _COLD_HISTORY_ENV[0] in env
        tmpfs_requested = HISTORY_TMPFS_ENV in env
        if tmpfs_requested:
            policy_env["exact_tmpfs_history"] = [env.get(_COLD_HISTORY_ENV[1]), env[HISTORY_TMPFS_ENV]]
        cold_history_limits = ([env.get(key) for key in _COLD_HISTORY_ENV[1:]]
                               if policy_env["exact_cold_history"] else None)
        if transport != "exact":
            if _PACKET_ADDR in env:
                policy_env[_PACKET_ADDR] = env[_PACKET_ADDR]
            if packet_slots is None:
                policy_env.update((key, env[key]) for key in (_PACKET_RING, _PACKET_RX) if key in env)
        if transport == "exact" or packet_slots is not None:
            for key in (_PACKET_RING, _PACKET_RX):
                policy_env.pop(key, None)
        policy_env["bounded_hash"] = env.get("MGBFS_SEGMENT_HASH_SERIES") != "0"
        policy_env["explicit_frontier_policy"] = explicit_frontier_environment(env)
        if manual.get("bitmap_pack4") is not None:
            policy_env.pop("MGBFS_SEGMENT_PACK4", None)
        if manual.get("bitmap_frontier") is not None:
            policy_env.pop("MGBFS_BITMAP_FRONTIER", None)
        if manual.get("bitmap_owner_layout") not in (None, "auto"):
            for key in BITMAP_OWNER_LAYOUT_ENV:
                policy_env.pop(key, None)
        elif manual.get("bitmap_owner_page") is not None:
            policy_env.pop(BITMAP_OWNER_LAYOUT_ENV[0], None)
        if manual.get("resident_alphabet8") is not None:
            policy_env.pop("MGBFS_SEGMENT_RESIDENT_ALPHABET8", None)
        if manual.get("segment_strategy") is not None:
            policy_env.pop("MGBFS_SEGMENT_STRATEGY", None)
        if transport is not None:
            policy_env.pop("MGBFS_SEGMENT_EXACT_EXCHANGE", None)
        if transport is None and _PACKET_ADDR not in env:
            policy_env["packet_bind_configured"] = _PACKET_BIND in env
        strategies = capabilities.get("segmented_strategies_v1")
        artifacts = _native_artifact_hashes(native, env) if world > 1 else None
        from ._topspin import (dihedral_request, dihedral_storage_candidates, prioritize_dihedral_capacity, dihedral_rank_edit_requests, dihedral_conjugate_candidate,
                               rotation_execution_candidates)

        automatic_execution = (job["tune"] == "auto" and not manual and transport is None and packet_slots is None
                               and not policy_env["explicit_frontier_policy"])
        save_all_states = job.get("state_archive_id") is not None
        output_contract = TraversalOutput.requested(save_all_states)
        if save_all_states:
            # The launch identity agrees on presence. Numeric limits are rank-local.
            policy_env[STATE_ARCHIVE_DISK_ENV] = STATE_ARCHIVE_DISK_ENV in env
        orbit = dihedral_request(graph, job["max_seconds"]) if automatic_execution else None
        rotations = (rotation_execution_candidates(graph, job["max_seconds"], job["preset"], env)
                     if automatic_execution and not save_all_states else {})
        orbit_identity = None
        two_way_interval_generation = (
            automatic_execution and not save_all_states and world == 2
            and graph.state_elements <= 64 and graph.action["kind"] == "permutation"
            and capabilities.get(BITMAP_MIXED_INTERVAL_GENERATION_ABI) is True
        )
        check_v2_topology = (interval_generation_v2 and 3 <= world <= 128
                             and capabilities.get(BITMAP_MIXED_INTERVAL_GENERATION_V2_ABI) is True)
        if (explicit_orbit is not None or orbit is not None or rotations
                or two_way_interval_generation or check_v2_topology) and not save_all_states:
            orbit_identity = _orbit_rank_devices(self._local_device(), env, registry_deadline)
        # Placement is a property of the ranks, independent of the action or ABI.
        owner_node = _owner_node_boot_id() if world > 1 and automatic_execution else None
        host_memory = None
        if (automatic_execution and job["preset"] == "maxmemory"
                and mapped_hash_index_available(capabilities, env, save_all_states=save_all_states)):
            from .host_memory import mapped_hash_inventory

            host_memory = mapped_hash_inventory()
        cold_history_storage = tmpfs_history_storage = None
        auto_history = (world > 1 and automatic_execution
                        and capabilities.get("segmented_exact_cold_history_rank_budget_v1") is True
                        and cold_history_available(capabilities, env, save_all_states=save_all_states))
        if auto_history:
            cold_history_storage = cold_history_inventory(output.parent if save_all_states else self.scratch)
            if cold_history_storage is not None and save_all_states and STATE_ARCHIVE_DISK_ENV in env:
                cold_history_storage = dict(cold_history_storage, archive_disk_limit=env[STATE_ARCHIVE_DISK_ENV])
        if (world > 1 and not save_all_states and (auto_history or tmpfs_requested)
                and capabilities.get(COLD_HISTORY_TMPFS_ABI) is True):
            root = env.get(_COLD_HISTORY_ENV[0]) if tmpfs_requested else "/dev/shm"
            if root is not None:
                tmpfs_history_storage = cold_history_inventory(root, medium="tmpfs")
        self.store.put(prefix + f"preflight/{rank}", {
            "features": [key for key, value in capabilities.items() if value is True],
            "strategies": [key for key, value in strategies.items() if value is True]
            if isinstance(strategies, dict) else [],
            "env": policy_env,
            "artifacts": artifacts,
            # This fingerprint covers rank-local environment controls, not
            # the coordinator's rooted proof before a possible projection.
            # The final prepared arm configuration hashes the bound itself.
            "execution_environment": _configuration_digest({k:v for k,v in env.items()
                if k != CERTIFIED_ORBIT_BOUND_ENV}) if automatic_execution and world > 1 else None,
            "archive_volume": (_archive_volume(output.parent, env)
                               if save_all_states and automatic_execution and world > 1 else None),
            "orbit_identity": orbit_identity,
            "owner_node": owner_node,
            "host_memory": host_memory,
            "cold_history_limits": cold_history_limits,
            "cold_history_storage": cold_history_storage,
            "tmpfs_history_storage": tmpfs_history_storage,
            "packed_limits": packed_limit_record(capabilities) if capabilities.get(PACKED_AFFINE_ABI) is True else {},
            "dihedral_modes": capabilities.get("dihedral_frontier_arena_modes", 0) or 0,
            BITMAP_WEIGHTED_ROTATION_MAX_DEGREE: weighted_rotation_max_degree(capabilities),
            BITMAP_WEIGHTED_ROTATION_MULTISET_MAX_DEGREE: weighted_rotation_max_degree(capabilities, multiset=True),
        })
        registry = job.get("profile_registry")
        from .profile_selection import registry_recovery_selection, registry_run_receipt

        profile_status = None
        if save_all_states and (not automatic_execution or world < 2):
            registry = None
        active_catalog = None
        if rank == 0:
            peers = [self.store.get(prefix + f"preflight/{peer}") for peer in range(world)]
            if world > 1 and any(peer["artifacts"]["cuda"] is None for peer in peers):
                raise RuntimeError("EXTERNAL_NATIVE_LIBRARY_IDENTITY_UNAVAILABLE")
            if any(peer["artifacts"] != artifacts for peer in peers):
                raise RuntimeError("EXTERNAL_GRAPH_NATIVE_OR_PARAMETERS_MISMATCH")
            features = sorted(set.intersection(*(set(peer["features"]) for peer in peers)))
            # Older executables include both quotas in the native collective
            # configuration. A new group only agrees on the history mode.
            cold_limits_agree = (
                "segmented_exact_cold_history_rank_budget_v1" in features
                or all(peer.get("cold_history_limits") == cold_history_limits for peer in peers)
            )
            agreement = {
                "strategies": sorted(set.intersection(*(set(peer["strategies"]) for peer in peers))),
                "features": features,
                "env_agrees": cold_limits_agree and all(peer["env"] == policy_env for peer in peers),
                "execution_environments": [peer["execution_environment"] for peer in peers],
                "archive_volumes": [peer.get("archive_volume") for peer in peers],
            }
            modes = 0
            if peers:
                modes = int(peers[0].get("dihedral_modes", 0))
                for peer in peers[1:]:
                    modes &= int(peer.get("dihedral_modes", 0))
            agreement["dihedral_modes"] = modes
            if PACKED_AFFINE_ABI in features:
                agreement["packed_limits"] = intersect_packed_limit_records(
                    [peer.get("packed_limits", {}) for peer in peers], dynamic=PACKED_DYNAMIC_PROGRAM_ABI in features,wide=PACKED_WIDE_PAYLOAD_ABI in features)
            if BITMAP_WEIGHTED_ROTATION_ABI in features:
                agreement[BITMAP_WEIGHTED_ROTATION_MAX_DEGREE] = min(
                    peer.get(BITMAP_WEIGHTED_ROTATION_MAX_DEGREE, 13) for peer in peers
                )
            agreement[BITMAP_WEIGHTED_ROTATION_MULTISET_MAX_DEGREE] = min(
                peer.get(BITMAP_WEIGHTED_ROTATION_MULTISET_MAX_DEGREE, 0) for peer in peers
            )
            owner_nodes = [peer.get("owner_node") for peer in peers]
            if all(owner_nodes):
                node_indexes = {node: index for index, node in enumerate(dict.fromkeys(owner_nodes))}
                agreement["owner_rank_nodes"] = [node_indexes[node] for node in owner_nodes]
            if ((two_way_interval_generation and BITMAP_MIXED_INTERVAL_GENERATION_ABI in features)
                    or (check_v2_topology and BITMAP_MIXED_INTERVAL_GENERATION_V2_ABI in features)):
                identities = [peer["orbit_identity"] for peer in peers]
                agreement["interval_generation_same_host"] = (
                    all(identities) and len({peer["boot"] for peer in identities}) == 1
                    and len({peer["pci"] for peer in identities}) == world
                )
            if host_memory is not None:
                from .memory_admission import mapped_hash_index_budget

                rows = [peer.get("host_memory") for peer in peers]
                agreement["mapped_hash_index_budget"] = mapped_hash_index_budget(rows) if all(rows) else 0
                agreement["snapshot_replay_budget"] = (
                    mapped_hash_index_budget(rows, ceiling=1 << 30) if all(rows) else 0)
            if cold_history_storage is not None and "segmented_exact_cold_history_rank_budget_v1" in features:
                observations = [peer.get("cold_history_storage") for peer in peers]
                budgets = cold_history_budgets(
                    observations, archive_state_elements=graph.state_elements if save_all_states else None,
                    history_coordinate_bytes=cold_history_coordinate_bytes(graph, dict.fromkeys(features, True)),
                ) if all(observations) else ()
                if budgets:
                    agreement["cold_history_budgets"] = [asdict(budget) for budget in budgets]
            if tmpfs_history_storage is not None and COLD_HISTORY_TMPFS_ABI in features:
                observations = [peer.get("tmpfs_history_storage") for peer in peers]
                budgets = tmpfs_history_budgets(observations, external=True)
                if not budgets and auto_history and {
                    COLD_HISTORY_TMPFS_GROUPS_ABI, COLD_HISTORY_TMPFS_CGROUP_ABI,
                    "segmented_exact_cold_history_rank_budget_v1", "segmented_network_agreement_v1",
                } <= set(features):
                    budgets, groups = grouped_tmpfs_history(observations)
                    if groups is not None:
                        agreement["tmpfs_history_groups"] = json.dumps(groups, sort_keys=True, separators=(",", ":"))
                if budgets:
                    agreement["tmpfs_history_budgets"] = [asdict(budget) for budget in budgets]
            if explicit_orbit is not None or orbit is not None or rotations:
                if save_all_states:
                    agreement["orbit_excluded"] = "UNSUPPORTED_ARCHIVE"
                else:
                    orbit_devices, orbit_reason = _same_host_orbit_devices([peer["orbit_identity"] for peer in peers])
                    if orbit_devices is not None:
                        agreement["orbit_devices"] = orbit_devices
                        agreement["rotations"] = rotations
                    else:
                        agreement["orbit_excluded"] = orbit_reason
            if (registry is not None and registry["source"] is None and agreement["env_agrees"]
                    and "segmented_network_agreement_v1" in features):
                from .profile_selection import load_activated_catalog

                active_catalog = load_activated_catalog(
                    registry, env, graph, startup_deadline=registry_deadline, save_all_states=save_all_states,
                )
                agreement["profile_discovery"] = {"matched": active_catalog is not None}
            if registry is not None and registry_deadline is not None:
                agreement["registry_remaining"] = max(0, registry_deadline - time.monotonic())
            self.store.put(prefix + "preflight", agreement)

        def coordinator_record(name):
            # Only the coordinator can commit a lookup or its fallback. Healthy
            # peers must not time out independently while that decision is pending.
            if registry is not None and rank != 0 and hasattr(self.store, "await_value"):
                return self.store.await_value(prefix + name, stop_key="error")
            return self.store.get(prefix + name)

        preflight = coordinator_record("preflight")
        if rank != 0 and "registry_remaining" in preflight:
            lease = time.monotonic() + preflight["registry_remaining"]
            registry_deadline = lease if registry_deadline is None else min(registry_deadline, lease)
        rotations = preflight.get("rotations", {})
        rank_nodes = preflight.get("owner_rank_nodes")
        if not preflight["env_agrees"]:
            raise RuntimeError("CLUSTER_MEMORY_POLICY_ENV_MISMATCH")
        capabilities = dict.fromkeys(preflight["features"], True)
        capabilities.update(preflight.get("packed_limits", {}))
        if weighted_generation:
            if world != 2 or save_all_states or weighted_interval_action(env) != "mixed":
                raise ValueError("BITMAP_WEIGHTED_GENERATION_REQUIRES_TWO_RANK_MIXED_PUSH")
            if capabilities.get(BITMAP_WEIGHTED_GENERATION_ABI) is not True:
                raise RuntimeError("BITMAP_WEIGHTED_GENERATION_NATIVE_ABI_MISSING")
        if interval_generation_v2:
            if not 3 <= world <= 128:
                raise ValueError("BITMAP_MIXED_INTERVAL_GENERATION_V2_GEOMETRY")
            if env.get(MIXED_INTERVAL_ENV) != "1" or save_all_states:
                raise ValueError("BITMAP_MIXED_INTERVAL_GENERATION_V2_REQUIRES_MIXED_INTERVAL")
            if capabilities.get(BITMAP_MIXED_INTERVAL_GENERATION_V2_ABI) is not True:
                raise RuntimeError("BITMAP_MIXED_INTERVAL_GENERATION_V2_NATIVE_ABI_MISSING")
            if not preflight.get("interval_generation_same_host"):
                raise RuntimeError("BITMAP_MIXED_INTERVAL_GENERATION_V2_REQUIRES_ONE_NODE_DISTINCT_GPUS")
        capabilities["segmented_strategies_v1"] = dict.fromkeys(preflight["strategies"], True)
        capabilities["dihedral_frontier_arena_modes"] = preflight.get("dihedral_modes", 0)
        if BITMAP_WEIGHTED_ROTATION_MAX_DEGREE in preflight:
            capabilities[BITMAP_WEIGHTED_ROTATION_MAX_DEGREE] = preflight[BITMAP_WEIGHTED_ROTATION_MAX_DEGREE]
        capabilities[BITMAP_WEIGHTED_ROTATION_MULTISET_MAX_DEGREE] = preflight.get(
            BITMAP_WEIGHTED_ROTATION_MULTISET_MAX_DEGREE, 0,
        )
        network = capabilities.get("segmented_network_agreement_v1") is True
        if save_all_states and (capabilities.get("graph_save_all_states_v1") is not True or not network):
            raise RuntimeError("CLUSTER_NATIVE_STATE_ARCHIVE_UNAVAILABLE: update all ranks")
        preset = job["preset"]
        pilot_refusal = output_contract.pilot_refusal(capabilities)

        def history_budget(medium):
            budgets = preflight.get(f"{medium}_history_budgets")
            if not budgets:
                return None
            budget = ColdHistoryBudget(**budgets[rank])
            if medium == "tmpfs" and preflight.get("tmpfs_history_groups") is not None:
                budget = replace(budget, tmpfs_group_manifest=preflight["tmpfs_history_groups"])
            return budget

        cold_budget, tmpfs_budget = history_budget("cold"), history_budget("tmpfs")
        if world > 1 and tmpfs_requested:
            if tmpfs_budget is None:
                return {"tmpfs_refusal": "EXACT_HISTORY_TMPFS_REQUIRES_SHARED_GROUP"}
            ram_request, file_request = map(parse_archive_disk_budget, policy_env["exact_tmpfs_history"])
            if ram_request is None or file_request is None:
                return {"tmpfs_refusal": "EXACT_HISTORY_TMPFS_INVALID_BUDGET"}
            if ram_request > tmpfs_budget.ram_bytes or file_request > tmpfs_budget.tmpfs_bytes:
                return {"tmpfs_refusal": "EXACT_HISTORY_TMPFS_EXCEEDS_SHARED_BUDGET"}
            if tmpfs_budget.tmpfs_cgroup_identity is not None:
                if capabilities.get(COLD_HISTORY_TMPFS_CGROUP_ABI) is not True:
                    return {"tmpfs_refusal": "EXACT_HISTORY_TMPFS_CGROUP_NATIVE_UNAVAILABLE"}
                env = dict(env)
                env.setdefault(HISTORY_TMPFS_CGROUP_ENV, tmpfs_budget.tmpfs_cgroup_identity)
        autotune = (not interval_generation_v2 and not weighted_generation
                    and (job["tune"] == "full" or (network and job["tune"] == "auto")))
        if transport is not None and not network:
            raise RuntimeError("CLUSTER_TRANSPORT_REQUIRES_SEGMENTED_NETWORK_RUNTIME")
        if preset == "maxmemory" and not network and explicit_orbit is None:
            raise RuntimeError("CLUSTER_MAXMEMORY_REQUIRES_SEGMENTED_NETWORK_RUNTIME: rebuild or update the native runtime")

        inventory = None
        refused_rank_evidence = []
        inventory_put_seconds = 0.0

        def load_inventory(refresh=False, *, receipt="post-pilot-inventory", deadline=None, admission_evidence=None):
            nonlocal inventory, inventory_put_seconds
            if inventory is not None and not refresh:
                return inventory
            label = prefix + (receipt if refresh else "inventory")
            wait = {} if deadline is None else {"deadline": deadline}
            probe = {}
            if deadline is not None:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    raise TimeoutError("CLUSTER_INVENTORY_DEADLINE")
                probe["timeout"] = min(60, remaining)
            inventory_env = dict(env, MGBFS_EXPERIMENTAL_SEGMENTED24="1", MGBFS_GENERIC_HISTORY="hash")
            local = dict(self.inventory(native, inventory_env, self._local_device(), **probe), hostname=socket.gethostname())
            if admission_evidence is not None:
                local["admission_evidence"] = admission_evidence
            before_put = time.perf_counter()
            self.store.put(label + f"/{rank}", local, **wait)
            if not refresh:
                inventory_put_seconds = time.perf_counter() - before_put
            if rank == 0:
                records = [self.store.get(label + f"/{peer}", **wait) for peer in range(world)]
                if admission_evidence is not None:
                    refused_rank_evidence[:] = [record.pop("admission_evidence") for record in records]
                self.store.put(label, records, **wait)
            inventory = self.store.get(label, **wait)
            return inventory

        discovery = preflight.get("profile_discovery")
        if discovery is not None and not discovery["matched"]:
            registry = None
        if job.get("consider_projection") and registry is None and network and automatic_execution:
            # The original matrix width conservatively covers archive storage.
            # Reuse the ordinary collective and keep the decoder on rank zero.
            load_inventory()
            if rank == 0:
                from .packed_projection_admission import native_packed_projection_query
                planner=native_packed_projection_query(native,capabilities,inventory,env,selection_deadline,
                    packet_address=self._packet_address if self.placement.packet_port is not None else None,
                    external_device=self._local_device() if world>1 else None,scratch=self.scratch,
                    orbit_bounds=job.get("orbit_bounds"))
                choice = job["choose_projection"](
                    inventory, capabilities, env, selection_deadline,
                    topology=(preflight.get("interval_generation_same_host", False), rank_nodes),native_plan_query=planner,
                )
                decision = {}
                if choice is not None:
                    projected, output = choice
                    decision = {"graph": projected.to_dict(), "digest": projected.digest()}
                self.store.put(prefix + "projection", decision)
            decision = coordinator_record("projection")
            if decision:
                graph = GraphDefinition.from_dict(decision["graph"])
                if graph.digest() != decision["digest"]:
                    raise RuntimeError("CLUSTER_PROJECTION_DIGEST_MISMATCH")
                job = dict(job, graph=decision["graph"],
                           orbit_bounds=dict(job.get("orbit_bounds", {}), graph_digest=graph.digest()))
                env = certified_orbit_environment(graph, env, job.get("orbit_bounds"))
                policy_env.pop(CERTIFIED_ORBIT_BOUND_ENV, None)
                if CERTIFIED_ORBIT_BOUND_ENV in env:
                    policy_env[CERTIFIED_ORBIT_BOUND_ENV] = env[CERTIFIED_ORBIT_BOUND_ENV]

        if explicit_orbit is not None:
            from ._topspin import admit_frontier

            orbit_devices = tuple(preflight.get("orbit_devices", ()))
            if not orbit_devices:
                return {"orbit_refusal": preflight["orbit_excluded"]}

            admit = None
            if explicit_orbit.get("orbit_kind") == "dihedral":
                orbit_inventory = load_inventory()

                def admit():
                    return admit_frontier(
                        graph, native, env, orbit_devices, explicit_orbit, orbit_inventory,
                        v2_available=capabilities.get("dihedral_frontier_v2") is True, memory_preset=preset,
                        dihedral_modes=capabilities["dihedral_frontier_arena_modes"],
                    )

            return self._dispatch_same_host_orbit(
                graph, output, native, env, orbit_devices, explicit_orbit, prefix, admit=admit,
            )

        recipe = expected = None
        if registry is not None and network:
            from .process_control import ProfileBudgetExpired, profile_budget, profile_response_timeout
            from .profile_selection import (RegistryCatalogError, RegistryRecipe, cluster_hardware, cluster_rank_hardware,
                                            select_registry_recipe)

            # Inventory is mandatory for both policies. Its elapsed time still
            # consumes the original lookup lease, including on a discovery hit.
            inventory = load_inventory()
            control_deadline = None
            try:
                with profile_budget(registry_deadline):
                    # One control exchange. Convert clocks once, before probing.
                    control_deadline = time.perf_counter() + profile_response_timeout(env)
                    metadata = cluster_rank_hardware(env, socket.gethostname(), device=inventory[rank]["device"])
                    self.store.put(prefix + f"profile-hardware/{rank}", metadata, deadline=control_deadline)
            except (ProfileBudgetExpired, TimeoutError):
                control_deadline = None
            if rank == 0:
                def hardware():
                    if control_deadline is None:
                        raise ProfileBudgetExpired("REGISTRY_RANK_HARDWARE_DEADLINE")
                    try:
                        metadata = [self.store.get(prefix + f"profile-hardware/{peer}",
                                                   timeout=max(0, control_deadline - time.perf_counter()),
                                                   deadline=control_deadline) for peer in range(world)]
                    except TimeoutError as error:
                        raise ProfileBudgetExpired("REGISTRY_RANK_HARDWARE_DEADLINE") from error
                    return cluster_hardware(metadata, inventory)

                try:
                    recipe, profile_status = select_registry_recipe(
                        registry, graph, preset, native, env, capabilities, registry_deadline,
                        hardware=hardware, inventory=load_inventory,
                        packet_address=self._packet_address if self.placement.packet_port is not None else None,
                        catalog=active_catalog, save_all_states=save_all_states,
                        archive_volumes=preflight.get("archive_volumes"),
                    )
                except RegistryCatalogError as error:
                    # Retire this request on every rank before raising to the
                    # caller. A bad input catalog leaves healthy workers usable.
                    refusal = {"registry_refusal": str(error)}
                    self.store.put(prefix + "profile-selection", refusal)
                    return refusal
                resolved = None
                if recipe is not None:
                    resolved = {"memory": dict(vars(recipe.memory), workers=vars(recipe.memory.workers)),
                                "settings": recipe.settings,
                                "geometry": recipe.evidence, "preset": recipe.preset,
                                "admission": recipe.admission}
                self.store.put(prefix + "profile-selection", {"recipe": resolved, "receipt": profile_status})
            else:
                # Only the coordinator may choose a recipe for this job.
                profile = coordinator_record("profile-selection")
                if "registry_refusal" in profile:
                    return profile
                profile_status = profile["receipt"]
                if profile["recipe"] is not None:
                    from .memory_admission import TraversalMemory, WorkerPlan

                    payload = profile["recipe"]
                    memory = dict(payload["memory"])
                    workers = WorkerPlan(**memory.pop("workers", {}))
                    recipe = RegistryRecipe(TraversalMemory(**memory, workers=workers), payload["settings"],
                                            payload["geometry"], payload["preset"], payload["admission"],
                                            archive=save_all_states)
        launch_preset = preset
        execution = execution_admission = None
        completed_counts = None
        execution_cache_key = None
        def resolve(arm_preset):
            return resolve_traversal_memory(
                graph, arm_preset, capabilities if network else {}, env, manual, load_inventory,
                default_backend="segmented24" if network else "legacy",
            )

        packet_address = self._packet_address if self.placement.packet_port is not None else None

        def launch_settings(memory, arm_preset, tuning, launch_env):
            options, launch_env = memory.compile_launch(launch_env)
            arm_transport = options.pop("transport", transport)
            if network:
                launch_env = _traversal_exchange_env(
                    launch_env, capabilities, world, arm_transport, arm_preset, tuning, packet_address,
                    packet_slots=packet_slots, external=True,
                )
            return dict(device=self._local_device(), executable=native, backend="generic", memory_backend=memory.backend,
                        memory_preset=arm_preset, segment_strategy=memory.strategy, _native_env=launch_env,
                        autotune=tuning, max_seconds=job["max_seconds"], **options)

        excluded = {}
        if preflight.get("orbit_excluded"):
            excluded["dihedral_dense"] = {"status": preflight["orbit_excluded"]}
        orbit_devices = tuple(preflight.get("orbit_devices", ()))

        selection_available = True
        if selection_deadline is not None:
            # All ranks share the same discovery deadline, even when a
            # peer spent more time in mandatory preflight or inventory.
            label = prefix + "selection-budget"
            if rank == 0:
                self.store.put(label, max(0, selection_deadline - time.monotonic()))
            remaining = self.store.get(label)
            if rank != 0:
                selection_deadline = min(selection_deadline, time.monotonic() + remaining)
            selection_available = remaining > 0
            if not selection_available:
                autotune = False

        if recipe is None and automatic_execution and not selection_available:
            raise TimeoutError("STARTUP_BUDGET_EXHAUSTED")
        prepare_registry_recovery = (recipe is not None and preset == "maxmemory" and automatic_execution
                                     and world > 1 and selection_available and network)
        if recipe is None or prepare_registry_recovery:
            dispatch_auto = (selection_available and autotune and network and not manual and transport is None and packet_slots is None
                             and not policy_env["explicit_frontier_policy"])
            if not dispatch_auto:
                memory = resolve(preset)
            else:
                from .distributed_launch import _cold_profile_inventory
                from .external_pilots import _EXECUTION_CONTROL_DRAIN_SECONDS
                from .traversal_catalog import TraversalCatalog

                # The remaining caller budget governs compilation and pilots. A
                # single existing drain grace covers control delivery, not analysis.
                catalog_control_deadline = (None if selection_deadline is None else time.perf_counter()
                                            + max(0, selection_deadline - time.monotonic())
                                            + _EXECUTION_CONTROL_DRAIN_SECONDS)

                def catalog_wait():
                    return ({} if catalog_control_deadline is None else
                            dict(timeout=max(0, catalog_control_deadline - time.perf_counter()),
                                 deadline=catalog_control_deadline))

                def agree_catalog(catalog, label, *, previous_put=None):
                    # Only use measurements from existing nonblocking writes.
                    # Waiting for a peer's inventory or compiler is not a network sample.
                    vote = {"digest": catalog.digest}
                    if previous_put is not None:
                        vote["control_seconds"] = min(previous_put, inventory_put_seconds)
                    before_put = time.perf_counter()
                    self.store.put(label + f"/{rank}", vote, deadline=catalog_control_deadline)
                    put_seconds = time.perf_counter() - before_put
                    remote_seconds = 0.0
                    if rank == 0:
                        votes = [self.store.get(label + f"/{peer}", **catalog_wait()) for peer in range(world)]
                        if any(row["digest"] != catalog.digest for row in votes):
                            raise RuntimeError("EXTERNAL_EXECUTION_CATALOG_MISMATCH")
                        if previous_put is not None:
                            from .distributed_launch import _execution_nodes
                            nodes = _execution_nodes(inventory, rank_nodes)
                            remote_seconds = max((row["control_seconds"] for row, node in zip(votes, nodes)
                                                  if node != nodes[0]), default=0.0)
                        self.store.put(label, catalog.digest, deadline=catalog_control_deadline)
                    if self.store.get(label, **catalog_wait()) != catalog.digest:
                        raise RuntimeError("EXTERNAL_EXECUTION_CATALOG_MISMATCH")
                    return put_seconds if previous_put is None else remote_seconds

                # Compilers may resolve memory lazily. Gather every row before
                # peers wait for the coordinator, rather than rendezvous inside it.
                load_inventory()
                compact_allowed = world > 1 and packet_address is not None
                request = TraversalRequest.build(
                    graph, preset, job["tune"], output_contract, capabilities, policy_env, manual,
                    world=world, compact_allowed=compact_allowed,
                    same_host=preflight.get("interval_generation_same_host", False), rank_nodes=rank_nodes,
                    max_seconds=job["max_seconds"], deadline=selection_deadline, inventory=inventory,
                )
                resources = dict(cold=cold_budget, tmpfs=tmpfs_budget)
                catalog_context = dict(artifacts=artifacts, preflight=preflight)
                # Keep collective membership identical on all ranks. Only
                # the coordinator tests its clock before publishing work.
                may_profile = not prepare_registry_recovery
                cold_inventory = _cold_profile_inventory(inventory)
                catalog_label = prefix + "execution-catalog"
                if rank == 0:
                    baseline = resolve(preset)
                    preliminary = preliminary_traversal_candidates(request, load_inventory)
                    candidate, geometry = preliminary.dense, preliminary.dense_geometry
                    excluded.update(preliminary.excluded)
                    # Admit the same legal recipes as the local consumer even
                    # when a comparable pilot is unavailable. Cold physical
                    # inventory and the result contract govern can_profile,
                    # not whether an exact alternative may fit and execute.
                    portfolio = True
                    configs = preliminary.compile(
                        baseline, resolve, balanced_key="balanced_default",
                        host_budget=lambda: preflight.get("mapped_hash_index_budget", 0),
                        cold_budget=cold_budget, tmpfs_budget=tmpfs_budget, excluded=excluded,
                    )
                    catalog = TraversalCatalog.freeze(
                        request, candidate, geometry, configs, excluded, baseline=baseline,
                        portfolio=portfolio, resources=resources, context=catalog_context,
                    )
                    self.store.put(catalog_label, catalog.wire(), deadline=catalog_control_deadline)
                # Decode on the coordinator too, so no peer retains a different
                # mutable object or independently deadline-pruned exact candidate.
                catalog = TraversalCatalog.receive(self.store.get(catalog_label, **catalog_wait()), request,
                                                   context=catalog_context)
                baseline, candidate, geometry, configs, catalog_excluded, portfolio = catalog.plans(resources)
                catalog_put_seconds = agree_catalog(catalog, catalog_label + "-agreement")
                excluded.update(catalog_excluded)
                memory = candidate if geometry is not None and geometry[1] else baseline
                if portfolio:
                    from .distributed_launch import (
                        _remote_control_budget,
                        bind_hash_recipe_replay, cache_external_execution_geometry, execution_cache_owner_pin_status,
                        profile_external_execution, readmit_external_execution, record_external_readmission,
                    )
                    from .execution_selection import order_execution_candidates, prefer_admitted_orbit
                    from .memory_admission import (
                        TraversalArm, bind_traversal_recipe, choose_traversal_fallback, ranked_dense_owner_arms,
                    )

                    # Only the coordinator owns clock decisions. A peer
                    # receives a relative response lease, never its timestamp.
                    from .execution_selection import portfolio_response_deadline

                    deadline = selection_deadline
                    if deadline is None:
                        lease_key = prefix + "portfolio-response-lease"
                        if rank == 0:
                            deadline = portfolio_response_deadline(None, configs, preset, env)
                            self.store.put(lease_key, max(0., deadline - time.monotonic()))
                        else:
                            deadline = time.monotonic() + self.store.get(lease_key)
                    certified = candidate if geometry is not None and geometry[1] else None
                    default = "balanced_default" if preset == "balanced" else "capacity_default"
                    if DENSE_WEIGHTED_ROTATION_ARM in configs:
                        # Admission checks the default and then the orbit on a shared deadline.
                        configs = {default: configs[default],
                                   DENSE_WEIGHTED_ROTATION_ARM: configs[DENSE_WEIGHTED_ROTATION_ARM], **configs}
                    owner_evidence = None
                    if (candidate is not None and compact_allowed
                            and candidate.launch_options.get("transport") == "compact"):
                        dense_preset = preset if certified is not None else "balanced"
                        ranks = load_inventory()
                        owner_label = prefix + "execution-owner-arm"
                        if rank == 0:
                            # Hostnames can differ on one kernel or collide across kernels.
                            # Without physical identity, charge every remote edge as cross-node.
                            nodes = rank_nodes if rank_nodes is not None else list(range(world))
                            owner_arms, owner_evidence = ranked_dense_owner_arms(
                                graph, candidate, geometry[0], capabilities, ranks, nodes,
                                deadline=deadline, relative_env=policy_env,
                            )
                            if owner_evidence is not None:
                                owner_evidence["rank_node_source"] = (
                                    "KERNEL_BOOT_ID" if rank_nodes is not None else "ASSUME_DISTINCT_RANK_NODES"
                                )
                            self.store.put(owner_label, {
                                "arms": {key: {"options": arm.memory.launch_options, "domain": arm.domain,
                                               "adjacent_rank": arm.memory.workers.adjacent_rank}
                                         for key, arm in owner_arms.items()},
                                "evidence": owner_evidence,
                            })
                        owner_choice = self.store.get(owner_label, **catalog_wait())
                        owner_evidence = owner_choice["evidence"]
                        for key, arm in owner_choice["arms"].items():
                            workers = replace(candidate.workers, adjacent_rank=arm["adjacent_rank"])
                            memory_option = replace(candidate, launch_options=arm["options"], workers=workers)
                            configs[key] = TraversalArm(memory_option, dense_preset, arm["domain"])

                    def prepare_arm(arm, preset_override=None):
                        prepare = "_prepare_execution_env" if world == 1 else "_prepare_external_env"
                        return run_graph(graph, None, **{prepare: True},
                                         **launch_settings(arm.memory, preset_override or arm.preset, False, env))

                    prepared_baseline = None
                    geometry_challengers = set()
                    if (world > 1 and may_profile and cold_inventory is not None and candidate is None
                            and orbit is None and not rotations and configs[default].memory.backend == "segmented24"):
                        from .distributed_launch import execution_geometry_arms

                        base = configs[default]
                        label = prefix + "execution-geometry-arms"
                        if rank == 0:
                            challengers = {}
                            if deadline > time.monotonic():
                                prepared_baseline = prepare_arm(base)
                                challengers = execution_geometry_arms(
                                    graph, native, base, prepared_baseline, cold_inventory, deadline,
                                    scratch=self.scratch,
                                )
                            self.store.put(label, {
                                key: {option: arm.memory.launch_options[option]
                                      for option in ("shards", "_batch", "owner_lanes")
                                      if option in arm.memory.launch_options}
                                for key, arm in challengers.items()
                            })
                        for key, options in self.store.get(label, **catalog_wait()).items():
                            memory_option = replace(base.memory, launch_options=dict(base.memory.launch_options, **options))
                            configs[key] = replace(base, memory=memory_option)
                            geometry_challengers.add(key)
                    # Owner/layout/geometry proposals are also coordinator-built.
                    # Confirm the complete executable snapshot before any native
                    # candidate or cached/admission-only selection can consume it.
                    final_catalog = TraversalCatalog.freeze(
                        request, candidate, geometry, configs, excluded, baseline=baseline,
                        portfolio=True, resources=resources, context=catalog_context,
                    )
                    remote_control_seconds = agree_catalog(
                        final_catalog, prefix + "execution-catalog-final-agreement", previous_put=catalog_put_seconds,
                    )
                    geometry_by_arm = {
                        key: (options.get("shards"), options.get("_batch"))
                        for key, arm in configs.items()
                        if (options := arm.memory.launch_options).keys() & {"shards", "_batch"}
                    }
                    geometry_options = {"geometry_by_arm": geometry_by_arm} if geometry_by_arm else {}
                    dense_domains = {key: arm.rank_domain for key, arm in configs.items() if arm.rank_domain is not None}
                    dense_recipes = {key: arm.recipe.evidence() for key, arm in configs.items()
                                     if arm.recipe is not None}
                    arm_envs = {
                        key: prepared_baseline if key == default and prepared_baseline is not None else prepare_arm(arm)
                        for key, arm in configs.items()
                    }
                    from .production_selection import warm_archive_choice, warm_capacity_proposal

                    warm_proposal = None
                    if (preset == "maxmemory" and automatic_execution and not prepare_registry_recovery
                            and "hash_index_mapped" in configs):
                        warm_proposal = warm_capacity_proposal(
                            configs, inventory, save_all_states=save_all_states, env=env,
                            snapshot_budget=preflight.get("snapshot_replay_budget", 0),
                        )
                    preflight_envs = arm_envs
                    if warm_proposal is not None:
                        proposal = warm_proposal[0]
                        preflight_envs = {**arm_envs, proposal.recipe.candidate: prepare_arm(proposal)}
                    if rank == 0:
                        self.store.put(prefix + "execution-admission", _preflight_execution_candidates(
                            graph, native, env, preflight_envs, inventory, orbit, orbit_devices,
                            self.scratch, deadline, dihedral_v2=capabilities.get("dihedral_frontier_v2") is True,
                            memory_preset=preset, dihedral_modes=capabilities.get("dihedral_frontier_arena_modes", 0),
                            **geometry_options,
                        ))
                    admission = self.store.get(prefix + "execution-admission")
                    excluded.update(admission["excluded"])
                    orbit = admission["orbit"]
                    admitted = admission["generic"]
                    if warm_proposal is not None and admitted.pop(warm_proposal[0].recipe.candidate, None) is not True:
                        warm_proposal = None

                    candidates = [key for key in configs if admitted.get(key)]
                    orbit_requests = dict(rotations) if orbit_devices else {}
                    if orbit is not None:
                        orbit, decoded_rank_edit = dihedral_rank_edit_requests(orbit,capabilities,env)
                        orbit_requests["dihedral_dense"] = orbit
                        if orbit.get("dihedral_abi") == 2:
                            for request in dihedral_storage_candidates(
                                    graph, native, env, orbit_devices, orbit, inventory,
                                    capabilities.get("dihedral_frontier_arena_modes", 0) or 0, deadline):
                                orbit_requests[f'dihedral_dense_{request["dihedral_bits"]}bit'] = request
                        if decoded_rank_edit is not None:
                            orbit_requests["dihedral_dense_decoded"] = decoded_rank_edit
                        grouped=dihedral_conjugate_candidate(orbit,capabilities,env,inventory)
                        if grouped is not None:
                            orbit_requests["dihedral_dense_conjugate"] = grouped
                    candidates.extend(orbit_requests)
                    # Dihedral frontiers passed their own live ABI/memory admission;
                    # rotation descriptors still require execution comparison.
                    admitted.update({key: True for key in orbit_requests if key not in rotations})
                    dense_default = "ranked_dense_product" if (certified is not None
                                                               and certified.workers.direct_rank == "1") else "ranked_dense"
                    fallback, safe_fallback = choose_traversal_fallback(
                        configs, admitted, candidates, rotations, default=default, balanced_key="balanced_default",
                        certified_dense=certified is not None, excluded=excluded,
                    )
                    from ._topspin import admitted_live_domains
                    live_domains = admitted_live_domains(candidates, orbit_requests)
                    candidates = order_execution_candidates(candidates, rotations, preset=preset,
                                                            live_domains=live_domains)
                    candidates = prioritize_dihedral_capacity(candidates, orbit_requests, preset, env)
                    orbit_result = None
                    if orbit_requests:
                        from ._topspin import traverse as orbit_traverse
                        from .gpu_memory import sample_local_peak
                        from .production_selection import LocalPilotResult

                        if rank == 0 and live_domains and not save_all_states:
                            orbit_result = LocalPilotResult(pilots, output)

                        def local_probe(key, target, depth, end, *, live_budget=None):
                            with sample_local_peak(orbit_devices, env) as measured:
                                report = orbit_traverse(
                                    graph, target, native, env, orbit_devices,
                                    dict(orbit_requests[key], max_seconds=None, pilot_layers=depth + 1,
                                         live_budget=live_budget), pilot_deadline=end,
                                )
                            if measured.get("samples", 0) >= 3 and not measured.get("error"):
                                report.update(
                                    physical_devices_by_rank=[f"{socket.gethostname()}:{pci}"
                                                              for pci in measured["pci_bus_ids_by_rank"]],
                                    physical_peak_scope=measured["scope"],
                                    physical_peak_bytes_by_rank=measured["peak_bytes_by_rank"],
                                    physical_baseline_bytes_by_rank=measured["baseline_bytes_by_rank"],
                                )
                            if live_budget is not None and orbit_result is not None:
                                orbit_result.capture_capacity(graph, key, target, report, fixed_completion=True)
                            return report
                        local_probe.live_domains = live_domains
                        local_probe.retain_live = bool(live_domains and not save_all_states)
                    else:
                        local_probe = None
                    can_profile = (pilot_refusal is None and len(candidates) > 1 and may_profile
                                   and cold_inventory is not None)
                    reused = None
                    volumes = preflight.get("archive_volumes") if save_all_states else None
                    archive_ready = not save_all_states or (volumes and len(volumes) == world and all(volumes))
                    cache_decision = None
                    if can_profile and world > 1 and archive_ready and not orbit_requests:
                        label = prefix + "execution-reuse"
                        if rank == 0:
                            recipes = []
                            # Automatic quotas fluctuate with unrelated writes. A GPU
                            # winner does not consume them. Bind a history winner to
                            # every rank's exact limits separately at lookup.
                            separate_limits = (preset == "balanced" and auto_history
                                               and not save_all_states and not tmpfs_requested)
                            for key in candidates:
                                arm = configs[key]
                                arm_env = arm_envs[key]
                                if separate_limits and arm.memory.workers.cold_history is not None:
                                    arm_env = {k: v for k, v in arm_env.items()
                                               if k not in (*_COLD_HISTORY_ENV[1:], HISTORY_TMPFS_ENV,
                                                            HISTORY_TMPFS_GROUPS_ENV)}
                                if save_all_states and arm.memory.workers.cold_history is not None:
                                    # The auto SSD directory can contain the job nonce.
                                    # Do not invalidate an in-memory plan when an unselected
                                    # disk competitor gets a different temporary quota.
                                    arm_env = {k: v for k, v in arm_env.items()
                                               if k not in _COLD_HISTORY_ENV and k != STATE_ARCHIVE_DISK_ENV}
                                recipes.append((
                                    key, arm.memory.backend, arm.memory.strategy, arm.preset, arm.rank_domain,
                                    arm.memory.launch_options, _configuration_digest(arm_env),
                                    arm.recipe.evidence() if arm.recipe else None,
                                ))
                            hardware = _execution_hardware_key(inventory)
                            pressure = execution_pressure(inventory)
                            history = preflight.get("cold_history_budgets")
                            tmpfs_history = preflight.get("tmpfs_history_budgets")
                            if volumes and history:
                                history = [{k: v for k, v in row.items() if k != "directory"} for row in history]
                            execution_cache_key = json.dumps([
                                graph.digest(), job["graph"].get("expected_max_unique_states"), coordinate_scope.get(),
                                preset, job["max_seconds"], fallback, artifacts, recipes,
                                output_contract.value, [row["identity"] for row in volumes] if volumes else None,
                                sorted(preflight["features"]), sorted(preflight["strategies"]),
                                preflight["execution_environments"], rank_nodes,
                                preflight.get("mapped_hash_index_budget"),
                                bool(history) if volumes else _history_cache_identity(history, separate_limits),
                                _history_cache_identity(tmpfs_history, separate_limits),
                                _history_group_identity(preflight.get("tmpfs_history_groups"), separate_limits),
                                hardware,
                            ], sort_keys=True)
                            matched_key = execution_cache_key
                            saved = self._execution_profiles.get(matched_key)
                            if saved is None and preset == "maxmemory" and geometry_challengers:
                                stable = _external_recovery_cache_key(execution_cache_key, geometry_challengers)
                                prior = self._execution_profiles.get(stable)
                                if (prior and prior.get("completed") is True and prior["selected"] in candidates
                                        and _can_share_external_recovery(
                                            prior["evidence"], prior["selected"], geometry_challengers,
                                            save_all_states=save_all_states)):
                                    saved, matched_key = prior, stable
                            refusal = None
                            if (saved is not None and separate_limits
                                    and configs[saved["selected"]].memory.workers.cold_history is not None
                                    and saved.get("history_limits") != (history, tmpfs_history)):
                                refusal = "HISTORY_BUDGET_CHANGED"
                                saved = None
                            if saved is not None and saved["evidence"].get("scope") == "EXTERNAL_ADMISSION_PREFIX":
                                # Prefix admission is no speed observation. Reconsider
                                # it when a pair fits the actual remaining request.
                                budget = _remote_control_budget(remote_control_seconds, deadline - time.monotonic())
                                if budget is None or budget["pair_fits"]:
                                    refusal = "REMOTE_COMPARISON_BUDGET_CHANGED"
                                    saved = None
                            if saved is not None and _cache_pressure_policy(
                                    saved.get("pressure"), pressure, preset,
                                    recovered=saved["evidence"].get("recovery_profile") is not None,
                                    completed=saved.get("completed")) == "REFUSE":
                                refusal = "MEMORY_PRESSURE_CHANGED"
                                saved = None
                            replay_arm = None
                            if saved is not None and saved["evidence"].get("recovery_profile") is not None:
                                from .recovery_profile import recovery_arm

                                replay_arm = recovery_arm(
                                    saved["evidence"]["recovery_profile"], configs, admitted, env=env,
                                    cluster_budget=preflight.get("snapshot_replay_budget", 0), world=world, save_all_states=save_all_states,
                                )
                                if replay_arm is None:
                                    refusal = "RECOVERY_RECIPE_NOT_ADMITTED"
                                    saved = None
                            if saved is not None and volumes:
                                # A recovered composite need not exist as a standalone catalog entry.
                                archive_arm = replay_arm if replay_arm is not None else configs[saved["selected"]]
                                cold = archive_arm.memory.workers.cold_history is not None
                                if cold and saved.get("history") != history:
                                    refusal = "HISTORY_BUDGET_CHANGED"
                                    saved = None
                                elif not _archive_replay_fits(saved.get("archive_rank_bytes"), volumes,
                                                              (history or []) if cold else None):
                                    refusal = "ARCHIVE_DISK_RESERVE_REFUSED"
                                    saved = None
                            changed = (_profile_miss_fields(self._execution_profiles, execution_cache_key)
                                       if saved is None and not refusal else [])
                            self.store.put(label, {"saved": saved, "refusal": refusal, "changed": changed})
                        lookup = self.store.get(label)
                        saved = lookup["saved"]
                        cache_decision = dict(status="MISS", reason=lookup["refusal"] or "REQUEST_IDENTITY_NOT_FOUND")
                        if lookup.get("changed"):
                            cache_decision["changed_fields"] = lookup["changed"]
                        if saved is not None:
                            # Reconstruct an optional smaller workspace against the
                            # same agreed catalog on every rank. Do not expose it to
                            # the current pilot portfolio if readmission fails.
                            recovery = saved["evidence"].get("recovery_profile")
                            restored_arm = None
                            if recovery is not None:
                                from .recovery_profile import recovery_arm

                                restored_arm = recovery_arm(
                                    recovery, configs, admitted, env=env,
                                    cluster_budget=preflight.get("snapshot_replay_budget", 0), world=world, save_all_states=save_all_states,
                                )
                                if restored_arm is None:
                                    raise RuntimeError("RECOVERY_CATALOG_MISMATCH")
                            live = load_inventory(refresh=True, receipt="reuse-inventory")
                            pressure_change = _cache_pressure_policy(
                                saved["pressure"], execution_pressure(live), preset, recovered=recovery is not None,
                                completed=saved.get("completed"))
                            if rank == 0:
                                from .process_control import ProfileBudgetExpired, profile_budget

                                plan = None
                                pressure = execution_pressure(live)
                                same_devices = hardware == _execution_hardware_key(live)
                                compatible_hardware = same_devices and pressure_change != "REFUSE"
                                refusal = None if compatible_hardware else (
                                    "MEMORY_PRESSURE_CHANGED" if same_devices else "HARDWARE_CHANGED")
                                if compatible_hardware:
                                    try:
                                        with profile_budget(deadline):
                                            replay_options = {}
                                            if (save_all_states and restored_arm is not None
                                                    and saved["geometry"].get("hash_archive_recipe")):
                                                replay_options["archive_context"] = dict(
                                                    save_all_states=True, environment=env,
                                                    rank_budget_capable=capabilities.get(
                                                        "graph_state_archive_rank_budget_v1") is True,
                                                    disk_free_bytes=min(v["free"] for v in volumes),
                                                )
                                            plan = readmit_external_execution(
                                                graph, native, (prepare_arm(restored_arm) if restored_arm is not None
                                                                else arm_envs[saved["selected"]]),
                                                live, self, saved["geometry"], **replay_options,
                                            )
                                            if replay_options and plan is not None:
                                                quotas = plan["hash_archive_readmission"]["quota_bytes_per_rank"]
                                                if not _archive_replay_fits(quotas, volumes):
                                                    plan = None
                                    except ProfileBudgetExpired:
                                        refusal = "READMISSION_TIMEOUT"
                                if plan is None or matched_key != execution_cache_key:
                                    self._execution_profiles.pop(matched_key, None)
                                if not compatible_hardware:
                                    # A later cold comparison uses the new budget.
                                    execution_cache_key = None
                                self.store.put(label + "-admission", plan)
                            reused = self.store.get(label + "-admission")
                            # Rank zero owns the cache and publishes the detailed reason.
                            miss_reason = refusal if rank == 0 else None
                            cache_decision = (dict(status="HIT", reason="LIVE_GEOMETRY_READMITTED")
                                              if reused is not None else
                                              dict(status="MISS", reason=miss_reason or "LIVE_GEOMETRY_REFUSED"))
                            if restored_arm is not None:
                                if reused is not None:
                                    configs[saved["selected"]] = restored_arm
                                    admitted[saved["selected"]] = True
                                    cache_decision = dict(status="HIT", reason="RECOVERY_RECIPE_READMITTED")
                                else:
                                    cache_decision = dict(status="MISS", reason="RECOVERY_GEOMETRY_REFUSED")
                            if save_all_states and reused is not None:
                                cache_decision = dict(status="HIT", reason="ARCHIVE_AND_GEOMETRY_READMITTED")
                            if reused is None:
                                cold_inventory = _cold_profile_inventory(live)
                                can_profile = cold_inventory is not None
                    if reused is not None:
                        choice = deepcopy(saved)
                        choice["evidence"].update(reused=True, excluded=excluded)
                        record_pressure_replay(choice["evidence"], pressure_change)
                        execution_admission = reused
                    elif (can_profile and save_all_states and archive_ready and preset == "maxmemory"
                          and automatic_execution and not prepare_registry_recovery and len(inventory) == world
                          and (resident_choice := warm_archive_choice(
                              configs, admitted, inventory, candidates, excluded, env,
                              admitted_joint=warm_proposal)) is not None):
                        choice = resident_choice
                    elif can_profile:
                        # Drop old traversal buffers once before a new portfolio.
                        # Compatible count probes can retain a healthy generation
                        # within the portfolio and report fresh inventory.
                        if not job.get("release_idle_traversal") and any(
                                row.get("cached_reusable_bytes") or row.get("pool_reusable_bytes")
                                for row in inventory):
                            self._release_traversal_memory()
                            load_inventory(refresh=True, receipt="pre-pilot-released-inventory",
                                           deadline=catalog_control_deadline)
                        if (preset in ("balanced", "maxmemory") and world > 1
                                and (save_all_states or output_contract.allows_layer_count_pilots)
                                and automatic_execution and not safe_fallback
                                and not prepare_registry_recovery and admitted.get("balanced_default") is True
                                and "MGBFS_PROFILE_TERMINAL_EVIDENCE_DEPTH" not in env):
                            geometry_options = dict(geometry_options)
                            geometry_options["archive_output" if save_all_states else "counts_output"] = output
                        if job.get("orbit_bounds"):
                            geometry_options = dict(geometry_options, orbit_bounds=job["orbit_bounds"])
                        choice = profile_external_execution(
                            graph, native, arm_envs, preset, fallback, inventory, self, deadline,
                            dense_domains=dense_domains, dense_recipes=dense_recipes, candidates=candidates, excluded=excluded,
                            admitted_fallback=safe_fallback, local_probe=local_probe,
                            archive_directory=output.parent if save_all_states else None,
                            remote_control_seconds=remote_control_seconds, rank_nodes=rank_nodes,
                            soft_deadline_capable=capabilities.get("graph_profile_soft_deadline_v1") is True,
                            owner_pin_capable=capabilities.get("graph_segmented_owner_pin_v1") is True,
                            **geometry_options,
                        )
                    else:
                        choice = {"selected": fallback, "evidence": {
                            "status": "ADMISSION_ONLY_UNVERIFIED" if safe_fallback else "INCONCLUSIVE",
                            "selected": fallback, "candidates": candidates, "excluded": excluded, "attempts": [],
                        }}
                        if safe_fallback:
                            choice["evidence"]["speed_status"] = "UNVERIFIED"
                        if pilot_refusal is not None:
                            choice["evidence"].update(pilot_skip_reason=pilot_refusal, speed_status="UNVERIFIED")
                        elif len(candidates) > 1 and cold_inventory is None:
                            choice["evidence"]["pilot_skip_reason"] = "COLD_INVENTORY_UNAVAILABLE"
                    execution = choice["evidence"]
                    completed_counts = choice.get("completed_counts")
                    if cache_decision is not None:
                        execution["cache_decision"] = cache_decision
                    execution["catalog_digest"] = final_catalog.digest
                    if owner_evidence is not None:
                        execution["owner_layout_screening"] = owner_evidence
                    selected = default if prepare_registry_recovery else prefer_admitted_orbit(preset, execution, orbit, world)
                    if not prepare_registry_recovery:
                        from .production_selection import select_native_plan

                        selected = select_native_plan(
                            execution, admitted, configs, preset, save_all_states=save_all_states,
                            warm_proposal=warm_proposal,
                        )
                        if warm_proposal is not None and selected == warm_proposal[0].recipe.candidate:
                            arm_envs[selected] = preflight_envs[selected]
                        if execution.get("pilot_capacity_replan"):
                            inventory = load_inventory(refresh=True, receipt="capacity-pilot-inventory")
                    if selected in orbit_requests:
                        return self._dispatch_same_host_orbit(
                            graph, output, native, env, orbit_devices, orbit_requests[selected], prefix, execution,
                            retained=orbit_result, work_deadline=selection_deadline if job["max_seconds"] else None,
                        )
                    geometry = choice.get("geometry") if selected == choice["selected"] else None
                    if geometry is None and selected in geometry_challengers:
                        shards, batch = geometry_by_arm[selected]
                        geometry = {"shards": shards, "batch": batch, "admission": None}
                    balanced_dense_env = None
                    if (may_profile and preset == "maxmemory" and geometry is None and certified is not None
                            and selected == fallback == dense_default):
                        balanced_env = prepare_arm(configs[selected], "balanced")
                        if _same_dense_storage(balanced_env, arm_envs[selected]):
                            balanced_dense_env = balanced_env
                    if completed_counts is not None:
                        from .distributed_launch import _direct_counts_trial, _recovered_counts_trial

                        recovered = (preset == "maxmemory"
                                     and admitted.get(selected) is True and geometry and not geometry.get("bitmap")
                                     and selected == execution.get("selected")
                                     and _recovered_counts_trial(execution, completed_counts, archive=save_all_states) is not None)
                        measured_winner = (not save_all_states and preset in ("balanced", "maxmemory")
                                           and execution.get("status") in ("MEASURED", "NO_ADMISSIBLE_MEMORY_GAIN")
                                           and completed_counts.get("candidate") == selected)
                        direct_first = (not save_all_states and preset == "balanced"
                                        and admitted.get(selected) is True and geometry and geometry.get("bitmap")
                                        and selected == execution.get("selected")
                                        and _direct_counts_trial(execution, completed_counts) is not None)
                        if (reused is not None or selected != choice["selected"] or not geometry
                                or (selected != "balanced_default" and not (measured_winner or direct_first or recovered))
                                or ("archive_output" if save_all_states else "counts_output") not in geometry_options):
                            raise RuntimeError("EXTERNAL_PILOT_PUBLICATION_MISMATCH")
                    elif reused is None and (geometry is not None or balanced_dense_env is not None):
                        # Every probe ended. Account for any retained worker arenas.
                        live = load_inventory(refresh=True)
                        if rank == 0:
                            if balanced_dense_env is not None:
                                selected_plan = _admit_balanced_dense(
                                    graph, native, balanced_dense_env, live, self.scratch, deadline=selection_deadline,
                                )
                            else:
                                selected_plan = readmit_external_execution(
                                    graph, native, arm_envs[selected], live, self, geometry)
                            self.store.put(prefix + "post-pilot-admission", selected_plan)
                        execution_admission = self.store.get(prefix + "post-pilot-admission")
                        if balanced_dense_env is not None:
                            if execution_admission is not None:
                                configs[selected] = replace(configs[selected], preset="balanced")
                                execution["fallback_reason"] = "CERTIFIED_DENSE_BALANCED_LIVE_ADMITTED"
                            else:
                                execution["fallback_reason"] = "CERTIFIED_DENSE_BALANCED_ADMISSION_UNAVAILABLE"
                        elif execution_admission is None:
                            raise RuntimeError(f"EXECUTION_LIVE_ADMISSION_REFUSED: {selected}")
                    if geometry is not None and execution_admission is not None:
                        if not bind_hash_recipe_replay(execution, geometry, execution_admission):
                            record_external_readmission(execution, geometry, execution_admission)
                    arm = configs[selected]
                    bind_traversal_recipe(execution, selected, arm)
                    if selected in {LOCAL_DIRECT_RANK_ARM, *LOCAL_PULL_ARMS}:
                        execution["local_direct_rank_domain"] = arm.rank_domain
                    if selected in DENSE_COLOR_ARMS:
                        execution["dense_color_rank_domain"] = arm.rank_domain
                    memory, launch_preset = arm.memory, arm.preset
                    # The execution portfolio owns this job's optional startup budget.
                    autotune = False
                    execution["launch_memory_preset"] = launch_preset
                    execution["launch_memory_backend"] = memory.backend
                    execution["launch_segment_strategy"] = memory.strategy
        if recipe is not None:
            memory, expected, launch_preset = recipe.memory, recipe.evidence, recipe.preset
            autotune = False
        autotune = autotune and output_contract.allows_layer_count_pilots
        prepared = {}
        if world > 1 and network:
            if inventory is not None:
                prepared["_external_inventory"] = inventory
            if recipe is not None:
                prepared["_external_admission"] = {"plan": recipe.admission, "artifacts": artifacts}
            elif execution_admission is not None:
                prepared.update(_external_admission={"plan": execution_admission, "artifacts": artifacts},
                                shards=execution_admission["plan"]["shards"], _batch=execution_admission["plan"]["batch"])
                if "segment_rows" in execution_admission:
                    prepared["segment_rows"] = execution_admission["segment_rows"]
            elif autotune and selection_deadline is not None:
                prepared["_external_profile_deadline"] = time.perf_counter() + (selection_deadline - time.monotonic())
        elif world == 1 and execution_admission is not None:
            prepared.update(shards=execution_admission["plan"]["shards"], _batch=execution_admission["plan"]["batch"])
        # Do not leak a registry arm's fixed geometry into a fresh capacity attempt.
        launch_env = env if recipe is None else dict(env, **recipe.settings)
        settings = launch_settings(memory, launch_preset, autotune, launch_env)
        if save_all_states:
            settings["save_all_states"] = True
            if execution_admission and execution_admission.get("hash_archive_readmission"):
                quota = execution_admission["hash_archive_readmission"]["quota_bytes_per_rank"][rank]
                settings["_native_env"] = dict(settings["_native_env"], **{STATE_ARCHIVE_DISK_ENV: str(quota)})
        if (output_contract.allows_layer_count_pilots and job["tune"] == "auto"
                and recipe is None and execution is None and selection_available
                and settings.get("bitmap_frontier", env.get("MGBFS_BITMAP_FRONTIER")) == "dense"):
            settings.setdefault("bitmap_owner_layout", "auto")
        settings.update(prepared)
        from .process_control import NativeGraphAdmissionError

        # run_external can certify a unanimous pre-seed refusal after every
        # previous rank process has exited. An archive needs an isolated
        # control namespace even before the first generation is sealed.
        recover_preseed = (preset == "maxmemory" and automatic_execution and execution is not None
                           and world > 1 and network and memory.backend in {"segmented24", "permutation_bitmap"})
        if recover_preseed:
            settings["_external_recover_preseed"] = True
            if save_all_states:
                settings["_external_attempt_token"] = job["state_archive_id"]
        preseed_error = None
        if completed_counts is None:
            settings["max_seconds"] = _production_seconds(
                self.store, prefix, rank, job["max_seconds"], selection_deadline)
        started = time.perf_counter()
        try:
            if completed_counts is not None and save_all_states:
                from .external_archive_pilot import publish_external_archive

                with completed_counts.pop("owner"):
                    report = publish_external_archive(
                        graph, output, execution, completed_counts, rank=rank, preset=preset,
                        store=self.store, prefix=prefix + "first-archive/",
                    )
            elif completed_counts is not None:
                from .distributed_launch import publish_external_counts

                report = publish_external_counts(graph, output, execution, completed_counts, rank=rank, preset=preset)
            else:
                report = run_graph(graph, output, **settings)
        except NativeGraphAdmissionError as error:
            from .execution_selection import EXECUTION_MEMORY_REFUSALS

            if (not recover_preseed or error.native_code not in EXECUTION_MEMORY_REFUSALS
                    or error.drained_rank_output != Path(output).absolute()):
                raise
            preseed_error, report = error, None
        if prepare_registry_recovery and recipe is not None:
            from .capacity_recovery import capacity_stop

            if (preseed_error is not None or capacity_stop(report)) and execution is not None:
                execution = registry_recovery_selection(recipe, configs, execution, save_all_states=save_all_states)
            else:
                execution = None
        if preset == "maxmemory" and automatic_execution and execution is not None and world > 1:
            from .capacity_recovery import (
                ExternalArchiveRecovery, capacity_stop, recovery_environment, recovery_geometry_options,
            )

            if preseed_error is not None or capacity_stop(report):
                archive = None
                if save_all_states:
                    archive = ExternalArchiveRecovery(
                        output, rank, graph.state_elements, preflight, lambda: _archive_volume(output.parent, env),
                        graph=graph,
                    )

                def admit_retry(key, live, end, quotas, retained):
                    arm = configs[key]
                    retry_env = recovery_environment(env, recipe, arm.memory)
                    prepared = {key: run_graph(
                        graph, None, _prepare_external_env=True,
                        **launch_settings(arm.memory, arm.preset, False, retry_env),
                    )}
                    if quotas is not None:
                        prepared[key] = dict(prepared[key], **{STATE_ARCHIVE_DISK_ENV: str(quotas[rank])})
                    result = _preflight_execution_candidates(
                        graph, native, env, prepared, live, None, (), self.scratch, end,
                        memory_preset=configs[key].preset, **recovery_geometry_options(key, configs[key], retained, graph),
                    )
                    reason = result["excluded"].get(key, {}).get("reason", "LIVE_ADMISSION_UNVERIFIED")
                    return result["generic"].get(key) is True, reason

                def run_retry(key, path, live, token, seconds, quota):
                    arm = configs[key]
                    options = launch_settings(arm.memory, arm.preset, False,
                                              recovery_environment(env, recipe, arm.memory))
                    if save_all_states:
                        options["save_all_states"] = True
                        options["_native_env"] = dict(options["_native_env"], **{STATE_ARCHIVE_DISK_ENV: str(quota)})
                    options.update(max_seconds=seconds, _external_inventory=live, _external_attempt_token=token,
                                   _external_recover_preseed=True)
                    return run_graph(graph, path, **options)

                if execution_cache_key is not None:
                    self._execution_profiles.pop(execution_cache_key, None)
                report, execution = self._recover_capacity(
                    output, prefix, report, execution, configs, admitted, started, settings["max_seconds"],
                    load_inventory, admit_retry, run_retry, archive=archive,
                    archive_capable=capabilities.get("graph_state_archive_rank_budget_v1") is True,
                    generators=graph.generator_count, env=env, preseed_error=preseed_error,
                    graph_digest=graph.digest(), graph_start=graph.start,
                )
                memory = configs[execution["selected"]].memory
        if recipe is None and execution is None and excluded:
            report["frontier_selection"] = {"status": "CANDIDATE_EXCLUSIONS", "excluded": excluded}
        if execution is not None:
            from .execution_selection import confirms_execution

            replay_confirmed = True
            live_admission = execution.get("live_admission") or {}
            if live_admission.get("status") == "HASH_RECIPE_READMITTED":
                # The actual rank plans must preserve the admitted recipe too;
                # a fresh map/capacity does not inherit the pilot's timing proof.
                replay_confirmed = bind_hash_recipe_replay(execution, geometry, report)
                execution["production_hash_recipe_confirmed"] = replay_confirmed
            execution["requested_result_contract"] = output_contract.value
            if save_all_states:
                if pilot_refusal is None:
                    execution["pilot_result_contract"] = output_contract.value
                else:
                    execution["archive_performance_status"] = "UNVERIFIED"
            execution["production_prefix_confirmed"] = confirms_execution(execution, report) and replay_confirmed
            if (execution.get("reused") is True and geometry is not None and geometry.get("cache_owner_pin")
                    and choice["selected"] == execution["selected"]):
                execution["production_cache_owner_pin_status"] = execution_cache_owner_pin_status(report, execution)
            report["execution_selection"] = execution
            if execution_cache_key is not None:
                self._execution_profiles.pop(execution_cache_key, None)
                archive_rank_bytes = completed_archive_rank_bytes(graph, output, report) if save_all_states else None
                if execution["status"] == "CAPACITY_REPLANNED":
                    learned = recovered_execution(
                        graph, report, execution, configs, preset=preset,
                        # A restart can change both physical headroom and the
                        # NCCL generation. Cache the winning live admission.
                        save_all_states=save_all_states, pressure=execution_pressure(inventory),
                    )
                    if learned is not None and save_all_states:
                        if not archive_rank_bytes or len(archive_rank_bytes) != world:
                            learned = None
                        else:
                            learned["archive_rank_bytes"] = archive_rank_bytes
                    if learned is None:
                        execution["cache_store"] = dict(status="NOT_STORED", reason="RECOVERY_UNVERIFIED")
                    else:
                        remember_execution(self._execution_profiles, execution_cache_key, learned)
                        execution["cache_store"] = dict(status="STORED", reason="COMPLETED_RECOVERY",
                                                        selected=learned["selected"])
                elif save_all_states and archive_pilot_failed(execution):
                    execution["cache_store"] = {"status": "NOT_STORED", "reason": "ARCHIVE_PILOT_FAILED"}
                elif ((execution["status"] in {"MEASURED", "NO_ADMISSIBLE_MEMORY_GAIN", "SMALL_NATIVE_COMPLETE",
                                               "VERIFIED_FULL_PILOT"}
                       or execution.get("scope") == "EXTERNAL_ADMISSION_PREFIX")
                        and report["status"] == "COMPLETE" and execution["production_prefix_confirmed"]
                        and (not save_all_states or (archive_rank_bytes and len(archive_rank_bytes) == world
                                                    and execution.get("production_archive_prefix_confirmed") is True))
                        and execution.get("production_geometry_confirmed") is True
                        and (not live_admission or (live_admission.get("status") == "HASH_RECIPE_READMITTED"
                                                   and live_admission.get("recipe_preserved") is True
                                                   and execution.get("production_hash_recipe_confirmed") is True))
                        and execution.get("production_cache_owner_pin_status") != "UNVERIFIED_NATIVE_PIN_RECEIPT"
                        and choice["selected"] == execution["selected"] and geometry is not None
                        and geometry.get("admission") is not None):
                    evidence = {key: value for key, value in execution.items()
                                if not key.startswith("production_") and key not in ("reused", "cache_decision")}
                    cached_geometry = cache_external_execution_geometry(
                        geometry, execution_admission, report, execution, arm_envs[execution["selected"]],
                        owner_pin_capable=capabilities.get("graph_segmented_owner_pin_v1") is True,
                    )
                    if (preset == "maxmemory" and _can_share_external_recovery(
                            evidence, execution["selected"], geometry_challengers, save_all_states=save_all_states)):
                        execution_cache_key = _external_recovery_cache_key(execution_cache_key, geometry_challengers)
                    self._execution_profiles[execution_cache_key] = deepcopy({
                        "selected": execution["selected"], "geometry": cached_geometry, "evidence": evidence,
                        "pressure": pressure, "completed": report.get("graph_digest") == graph.digest(),
                        "archive_rank_bytes": archive_rank_bytes,
                        "history": history if save_all_states and memory.workers.cold_history is not None else None,
                        "history_limits": (history, tmpfs_history) if separate_limits and
                                          configs[execution["selected"]].memory.workers.cold_history is not None else None,
                    })
                    if len(self._execution_profiles) > 32:
                        del self._execution_profiles[next(iter(self._execution_profiles))]
        if rank == 0 and world > 1:
            # Every contributing external rank agreed on this native pair
            # before probing or running. Reuse that evidence for a reused
            # pilot too. Analytic and coordinator-only paths return earlier.
            report["cluster_artifacts"] = {
                "scope": "rank_agreement", "world": world,
                "native_sha256": artifacts["native"],
                "cuda_library_sha256": artifacts["cuda"],
            }
        report["cluster_memory_backend"] = memory.backend
        report["cluster_memory_selection_reason"] = memory.reason
        if profile_status is not None:
            report["cluster_profile_registry"] = registry_run_receipt(
                profile_status, expected, report, graph=graph, output=output,
            )
        return report

    def _recover_capacity(self, output, prefix, report, execution, configs, admitted, started, seconds,
                          load_inventory, admit, launch, *, archive=None, archive_capable=False,
                          generators=None, env=None, preseed_error=None, graph_digest=None, graph_start=None):
        """Restart a drained, capacity-stopped external traversal on a fresh plan."""
        from hashlib import sha256
        import shutil
        from .capacity_recovery import (
            annotate_recovery, archive_restart_eligible, archive_retry_guard, attempt_record, capacity_stop, check_overlap,
            check_recovery_reference, counts_retry_evidence, preseed_attempt, preseed_candidates, recovery_portfolio,
            extend_hash_workspace, _archive_retry_source, _exchange_generation,
            recovery_selection,
        )
        from .execution_selection import EXECUTION_MEMORY_REFUSALS
        from .process_control import NativeGraphAdmissionError

        rank, world = self.placement.rank, self.placement.world
        output = Path(output)
        selected = execution["selected"]
        evidence_output = output if archive is None or rank == 0 else None
        # Keep the reference distributed with the original choice even
        # after a longer partial restart replaces the selected storage.
        initial = execution
        if preseed_error is not None:
            # There is no committed layer, not even the root. Do not create a
            # synthetic traversal or size the next workspace from a failed plan.
            code = preseed_error.native_code
            attempts = [preseed_attempt(selected, code)]
            if archive is not None:
                archive.require_preseed(output, preseed_error)
            pending = preseed_candidates(execution, configs, admitted, code, save_all_states=archive is not None)
            if archive is not None and not archive_capable:
                pending = []
            workspace = None
        else:
            check_recovery_reference(initial, report)
            attempts = [attempt_record(selected, report)]
            if archive is not None and not archive_capable:
                annotate_recovery(report, attempts).update(selected=selected, blocked="ARCHIVE_RANK_BUDGET_UNAVAILABLE")
                return report, execution
            pending, workspace = recovery_portfolio(
                report, execution, configs, admitted, save_all_states=archive is not None,
                generators=generators, env=env,
            )
        end = None if not seconds else started + seconds

        def remaining():
            return None if end is None else int(end - time.perf_counter())

        from .capacity_recovery import _snapshot_pressure, live_snapshot_arm
        from .host_memory import mapped_hash_inventory
        from .memory_admission import mapped_hash_index_budget

        expansion_key = original = None
        selected_index = 0 if report is not None else None
        expanded = None

        def agree(label, key, result, *, refusal=None, locator=None, root_rows=None):
            # run_external returns a merged receipt after closing its store.
            # No rank can publish or reuse a worker before every peer has
            # validated that same result and retired the old native command.
            nonlocal expanded, expansion_key, original
            # Spend one expansion on the first eligible stop, including a
            # composed plan reached after a different resource refusal.
            source = configs.get(key)
            # Each node contributes one shared allowance divided among its ranks.
            offer = None
            if (expanded is None and refusal is None and (archive is None or archive_capable)
                    and _snapshot_pressure(result, source)):
                host = mapped_hash_inventory()
                if host and live_snapshot_arm(source, env or {}, world, shared_budget=1 << 30) is not None:
                    offer = [host, source.memory.workers.hash_index_host_bytes]
            vote = [key, refusal, locator, workspace]
            if result is not None:
                vote.extend([result["status"], result.get("reason"), capacity_stop(result),
                             result.get("states_sha256"), sha256(json.dumps(result["layer_sizes"]).encode()).hexdigest()])
            deadline = time.perf_counter() + 30
            self.store.put(label + f"/{rank}", [vote, root_rows, offer], deadline=deadline)
            if rank == 0:
                votes = [self.store.get(label + f"/{peer}", deadline=deadline) for peer in range(world)]
                if any(peer_vote != vote for peer_vote, _, _ in votes):
                    raise RuntimeError("CLUSTER_CAPACITY_RECOVERY_RECEIPT_MISMATCH")
                roots = [rows for _, rows, _ in votes]
                if any(rows is not None for rows in roots):
                    if any(type(rows) is not int or rows not in (0, 1) for rows in roots) or sum(roots) != 1:
                        raise RuntimeError("CLUSTER_CAPACITY_ARCHIVE_ROOT_MISMATCH")
                else:
                    roots = None
                # A unanimous pre-seed memory refusal retires that generation
                # only. Keep the last committed result and re-admit the next
                # distinct storage plan under the same work deadline.
                offers = [item for _, _, item in votes]
                budget = 0
                if all(offers) and len({item[1] for item in offers}) == 1:
                    budget = mapped_hash_index_budget([item[0] for item in offers], ceiling=1 << 30)
                if budget and live_snapshot_arm(source, env or {}, world, shared_budget=budget) is not None:
                    pending.insert(0, key)
                else:
                    budget = 0
                retry = bool(pending and (capacity_stop(result) or result is None and refusal is not None)
                             and (refusal is None or refusal in EXECUTION_MEMORY_REFUSALS))
                expired = retry and end is not None and remaining() <= 0
                self.store.put(label, [retry and not expired, "WORK_DEADLINE" if expired else None, roots, budget],
                               deadline=deadline)
            retry, blocked, roots, budget = self.store.get(label, deadline=deadline)
            if budget and retry:
                expanded = live_snapshot_arm(source, env or {}, world, shared_budget=budget)
                if expanded is None:
                    raise RuntimeError("CLUSTER_CAPACITY_SNAPSHOT_PLAN_MISMATCH")
                expansion_key, original = key, source
            return retry, blocked, roots

        base = prefix + "capacity-recovery/"
        first_publication = None
        locator = archive.verify(output, report) if archive is not None and report is not None else None
        retry, blocked, _ = agree(base + "initial", selected, report, locator=locator,
                                  refusal=preseed_error.native_code if preseed_error is not None else None)
        archive_guard = None
        if archive is not None and not archive_capable:
            blocked = "ARCHIVE_RANK_BUDGET_UNAVAILABLE"
        while retry:
            # Keep the original arm through publication of the stopping trial.
            if expansion_key is not None:
                configs[expansion_key] = expanded
            if rank == 0 and archive is not None and report is not None and archive_guard is None:
                archive_guard = archive_retry_guard(output, report, graph_digest, locator=locator)
            label = base + str(len(attempts))
            self._release_traversal_memory()
            live = load_inventory(refresh=True, receipt=f"capacity-inventory-{len(attempts)}",
                                  deadline=time.perf_counter() + 30)
            if archive is not None:
                self.store.put(label + f"/volume/{rank}", archive.volume())
            if rank == 0:
                if archive is not None:
                    volumes = [self.store.get(label + f"/volume/{i}") for i in range(world)]
                proposal = None
                refusals = []
                budget = 30 if end is None else min(30, remaining())
                admission_end = time.monotonic() + budget
                while pending and time.monotonic() < admission_end and (end is None or remaining() > 0):
                    key = pending.pop(0)
                    quotas = None
                    if archive is not None:
                        quotas = archive.budgets(report, volumes, configs[key])
                        if quotas is None:
                            blocked = "ARCHIVE_RESTART_BUDGET_UNAVAILABLE"
                            refusals.append(dict(candidate=key, status="NOT_ADMITTED", reason=blocked))
                            continue
                    with counts_retry_evidence(attempts + refusals, key, execution["selected"], report,
                                               evidence_output, stage="READMISSION", archive_guard=archive_guard):
                        accepted, reason = admit(key, live, admission_end, quotas, report)
                    if not accepted:
                        refusals.append(dict(candidate=key, status="NOT_ADMITTED", reason=reason))
                        continue
                    left = remaining()
                    if left is None or left > 0:
                        proposal = dict(key=key, token=secrets.token_hex(16), seconds=left, quotas=quotas)
                    else:
                        blocked = "WORK_DEADLINE"
                    break
                if proposal is None and pending:
                    blocked = "WORK_DEADLINE" if end is not None and remaining() <= 0 else "ADMISSION_DEADLINE"
                self.store.put(label + "/launch", dict(proposal or {"blocked": blocked}, refusals=refusals))
            proposal = self.store.get(label + "/launch")
            attempts.extend(proposal["refusals"])
            blocked = proposal.get("blocked")
            if "key" not in proposal:
                # The coordinator exhausted one live inventory window, not
                # the traversal deadline. Each recorded refusal consumes a
                # distinct plan and advances the collective store keys.
                if blocked == "ADMISSION_DEADLINE" and proposal["refusals"]:
                    blocked = None
                    continue
                break
            key = proposal["key"]
            quota = proposal["quotas"][rank] if archive is not None else None
            # Stay on the output filesystem. Keep both directories on errors,
            # including a failed rollback, for recovery and rank diagnostics.
            staging = Path(tempfile.mkdtemp(prefix=f"mgbfs-capacity-{proposal['token']}-r{rank}-", dir=output.parent))
            target = staging / "result"
            with counts_retry_evidence(attempts, key, execution["selected"], report, evidence_output,
                                       stage="RETRY", archive_guard=archive_guard):
                try:
                    # Only rank zero builds the shared native launch document.
                    with _archive_retry_source(output, report, archive_guard, configs[key], env, external=True):
                        trial = launch(key, target, live, proposal["token"], proposal["seconds"], quota)
                except NativeGraphAdmissionError as error:
                    # A race with live pressure is recoverable only when the native
                    # store agreed on the same pre-seed refusal and drained every rank.
                    if error.native_code not in EXECUTION_MEMORY_REFUSALS or error.drained_rank_output != target.absolute():
                        raise
                    if archive is not None:
                        archive.require_preseed(target, error)
                    attempts.append(preseed_attempt(key, error.native_code))
                    retry, blocked, _ = agree(label + "/committed", key, report, refusal=error.native_code, locator=locator)
                    continue
                if report is not None:
                    check_overlap(report, trial)
                elif (trial.get("graph_digest") != graph_digest or not trial.get("layer_sizes")
                      or trial["layer_sizes"][0] != 1):
                    raise RuntimeError("CAPACITY_RECOVERY_PREFIX_MISMATCH")
                check_recovery_reference(initial, trial)
                attempts.append(attempt_record(key, trial))
                if expanded is not None and key == expansion_key:
                    attempts[-1]["snapshot_retry_limit_bytes_per_rank"] = int(
                        expanded.memory.workers.hash_index_host_bytes)
                if report is None and capacity_stop(trial):
                    # The first real traversal may stop after a committed layer.
                    # Its workspaces can now be resized using the observed cost.
                    pending, workspace = recovery_portfolio(
                        trial, recovery_selection(execution, key, configs[key]), configs, admitted,
                        save_all_states=archive is not None, generators=generators, env=env,
                    )
                    tried = {attempt["candidate"] for attempt in attempts}
                    pending = [candidate for candidate in pending if candidate not in tried]
                elif capacity_stop(trial):
                    workspace = extend_hash_workspace(
                        workspace, pending, attempts, trial, key, configs, admitted, generators, env)
                candidate = archive.verify(target, trial, quota) if archive is not None else None
                first = archive is not None and report is None
                root_rows = (archive.first_root_rows(target, trial, graph_start)
                             if first and trial["state_archive"]["layer_sizes"] else None)
                retry, blocked, roots = agree(label + "/committed", key, trial, locator=candidate, root_rows=root_rows)
            if first and roots is None:
                blocked = "ARCHIVE_RESTART_UNSEALED"
                break
            if archive is not None and report is not None and not archive_restart_eligible(report, trial):
                # The verified locator is shared. Every rank must retain or
                # publish the same generation, including its sealed boundary.
                blocked = "ARCHIVE_RESTART_UNSEALED"
                shutil.rmtree(staging)
                break
            if report is None or trial["status"] == "COMPLETE" or len(trial["layer_sizes"]) > len(report["layer_sizes"]):
                if archive is not None:
                    # A stale ACK rolls back the locator. A failed retirement
                    # can leave the new generation visible. Only attest the
                    # prior prefix if its original locator and files survive.
                    with counts_retry_evidence(attempts[:-1], key, execution["selected"], report,
                                               evidence_output, stage="PUBLISH", archive_guard=archive_guard):
                        evidence_dir = archive.publish(staging, proposal["token"], self.store, label + "/published",
                                                       first_manifest=candidate if first else None)
                    if first:
                        attempts[0]["evidence_directory"] = evidence_dir
                        first_publication = dict(
                            manifest_sha256=candidate, root_rows_by_rank=roots, quota_bytes_by_rank=proposal["quotas"],
                            completed_through_depth=trial["state_archive"]["completed_through_depth"],
                        )
                    selected_index = len(attempts) - 1
                    report, locator = trial, candidate
                    archive_guard = None
                    execution = recovery_selection(execution, key, configs[key])
                    continue
                # Counts have no archive locator. Keep rank zero's public
                # generation intact until all private rank swaps succeed.
                # An ambiguous commit leaves both directories for recovery.
                token = proposal["token"]
                ready = label + "/counts-ready/"
                committed = label + "/counts-committed"
                with counts_retry_evidence(attempts[:-1], key, execution["selected"], report,
                                           evidence_output if rank == 0 else None, stage="PUBLISH"):
                    if preseed_error is not None and (output / "failure-evidence").is_dir():
                        shutil.copytree(output / "failure-evidence", target / "failure-evidence")
                    if rank == 0:
                        deadline = time.perf_counter() + 30
                        for peer in range(1, world):
                            if self.store.get(ready + str(peer), deadline=deadline) != token:
                                raise RuntimeError("CLUSTER_CAPACITY_COUNTS_READY_MISMATCH")
                    _exchange_generation(target, output)
                if rank == 0:
                    self.store.put(committed, token)
                else:
                    self.store.put(ready + str(rank), token)
                    if self.store.get(committed) != token:
                        raise RuntimeError("CLUSTER_CAPACITY_COUNTS_COMMIT_MISMATCH")
                selected_index = len(attempts) - 1
                report = trial
                execution = recovery_selection(execution, key, configs[key])
            shutil.rmtree(staging)
        if report is None:
            preseed_error.capacity_attempts = attempts
            if blocked:
                preseed_error.capacity_blocked = blocked
            # _fail reports a peer error that takes priority over pending
            # control reads. Every rank must consume the final admission
            # refusals before any one can raise the original exception.
            evidence = sha256(json.dumps([attempts, blocked], sort_keys=True).encode()).hexdigest()
            deadline = time.perf_counter() + 30
            try:
                while True:
                    votes = self.store.exchange_ranks(base + "exhausted/", evidence, ranks=world, deadline=deadline)
                    if votes is not None:
                        if votes != [evidence] * world:
                            raise RuntimeError("CLUSTER_CAPACITY_RECOVERY_RECEIPT_MISMATCH")
                        break
                    time.sleep(.02)
            except RuntimeError as error:
                # A faster peer already verified all votes and raised this
                # exact refusal. Never mask a different control/rank failure.
                if str(error) != f"DISTRIBUTED_PEER_ERROR: {preseed_error}":
                    raise
            raise preseed_error
        if expanded is not None and "snapshot_retry_limit_bytes_per_rank" not in attempts[selected_index]:
            configs[expansion_key] = original
        receipt = annotate_recovery(report, attempts, selected=execution["selected"],
                                    selected_index=selected_index)
        if first_publication is not None:
            receipt["first_archive_publication"] = first_publication
        if workspace:
            receipt["workspace"] = workspace
        if blocked:
            receipt["blocked"] = blocked
        return report, execution

    def _release_traversal_memory(self):
        if self.worker is not None:
            release = self.worker.submit("release-memory", [], {})
            if release.wait(30):
                raise RuntimeError("CLUSTER_RESIDENT_MEMORY_HANDOFF_FAILED")
        self._csr_resident_artifacts = None

    def _dispatch_same_host_orbit(self, graph, output, native, env, devices, orbit, prefix, execution=None, *,
                                  admit=None, retained=None, work_deadline=None):
        from ._topspin import FrontierUnavailable, traverse
        from .execution_selection import confirms_execution

        def refused(reason):
            if execution is None:
                return {"orbit_refusal": reason}
            raise FrontierUnavailable(reason)

        rank, world = self.placement.rank, self.placement.world
        self._release_traversal_memory()
        self.store.put(prefix + f"orbit-ready/{rank}", True)
        label = prefix + "orbit-done"
        if rank != 0:
            state = self.store.await_value(label, stop_key="error")
            if not state["complete"]:
                return refused(state["reason"])
            return {}
        for peer in range(world):
            self.store.get(prefix + f"orbit-ready/{peer}")
        try:
            if admit is not None:
                orbit = admit()
            report = (retained.publish(execution) if retained is not None and execution is not None
                      and execution.get("final_round_skipped") == "COMPLETE_FIXED_DOMAIN" else None)
            if report is None:
                if work_deadline is not None:
                    orbit = dict(orbit, work_deadline=work_deadline)
                report = traverse(graph, output, native, env, devices, orbit)
        except FrontierUnavailable as error:
            self.store.put(label, {"complete": False, "reason": str(error)})
            return refused(str(error))
        report["cluster_memory_backend"] = report["backend"]
        if execution is not None:
            execution["production_prefix_confirmed"] = confirms_execution(execution, report)
            report.update(execution_selection=execution, cluster_memory_selection_reason="EXACT_SAME_HOST_EXECUTION_SELECTION")
        else:
            report["cluster_memory_selection_reason"] = "EXPLICIT_TOPSPIN_FRONTIER"
        self.store.put(label, {"complete": True})
        return report

    def _run_external_nearest(self, job, graph, output):
        from math import ceil
        from time import perf_counter
        from .launch import _require_memory_backend, _segmented_nearest_capability, run_graph
        from .path_search import (
            _active_path_targets, _deadline, _empty_native_path_receipt, _graph_and_targets, solve,
        )

        started = job.get("path_started") if self.placement.rank == 0 else None
        if started is None:
            started = perf_counter()
        self.close_path()
        native, env = _path_native_runtime(job, self._local_device())
        capabilities = _require_memory_backend(native, env, "segmented24")
        options = job["options"]
        direction = options.get("direction", "forward")
        bidirectional = direction == "bidirectional"
        if job.get("segmented_nearest"):
            capability = _segmented_nearest_capability(bidirectional)
        elif bidirectional:
            capability = "graph_path_nearest_bidirectional_v1"
        else:
            capability = "graph_path_nearest_distributed_v1"
        if capabilities.get(capability) is not True:
            raise RuntimeError("CLUSTER_NATIVE_DISTRIBUTED_NEAREST_UNAVAILABLE")
        graph, targets = _graph_and_targets(graph, None, options["targets"])
        from .cluster_path_coordinates import collective_path_inputs
        deadline = _deadline(options.get("max_seconds"), started)
        native_graph, roots, coordinates, coordinate_agreement = collective_path_inputs(
            self.store, f"job/{self.sequence}/path-coordinates/", self.placement.rank,
            self.placement.world, graph, targets, _active_path_targets(graph, targets, direction),
            preset=options.get("preset"), bidirectional=direction == "bidirectional",deadline=deadline)
        key = f"job/{self.sequence}/nearest-budget"
        if self.placement.rank == 0:
            self.store.put(key, None if deadline is None else max(0.0, deadline - perf_counter()))
        seconds = self.store.get(key)
        if seconds == 0:
            receipt = _empty_native_path_receipt("TIME_LIMIT")
        elif not roots:
            receipt = _empty_native_path_receipt()
        else:
            with tempfile.TemporaryDirectory(prefix="nearest-ranks-", dir=self.scratch) as directory:
                receipt = run_graph(
                    native_graph, Path(directory) / "result", device=self._local_device(), executable=native,
                    backend="generic", autotune=False, shards=1, _native_env=env,
                    max_seconds=None if seconds is None else ceil(seconds), _path_targets=roots,
                    _path_bidirectional=bidirectional, memory_preset=options.get("preset", "balanced"),
                )
                if coordinates is not None:
                    receipt = dict(receipt, native_path_coordinates=coordinates)
        if coordinate_agreement is not None:
            receipt=dict(receipt,native_path_coordinate_agreement=coordinate_agreement)
        if self.placement.rank != 0:
            return None
        devices = tuple(f"rank:{rank}" for rank in range(self.placement.world))
        return solve(graph, output=output, devices=devices, _native_receipt=receipt, _started=started, **options)

    def _window_rank_directory(self, lineage, witness):
        if lineage is not None:
            if self.placement.rank == 0:
                return tempfile.TemporaryDirectory(prefix="window-ranks-", dir=lineage)
            if witness is not None:
                path, token = witness
                expected = token.encode("ascii")
                try:
                    with Path(path).open("rb") as stream:
                        shared = stream.read(len(expected) + 1) == expected
                    if shared:
                        # Each rank owns its directory even on a shared mount.
                        return tempfile.TemporaryDirectory(prefix="window-ranks-", dir=lineage)
                except OSError:
                    pass
        return tempfile.TemporaryDirectory(prefix="window-ranks-", dir=self.scratch)

    def _run_external_window(self, job, graph, output):
        from math import ceil
        from time import perf_counter

        from .launch import _require_memory_backend, _require_segmented_path_capabilities, _window_shards, run_graph
        from .path_search import (
            _NATIVE_WINDOW_MAX_LENGTH, _active_path_targets, _deadline, _empty_native_path_receipt,
            _graph_and_targets, solve,
        )
        from .path_window_files import WindowOwnerFiles, serve_window_files

        rank, world = self.placement.rank, self.placement.world
        started = job.get("path_started") if rank == 0 else None
        if started is None:
            started = perf_counter()
        self.close_path()
        native, env = _path_native_runtime(job, self._local_device())
        options = job["options"]
        direction = options.get("direction", "forward")
        capabilities = _require_memory_backend(native, env, "segmented24")
        if job.get("segmented_window"):
            _require_segmented_path_capabilities(capabilities, direction == "bidirectional", window=True)
        elif capabilities.get(f"graph_path_window_{direction}_v1") is not True:
            raise RuntimeError("CLUSTER_NATIVE_WINDOW_UNAVAILABLE")
        graph, targets = _graph_and_targets(graph, None, options["targets"])
        from .cluster_path_coordinates import collective_path_inputs
        deadline = _deadline(options.get("max_seconds"), started)
        native_graph, roots, coordinates, coordinate_agreement = collective_path_inputs(
            self.store, f"job/{self.sequence}/path-coordinates/", self.placement.rank,
            self.placement.world, graph, targets, _active_path_targets(graph, targets, direction),
            preset=options.get("preset"), bidirectional=direction == "bidirectional",deadline=deadline)
        prefix = f"job/{self.sequence}/window/"

        with self._window_rank_directory(options.get("lineage_dir"),
                                         job.get("window_lineage_witness")) as directory:
            root = Path(directory)

            def launch(folder, config, seconds, *, window_d_min=None):
                return run_graph(
                    native_graph, root / folder, device=self._local_device(), executable=native,
                    backend="generic", autotune=False, shards=_window_shards(env), _native_env=env,
                    max_seconds=seconds, _path_targets=roots, _path_window=config,
                    _path_window_d_min=window_d_min,
                    _path_bidirectional=direction == "bidirectional",
                    memory_preset=options.get("preset", "balanced"),
                )

            if rank == 0:
                first_budget = None if deadline is None else max(0.0, deadline - perf_counter())
                self.store.put(prefix + "nearest-budget", first_budget)
            first_budget = self.store.get(prefix + "nearest-budget")
            if first_budget == 0:
                nearest = _empty_native_path_receipt("TIME_LIMIT")
            elif not roots:
                nearest = _empty_native_path_receipt()
            elif "marker_distance" in job:
                nearest = job["marker_distance"]
                if coordinates is not None:
                    nearest = dict(nearest, native_path_coordinates=coordinates)
            else:
                nearest = launch("nearest", None, None if first_budget is None else ceil(first_budget))
                if coordinates is not None:
                    nearest = dict(nearest, native_path_coordinates=coordinates)
            if coordinate_agreement is not None:
                nearest=dict(nearest,native_path_coordinate_agreement=coordinate_agreement)
            receipt = None
            stop_reason = None
            if nearest["status"] == "COMPLETE":
                if rank == 0:
                    remaining = None if deadline is None else max(0.0, deadline - perf_counter())
                    self.store.put(prefix + "remaining", remaining)
                remaining = self.store.get(prefix + "remaining")
                limit = nearest["d_min"] + options["extra_steps"]
                if remaining == 0:
                    stop_reason = "TIME_LIMIT"
                elif not 0 <= limit <= _NATIVE_WINDOW_MAX_LENGTH:
                    stop_reason = "LENGTH_RANGE"
                else:
                    budget = options.get("max_lineage_bytes")
                    rank_budget = ((1 << 64) - 1 if budget is None else budget) // world
                    config = {"max_length": limit, "disk_budget": rank_budget}
                    if direction == "bidirectional":
                        config["min_length"] = nearest["d_min"]
                    receipt = launch("window", config, None if remaining is None else ceil(remaining),
                                     window_d_min=nearest["d_min"])
            window_root = root / "window"
            files_prefix = prefix + "files/"
            if rank != 0:
                if receipt is not None:
                    serve_window_files(self.store, files_prefix, window_root, rank, receipt)
                return None
            devices = tuple(f"rank:{index}" for index in range(world))
            files = (WindowOwnerFiles(self.store, files_prefix, window_root, world, deadline)
                     if receipt is not None else nullcontext())
            with files as owner_files:
                return solve(graph, output=output, devices=devices, _started=started,
                             _native_window_data=(nearest, receipt, window_root, stop_reason),
                             _marker_distance=nearest if "marker_distance" in job and first_budget != 0 and roots else None,
                             _native_window_files=owner_files,
                             _output_reserved=job.get("window_output_reserved", False), **options)

    def close_path(self):
        if self.path_ran:
            import torch
            from .path_network import close_path_group

            close_path_group()
            torch.cuda.empty_cache()
            self.path_ran = False

    def _validate_session(self, session):
        self._check_generation()
        if session._devices is not None:
            raise ValueError("CLUSTER_DEVICE_PLACEMENT_IS_SET_BY_LAUNCHER")
        if session._gpus not in (None, self.placement.world):
            raise ValueError(f"CLUSTER_GPU_COUNT_MISMATCH: allocated {self.placement.world}")

    def traverse_csr(self, session, dataset, root, output, max_seconds, save_all_states):
        from ._external_csr import external_csr_command

        self._validate_session(session)
        if save_all_states and output is None:
            raise ValueError("CSR_CLUSTER_ARCHIVE_REQUIRES_SHARED_OUTPUT: pass output on a shared mount")
        destination = session._output(output)
        job = external_csr_command(dataset, root, max_seconds, self.placement.world, session._executable,
                                   archive_output=destination if save_all_states else None, tune=session._tune)
        return self._dispatch(job, destination)

    def traverse(self, session, graph, output, preset, max_seconds, *, native_options=None, save_all_states=False,
                 orbit_request=None, _selection_deadline=None, _release_idle_traversal=False, _orbit_bounds=None,
                 _choose_projection=None):
        self._validate_session(session)
        job = {"mode": "traverse", "graph": graph.to_dict(), "executable": None if session._executable is None else str(session._executable),
               "tune": "off" if native_options or orbit_request is not None else session._tune, "max_seconds": max_seconds,
               "preset": preset, "native_options": native_options}
        if _orbit_bounds:
            job["orbit_bounds"] = _orbit_bounds
        if _release_idle_traversal:
            job["release_idle_traversal"] = True
        from .execution_selection import initial_selection_deadline

        deadline = initial_selection_deadline(job["tune"], max_seconds, deadline=_selection_deadline)
        if job["tune"] != "auto" and not native_options and orbit_request is None:
            from .process_control import profile_request_deadline
            deadline = profile_request_deadline(_selection_deadline, max_seconds)
        if deadline is not None:
            job["selection_budget"] = {"coordinator_deadline": deadline,
                                       "seconds": max(0, deadline - time.monotonic())}
        if orbit_request is not None:
            job["orbit_request"] = orbit_request
        if save_all_states:
            job["state_archive_id"] = secrets.token_hex(16)
        if not native_options and orbit_request is None:
            from .profile_selection import registry_source

            registry = registry_source(session._profile_registry, session._profile_registry_sha256, os.environ)
            if registry is not None:
                job["profile_registry"] = registry
        if (_choose_projection is not None
                and (self.placement.world == 1 or self.placement.packet_port is not None)):
            job["consider_projection"] = True
            report = self._dispatch(job, output, choose_projection=_choose_projection)
        else:
            report = self._dispatch(job, output)
        if isinstance(report, dict) and "registry_refusal" in report:
            from .profile_selection import RegistryCatalogError

            raise RegistryCatalogError(report["registry_refusal"])
        if isinstance(report, dict) and orbit_request is not None and "orbit_refusal" in report:
            from ._topspin import FrontierUnavailable

            raise FrontierUnavailable(report["orbit_refusal"])
        if isinstance(report, dict) and "tmpfs_refusal" in report:
            raise RuntimeError(report["tmpfs_refusal"])
        return report

    def solve(self, session, graph, output, options):
        from .api import _require_compact_path_capabilities, _validate_compact_path_request
        from .launch import (_PACKET_ADDR, _PATH_COMPACT, _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW,
                             _require_memory_backend, _require_segmented_path_capabilities,
                             _require_segmented_nearest_world, _supports_segmented_path)
        from .native_distribution import native_runtime
        from .path_search import (
            _deadline, _empty_output_dir, _graph_and_targets, _path_options, _reserve_output,
            _auto_nearest_direction, _select_analytic_path, inverse_action, solve,
        )

        self._validate_session(session)
        graph, targets = _graph_and_targets(graph, None, options.get("targets"))
        options = dict(options, targets=targets)
        executable = None if session._executable is None else str(session._executable)
        mode = options.get("goal_mode", "nearest")
        direction = options.get("direction", "forward")
        _deadline(options.get("max_seconds"), 0.0)
        selection_started = time.perf_counter()
        if direction == "auto":
            plan = _auto_nearest_direction(graph, targets, mode)
            if options.pop("_default_direction", False):
                plan["source"] = "MAXMEMORY_DEFAULT"
            direction = options["direction"] = plan["selected"]
            options["_direction_selection"] = plan
        _path_options(**{
            name: options[name] for name in (
                "direction", "goal_mode", "extra_steps", "preset", "max_paths", "max_output_bytes",
                "max_lineage_bytes", "lineage_cache_bytes",
            ) if name in options
        })
        setting = os.environ.get("MGBFS_NATIVE_DISTRIBUTED_NEAREST")
        path_setting = os.environ.get(_PATH_SEGMENTED_WINDOW if mode == "window" else _PATH_SEGMENTED_NEAREST)
        started = deadline = None
        proof = None
        if self.placement.rank == 0:
            deadline, analytic, proof = _select_analytic_path(
                graph, mode, options.get("max_seconds"), selection_started, tune=session._tune,
                extra_steps=options.get("extra_steps", 0),
                native_requested=setting == "1" or path_setting == "1" or os.environ.get(_PATH_COMPACT) == "1",
                target_count=len(targets), targets=targets, session=session, direction=direction,
            )
            started = selection_started if deadline is not None else None
            if analytic:
                # Workers remain parked on the same command while the
                # coordinator writes the normal path artifact.
                return solve(graph, output=output, _started=selection_started, **analytic, **options)
        self._prepare_delivery(executable)
        segmented_nearest = mode == "nearest" and path_setting == "1"
        if segmented_nearest:
            _require_segmented_nearest_world(self.placement.world)
        segmented_window = mode == "window" and path_setting == "1"
        segmented = segmented_nearest or segmented_window
        compact = not segmented and os.environ.get(_PATH_COMPACT) == "1"
        if segmented_nearest and setting == "0":
            raise ValueError("NATIVE_PATH_SEGMENTED_NEAREST_DISTRIBUTED_DISABLED")
        if compact or segmented_window:
            _validate_compact_path_request(self.placement.world, setting != "0")
        if direction == "bidirectional" and graph.action["kind"] == "matrix":
            inverse_action(graph)
        capabilities = None
        if (not compact and not segmented and path_setting is None and setting != "0"
                and graph.generator_count < 0x7fff_ffff and self.placement.world > 1
                and self.placement.packet_port is not None):
            # A failed probe is not a capability report. Propagate its diagnostic
            # before reserving output or dispatching a different solver.
            native, env = native_runtime(executable, devices=(self._local_device(),))
            capabilities = _require_memory_backend(native, env, "segmented24")
            if (capabilities.get("segmented_network_agreement_v1") is True
                    and _supports_segmented_path(capabilities, direction == "bidirectional", window=mode == "window")):
                segmented = True
                segmented_window = mode == "window"
                segmented_nearest = mode == "nearest"
        use_native = False
        compact_address = None
        if compact or segmented:
            if graph.generator_count >= 0x7fff_ffff:
                mode_name = "SEGMENTED_WINDOW" if segmented_window else "SEGMENTED_NEAREST" if segmented_nearest else "COMPACT"
                raise RuntimeError(f"NATIVE_PATH_{mode_name}_UNAVAILABLE_FOR_QUERY")
            if capabilities is None:
                native, env = native_runtime(executable, devices=(self._local_device(),))
                capabilities = _require_memory_backend(native, env, "segmented24")
            compact_address = env.get(_PACKET_ADDR)
            if compact_address is None and self.placement.packet_port is not None:
                compact_address = self._packet_address()
            if not compact_address:
                raise ValueError("NATIVE_PATH_COMPACT_REQUIRES_EXTERNAL_PACKET_ADDR")
            if segmented:
                _require_segmented_path_capabilities(capabilities, direction == "bidirectional", window=segmented_window)
                if capabilities.get("segmented_network_agreement_v1") is not True:
                    raise RuntimeError("NATIVE_SEGMENTED_NETWORK_AGREEMENT_UNAVAILABLE")
            else:
                _require_compact_path_capabilities(capabilities, direction=direction, window=mode == "window")
            use_native = True
        elif (setting != "0" and mode in ("nearest", "window")
                and direction in ("forward", "bidirectional") and graph.generator_count < 0x7fff_ffff):
            if setting == "1":
                use_native = True
            else:
                if mode == "window":
                    capability = f"graph_path_window_{direction}_v1"
                elif direction == "bidirectional":
                    capability = "graph_path_nearest_bidirectional_v1"
                else:
                    capability = "graph_path_nearest_distributed_v1"
                if capabilities is None:
                    native, env = native_runtime(executable, devices=(self._local_device(),))
                    capabilities = _require_memory_backend(native, env, "segmented24")
                use_native = capabilities.get(capability) is True
        use_window = use_native and mode == "window"
        use_native = use_native and mode == "nearest"
        if deadline is not None and time.perf_counter() >= deadline:
            return solve(graph, output=output, _started=started, _selection_timed_out=True, **options)
        if not (use_native or use_window):
            raise RuntimeError("NATIVE_PATH_NO_COMPATIBLE_PLAN")
        output = Path(output).resolve()
        lineage = Path(options["lineage_dir"]).resolve() if options.get("lineage_dir") is not None else None
        if lineage is not None:
            options["lineage_dir"] = os.fspath(lineage)
        if use_window:
            _reserve_output(output, graph, lineage=lineage)
        else:
            _empty_output_dir(output)
        job = {"mode": "solve", "graph": graph.to_dict(), "options": options,
               "native_nearest": use_native, "native_window": use_window,
               "window_output_reserved": use_window, "executable": executable}
        if (use_window and session._tune == "auto" and options.get("preset") in ("maxmemory", "max_capacity")
                and path_setting is None and setting != "1" and not compact and proof is not None):
            job["marker_distance"] = proof.window_distance(graph, targets)
        if started is not None:
            # Only rank 0's process can interpret its monotonic timestamp.
            job["path_started"] = started
        if compact_address is not None:
            job["compact_path_packet_address"] = compact_address
        if segmented_nearest:
            job["segmented_nearest"] = True
        if segmented_window:
            job["segmented_window"] = True
        if use_window and lineage is not None:
            # A common path can refer to different disks on different nodes.
            # Keep the witness readable until the workers have retired the job.
            with tempfile.TemporaryDirectory(prefix=".window-placement-", dir=lineage) as directory:
                witness = Path(directory) / "token"
                token = secrets.token_hex(16)
                witness.write_bytes(token.encode("ascii"))
                job["window_lineage_witness"] = os.fspath(witness), token
                return self._dispatch(job, output)
        return self._dispatch(job, output)

    def _check_generation(self):
        if self.failure is not None:
            raise RuntimeError(f"CLUSTER_GENERATION_CLOSED: {self.failure}")

    def _fail(self, error):
        if self.failure is None:
            self.failure = str(error)
            try:
                self.store.report_error(error, self.placement.world)
            except Exception:
                pass
            try:
                self._close_worker()
            except Exception:
                pass

    def _dispatch(self, job, output, *, choose_projection=None):
        self._check_generation()
        if job["mode"] != "native-delivery":
            self._prepare_delivery(job.get("executable"))
        if job["mode"] == "traverse" and "selection_budget" in job:
            # Native delivery precedes command publication and spends the lease.
            budget = job["selection_budget"]
            budget["seconds"] = max(0, budget["coordinator_deadline"] - time.monotonic())
        key = f"job/{self.sequence}/"
        try:
            self.store.put(key + "command", job)
            if choose_projection is not None:
                job = dict(job, choose_projection=choose_projection)
            result = self._run(job, output)
            if job.get("native_window"):
                from time import perf_counter
                from .path_window_files import WINDOW_DRAIN_SECONDS

                self._acknowledge(key, deadline=perf_counter() + WINDOW_DRAIN_SECONDS)
            else:
                self._acknowledge(key, deadline=self._csr_retirement_deadline(job))
            return result
        except BaseException as error:
            self._fail(error)
            raise

    def _acknowledge(self, key, *, deadline=None):
        wait = {} if deadline is None else {"deadline": deadline}
        self.store.put(key + f"done/{self.placement.rank}", True, **wait)
        if self.placement.rank == 0:
            for rank in range(self.placement.world):
                self.store.get(key + f"done/{rank}", **wait)
            self.store.release_prefix(key)
        self.sequence += 1

    @staticmethod
    def _csr_retirement_deadline(job):
        if job["mode"] == "csr":
            from ._external_csr import CSR_CONTROL_DRAIN_SECONDS

            return time.perf_counter() + CSR_CONTROL_DRAIN_SECONDS
        return None

    def serve(self):
        while True:
            key = f"job/{self.sequence}/"
            job = self.store.await_value(key + "command", stop_key="error")
            if job is None:
                self._acknowledge(key)
                return
            archive_id = job.get("state_archive_id")
            if archive_id is not None:
                from .artifact_paths import artifact_path

                if (not isinstance(archive_id, str) or len(archive_id) != 32 or not archive_id.isascii()
                        or any(character not in "0123456789abcdef" for character in archive_id)):
                    raise RuntimeError("CLUSTER_STATE_ARCHIVE_IDENTITY_INVALID")
                folder = artifact_path("state-archives") / archive_id / f"worker-{self.placement.rank}"
                self._run(job, folder)
            else:
                with tempfile.TemporaryDirectory(prefix="job-", dir=self.scratch) as temporary:
                    self._run(job, Path(temporary) / "result")
            self._acknowledge(key, deadline=self._csr_retirement_deadline(job))

    def stop(self):
        self._check_generation()
        key = f"job/{self.sequence}/"
        self.store.put(key + "command", None)
        self._acknowledge(key)


@contextmanager
def _cluster_scope(placement, idle_timeout):
    previous = {}
    settings = {"RANK": str(placement.rank), "LOCAL_RANK": str(placement.local_rank),
                "WORLD_SIZE": str(placement.world), "MASTER_ADDR": placement.host,
                "MASTER_PORT": str(placement.native_port - 1), "MGBFS_CONTROL_PORT": str(placement.native_port),
                "MGBFS_RUN_ID": placement.session_id}
    for key, value in settings.items():
        previous[key] = os.environ.get(key)
        os.environ[key] = value
    try:
        with tempfile.TemporaryDirectory(prefix="mgbfs-cluster-", dir=os.environ.get("MGBFS_GENERIC_SESSION_LOG_ROOT")) as scratch:
            store = ControlStore(placement.host, placement.coordinator_port, placement.rank,
                                 placement.session_id, idle_timeout, os.environ.get("MGBFS_CONTROL_TOKEN", ""))
            cluster = Cluster(placement, store, scratch)
            cluster._managed_delivery = True
            token = _active.set(cluster)
            try:
                yield cluster
            except BaseException as error:
                cluster._fail(error)
                raise
            finally:
                _active.reset(token)
                try:
                    try:
                        cluster.close_path()
                    finally:
                        cluster._close_worker()
                finally:
                    store.close()
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _run_script(script, args):
    previous = sys.argv
    sys.argv = [str(script), *args]
    try:
        try:
            runpy.run_path(str(script), run_name="__main__")
        except SystemExit as error:
            if error.code not in (0, None):
                raise
    finally:
        sys.argv = previous


def main(argv=None):
    parser = argparse.ArgumentParser(prog="multigpubfs cluster", description=__doc__)
    parser.add_argument("--idle-timeout", type=int, default=3600)
    parser.add_argument("script", type=Path, help="Python script executed on rank zero")
    parser.add_argument("script_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.idle_timeout < 1:
        parser.error("--idle-timeout must be positive")
    placement = Placement.from_environment(os.environ)
    if placement.world == 1:
        return _run_script(args.script, args.script_args)
    with _cluster_scope(placement, args.idle_timeout) as cluster:
        if placement.rank != 0:
            cluster.serve()
        else:
            _run_script(args.script, args.script_args)
            cluster.stop()
