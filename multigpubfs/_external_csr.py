"""Dispatch explicit CSR against rank-local shards in an existing cluster."""

import json
from math import isfinite
from pathlib import Path
import re
import secrets
import subprocess
import tempfile
import time

from .csr import (
    CsrDataset, CsrShard, _HEADER, _csr_batch, _csr_route_environment, _csr_route_policy, _csr_wire,
    _record_csr_route, _uint, collect_csr_result,
)
from .launch import (
    _PACKET_ADDR, _PACKET_BIND, _PACKET_RING, _PACKET_RX, _job_phase, _native_key_info, _rank_environment,
    _rank_stage_expired, _stop_rank_jobs,
)
from .metadata_io import read_json
from .native_distribution import native_runtime
from .segmented_network import AgreementRelay
from .work_limits import normalize, wire


CSR_CONTROL_DRAIN_SECONDS = 60
_CSR_SETUP_SECONDS = 600
_CSR_EXTERNAL_FEATURES = ("segmented_explicit_csr_v1", "segmented_network_agreement_v1")
_CLI_STARTUP_PHASES = {"cli-main-enter", "cli-eager-reexec", "cli-policy-ready"}
_TOKEN = re.compile(r"[0-9a-fA-F]{32}")


def external_csr_command(dataset, root, max_seconds, world, executable, *, archive_output=None, tune="off"):
    dataset._root_owner(root)
    if not 2 <= world == len(dataset.shards):
        raise ValueError(f"CSR_CLUSTER_SHARD_COUNT: expected one shard per rank, allocated {world}")
    if not _uint(wire(max_seconds)):
        raise ValueError("INVALID_MAX_SECONDS")
    return {
        "mode": "csr", "root": root, "max_seconds": max_seconds, "vertex_count": dataset.vertex_count,
        "dataset_identity": dataset.identity, "executable": None if executable is None else str(executable),
        "archive_output": None if archive_output is None else str(archive_output),
        "agreement_protocol": 2, "tune": tune,
        "shards": [
            {"path": str(shard.path), "source_begin": shard.source_begin, "source_end": shard.source_end,
             "edge_count": shard.edge_count, "sha256": shard.sha256}
            for shard in dataset.shards
        ],
    }


def _check_archive_mount(store, prefix, output, world, deadline):
    """Prove that every rank can write results visible on the caller's mount."""
    rank = store.rank
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
        with tempfile.TemporaryDirectory(prefix=".csr-mount-", dir=output) as directory:
            witness = Path(directory)
            token = secrets.token_hex(16)
            (witness / "rank-0").write_text(token, encoding="ascii")
            store.put(prefix + "archive-witness", [witness.name, token], deadline=deadline)
            for peer in range(1, world):
                store.get(prefix + f"archive-ready/{peer}", deadline=deadline)
                if not _archive_witness_matches(witness / f"rank-{peer}", token):
                    raise RuntimeError(f"CSR_CLUSTER_ARCHIVE_NOT_SHARED rank={peer} output={output}")
    else:
        directory, token = store.get(prefix + "archive-witness", deadline=deadline)
        witness = output / directory
        if not _archive_witness_matches(witness / "rank-0", token):
            raise RuntimeError(f"CSR_CLUSTER_ARCHIVE_NOT_SHARED rank={rank} output={output}")
        try:
            with (witness / f"rank-{rank}").open("x", encoding="ascii") as stream:
                stream.write(token)
        except OSError as error:
            raise RuntimeError(f"CSR_CLUSTER_ARCHIVE_NOT_WRITABLE rank={rank} output={output}") from error
        store.put(prefix + f"archive-ready/{rank}", True, deadline=deadline)


def _archive_witness_matches(path, token):
    try:
        with path.open("r", encoding="ascii", errors="replace") as stream:
            return stream.read(len(token) + 1) == token
    except OSError:
        return False


def run_external_csr_job(cluster, job, output):
    """Agree the launch, run the local shard and collect the result on rank zero."""
    from .distributed_launch import _native_artifact_hashes

    rank, world = cluster.placement.rank, cluster.placement.world
    store, sequence = cluster.store, cluster.sequence
    prefix = f"job/{sequence}/csr/"
    descriptors = job["shards"]
    if len(descriptors) != world or any(not Path(row["path"]).is_absolute() for row in descriptors):
        raise ValueError("CSR_CLUSTER_REQUIRES_ABSOLUTE_SHARD_PATHS")
    dataset = CsrDataset(job["vertex_count"], tuple(CsrShard(**row) for row in descriptors))
    if dataset.identity != job["dataset_identity"]:
        raise RuntimeError("CSR_CLUSTER_DATASET_IDENTITY_MISMATCH")
    shard = dataset.shards[rank]
    shard._check_local_header(dataset.vertex_count)

    setup_deadline = time.perf_counter() + _CSR_SETUP_SECONDS
    archive = job.get("archive_output")
    if archive is not None:
        output = Path(archive)
        if not output.is_absolute():
            raise ValueError("CSR_CLUSTER_ARCHIVE_REQUIRES_ABSOLUTE_OUTPUT")
        _check_archive_mount(store, prefix, output, world, setup_deadline)
    cluster.close_path()
    device = cluster._local_device()
    native, env = native_runtime(job["executable"], devices=(device,))
    capabilities = _native_key_info(native, env)
    missing = [key for key in _CSR_EXTERNAL_FEATURES if capabilities.get(key) is not True]
    if missing:
        raise RuntimeError(f"CSR_CLUSTER_NATIVE_ABI_UNAVAILABLE rank={rank} missing={','.join(missing)}")
    artifacts = _native_artifact_hashes(native, env)
    if not artifacts["native"] or not artifacts["cuda"]:
        raise RuntimeError(f"CSR_CLUSTER_NATIVE_ARTIFACT_IDENTITY_UNAVAILABLE rank={rank}")
    resident = (capabilities.get("segmented_explicit_csr_resident_v1") is True
                and env.get("MGBFS_CSR_RESIDENT", "1") != "0")
    # Keep the previous snapshot through inventory only on a consecutive
    # resident CSR job. The native rank reopens and verifies its shard, then
    # checks the full storage key and live headroom before accepting reuse.
    if not resident or cluster._csr_resident_artifacts is None:
        cluster._release_traversal_memory()
    elif cluster._csr_resident_artifacts != artifacts:
        raise RuntimeError(f"CSR_CLUSTER_RESIDENT_ARTIFACT_CHANGED rank={rank}")
    if _PACKET_ADDR not in env:
        env[_PACKET_ADDR] = cluster._packet_address()
    if not env[_PACKET_ADDR]:
        raise ValueError(f"CSR_EXTERNAL_PACKET_CONTROL_ADDRESS rank={rank}")
    env.setdefault(_PACKET_RING, "3")
    env.setdefault(_PACKET_RX, "3")
    remaining = setup_deadline - time.perf_counter()
    if remaining <= 0:
        raise TimeoutError(f"CSR_CLUSTER_PREFLIGHT_TIMEOUT rank={rank}")
    inventory_env = dict(env, MGBFS_EXPERIMENTAL_SEGMENTED24="1", MGBFS_GENERIC_HISTORY="hash")
    inventory = cluster.inventory(native, inventory_env, device, timeout=min(60, remaining))
    free, total = inventory.get("physical_free_bytes"), inventory.get("total_bytes")
    if inventory.get("device") != device or not _uint(free) or not _uint(total) or free > total or total == 0:
        raise RuntimeError(f"CSR_CLUSTER_RANK_INVENTORY_INVALID rank={rank}")
    route_policy = _csr_route_policy(env, world, job.get("tune", "off"), capabilities)
    wire_plan = _csr_wire(env, world)
    # A release or worker change clears _csr_resident_artifacts. Check
    # after inventory, which itself may have created a different worker.
    # Every rank must attest to the same previous collective. Rank zero
    # additionally requires evidence of actual device placement on all GPUs.
    route_settings = {k: v for k, v in env.items() if k.startswith(("MGBFS_", "NCCL_"))
                      and not k.startswith("MGBFS_JOB_") and k not in (_PACKET_ADDR, _PACKET_BIND)}
    binding = (dataset.identity, rank, device, archive is not None, route_policy, wire_plan, route_settings)
    parked = getattr(cluster, "_csr_parked_generation", None)
    cluster._csr_parked_generation = None
    previous = getattr(cluster, "_csr_parked_batch", None)
    cluster._csr_parked_batch = None
    token = None
    if (resident and parked and cluster._csr_resident_artifacts is parked[0]
            and cluster.worker is parked[1] and binding == parked[2]):
        token = parked[3]
    local = {"csr_wire_plan": wire_plan, "inventory": inventory, "artifacts": artifacts, "packet_address": env[_PACKET_ADDR],
             "csr_route_policy": route_policy, "resident": resident, "parked_generation": token}
    store.put(prefix + f"preflight/{rank}", local, deadline=setup_deadline)
    if rank == 0:
        peers = [store.get(prefix + f"preflight/{peer}", deadline=setup_deadline) for peer in range(world)]
        if any(peer["artifacts"] != artifacts for peer in peers):
            raise RuntimeError("CSR_CLUSTER_NATIVE_ARTIFACT_MISMATCH")
        if any(peer["packet_address"] != env[_PACKET_ADDR] for peer in peers):
            raise RuntimeError("CSR_CLUSTER_PACKET_ADDRESS_MISMATCH")
        if any(peer.get("resident") is not resident for peer in peers):
            raise RuntimeError("CSR_CLUSTER_RESIDENT_POLICY_MISMATCH")
        inventories = [peer["inventory"] for peer in peers]
        for peer_rank, peer in enumerate(peers):
            if peer.get("csr_wire_plan") != wire_plan:
                raise RuntimeError(f"CSR_CLUSTER_WIRE_MISMATCH rank={peer_rank}")
            if peer.get("csr_route_policy") != route_policy:
                raise RuntimeError(f"CSR_CLUSTER_ROUTE_POLICY_MISMATCH rank={peer_rank}")
        if not token or any(peer.get("parked_generation") != token for peer in peers):
            previous = None
        manifest = dataset._native_manifest(
            root=job["root"], devices=[row["device"] for row in inventories],
            batch=_csr_batch(dataset, route_policy, lambda: inventories, resident_batch=lambda: previous),
            max_seconds=wire(job["max_seconds"]), packet_job_token=secrets.token_hex(16),
            archive_layers=archive is not None,
        )
        if archive is None:
            output.mkdir(parents=True, exist_ok=False)
        store.put(prefix + "agreed", {"manifest": manifest, "inventory": inventories, "resident": resident,
                                      "csr_route_policy": route_policy, "csr_wire_plan": wire_plan}, deadline=setup_deadline)
    agreed = store.get(prefix + "agreed", deadline=setup_deadline)
    if agreed["inventory"][rank] != inventory:
        raise RuntimeError(f"CSR_CLUSTER_RANK_INVENTORY_MISMATCH rank={rank}")
    if agreed.get("resident") is not resident:
        raise RuntimeError("CSR_CLUSTER_RESIDENT_POLICY_MISMATCH")
    if agreed.get("csr_wire_plan") != wire_plan:
        raise RuntimeError(f"CSR_CLUSTER_WIRE_MISMATCH rank={rank}")
    if agreed.get("csr_route_policy") != route_policy:
        raise RuntimeError(f"CSR_CLUSTER_ROUTE_POLICY_MISMATCH rank={rank}")
    env = _csr_route_environment(env, route_policy)

    # Each native process receives identical manifest data at a private local path.
    manifest = agreed["manifest"]
    rank_output = output / f"rank-{rank}" if rank == 0 or archive is not None else output
    worker = {}
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="csr-launch-", dir=cluster.scratch) as directory:
        configuration = Path(directory) / "launch.json"
        configuration.write_text(json.dumps(manifest), encoding="utf-8")
        report = launch_external_csr_rank(
            store=store, sequence=sequence, device=device, executable=native, executable_env=env,
            manifest=configuration, shard=shard.path, output=rank_output, scratch=directory,
            combined_agreement=job.get("agreement_protocol") == 2,
            resident_launch=cluster.launch_rank if resident else None, worker_receipt=worker,
        )

    if resident:
        cluster._csr_resident_artifacts = dict(artifacts)
        cluster._csr_parked_generation = (cluster._csr_resident_artifacts, cluster.worker,
                                          binding, manifest["packet_job_token"])
    receipt_deadline = time.perf_counter() + CSR_CONTROL_DRAIN_SECONDS
    if rank:
        receipt = True if archive is not None else read_json(report)
        if archive is None and not isinstance(receipt, dict):
            raise RuntimeError(f"CSR_CLUSTER_RANK_REPORT_INVALID rank={rank}")
        store.put(prefix + f"receipt/{rank}", {"report": receipt, "worker": worker}, deadline=receipt_deadline)
        return None
    reports = [report]
    workers = [worker]
    for peer in range(1, world):
        packet = store.get(prefix + f"receipt/{peer}", deadline=receipt_deadline)
        workers.append(packet["worker"])
        receipt = packet["report"]
        received = output / f"rank-{peer}" / "report.json"
        if archive is None:
            received.parent.mkdir()
            received.write_text(json.dumps(receipt), encoding="utf-8")
        elif receipt is not True:
            raise RuntimeError(f"CSR_CLUSTER_RANK_REPORT_INVALID rank={peer}")
        reports.append(received)
    result = collect_csr_result(dataset, job["root"], output, reports, archive_layers=archive is not None,
                                devices=manifest["devices"])
    result.report.update(launch_wall_seconds=time.perf_counter() - started,
                         csr_wire_plan=wire_plan, csr_resident_workers=resident, rank_worker_pids=[item["pid"] for item in workers],
                         rank_inventory=agreed["inventory"], native_artifacts=artifacts)
    if resident:
        if any(not isinstance(row.get("csr_resident"), dict) for row in result.rank_reports):
            raise RuntimeError("CSR_CLUSTER_RESIDENT_RECEIPT_MISSING")
        result.report.update(rank_worker_sequences=[item["sequence"] for item in workers],
                             rank_worker_cache=[item["cache"] for item in workers])
    _record_csr_route(result, route_policy)
    result._write_report()
    if resident and len(result.rank_reports) == world and all(
        r["csr_resident"].get("shard_reused") is True
        or r["csr_resident"].get("device_payload_upload_bytes") == s._byte_length - _HEADER.size
        for r, s in zip(result.rank_reports, dataset.shards, strict=True)
    ):
        peaks = tuple(r["csr_resident"].get("mandatory_construction_peak_bytes")
                      for r in result.rank_reports)
        cluster._csr_parked_batch = (manifest["batch"], peaks)
    return result


def _check_phase_identity(phase, rank, device, sequence):
    if phase is None:
        return
    placement = phase.get("rank"), phase.get("device")
    # The CLI reports startup before the csr-rank command sets its native rank
    # and device context. The process PID and job sequence are already present.
    cli_startup = phase["phase"] in _CLI_STARTUP_PHASES and placement == (None, None)
    if phase.get("sequence") != str(sequence) or (placement != (rank, device) and not cli_startup):
        raise RuntimeError(f"CSR_EXTERNAL_PHASE_IDENTITY rank={rank} phase={phase['phase']} placement={placement}")


def launch_external_csr_rank(*, store, sequence, device, executable, executable_env, manifest,
                             shard, output, scratch, deadline=None, setup_timeout=_CSR_SETUP_SECONDS,
                             combined_agreement=False, resident_launch=None, worker_receipt=None):
    """Run one `csr-rank` and return its finalized local report path.

    Every rank must enter with the same control session, sequence and immutable
    manifest, its own staged shard and a private local scratch directory. The
    caller agrees runtime and device placement, supplies the reachable packet
    address, and owns peer error publication, retirement and result collection.
    A supplied deadline uses this process's perf_counter clock.
    """
    if type(sequence) is not int or not 0 <= sequence < 1 << 64:
        raise ValueError("CSR_EXTERNAL_JOB_SEQUENCE")
    if (type(setup_timeout) not in (int, float) or not isfinite(setup_timeout)
            or setup_timeout <= 0):
        raise ValueError("CSR_EXTERNAL_SETUP_TIMEOUT")
    if deadline is not None and (type(deadline) not in (int, float) or not isfinite(deadline)):
        raise ValueError("CSR_EXTERNAL_DEADLINE")

    manifest = Path(manifest).absolute()
    config = read_json(manifest)
    if not isinstance(config, dict) or type(config.get("schema")) is not int or config["schema"] != 1:
        raise ValueError("CSR_EXTERNAL_MANIFEST")
    devices, assets = config.get("devices"), config.get("assets")
    rank = store.rank
    if (not isinstance(devices, list) or not 2 <= len(devices) <= 128
            or not isinstance(assets, list) or len(assets) != len(devices)
            or any(type(value) is not int or not 0 <= value < 1 << 32 for value in devices)
            or type(rank) is not int or not 0 <= rank < len(devices)
            or type(device) is not int or devices[rank] != device):
        raise ValueError("CSR_EXTERNAL_RANK_GEOMETRY")
    token = config.get("packet_job_token")
    if not isinstance(token, str) or _TOKEN.fullmatch(token) is None:
        raise ValueError("CSR_EXTERNAL_PACKET_TOKEN")
    wire_seconds = config.get("max_seconds")
    if type(wire_seconds) is not int or not 0 <= wire_seconds < 1 << 64:
        raise ValueError("CSR_EXTERNAL_WORK_SECONDS")
    seconds = normalize(wire_seconds)
    started = time.perf_counter()
    if deadline is not None and started >= deadline:
        raise TimeoutError(f"CSR_EXTERNAL_DEADLINE rank={rank}")

    env = dict(executable_env, MGBFS_EXPERIMENTAL_SEGMENTED24="1",
               MGBFS_SEGMENT_EXTERNAL_LINK="1", MGBFS_SEGMENT_EXACT_EXCHANGE="1",
               MGBFS_DENSE_LOCAL_DIRECT_RANK="0", MGBFS_JOB_SEQUENCE=str(sequence))
    if not env.get(_PACKET_ADDR):
        raise ValueError("CSR_EXTERNAL_PACKET_CONTROL_ADDRESS")

    output = Path(output).absolute()
    output.mkdir(parents=True, exist_ok=False)
    phase_path = output / f"rank-{rank}.phase.json"
    log_path = output / f"rank-{rank}.log"
    env = _rank_environment(env, devices, rank, phase_path)
    label = f"job/{sequence}/csr/{token.lower()}"
    hard_deadline = float("inf") if deadline is None else deadline
    setup_deadline = min(hard_deadline, started + setup_timeout)
    with tempfile.TemporaryDirectory(prefix="csr-network-", dir=scratch) as directory:
        bootstrap = Path(directory) / "nccl-id"
        relay = AgreementRelay(store, label, bootstrap, rank, len(devices), combined=combined_agreement)
        command = [str(executable), "csr-rank", str(manifest), str(rank),
                   str(Path(shard).absolute()), str(bootstrap), str(output)]
        store.check_error(deadline=min(setup_deadline, time.perf_counter() + 10))
        with log_path.open("x") as log:
            job = (subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
                   if resident_launch is None else resident_launch(command, env, log))
            # Inventory and other commands also consume worker sequence numbers.
            # Store keys, relay and packet token remain scoped to the cluster job.
            phase_sequence = sequence if resident_launch is None else job.sequence
            delivered = False
            next_error_poll = 0.0
            try:
                while job.poll() is None:
                    now = time.perf_counter()
                    phase = _job_phase(job, output, rank, phase_path)
                    _check_phase_identity(phase, rank, device, phase_sequence)
                    if now >= hard_deadline or _rank_stage_expired(
                        phase, time.time(), seconds, now >= setup_deadline
                    ):
                        raise TimeoutError(f"CSR_EXTERNAL_WORKER_TIMEOUT rank={rank} log={log_path}")
                    entered = {} if phase is None else phase["entered"]
                    control_deadline = min(hard_deadline, now + 10)
                    if "bfs" not in entered:
                        control_deadline = min(control_deadline, setup_deadline)
                    active = "" if phase is None else phase["phase"]
                    exchanged = combined_agreement and active.startswith("segmented-host-") and relay.step(
                        active.removeprefix("segmented-host-"), deadline=control_deadline,
                    )
                    if exchanged:
                        next_error_poll = time.perf_counter() + 0.2
                    elif now >= next_error_poll:
                        store.check_error(deadline=control_deadline)
                        next_error_poll = time.perf_counter() + 0.2
                    bootstrap_phase = "" if combined_agreement else active
                    delivered = relay.bootstrap(bootstrap, bootstrap_phase, delivered, deadline=control_deadline)
                    time.sleep(0.02 if not delivered or active.startswith("segmented-host-") else 0.05)
                if job.returncode:
                    from .distributed_launch import _native_rank_failure

                    raise _native_rank_failure("CSR_EXTERNAL_NATIVE_RANK_FAILED", rank, job, log_path)
                phase = _job_phase(job, output, rank, phase_path)
                _check_phase_identity(phase, rank, device, phase_sequence)
                if (not delivered or bootstrap.stat().st_size != 128 or phase is None
                        or "retiring" not in phase["entered"]):
                    raise RuntimeError(f"CSR_EXTERNAL_RANK_PHASE_INCOMPLETE rank={rank} log={log_path}")
                if resident_launch is not None:
                    if job.response["result"]["pid"] != job.pid:
                        raise RuntimeError(f"CSR_EXTERNAL_WORKER_PID_MISMATCH rank={rank}")
                    if worker_receipt is not None:
                        worker_receipt.update(sequence=phase_sequence, cache=job.response.get("cache"))
                if worker_receipt is not None:
                    worker_receipt["pid"] = job.pid
            except BaseException as error:
                # A generic job can reply before its process exits. Retire the
                # process itself on any failure. The outer cluster closes the
                # generation and publishes the error to every peer.
                survivors = _stop_rank_jobs([job if resident_launch is None else job.worker.process])
                if survivors:
                    raise RuntimeError(f"CSR_EXTERNAL_RANK_CLEANUP_TIMEOUT rank={rank} log={log_path}") from error
                raise
    report = output / "report.json"
    if not report.is_file():
        raise RuntimeError(f"CSR_EXTERNAL_RANK_REPORT_MISSING rank={rank} log={log_path}")
    return report
