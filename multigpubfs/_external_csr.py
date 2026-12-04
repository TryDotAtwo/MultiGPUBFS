"""Supervise one preflighted explicit CSR rank in a cluster job."""

from math import isfinite
from pathlib import Path
import re
import subprocess
import tempfile
import time

from .launch import _job_phase, _rank_environment, _rank_stage_expired, _stop_rank_jobs
from .metadata_io import read_json
from .segmented_network import AgreementRelay
from .work_limits import normalize


_TOKEN = re.compile(r"[0-9a-fA-F]{32}")


def launch_external_csr_rank(*, store, sequence, device, executable, executable_env, manifest,
                             shard, output, scratch, deadline=None, setup_timeout=600):
    """Run one detached `csr-rank` and return its finalized local report path.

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
    if not env.get("MGBFS_SEGMENT_PACKET_CONTROL_ADDR"):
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
        relay = AgreementRelay(store, label, bootstrap, rank, len(devices))
        command = [str(executable), "csr-rank", str(manifest), str(rank),
                   str(Path(shard).absolute()), str(bootstrap), str(output)]
        store.check_error(deadline=min(setup_deadline, time.perf_counter() + 10))
        with log_path.open("x") as log:
            job = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            delivered = False
            next_error_poll = 0.0
            try:
                while job.poll() is None:
                    now = time.perf_counter()
                    phase = _job_phase(job, output, rank, phase_path)
                    if phase is not None and (
                        phase.get("rank"), phase.get("device"), phase.get("sequence")
                    ) != (rank, device, str(sequence)):
                        raise RuntimeError(f"CSR_EXTERNAL_PHASE_IDENTITY rank={rank}")
                    if now >= hard_deadline or _rank_stage_expired(
                        phase, time.time(), seconds, now >= setup_deadline
                    ):
                        raise TimeoutError(f"CSR_EXTERNAL_WORKER_TIMEOUT rank={rank} log={log_path}")
                    entered = {} if phase is None else phase["entered"]
                    control_deadline = min(hard_deadline, now + 10)
                    if "bfs" not in entered:
                        control_deadline = min(control_deadline, setup_deadline)
                    if now >= next_error_poll:
                        store.check_error(deadline=control_deadline)
                        next_error_poll = now + 0.2
                    active = "" if phase is None else phase["phase"]
                    delivered = relay.bootstrap(bootstrap, active, delivered, deadline=control_deadline)
                    time.sleep(0.02 if not delivered or active.startswith("segmented-host-") else 0.05)
                if job.returncode:
                    raise RuntimeError(
                        f"CSR_EXTERNAL_NATIVE_RANK_FAILED rank={rank} exit={job.returncode} log={log_path}"
                    )
                phase = _job_phase(job, output, rank, phase_path)
                if (not delivered or bootstrap.stat().st_size != 128 or phase is None
                        or "retiring" not in phase["entered"]):
                    raise RuntimeError(f"CSR_EXTERNAL_RANK_PHASE_INCOMPLETE rank={rank} log={log_path}")
            except BaseException as error:
                survivors = _stop_rank_jobs([job])
                if survivors:
                    raise RuntimeError(f"CSR_EXTERNAL_RANK_CLEANUP_TIMEOUT rank={rank} log={log_path}") from error
                raise
    report = output / "report.json"
    if not report.is_file():
        raise RuntimeError(f"CSR_EXTERNAL_RANK_REPORT_MISSING rank={rank} log={log_path}")
    return report
