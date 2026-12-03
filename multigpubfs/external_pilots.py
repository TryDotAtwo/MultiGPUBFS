"""Coordinate optional segmented trials without borrowing resident workers."""

import json
import shutil
import subprocess
import time

from .segmented_network import AgreementRelay
from .segmented_profile import select_batch_pilot


_PREFIX = "segmented-profile"
_CLEANUP_SECONDS = 0.75
_EXECUTION_CONTROL_DRAIN_SECONDS = 2.5
_CHILD_KILL_GRACE_SECONDS = 2.0
_MIN_TRIAL_SECONDS = 0.25
_PEER_WATCHDOG_GRACE_SECONDS = 1.5
_SOFT_DEADLINE_ENV = "MGBFS_PROFILE_SOFT_DEADLINE_MS"
PILOT_ADMISSION_REFUSAL = "_execution_admission_refusal"


def _preseed_admission_refusal(proc, folder, rank):
    from .launch import _job_phase, _raise_native_rank_failure
    from .process_control import NativeGraphAdmissionError

    try:
        phase = _job_phase(proc, folder, rank) or {}
    except OSError:
        return None
    fault = phase.get("native_error")
    if not isinstance(fault, dict) or phase.get("native_secondary_error_count") != 0:
        return None
    try:
        _raise_native_rank_failure([(rank, proc.returncode)], [(rank, fault)])
    except NativeGraphAdmissionError as error:
        return {PILOT_ADMISSION_REFUSAL: error.native_code}
    except RuntimeError:
        return None


def launch_trial(store, label, config, deadline, *, temporary, native, definition, env, rank, world, device,
                 native_seconds=1, soft_deadline=False, preserve_admission_refusal=False):
    from .host_memory import private_tmpfs_history
    from .launch import _job_phase, _receipt

    stop_key = f"{label}/stop"
    try:
        if store.try_get(stop_key, deadline=deadline):
            return None
    except TimeoutError:
        return None
    if native_seconds is None:
        native_seconds = max(1, int(deadline - time.perf_counter() - 2))
    folder = temporary / label.rsplit("/", 1)[-1]
    folder.mkdir()
    configuration = folder / "launch.json"
    configuration.write_text(json.dumps(config), encoding="utf-8")
    bootstrap = folder / "nccl-id"
    relay = AgreementRelay(store, label, bootstrap, rank, world)
    output = folder / f"rank-{rank}"
    command = [str(native), "graph-rank", str(definition), str(configuration), str(rank), str(bootstrap),
               str(output), str(native_seconds)]
    child_env = dict(env, RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(device),
                     MGBFS_JOB_PHASE_PATH=str(folder / f"rank-{rank}.phase.json"),
                     MGBFS_GENERIC_VRAM_RESERVE_BYTES=str(config["additional_reserve_bytes"]))
    for key in ("MGBFS_JOB_SEQUENCE", "MGBFS_JOB_CANCEL_PATH", "MGBFS_PROFILE_TERMINAL_EVIDENCE_DEPTH",
                _SOFT_DEADLINE_ENV):
        child_env.pop(key, None)
    with (folder / f"rank-{rank}.log").open("w") as log:
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            return None
        if soft_deadline and remaining >= _CLEANUP_SECONDS + _MIN_TRIAL_SECONDS:
            # Reserve time within the hard lease for startup, collective retirement,
            # receipt validation and the rank's reaped ACK.
            child_env[_SOFT_DEADLINE_ENV] = str(int((remaining - _CLEANUP_SECONDS) * 1000))
        proc = None
        history_root = None
        delivered = False
        next_stop_poll = 0.0
        try:
            try:
                child_env, history_root = private_tmpfs_history(child_env)
                proc = subprocess.Popen(command, env=child_env, stdout=log, stderr=subprocess.STDOUT)
            except OSError:
                return None
            while proc.poll() is None:
                now = time.perf_counter()
                if now >= deadline:
                    return None
                if now >= next_stop_poll:
                    if store.try_get(stop_key, deadline=deadline):
                        return None
                    next_stop_poll = now + 0.05
                phase = (_job_phase(proc, folder, rank) or {}).get("phase", "")
                delivered = relay.bootstrap(bootstrap, phase, delivered, deadline=deadline)
                time.sleep(max(0.0, min(0.01, deadline - time.perf_counter())))
            if time.perf_counter() >= deadline:
                return None
            if proc.returncode:
                return _preseed_admission_refusal(proc, folder, rank) if preserve_admission_refusal else None
            report = _receipt(output, config["graph_digest"])
            if config.get("save_all_states"):
                from .host_memory import STATE_ARCHIVE_DISK_ENV
                from .traversal_receipt import read_rank_state_archive

                report["_execution_archive"] = read_rank_state_archive(
                    output, report, disk_budget=child_env.get(STATE_ARCHIVE_DISK_ENV),
                )
            return report
        except TimeoutError:
            return None
        finally:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=0.1)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    try:
                        proc.wait(timeout=_CHILD_KILL_GRACE_SECONDS)
                    except subprocess.TimeoutExpired as error:
                        raise RuntimeError("EXTERNAL_PROFILE_CHILD_CLEANUP_UNCONFIRMED_NO_RESTART") from error
            if history_root is not None:
                shutil.rmtree(history_root)


def _run_collective_trials(store, rank, world, startup_deadline, admit_cold, launch, choose,
                           *, prefix, max_trials, selector_deadlines=False, rank_context=True):
    """Broadcast one coordinator decision after all trial children are reaped."""
    selection_key = f"{prefix}/selection"
    remaining = 5.0 if startup_deadline is None else max(0.0, startup_deadline - time.monotonic())
    if rank != 0:
        watchdog = (time.perf_counter() + remaining + _PEER_WATCHDOG_GRACE_SECONDS
                    + _EXECUTION_CONTROL_DRAIN_SECONDS)
        for index in range(max_trials):
            label = f"{prefix}/trial-{index}"
            ready_at = time.perf_counter()
            store.put(f"{label}/ready/{rank}", rank_context, deadline=watchdog)
            trial = store.await_value(f"{label}/launch", stop_key=selection_key, deadline=watchdog)
            if trial is None:
                break
            local_end = min(watchdog, ready_at + trial["lease_seconds"])
            report = launch(label, trial["config"], local_end) if time.perf_counter() < local_end else None
            # Our conservative child cutoff can precede the coordinator's by
            # a round trip or more. Retry the immutable ACK while it can be read.
            store.put(f"{label}/reaped/{rank}", report, deadline=watchdog)
        return store.get(selection_key, deadline=watchdog)

    end = time.perf_counter() + remaining
    index = 0

    def probe(variant, phase_deadline=None):
        nonlocal index
        available_end = end if phase_deadline is None else min(end, phase_deadline)
        planning_end = min(end - _CLEANUP_SECONDS, available_end) - _MIN_TRIAL_SECONDS
        if index >= max_trials or time.perf_counter() >= planning_end:
            return None
        label = f"{prefix}/trial-{index}"
        ready = f"{label}/ready/"
        try:
            store.put(ready + "0", rank_context, deadline=planning_end)
            contexts = store.try_get(ready, ranks=world, deadline=planning_end)
            while contexts is None:
                time.sleep(min(0.01, max(0.0, planning_end - time.perf_counter())))
                contexts = store.try_get(ready, ranks=world, deadline=planning_end)
        except TimeoutError:
            return None
        if any(context != rank_context for context in contexts):
            raise RuntimeError("EXTERNAL_EXECUTION_RECIPE_ENV_MISMATCH")
        # Each peer sampled its local clock before making its Ready visible.
        # The same interval from that earlier sample expires no later than ours.
        lease_reference = time.perf_counter()
        candidate = admit_cold(variant, planning_end)
        if candidate is None:
            return None
        admission, config = candidate
        now = time.perf_counter()
        # Leave time for another candidate, rank acknowledgements and readmission.
        if selector_deadlines:
            seconds = min(available_end, end - _CLEANUP_SECONDS) - now
        elif remaining > 5.0:
            seconds = (end - now - _CLEANUP_SECONDS) / (max_trials - index)
        else:
            seconds = min(1.75, (end - now - _CLEANUP_SECONDS) / 2)
        if seconds < _MIN_TRIAL_SECONDS:
            return None
        index += 1
        trial_end = now + seconds
        # Native execution still stops at trial_end. The distributed control
        # drain lets a delayed ACK prove that every child has exited before
        # the normal ranks reuse their GPUs and packet endpoint.
        cleanup_end = trial_end + _EXECUTION_CONTROL_DRAIN_SECONDS
        launch_key = f"{label}/launch"
        request = {"config": config, "lease_seconds": trial_end - lease_reference}
        reaped = f"{label}/reaped/"

        def collect(cutoff):
            while True:
                values = store.try_get(reaped, ranks=world, deadline=cutoff)
                if values is not None:
                    return values
                time.sleep(max(0.0, min(0.02, cutoff - time.perf_counter())))

        stop_sent = False
        try:
            try:
                store.put(launch_key, request, deadline=trial_end)
            except TimeoutError:
                # The PUT may have committed before its reply timed out. Make
                # the retry visible only after the stop, then collect every ack.
                store.put(f"{label}/stop", True, deadline=cleanup_end)
                stop_sent = True
                store.put(launch_key, request, deadline=cleanup_end)
                local = None
            else:
                local = launch(label, config, trial_end)
            store.put(reaped + "0", local, deadline=cleanup_end)
            reports = None
            if local is not None and time.perf_counter() < trial_end:
                try:
                    reports = collect(trial_end)
                except TimeoutError:
                    pass
            if reports is None:
                if not stop_sent:
                    store.put(f"{label}/stop", True, deadline=cleanup_end)
                reports = collect(cleanup_end)
        except TimeoutError as error:
            raise RuntimeError("EXTERNAL_PROFILE_RANK_CLEANUP_UNCONFIRMED_NO_RESTART") from error
        if any(report is None for report in reports):
            return None
        return admission, reports

    result = choose(end, probe)
    # This mandatory decision releases ranks that are waiting for production.
    store.put(selection_key, result, deadline=time.perf_counter() + _CLEANUP_SECONDS)
    return result


def run_batch_trials(store, rank, world, baseline, startup_deadline, admit_cold, admit_resident, launch,
                     *, reuse=None):
    """Choose a batch at rank zero, after all ranks have reaped each trial process."""
    def choose(end, probe):
        cached = reuse(end) if reuse is not None and time.perf_counter() < end else None
        if cached is not None:
            selected, profile = cached
            return {"admission": selected, "profile": profile}
        selected, profile = select_batch_pilot(baseline, probe)
        if selected is not baseline:
            candidate = admit_resident(selected["plan"]["batch"], end - 0.125)
            if candidate is None:
                profile = dict(profile, status="EXTERNAL_PROFILE_RESIDENT_READMISSION_UNAVAILABLE",
                               selected_batch=baseline["plan"]["batch"])
                selected = baseline
            else:
                selected = candidate
        return {"admission": selected, "profile": profile}

    result = _run_collective_trials(store, rank, world, startup_deadline, admit_cold, launch, choose,
                                    prefix=_PREFIX, max_trials=3)
    return result["admission"], result["profile"]


def run_owner_trials(store, rank, world, startup_deadline, launch, choose):
    """Run at most one matched owner pair with independently configured arms."""
    return _run_collective_trials(store, rank, world, startup_deadline, lambda arm, _deadline: arm,
                                  launch, choose, prefix="owner-layout-profile", max_trials=2)


def run_execution_trials(store, rank, world, startup_deadline, admit_cold, launch, choose, *, prefix, max_trials,
                         rank_context):
    """Use the shared selector's per-arm deadline inside the collective startup deadline."""
    return _run_collective_trials(store, rank, world, startup_deadline, admit_cold, launch, choose,
                                  prefix=prefix, max_trials=max_trials, selector_deadlines=True, rank_context=rank_context)
