"""Coordinate segmented trials and collectively retain only healthy rank generations."""

import json
import subprocess
import time
from time import time as unix_now

from .process_control import NativeGraphAdmissionError, ProfileBudgetExpired
from .segmented_network import AgreementRelay
from .segmented_profile import batch_observation_depth, select_batch_pilot


_PREFIX = "segmented-profile"
# Existing process and control watchdogs bound only cleanup and ACK delivery.
# They never buy extra computation or reduce a selector's phase lease.
_EXECUTION_CONTROL_DRAIN_SECONDS = 2.5
_CHILD_KILL_GRACE_SECONDS = 2.0
_PEER_WATCHDOG_GRACE_SECONDS = 1.5
_SOFT_DEADLINE_ENV = "MGBFS_PROFILE_SOFT_DEADLINE_MS"
PILOT_ADMISSION_REFUSAL = "_execution_admission_refusal"
_OBSERVATION = "_execution_observation"
_UNAVAILABLE = "_execution_unavailable"


class ExternalTrialUnavailable(ProfileBudgetExpired):
    """A failed probe without the timing evidence of a native timeout."""

    def __init__(self, reason):
        super().__init__(f"EXTERNAL_EXECUTION_ARM_UNAVAILABLE: {reason}")
        self.trial_evidence = {"reason": reason}


class ResidentTrials:
    """Lifetime of a single, compatible segmented count portfolio.

    Jobs have distinct bootstrap paths, phases and packet tokens. The native
    all-rank generation agreement still owns communicator reuse. A rank that
    returned a valid receipt may have peers that never launched.
    """

    def __init__(self, cluster, native, inventory, cold):
        self.cluster = cluster
        self.native = native
        self.live = inventory
        self.cold = cold
        self.planner = None

    def graph_plan(self, command, env):
        """Submit the collective inventory unchanged, including remote ordinals."""
        from .generic_session import _expected_plan_rejection
        from .process_control import profile_timeout, startup_timeout

        worker = self.planner
        if worker is None or worker is not self.cluster.worker:
            raise RuntimeError("EXTERNAL_PLAN_GENERATION_CHANGED")
        timeout = profile_timeout(startup_timeout(env))
        job = worker.submit("graph-plan", command[2:], env)
        try:
            code = job.wait(timeout)
        except subprocess.TimeoutExpired as error:
            # An outstanding plan still owns the inventory file. Abort the
            # group instead of letting the next trial overwrite that file.
            self.retire(time.perf_counter() + _CHILD_KILL_GRACE_SECONDS)
            raise RuntimeError("EXTERNAL_RESIDENT_PLAN_TIMEOUT_NO_RESTART") from error
        if code:
            if _expected_plan_rejection(job):
                raise NativeGraphAdmissionError("EXTERNAL_RESIDENT_PLAN_REFUSED", job.response["error"])
            raise RuntimeError(f"EXTERNAL_RESIDENT_PLAN_FAILED: {job.response!r}")
        return subprocess.CompletedProcess(command, 0, json.dumps(job.response["result"]), "")

    def snapshot(self, report, env, device, cutoff):
        if (not report or _UNAVAILABLE in report or PILOT_ADMISSION_REFUSAL in report
                or report.get("status") not in ("COMPLETE", "INCOMPLETE")):
            return
        remaining = cutoff - time.perf_counter()
        if remaining <= 0:
            return
        try:
            # Query the same worker after the rank response. Its free_bytes
            # accounts for parked buffers once and uses the live NCCL reserve.
            report["_resident_inventory"] = self.cluster.inventory(self.native, env, device, timeout=remaining)
        except (subprocess.TimeoutExpired, OSError):
            # No inventory means the whole generation must be retired.
            return

    def commit(self, reports):
        self.planner = None
        self.live = self.cold
        snapshots = [(report or {}).pop("_resident_inventory", None) for report in reports]
        if len(snapshots) != len(self.cold):
            return False
        for row, original in zip(snapshots, self.cold, strict=True):
            if (not isinstance(row, dict) or row.get("device") != original.get("device")
                    or row.get("nccl_warmed") is not True
                    or type(row.get("free_bytes")) is not int or row["free_bytes"] <= 0
                    or type(row.get("additional_reserve_bytes")) is not int
                    or row["additional_reserve_bytes"] < 0):
                return False
        if len({row["additional_reserve_bytes"] for row in snapshots}) != 1:
            return False
        self.live = snapshots
        self.planner = getattr(self.cluster, "worker", None)
        return True

    def retire(self, deadline):
        self.planner = None
        # A peer may be gone, so a graceful NCCL destructor cannot be relied
        # upon. Never acknowledge retirement until the worker process is gone.
        worker = self.cluster.worker
        if worker is None:
            return
        process = worker.process
        if process.poll() is None:
            process.kill()
        try:
            process.wait(timeout=max(0.0, min(_CHILD_KILL_GRACE_SECONDS, deadline - time.perf_counter())))
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("EXTERNAL_PROFILE_CHILD_CLEANUP_UNCONFIRMED_NO_RESTART") from error
        self.cluster._close_worker()


def _record_phase(row, proc, folder, rank, device, spawned):
    """Use timestamps from this rank only. A phase file never certifies a layer."""
    from .launch import _job_phase

    try:
        phase = _job_phase(proc, folder, rank)
    except OSError:
        return
    if not phase or phase.get("rank") != rank or phase.get("device") != device:
        return
    row["phase"] = phase["phase"][:80]
    depth = phase.get("last_completed_layer")
    if type(depth) is int and 0 <= depth < 1 << 64:
        row["last_reported_completed_depth"] = depth
    observed = unix_now()
    row["phase_entered_seconds"] = {
        name[:80]: stamp - spawned for name, stamp in phase["entered"].items()
        if type(stamp) in (int, float) and spawned <= stamp <= observed
    }


def _preseed_admission_refusal(proc, folder, rank):
    from .launch import _job_phase, _raise_native_rank_failure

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


def quota_archive_receipt(report):
    """A local export stopped at its boundary. Global quota proof comes after the vote."""
    if report.get("status") != "INCOMPLETE" or report.get("reason") != "STATE_ARCHIVE_DISK_BUDGET":
        return False
    archive = report.get("_execution_archive")
    failed = report.get("state_archive_failed_depth")
    budget = report.get("segment_memory", {}).get("state_archive_disk_budget_bytes")
    return (isinstance(archive, dict) and archive.get("archive_status") == "INCOMPLETE"
            and type(budget) is int and budget > 0 and type(failed) is int and failed >= 0
            and len(report["layer_sizes"]) == failed + 1
            and archive["completed_through_depth"] == (failed - 1 if failed else None))


def launch_trial(store, label, config, deadline, *, temporary, native, definition, env, rank, world, device,
                 native_seconds=0, soft_deadline=False, preserve_admission_refusal=False, resident_launch=None,
                 counts_host_memory=None):
    from .host_memory import private_tmpfs_history, release_private_tmpfs_history
    from .launch import _job_phase, _receipt

    started = time.perf_counter()
    observation = {"rank": rank, "lease_seconds": max(0.0, deadline - started)}

    def stopped(reason):
        if not preserve_admission_refusal:
            return None
        observation["elapsed_seconds"] = time.perf_counter() - started
        return {_UNAVAILABLE: reason, _OBSERVATION: observation}

    stop_key = f"{label}/stop"
    if started >= deadline:
        return stopped("LAUNCH_BUDGET_EXHAUSTED")
    try:
        if store.try_get(stop_key, deadline=deadline):
            return stopped("TRIAL_CANCELLED")
    except TimeoutError:
        return stopped("CONTROL_TIMEOUT")
    folder = temporary / label.rsplit("/", 1)[-1]
    folder.mkdir()
    configuration = folder / "launch.json"
    configuration.write_text(json.dumps(config), encoding="utf-8")
    bootstrap = folder / "nccl-id"
    # Publish the vote and collect all ranks in the same control request.
    # Keep the separate stop-key poll, since a peer's trial cancellation is
    # distinct from a fatal session error propagated by exchange_ranks.
    relay = AgreementRelay(store, label, bootstrap, rank, world,
                           combined=callable(getattr(store, "exchange_ranks", None)))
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
            return stopped("LAUNCH_BUDGET_EXHAUSTED")
        proc = None
        history_root = None
        delivered = False
        next_stop_poll = 0.0
        try:
            try:
                child_env, history_root = private_tmpfs_history(child_env)
                spawned = unix_now()
                observation["spawn_seconds"] = time.perf_counter() - started
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    return stopped("LAUNCH_BUDGET_EXHAUSTED")
                if soft_deadline:
                    # The native ABI accepts positive integer milliseconds.
                    # Price the return path with the observed local setup and
                    # control round trip. The parent still owns the hard end.
                    millis = int((remaining - observation["spawn_seconds"]) * 1000)
                    if millis <= 0:
                        return stopped("LAUNCH_BUDGET_EXHAUSTED")
                    child_env[_SOFT_DEADLINE_ENV] = str(millis)
                if resident_launch is None:
                    proc = subprocess.Popen(command, env=child_env, stdout=log, stderr=subprocess.STDOUT)
                else:
                    proc = resident_launch(command, child_env, log)
                    observation["resident_worker"] = dict(pid=proc.pid, sequence=proc.sequence)
            except OSError as error:
                observation["errno"] = error.errno
                return stopped("RANK_START_FAILED")
            while proc.poll() is None:
                now = time.perf_counter()
                if now >= deadline:
                    return stopped("NATIVE_DEADLINE")
                if now >= next_stop_poll:
                    if store.try_get(stop_key, deadline=deadline):
                        return stopped("TRIAL_CANCELLED")
                    next_stop_poll = time.perf_counter() + 0.05
                phase = (_job_phase(proc, folder, rank) or {}).get("phase", "")
                delivered = relay.bootstrap(bootstrap, phase, delivered, deadline=deadline)
                time.sleep(max(0.0, min(0.01, deadline - time.perf_counter())))
            observation["exit_seconds"] = time.perf_counter() - started
            observation["returncode"] = proc.returncode
            if resident_launch is not None and proc.response is not None:
                observation["resident_worker"]["cache"] = proc.response.get("cache")
            if proc.returncode:
                fault = _preseed_admission_refusal(proc, folder, rank) if preserve_admission_refusal else None
                if fault:
                    return {**fault, _OBSERVATION: observation}
                return stopped("RANK_EXIT_FAILURE")
            if time.perf_counter() >= deadline:
                return stopped("RECEIPT_DEADLINE")
            try:
                report = _receipt(output, config["graph_digest"])
            except FileNotFoundError:
                # A missing batch report must still produce a reaped ACK. Do
                # not mask missing state data from a report we did receive.
                if ((output / "report.json").exists()
                        or not (preserve_admission_refusal or label.startswith(f"{_PREFIX}/"))):
                    raise
                return stopped("MISSING_RANK_REPORT")
            if preserve_admission_refusal:
                observation.update({key: report[key] for key in ("setup_seconds", "bfs_seconds", "status", "reason")
                                    if key in report})
                report[_OBSERVATION] = observation
            retained = report["status"] == "COMPLETE"
            if config.get("save_all_states"):
                from .host_memory import STATE_ARCHIVE_DISK_ENV
                from .traversal_receipt import read_rank_state_archive

                report["_execution_archive"] = read_rank_state_archive(
                    output, report, disk_budget=child_env.get(STATE_ARCHIVE_DISK_ENV),
                )
                retained = retained or (STATE_ARCHIVE_DISK_ENV in child_env and quota_archive_receipt(report))
            if counts_host_memory is not None and retained:
                import socket

                # Keep the native bytes covered by _receipt. Neither temporary
                # paths nor a second terminal-state request survive rank exit.
                report["_execution_counts"] = {
                    "states_json": (output / "states.json").read_bytes().decode("utf-8"),
                    "pid": proc.pid, "hostname": socket.gethostname(), "host_memory": counts_host_memory,
                }
            return report
        except TimeoutError:
            return stopped("CONTROL_TIMEOUT")
        finally:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=max(0., min(_CHILD_KILL_GRACE_SECONDS, deadline - time.perf_counter())))
                except subprocess.TimeoutExpired:
                    proc.kill()
                    try:
                        proc.wait(timeout=_CHILD_KILL_GRACE_SECONDS)
                    except subprocess.TimeoutExpired as error:
                        raise RuntimeError("EXTERNAL_PROFILE_CHILD_CLEANUP_UNCONFIRMED_NO_RESTART") from error
            release_private_tmpfs_history(history_root)
            if preserve_admission_refusal:
                observation["elapsed_seconds"] = time.perf_counter() - started
                if proc is not None:
                    _record_phase(observation, proc, folder, rank, device, spawned)


def _run_collective_trials(store, rank, world, startup_deadline, admit_cold, launch, choose,
                           *, prefix, max_trials, selector_deadlines=False, rank_context=True, resident=None):
    """Broadcast one coordinator decision after all trial children are reaped."""
    selection_key = f"{prefix}/selection"
    if startup_deadline is None:
        from .process_control import startup_timeout
        # Without a caller deadline the configured RPC timeout is the
        # watchdog for the collective, not a budget per potential batch.
        startup_deadline = time.monotonic() + startup_timeout()
    remaining = max(0.0, startup_deadline - time.monotonic())
    if rank != 0:
        watchdog = (time.perf_counter() + remaining + _PEER_WATCHDOG_GRACE_SECONDS
                    + _EXECUTION_CONTROL_DRAIN_SECONDS)
        from itertools import count
        for index in (count() if max_trials is None else range(max_trials)):
            label = f"{prefix}/trial-{index}"
            ready_at = time.perf_counter()
            store.put(f"{label}/ready/{rank}", rank_context, deadline=watchdog)
            trial = store.await_value(f"{label}/launch", stop_key=selection_key, deadline=watchdog)
            if trial is None:
                break
            local_end = min(watchdog, ready_at + trial["lease_seconds"])
            if time.perf_counter() < local_end:
                report = launch(label, trial["config"], local_end)
            else:
                report = {_UNAVAILABLE: "LAUNCH_BUDGET_EXHAUSTED"} if selector_deadlines else None
            # Our conservative child cutoff can precede the coordinator's by
            # a round trip or more. Retry the immutable ACK while it can be read.
            store.put(f"{label}/reaped/{rank}", report, deadline=watchdog)
            if resident is not None:
                # A local success cannot keep its communicator if a peer failed.
                keep = store.get(f"{label}/keep", deadline=watchdog)
                if keep is not True:
                    resident.retire(watchdog)
                    store.put(f"{label}/retired/{rank}", True, deadline=watchdog)
        return store.get(selection_key, deadline=watchdog)

    end = time.perf_counter() + remaining
    index = 0
    observations = []

    def probe(variant, phase_deadline=None):
        nonlocal index
        started = time.perf_counter()
        available_end = end if phase_deadline is None else min(end, phase_deadline)
        planning_end = available_end
        trace = {}
        if selector_deadlines:
            trace = {"candidate": variant[0], "requested_depth": variant[1],
                     "budget_seconds": max(0.0, available_end - started)}
            observations.append(trace)
        probe.trace = trace

        def failed(reason, error=None):
            trace.update(reason=reason, elapsed_seconds=time.perf_counter() - started)
            if not selector_deadlines:
                return None
            if error is None:
                error = (ProfileBudgetExpired(reason) if reason == "NATIVE_DEADLINE"
                         else ExternalTrialUnavailable(reason))
            error.trial_evidence = {"reason": reason, "index": len(observations) - 1}
            raise error

        if max_trials is not None and index >= max_trials:
            return failed("TRIAL_LIMIT")
        if started >= planning_end:
            return failed("LAUNCH_BUDGET_EXHAUSTED")
        label = f"{prefix}/trial-{index}"
        ready = f"{label}/ready/"
        try:
            store.put(ready + "0", rank_context, deadline=planning_end)
        except TimeoutError:
            return failed("CONTROL_TIMEOUT")
        try:
            contexts = store.try_get(ready, ranks=world, deadline=planning_end)
            while contexts is None:
                if time.perf_counter() >= planning_end:
                    return failed("RANK_NOT_READY")
                time.sleep(min(0.01, max(0.0, planning_end - time.perf_counter())))
                contexts = store.try_get(ready, ranks=world, deadline=planning_end)
        except TimeoutError:
            return failed("RANK_NOT_READY")
        finally:
            trace["ready_seconds"] = time.perf_counter() - started
        if any(context != rank_context for context in contexts):
            raise RuntimeError("EXTERNAL_EXECUTION_RECIPE_ENV_MISMATCH")
        # Each peer sampled its local clock before making its Ready visible.
        # The same interval from that earlier sample expires no later than ours.
        lease_reference = time.perf_counter()
        if lease_reference >= planning_end:
            return failed("RANK_NOT_READY")
        try:
            candidate = admit_cold(variant, planning_end)
            planner = getattr(resident, "planner", None)
            if planner is not None:
                trace["admission_worker_pid"] = planner.process.pid
        except NativeGraphAdmissionError as error:
            trace["admission"] = error.native_code
            if not selector_deadlines:
                raise
            return failed("ADMISSION_REFUSED", error)
        except (ProfileBudgetExpired, subprocess.TimeoutExpired):
            if not selector_deadlines:
                raise
            # A timed-out planner did not measure any BFS behavior.
            return failed("ADMISSION_DEADLINE")
        finally:
            trace["admission_seconds"] = time.perf_counter() - lease_reference
        if candidate is None:
            return failed("ADMISSION_UNAVAILABLE")
        admission, config = candidate
        now = time.perf_counter()
        # The requesting policy owns the phase end. Future probes are
        # optional and their number conveys no information about their cost.
        trial_end = available_end
        if now >= trial_end:
            return failed("LAUNCH_BUDGET_EXHAUSTED")
        trace.update(launch_index=index, lease_seconds=trial_end - now)
        index += 1
        # Native execution still stops at trial_end. The distributed control
        # drain lets a delayed ACK prove that every child has exited before
        # the normal ranks reuse their GPUs and packet endpoint.
        cleanup_end = trial_end + _EXECUTION_CONTROL_DRAIN_SECONDS
        launch_key = f"{label}/launch"
        request = {"config": config, "lease_seconds": trial_end - lease_reference}
        reaped = f"{label}/reaped/"

        def collect(cutoff, key=reaped):
            while True:
                if time.perf_counter() >= cutoff:
                    raise TimeoutError
                values = store.try_get(key, ranks=world, deadline=cutoff)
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
                local = {_UNAVAILABLE: "LAUNCH_CONTROL_TIMEOUT"} if selector_deadlines else None
            else:
                # The launch write can return after committing at the
                # cutoff. A peer might have started and must still ACK.
                if time.perf_counter() >= trial_end:
                    local = {_UNAVAILABLE: "LAUNCH_BUDGET_EXHAUSTED"} if selector_deadlines else None
                else:
                    local = launch(label, config, trial_end)
            store.put(reaped + "0", local, deadline=cleanup_end)
            reports = None
            if (local is not None and (not selector_deadlines or _UNAVAILABLE not in local)
                    and time.perf_counter() < trial_end):
                try:
                    reports = collect(trial_end)
                except TimeoutError:
                    pass
            if reports is None:
                if not stop_sent:
                    store.put(f"{label}/stop", True, deadline=cleanup_end)
                reports = collect(cleanup_end)
            if resident is not None:
                keep = resident.commit(reports)
                store.put(f"{label}/keep", keep, deadline=cleanup_end)
                if not keep:
                    resident.retire(cleanup_end)
                    retired = f"{label}/retired/"
                    store.put(retired + "0", True, deadline=cleanup_end)
                    if collect(cleanup_end, retired) != [True] * world:
                        raise RuntimeError("EXTERNAL_PROFILE_RANK_CLEANUP_UNCONFIRMED_NO_RESTART")
                trace["resident_action"] = "REUSE" if keep else "RETIRED"
        except TimeoutError as error:
            raise RuntimeError("EXTERNAL_PROFILE_RANK_CLEANUP_UNCONFIRMED_NO_RESTART") from error
        if selector_deadlines:
            rows, failures, refusals = [], [], []
            for worker, report in enumerate(reports):
                row = dict((report or {}).get(_OBSERVATION, {}), rank=worker)
                if report is None or _UNAVAILABLE in report:
                    row["failure"] = (report or {}).get(_UNAVAILABLE, "MISSING_RANK_REPORT")
                    failures.append(row["failure"])
                elif PILOT_ADMISSION_REFUSAL in report:
                    row["admission"] = report[PILOT_ADMISSION_REFUSAL]
                    refusals.append(row["admission"])
                rows.append(row)
            trace.update(ranks=rows, elapsed_seconds=time.perf_counter() - started)
            if failures:
                # Cancellation of peers must not mask the initiating failure.
                cause = next((reason for reason in failures if reason != "TRIAL_CANCELLED"), failures[0])
                return failed(cause)
            if refusals:
                trace["reason"] = ("ADMISSION_REFUSED" if len(refusals) == world and len(set(refusals)) == 1
                                   else "MIXED_ADMISSION")
            else:
                trace["reason"] = "REPORTS_RECEIVED"
        elif any(report is None for report in reports):
            return None
        return admission, reports

    result = choose(end, probe)
    if selector_deadlines:
        result["evidence"]["external_trials"] = observations
    # This mandatory decision releases ranks that are waiting for production.
    control_end = end + _EXECUTION_CONTROL_DRAIN_SECONDS + _PEER_WATCHDOG_GRACE_SECONDS
    store.put(selection_key, result, deadline=min(control_end, time.perf_counter() + _EXECUTION_CONTROL_DRAIN_SECONDS))
    return result


def run_batch_trials(store, rank, world, baseline, startup_deadline, admit_cold, admit_resident, launch,
                     *, reuse=None, work_prefix=None):
    """Compare batch widths on a fixed, graph-derived depth at rank zero."""
    depth = None

    def admit(requested, end):
        candidate = admit_cold(requested, end)
        if candidate is None:
            return None
        plan, config = candidate
        return plan, dict(config, profile_max_layers=depth)

    def choose(end, probe):
        nonlocal depth
        cached = reuse(end) if reuse is not None and time.perf_counter() < end else None
        if cached is not None:
            selected, profile = cached
            return {"admission": selected, "profile": profile}
        start = time.perf_counter()
        prefix = work_prefix(end) if work_prefix and start < end else {}
        depth = batch_observation_depth(prefix)

        def measure(batch, cutoff):
            result = probe(batch, cutoff)
            if result is not None:
                return (*result, probe.trace["admission_seconds"])

        selected, profile = select_batch_pilot(baseline, measure, deadline=end, prefix=prefix, clock=time.perf_counter)
        if selected is None and "launch_index" not in probe.trace and probe.trace.get("reason") in {
                "LAUNCH_BUDGET_EXHAUSTED", "CONTROL_TIMEOUT", "RANK_NOT_READY"}:
            # No launch was published, so there is no child to reap. The
            # selection key releases peers waiting on the unpublished label.
            selected = baseline
            profile.update(status="EXTERNAL_PROFILE_CANCELLED_BEFORE_LAUNCH",
                           selected_batch=baseline["plan"]["batch"], cancellation=probe.trace["reason"])
        if selected is not None and selected is not baseline:
            winner = selected["plan"]["batch"]
            selected = admit_resident(winner, end) if time.perf_counter() < end else None
            if selected is None:
                profile = dict(profile, status="EXTERNAL_PROFILE_RESIDENT_READMISSION_UNAVAILABLE",
                               measured_batch=winner, selected_batch=None, measured=False)
        profile.update(requested_depth=depth, selection_wall_seconds=time.perf_counter() - start)
        return {"admission": selected, "profile": profile}

    # At most one request per distinct positive source capacity. This bounds
    # the peer protocol even when early readmission shrinks an actual batch.
    result = _run_collective_trials(store, rank, world, startup_deadline, admit, launch, choose,
                                    prefix=_PREFIX, max_trials=baseline["plan"]["batch"])
    if result["admission"] is None:
        profile = result["profile"]
        error = RuntimeError(profile["status"])
        error.trial_evidence = profile
        raise error
    return result["admission"], result["profile"]


def run_owner_trials(store, rank, world, startup_deadline, launch, choose):
    """The coordinator terminates the finite owner catalogue via the selection key."""
    return _run_collective_trials(store, rank, world, startup_deadline, lambda arm, _deadline: arm,
                                  launch, choose, prefix="owner-layout-profile", max_trials=None)


def run_execution_trials(store, rank, world, startup_deadline, admit_cold, launch, choose, *, prefix, max_trials,
                         rank_context, resident=None):
    """Use the shared selector's per-arm deadline inside the collective startup deadline."""
    return _run_collective_trials(store, rank, world, startup_deadline, admit_cold, launch, choose,
                                  prefix=prefix, max_trials=max_trials, selector_deadlines=True,
                                  rank_context=rank_context, resident=resident)
