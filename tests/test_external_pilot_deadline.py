from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from multigpubfs import external_pilots
from multigpubfs.network_control import ControlStore


@pytest.mark.parametrize("mode,lease,expected_ms", [
    ("balanced", 2, "1750"), ("balanced", 1, "750"), ("no-capability", 2, None),
    ("maxmemory", 2, None), ("certified", 2, None), ("archive", 2, None), ("legacy", 2, None),
    ("preseed-refusal", 2, "1750"), ("postseed-failure", 2, "1750"),
])
def test_external_portfolio_uses_only_eligible_rank_lease_for_soft_deadline(tmp_path, monkeypatch, mode, lease,
                                                                         expected_ms):
    from multigpubfs import distributed_launch, execution_selection, gpu_memory
    from multigpubfs.graph_definition import GraphDefinition
    from multigpubfs.process_control import NativeGraphAdmissionError, ProfileBudgetExpired

    class Store(dict):
        def put(self, key, value, *, deadline):
            self[key] = value

        def try_get(self, key, *, deadline, ranks=None):
            assert ranks in (None, 1)
            if key.endswith("/stop"):
                clock.now += 0.125  # Outbound control cost also prices the return trip.
            return self.get(key) if ranks is None else [self[key + "0"]]

    clock = SimpleNamespace(now=100.0, perf_counter=lambda: clock.now, monotonic=lambda: clock.now)
    store = Store()
    cluster = SimpleNamespace(placement=SimpleNamespace(rank=0, world=1), scratch=tmp_path,
                              store=store, sequence=1, _local_device=lambda: 0)
    graph = GraphDefinition.permutation([[1, 0, 2], [0, 2, 1]] if mode == "certified" else [[1, 2, 0]],
                                        [0, 1, 2])
    sizes = [1, 2] if mode == "certified" else [1, 1]
    plan = {"world": 1, "shards": 1, "batch": 64}
    admission = dict(graph_digest=graph.digest(), devices=[0], plan=plan, rank_plans=[plan],
                     additional_reserve_bytes=0)
    inherited_key = "MGBFS_PROFILE_SOFT_DEADLINE_MS"
    env = {"MGBFS_EXPERIMENTAL_SEGMENTED24": "0" if mode == "legacy" else "1", inherited_key: "9999"}
    reason = "DEADLINE" if expected_ms is not None else "PROFILE_LAYER_LIMIT"
    launches = []

    def child(command, *, env, **_):
        assert command[1] == "graph-rank" and command[-1] == "0"
        launches.append(env.get(inherited_key))
        if mode in ("archive", "legacy"):
            return SimpleNamespace(poll=lambda: 1, returncode=1)
        if mode in ("preseed-refusal", "postseed-failure"):
            phase = "segmented-host-memory" if mode == "preseed-refusal" else "bfs"
            fault = {"phase": phase, "message": "SEGMENTED_HOST_FAILURE phase=memory rank=0 error=DENSE_BITMAP_NO_VRAM"}
            Path(env["MGBFS_JOB_PHASE_PATH"]).write_text(json.dumps({
                "schema": 1, "pid": 100, "phase": phase, "entered": {},
                "native_error": fault, "native_secondary_error_count": 0,
            }), encoding="utf-8")
            return SimpleNamespace(pid=100, poll=lambda: 1, returncode=1)
        output = Path(command[6])
        output.mkdir()
        states = b"{}"
        (output / "states.json").write_bytes(states)
        report = dict(status="INCOMPLETE", reason=reason, layer_sizes=sizes, layer_committed_seconds=[0, 0.1],
                      graph_digest=graph.digest(), rank=0, world=1, device=0, plan=plan,
                      states_sha256=hashlib.sha256(states).hexdigest(), backend="EXPERIMENTAL_SEGMENTED24",
                      segment_strategy="atomic", segment_memory={"admitted_owner_cuts": [0, 1 << 32],
                                                                  "admitted_batch": 64})
        (output / "report.json").write_text(json.dumps(report), encoding="utf-8")
        return SimpleNamespace(poll=lambda: 0, returncode=0)

    def choose(_graph, _candidates, _preset, _deadline, collect, **_):
        if mode == "preseed-refusal":
            with pytest.raises(NativeGraphAdmissionError) as caught:
                collect("baseline", None, 2, clock.now + lease)
            assert caught.value.native_code == "DENSE_BITMAP_NO_VRAM"
        elif mode in ("archive", "legacy", "postseed-failure"):
            with pytest.raises(ProfileBudgetExpired):
                collect("baseline", None, 2, clock.now + lease)
        else:
            result = collect("baseline", None, 2, clock.now + lease)
            assert result["reason"] == reason and result["layer_sizes"] == sizes
        return "baseline", {"status": "INCONCLUSIVE"}

    # Prefix analysis and the collective use the same absolute deadline.
    monkeypatch.setattr(execution_selection, "monotonic", clock.monotonic)
    monkeypatch.setattr(distributed_launch, "time", clock)
    monkeypatch.setattr(external_pilots, "time", clock)
    monkeypatch.setattr(distributed_launch, "_execution_graph_plan", lambda *_, **kwargs: admission)
    monkeypatch.setattr(execution_selection, "choose_execution", choose)
    monkeypatch.setattr(gpu_memory, "sample_local_peak", lambda *_: nullcontext({}))
    monkeypatch.setattr(subprocess, "Popen", child)
    distributed_launch.profile_external_execution(
        graph, "mgbfs", {"baseline": env}, "maxmemory" if mode == "maxmemory" else "balanced", "baseline",
        [{"physical_free_bytes": 1024, "cold_additional_reserve_bytes": 0}], cluster, clock.now + 10,
        dense_domains={}, geometry_by_arm={"baseline": (1, 64)}, soft_deadline_capable=mode != "no-capability",
        archive_directory=tmp_path / "archive" if mode == "archive" else None,
    )
    assert launches == [expected_ms] and env[inherited_key] == "9999"


@pytest.mark.parametrize("other", [{}, {"_execution_admission_refusal": "BITMAP_DOMAIN_NO_VRAM"}, None])
def test_external_portfolio_requires_all_rank_admission_refusals(other):
    from multigpubfs.distributed_launch import _execution_prefix
    from multigpubfs.process_control import ProfileBudgetExpired

    rank_zero = {external_pilots.PILOT_ADMISSION_REFUSAL: "DENSE_BITMAP_NO_VRAM"}
    reports = [rank_zero] if other is None else [rank_zero, other]
    with pytest.raises(ProfileBudgetExpired, match="EXTERNAL_EXECUTION_ARM_UNAVAILABLE"):
        _execution_prefix({"plan": {"world": 2}}, reports)


@pytest.mark.parametrize("matching", [True, False])
def test_external_production_preseed_refusal_waits_for_pid_exit(tmp_path, matching):
    from threading import Event

    from multigpubfs.distributed_launch import _retire_external_preseed_refusal
    from multigpubfs.process_control import NativeGraphAdmissionError

    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
    coordinator = ControlStore("127.0.0.1", port, 0, "preseed-production", 5)
    peer = ControlStore("127.0.0.1", port, 1, "preseed-production", 5)
    peer_waiting, peer_exit = Event(), Event()
    coordinator_exit = Event()
    coordinator_exit.set()
    scalar_reads = [[], []]
    rank_collections = [set(), set()]

    class ObservedStore:
        def __init__(self, store, rank):
            self.store = store
            self.rank = rank

        def put(self, key, value, **kwargs):
            return self.store.put(key, value, **kwargs)

        def get(self, key, **kwargs):
            scalar_reads[self.rank].append(key)
            return self.store.get(key, **kwargs)

        def try_get(self, key, *, ranks, **kwargs):
            rank_collections[self.rank].add((key, ranks))
            return self.store.try_get(key, ranks=ranks, **kwargs)

    class Process:
        returncode = None

        def __init__(self, release, waiting):
            self.release = release
            self.waiting = waiting

        def wait(self, timeout=None):
            self.waiting.set()
            if not self.release.wait(timeout):
                raise subprocess.TimeoutExpired("fixture", timeout)
            self.returncode = 1
            return self.returncode

        def poll(self):
            return self.returncode

    def run(rank, store, process, code):
        job = SimpleNamespace(returncode=1, worker=SimpleNamespace(process=process))

        def close_worker():
            assert process.poll() == 1

        cluster = SimpleNamespace(_close_worker=close_worker)
        return _retire_external_preseed_refusal(
            ObservedStore(store, rank), "production", rank, 2, job, cluster, code, tmp_path / str(rank),
        )

    code = "DENSE_BITMAP_NO_VRAM"
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(run, 0, coordinator, Process(coordinator_exit, Event()), code)
            second = pool.submit(run, 1, peer, Process(peer_exit, peer_waiting),
                                 code if matching else "BITMAP_DOMAIN_NO_VRAM")
            try:
                assert peer_waiting.wait(2)
                prefix = "production/preseed-refusal/"
                assert coordinator.get(prefix + "retired/0", timeout=2) == code
                assert coordinator.try_get(prefix + "retired/1") is None
                assert coordinator.try_get(prefix + "verdict") is None and not first.done()
            finally:
                peer_exit.set()
            for rank, result in enumerate((first, second)):
                if matching:
                    error = result.result(timeout=5)
                    assert isinstance(error, NativeGraphAdmissionError)
                    assert error.native_code == code and error.drained_rank_output == tmp_path / str(rank)
                else:
                    with pytest.raises(RuntimeError, match="EXTERNAL_PRESEED_REFUSAL_CONSENSUS_MISMATCH"):
                        result.result(timeout=5)
            assert scalar_reads == [[prefix + "verdict"], [prefix + "verdict"]]
            assert rank_collections == [{(prefix + "retired/", 2), (prefix + "consumed/", 2)}, set()]
    finally:
        coordinator.close()
        peer.close()


@pytest.mark.parametrize("timed_commits", [False, True], ids=["aggregate", "per-input"])
def test_certified_external_portfolio_prices_fresh_rounds(tmp_path, monkeypatch, timed_commits):
    from multigpubfs import distributed_launch, execution_selection
    from multigpubfs.graph_definition import GraphDefinition

    start = list(range(13))
    generators = []
    for left in range(len(start) - 1):
        move = start.copy()
        move[left], move[left + 1] = move[left + 1], move[left]
        generators.append(move)
    graph = GraphDefinition.permutation(generators, start)
    layers = graph.exact_layer_sizes(1)
    cluster = SimpleNamespace(placement=SimpleNamespace(rank=0, world=2), scratch=tmp_path,
                              store=None, sequence=1, _local_device=lambda: 0)
    plan = {"world": 2, "shards": 1, "batch": 64, "queue_capacity": 128}
    admission = dict(plan=plan, rank_plans=[plan, plan], owner_cuts=[0, 1 << 31, 1 << 32])
    # Coordinate both clocks used by the collective wrapper. The native
    # times below must elapse before the selector prices the extension.
    # Cross a binary exponent boundary on the first measured second.
    # Subtraction then loses one representable tick of the start clock.
    from math import inf, nextafter
    now, launches, depths = [nextafter(1023., inf)], [], []
    read = lambda: now[0]
    monkeypatch.setattr(execution_selection, "monotonic", read)
    monkeypatch.setattr(distributed_launch, "time", SimpleNamespace(monotonic=read, perf_counter=read))

    def run_trials(_store, _rank, _world, deadline, _admit, _launch, choose, *, max_trials, **_):
        def probe(variant, _cutoff):
            if len(launches) == max_trials:
                return None
            candidate, depth, _lease = variant
            finalist = len(launches) >= 2
            launches.append(candidate)
            seconds = 1.0 if (candidate == "packed") == finalist else 2.0
            now[0] += seconds
            assert now[0] <= _cutoff
            depths.append(depth)
            report = dict(status="INCOMPLETE", reason="PROFILE_LAYER_LIMIT", bfs_seconds=seconds,
                          layer_sizes=layers[:depth + 1])
            if timed_commits:
                # Equal cost per expanded parent within this measured pass.
                # A single aggregate cannot distinguish this from barriers.
                work = sum(layers[:depth])
                report["layer_committed_seconds"] = [seconds * sum(layers[:i]) / work
                                                      for i in range(depth + 1)]
            return admission, [report]

        return choose(deadline, probe)

    monkeypatch.setattr(external_pilots, "run_execution_trials", run_trials)
    monkeypatch.setattr(distributed_launch, "_execution_prefix", lambda _plan, reports: reports[0])
    inventory = {"physical_free_bytes": 1024, "cold_additional_reserve_bytes": 0}
    result = distributed_launch.profile_external_execution(
        graph, "mgbfs", {"current": {}, "packed": {}}, "balanced", "current", [inventory, inventory],
        cluster, now[0] + 40, dense_domains={},
    )

    print("DETAIL", depths, [(a.get("wall_seconds"),a.get("native_seconds")) for a in result["evidence"]["attempts"]])
    if not timed_commits:
        assert launches == ["current", "packed"] and depths[0] == depths[1]
        evidence = result["evidence"]
        decision = evidence["certified_replay"]
        assert not decision["probe"] and evidence["certified_final_depth"] == depths[0]
        assert decision["scenarios"]["barrier_and_input"]["net_seconds"] <= 0
        assert result["selected"] == "current"
        return
    assert launches == ["current", "packed", "current", "packed"]
    assert depths[0] == depths[1] < depths[2] == depths[3]
    assert result["evidence"]["screening"]["selected"] == "current"
    assert result["evidence"]["final_round"]["selected"] == result["selected"] == "packed"


@pytest.mark.parametrize("late", [False, True], ids=["launched", "lease_expired_before_peer_start"])
def test_delayed_launch_and_reap_ack_respect_coordinator_deadline(tmp_path, monkeypatch, late):
    first_trial = "segmented-profile/trial-0"
    delay = 0.82
    ack_outage = 0.88
    acknowledgements = {}
    received_launch = {}
    children = []

    class DelayedCoordinator(ControlStore):
        def try_get(self, key, **kwargs):
            value = super().try_get(key, **kwargs)
            if key == f"{first_trial}/ready/" and value is not None:
                time.sleep(0.45)
            return value

    class DelayedPeer(ControlStore):
        def _request(self, path, key, value=None, *, timeout=3):
            if path == "/put" and key == f"{first_trial}/reaped/1":
                now = time.perf_counter()
                if not hasattr(self, "ack_available_at"):
                    self.ack_available_at = now + ack_outage
                if now < self.ack_available_at:
                    raise OSError("transient ACK path outage")
            result = super()._request(path, key, value, timeout=timeout)
            if path == "/put" and key == f"{first_trial}/reaped/1":
                acknowledgements[1] = value
            return result

        def await_value(self, key, **kwargs):
            request = super().await_value(key, **kwargs)
            if key == f"{first_trial}/launch" and request is not None:
                received_launch.update(request)
                time.sleep(request["lease_seconds"] if late else delay)
            return request

        def try_get(self, key, **kwargs):
            value = super().try_get(key, **kwargs)
            if key == f"{first_trial}/stop" and value:
                if not hasattr(self, "stop_visible_at"):
                    self.stop_visible_at = time.perf_counter() + delay
                if time.perf_counter() < self.stop_visible_at:
                    return None
            return value

    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
    coordinator = DelayedCoordinator("127.0.0.1", port, 0, "delayed-pilot", 7)
    peer = DelayedPeer("127.0.0.1", port, 1, "delayed-pilot", 7)
    baseline = {"plan": {"batch": 64}}
    config = {"graph_digest": "fixture", "additional_reserve_bytes": 0}
    real_popen = subprocess.Popen
    deadlines = {}

    def child(command, **kwargs):
        assert "MGBFS_PROFILE_SOFT_DEADLINE_MS" not in kwargs["env"]
        process = real_popen([sys.executable, "-c", "import time; time.sleep(15)"], **kwargs)
        children.append(process)
        return process

    monkeypatch.setenv("MGBFS_PROFILE_SOFT_DEADLINE_MS", "9999")
    monkeypatch.setattr(subprocess, "Popen", child)
    startup_deadline = time.monotonic() + 3

    def run(rank, store):
        folder = tmp_path / str(rank)
        folder.mkdir()
        native = partial(external_pilots.launch_trial, store, temporary=folder, native=sys.executable,
                         definition=folder / "unused.json", env=os.environ, rank=rank, world=2, device=0)

        def launch(label, received, deadline):
            deadlines[rank] = deadline
            return native(label, received, deadline)

        return external_pilots.run_batch_trials(store, rank, 2, baseline, startup_deadline,
                                               lambda *_: (baseline, config), lambda *_: None, launch)

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(run, 1, peer)
            with pytest.raises(RuntimeError, match="EXTERNAL_PROFILE_REFERENCE_UNAVAILABLE") as local:
                run(0, coordinator)
            with pytest.raises(RuntimeError, match="EXTERNAL_PROFILE_REFERENCE_UNAVAILABLE") as remote:
                pending.result(timeout=2)
        profile = local.value.trial_evidence
        assert remote.value.trial_evidence == profile
        assert profile["selected_batch"] is None
        assert profile["attempted_batches"] == [64] and not profile["measured"]
        assert received_launch and acknowledgements == {1: None}
        assert all(child.poll() is not None for child in children)
        if late:
            # A delayed peer must confirm cancellation without starting a
            # child on an expired lease. Its absent deadline is intentional.
            assert set(deadlines) == {0} and len(children) == 1
        else:
            assert set(deadlines) == {0, 1} and len(children) == 2
            assert deadlines[1] <= deadlines[0]
    finally:
        coordinator.close()
        peer.close()


def test_late_ready_cancels_before_launch_and_publishes_selection(monkeypatch):
    """The ready response itself consumes all of the shared lease."""
    now = [100.0]
    clock = SimpleNamespace(perf_counter=lambda: now[0], monotonic=lambda: now[0])
    monkeypatch.setattr(external_pilots, "time", clock)

    class Store(dict):
        def put(self, key, value, *, deadline):
            assert now[0] < deadline
            self[key] = value

        def try_get(self, key, *, ranks, deadline):
            assert key.endswith("/ready/") and ranks == 2
            now[0] = deadline
            return [True, True]

    store = Store()
    baseline = {"plan": {"batch": 20}}

    def unexpected(*_):
        pytest.fail("No planning or child may start after expiry")

    selected, evidence = external_pilots.run_batch_trials(
        store, 0, 2, baseline, now[0] + 1, unexpected, unexpected, unexpected)
    assert selected == baseline and not evidence["measured"]
    assert evidence["status"] == "EXTERNAL_PROFILE_CANCELLED_BEFORE_LAUNCH"
    assert evidence["cancellation"] == "RANK_NOT_READY"
    assert store["segmented-profile/selection"] == {"admission": baseline, "profile": evidence}
    assert not any(key.endswith("/launch") for key in store)
