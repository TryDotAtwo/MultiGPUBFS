"""Control clocks and worker safety through the local pilot entry points."""
from types import SimpleNamespace

import pytest

from multigpubfs import generic_session, launch
from multigpubfs.pilot_timing import ControlTimes, PilotWindow, launch_geometry
from multigpubfs.process_control import PilotWallDeadline, ProfileBudgetExpired


class Clock:
    now = 0.

    def monotonic(self):
        return self.now

    def sleep(self, delay):
        self.now += delay


def test_verified_commit_prices_are_conditioned_on_admission_and_not_a_poll_floor():
    def geometry(batch):
        admission = dict(devices=[0, 1], rank_plans=[{"batch": batch}] * 2)
        return launch_geometry(admission, None, backend="segmented24", preset="balanced",
                               archive=False, strategy="batch")

    prices = {}
    history = prices.setdefault(geometry(32), [])
    cold = PilotWindow(1., history)
    assert cold.native_milliseconds(1.-.0005) is None
    assert cold.native_milliseconds(1.-.0015) == 1
    assert cold.evidence()["source"] == "unobserved"

    # Two simultaneous ranks each spend 1/16 on setup and 3/16 on
    # work. The measured return cost is 1/8, not a sum of rank times.
    part = dict(layer_sizes=[1, 1, 2], setup_seconds=1/16, bfs_seconds=3/16,
                layer_committed_seconds=[0., 1/16, 3/16])
    cold.record([part, part], 0., 3/8, archive=False)
    cold.record([part, part], 0., 1/2, archive=False)
    warm = PilotWindow(1., prices[geometry(32)])
    assert warm.native_milliseconds(0.) == 625
    with pytest.raises(ProfileBudgetExpired):
        warm.admit(.8)
    warm.admit(.7)
    assert .7 < warm.cancel_at < 1.
    new = PilotWindow(1., prices.setdefault(geometry(64), []))
    new.admit(.8)
    assert not new.history


def test_pinned_rpc_consumes_only_the_shared_lease_and_never_reuses_pending_jobs(monkeypatch, tmp_path):
    clock = Clock()
    monkeypatch.setattr(generic_session, "time", clock)
    submitted = []
    latency = .002

    class Process:
        pid = 1
        status = None

        def poll(self):
            return self.status

        def terminate(self):
            self.status = -15

    class Worker:
        root = tmp_path
        rank = device = 0
        process = Process()

        def submit(self, operation, _args, _env):
            submitted.append(operation)
            ready = clock.now + latency
            return SimpleNamespace(worker=self, poll=lambda: 0 if clock.now >= ready else None,
                                   response={"ok": True, "result": {"device": 0}}, phase=lambda: None,
                                   sequence=len(submitted), log_offset=0)

    worker = Worker()
    pool = SimpleNamespace(generation=1, workers=[worker], poisoned=False, control_times=ControlTimes())
    pool.close_workers = pool.workers.clear
    selection = pool, pool.generation, (worker,), "native", (0,)
    monkeypatch.setattr(generic_session, "_active", pool)
    read = generic_session.read_owner_pilot_inventory
    assert read(selection, {}, .01, release_storage=True) == [{"device": 0}]
    assert submitted == ["release-memory", "inventory"]
    assert generic_session.owner_control_seconds(selection) == pytest.approx(latency)
    # Too short even at the fastest previously measured cost. No command
    # has been posted and no healthy worker has been invalidated.
    with pytest.raises(ProfileBudgetExpired):
        read(selection, {}, clock.now + .001)
    assert not pool.poisoned and len(submitted) == 2
    # A missing reply after dispatch is a different failure. Retire the
    # entire generation, even though no part of the graph was expanded.
    latency = 1.
    end = clock.now + .01
    with pytest.raises(RuntimeError, match="RESIDENT_INVENTORY_UNHEALTHY"):
        read(selection, {}, end)
    assert clock.now == end
    assert pool.poisoned and not pool.workers and worker.process.poll() is not None


@pytest.mark.parametrize("reply", [True, False])
def test_cooperative_cancel_wakes_before_poll_and_honors_hard_deadline(monkeypatch, tmp_path, reply):
    clock = Clock()
    monkeypatch.setattr(launch, "time", clock)
    window = PilotWindow(.001, [], control=.0005, source="current_resident_inventory")

    class Job:
        returncode = None
        sent = []

        def poll(self):
            return self.returncode

        def phase(self):
            return None

        def request_cancel(self):
            self.sent.append(clock.now)
            if reply:
                self.returncode = 0

    job = Job()

    def supervise():
        return launch._supervise_rank_jobs(
            [job], tmp_path, 0., None, deadline=window.end, deadline_error=PilotWallDeadline,
            cancel_at=window.end, pilot_window=window, pilot_devices=(0,),
        )

    if reply:
        assert supervise()
    else:
        with pytest.raises(PilotWallDeadline):
            supervise()
    assert job.sent == [.0005] and clock.now <= window.end
