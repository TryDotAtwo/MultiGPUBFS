"""Provider doubles only. This file never creates, lists or destroys real instances."""
import io
import json
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import controller
from provider import API, GITHUB, REPO, VAST, choose, cost, endpoint, number, owned, launch_body
from request import authorize, REQUEST, BRANCH
from timer import arm

LABEL = "mgbfs-123-0123456789ab"
IMAGE = "python@sha256:" + "a" * 64
OFFER = dict(id=7, machine_id=8, num_gpus=2, gpu_name="RTX 3060", duration=86400, cuda_max_good=12.0,
             verification="verified", rentable=True, rented=False, direct_port_count=1, disk_space=80,
             dph_total=.25, storage_cost=.12, inet_down_cost=.001, inet_up_cost=0)
OTHER = {"id": 11, "label": "unrelated"}
OUR = dict(OFFER, id=12, label=LABEL, actual_status="running", public_ipaddr="192.0.2.123",
           ports={"22/tcp": [{"HostPort": "32001"}]})


class Provider:
    def __init__(self, *, lost=False, live=False):
        self.lost, self.live = lost, live
        self.creates = self.deletes = self.readbacks = 0

    def call(self, path, end, method="GET", data=None):
        if method == "POST" and path == "v0/bundles/":
            return {"offers": [dict(OFFER, num_gpus=1, dph_total=.01), dict(OFFER, dph_total=12),
                               dict(OFFER, id=9, cuda_max_good=11.8, dph_total=.01), OFFER]}
        if method == "PUT" and path == "v0/asks/7/":
            assert data["label"] == LABEL and data["image"] == IMAGE
            assert data["env"].split() == ["-e", "NVIDIA_DRIVER_CAPABILITIES=compute,utility"]
            assert data["target_state"] == "running" and data["cancel_unavail"] is True
            self.creates += 1
            self.live = True
            if self.lost:
                raise TimeoutError("lost after commit")
            return {"new_contract": OUR["id"]}
        if method == "DELETE":
            assert path == "v0/instances/12/" and self.live
            self.deletes += 1
            self.live = False
            return {}
        assert method == "GET"
        if path == "v1/instances/":
            return {"instances": [OTHER], "next_token": "second"}
        assert path == "v1/instances/?after_token=second"
        if self.deletes and not self.live:
            self.readbacks += 1
        return {"instances": [OUR] if self.live else []}


class Contracts(unittest.TestCase):
    def test_only_owner_request_can_spend(self):
        env = dict(GITHUB_REPOSITORY=REPO, GITHUB_ACTOR=REPO.split("/")[0], GITHUB_EVENT_NAME="push",
                   GITHUB_SHA="new", GITHUB_REF=BRANCH, GITHUB_RUN_ATTEMPT="1", BEFORE_SHA="a", AFTER_SHA="b")
        intent = dict(mode="paired", parent="old", allocation_usd="0.9", before="a", after="b", expires=int(time.time())+60)
        push = dict(before="old", after="new")
        self.assertIsNone(authorize(push, env, ["docs/note.md"], intent))
        self.assertEqual(number(".9"), authorize(push, env, [REQUEST], intent))
        for field in (dict(GITHUB_RUN_ATTEMPT="2"), dict(GITHUB_ACTOR="other"), dict(GITHUB_REF="elsewhere")):
            with self.assertRaises(ValueError):
                authorize(push, dict(env, **field), [REQUEST], intent)
        for invalid in (dict(parent="earlier"), dict(expires=0), dict(allocation_usd="1.01"), dict(after="other")):
            with self.assertRaises(ValueError):
                authorize(push, env, [REQUEST], dict(intent, **invalid))

    def test_offer_and_live_rate(self):
        self.assertGreater(cost(OFFER, 3600), number(".25"))
        with self.assertRaises(RuntimeError):
            choose(Provider(), time.time()+1, 3600, number(".25"), 12000)
        with self.assertRaises(RuntimeError):
            choose(Provider(), time.time()+1, 3600, number("1"), 12010)
        with self.assertRaises(RuntimeError):
            controller.check_live(dict(OUR, dph_total=2), OFFER, 3600, number("1"))
        with self.assertRaises(RuntimeError):
            controller.check_live(dict(OUR, machine_id=20), OFFER, 3600, number("1"))
        with self.assertRaises(ValueError):
            endpoint(dict(OUR, public_ipaddr="127.0.0.1"))

    def test_retry_uses_a_different_machine_after_confirmed_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lease.json"
            receipt = dict(machine=OFFER["machine_id"], label=LABEL, contract=OUR["id"])
            path.write_text(json.dumps(receipt))
            with self.assertRaises(RuntimeError):
                controller.previous_machine(tmp, 123)
            path.write_text(json.dumps(dict(receipt, absent_at=1)))
            with self.assertRaises(RuntimeError):
                controller.previous_machine(tmp, 124)
            failed = {controller.previous_machine(tmp, 123)}
            with self.assertRaisesRegex(RuntimeError, "no eligible offer"):
                choose(Provider(), time.time()+1, 3600, number("1"), 12000, failed_machines=failed)
            (Path(tmp) / "paired.tgz").touch()
            with self.assertRaises(RuntimeError):
                controller.previous_machine(tmp, 123)

    def test_no_stale_contract_or_false_absence(self):
        with self.assertRaises(RuntimeError):
            owned(Provider(live=True), LABEL, time.time()+10, 9)
        with self.assertRaises(RuntimeError):
            owned(Provider(live=True), LABEL, time.time()+10, OTHER["id"])

    def test_no_charge_retry_after_rate_limit(self):
        class Limit:
            def __init__(self):
                self.count = 0

            def open(self, *args, **kwargs):
                self.count += 1
                if self.count == 1:
                    raise HTTPError("unused", 429, "slow down", {"Retry-After": "9"}, None)
                return io.BytesIO(b'{"instances": []}')
        opener = Limit()
        with self.assertRaises(RuntimeError):
            API(VAST, "fixture", opener).call("v0/asks/7/", time.time()+30, "PUT", {})
        self.assertEqual(opener.count, 1)
        with patch("provider.time.sleep") as sleep:
            client = API(VAST, "fixture", Limit())
            client.call("v1/instances/", time.time()+30)
            self.assertEqual(client.inventory_retries["HTTP_429"]["count"], 1)
            sleep.assert_called_once_with(9)

    def test_release_on_lost_reply_and_on_worker_error(self):
        with tempfile.TemporaryDirectory() as tmp, patch("provider.time.sleep", lambda _: None):
            root = Path(tmp)
            (root / "binding.json").write_text(json.dumps({"image": IMAGE, "driver_minimum": 12000}))
            for lost in (True, False):
                api = Provider(lost=lost)
                with patch("controller.Remote") as client, patch("controller.endpoint", return_value=("test", 2222)):
                    client.return_value.ready.return_value = True
                    client.return_value.execute.side_effect = RuntimeError("worker failure")
                    with self.assertRaisesRegex((RuntimeError, TimeoutError), "lost after commit|worker failure"):
                        controller.provision(api, LABEL, root, root, int(time.time()) + controller.LEASE_SECONDS, number("1"),
                                             root / "key", "ssh-ed25519 YWJj")
                self.assertEqual((api.creates, api.deletes, api.readbacks), (1, 1, 1))
                self.assertEqual(json.loads((root / "lease.json").read_text())["contract"], 12)

    def test_guard_handles_late_visibility_after_owner_loss(self):
        api = Provider()
        ticks = [0]
        def pause(n):
            ticks[0] += n
            if ticks[0] >= 120 and not api.deletes:
                api.live = True
        with patch("controller.job", return_value={"status": "completed", "conclusion": "cancelled"}), \
                patch("controller.time.time", side_effect=lambda: ticks[0]):
            controller.watch(api, None, 3, LABEL, 600, pause=pause)
        self.assertEqual((api.deletes, api.readbacks), (1, 1))

    def test_guard_distinguishes_closed_lease_from_lost_create(self):
        api = Provider(live=True)
        ticks = [0]

        def pause(n):
            ticks[0] += n
            api.live = False  # The owner removed the VM, but the benchmark failed.

        checked = {"name": controller.CLEANUP, "conclusion": "success"}
        replies = [{"status": "in_progress"},
                   {"status": "completed", "conclusion": "failure", "steps": [checked]}]
        with patch("controller.job", side_effect=replies), \
                patch("controller.time.time", side_effect=lambda: ticks[0]):
            observed = controller.watch(api, None, 3, LABEL, 600, pause=pause)
        self.assertEqual((observed, api.deletes), (OUR["id"], 0))
        self.assertLess(ticks[0], 600)

    def test_posted_amount_is_scoped_and_optional_after_release(self):
        from unittest.mock import Mock
        api = Mock()
        unrelated = dict(type="instance", source="instance-112", amount=999)
        first = dict(success=True, results=[unrelated], next_token="page2")
        row = dict(type="instance", source="instance-12", amount=.17,
                   metadata=dict(label=LABEL), items=[dict(type="gpu", amount=.16)])
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            path = output / "lease.json"
            for response, expected in [(dict(success=True, results=[row]), "POSTED_TO_DATE"),
                                       (dict(success=True, results=[]), "PENDING"),
                                       (RuntimeError("no billing scope"), "UNAVAILABLE")]:
                api.call.side_effect = [first, response]
                path.write_text(json.dumps(dict(label=LABEL, start=int(time.time()), reserved_usd=".5")))
                controller.record_billing(api, output, LABEL, 12)
                trace = json.loads(path.read_text())
                self.assertEqual(trace["billing"], expected)
                self.assertIn("after_token=page2", api.call.call_args.args[0])
                self.assertNotIn("instance-112", path.read_text())
                if expected == "POSTED_TO_DATE":
                    self.assertEqual(trace["posted_usd"], "0.17")
                    self.assertFalse(trace["posted_over_reservation"])
                else:
                    self.assertNotIn("posted_usd", trace)

    def test_instance_timer(self):
        with tempfile.TemporaryDirectory() as tmp:
            ticks = [0]
            def send(request, timeout):
                self.assertEqual(request.get_method(), "DELETE")
                self.assertTrue(request.full_url.endswith("/instances/12/"))
                self.assertEqual(ticks[0], 44)
                raise StopIteration
            with self.assertRaises(StopIteration):
                arm("12", "scoped", 44, marker=Path(tmp) / "armed", clock=lambda: ticks[0],
                    pause=lambda n: ticks.__setitem__(0, ticks[0]+n), send=send)


def check_detached_timer():
    # Exercise the on-start shell and the timer across the parent's exit.
    # Replace the instance network call with an isolated local acknowledgement.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        deadline = int(time.time()) + 3
        key = "ssh-ed25519 YWJj"
        timer = Path(__file__).with_name("timer.py").read_text()
        timer = timer.replace("/tmp/mgbfs-timer", tmp + "/mgbfs-timer")
        timer = timer.replace("from urllib.request import Request, urlopen",
                              "from urllib.request import Request\ndef urlopen(*a, **kw): os._exit(0)")
        with patch.object(Path, "read_bytes", return_value=timer.encode()):
            body = launch_body(IMAGE, LABEL, key, deadline)
        command = body["onstart"].replace("/root/", tmp + "/").replace("/tmp/mgbfs", tmp + "/mgbfs")
        command = command.replace("/usr/local/bin/python3", sys.executable)
        env = dict(PATH=os.environ["PATH"], CONTAINER_ID="12", CONTAINER_API_KEY="fixture")
        subprocess.run(["sh", "-c", command], env=env, check=True)
        marker = root / "mgbfs-timer"
        while time.time() < deadline and not marker.exists():
            time.sleep(.05)
        instance, end, pid = marker.read_text().split()
        assert (instance, end) == ("12", str(deadline))
        os.kill(int(pid), 0)
        assert (root / ".ssh/authorized_keys").read_text().strip() == key
        assert (root / ".no_auto_tmux").is_file()
        print("NONINTERACTIVE_SSH_AND_TIMER_READY_AFTER_START_SHELL_EXIT")


def exercise(role):
    # Real GitHub event delivery and job lifetimes, simulated provider. The
    # owner publishes no ID or receipt before leaving. Only the guard can clean up.
    gh = API(GITHUB, os.environ["GH_TOKEN"])
    run = int(os.environ["GITHUB_RUN_ID"])
    if role == "owner":
        controller.guard_ready(gh, run, time.time()+240)
        print("INDEPENDENT_GUARD_RUNNING")
    elif role == "watch":
        api = Provider(live=True)
        controller.watch(api, gh, run, LABEL, time.time()+360, pause=lambda n: time.sleep(min(n, 4)))
        assert api.deletes == api.readbacks == 1
        print("SIMULATED_LEASE_REMOVED_AFTER_OWNER_EXIT")


class Retention(unittest.TestCase):
    def test_wait_depends_on_live_build_age_and_cancellation(self):
        from retention import decide
        from provider import POLL
        def choice(history, age=0):
            return decide(history, age, 4*POLL, 3*POLL, 1., .1)
        history = [(POLL, True), (4*POLL, False), (POLL, True)]
        self.assertEqual(choice(history)["action"], "keep")
        self.assertEqual(choice(history, POLL)["action"], "release")
        self.assertEqual(choice([])["action"], "release")
        self.assertEqual(choice([(POLL, False)])["action"], "release")


    def test_pending_build_conditioning(self):
        from retention import pipeline, decide, POLL
        restores = [(POLL, True), (POLL, False)]
        builds = [(POLL, True), (2*POLL, False), (2*POLL, True)]
        rows = pipeline(builds, restores, POLL)
        assert rows == [(POLL, False), (POLL, False), (2*POLL, True), (2*POLL, False)]
        assert decide(rows, 0, 2*POLL, 3*POLL, 1, 0)["action"] == "release"
        ready = pipeline(builds[-1:], restores[:1], POLL)
        assert decide(ready, 0, 2*POLL, 3*POLL, 1, 0)["action"] == "keep"
        assert decide(ready, 0, POLL, 3*POLL, 1, 0)["action"] == "release"

    def test_phase_change_prices_only_future_wait(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from pathlib import Path
        import io
        import retention as r
        def replace(obj, name, value):
            change = patch.object(obj, name, value)
            self.addCleanup(change.stop)
            change.start()
        tick = r.POLL
        now = [0]
        replace(r, "time", SimpleNamespace(time=lambda: now[0],
                            sleep=lambda delta: now.__setitem__(0, now[0]+delta)))
        replace(r, "seconds", lambda end: end-now[0])
        class Archive:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def extractfile(self, name):
                return io.BytesIO(b'{"dependency_seconds":0,"input_seconds":0}')
        replace(r.tarfile, "open", lambda *args: Archive())
        replace(r, "pending", lambda *args: (1, now[0], [(tick, True)], 1))
        class Runs:
            def call(self, path, deadline):
                assert now[0] < deadline
                return dict(status="completed" if now[0] == 2*tick else "in_progress",
                            conclusion="success")
        live = dict(provision_seconds=1.5*tick, storage_cost=0, dph_total=1)
        assert r.wait_ready(Runs(), {"seconds":tick}, Path("."), live, 4*tick)
        assert now[0] == 2*tick
        now[0] = 0
        assert not r.wait_ready(Runs(), {"seconds":tick}, Path("."), live, 2.5*tick)
        assert now[0] == tick


    def test_failure_contributes_mass_without_order_veto(self):
        from retention import decide, POLL
        rows = [(POLL, True), (POLL, False)]
        for history in (rows, rows[::-1]):
            assert decide(history, 0, 2*POLL, 3*POLL, 1, 0)["action"] == "keep"
            assert decide(history, 0, 2*POLL, 2*POLL, 1, 0)["action"] == "release"

if __name__ == "__main__":
    if len(sys.argv) > 1:
        exercise(sys.argv[1])
    else:
        check_detached_timer()
        unittest.main()
