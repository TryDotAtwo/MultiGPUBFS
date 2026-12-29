"""Controller clock and posterior tests without a paid host."""
from pathlib import Path
from types import SimpleNamespace
import io


def test_phase_change_prices_only_future_wait(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/vast_bfs"))
    import retention as r
    tick = r.POLL
    now = [0]
    monkeypatch.setattr(r, "time", SimpleNamespace(time=lambda: now[0],
                        sleep=lambda delta: now.__setitem__(0, now[0]+delta)))
    monkeypatch.setattr(r, "seconds", lambda end: end-now[0])
    class Archive:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def extractfile(self, name):
            return io.BytesIO(b'{"dependency_seconds":0,"input_seconds":0}')
    monkeypatch.setattr(r.tarfile, "open", lambda *args: Archive())
    monkeypatch.setattr(r, "pending", lambda *args: (1, now[0], [(tick, True)], 1))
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


def test_failure_contributes_mass_without_order_veto(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/vast_bfs"))
    from retention import decide, POLL
    rows = [(POLL, True), (POLL, False)]
    for history in (rows, rows[::-1]):
        assert decide(history, 0, 2*POLL, 3*POLL, 1, 0)["action"] == "keep"
        assert decide(history, 0, 2*POLL, 2*POLL, 1, 0)["action"] == "release"
