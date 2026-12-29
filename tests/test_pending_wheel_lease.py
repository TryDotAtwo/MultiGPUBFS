"""The first decision precedes a finished package. No Vast access required."""
from pathlib import Path


def test_pending_build_conditioning(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/vast_bfs"))
    from retention import pipeline, decide, POLL
    restores = [(POLL, True), (POLL, False)]
    builds = [(POLL, True), (2*POLL, False), (2*POLL, True)]
    rows = pipeline(builds, restores, POLL)
    assert rows == [(POLL, False), (POLL, False), (2*POLL, True), (2*POLL, False)]
    assert decide(rows, 0, 2*POLL, 3*POLL, 1, 0)["action"] == "release"
    ready = pipeline(builds[-1:], restores[:1], POLL)
    assert decide(ready, 0, 2*POLL, 3*POLL, 1, 0)["action"] == "keep"
    assert decide(ready, 0, POLL, 3*POLL, 1, 0)["action"] == "release"
