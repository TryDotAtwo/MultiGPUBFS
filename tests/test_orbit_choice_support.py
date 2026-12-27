from multigpubfs import _topspin as orbit


def test_storage_and_decode_support_survives_coordinate_reordering(monkeypatch):
    plans = [dict(mode="dense", coordinates=key, rotation_adjacent_moves=1) for key in ("a", "b")]
    monkeypatch.setattr(orbit, "automatic_requests", lambda *args, **kwargs: plans)

    def support(env):
        rows = orbit.rotation_execution_candidates(None, None, "balanced", env)
        result = {(r["coordinates"], r.get("orbit_storage_bits", 3),
                   r.get("rotation_direct_steps", True)) for r in rows.values()}
        assert len(result) == len(rows)
        return result

    expected = {(p["coordinates"], width, direct) for p in plans
                for width in orbit._ORBIT_MODES for direct in (False, True)}
    assert support({}) == expected
    plans.reverse()
    assert support({}) == expected
    assert support({"MGBFS_ORBIT_DIRECT_STEPS": "1"}) == {r for r in expected if r[2]}
