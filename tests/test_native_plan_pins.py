"""Explicit execution choices survive admission, profile selection and dispatch."""

import pytest

from multigpubfs import GraphDefinition, api, autotune, launch, open_session
from multigpubfs.cluster import Cluster, Placement
from multigpubfs.distributed_launch import _external_variants
from multigpubfs.generation import require_generator_plan


def graph():
    return GraphDefinition.permutation([[1, 0]], [0, 1])


@pytest.mark.parametrize("generator", ["cuda", "gemm"])
def test_short_generic_profile_keeps_explicit_generator(monkeypatch, generator):
    env = {"MGBFS_GENERIC_GENERATOR": generator}
    plan = dict(capacity=1024, batch=64, generator_backend=generator)
    monkeypatch.setattr(autotune, "_admit", lambda *_: dict(devices=[0], plan=plan))
    result = autotune.choose_size_profile(graph(), [0], None, 3, "native", env)
    assert result["status"] == "SMALL_OR_SHORT_WORKLOAD_CONSERVATIVE_PROFILE"
    assert result["generator_backend"] == generator
    assert autotune._profile_environment(env, result)["MGBFS_GENERIC_GENERATOR"] == generator
    assert autotune._profile_environment(env, {})["MGBFS_GENERIC_GENERATOR"] == generator
    assert {v[-1] for v in _external_variants(graph(), env, allow_gemm=True)} == {generator}
    assert {v[-1] for v in _external_variants(graph(), {}, allow_gemm=True)} == {"cuda", "gemm"}


@pytest.mark.parametrize("generator", ["cuda", "gemm"])
def test_generic_profile_rejects_different_generator_or_tier(generator):
    env = {"MGBFS_GENERIC_GENERATOR": generator}
    other = {"generator_backend": "gemm" if generator == "cuda" else "cuda"}
    with pytest.raises(RuntimeError, match="GENERATOR_MISMATCH|NATIVE_GEMM_CAPABILITY_REQUIRED"):
        require_generator_plan(other, env)
    with pytest.raises(RuntimeError, match="GENERATOR_MISMATCH"):
        autotune._profile_environment(env, other)
    with pytest.raises(RuntimeError, match="GENERATOR_MISMATCH"):
        autotune._profile_environment(env, dict(generator_backend=generator, size_profiles=[other]))


def test_forced_gemm_excludes_online_cuda_trials(monkeypatch):
    profile = dict(shards=2, batch=256, generator_backend="gemm", status="MEASURED_EQUAL_PREFIX_GPU_PROFILE")
    monkeypatch.setattr(autotune, "choose_profile", lambda *_args, **_kwargs: profile)
    result = autotune._choose_size_profile_uncached(
        graph(), [0, 1], None, 60, "native", {"MGBFS_GENERIC_GENERATOR": "gemm"})
    assert result["batch"] == 256 and result["generator_backend"] == "gemm"
    assert result["online_size_tuning"] is False


@pytest.mark.parametrize("gpus", [1, None])
def test_segmented_nearest_cannot_downgrade_on_one_device(monkeypatch, tmp_path, gpus):
    monkeypatch.setenv(launch._PATH_SEGMENTED_NEAREST, "1")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(api.BfsSession, "_native_runtime", lambda self: ("native", {}))
    monkeypatch.setattr(api.BfsSession, "_native_devices", lambda *_: (0,))
    monkeypatch.setattr(api, "_require_memory_backend", lambda *_: {"graph_path_nearest_v1": True})
    with open_session(gpus=gpus) as session:
        with pytest.raises(ValueError, match="SEGMENTED_NEAREST_REQUIRES_MULTIPLE_GPUS"):
            session.solve(graph(), targets=[[1, 0]], output=tmp_path / "one")
    assert not (tmp_path / "one").exists()


@pytest.mark.parametrize("mode,segmented,error", [
    ("nearest", None, OSError),
    ("window", "0", RuntimeError),
])
def test_cluster_path_probe_failure_stops_before_dispatch(monkeypatch, tmp_path, mode, segmented, error):
    from multigpubfs import native_distribution

    for key in (launch._PATH_SEGMENTED_NEAREST, launch._PATH_SEGMENTED_WINDOW,
                launch._PATH_COMPACT, "MGBFS_NATIVE_DISTRIBUTED_NEAREST"):
        monkeypatch.delenv(key, raising=False)
    if segmented is not None:
        monkeypatch.setenv(launch._PATH_SEGMENTED_WINDOW, segmented)
    probes = []

    def fail_probe(executable, *, devices):
        probes.append(devices)
        raise error("BROKEN_NATIVE_LIBRARY")

    monkeypatch.setattr(native_distribution, "native_runtime", fail_probe)
    placement = Placement.from_environment({
        "RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "2",
        "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "29500",
    })
    cluster = Cluster(placement, None, tmp_path)
    output = tmp_path / "paths"
    with open_session(gpus=2, tune="off") as session:
        with pytest.raises(error, match="BROKEN_NATIVE_LIBRARY"):
            cluster.solve(session, graph(), output, {"goal_mode": mode, "targets": [[1, 0]]})
    assert len(probes) == 1
    assert not output.exists()


@pytest.mark.parametrize("mode", ["nearest", "window"])
def test_cluster_rejects_missing_native_path_capability(monkeypatch, tmp_path, mode):
    from multigpubfs import native_distribution

    for key in (launch._PATH_SEGMENTED_NEAREST, launch._PATH_SEGMENTED_WINDOW,
                launch._PATH_COMPACT, "MGBFS_NATIVE_DISTRIBUTED_NEAREST"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(native_distribution, "native_runtime", lambda *_a, **_kw: ("native", {}))
    monkeypatch.setattr(launch, "_require_memory_backend", lambda *_: {})
    placement = Placement(0, 0, 2, "127.0.0.1", 29501, 29502, 29503, "test", 29504)
    cluster = Cluster(placement, None, tmp_path)
    output = tmp_path / "paths"
    with open_session(gpus=2, tune="off") as session:
        with pytest.raises(RuntimeError, match="NATIVE_PATH_NO_COMPATIBLE_PLAN"):
            cluster.solve(session, graph(), output, {"goal_mode": mode, "targets": [[1, 0]]})
    assert not output.exists()


def test_segmented_nearest_rejects_single_rank_at_both_launch_boundaries(monkeypatch, tmp_path):
    monkeypatch.setenv(launch._PATH_SEGMENTED_NEAREST, "1")
    monkeypatch.setenv("WORLD_SIZE", "1")
    with pytest.raises(ValueError, match="SEGMENTED_NEAREST_REQUIRES_MULTIPLE_GPUS"):
        launch.run_graph(graph(), tmp_path / "direct", devices=[0], backend="generic",
                         autotune=False, _path_targets=[[1, 0]])
    placement = Placement.from_environment({
        "RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1",
        "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "29500",
    })
    cluster = Cluster(placement, None, tmp_path)
    with pytest.raises(ValueError, match="SEGMENTED_NEAREST_REQUIRES_MULTIPLE_GPUS"):
        cluster.solve(open_session(gpus=1), graph(), tmp_path / "external",
                      {"goal_mode": "nearest", "targets": [[1, 0]]})
