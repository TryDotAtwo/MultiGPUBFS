import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest


def test_distributed_archive_disk_stop_preserves_both_prefixes(tmp_path):
    from multigpubfs.distributed_launch import _execution_prefix
    from multigpubfs.traversal_receipt import merge_rank_traversal, validate_state_archive_prefix

    plan = {"batch": 32, "elements": 2}
    admission = {"graph_digest": "graph", "devices": [0, 1], "plan": plan, "rank_plans": [plan, plan],
                 "owner_cuts": [0, 1 << 30, 1 << 32]}
    owner_cuts = [0, 1 << 31, 1 << 32]
    reports = [
        {"rank": rank, "world": 2, "device": rank, "graph_digest": "graph", "plan": plan,
         "status": "INCOMPLETE", "reason": "STATE_ARCHIVE_DISK_BUDGET", "state_archive_failed_depth": 2,
         "layer_sizes": [1, 4, 6], "layer_committed_seconds": [0, 1, 2],
         "archive_layer_committed_seconds": [0.1, 1.1], "layer_seconds": [1, 1], "bfs_seconds": 2.1,
         "setup_seconds": 0.1, "backend": "EXPERIMENTAL_SEGMENTED24", "segment_strategy": "batch",
         "segment_memory": {"admitted_batch": 32, "admitted_owner_cuts": owner_cuts}}
        for rank in range(2)
    ]
    snapshots = [{"current": [], "previous_small": []}] * 2
    rank_archives = [
        {"schema": 1, "rank": rank, "world": 2, "graph_digest": "graph",
         "archive_status": "INCOMPLETE", "completed_through_depth": 1,
         "manifest": "states-all/manifest.json", "manifest_sha256": "a" * 64,
         "path": str(tmp_path / f"rank-{rank}" / "states-all" / "manifest.json"),
         "state_encoding": "signed_int64_le_vectors", "state_width": 2, "rows": rows,
         "states": {"file": "states.bin", "bytes": rows * 16, "sha256": "b" * 64},
         "layers": {"file": "layers.jsonl", "bytes": 256, "sha256": "c" * 64}}
        for rank, rows in enumerate((3, 2))
    ]

    def production():
        result, _ = merge_rank_traversal(reports, snapshots, admission, error_prefix="EXTERNAL",
                                         segmented=True, bitmap=False)
        return result

    pilot = _execution_prefix(admission, reports)
    for result in (dict(pilot, graph_digest="graph"), production()):
        assert result["layer_sizes"] == [1, 4, 6]
        assert result["state_archive_failed_depth"] == 2
        assert result["owner_cuts"] == owner_cuts
        assert validate_state_archive_prefix(result, rank_archives) == [1, 4]

    reports[1]["state_archive_failed_depth"] = 1
    with pytest.raises(RuntimeError, match="STATE_ARCHIVE_FAILED_DEPTH_RANK_MISMATCH"):
        _execution_prefix(admission, reports)
    with pytest.raises(RuntimeError, match="STATE_ARCHIVE_FAILED_DEPTH_RANK_MISMATCH"):
        production()


def test_external_dense_pilot_keeps_verified_rank_exports_for_selection(tmp_path):
    from multigpubfs.distributed_launch import _attach_pilot_archive
    from multigpubfs.execution_selection import _dense_color_archive
    from multigpubfs.memory_admission import dense_archive_layout

    digest = "a" * 64
    layouts = dense_archive_layout(40, [7813, 7812])
    result = dict(world=2, status="COMPLETE", layer_sizes=[1, 3], segment_memory_by_rank=[
        dict(bitmap_owner_rows=rows, dense_archive=layout)
        for rows, layout in zip((7813, 7812), layouts)
    ])
    reports = []
    for rank, rows in enumerate((3, 1)):
        locator = dict(
            schema=1, rank=rank, world=2, graph_digest=digest, state_width=40,
            state_encoding="signed_int64_le_vectors", archive_status="COMPLETE",
            completed_through_depth=1, rows=rows, manifest="states-all/manifest.json",
            manifest_sha256="b" * 64, path=str(tmp_path / f"remote-{rank}" / "states-all/manifest.json"),
            states=dict(file="states.bin", bytes=rows * 320, sha256="c" * 64),
            layers=dict(file="layers.jsonl", bytes=128, sha256="d" * 64),
        )
        reports.append(dict(_execution_archive=locator, archive_layer_committed_seconds=[0.1, rank + 1.0]))

    _attach_pilot_archive(tmp_path, digest, result, reports)
    assert _dense_color_archive(result) == layouts
    assert result["layer_committed_seconds"] == [0.1, 2.0]
    reports[1]["_execution_archive"]["graph_digest"] = "f" * 64
    with pytest.raises(RuntimeError, match="STATE_ARCHIVE_RANK_CONSENSUS"):
        _attach_pilot_archive(tmp_path, digest, result, reports)


@pytest.mark.parametrize("case", ["reap-expired-pilot", "use-faster-batch", "missing-report", "live-timeout"])
def test_cluster_reaps_pilots_and_admits_the_selected_batch(tmp_path, case):
    native = tmp_path / "native_fixture.py"
    native.write_text(r'''
import hashlib, json, math, os, sys, time
from pathlib import Path

_, _, graph, config_path, rank, bootstrap, output, seconds = sys.argv
config = json.loads(Path(config_path).read_text(encoding="utf-8"))
rank = int(rank)
bootstrap, output = Path(bootstrap), Path(output)
trial = "profile_max_layers" in config
batch = config["plan"]["batch"]
assert int(os.environ["MGBFS_GENERIC_VRAM_RESERVE_BYTES"]) == config["additional_reserve_bytes"]
assert config["additional_reserve_bytes"] == 1<<21 if trial else config["additional_reserve_bytes"] < 1<<21
assert "online_size_tuning" not in config
root = Path(str(bootstrap) + ".segmented-host")
root.mkdir()
def agree(name):
    phase = root / f"{name}-rank-{rank}.json"
    phase.write_text(json.dumps({"schema": 1, "phase": name, "rank": rank, "world": 2,
                                 "error": None, "descriptor": {"batch": batch}}), encoding="utf-8")
    Path(os.environ["MGBFS_JOB_PHASE_PATH"]).write_text(json.dumps({"schema": 1, "pid": os.getpid(),
        "phase": f"segmented-host-{name}", "entered": {}}), encoding="utf-8")
    while not (root / f"{name}-rank-{1-rank}.json").is_file():
        time.sleep(0.005)
agree("arguments")
if rank == 0:
    pending = bootstrap.with_suffix(".tmp")
    pending.write_bytes(bytes(128))
    pending.replace(bootstrap)
else:
    while not bootstrap.is_file():
        time.sleep(0.005)
agree("entry")
if trial and rank == 1:
    if batch < 16 and os.environ["PILOT_FIXTURE_CASE"] == "reap-expired-pilot":
        time.sleep(20)
    if os.environ["PILOT_FIXTURE_CASE"] == "missing-report":
        sys.exit(0)
output.mkdir()
states = json.dumps({"current": [[1, 0] * 16] if rank == 0 and not trial else [], "previous_small": []}).encode()
(output / "states.json").write_bytes(states)
depth = min(16, config.get("profile_max_layers", 16))
sizes = [math.comb(16, i) for i in range(depth + 1)]
# Model the cost of expanded inputs, not the size of the output frontier.
# The real elapsed time must include the reported work for replay pricing.
unit = (0.4 if batch == 16 else 0.1) / sum(sizes[:-1])
times = [n * unit for n in sizes[:-1]]
stamps = [sum(times[:i]) for i in range(len(sizes))]
if trial:
    time.sleep(stamps[-1])
report = {"status": "INCOMPLETE" if trial else "COMPLETE", "reason": "PROFILE_LAYER_LIMIT" if trial else "FRONTIER_EXHAUSTED",
    "rank": rank, "device": 0, "world": 2, "plan": config["rank_plans"][rank], "graph_digest": config["graph_digest"],
    "states_sha256": hashlib.sha256(states).hexdigest(), "layer_sizes": sizes, "layer_seconds": times,
    "layer_committed_seconds": stamps, "bfs_seconds": stamps[-1], "setup_seconds": 0.1,
    "backend": "EXPERIMENTAL_SEGMENTED24", "segment_strategy": "atomic",
    "segment_memory": {"admitted_batch": batch, "admitted_owner_cuts": config["owner_cuts"]}}
(output / "report.json").write_text(json.dumps(report), encoding="utf-8")
''', encoding="utf-8")
    runner = tmp_path / "rank_fixture.py"
    runner.write_text(r'''
import json, math, os, subprocess, sys
from pathlib import Path
from unittest.mock import patch
from multigpubfs import GraphDefinition, external_pilots, launch
from multigpubfs.cluster import Cluster, Placement, _active
from multigpubfs.process_control import ProfileBudgetExpired

rank = int(os.environ["RANK"])
port = int(os.environ["MGBFS_CONTROL_PORT"])
native, output = sys.argv[1:3]
worker = Cluster(Placement(rank, 0, 2, "127.0.0.1", port, port, port, "pilot-fixture"), None, Path(output).parent)
generators = []
for pair in range(16):
    permutation = list(range(32))
    permutation[2*pair:2*pair+2] = reversed(permutation[2*pair:2*pair+2])
    generators.append(permutation)
graph = GraphDefinition.permutation(generators, [0,1]*16)
case = os.environ["PILOT_FIXTURE_CASE"]
stall = case == "reap-expired-pilot"
expected_error = {"live-timeout": "EXTERNAL_PROFILE_RESIDENT_READMISSION_UNAVAILABLE",
                  "missing-report": "EXTERNAL_PROFILE_REFERENCE_UNAVAILABLE"}.get(case)
inventory = {"device": 0, "free_bytes": 1<<30, "total_bytes": 2<<30, "additional_reserve_bytes": 1<<20,
    "physical_free_bytes": 1<<29, "cold_additional_reserve_bytes": 1<<21}
worker.inventory = lambda *_: inventory
children = []
resident_readmissions = []
popen = subprocess.Popen

def spawn(args, **kwargs):
    child = popen([sys.executable, native, *args[1:]], **kwargs)
    children.append(child)
    return child

def production(args, env, log):
    assert expected_error is None
    assert len(children) >= 2 and all(child.poll() is not None for child in children)
    config = json.loads(Path(args[3]).read_text())
    assert config["plan"]["batch"] == 16 if stall else 0 < config["plan"]["batch"] < 16
    return popen([sys.executable, native, *args[1:]], env=env, stdout=log, stderr=subprocess.STDOUT)

def query(args, env, **kwargs):
    assert args[1] == "graph-plan"
    rows = json.loads(Path(args[3]).read_text())
    reserve = int(env["MGBFS_GENERIC_VRAM_RESERVE_BYTES"])
    assert all(row["free_bytes"] == (inventory["physical_free_bytes"] if reserve == 1<<21
                                     else inventory["free_bytes"]) for row in rows)
    if reserve == inventory["additional_reserve_bytes"] and len(args) > 6:
        resident_readmissions.append((int(args[6]), reserve, [row["free_bytes"] for row in rows]))
        if case == "live-timeout":
            raise ProfileBudgetExpired("expired during resident readmission")
    plan = {"world": 2, "shards": int(args[4]), "batch": int(args[6]) if len(args) > 6 else 16,
            "history_layers": 3, "history_algorithm": "HASH", "state_bytes": 1, "queue_capacity": 128}
    result = {"graph_digest": graph.digest(), "devices": [0,0], "inventory": rows, "plan": plan, "rank_plans": [plan, plan],
              "owner_cuts": [0,1<<31,1<<32], "additional_reserve_bytes": reserve, "size_profile_capability": 1}
    return subprocess.CompletedProcess(args, 0, stdout=json.dumps(result), stderr="")

worker.launch_rank = production
_active.set(worker)
with patch.object(external_pilots.subprocess, "Popen", spawn), \
     patch("multigpubfs.distributed_launch.native_query", query), \
     patch("multigpubfs.distributed_launch._native_artifact_hashes", return_value={"native": "bin", "cuda": "so"}), \
     patch("multigpubfs.host_memory.admit", return_value={}), \
     patch("multigpubfs.shard_policy.choose_segmented_shards", return_value={"target_shards": 1}), \
     patch("multigpubfs.native_distribution.runtime_identity", return_value={}), \
     patch.object(launch, "native_runtime", return_value=(sys.executable, {})), \
     patch.object(launch, "_require_memory_backend", return_value={"segmented_network_agreement_v1": True}):
    try:
        report = launch.run_graph(graph, output, device=0, executable=sys.executable, memory_backend="segmented24",
                                  _native_env=dict(os.environ), autotune=True)
    except RuntimeError as error:
        assert expected_error and expected_error in str(error), error
        assert children and all(child.poll() is not None for child in children)
        if rank == 0:
            refusal = error.trial_evidence
            assert refusal["selected_batch"] is None and not refusal["measured"]
            if case == "live-timeout":
                measured = refusal["measured_batch"]
                assert 0 < measured < 16 and refusal["common_depth"] == refusal["requested_depth"]
                assert resident_readmissions == [(measured, 1<<20, [1<<30]*2)]
            else:
                assert refusal["attempted_batches"] == [16] and not resident_readmissions
        sys.exit(0)
    assert expected_error is None
    if not stall:
        children_before = len(children)
        inventory["free_bytes"] -= 1<<24
        inventory["additional_reserve_bytes"] = 0
        os.environ["MGBFS_CONTROL_PORT"] = os.environ["PILOT_FIXTURE_REPLAY_PORT"]
        replay = launch.run_graph(graph, output+"-replay", device=0, executable=sys.executable,
                                  memory_backend="segmented24", _native_env=dict(os.environ), autotune=True)
        assert replay["layer_sizes"] == report["layer_sizes"] and replay["status"] == "COMPLETE"
        assert len(children) == children_before
        if rank == 0:
            measured = report["autotune"]["selected_batch"]
            assert resident_readmissions == [(measured, 1<<20, [1<<30]*2),
                                               (measured, 0, [inventory["free_bytes"]]*2)]
        assert replay["autotune"] == dict(report["autotune"], status="REUSED_MEASURED_EXTERNAL_BATCH_PROFILE")
assert report["layer_sizes"] == [math.comb(16, depth) for depth in range(17)] and report["status"] == "COMPLETE"
profile = report["autotune"]
assert profile["pilots"][0]["completed_depth"] == profile["requested_depth"]
if stall:
    assert profile["pilots"][1]["status"] == "UNAVAILABLE"
    assert profile["selected_batch"] == 16 and profile["measured"] is False
else:
    assert profile["common_depth"] == profile["requested_depth"]
    assert 0 < profile["selected_batch"] < 16 and profile["measured"] is True
''', encoding="utf-8")
    with socket.socket() as reserved, socket.socket() as replay:
        reserved.bind(("127.0.0.1", 0))
        replay.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
        replay_port = replay.getsockname()[1]
    jobs = []
    try:
        for rank in range(2):
            # Exercise a declared RPC deadline below the stalled child and parent watchdog.
            env = dict(os.environ, MGBFS_NATIVE_QUERY_SECONDS="3",
                       RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK="0", MASTER_ADDR="127.0.0.1",
                       MASTER_PORT=str(port - 1), MGBFS_CONTROL_PORT=str(port), MGBFS_RUN_ID="pilot-fixture",
                       PILOT_FIXTURE_CASE=case, PILOT_FIXTURE_REPLAY_PORT=str(replay_port),
                       PYTHONPATH=os.pathsep.join((str(Path(__file__).resolve().parents[1]), os.environ.get("PYTHONPATH", ""))))
            jobs.append(subprocess.Popen([sys.executable, str(runner), str(native), str(tmp_path / f"rank-{rank}")],
                                         env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT))
        for job in jobs:
            output, _ = job.communicate(timeout=15)
            assert job.returncode == 0, output.decode(errors="replace")
        paths = [tmp_path / f"rank-{rank}" / "report.json" for rank in range(2)]
        if case in ("live-timeout", "missing-report"):
            assert not any(path.exists() for path in paths)
            return
        reports = [json.loads(path.read_text()) for path in paths]
        assert reports[0]["autotune"] == reports[1]["autotune"]
    finally:
        for job in jobs:
            if job.poll() is None:
                job.kill()
            job.communicate(timeout=5)
