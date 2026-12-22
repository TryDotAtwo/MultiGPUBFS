"""Paired, installed, public preset runs with constant external memory pressure.

Use the same installed wheel for both presets. Warm only with a reset edge to the root.
The only non-public observation is a read-only look at the resident workers'
job receipts after the timed API call, before the session cleans up its journal.
"""
import ctypes as ct
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter


MIB = 1 << 20
TARGET = int(os.environ.get("BFS_BENCH_FREE_MIB", 510)) * MIB
Q = int(os.environ.get("BFS_PHASE_Q", 15900003))
if Q < 2 or Q == 1031 or Q % 5 == 0:
    raise ValueError("Use a distinct target modulus coprime to the digit stride")
WIDTH = 1
WARM = 1031
ARMS = ("before", "after")
PRESET = "maxmemory"
ROOT = Path("results").resolve()
SCRIPT = Path(__file__).resolve()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
    temp.replace(path)


def hold():
    """Separate process, fixed allocation until the coordinator closes stdin."""
    cuda = ct.CDLL("libcuda.so.1")
    def call(name, *args):
        rc = getattr(cuda, name)(*args)
        require(rc == 0, f"{name} failed with CUDA status {rc}")
    call("cuInit", 0)
    count = ct.c_int()
    call("cuDeviceGetCount", ct.byref(count))
    require(count.value == 2, "Two visible devices required")
    devices = []
    for i in (0, 1):
        device, context = ct.c_int(), ct.c_void_p()
        call("cuDeviceGet", ct.byref(device), i)
        name, pci = ct.create_string_buffer(128), ct.create_string_buffer(32)
        call("cuDeviceGetName", name, len(name), device)
        call("cuDeviceGetPCIBusId", pci, len(pci), device)
        require(name.value.decode().endswith("RTX 3060"), "Expected two RTX 3060 cards")
        uuid=ct.create_string_buffer(16)
        call("cuDeviceGetUuid", ct.byref(uuid), device)
        call("cuDevicePrimaryCtxRetain", ct.byref(context), device)
        call("cuCtxSetCurrent", context)
        available, total, block = ct.c_size_t(), ct.c_size_t(), ct.c_uint64()
        call("cuMemGetInfo_v2", ct.byref(available), ct.byref(total))
        initial = available.value
        held = initial - TARGET if len(sys.argv) == 2 else int(sys.argv[2 + i])
        require(0 < held < initial, "Existing load already exceeds the pressure target")
        call("cuMemAlloc_v2", ct.byref(block), ct.c_size_t(held))
        call("cuMemsetD8_v2", block, 0, ct.c_size_t(held))
        call("cuCtxSynchronize")
        call("cuMemGetInfo_v2", ct.byref(available), ct.byref(total))
        require(abs(available.value - (initial - held)) <= 4*MIB, "Cannot establish target pressure")
        devices.append(dict(device=i, device_sha256=sha256(uuid.raw).hexdigest(), name=name.value.decode(), pci=pci.value.decode(), total_bytes=total.value,
                            free_before_holder_bytes=initial, allocated_bytes=held, observed_free_bytes=available.value))
    print(json.dumps(dict(pid=os.getpid(), target_free_bytes=TARGET if len(sys.argv) == 2 else None, devices=devices)), flush=True)
    sys.stdin.buffer.read(1)


@contextmanager
def pressure(allocations=()):
    require(len(allocations) in (0, 2), "expected two device allocations")
    worker = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--hold", *map(str, allocations)],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        line = worker.stdout.readline()
        require(line, "Pressure holder did not reach ready")
        yield worker, json.loads(line)
    finally:
        worker.stdin.close()
        try:
            worker.wait(timeout=15)
        except subprocess.TimeoutExpired:
            worker.kill()
            worker.wait()


def read(path):
    return json.loads(path.read_bytes())


def fixture(q, width):
    from multigpubfs import GraphDefinition
    if q==Q:
        # w=x+z, z=x+phase, phase'=1-phase. x'=2x+b.
        return GraphDefinition.matrix(4,1,[
            ([5,0,-6,1+2*b, 4*b,4,-4*b,b*b, 3,0,-4,1+b, 0,0,0,1],q)
            for b in (0,5)] + [([0]*15+[1],q)], [0,0,0,1])
    if q==WARM:
        return GraphDefinition.matrix(4, 1, [
            ([2,0,0,b, 4*b,4,0,b*b, 0,0,(-1 if q==WARM else 2),1, 0,0,0,1], q) for b in (0,5)
        ] + ([([0]*15+[1],q)] if q==WARM else []), [0,0,0,1])
    raise ValueError("unexpected modulus")


def verify(result, graph, q, width):

    counts=list(result.layer_sizes)
    inv=pow(5,-1,q)
    ranges=[(0 if d<2 else 1<<(d-2),min(q,1<<d)) for d in range((q-1).bit_length()+2)]
    sizes=[hi-lo for lo,hi in ranges]
    require(sum(sizes)==2*q and counts and counts==sizes[:len(counts)], "counts")
    require(not result.bfs_completed or counts==sizes, "early completion")
    if q == WARM:
        require(counts==sizes and result.bfs_completed, "warm coverage")
        return dict(counts=counts,verified_states=sum(counts),completed_depth=len(counts)-1)
    if os.environ.get("BFS_BENCH_ARCHIVE") == "1":
        require(result.report["graph_digest"] == graph.digest() and result.state_archive is not None
                and result.archived_through_depth == len(counts)-1, "archive coverage")
        for d, count in enumerate(counts):
            lo, hi = ranges[d]
            seen = bytearray(count)
            for w, y, z, one in result.iter_states(d):
                x = (w-z) % q
                n = x*inv % q
                require(0 <= w < q and y == x*x % q and z == (x+d%2) % q and one == 1
                        and lo <= n < hi and not seen[n-lo], "archive row")
                seen[n-lo] = 1
            require(all(seen), "missing archive rows")
        return dict(counts=counts, verified_states=sum(counts), completed_depth=len(counts)-1,
                    graph_digest=graph.digest(), verified_all_sets=True)
    require(result.report["graph_digest"]==graph.digest() and result.state_archive is None
            and result.num_vertices()==sum(counts), "scope")
    raw=(result.output/"states.json").read_bytes()
    require(sha256(raw).hexdigest()==result.report["states_sha256"], "snapshot")
    snapshot=json.loads(raw)
    checked={}
    for name,d in (("current",len(counts)-1),("previous_small",len(counts)-2)):
        size=counts[d]
        rows=snapshot[name]
        take=min(size,1000) if name=="current" else (size if size<1000 else 0)
        require(rows==result.layer_samples.get(d,[]) and len(rows)==take,"sample size")
        checked[name]=take
        lo,hi=ranges[d]
        seen=bytearray(size)
        for w,y,z,one,*fixed in rows:
            require(0<=w<q, 'canonical w')
            x=(w-z)%q
            n=(x*inv)%q
            require(0<=x<q and y==x*x%q and z==(x+d%2)%q and not fixed and one==1 and lo<=n<hi and not seen[n-lo], "row")
            seen[n-lo]=1
        require(seen.count(1)==take,"missing")
    return dict(counts=counts, verified_states=sum(counts), completed_depth=len(counts)-1,
                graph_digest=graph.digest(), verified_samples=checked, verified_all_sets=False)


def subset(record, fields):
    return {field: record.get(field) for field in fields}


def counters(report):
    keys = ("rank", "device", "resident_codec", "segment_strategy", "history_algorithm", "banks",
            "storage_budget_bytes", "storage_allocated_bytes", "reserve_bytes", "device_free_bytes",
            "peak_live_rows", "capacity_limit_per_rank", "capacity_limit_scope", "resource_detail",
            "queues_allocated_bytes", "segment_index_allocated_bytes", "hash_snapshot_mapped_host_bytes",
            "packet_capacity_drained", "actual_queue_capacity", "admitted_batch",
            "remote_records_sent", "remote_candidate_payload_bytes", "remote_submitted_nccl_bytes",
            "remote_submitted_nccl_metadata_bytes", "remote_nccl_send_calls")
    return [subset(row, keys) for row in report.get("segment_memory_by_rank") or ()]


def details(result, graph, preset, q, width, elapsed, *, devices=(0, 1)):
    from multigpubfs.capacity_recovery import capacity_stop

    report = result.report
    analytic = str(report.get("backend", "")).lower().startswith("analytic")
    require(report.get("session_policy", {}).get("preset") == preset
            and report["status"] in ("COMPLETE", "INCOMPLETE"), "unexpected preset or status")
    if not analytic:
        require(report["world"] == len(devices) and report["devices"] == list(devices), "unexpected native rank order")
    obs = verify(result, graph, q, width)
    sel = report.get("execution_selection") or {}
    fields = ("candidate", "status", "reason", "scope", "layer_sizes", "wall_seconds", "native_seconds",
              "capacity_stop", "capacity_stop_depth", "reused_full_pilot")
    pilots = [subset(a, fields) for a in sel.get("attempts", ())]
    recovery = report.get("capacity_recovery") or {}
    attempts = recovery.get("attempts") or []
    retained = None if analytic else report.get("bfs_seconds")
    seconds = [a.get("native_seconds") for a in attempts
               if a.get("status") != "NOT_ADMITTED"] if attempts else [retained]
    total = sum(seconds) if seconds and all(type(t) in (int, float) and t > 0 for t in seconds) else None
    states = obs["verified_states"]-1
    obs.update(status=report["status"], reason=report.get("reason"), capacity_stop=capacity_stop(report),
               backend=report.get("backend"), preset=preset, analytic=analytic, api_s=elapsed,
               native_retained_s=retained, native_attempts_s=total, setup_s=report.get("setup_seconds"),
               launch_wall_s=report.get("launch_wall_seconds"),
               new_states_per_api_s=states/elapsed if not analytic else None,
               new_states_per_native_s=states/retained if retained and recovery.get("mode") != "ARCHIVE_CHECKPOINT" else None,
               new_states_per_native_attempts_s=states/total if total else None,
               layer_seconds=report.get("layer_seconds"), ranks=counters(report),
               selection=subset(sel, ("status", "selected", "scope", "reused", "speed_status",
                                      "production_prefix_confirmed", "production_result_source",
                                      "pilot_selection_seconds_this_call", "requested_result_contract", "seconds",
                                      "resident_hash_plan", "pilot_skip_reason", "resident_admission_by_rank")),
               pilots=pilots, recovery_mode=recovery.get("mode"), recovery_selected=recovery.get("selected"),
               recovery_blocked=recovery.get("blocked"), attempts=attempts)
    if attempts:
        committed = [a for a in attempts if a.get("status") in ("COMPLETE", "INCOMPLETE")]
        for attempt in committed:
            d = attempt["completed_depth"]
            require(0 <= d < len(obs["counts"]) and attempt["states"] == sum(obs["counts"][:d+1]),
                    "retry prefix disagrees with oracle or lost longer prefix")
            if result.state_archive is not None:
                require(attempt["archive_completed_through_depth"] == d, "attempt has unsealed archive")
        require(committed and max(row["completed_depth"] for row in committed) == obs["completed_depth"],
                "published depth differs from best committed coverage")
    return obs


def workers(session):
    return [dict(rank=w.rank, pid=w.process.pid, sequence=w.sequence, generation=session._pool.generation)
            for w in session._pool.workers]


def journal(session, warm, target):
    """Read only after the public call. No probes or extra jobs, no raw environment in artifacts."""
    end = workers(session)
    same = len(warm) == len(end) == 2 and all(
        (a["pid"], a["rank"], a["generation"]) == (b["pid"], b["rank"], b["generation"])
        for a, b in zip(warm, end))
    trace = dict(before=warm, after=end, same_workers=same, by_rank=[])
    if not same:
        return trace
    for w, before in zip(session._pool.workers, warm, strict=True):
        events = []
        for seq in range(before["sequence"], w.sequence):
            req = read(w.root / f"job-{seq:08}.json")
            response = read(w.root / f"response-{seq:08}.json")
            require(req["sequence"] == response["sequence"] == seq, "wrong job identity")
            cmd = req["command"]
            item = dict(sequence=seq, command=cmd, ok=response["ok"])
            data = response.get("result") or {}
            if cmd == "inventory":
                item.update(subset(data, ("device", "physical_free_bytes", "free_bytes", "nccl_warmed",
                                           "additional_reserve_bytes", "cold_additional_reserve_bytes")))
            elif cmd == "graph-rank":
                args, env = req["args"], req["env"]
                directory = Path(args[4]).parent
                if directory == target:
                    purpose = "target"
                elif (directory.name == "trial" and directory.parent.name.startswith(".mgbfs-recovery-")
                      and directory.parent.parent == target.parent):
                    purpose = "retry"
                else:
                    purpose = "other"
                require(int(args[2]) == w.rank and (not item["ok"] or data["pid"] == before["pid"]),
                        "rank/worker mismatch")
                item.update(purpose=purpose, comm_hits=response.get("cache", {}).get("comm_hits"),
                            strategy=env.get("MGBFS_SEGMENT_STRATEGY"),
                            compact=bool(env.get("MGBFS_SEGMENT_PACKET_CONTROL_ADDR")),
                            queue_cap=env.get("MGBFS_SEGMENT_QUEUE_CAP"),
                            mapped=env.get("MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES") == "0")
            elif cmd != "release-memory" and item["ok"]:
                continue
            events.append(item)
        trace["by_rank"].append(events)
    return trace


def measure(label):
    preset = PRESET
    path = ROOT / label
    path.mkdir(parents=True)
    os.environ["XDG_STATE_HOME"] = str(path / "state")
    require(not any(k.startswith(("MGBFS_", "_MGBFS_")) or k in {"RANK", "WORLD_SIZE", "LOCAL_RANK"}
                    for k in os.environ), "remove backend and distributed launch overrides")
    import multigpubfs as mg
    from multigpubfs.gpu_memory import sample_local_peak
    from multigpubfs.production_selection import NativeSelectionError

    package = Path(mg.__file__).resolve().parent
    require(package.is_relative_to(Path(sys.prefix).resolve()), "use the installed package")
    installation = dict(commit=read(package / "_package_info.json")["source_commit"],
                        asset=read(package / "native_assets.json")["id"],
                        script_sha256=sha256(SCRIPT.read_bytes()).hexdigest())
    arm = dict(label=label, preset=preset, installation=installation, status="STARTED",
               requested_graph=fixture(Q, WIDTH).to_dict(), save_all_states=False)
    receipt = path / "arm.json"
    write(receipt, arm)
    try:
        with mg.open_session(gpus=2, output_root=path / "session") as session:
            small = fixture(WARM, 1)
            start = perf_counter()
            warm = session.bfs(small, preset=preset, save_all_states=False, output=path / "warmup")
            arm["warmup"] = details(warm, small, preset, WARM, 1, perf_counter()-start)
            require(warm.bfs_completed and not arm["warmup"]["analytic"], "warm-up must exercise native BFS")
            graph = fixture(Q, WIDTH)
            warm_workers = workers(session)
            require(len(warm_workers) == 2, "no warm rank pair")
            # Hash the rank executable outside the API timing interval.
            rank_paths = {Path(w.process.args[0]).resolve() for w in session._pool.workers}
            require(len(rank_paths) == 1, "different worker executable across ranks")
            with rank_paths.pop().open("rb") as stream:
                digest = sha256()
                for block in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(block)
            installation["worker_sha256"] = digest.hexdigest()
            with pressure() as (holder, info):
                arm["pressure"] = info
                write(receipt, arm)
                print("BEGIN", label, graph.digest(), [d["observed_free_bytes"] for d in info["devices"]],
                      flush=True)
                require(holder.poll() is None, "pressure holder not available")
                refusal = None
                with sample_local_peak((0, 1), os.environ, interval=0.005) as peak:
                    start = perf_counter()
                    try:
                        result = session.bfs(graph, preset=preset, save_all_states=False, output=path / "target")
                    except NativeSelectionError as exc:
                        refusal = exc
                    elapsed = perf_counter()-start
                require(holder.poll() is None, "pressure holder exited during measurement")
                arm["api_s"] = elapsed
                arm["nvml"] = subset(peak, ("samples", "baseline_bytes_by_rank", "peak_bytes_by_rank",
                                            "peak_sum_bytes_in_one_poll", "sample_interval_seconds"))
                require(not peak.get("error") and peak.get("samples", 0) >= 2
                        and len(peak["peak_bytes_by_rank"]) == 2 and peak["peak_sum_bytes_in_one_poll"] > 0
                        and [p.lower() for p in peak["pci_bus_ids_by_rank"]]
                        == [f"{int(d['pci'].split(':',1)[0],16):04x}:" + d["pci"].lower().split(":",1)[1] for d in info["devices"]], "NVML coverage or order")
                arm["holder_alive_at_return"] = True
                arm["journal"] = journal(session, warm_workers, path / "target")
                write(receipt, arm)
            # Release the external holder only after the API and journal snapshot.
            if refusal is not None:
                arm["status"] = "SELECTION_REFUSED"
                write(path / "selection-refusal.json", refusal.selection)
            else:
                arm["recovery"] = result.report.get("capacity_recovery")
                arm["target"] = details(result, graph, preset, Q, WIDTH, elapsed)
                arm["status"] = arm["target"]["status"]
    except Exception as exc:
        arm.update(status="ERROR", exception=type(exc).__name__, reason=str(exc),
                   capacity_attempts=getattr(exc, "capacity_attempts", None),
                   capacity_best_prefix=getattr(exc, "capacity_best_prefix", None))
        raise
    finally:
        write(receipt, arm)
        print("END", label, arm["status"], arm.get("api_s"), flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--hold"] and len(sys.argv) in (2, 4):
        hold()
    else:
        PRESET = sys.argv[1]
        measure(sys.argv[2])
