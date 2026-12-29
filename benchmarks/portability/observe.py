"""Unforced installed-CayleyPy portability cases, one fresh process per request.

The problem definitions are public fixtures. Their proofs, CPU oracles and
expected cardinalities are never supplied to the selector. Save only the
public observation outside the temporary native work directory.
"""
from argparse import ArgumentParser
from hashlib import sha256
from importlib.metadata import version
from math import factorial, isfinite, prod
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, time_ns
import json
import os
import re
import sys


def require(condition, code):
    if not condition:
        raise ValueError(code)


def identity(d):
    return [[int(row == col) for col in range(d)] for row in range(d)]


def mul(left, right, p):
    return [[sum(x * y for x, y in zip(row, col, strict=True)) % p
             for col in zip(*right, strict=True)] for row in left]


def flatten(rows):
    return [value for row in rows for value in row]


def flag_problem(d=5, p=11):
    """Change coordinates by an invertible rank-one update of identity."""
    from multigpubfs import GraphDefinition

    u, v = tuple(range(1, d+1)), tuple(range(d, 0, -1))
    scale = pow(1 + sum(x * y for x, y in zip(u, v)), -1, p)
    unit = identity(d)

    def basis(c):
        return [[(unit[i][j] + c * u[i] * v[j]) % p for j in range(d)] for i in range(d)]

    forward, back = basis(1), basis(-scale)
    require(mul(forward, back, p) == unit, "INVALID_BASIS")
    moves = []
    for k in range(d - 1):
        for sign in (1, -1):
            # B (I + sign E_{k,k+1}) B^-1 is an outer product update.
            generator = [[(unit[i][j] + sign * forward[i][k] * back[k+1][j]) % p
                          for j in range(d)] for i in range(d)]
            standard = identity(d)
            standard[k][k+1] = sign % p
            require(mul(generator, forward, p) == mul(forward, standard, p), "BAD_CONJUGATION")
            moves.append((flatten(generator), p))
    graph = GraphDefinition.matrix(d, d, moves, flatten(unit))
    return graph, (d, p, forward, back)


def lifted_flag_problem(d=4, p=41):
    """Faithful graph lift with a dependent quadratic entry."""
    from multigpubfs import GraphDefinition

    n = d + 3
    moves = []
    for k in range(d - 1):
        for sign in (1, -1):
            g = identity(n)
            g[k][k + 1] = sign % p
            if k == 0:
                # Represent addition of t on (x^2, x, 1).
                g[d][d + 1] = 2 * sign % p
                g[d][d + 2] = sign ** 2 % p
                g[d + 1][d + 2] = sign % p
            moves.append((flatten(g), p))
    return GraphDefinition.matrix(n, n, moves, flatten(identity(n))), (d, p)


def perm_problem(n):
    """A full rotation in both directions, a swap and a directed three-cycle."""
    from multigpubfs import GraphDefinition

    root = list(range(n))
    spaced = root.copy()
    a, b, c = 0, n // 3, 2*n // 3
    spaced[a], spaced[b], spaced[c] = b, c, a
    moves = [root[1:] + root[:1], root[-1:] + root[:-1], [1, 0, *root[2:]], spaced]
    return GraphDefinition.permutation(moves, root), (n,)


def product_problem():
    """Independent local generators and one simultaneous unit-cost move."""
    from multigpubfs import GraphDefinition

    widths = (6, 6, 6, 5)
    root = list(range(sum(widths)))
    joint = root.copy()
    moves = []
    offset = 0
    for width in widths:
        cycle = root.copy()
        for i in range(width):
            cycle[offset + i] = offset + (i + 1) % width
        swap = root.copy()
        for move in (swap, joint):
            move[offset], move[offset + 1] = offset + 1, offset
        moves.extend((cycle, swap))
        offset += width
    moves.append(joint)
    return GraphDefinition.permutation(moves, root), widths


PROBLEMS = {"lifted": lifted_flag_problem, "flag": flag_problem, "flag6": lambda: flag_problem(6, 5), "perm": lambda: perm_problem(13),
            "wide": lambda: perm_problem(14), "product": product_problem}


def cayley_graph(definition):
    from cayleypy import CayleyGraph, CayleyGraphDef, MatrixGenerator
    from multigpubfs.graph_definition import from_cayleypy

    action = definition.action
    if action["kind"] == "matrix":
        d = action["rows"]

        def square(values):
            return [values[i:i+d] for i in range(0, len(values), d)]

        generators = [MatrixGenerator.create(square(move["matrix"]), move["modulo"])
                      for move in action["generators"]]
        supplied = CayleyGraphDef.for_matrix_group(generators=generators, central_state=square(definition.start))
    else:
        supplied = CayleyGraphDef.create(action["generators"], central_state=definition.start)
    graph = CayleyGraph(supplied, device="cpu", bit_encoding_width=None)
    require(from_cayleypy(graph).digest() == definition.digest(), "ADAPTER_CHANGED_GRAPH")
    return graph


def independent_oracle(name, facts):
    """Independent elementary actions and orbit-size proofs, in original coordinates."""
    if name == "lifted":
        d, p = facts
        # The first superdiagonal entry adds under multiplication. Its
        # translation representation is a homomorphism, so projection
        # onto the leading block preserves each individual labelled edge.
        root, children, _, order, _ = independent_oracle("flag", (d, p, identity(d), identity(d)))

        def canonical(x):
            n = d + 3
            require(len(x) == n*n and all(0 <= e < p for e in x), "BAD_LIFT_SAMPLE")
            expected = identity(n)
            for i in range(d):
                for j in range(i + 1, d):
                    expected[i][j] = x[i*n + j]
            t = x[1]
            expected[d][d+1:] = [(t + t) % p, t*t % p]
            expected[d+1][d+2] = t
            require(tuple(flatten(expected)) == tuple(x), "INVALID_DEPENDENT_BLOCK")
            return tuple(v for row in expected[:d] for v in row[:d])

        return root, children, canonical, order, "FAITHFUL_QUADRATIC_LIFT"

    if name in ("flag", "flag6"):
        d, p, forward, back = facts

        def children(x):
            for i in range(0, d * (d - 1), d):
                for sign in (1, -1):
                    row = tuple((x[j] + sign * x[j+d]) % p for j in range(i, i+d))
                    yield x[:i] + row + x[i+d:]

        def canonical(x):
            require(len(x) == d*d and all(0 <= e < p for e in x), "BAD_MATRIX_SAMPLE")
            plain = mul(mul(back, [x[i:i+d] for i in range(0, len(x), d)], p), forward, p)
            require(all(plain[i][j] == int(i == j) for i in range(d) for j in range(i+1)),
                    "SAMPLE_OUTSIDE_FLAG")
            return tuple(flatten(plain))

        # Commuting adjacent elementary transvections in the group produces
        # [T_ij(1), T_jk(1)] = T_ik(1). Iterating gives every i<k. Powers
        # give every coefficient over F_p and row elimination generates UT.
        return (tuple(flatten(identity(d))), children, canonical, p ** (d * (d-1) // 2),
                "CONJUGATE_UNITRIANGULAR_TRANSVECTIONS")

    if name == "product":
        widths = facts
        # Local rotations conjugate the private swap to every adjacent
        # transposition. Inverses are positive powers, so directed words
        # reach every tuple of block permutations. The shared label stays
        # inside this group but costs one step instead of four.
        root = tuple(tuple(range(width)) for width in widths)

        def children(x):
            swapped = tuple((b[1], b[0], *b[2:]) for b in x)
            for i, block in enumerate(x):
                yield x[:i] + (block[1:] + block[:1],) + x[i+1:]
                yield x[:i] + (swapped[i],) + x[i+1:]
            yield swapped

        def canonical(x):
            require(len(x) == sum(widths), "BAD_PRODUCT_WIDTH")
            pieces, start = [], 0
            for width, identity_block in zip(widths, root, strict=True):
                block = tuple(v - start for v in x[start:start+width])
                require(tuple(sorted(block)) == identity_block, "SAMPLE_OUTSIDE_PRODUCT")
                pieces.append(block)
                start += width
            return tuple(pieces)

        return (root, children, canonical, prod(map(factorial, widths)),
                "PRIVATE_SYMMETRIC_FACTORS_WITH_SIMULTANEOUS_SWAP")

    (n,) = facts
    root = tuple(range(n))

    def children(x):
        yield x[1:] + x[:1]
        yield x[-1:] + x[:-1]
        yield (x[1], x[0], *x[2:])
        # Cut at the lower integer endpoints of the one-third and two-third
        # arcs. Rotate only their starting symbols, leaving the tails intact.
        a, b, c = x[:n//3], x[n//3:2*n//3], x[2*n//3:]
        yield (b[0], *a[1:], c[0], *b[1:], a[0], *c[1:])

    def canonical(x):
        require(tuple(sorted(x)) == root, "BAD_PERMUTATION_SAMPLE")
        return tuple(x)

    # Conjugating the swap by the rotation gives every adjacent swap.
    # Those generate S_n and the initial permutation has trivial stabilizer.
    return root, children, canonical, factorial(n), "ROTATED_ADJACENT_SWAPS_GENERATE_SYMMETRIC_GROUP"


def verify(name, facts, sizes, complete, samples):
    root, children, canonical, order, proof = independent_oracle(name, facts)
    require(sizes and all(type(n) is int and n > 0 for n in sizes), "INVALID_LAYER_SIZES")
    require(sum(sizes) <= order, "ORBIT_BOUND_EXCEEDED")
    if complete:
        require(sum(sizes) == order, "WRONG_CARDINALITY")
    # Four letters exercise every elementary commutator word, including
    # noncommuting pairs. The oracle deliberately uses no native rank IDs.
    frontier = seen = {root}
    prefix, checked = [], 0
    last = len(sizes) - 1
    for depth in range(min(last, 4) + 1):
        if depth:
            frontier = {child for row in frontier for child in children(row)} - seen
            seen |= frontier
        prefix.append(len(frontier))
        require(sizes[depth] == len(frontier), "REFERENCE_LAYER_MISMATCH")
        for row in samples.get(depth, []):
            require(canonical(row) in frontier, "REFERENCE_SAMPLE_MISMATCH")
            checked += 1
    for depth, rows in samples.items():
        require(0 <= depth <= last and len(rows) <= sizes[depth], "INVALID_SAMPLE_COUNT")
        require(len(set(map(tuple, rows))) == len(rows), "DUPLICATE_SAMPLE")
        if depth >= len(prefix):
            for row in rows:
                require(canonical(row) not in seen, "LATE_SAMPLE_IN_PREFIX")
    terminal = samples.get(last, [])
    digest = None
    if len(terminal) == sizes[-1]:
        digest = sha256(json.dumps(sorted(terminal), separators=(",", ":")).encode()).hexdigest()
    return dict(proof=proof, expected_vertices=order, verified_prefix=prefix, checked_prefix_samples=checked,
                cardinality_verified=complete, samples_checked=sum(map(len, samples.values())),
                terminal_set_sha256=digest, terminal_samples=len(terminal))


# Keep the numeric selector evidence and symbolic decisions. Never publish
# the environment, raw exception text, paths, network endpoints or device IDs.
_PRIVATE = re.compile(
    r"(^|_)(secret|password|token|credentials?|authorization|headers?|env|environment|hostname|"
    r"host|user|ip|ipv[46]|address|addr|url|uri|uuid|pci|bus_id|pci_bus_ids|pids?|"
    r"directory|path|filename|stderr|stdout|exception|traceback|message|command)($|_)", re.I)
_PUBLIC = re.compile(r"[\w.+:=-]+", re.ASCII)
_SECRET = re.compile(r"(?i)(?:hf_|gh[pousr]_|github_pat_|sk-|bearer\b|GPU-|MIG-|(?:\d+\.){3}\d+)")


def public(value):
    if isinstance(value, dict):
        return {str(k): public(v) for k, v in value.items()
                if _PUBLIC.fullmatch(str(k)) and not _PRIVATE.search(str(k)) and not _SECRET.search(str(k))}
    if isinstance(value, (list, tuple)):
        return [public(item) for item in value]
    if isinstance(value, str):
        return value if _PUBLIC.fullmatch(value) and not _SECRET.search(value) else None
    if isinstance(value, float):
        return value if isfinite(value) else None
    return value if isinstance(value, (bool, int)) else None


def record(path, row, checkpoint=None):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(public(row), separators=(",", ":"), allow_nan=False))
    temporary.replace(path)
    if checkpoint is not None:
        # One child per case, serialized by the worker. Keep the last
        # committed JSON available even if the guest kills the worker.
        cases = json.loads(checkpoint.read_text())
        cases[row.get("observation_id", row["case"])].update(json.loads(path.read_text()))
        record(checkpoint, cases)


def deadline_snapshot(thread_id, path, row, checkpoint):
    """Record only public code locations. No arguments, paths or locals."""
    frame = sys._current_frames().get(thread_id)
    stack = []
    while frame is not None:
        module = frame.f_globals.get("__name__", "")
        if module.split(".")[0] in ("multigpubfs", "cayleypy"):
            stack.append([module, frame.f_code.co_name, frame.f_lineno])
        frame = frame.f_back
    row["api_deadline_stack"] = stack
    record(path, row, checkpoint)



def _runtime_context(runtime, device):
    """Child only. No frontend, native kernels or communicator are imported."""
    import ctypes

    def mappings():
        # Inspect the actual loader result without loading libcuda ourselves.
        files = set()
        for line in Path("/proc/self/maps").read_text(errors="replace").splitlines():
            fields = line.split(maxsplit=5)
            if len(fields) == 6 and fields[5].startswith("/"):
                files.add(Path(fields[5].removesuffix(" (deleted)")))
        return files

    def isolated(files):
        return not any(p.name.startswith(("libmgbfs_cuda.", "libnccl.")) for p in files)

    if not isolated(mappings()):
        return dict(status="OTHER_GPU_MODULE_PRELOADED")
    lib = ctypes.CDLL(str(runtime))
    lib.cudaSetDevice.argtypes = [ctypes.c_int]
    lib.cudaSetDevice.restype = ctypes.c_int
    code = lib.cudaSetDevice(device)
    try:
        files = mappings()
        names = sorted({p.name for p in files if re.fullmatch(r"libcuda(?:rt)?\.so(?:\.[0-9]+)*", p.name)})
        runtimes = {p for p in files if p.name.startswith("libcudart.so")}
        clean = isolated(files) and runtimes == {runtime.resolve()}
        return dict(status="ISOLATED" if clean else "LOADER_MISMATCH", code=code, libraries=names)
    finally:
        if code == 0:
            lib.cudaDeviceReset()


def _context_contrast(failure, workers, env, deadline):
    """One failed ordinal, only after its whole original group has exited."""
    import subprocess

    device = failure["device"]
    worker = next((w for w in workers if w.rank == failure["rank"] and w.device == device), None)
    if worker is None or any(w.process.poll() is None for w in workers):
        return dict(status="GROUP_EXIT_UNCONFIRMED")
    # Worker was started with this exact bundle and this loader environment.
    # Do not resolve a fresh native build or select another host driver.
    runtime = Path(worker.process.args[0]).parent.parent / "lib/libcudart.so.12"
    if not runtime.is_absolute() or not runtime.is_file():
        return dict(status="PACKAGED_RUNTIME_UNAVAILABLE")
    child_env = dict(env, RANK=str(worker.rank), LOCAL_RANK=str(worker.device))
    for key in ("CUDA_MODULE_LOADING", "CUDA_MODULE_DATA_LOADING"):
        if child_env.setdefault(key, "EAGER") != "EAGER":
            return dict(status="LOADING_MODE_MISMATCH")
    command = [sys.executable, "-I", "-S", str(Path(__file__).resolve()),
               "--isolated-cudart", str(runtime), str(device)]
    remaining = deadline - perf_counter()
    if remaining <= 0:
        return dict(status="NO_REMAINING_TIME")
    try:
        # Remain in the observer's process group for the outer wall deadline.
        child = subprocess.run(command, env=child_env, timeout=remaining, capture_output=True)
    except subprocess.TimeoutExpired:
        return dict(status="DEADLINE")
    if child.returncode:
        return dict(status="CHILD_FAILED", exit=child.returncode)
    return json.loads(child.stdout)


def failure_evidence(exc, *, contrast=None):
    """Capture package locations and typed rank failures, never raw logs."""
    import traceback

    def names(value):
        # A code can be followed by rank tuples, detail, or a receipt path.
        return sorted(set(re.findall(
            r"\b(?:MGBFS|NATIVE|GENERIC|RESIDENT|AUTOTUNE|OWNER|GRAPH|SEGMENT|SEGMENTED|"
            r"PACKET|AFFINE|NCCL|CUDA|DENSE|CUB|BITMAP|CSR|TRAVERSAL|PACKED|CATALOG|"
            r"EXECUTION|BOOTSTRAP|EXTERNAL|ROUTE|INVENTORY|TASK|DISTRIBUTED|RANK|"
            r"STATE|EXACT_HISTORY|HISTORY|ARCHIVE|SHARD|ALLOC|HASH|DEVICE|COMPACT|INVALID|UNKNOWN|PROFILE)"
            r"(?:_[A-Z0-9]+)+\b", str(value))))

    summary, attempts, ranks = [], [], {}
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        fault = dict(type=type(exc).__name__, codes=names(exc), frames=[])
        failures = getattr(exc, "inventory_failures", ())
        if isinstance(failures, (list, tuple)) and failures:
            fault["inventory"] = [
                {k: failure[k] for k in ("rank", "device", "sequence", "reason", "exit_code",
                                          "signal", "phase", "call", "code", "native_code", "source")
                 if type(failure.get(k)) in (int, str)}
                for failure in failures if isinstance(failure, dict)]
        for frame, line in traceback.walk_tb(exc.__traceback__):
            module = frame.f_globals.get("__name__", "")
            if module.split(".")[0] not in ("multigpubfs", "cayleypy", "__main__"):
                continue
            fault["frames"].append([module, frame.f_code.co_name, line])
            if not module.startswith("multigpubfs"):
                continue
            local = frame.f_locals
            if (contrast is not None and not contrast and module == "multigpubfs.generic_session"
                    and frame.f_code.co_name == "resident_inventory"):
                for failure in fault.get("inventory", ()):
                    if (failure.get("call") == "cudaSetDevice"
                            and all(type(failure.get(k)) is int for k in ("device", "rank", "code"))
                            and failure["code"]):
                        # Keep private launch objects outside the serializable evidence.
                        contrast.append((failure, local["workers"], local["env"]))
                        break
            for key in ("candidate", "selected", "reason", "phase", "status", "rank", "depth",
                        "matched_depth", "trial_depth", "screen_depth", "requested_depth", "world"):
                if type(local.get(key)) in (str, int):
                    fault[key] = local[key]
            if frame.f_code.co_name == "_choose_execution_rounds":
                screen = local.get("screening") or {}
                if isinstance(screen, dict):
                    fault["screen_summary"] = {k: screen[k] for k in (
                        "status", "scope", "selected", "pilot_depth", "prefix_extension",
                        "final_round_skipped", "followup_budget") if k in screen}
                    fault["finalists"] = list(local.get("finalists") or ())
                    fault["final_depth"] = local.get("final_depth")
            for key in ("evidence", "execution_selection", "screening"):
                data = local.get(key)
                if isinstance(data, dict) and isinstance(data.get("attempts"), list):
                    rows = [{k: a[k] for k in ("candidate", "reason", "scope", "admission", "last_depth",
                             "wall_seconds", "budget_seconds", "native_seconds", "comparison_excluded")
                             if k in a} for a in data["attempts"] if isinstance(a, dict)]
                    if rows and rows not in attempts:
                        attempts.append(rows)
            if isinstance(local.get("jobs"), (list, tuple)):
                for rank, job in enumerate(local["jobs"]):
                    response = getattr(job, "response", None)
                    rc = getattr(job, "returncode", None)
                    if not isinstance(response, dict) and type(rc) is not int:
                        continue
                    row = ranks.setdefault(rank, {})
                    row.update(exit=rc, response_received=isinstance(response, dict))
                    if type(rc) is int and rc < 0:
                        row["signal"] = -rc
                    if isinstance(response, dict):
                        row["codes"] = names(response.get("error", ""))
            for key in ("phases", "faults", "log_faults"):
                items = local.get(key)
                if not isinstance(items, (list, tuple)):
                    continue
                for index, entry in enumerate(items):
                    rank = index
                    if isinstance(entry, tuple) and len(entry) == 2:
                        rank, entry = entry
                    if type(rank) is not int or not isinstance(entry, dict):
                        continue
                    event = entry.get("native_error") or entry
                    if not isinstance(event, dict):
                        continue
                    row = ranks.setdefault(rank, {})
                    row.update({k: event[k] for k in ("code", "phase", "depth", "status")
                                if type(event.get(k)) in (int, str)})
                    row["native_codes"] = names(event.get("message", ""))
        summary.append(fault)
        exc = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)
    return dict(errors=summary, attempts=attempts, ranks=ranks)


def measure(args):
    started = perf_counter()
    epoch = time_ns()
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = getattr(args, "checkpoint", None)
    path = args.output / "observation.json"
    requested = None if getattr(args, "auto_count", False) else args.devices
    pinned = getattr(args, "device_order", None)
    session_args = {} if requested is None else {"gpus": requested}
    observation = dict(status="INTERRUPTED", stage="activation", case=args.case, gpus=args.devices,
                       observation_id=getattr(args, "observation_id", None) or args.case,
                       requested_gpus=requested, requested_devices=pinned,
                       seconds=args.seconds, preset="balanced", tune="auto", entry_point="CayleyGraph.bfs",
                       observe_started_unix_ns=epoch)
    record(path, observation, checkpoint)
    try:
        require(not any(k.startswith(("MGBFS_", "_MGBFS_")) for k in os.environ), "NATIVE_OVERRIDES")
        from multigpubfs import open_session
        from multigpubfs.cayleypy_backend import NativeOptions, enable_native
        from multigpubfs.gpu_memory import sample_local_peak

        observation.update(package=version("multigpubfs"), cayleypy=version("cayleypy"))
        enable_native(NativeOptions(max_seconds=args.seconds, devices=tuple(pinned) if pinned else None))
        definition, facts = PROBLEMS[args.case]()
        graph = cayley_graph(definition)
        observation.update(graph=definition.digest(), stage="open_session")
        record(path, observation, checkpoint)
        with TemporaryDirectory() as work:
            with open_session(**session_args, output_root=Path(work), tune="auto") as session:
                observation.update(stage="bfs", bfs_stage_s=perf_counter()-started)
                record(path, observation, checkpoint)
                from contextlib import ExitStack
                observed = []
                sampled_devices = []
                with ExitStack() as monitoring:
                    peak = {}

                    def sample(selected, env):
                        nonlocal peak
                        if not sampled_devices:
                            # A fixed count can also migrate to a different subset.
                            # Use visible CUDA ordinals, not nvidia-smi indices.
                            visible = getattr(session, "_visible_count", None)
                            sampled_devices.extend(range(visible) if visible else selected)
                            peak = monitoring.enter_context(sample_local_peak(tuple(sampled_devices), env))
                        observed[:] = selected

                    if hasattr(session, "_observe_local_devices"):
                        session._observe_local_devices = sample
                        monitoring.callback(setattr, session, "_observe_local_devices", None)
                    else:
                        sample(range(args.devices), os.environ)
                    import threading
                    timer = threading.Timer(args.seconds, deadline_snapshot,
                                            (threading.get_ident(), path, observation, checkpoint))
                    timer.daemon = True
                    timer.start()
                    launch = perf_counter()
                    try:
                        result = graph.bfs(session=session, **session_args, preset="balanced", save_all_states=False)
                    finally:
                        ready = perf_counter()
                        timer.cancel()
                        timer.join()
                        observation.update(bfs_start_s=launch-started, bfs_end_s=ready-started,
                                           api_s=ready-launch, total_s=ready-started, before_bfs_s=launch-started)
                record(path, observation, checkpoint)
                # Keep a single continuous physical sample across admission,
                # attempts and rollback. Only reorder rank fields after polling stops.
                if observed != sampled_devices and peak:
                    require(set(observed) <= set(sampled_devices), "UNSAMPLED_DEVICE_PLACEMENT")
                    observation.update(pool_peak=peak, pool_peak_devices=list(sampled_devices))
                    order = [sampled_devices.index(device) for device in observed]
                    peak = {k: [v[i] for i in order] if k.endswith("_by_rank") else v
                            for k, v in peak.items() if k != "peak_sum_bytes_in_one_poll" or len(order) == len(sampled_devices)}
                observation["peak_devices"] = list(observed)
                report = result.report
                sizes = list(result.layer_sizes)
                choice = report.get("execution_selection") or {}
                runtime = report.get("runtime_identity") or {}
                devices = report.get("devices")
                if devices is None and "device" in report:
                    devices = [report["device"]]
                observation.update(
                    stage="verify",
                    selected=choice.get("selected"), backend=result.execution_backend, devices=devices,
                    layer_sizes=sizes, vertices=sum(sizes), completed_depth=result.completed_depth,
                    pilot_s=choice.get("pilot_selection_seconds_this_call", choice.get("seconds")),
                    native_sha256=runtime.get("native_sha256"),
                    cuda_library_sha256=report.get("cuda_library_sha256") or runtime.get("cuda_library_sha256"),
                    peak=peak, native_status=report["status"],
                    **{k: report[k] for k in (
                        "native_traversal_coordinates", "reason", "setup_seconds", "bfs_seconds", "execution_selection", "launch_wall_seconds",
                        "capacity_recovery", "rank_plans", "plan", "world", "owner_layout_selection",
                        "rank_layout", "owner_cuts", "segment_memory_by_rank", "segment_memory", "autotune",
                        "sent_bytes", "sent_messages", "peer_bytes", "layer_committed_seconds", "layer_seconds",
                        "session_policy", "terminal_states_sha256", "states_sha256", "memory_selection", "transport_selection",
                        "allocated_bytes_by_device", "sampled_used_bytes_by_device", "frontier_peak_bytes",
                        "orbit_storage_layout", "orbit_storage_bits_per_state", "orbit_local_generators",
                        "orbit_crossing_generators", "rotation_shifts", "rotation_direct_steps",
                        "analytic_count_seconds", "rank_domain", "register_selection", "rank_codec", "generator_layout", "observation_horizon",
                        "rotation_off_ring_generators", "width_choice", "live_decision", "product_launch", "partition") if k in report})
                record(path, observation, checkpoint)
                require(result.graph_definition.digest() == definition.digest(), "EXECUTED_GRAPH_MISMATCH")
                # A proved answer can avoid device execution entirely. Audit
                # its graph and counts, but keep it out of device comparisons.
                analytic = (devices == [] and result.bfs_completed
                            and result.execution_backend == report.get("backend")
                            and result.execution_backend.startswith("analytic_")
                            and report.get("graph_digest") == definition.digest()
                            and report.get("reason") == "GRAPH_EXHAUSTED"
                            and report.get("analytic_count_seconds", -1) >= 0)
                visible = getattr(session, "_visible_count", None)
                observation["visible_gpus"] = visible
                for branch in (choice.get("screening"), choice, choice.get("final_round")):
                    if branch and branch.get("reachability_source"):
                        observation["reachability_source"] = branch["reachability_source"]
                        observation["graph_bounds"] = branch.get("graph_bounds")
                        break
                if not analytic:
                    if requested is None:
                        require(visible == args.devices, "STAND_VISIBILITY_MISMATCH")
                    require(observed and len(set(observed)) == len(observed) and devices == observed
                            and (requested is None or len(observed) == requested)
                            and (pinned is None or list(observed) == list(pinned)),
                            "REQUESTED_DEVICES_UNCONFIRMED")
                observation["selected_gpus"] = len(devices)
                require(report["status"] in ("COMPLETE", "INCOMPLETE"), "INVALID_STATUS")
                samples = {depth: data.reshape(-1, definition.state_elements).tolist()
                           for depth, data in result.layer_samples.items()}
                observation["verification"] = verify(args.case, facts, sizes, result.bfs_completed, samples)
                observation["device_execution"] = not analytic
                if analytic:
                    observation["allocation_evidence"] = "analytic_no_devices"
                elif len(devices) > 1:
                    # The resident orbit backend allocates by device and has
                    # no segmented rank plans. Validate the actual contract.
                    if report.get("rank_plans") is not None:
                        require(len(report["rank_plans"]) == len(devices), "MISSING_DISTRIBUTED_PLAN")
                        observation["allocation_evidence"] = "rank_plans"
                    else:
                        allocated = report.get("allocated_bytes_by_device") or ()
                        require(len(allocated) == len(devices) and all(
                            type(n) is int and n > 0 for n in allocated), "MISSING_DEVICE_ALLOCATION")
                        observation["allocation_evidence"] = "allocated_bytes_by_device"
                observation.update(stage="close_session")
                record(path, observation, checkpoint)
        observation.update(status=report["status"], stage="finished")
        code = 0
    except Exception as exc:
        code_match = re.match(r"([A-Z][A-Z0-9_]+)\b", str(exc))
        err = code_match[1] if code_match else "UNCLASSIFIED_FAILURE"
        observation.update(status="ERROR", failure=err, failure_type=type(exc).__name__)
        try:
            contrast = []
            diagnostic = observation["diagnostic"] = failure_evidence(exc, contrast=contrast)
            if contrast:
                record(path, observation, checkpoint)
                failure, workers, env = contrast[0]
                result = _context_contrast(failure, workers, env, started + args.seconds)
                diagnostic["context_contrast"] = dict(result, rank=failure["rank"],
                    device=failure["device"], original_code=failure["code"])
        except Exception as diagnostic_error:
            observation["diagnostic_error"] = type(diagnostic_error).__name__
        if "peak" in locals():
            observation["peak"] = peak
        if "selection" in vars(exc) and isinstance(exc.selection, dict):
            observation.setdefault("execution_selection", exc.selection)
        code = 1
    observation["observed_s"] = perf_counter() - started
    record(path, observation, checkpoint)
    print("OBSERVATION", json.dumps(public({k: observation.get(k) for k in (
        "case", "gpus", "stage", "status", "reason", "failure", "selected", "backend", "vertices",
        "total_s", "api_s", "pilot_s", "bfs_seconds")})), flush=True)
    return code


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--isolated-cudart":
        print(json.dumps(_runtime_context(Path(sys.argv[2]), int(sys.argv[3]))))
        raise SystemExit(0)
    parser = ArgumentParser()
    parser.add_argument("--case", choices=PROBLEMS, required=True)
    parser.add_argument("--observation-id")
    parser.add_argument("--auto-count", action="store_true")
    parser.add_argument("--device-order", type=int, nargs="+")
    parser.add_argument("--devices", type=int, required=True)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    options = parser.parse_args()
    if options.devices < 1 or options.seconds <= 0:
        parser.error("a positive visible GPU count and work deadline are required")
    raise SystemExit(measure(options))
