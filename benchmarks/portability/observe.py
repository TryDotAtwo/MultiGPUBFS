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


def flag_problem():
    """Change coordinates by an invertible rank-one update of identity."""
    from multigpubfs import GraphDefinition

    d, p = 5, 11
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


PROBLEMS = {"flag": flag_problem, "perm": lambda: perm_problem(13),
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
    if name == "flag":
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


def record(path, row):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(public(row), separators=(",", ":"), allow_nan=False))
    temporary.replace(path)


def measure(args):
    started = perf_counter()
    epoch = time_ns()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "observation.json"
    observation = dict(status="INTERRUPTED", stage="activation", case=args.case, gpus=args.devices,
                       seconds=args.seconds, preset="balanced", tune="auto", entry_point="CayleyGraph.bfs",
                       observe_started_unix_ns=epoch)
    record(path, observation)
    try:
        require(not any(k.startswith(("MGBFS_", "_MGBFS_")) for k in os.environ), "NATIVE_OVERRIDES")
        from multigpubfs import open_session
        from multigpubfs.cayleypy_backend import NativeOptions, enable_native
        from multigpubfs.gpu_memory import sample_local_peak

        observation.update(package=version("multigpubfs"), cayleypy=version("cayleypy"))
        enable_native(NativeOptions(max_seconds=args.seconds))
        definition, facts = PROBLEMS[args.case]()
        graph = cayley_graph(definition)
        observation.update(graph=definition.digest(), stage="open_session")
        record(path, observation)
        with TemporaryDirectory() as work:
            with open_session(gpus=args.devices, output_root=Path(work), tune="auto") as session:
                observation.update(stage="bfs", bfs_stage_s=perf_counter()-started)
                record(path, observation)
                with sample_local_peak(tuple(range(args.devices)), os.environ) as peak:
                    launch = perf_counter()
                    try:
                        result = graph.bfs(session=session, gpus=args.devices, preset="balanced", save_all_states=False)
                    finally:
                        ready = perf_counter()
                        observation.update(bfs_start_s=launch-started, bfs_end_s=ready-started,
                                           api_s=ready-launch, total_s=ready-started, before_bfs_s=launch-started)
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
                        "reason", "setup_seconds", "bfs_seconds", "execution_selection", "launch_wall_seconds",
                        "capacity_recovery", "rank_plans", "plan", "world", "owner_layout_selection",
                        "rank_layout", "owner_cuts", "segment_memory_by_rank", "segment_memory", "autotune",
                        "sent_bytes", "sent_messages", "layer_committed_seconds", "layer_seconds",
                        "session_policy", "terminal_states_sha256", "states_sha256", "memory_selection", "transport_selection",
                        "allocated_bytes_by_device", "sampled_used_bytes_by_device", "frontier_peak_bytes",
                        "orbit_storage_layout", "orbit_storage_bits_per_state", "orbit_local_generators",
                        "orbit_crossing_generators", "rotation_shifts", "rotation_direct_steps",
                        "rotation_off_ring_generators", "live_decision", "product_launch", "partition") if k in report})
                require(result.graph_definition.digest() == definition.digest(), "EXECUTED_GRAPH_MISMATCH")
                require(devices == list(range(args.devices)), "REQUESTED_DEVICES_UNCONFIRMED")
                require(report["status"] in ("COMPLETE", "INCOMPLETE"), "INVALID_STATUS")
                samples = {depth: data.reshape(-1, definition.state_elements).tolist()
                           for depth, data in result.layer_samples.items()}
                observation["verification"] = verify(args.case, facts, sizes, result.bfs_completed, samples)
                if args.devices > 1:
                    # The resident orbit backend allocates by device and has
                    # no segmented rank plans. Validate the actual contract.
                    if report.get("rank_plans") is not None:
                        require(len(report["rank_plans"]) == args.devices, "MISSING_DISTRIBUTED_PLAN")
                        observation["allocation_evidence"] = "rank_plans"
                    else:
                        allocated = report.get("allocated_bytes_by_device") or ()
                        require(len(allocated) == args.devices and all(
                            type(n) is int and n > 0 for n in allocated), "MISSING_DEVICE_ALLOCATION")
                        observation["allocation_evidence"] = "allocated_bytes_by_device"
        observation.update(status=report["status"], stage="finished")
        code = 0
    except Exception as exc:
        # Only a symbolic error identifier may leave the worker. Neither the
        # call arguments nor subprocess logs nor arbitrary text are evidence.
        err = str(exc).partition(":")[0].strip()
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", err):
            err = "UNCLASSIFIED_FAILURE"
        observation.update(status="ERROR", failure=err, failure_type=type(exc).__name__)
        if "selection" in vars(exc) and isinstance(exc.selection, dict):
            observation.setdefault("execution_selection", exc.selection)
        code = 1
    observation["observed_s"] = perf_counter() - started
    record(path, observation)
    print("OBSERVATION", json.dumps(public({k: observation.get(k) for k in (
        "case", "gpus", "stage", "status", "reason", "failure", "selected", "backend", "vertices",
        "total_s", "api_s", "pilot_s", "bfs_seconds")})), flush=True)
    return code


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--case", choices=PROBLEMS, required=True)
    parser.add_argument("--devices", type=int, required=True)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if options.devices < 1 or options.seconds <= 0:
        parser.error("a positive visible GPU count and work deadline are required")
    raise SystemExit(measure(options))
