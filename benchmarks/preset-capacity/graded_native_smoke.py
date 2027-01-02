"""Physical CUDA acceptance; diagnostics are not automatic-selection evidence.

Run on an already leased, independently time-limited host. This script never
creates a lease. Use one process per device configuration; keep raw JSON.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import monotonic, perf_counter

from multigpubfs import GraphDefinition, open_session, _topspin
from multigpubfs.gpu_memory import _visible_free_bytes, sample_local_peak
from multigpubfs.launch import _native_key_info
from multigpubfs.native_distribution import native_runtime
from rapaport_auto import graph as m2, REFERENCE


def controls():
    # These are small independent semantic checks, not special-cased policy.
    yield "parity", _topspin.graded_permutation_capacity_request, m2(7, 1)
    yield "ternary", _topspin.ternary_permutation_capacity_request, m2(7, 2)
    yield "rolling_permutation", _topspin.rolling_graded_permutation_capacity_request, GraphDefinition.permutation(
        [[1, 2, 3, 0], [1, 0, 2, 3]], [17, -3, 10, 99])
    yield "lifted", _topspin.lifted_tuple_grade_capacity_request, GraphDefinition.permutation(
        [[1, 2, 0, 3], [3, 0, 2, 1]], [17, -2, 8, 13])
    yield "rolling_lifted", _topspin.lifted_tuple_grade_capacity_request, GraphDefinition.permutation(
        [[1, 2, 3, 0], [1, 0, 2, 3]], [17, -3, 10, 99])
    yield "rolling_affine", _topspin.graded_affine_capacity_request, GraphDefinition.matrix(
        3, 1, [([1, 0, 1, 1, 1, 0, 0, 0, 1], 4),
               ([1, 0, 1, 1, 1, 1, 0, 0, 1], 4)], [0, 0, 1])


def check_exact(report, exact_sizes, current, previous, exact=None):
    sizes = report["layer_sizes"]
    if not sizes or list(sizes) != list(exact_sizes[:len(sizes)]):
        raise RuntimeError("INCORRECT_LAYER_PREFIX")
    complete = report["status"] == "COMPLETE"
    if complete and len(sizes) != len(exact_sizes):
        raise RuntimeError("INCORRECT_COMPLETION")
    if exact is not None:
        for rows, depth in [(current, len(sizes)-1), (previous, len(sizes)-2)]:
            if depth < 0:
                if rows:
                    raise RuntimeError("INVALID_PREVIOUS_ROOT_LAYER")
                continue
            expected = set(map(tuple, exact[depth]))
            observed = set(map(tuple, rows))
            if len(observed) != len(rows) or not observed <= expected:
                raise RuntimeError("INCORRECT_LAYER_SAMPLE")
            if len(expected) < _topspin._SAMPLE_CAPACITY and observed != expected:
                raise RuntimeError("INCOMPLETE_SMALL_LAYER_SAMPLE")
    return complete


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True))


def physical_peak(peak):
    if not peak.get("samples") or peak.get("error"):
        raise RuntimeError("PHYSICAL_PEAK_NOT_OBSERVED")


def diagnostic(output, native, env, devices, seconds, capabilities, name, planner, case):
    exact = case.exact_layers(100_000)  # finite independent test oracle only
    available = _visible_free_bytes(None, env)
    if available is None:
        raise RuntimeError("PHYSICAL_INVENTORY_REQUIRED")
    inventory = [dict(free_bytes=available[d]) for d in devices]
    kwargs = dict(deadline=monotonic()+seconds, witnessed_capacity_stop=True)
    if name in ("parity", "ternary", "rolling_permutation"):
        kwargs["reachable"] = sum(map(len, exact))
    if name == "ternary":
        kwargs["native"] = native
    start = perf_counter()
    # Explicit diagnostic admission; do NOT claim a normal selector chose it.
    # No traversal time limit here because the small full test exercises the
    # hybrid push path; the launcher must provide a hard external time limit.
    request = planner(case, None, capabilities, env, devices, inventory, **kwargs)
    if request is None:
        dump(output/"refused.json", dict(case=name, inventory=inventory, capabilities=capabilities))
        raise RuntimeError("DIAGNOSTIC_CAPACITY_OR_CAPABILITY_REFUSAL")
    prep = perf_counter()-start
    with sample_local_peak(devices, env) as peak:
        report = _topspin.traverse(case, output, native, env, devices, request)
    wall = perf_counter()-start
    snapshot = json.loads((output/"states.json").read_text())
    complete = check_exact(report, list(map(len, exact)), snapshot["current"], snapshot["previous_small"], exact)
    dump(output/"acceptance.json", dict(kind="explicit_native_diagnostic", case=name,
         graph=case.digest(), inventory=inventory, owner_word_ends=request["owner_word_ends"],
         prepared_seconds=prep, full_api_seconds=wall, peak=peak, complete=complete, report=report))
    physical_peak(peak)
    if not complete:
        raise RuntimeError("SMALL_NATIVE_CONTROL_NOT_COMPLETE")


def automatic(output, devices, seconds, large):
    case = m2(15, 4) if large else m2(7, 2)
    exact = None if large else case.exact_layers(100_000)
    expected = REFERENCE if large else list(map(len, exact))
    start = perf_counter()
    with sample_local_peak(devices, os.environ) as peak:
        with open_session(devices=devices, output_root=output/"session") as session:
            result = session.traverse(case, preset="balanced", save_all_states=False, max_seconds=seconds)
    wall = perf_counter()-start
    snapshot = json.loads((result.output/"states.json").read_text())
    complete = check_exact(result.report, expected, snapshot["current"],
                           snapshot["previous_small"], exact)
    dump(output/"acceptance.json", dict(kind="ordinary_public_api", graph=case.digest(),
         complete=complete, full_api_seconds=wall, peak=peak, report=result.report))
    physical_peak(peak)
    if not large and not complete:
        raise RuntimeError("SMALL_PUBLIC_CONTROL_NOT_COMPLETE")
    if large and len(result.layer_sizes) < 2:
        raise RuntimeError("NO_NONROOT_LAYER_COMMITTED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, required=True)
    parser.add_argument("--seconds", type=float, required=True,
                        help="per-case preparation or public traversal budget; external wall deadline required")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("diagnostic", "auto", "rapaport-prefix"), required=True)
    parser.add_argument("--case", choices=tuple(x[0] for x in controls()))
    args = parser.parse_args()
    if args.gpus < 1 or not 0 < args.seconds < float("inf"):
        parser.error("positive finite budget and GPU count required")
    if (args.case is not None) != (args.mode == "diagnostic"):
        parser.error("select exactly one explicit native diagnostic with --case")
    # Native executable location is allowed, but no algorithm/tuning overrides.
    if any(k.startswith(("MGBFS_", "_MGBFS_")) and k != "MGBFS_EXECUTABLE" for k in os.environ):
        raise RuntimeError("CLEAR_NATIVE_TUNING_OVERRIDES")
    devices = tuple(range(args.gpus))
    available = _visible_free_bytes(None, os.environ)
    if available is None or len(available) < len(devices):
        raise RuntimeError("PHYSICAL_DEVICE_COUNT")
    native, env = native_runtime(devices=devices)
    caps = _native_key_info(native, env)
    with open(native, "rb") as executable:
        digest = hashlib.file_digest(executable, "sha256").hexdigest()
    dump(args.output/"environment.json", dict(devices=devices, free_bytes=available, native_sha256=digest,
         capabilities=caps))
    if args.mode == "diagnostic":
        name, planner, case = next(x for x in controls() if x[0] == args.case)
        diagnostic(args.output, native, env, devices, args.seconds, caps, name, planner, case)
    else:
        automatic(args.output, devices, args.seconds, args.mode == "rapaport-prefix")


if __name__ == "__main__":
    main()
