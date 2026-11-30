"""Run a pinned queue of unfinished Rapaport M2 cases through public balanced BFS."""

import argparse
import csv
import hashlib
import io
import json
from math import factorial
from pathlib import Path
import re
import subprocess
from time import monotonic, time
from urllib.request import urlopen

from run_auto_v100 import GIB, atomic_json, graph_inputs, live_v100_inventory, result_evidence


GENERATOR_NAMES = ("S", "I", "K")
PREVIOUSLY_COMPLETE = {(17, 6)}
REFERENCE_MAX_BYTES = 4 << 20
COLLECTION_RESERVE_SECONDS = 120
NATIVE_EXIT_RESERVE_SECONDS = 180
MIN_CASE_SECONDS = 25
DENSE_SOA = {"memory_backend": "permutation_bitmap", "bitmap_frontier": "dense",
             "bitmap_pack4": False, "segment_strategy": "atomic", "transport": "compact",
             "packet_slots": 3, "bitmap_owner_layout": "cyclic"}


def case_id(n, k):
    return f"rapaport_m2:n{n}:r{k}"


def read_roster(path):
    roster = json.loads(path.read_bytes())
    if (roster.get("schema") != 1 or not re.fullmatch(r"[0-9a-f]{40}", roster.get("atlas_revision", ""))
            or not re.fullmatch(r"[0-9a-f]{64}", roster.get("atlas_sha256", ""))
            or not isinstance(roster.get("cases"), list) or not roster["cases"]):
        raise ValueError("Expected a nonempty schema-1 roster and a pinned Atlas CSV")
    seen = set()
    cases = []
    for item in roster["cases"]:
        n, k = item.get("n"), item.get("k")
        if type(n) is not int or type(k) is not int or not 2 <= n <= 64 or not 1 <= k <= n or (n, k) in seen:
            raise ValueError(f"Invalid or repeated roster case: {n!r},{k!r}")
        seen.add((n, k))
        expected = factorial(n) // factorial(k)
        digest = item.get("graph_digest")
        forecast = item.get("forecast_seconds")
        strategy = item.get("strategy", "auto")
        if (expected >= 1 << 64 or item.get("expected_states", expected) != expected
                or (digest is not None and not re.fullmatch(r"[0-9a-f]{64}", digest))
                or (forecast is not None and (type(forecast) is not int or forecast < MIN_CASE_SECONDS))
                or strategy not in ("auto", "dense_soa")):
            raise ValueError(f"Invalid capacity or forecast for {case_id(n, k)}")
        cases.append(dict(n=n, k=k, case_id=case_id(n, k), expected_states=expected,
                          graph_digest=digest, forecast_seconds=forecast, strategy=strategy, status="PENDING"))
    # A smaller run can establish the resident CUDA/NCCL context for borderline large admission.
    return roster, sorted(cases, key=lambda row: (row["expected_states"], row["n"], row["k"]))


def read_atlas(roster, local_path):
    if local_path is None:
        url = ("https://huggingface.co/datasets/TryDotAtwo/graph-bfs-atlas/resolve/"
               f"{roster['atlas_revision']}/rapaport-m2-layers.csv")
        with urlopen(url, timeout=30) as stream:
            data = stream.read(REFERENCE_MAX_BYTES + 1)
    else:
        data = local_path.read_bytes()
    normalized = data.replace(b"\r\n", b"\n")
    if len(data) > REFERENCE_MAX_BYTES or hashlib.sha256(normalized).hexdigest() != roster["atlas_sha256"]:
        raise ValueError("Pinned Atlas CSV length or SHA-256 mismatch")
    cases = {}
    for row in csv.DictReader(io.StringIO(normalized.decode("utf-8-sig"))):
        if row["graph_family"] != "rapaport_m2" or row["start_state"]:
            continue
        n, k = int(row["n"]), int(row["r"])
        if row["case_id"] != case_id(n, k):
            raise ValueError(f"Unrecognized canonical Atlas case: {row['case_id']}")
        counts, status, states = cases.get((n, k), ([], row["status"], 0))
        count = int(row["new_unique_states"])
        if (row["status"] != status or status not in ("COMPLETE", "INCOMPLETE") or int(row["depth"]) != len(counts)
                or count <= 0 or (not counts and count != 1) or states + count != int(row["cumulative_states"])):
            raise ValueError(f"Invalid Atlas history: {case_id(n, k)}")
        counts.append(count)
        cases[n, k] = counts, status, states + count
    return cases


def describe(row):
    from multigpubfs import GraphDefinition

    generators, start = graph_inputs(row["n"], row["k"])
    graph = GraphDefinition.permutation(generators, start, name=row["case_id"],
                                        generator_names=list(GENERATOR_NAMES))
    digest = graph.digest()
    if row["graph_digest"] is not None and row["graph_digest"] != digest:
        raise RuntimeError(f"Canonical graph digest mismatch: {row['case_id']}")
    row["graph_digest"] = digest
    return graph


def screen_capacity(graph, row, runtime, inventory):
    from multigpubfs._topspin import FrontierUnavailable, admit_frontier, dihedral_request
    from multigpubfs.memory_admission import automatic_dense, bitmap_bytes_by_rank, bitmap_domain

    native, env, devices, capabilities, _ = runtime
    if row["strategy"] == "dense_soa":
        domain = bitmap_domain(graph)
        if (domain != row["expected_states"] or capabilities.get("permutation_bitmap_v1") is not True
                or capabilities.get("bitmap_dense_frontier_v1") is not True
                or capabilities.get("segmented_packet_transport_v1") is not True):
            return {"status": "RANKED_DENSE_ABI_OR_DOMAIN_UNAVAILABLE", "rank_domain": domain}, False
        planes = [3 * size for size in bitmap_bytes_by_rank(domain, len(devices))]
        enough_for_planes = max(planes) <= min(item["free_bytes"] for item in inventory)
        # The runtime enforces its warm/cold reserve, prefix, scratch, transport and allocation limits.
        return dict(status="LIVE_NATIVE_ADMISSION_PENDING" if enough_for_planes else "PLANES_EXCEED_FREE_VRAM",
                    rank_domain=domain, plane_bytes_by_rank=planes), enough_for_planes
    orbit = dihedral_request(graph, None)
    orbit_evidence = {"status": "UNCERTIFIED"}
    if orbit is not None and orbit.get("rotation_full_domain") and orbit["rank_domain"] == row["expected_states"]:
        try:
            orbit = admit_frontier(graph, native, env, devices, orbit, inventory, v2_available=True)
        except FrontierUnavailable as error:
            orbit_evidence = {"status": "REFUSED", "reason": str(error)}
        else:
            orbit_evidence = dict(status="LIVE_ADMITTED", rank_layout=orbit["rank_layout"],
                                  owner_ends=orbit["owner_ends"], dihedral_abi=orbit["dihedral_abi"],
                                  guarded_minimum_bytes_by_rank=orbit["guarded_minimum_bytes_by_rank"])
    dense = {}
    candidate, _ = automatic_dense(graph, capabilities, env, {}, lambda: inventory, compact_allowed=True,
                                   diagnostics=dense)
    # This is an estimate for a small exact generic case, not a backend override.
    usable = min(item["free_bytes"] - item["additional_reserve_bytes"] for item in inventory)
    rows_per_rank = (row["expected_states"] + len(devices) - 1) // len(devices)
    small_generic = rows_per_rank * (graph.state_elements + 32) <= usable // 2
    return dict(dihedral=orbit_evidence, ranked_dense=dense, small_generic_estimate=small_generic), (
        orbit_evidence["status"] == "LIVE_ADMITTED" or candidate is not None or small_generic
    )


def verify_small_orbit(graph, result):
    start = tuple(graph.start)
    generators = graph.action["generators"]
    frontier, seen = {start}, {start}
    for depth, observed in enumerate(result.layer_sizes):
        if observed != len(frontier):
            raise RuntimeError(f"Independent tuple BFS layer mismatch at depth {depth}")
        if depth in result.layers and set(map(tuple, result.layers[depth])) != frontier:
            raise RuntimeError(f"Independent tuple BFS state set mismatch at depth {depth}")
        frontier = {tuple(vertex[index] for index in action) for vertex in frontier for action in generators} - seen
        seen.update(frontier)
    if result.bfs_completed and frontier:
        raise RuntimeError("Independent tuple BFS found a nonempty frontier after claimed exhaustion")
    return len(result.layer_sizes)


def run_case(session, graph, row, output, runtime, inventory, atlas, work_seconds):
    from cayleypy import CayleyGraph, CayleyGraphDef
    from multigpubfs import from_cayleypy
    from multigpubfs.gpu_memory import sample_local_peak

    _, env, devices, _, build = runtime
    definition = CayleyGraphDef.create(graph.action["generators"], generator_names=list(GENERATOR_NAMES),
                                       central_state=graph.start, name=row["case_id"])
    cayley = CayleyGraph(definition, device="cpu")
    if from_cayleypy(cayley).digest() != row["graph_digest"]:
        raise RuntimeError("CayleyPy changed the canonical graph")
    with sample_local_peak(devices, env, interval=0.05) as measured:
        if measured.get("pci_bus_ids_by_rank") != [item["pci_bus_id"] for item in inventory]:
            raise RuntimeError("NVML sampling does not cover all admitted GPUs")
        started = monotonic()
        result = session.bfs(cayley, preset="balanced", save_all_states=False, output=output / "bfs",
                             max_seconds=work_seconds, native_options=row.get("native_options"))
        wall_seconds = monotonic() - started
    counts, status, _ = atlas
    record = result_evidence(result, counts, status, row["expected_states"], row["graph_digest"])
    used_library = record["cuda_library_sha256"] or (record["runtime_identity"] or {}).get("cuda_library_sha256")
    if used_library != build["cuda_library_sha256"]:
        raise RuntimeError("Executed CUDA library differs from the admitted artifact")
    if row["strategy"] == "dense_soa":
        if record["executed_backend"] != "EXPERIMENTAL_PERMUTATION_BITMAP":
            raise RuntimeError("The requested ranked Dense traversal executed a different backend")
        record["auto_dispatch_acceptance"] = "EXPLICIT_RANKED_DENSE"
    record["cpu_tuple_compared_layers"] = verify_small_orbit(graph, result) if row["expected_states"] <= 10_000 else 0
    if measured.get("error") or not measured.get("samples"):
        measured["verification_status"] = "NO_VALID_POLL"
    return dict(record, wall_seconds=wall_seconds, physical_vram=measured)


def hardware():
    from multigpubfs.memory_admission import explicit_frontier_environment
    from multigpubfs.native_distribution import native_runtime, runtime_identity

    inventory = live_v100_inventory(32)
    devices = tuple(row["device"] for row in inventory)
    native, env = native_runtime(devices=devices)
    if explicit_frontier_environment(env) or env.get("WORLD_SIZE", "1") != "1":
        raise RuntimeError("Expected stock single-host automatic policy")
    capabilities = json.loads(subprocess.check_output([native, "key-info"], env=env, text=True, timeout=30))
    if capabilities.get("dihedral_frontier_v2") is not True:
        raise RuntimeError("Installed CUDA library lacks the accepted dihedral ABI")
    build = runtime_identity(native, env)
    return (native, env, devices, capabilities, build), inventory


def run_campaign(args, roster, rows, reference):
    from multigpubfs import open_session

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    progress = out / "acceptance.json"
    summary = dict(schema=1, status="INITIALIZING", preset="balanced", requested_gpus=8,
                   atlas_revision=roster["atlas_revision"], atlas_sha256=roster["atlas_sha256"],
                   lease_deadline_unix=args.lease_deadline, cases=rows)
    atomic_json(progress, summary)
    try:
        runtime, inventory = hardware()
    except Exception as error:
        summary.update(status="SETUP_ERROR", error_type=type(error).__name__, error=str(error))
        atomic_json(progress, summary)
        raise
    summary.update(status="RUNNING", gpu_inventory=inventory, runtime_identity=runtime[-1])
    atomic_json(progress, summary)
    internal_deadline = monotonic() + max(0, args.lease_deadline - time()) - COLLECTION_RESERVE_SECONDS
    with open_session(gpus=8, tune="auto") as session:
        run_cases(session, out, progress, summary, roster, reference, runtime, inventory, internal_deadline)
    pending = {"ERROR", "INCOMPLETE", "DEFERRED_DEADLINE", "NO_SCREENED_MEMORY_PATH"}
    summary["status"] = "PARTIAL" if any(row["status"] in pending for row in rows) else "COMPLETE"
    atomic_json(progress, summary)
    return 2 if summary["status"] == "PARTIAL" else 0


def run_cases(session, out, progress, summary, roster, reference, runtime, inventory, internal_deadline):
    for row in summary["cases"]:
        pair = row["n"], row["k"]
        known = reference.get(pair, ([], None, 0))
        row.update(atlas_status=known[1], atlas_layers=len(known[0]), atlas_states=known[2])
        if known[1] == "COMPLETE" or pair in PREVIOUSLY_COMPLETE:
            if known[1] == "COMPLETE" and row["expected_states"] != known[2]:
                raise RuntimeError(f"Atlas full cardinality mismatch: {row['case_id']}")
            row["status"] = "KNOWN_COMPLETE"
            atomic_json(progress, summary)
            continue
        work_seconds = int(internal_deadline - monotonic() - NATIVE_EXIT_RESERVE_SECONDS)
        if work_seconds < max(MIN_CASE_SECONDS, row["forecast_seconds"] or 0):
            row.update(status="DEFERRED_DEADLINE", available_work_seconds=max(0, work_seconds))
            atomic_json(progress, summary)
            continue
        case_output = out / f"n{pair[0]:02d}-r{pair[1]:02d}"
        case_output.mkdir()
        evidence_path = case_output / "acceptance.json"
        try:
            graph = describe(row)
            fresh = live_v100_inventory(32)
            if [gpu["uuid"] for gpu in fresh] != [gpu["uuid"] for gpu in inventory]:
                raise RuntimeError("GPU inventory changed during the campaign")
            admission, may_fit = screen_capacity(graph, row, runtime, fresh)
            row["capacity_screen"] = admission
            if not may_fit:
                row.update(status="NO_SCREENED_MEMORY_PATH", receipt=evidence_path.relative_to(out).as_posix())
                atomic_json(evidence_path, row)
                atomic_json(progress, summary)
                continue
            row.update(status="RUNNING", work_seconds=work_seconds,
                       native_options=DENSE_SOA if row["strategy"] == "dense_soa" else None)
            preflight = dict(row, gpu_inventory=fresh, preflight_runtime_identity=runtime[-1],
                             atlas_revision=roster["atlas_revision"], atlas_sha256=roster["atlas_sha256"])
            atomic_json(case_output / "preflight.json", preflight)
            atomic_json(progress, summary)
            print(f"RUNNING {row['case_id']} {row['expected_states']:,} states, deadline budget {work_seconds}s",
                  flush=True)
            result = run_case(session, graph, row, case_output, runtime, fresh, known, work_seconds)
            atomic_json(evidence_path, dict(preflight, **result))
            row.update({key: result[key] for key in ("status", "reason", "selected", "executed_backend",
                                                       "native_seconds", "wall_seconds", "reached_states",
                                                       "completed_depth", "atlas_compared_layers")})
            row["peak_bytes_by_rank"] = result["physical_vram"].get("peak_bytes_by_rank")
        except Exception as error:
            row.update(status="ERROR", error_type=type(error).__name__, error=str(error))
            atomic_json(evidence_path, row)
        row["receipt"] = evidence_path.relative_to(out).as_posix()
        atomic_json(progress, summary)
        print(f"{row['status']} {row['case_id']} {row.get('reached_states', 0):,}/{row['expected_states']:,}"
              f" {row.get('executed_backend', '')} {row.get('error', '')}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", required=True, type=Path)
    parser.add_argument("--atlas-csv", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--lease-deadline", type=int)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if not args.plan_only and (args.output is None or args.lease_deadline is None
                               or args.lease_deadline <= time() + COLLECTION_RESERVE_SECONDS):
        parser.error("Provide a new output directory and a future lease deadline")
    roster, rows = read_roster(args.roster)
    reference = read_atlas(roster, args.atlas_csv)
    if args.plan_only:
        for row in rows:
            describe(row)
            pair = row["n"], row["k"]
            atlas = reference.get(pair, ([], None, 0))
            row.update(atlas_status=atlas[1], atlas_layers=len(atlas[0]),
                       skip_known_complete=(atlas[1] == "COMPLETE" or pair in PREVIOUSLY_COMPLETE),
                       dense_plane_floor_gib=round(row["expected_states"] * 3 / 64 / GIB, 6))
        print(json.dumps(rows, indent=2))
        return 0
    return run_campaign(args, roster, rows, reference)


if __name__ == "__main__":
    raise SystemExit(main())
