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


def controls(distributed=False):
    # These are small independent semantic checks, not special-cased policy.
    yield "parity", _topspin.graded_permutation_capacity_request, m2(7, 1)
    yield "ternary", _topspin.ternary_permutation_capacity_request, m2(7, 2)
    n=6 if distributed else 4
    root=[17,-3,10,99]+list(range(100,100+n-4))
    rows=[]
    for i in range(n-1) if distributed else (0,):
        row=list(range(n));row[i],row[i+1]=row[i+1],row[i];rows.append(row)
    rows.append([1,2,3,0]+list(range(4,n)))
    yield "rolling_permutation", _topspin.rolling_graded_permutation_capacity_request, GraphDefinition.permutation(rows,root)
    def product_moves(blocks, moves):
        result=[]
        for i in range(blocks):
            for move in moves:
                row=list(range(4*blocks));row[4*i:4*i+4]=[4*i+j for j in move];result.append(row)
        return result
    blocks=3 if distributed else 1
    yield "lifted", _topspin.lifted_tuple_grade_capacity_request, GraphDefinition.permutation(
        product_moves(blocks,([1,2,0,3],[3,0,2,1])), list(range(4*blocks)))
    blocks=2 if distributed else 1
    yield "rolling_lifted", _topspin.lifted_tuple_grade_capacity_request, GraphDefinition.permutation(
        product_moves(blocks,([1,2,3,0],[1,0,2,3])), list(range(4*blocks)))
    blocks=3 if distributed else 1
    n=2*blocks+1
    actions=[]
    for block in range(blocks):
        for shift in (0,1):
            matrix=[int(i==j) for i in range(n) for j in range(n)]
            i=2*block;matrix[i*n+n-1]=1
            matrix[(i+1)*n+i]=1;matrix[(i+1)*n+n-1]=shift
            actions.append((matrix,4))
    yield "rolling_affine", _topspin.graded_affine_capacity_request, GraphDefinition.matrix(n,1,actions,[0]*(n-1)+[1])


def repartition_diagnostic(request, native, env, devices, inventory, caps, deadline):
    """Exercise actual multiowner native paths without a huge allocation.

    Separate from ordinary auto. Reuse an admitted mathematical chart,
    exact fixed bytes and normal scratch lease. Never fabricate a peer
    link or reduce the real free-memory inventory to force admission.
    """
    from multigpubfs.graded_permutation import estimate_word_arena
    from multigpubfs.graded_plane_push import lease
    from multigpubfs.gpu_memory import discover_arena_peers
    plan=request["graded_plan"];words=plan["owner_word_ends"][-1]
    ternary=bool(request.get("ternary_permutation"))
    period=1 if ternary else request.get("lifted_period",request.get("affine_period",2))
    word_bytes=4*period
    old_counts=[b-a for a,b in zip((0,*plan["owner_word_ends"]),plan["owner_word_ends"])]
    old_fixed={allocation-word_bytes*count for allocation,count in zip(plan["allocation_bytes"],old_counts) if count}
    if len(old_fixed)!=1 or words<len(devices):
        raise RuntimeError("DIAGNOSTIC_OWNER_GEOMETRY")
    fixed=old_fixed.pop()-8-8*_topspin._TERMINAL_CAPACITY
    if fixed<0:raise RuntimeError("DIAGNOSTIC_FIXED_BYTES")
    def estimate(peers):
        return estimate_word_arena(words,word_bytes,fixed,request["rank_domain"],plan["bits_per_state"],
            inventory,peers,_topspin._TERMINAL_CAPACITY,_topspin._DENSE_CONTEXT_GUARD,deadline=deadline)
    def all_active(candidate):
        return candidate is not None and all(candidate["allocation_bytes"])
    serial=False
    if ternary:
        _,library=_topspin._frontier_dependency(native,env)
        modes=caps.get("ternary_permutation_peer_modes_v1") is True
        probe={"probe_ternary_modes":True} if modes else {"probe_ternary_peers":True}
        observed=_topspin._invoke(dict(**probe,probe_abi=True,library=library,devices=devices,max_seconds=None),env,deadline)
        replacement=estimate(observed.get("atomic_peer_access") or ())
        if not all_active(replacement) and modes:
            replacement=estimate(observed.get("direct_peer_access") or ())
            serial=True
    else:
        observed=discover_arena_peers(devices,env,deadline)
        if observed is None:raise RuntimeError("DIAGNOSTIC_PEER_QUERY_UNAVAILABLE")
        peers=[[i==j or observed.get((devices[i],devices[j]))==1 for j in range(len(devices))]
               for i in range(len(devices))]
        replacement=estimate(peers)
    if not all_active(replacement):
        raise RuntimeError("DIAGNOSTIC_ALL_OWNER_TOPOLOGY_OR_CAPACITY_REFUSAL")
    req=dict(request,graded_plan=replacement,owner_word_ends=replacement["owner_word_ends"])
    if ternary:
        req={k:v for k,v in req.items() if not k.startswith("ternary_sparse_")}
        req.update(ternary_serial_peer=serial)
        req.update(_topspin.ternary_sparse_lease(replacement,inventory,req["rank_domain"],caps,serial))
    elif "graded_push_core" in req:
        metadata=req["graded_push_metadata_bytes"]
        compact=req.get("graded_push_compact_metadata_bytes",0)
        if req.get("lifted_tuple_grade"):forward=4*len(req["lifted_forward_program"])
        elif req.get("graded_affine"):forward=4*len(req["rotation_moves"])*req["n"]*(req["n"]+1)
        elif req.get("rolling_graded"):forward=len(req["rotation_moves"])*req["n"]
        else:forward=0
        req={k:v for k,v in req.items() if not k.startswith("graded_push_")}
        req.update(lease(replacement,inventory,metadata,forward,_topspin._DENSE_CONTEXT_GUARD,compact))
    return req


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


def diagnostic(output, native, env, devices, seconds, capabilities, name, planner, case, all_owners=False):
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
    if all_owners and len(devices)>1:
        request=repartition_diagnostic(request,native,env,devices,inventory,capabilities,kwargs["deadline"])
    prep = perf_counter()-start
    with sample_local_peak(devices, env) as peak:
        report = _topspin.traverse(case, output, native, env, devices, request)
    wall = perf_counter()-start
    snapshot = json.loads((output/"states.json").read_text())
    complete = check_exact(report, list(map(len, exact)), snapshot["current"], snapshot["previous_small"], exact)
    dump(output/"acceptance.json", dict(kind="explicit_native_diagnostic", case=name,
         graph=case.digest(), inventory=inventory, owner_word_ends=request["owner_word_ends"],
         all_owners_requested=all_owners,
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
    parser.add_argument("--seconds", type=int, required=True,
                        help="per-case preparation or public traversal budget; external wall deadline required")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("diagnostic", "auto", "rapaport-prefix"), required=True)
    parser.add_argument("--case", choices=tuple(x[0] for x in controls()))
    parser.add_argument("--all-owners", action="store_true", help="explicit distributed diagnostic on all requested ranks")
    args = parser.parse_args()
    if args.gpus < 1 or args.seconds < 1:
        parser.error("positive finite budget and GPU count required")
    if (args.case is not None) != (args.mode == "diagnostic"):
        parser.error("select exactly one explicit native diagnostic with --case")
    if args.all_owners and args.mode!="diagnostic":
        parser.error("--all-owners requires a diagnostic")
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
        name, planner, case = next(x for x in controls(args.all_owners) if x[0] == args.case)
        diagnostic(args.output, native, env, devices, args.seconds, caps, name, planner, case,args.all_owners)
    else:
        automatic(args.output, devices, args.seconds, args.mode == "rapaport-prefix")


if __name__ == "__main__":
    main()
