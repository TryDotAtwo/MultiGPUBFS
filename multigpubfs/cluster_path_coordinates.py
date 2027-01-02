"""Unanimous admission of an optional native path coordinate proof."""
from time import monotonic,perf_counter
from hashlib import sha256
import json

from .path_coordinates import compile_native_path_coordinates,compile_binary_native_path_offer
from .permutation_binary_hull import restore_permutation_binary_hull,raw_path_geometry_dominates


def _identity(graph,roots):
    # Every candidate is independently checked against the original source
    # action. This digest is for agreement, not a substitute for that proof.
    return [graph.digest(),sha256(json.dumps(roots,separators=(",",":")).encode()).hexdigest()]


def collective_path_inputs(store,prefix,rank,world,graph,targets,active,*,preset,bidirectional,deadline):
    def baseline():
        native,roots,proof=compile_native_path_coordinates(graph,targets,deadline=None,
            byte_planes=preset in ("maxmemory","max_capacity"),bidirectional=bidirectional,
            allow_binary_hull=False)
        return native,roots,proof

    def active_rows(values):
        native,roots,proof=values
        return native,[roots[i] for i,_ in active],proof

    if graph.action_kind!="permutation" or preset not in ("maxmemory","max_capacity") or not active:
        return *active_rows(baseline()),None

    old=baseline()
    offer_key=prefix+"offer"
    stop_key=prefix+"unused"
    if rank==0:
        lease=None if deadline is None else monotonic()+max(0.,deadline-perf_counter())
        candidate=compile_binary_native_path_offer(graph,targets,old[0],lease)
        if candidate is None:
            record={"reason":"TIME_LIMIT" if deadline is not None and perf_counter()>=deadline else "NO_ADMITTED_BINARY_PROOF","proof":None}
        else:
            remaining=None if deadline is None else max(0.,deadline-perf_counter())
            record={"proof":candidate[2],"remaining_seconds":remaining}
            # A control payload that cannot fit its actual transport is
            # an optional offer refusal, never a partial broadcast.
            try:
                fits=store.fits_json(offer_key,record)
            except MemoryError:
                fits=False
            if not fits:
                candidate=None;record={"reason":"CONTROL_PAYLOAD_LIMIT","proof":None}
            elif deadline is not None and perf_counter()>=deadline:
                candidate=None;record={"reason":"TIME_LIMIT","proof":None}
            elif deadline is not None:
                record["remaining_seconds"]=max(0.,deadline-perf_counter())
        store.put(offer_key,record)
    else:
        record=store.await_value(offer_key,stop_key=stop_key)
        candidate=None

    if record["proof"] is None:
        return *active_rows(old),dict(selected="baseline",reason=record["reason"])

    if rank!=0:
        remaining=record["remaining_seconds"]
        lease=None if remaining is None else monotonic()+remaining
        chart=restore_permutation_binary_hull(graph,record["proof"],deadline=lease)
        if chart is not None and raw_path_geometry_dominates(chart,old[0]):
            try:
                rows=[]
                for target in targets:
                    if lease is not None and monotonic()>=lease:break
                    rows.append(tuple(chart.encode(target)))
                else:
                    if lease is None or monotonic()<lease:candidate=chart.graph,rows,record["proof"]
            except (ValueError,MemoryError):pass

    try:
        vote=None if candidate is None else _identity(*active_rows(candidate)[:2])
    except MemoryError:
        candidate=None;vote=None
    store.put(prefix+f"vote/{rank}",vote)
    if rank==0:
        votes=[store.await_value(prefix+f"vote/{r}",stop_key=stop_key) for r in range(world)]
        all_match=vote is not None and all(v==vote for v in votes)
        expired=deadline is not None and perf_counter()>=deadline
        decision=dict(selected="binary_hull" if all_match and not expired else "baseline",
                      reason="TIME_LIMIT" if expired else "UNANIMOUS" if all_match else "NOT_UNANIMOUS",
                      rank_votes=votes)
        store.put(prefix+"decision",decision)
    else:
        decision=store.await_value(prefix+"decision",stop_key=stop_key)
    if decision["selected"]=="binary_hull":
        if candidate is None or vote!=decision["rank_votes"][0]:
            raise RuntimeError("CLUSTER_PATH_COORDINATE_AGREEMENT_MISMATCH")
        return *active_rows(candidate),decision
    return *active_rows(old),decision
